"""tools/iq_pack.py - plan v0.3 P6: a native pack for any of the model files (Q2_0, IQ2_XS, IQ3_XXS).

    python tools/iq_pack.py --gguf <model>-00001-of-00002.gguf --out pack/iq3_xxs            (standalone)
    python tools/iq_pack.py --gguf <model>-00001-of-00002.gguf --base pack/full --out ...    (share dense.bin)

The i-quant experts cannot be re-expressed in the Q2_0 pack form, so this pack keeps every quantized tensor in
its GGUF form:

  experts.bin          per layer, 512 blobs of [gate rows | up rows | down rows], the raw GGUF slices.  Blob
                       size is per layer (the files mix IQ1_M ... IQ3_S gate/up and Q2_0 / IQ4_NL down).
  native_experts.txt   one line per layer: layer gu_type d_type offset blob_bytes (gu_type "G,U" when gate and up
                       differ in type)
  index.txt            the table the engine loads.  Quantized dense tensors, token_embd and output are served
                       natively from the GGUF by the engine (--native): their rows carry shape only.
  dense.bin            standalone: the BF16/F16/F32 tensors exactly as the GGUF stores them (index kinds 4/5/2).
                       With --base: the base (Q2_0) pack's dense.bin, hard-linked - the float tensors are
                       byte-identical in all three model files (checked) - plus extra.bin for tensors that are
                       float here but quantized in the base pack (blk.1.ple_key).
  tokenizer/           exported from the GGUF (tools/strata_tokenizer.py), with the model's chat template.

Split files: every shard of the model is read (<name>-0000N-of-0000M.gguf beside --gguf), so the layers may be
split anyhow (Swift 1.5's GGUFs put layers 13-47 in shard 2 and the PLE table in shard 1).  A layer whose experts
are not in shard 1 names its shard in native_experts.txt (v3).  Router tensors stored as F32 whose values are
exactly BF16 (Swift 1.5) are written as BF16, the form the engine's router takes; anything else is refused.

For ordinary quants, --compat-bf16 dequantizes the small projections that the engine reads as BF16, using
round-to-nearest-even. This introduces BF16 rounding; it does not reconstruct the original full-precision
weights. Experts, native attention projections, token embeddings and the disk-backed PLE table stay unchanged.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gguf_reader as G  # noqa: E402

FLOAT = {"BF16", "F32", "F16"}
ROUTERS = ("ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight")
NOT_IN_PACK = {"per_layer_token_embd.weight"}      # the 28.8 GB PLE table: read from its GGUF by the engine
# deepseek41's Engram hash values stored as tensors (ISTA-DASLab's / Strata's layout): write_engram reads them into
# engram.txt / engram_token_map.u32
NOT_IN_PACK |= {"engram_primes.weight", "engram_offsets.weight", "engram_multipliers.weight", "engram_token_map.weight"}
# deepseek41's Engram tables (I8 rows of 264 bytes, 2 x 94 GiB): read row by row from the GGUF by the engine
NOT_IN_PACK_SUFFIX = ("engram_embd.weight", "exp_probs_b_vl.bias")   # (the _vl bias: image tokens only)

# These small projections are read as BF16 by the residual, router, GDN, QSA and PLE kernels.
# Strata's Qwen files already store them that way. Ordinary GGUF quants (including OrcaRouter's IQ3_XXS)
# quantize them too; --compat-bf16 explicitly dequantizes and rounds ONLY these tensors.
BF16_PROJECTIONS = (
    "hc_attn_down.weight", "hc_attn_up.weight", "hc_attn_inject.weight",
    "hc_ffn_down.weight", "hc_ffn_up.weight", "hc_ffn_inject.weight",
    "ssm_alpha.weight", "ssm_beta.weight", "indexer.q_proj.weight", "indexer.k_proj.weight",
    "ple_value.weight", *ROUTERS,
)
BF16_OUTPUT = {"output_hc_down.weight", "output_hc_up.weight"}

# The architectures the packer knows.  The BF16-preserve lists are PER ARCHITECTURE because each
# engine reads different projections as high-precision: qwen4exp's hyper-connections use the
# down/up/inject bottleneck names, glm5-next's mHC uses fn/base/scale, and their indexers do not
# share a single tensor name.
GLM5NEXT_BF16 = (
    # the mHC mixes (the released config keeps these unquantized; the runner's glm_hc kernels
    # consume them per token)
    "hc_attn_fn.weight", "hc_attn_base.weight", "hc_attn_scale.weight",
    "hc_ffn_fn.weight", "hc_ffn_base.weight", "hc_ffn_scale.weight",
    # the indexer - at 1M context the selection IS the model's accuracy
    "indexer.attn_q_b.weight", "indexer.attn_k.weight", "indexer_compressor_gate.weight",
    "indexer_compressor_ape.weight", "indexer.proj.weight", "indexer.k_norm.weight",
    "indexer.k_norm.bias",
    # the router and its noaux_tc selection bias (F32 by config: moe_router_dtype float32)
    "ffn_gate_inp.weight", "exp_probs_b.bias",
    # the KDA gates and norms (gates stay unquantized in the released model); the conv weights
    # seed the whole KDA recurrence, so their quantization noise would accumulate per token
    "ssm_a", "ssm_dt.bias", "ssm_norm.weight", "ssm_beta.weight",
    "ssm_f_a.weight", "ssm_f_b.weight", "ssm_g_a.weight", "ssm_g_b.weight",
    "ssm_conv1d_q.weight", "ssm_conv1d_k.weight", "ssm_conv1d_v.weight",
    # the MLA norms and the 3-D absorbed projections that form the attention scores and values
    "attn_q_a_norm.weight", "attn_kv_a_norm.weight",
    "attn_k_b.weight", "attn_v_b.weight",
)
# The ONLY non-expert tensors a glm5-next pack may serve NATIVELY (quantized, read from the
# GGUF by the Phase-4 driver's native reader): the attention projections and the dense/shared
# FFN weights, which are exactly what dynamic recipes quantize on a real file.  Everything
# else quantized fails the pack CLOSED - the packer errors instead of emitting a row the
# engine would reject at load, far from where the mistake was made.
GLM5NEXT_NATIVE_OK = (
    "attn_q_a.weight", "attn_q_b.weight", "attn_kv_a_mqa.weight", "attn_output.weight",
    # the KDA layers' separate projections (Q5_K in the UD recipe)
    "attn_q.weight", "attn_k.weight", "attn_v.weight",
    "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
    "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight",
    # the UD-IQ1_S recipe stores even the embedding and the head at Q4_K; the pack loader
    # dequantizes them into the F32 arena at load (2x ~1.2 GB quantized)
    "token_embd.weight", "output.weight",
)
# deepseek4 (DeepSeek V4 Flash, docs/deepseek4/SPEC.md): the mHC fn matrices are read as BF16 by the shared hc
# kernels (the GGUFs store them F32 - --compat-bf16 rounds them, as glm5-next's are); every other float tensor stays as
# stored (indexer.proj and the compressors' ape/norm are read as F32)
DEEPSEEK4_BF16 = ("hc_attn_fn.weight", "hc_ffn_fn.weight")
DEEPSEEK4_BF16_GLOBAL = {"output_hc_fn.weight"}
# GGUFs that store the small projections as F16 (antirez's deepseek-v4-gguf, huihui-ai's abliterated copies; unsloth's
# are BF16 / Q8_0 / F32): --compat-bf16 rounds the router and the projections the engine serves by GEMV to BF16, and
# widens the rows it reads as F32 (indexer.proj, the compressors' ape) to F32 - lossless.  token_embd stays F16 (the
# engine dequantizes its rows on the host from the shard).
DEEPSEEK4_F16_TO_BF16 = ("ffn_gate_inp.weight", "attn_compressor_kv.weight", "attn_compressor_gate.weight",
                         "indexer_compressor_kv.weight", "indexer_compressor_gate.weight", "indexer.attn_q_b.weight")
DEEPSEEK4_F16_TO_F32 = ("indexer.proj.weight", "attn_compressor_ape.weight", "indexer_compressor_ape.weight")
DEEPSEEK4_NATIVE_OK = (
    "attn_q_a.weight", "attn_q_b.weight", "attn_kv.weight", "attn_output_a.weight", "attn_output_b.weight",
    "attn_compressor_kv.weight", "attn_compressor_gate.weight",
    "indexer.attn_q_b.weight", "indexer_compressor_kv.weight", "indexer_compressor_gate.weight",
    "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight",
    "ffn_gate_tid2eid.weight",            # I32: the hash-routed layers' expert ids, uploaded raw
    "token_embd.weight", "output.weight",
    # MemT-1.0-Flash's memory blocks (tools/memt_flash.py): the projections served by the quantized GEMV
    "memt_in.weight", "memt_q_up.weight", "memt_k_up.weight", "memt_v_up.weight", "memt_b_up.weight",
    "memt_w_up.weight", "memt_f_down.weight", "memt_g_down.weight",
)
# deepseek41 (DeepSeek V4.1 Flash, the antirez/kyuz0 GGUF layout): deepseek4's tensors plus the index keys' projection
# and the Engram projection / norms, all F16 / F32 in that GGUF
DEEPSEEK41_F16_TO_BF16 = DEEPSEEK4_F16_TO_BF16 + ("indexer.attn_k.weight", "engram_kv.weight", "engram_wkv.weight")
# mrfakename's 1017 Q2_K quantizes nearly every matrix: the ones the engine reads as BF16 (the index keys' projection)
# or F32 (indexer.proj) are dequantized at any type; engram_wkv is served by the quantized GEMV
DEEPSEEK41_ANY_TO_BF16 = ("indexer.attn_k.weight",)
DEEPSEEK41_ANY_TO_F32 = ("indexer.proj.weight",)
DEEPSEEK41_NATIVE_OK = DEEPSEEK4_NATIVE_OK + ("engram_wkv.weight", "engram_kv.weight")
# qwen35moe (Qwen3.5-MoE: Ornith-1.5-122B): every non-expert tensor is served as stored - the Q8_0 projections by the
# quantized GEMV, the F32 norms / conv / router / gates / ssm_a as F32 - so nothing is converted; the NextN block
# (blk.{trunk}) is dropped as glm5-next's
# (llama.cpp's converters since PR #33626 write [qkv | gate] and [beta | alpha] as one tensor each on the delta-net layers
# of an unquantized checkpoint: attn_qkv_gate / ssm_beta_alpha - the engine splits them at load)
QWEN35MOE_NATIVE_OK = (
    "attn_qkv.weight", "attn_gate.weight", "ssm_out.weight", "ssm_alpha.weight", "ssm_beta.weight",
    "attn_qkv_gate.weight", "ssm_beta_alpha.weight",
    "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
    "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight",
    "token_embd.weight", "output.weight",
)
# qwen4exp for the fast path (--fast): the same, plus the hyper-connections' low-rank projections (Q6_K / Q8_0 as
# stored; llama.cpp's merged [down | inject] too) and the PLE key / value; Qwen4 dense's FFN (llama.cpp writes the
# dense Qwen4 under qwen4exp: no expert_count, blk.N.ffn_gate / ffn_up / ffn_down)
QWEN4EXP_FAST_NATIVE_OK = QWEN35MOE_NATIVE_OK + (
    "hc_attn_down.weight", "hc_attn_up.weight", "hc_attn_inject.weight",
    "hc_ffn_down.weight", "hc_ffn_up.weight", "hc_ffn_inject.weight",
    "hc_attn_down_inject.weight", "hc_ffn_down_inject.weight",
    "output_hc_down.weight", "output_hc_up.weight", "ple_key.weight", "ple_value.weight",
    "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
)
# qwen35 (dense Qwen3.5 / Qwen3.8-27B): qwen35moe's set with the dense FFN in place of the experts - every tensor is
# served as stored; the pack has no experts (native_experts.txt keeps only its header, which names the shards)
QWEN35_NATIVE_OK = QWEN35MOE_NATIVE_OK + ("ffn_gate.weight", "ffn_up.weight", "ffn_down.weight")
# laguna (poolside Laguna-S-2.1): every non-expert tensor served as stored (Q8_0 projections, the per-head attn_gate,
# the dense lead FFN, the shared expert; F32 norms / router / exp_probs_b) - nothing converted, no NextN block
LAGUNA_NATIVE_OK = ("attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "attn_gate.weight",
                    "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
                    "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight",
                    "token_embd.weight", "output.weight")
# hy_v4_flash (Tencent Hy4-flash, peasantsmith's Maya GGUFs): every non-expert tensor served as stored (the Q6_K / Q8_0
# projections, the absorbed MLA k_b / v_b as their 3-D Q8_0 / Q6_K bytes, the latent MoE's routed_down / routed_up, the
# Engram projection); F32 norms, routers, indexer and hyper-connection weights into dense.bin.  The Engram table
# (per_layer_token_embd, FP8 rows in shard 2) stays in its GGUF: engram.txt says where
HY4_NATIVE_OK = ("attn_q_a.weight", "attn_q_b.weight", "attn_kv_a_mqa.weight", "attn_output.weight", "attn_gate.weight",
                 "attn_k_b.weight", "attn_v_b.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
                 "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight",
                 "ffn_routed_down.weight", "ffn_routed_up.weight", "engram_kv.weight",
                 "indexer.attn_k.weight", "indexer.attn_q_b.weight",   # (nace-ai's GGUFs: Q8_0; Maya's: F32)
                 "token_embd.weight", "output.weight")
# (its indexer pooling's two matrices, read as F32: F32 in most files, Q8_0 in orcarouter's Mix-128G, BF16 in their Mix-256G)
HY4_ANY_TO_F32 = ("indexer_compressor_gate.weight", "indexer_compressor_value.weight")
# inkling2_loop / inkling2 (Thinking Machines Inkling 2 Mini): every non-expert tensor served as stored (the Q8_0
# projections, the relative-position and sink projections, the dynamic conv taps' projections); F32 norms, clips, conv
# taps, residual queries, the loop's controllers and the router into dense.bin.  The experts' gate and up are ONE
# tensor (ffn_gate_up_exps: an expert's gate rows, then its up rows): native_experts.txt gives the up role the offset
# of the gate rows' end, and the engine reads both with the fused stride
INKLING_NATIVE_OK = ("attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "attn_gate.weight",
                     "attn_rel.weight", "attn_r.weight", "attn_sink_proj.weight", "attn_k_conv_proj.weight",
                     "attn_v_conv_proj.weight",
                     "token_embd.weight", "output.weight")
# the loop controllers some inkling2_loop GGUFs store as Q8_0 (AtomicChat's AD-Q4_K; ggml-org's and unsloth's keep them
# F32): the engine reads them as F32 rows, so they are dequantized into dense.bin as F32 - a Q8_0 value (an F16 scale
# times an int8) is exact in F32, so the bytes are those an F32 source holding the same values would give
INKLING_Q8_TO_F32 = tuple("loop_%s_ctrl_%s.weight" % (c, r) for c in ("q", "k", "v", "ffn")
                          for r in ("down", "gain", "forget"))
# bailingmoe3 (inclusionAI Ling-3.x): every non-expert tensor served as stored (the KDA / MLA projections, the
# absorbed MLA k_b / v_b as their 3-D bytes, the dense lead FFN, the shared expert); F32 norms, convs, ssm_a / dt,
# routers and exp_probs_b into dense.bin.  The NextN block (blk.{trunk}) is dropped
LING_NATIVE_OK = ("attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "attn_gate.weight",
                  "attn_q_a.weight", "attn_q_b.weight", "indexer.attn_q_b.weight", "indexer.attn_k.weight",
                  "attn_kv_a_mqa.weight", "attn_k_b.weight", "attn_v_b.weight", "ssm_f_a.weight", "ssm_g_a.weight",
                  "ssm_beta.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
                  "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight",
                  "token_embd.weight", "output.weight")
# raon1 (KRAFTON Raon-1): every non-expert quantized tensor served as stored (the RDA / MLA projections, the absorbed
# MLA k_b / v_b as their 3-D bytes, the dense first FFN, the shared expert); the BF16 small projections (ssm_beta /
# ssm_rda / ssm_f_a / ssm_f_b) and the mHC selectors (hc_*_fn) into dense.bin as BF16, the F32 norms, convs, ssm_a /
# dt, hc base / scale, routers, exp_probs_b and the effort steering vectors as F32
RAON_NATIVE_OK = ("attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "attn_gate.weight",
                  "attn_q_a.weight", "attn_q_b.weight", "attn_kv_a_mqa.weight", "attn_k_b.weight", "attn_v_b.weight",
                  "ssm_g.weight", "ssm_beta.weight", "ssm_rda.weight", "ssm_f_a.weight", "ssm_f_b.weight",
                  "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
                  "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight",
                  "token_embd.weight", "output.weight")
# gigachat4 (ai-sage GigaChat4): every non-expert quantized tensor served as stored (the delta-net / MLA projections,
# the absorbed MLA k_b / v_b as their 3-D bytes, the DSA indexer's projections, the dense first FFN, the shared
# expert); the F32 GatedNorm weights and their rank-16 gates, convs, ssm_a / dt, routers and exp_probs_b into dense.bin.
# The NextN block (blk.{trunk}) is dropped
GIGA_NATIVE_OK = ("attn_qkv.weight", "attn_gate.weight", "ssm_alpha.weight", "ssm_beta.weight", "ssm_out.weight",
                  "attn_q_a.weight", "attn_q_b.weight", "attn_kv_a_mqa.weight", "attn_k_b.weight", "attn_v_b.weight",
                  "attn_output.weight", "indexer.attn_k.weight", "indexer.attn_q_b.weight", "indexer.proj.weight",
                  "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
                  "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight",
                  "token_embd.weight", "output.weight")
# deepseek32 (XingChen-AGI Xing4.1-Preview, tools/xing41_convert.py): every non-expert quantized tensor served as stored
# (the MLA projections, the absorbed k_b / v_b as their 3-D bytes, the DSA indexer's projections, the dense lead FFNs,
# the shared expert); the F32 norms (the indexer's k_norm weight and bias), routers and exp_probs_b into dense.bin.  The
# NextN block (blk.{trunk}) is dropped
DS32_NATIVE_OK = ("attn_q_a.weight", "attn_q_b.weight", "attn_kv_a_mqa.weight", "attn_k_b.weight", "attn_v_b.weight",
                  "attn_output.weight", "indexer.attn_k.weight", "indexer.attn_q_b.weight", "indexer.proj.weight",
                  "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
                  "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight",
                  "token_embd.weight", "output.weight")
# ernie5_5 (Xylolabs' ERNIE-5.5-Flash-Preview GGUFs, llama.cpp PR #31925's layout) for the deepseek4 path's ernie
# layers: the Q8_0 projections served as stored (ours are BF16 - the engine takes either), the mHC fn rounded to BF16 as
# deepseek4's, and three tensors rewritten into our layout (each checked against our MX GGUF by
# recipes/ernie55/xylo/cmp_tensors.py, worklog 2026-11-28_ernie55-xylolabs.md):
#   * ffn_gate_inp [4096, 1024] F32 = the two routers' rows one after the other (values exactly BF16) -> ffn_gate_inp
#     (rows 0..511) and ffn_gate_inp_1 (rows 512..1023), BF16;
#   * attn_k_b [192, 512, 64] (a head's nope rows transposed) and attn_v_b [512, 256, 64] Q8_0 -> one attn_kv_b
#     [512, 64 x (192 + 256)] F32, a head's 192 k rows then its 256 v rows (a Q8_0 value is exact in F32);
#   * everything else keeps its name: attn_vha (the folded M = I + V U^T), ffn_routed_{down,up,norm}, exp_scale are
#     read under these names by the engine
ERNIE5_NATIVE_OK = ("attn_q_a.weight", "attn_q_b.weight", "attn_kv.weight", "attn_output_a.weight", "attn_output_b.weight",
                    "attn_compressor_kv.weight", "attn_compressor_gate.weight", "attn_gate.weight",
                    "attn_kv_a_mqa.weight", "attn_output.weight", "ffn_routed_down.weight", "ffn_routed_up.weight",
                    "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
                    "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight",
                    "token_embd.weight", "output.weight")
# gemma4 (Google Gemma 4 26B-A4B): every non-expert quantized tensor served as stored (the attention projections, the
# dense FFN beside the MoE, the embedding); the F32 norms, router (+ its .scale), ffn_down_exps.scale, rope_freqs and
# the layer output scales into dense.bin.  The head is tied: output.weight is an index row served from token_embd's
# bytes (the engine's GGUF reader aliases the name for gemma4)
GEMMA4_NATIVE_OK = ("attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                    "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight", "token_embd.weight", "output.weight")
# nemochonk (Mistral 5 NemoChonk-Nano; ours is BF16 + MXFP4, the third-party GGUFs quantize the matrices): every
# quantized matrix served as stored (the GDP / MQA projections, the output gate, the small ssm_alpha / ssm_beta and
# indexer projections, the dense FFN of layers 0 / 1 / 38 / 39, the shared expert, the latent MoE's latent_down /
# latent_up, the embedding, the head, the MTP block's eh_proj); a BF16 one goes into dense.bin as BF16.  The MTP block
# (blk.{trunk}) is not packed: the engine reads it from the GGUF (glm_model.cu's load_mtp), so a pack made before the
# drafter serves it too
NEMOCHONK_NATIVE_OK = ("attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "attn_gate.weight",
                       "ssm_alpha.weight", "ssm_beta.weight", "indexer.attn_k.weight", "indexer.attn_q_b.weight",
                       "ffn_up.weight", "ffn_down.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight",
                       "ffn_latent_down.weight", "ffn_latent_up.weight",
                       "token_embd.weight", "output.weight", "nextn.eh_proj.weight")
# the small tensors the nemochonk layers read as F32 rows (norms, the hyper-connection read / mix / write weights, the
# GDP decay / bias / conv taps, the router and its bias, the indexer's head projection and norms): F32 as stored, any
# other type written into dense.bin as F32 - F16 (the hc_*_mix of every third-party file), BF16 and Q8_0 exactly, a
# K-quant as the values its blocks hold (indexer.proj [3072, 4] is Q4_K in AtomicChat's Q4_K_M).  Nothing else is
# converted: an F16 matrix, or a quantized tensor on neither list, is refused
NEMOCHONK_F32 = ("attn_norm.weight", "ffn_norm.weight", "ffn_pre_exp_norm.weight", "ffn_routed_norm.weight",
                 "output_norm.weight", "ssm_norm.weight", "ssm_a.weight", "ssm_dt.bias", "ssm_conv1d.weight",
                 "exp_probs_b.bias", "ffn_gate_inp.weight",
                 "hc_attn_read.weight", "hc_attn_mix.weight", "hc_attn_write.weight",
                 "hc_ffn_read.weight", "hc_ffn_mix.weight", "hc_ffn_write.weight",
                 "hc_moe_read.weight", "hc_head_read.weight",
                 "indexer.proj.weight", "indexer.k_norm.weight", "indexer.k_norm.bias",
                 "indexer.q_norm.weight", "indexer.q_norm.bias",
                 "nextn.enorm.weight", "nextn.hnorm.weight", "nextn.shared_head_norm.weight")
# nemotron_h_moe (NVIDIA Nemotron-H MoE / Nemotron-Labs Cascade-3-30B-A3B): every quantized matrix served as stored
# (the Mamba-2 in / out projections, the attention projections, the shared expert, the embedding, the head); the F32
# rows - norms, the conv's taps and bias, the SSM's A / D / dt bias, the router and its bias - into dense.bin as F32.
# The routed experts are up / down only (ReLU^2, no gate), read in place as nemochonk's (nemochonk_experts)
NEMOTRON_H_NATIVE_OK = ("attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                        "ssm_in.weight", "ssm_out.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight",
                        "token_embd.weight", "output.weight")
# The Mamba-2 in / out projections may also be BF16 (our M_BF16 files: in exact arithmetic about half of an all-Q8_0
# file's KL against BF16 is these two at Q8_0) - into dense.bin as stored, the token and the prompt path take BF16 rows.
# Any other BF16 / F16 matrix is refused: no file has one and no run has checked it
NEMOTRON_H_BF16_OK = ("ssm_in.weight", "ssm_out.weight")
NEMOTRON_H_F32 = ("attn_norm.weight", "output_norm.weight", "ssm_norm.weight", "ssm_a", "ssm_d", "ssm_dt.bias",
                  "ssm_conv1d.weight", "ssm_conv1d.bias", "exp_probs_b.bias", "ffn_gate_inp.weight")
# muse-glimmer (Muse-Glimmer-1.5-30B): a dense model - every matrix served as stored (the attention projections and its
# per-channel output gate, the dense FFN, the embedding, the head); the F32 norms into dense.bin.  No experts
MUSE_NATIVE_OK = ("attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "attn_gate.weight",
                  "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight", "token_embd.weight", "output.weight")
# llama (llm-jp-4.2-8b-thinking): a dense model as muse-glimmer, without the gate and the q / k norms
LLAMA_NATIVE_OK = tuple(n for n in MUSE_NATIVE_OK if n != "attn_gate.weight")
ARCHITECTURES = ("qwen4exp", "glm5-next", "glm5next", "deepseek4", "deepseek41", "qwen35moe", "qwen35", "laguna",
                 "sensenova_loop", "hy_v4_flash", "inkling2_loop", "inkling2", "bailingmoe3", "raon1", "hy_v3",
                 "gigachat4", "ernie5_5", "gemma4", "deepseek32", "glm-loop", "nemochonk",
                 "muse-glimmer", "nemotron_h_moe", "llama")   # unsloth spells glm5-next without the hyphen


def needs_bf16(name: str, type_name: str, arch: str = "qwen4exp") -> bool:
    if arch == "ernie5_5":   # (the mHC fn, read as BF16 by the shared hc kernels; ours are rounded the same way)
        return name in DEEPSEEK4_BF16_GLOBAL or (name.startswith("blk.") and name.endswith(DEEPSEEK4_BF16))
    if arch == "deepseek4":
        return name in DEEPSEEK4_BF16_GLOBAL or (name.startswith("blk.") and name.endswith(DEEPSEEK4_BF16)) or (
            type_name == "F16" and name.startswith("blk.") and name.endswith(DEEPSEEK4_F16_TO_BF16))
    if arch == "deepseek41":
        return name.startswith("blk.") and (name.endswith(DEEPSEEK4_BF16) or name.endswith(DEEPSEEK41_ANY_TO_BF16) or (
            type_name == "F16" and name.endswith(DEEPSEEK41_F16_TO_BF16)))
    if arch in ("glm5-next", "glm5next"):
        # glm5-next has no PLE and no output_hc; its F32 router stays F32 (the runner reads it
        # as F32 by config), so ONLY the listed projections take the BF16 path.
        return name.startswith("blk.") and name.endswith(GLM5NEXT_BF16)
    if arch in ("qwen35moe", "qwen35", "qwen4exp-fast", "laguna", "hy_v4_flash", "inkling2_loop", "inkling2",
                "bailingmoe3", "raon1", "hy_v3", "gigachat4", "gemma4", "deepseek32", "glm-loop", "nemochonk", "muse-glimmer",
                "nemotron_h_moe", "llama"):
        return False
    if name in BF16_OUTPUT:
        return True
    if not name.startswith("blk."):
        return False
    # The existing native PLE key supports Q2_0 only. Other key encodings use the BF16 path.
    return name.endswith(BF16_PROJECTIONS) or (name == "blk.1.ple_key.weight" and type_name != "Q2_0")


def index_shape(shape) -> tuple[int, int]:
    """The (ne0, ne1) the flat index row records for a tensor of GGUF shape `shape`.

    The engine reads packed tensors by BYTE OFFSET and the kernels by their own geometry, so a
    3-D tensor (glm5-next's absorbed MLA projections and conv weights) packs as the 2-D view
    (ne0*ne1, ne2): GGUF lays element (i0, i1, i2) at i0 + ne0*i1 + ne0*ne1*i2, which is exactly
    row (i0 + ne0*i1) of the flattened view - byte-identical, no repacking."""
    if len(shape) >= 3:
        return int(shape[0]) * int(shape[1]), int(shape[2])
    ne0 = int(shape[0])
    return ne0, (int(shape[1]) if len(shape) > 1 else 0)


def bf16_bytes(raw: np.ndarray, type_name: str) -> bytes:
    import gguf_io
    values = gguf_io.dequantize(raw, type_name)
    if not np.isfinite(values).all():
        raise ValueError("cannot convert non-finite weights to BF16")
    # round to nearest even (the halfway cases to the even neighbour), as ggml's conversion
    return gguf_io.to_bf16(values).tobytes()


def f32_bytes(raw: np.ndarray, type_name: str) -> bytes:
    import gguf_io
    values = gguf_io.dequantize(raw, type_name).astype(np.float32)
    if not np.isfinite(values).all():
        raise ValueError("cannot widen non-finite weights to F32")
    return values.tobytes()


class Model:
    """All shards of one model: name -> (GGUFFile, TensorInfo, memmap, shard path)."""

    def __init__(self, first: pathlib.Path, first_wins: bool = False, extra=()):
        import re
        m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", first.name)
        paths = [first]
        if m:
            total = int(m.group(2))
            paths = [first.with_name(first.name[:m.start()] + "-%05d-of-%05d.gguf" % (i, total))
                     for i in range(1, total + 1)]
        missing = [p for p in paths if not p.is_file()]
        if missing and extra:   # (--engram: a shard left undownloaded because it holds only the Engram table)
            print("missing shards skipped, the Engram tables from %s: %s" % (", ".join(map(str, extra)),
                                                                          ", ".join(p.name for p in missing)))
            paths = [p for p in paths if p.is_file()]
            missing = []
        paths += [pathlib.Path(x) for x in extra]   # (another GGUF read after the shards: a separate Engram file)
        missing = [str(p) for p in missing + paths if not p.is_file()]
        if missing:
            raise FileNotFoundError("missing model shards (wait for the download): " + ", ".join(missing))
        self.paths = paths
        self.where = {}
        for p in paths:
            g = G.GGUFFile(p)
            mm = np.memmap(p, dtype=np.uint8, mode="r")
            for t in g.tensors:
                size = t.expected_bytes()
                if t.type_name == "TQ1_0":   # (Loyal 6GB: the engine reads the same trits as PTQ1_0)
                    raise ValueError(f"{p.name}: {t.name} is TQ1_0 - write a PTQ1_0 copy first (tools/tq1_repack.py "
                                     f"--gguf {p.name} --out <stem>-PTQ1_0.gguf: the same values) and pack that")
                if size is None or g.data_start + t.offset + size > mm.size:
                    raise ValueError(f"{p.name}: unsupported or truncated tensor {t.name}")
                if t.name in self.where:
                    if first_wins:   # (a hybrid: shard 1's copy wins - the engine's lookups scan in shard order too)
                        self.shadowed = getattr(self, "shadowed", 0) + 1
                        continue
                    raise ValueError(f"{p.name}: duplicate tensor {t.name}")
                self.where[t.name] = (g, t, mm, p)

    def bytes(self, name) -> np.ndarray:
        g, t, mm, _ = self.where[name]
        return tensor_bytes(mm, g, t)
ROLES = ("gate", "up", "down")
N_EXPERT = 512
ALIGN = 64


def read_index(path: pathlib.Path):
    rows, header = {}, []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            header.append(line)
            continue
        f = line.split()
        rows[f[0]] = f
    return header, rows


def tensor_bytes(mm, g, t) -> np.ndarray:
    n = t.expected_bytes()
    return mm[g.data_start + t.offset: g.data_start + t.offset + n]


def is_expert(name: str) -> bool:
    return name.startswith("blk.") and name.endswith(("_exps.weight",))


def index_standalone(src, out, model: Model, compat_bf16: bool = False, arch: str = "qwen4exp",
                     block_count: int | None = None) -> int:
    """Every non-expert tensor of the model: floats into dense.bin as stored (exact-BF16 F32 routers as BF16),
    quantized ones native-only.

    Fail-closed for glm5-next: a non-expert tensor that is neither float nor on the BF16 upgrade
    list may only pass if GLM5NEXT_NATIVE_OK names it (the Phase-4 native reader's set); anything
    else is a hard error.  The NextN/MTP block (blk.{block_count}.*, the runner skips MTP) is
    dropped from the pack entirely."""
    dropped = 0
    if not compat_bf16:
        for name, (_, t, _, _) in model.where.items():
            if needs_bf16(name, t.type_name, arch) and t.type_name != "BF16" and not (
                    t.type_name == "F32" and name.endswith(ROUTERS) and arch == "qwen4exp"):
                print(f"{name} is {t.type_name}, but the engine requires BF16; use --compat-bf16")
                return 1
    rows, at = [], 0
    served = 0
    converted = []
    ink_pr = arch == "inkling2" and inkling_pr_layout(model)
    if ink_pr:
        print("inkling2: llama.cpp PR #32187's layout - the F32 tensors under master's names and in its form")
    with open(out / "dense.bin", "wb") as fo:
        def put(nm, raw, kind, ne0, ne1):
            nonlocal at
            rows.append([nm, "0", kind, str(at), str(len(raw)), "0", str(len(raw)), str(ne0), str(ne1),
                         "0", "0", "1"] + ["0"] * 7)
            fo.write(raw)
            pad = (-len(raw)) % ALIGN
            fo.write(b"\0" * pad)
            at += len(raw) + pad

        for name, (g, t, mm, _) in model.where.items():
            if is_expert(t.name) or t.name in NOT_IN_PACK or t.name.endswith(NOT_IN_PACK_SUFFIX):
                continue
            if arch == "inkling2" and ink_pr and t.type_name in FLOAT:
                rc = inkling_pr_rewrite(name, t, model, put, converted)
                if rc:
                    return rc
                continue
            if arch == "ernie5_5" and name.startswith("blk.") and name.endswith(
                    ("ffn_gate_inp.weight", "attn_k_b.weight", "attn_v_b.weight")):
                rc = ernie5_rewrite(name, t, model, put, converted)
                if rc:
                    return rc
                continue
            if block_count is not None and name.startswith("blk."):
                il = name.split(".")[1]
                if il.isdigit() and int(il) >= block_count:
                    dropped += 1
                    continue
            # a trailing ne3 of 1 adds no bytes: some converters write glm5-next's conv weights as
            # [4, 1, 8192, 1] instead of [4, 1, 8192], and index_shape packs both as (4, 8192)
            dims = len(t.shape) - (len(t.shape) == 4 and int(t.shape[3]) == 1)
            if arch in ("nemochonk", "muse-glimmer", "nemotron_h_moe", "llama", "qwen4exp"):
                # (the third-party files - llama-quantize's output - write every re-typed tensor with 4 dimensions,
                # [3, 1, 1, 1] for a [3]: the trailing 1s add no bytes and the row records the shape without them)
                while len(t.shape) > 1 and int(t.shape[-1]) == 1:
                    t.shape = list(t.shape)[:-1]
                dims = len(t.shape)
            if dims == 3 and arch == "deepseek41" and "exps" not in name:
                # (ISTA-DASLab's GSQ-RCO builds keep the grouped output LoRA as [4096, 1024, 8], unsloth's as
                # [4096, 8192]: the same bytes - rows of ne0 - so it packs as the 2-D view (ne0, ne1 * ne2))
                t.shape = [int(t.shape[0]), int(t.shape[1]) * int(t.shape[2])]
                dims = 2
            if dims > 2 and not (arch in ("glm5-next", "glm5next", "hy_v4_flash", "bailingmoe3", "raon1",
                                         "gigachat4", "deepseek32", "glm-loop") and dims == 3):
                print("tensor %s has %d dimensions; the index holds two" % (t.name, len(t.shape)))
                return 1
            ne0, ne1 = index_shape(t.shape)
            convert = compat_bf16 and needs_bf16(t.name, t.type_name, arch) and t.type_name != "BF16"
            widen = (compat_bf16 and arch in ("deepseek4", "deepseek41") and t.type_name == "F16" and name.startswith("blk.")
                     and name.endswith(DEEPSEEK4_F16_TO_F32))
            # hy_v4_flash: a tensor a GGUF keeps in F16 (a source-precision conversion) is widened to F32, exactly - the
            # hy4 path reads F32 and BF16 rows, not F16
            widen = widen or (arch == "hy_v4_flash" and t.type_name == "F16")
            # (BF16 too: unsloth's 1017 GGUFs keep indexer.proj in BF16, exact in F32)
            widen_q = (compat_bf16 and arch == "deepseek41" and t.type_name not in ("F32", "F16") and name.startswith("blk.")
                       and name.endswith(DEEPSEEK41_ANY_TO_F32))
            widen_q = widen_q or (arch in ("inkling2_loop", "inkling2") and t.type_name == "Q8_0"
                                  and name.startswith("blk.") and name.endswith(INKLING_Q8_TO_F32))
            # hy_v4_flash: the indexer pooling's matrices (HY4_ANY_TO_F32) the same way (F16 is widened above)
            widen_q = widen_q or (arch == "hy_v4_flash" and t.type_name not in ("F32", "F16") and name.startswith("blk.")
                                  and name.endswith(HY4_ANY_TO_F32))
            # nemochonk: the rows read as F32 (NEMOCHONK_F32) written as F32 whatever the file stores them in
            widen_q = widen_q or (arch == "nemochonk" and t.type_name != "F32" and name.endswith(NEMOCHONK_F32))
            # qwen4exp: the shared expert's scalar gate, a row a layer the engine reads as F32 - some files quantize it
            # (genomechan's Agnes-3.1-Flash GSQ-RCO: Q8_0 / Q6_K, IQ4_XS, Q3_K)
            widen_q = widen_q or (arch == "qwen4exp-fast" and t.type_name not in ("F32", "F16", "BF16") and
                                  name.endswith("ffn_gate_inp_shexp.weight"))
            # nemotron_h_moe: the same for its F32 rows (NEMOTRON_H_F32)
            widen_q = widen_q or (arch == "nemotron_h_moe" and t.type_name != "F32" and name.endswith(NEMOTRON_H_F32))
            # (a BF16 Mamba-2 projection goes into dense.bin as BF16 - NEMOTRON_H_BF16_OK)
            if arch == "nemotron_h_moe" and not widen_q and (
                    t.type_name == "F16" or (t.type_name == "BF16" and not name.endswith(NEMOTRON_H_BF16_OK))):
                print("%s is %s: not one of the tensors the nemotron_h layers read as F32 (NEMOTRON_H_F32), and the "
                      "matrices are served as BF16 or quantized; refusing to pack it silently" % (t.name, t.type_name))
                return 1
            if arch == "nemochonk" and t.type_name == "F16" and not widen_q:
                print("%s is F16: not one of the tensors the nemochonk layers read as F32 (NEMOCHONK_F32), and the "
                      "matrices are served as BF16 or quantized; refusing to pack it silently" % t.name)
                return 1
            if t.type_name in FLOAT or convert or widen_q:
                raw = tensor_bytes(mm, g, t).tobytes()
                if widen_q:
                    raw = f32_bytes(np.frombuffer(raw, dtype=np.uint8), t.type_name)
                    kind = "2"
                    converted.append({"name": t.name, "source_type": t.type_name, "bytes": len(raw), "to": "F32"})
                elif widen:
                    raw = np.frombuffer(raw, dtype=np.float16).astype(np.float32).tobytes()
                    kind = "2"
                    converted.append({"name": t.name, "source_type": t.type_name, "bytes": len(raw), "to": "F32"})
                elif convert:
                    raw = bf16_bytes(np.frombuffer(raw, dtype=np.uint8), t.type_name)
                    kind = "4"
                    converted.append({"name": t.name, "source_type": t.type_name, "bytes": len(raw)})
                else:
                    kind = {"BF16": "4", "F16": "5", "F32": "2"}[t.type_name]
                if not convert and arch == "qwen4exp" and t.type_name == "F32" and t.name.endswith(ROUTERS):
                    u = np.frombuffer(raw, dtype=np.uint32)
                    if np.count_nonzero(u & 0xFFFF):
                        print("router %s is F32 with values that are not BF16; the engine's router is BF16" % t.name)
                        return 1
                    raw = (u >> 16).astype(np.uint16).tobytes()     # the exact BF16 values
                    kind = "4"
                rows.append([t.name, "0", kind, str(at), str(len(raw)), "0", str(len(raw)), str(ne0), str(ne1),
                             "0", "0", "1"] + ["0"] * 7)
                fo.write(raw)
                pad = (-len(raw)) % ALIGN
                fo.write(b"\0" * pad)
                at += len(raw) + pad
            elif arch in ("deepseek4", "deepseek41") and not name.endswith(
                    DEEPSEEK41_NATIVE_OK if arch == "deepseek41" else DEEPSEEK4_NATIVE_OK):
                print("%s is %s: not on the BF16 upgrade list nor the deepseek4 native set "
                      "(DEEPSEEK4_NATIVE_OK); refusing to pack it silently" % (t.name, t.type_name))
                return 1
            elif arch in ("glm5-next", "glm5next") and not name.endswith(GLM5NEXT_NATIVE_OK):
                print("%s is %s: not on the BF16 upgrade list nor the glm5-next native set "
                      "(GLM5NEXT_NATIVE_OK); refusing to pack it silently" % (t.name, t.type_name))
                return 1
            elif arch == "qwen35moe" and not name.endswith(QWEN35MOE_NATIVE_OK):
                print("%s is %s: not on the qwen35moe native set (QWEN35MOE_NATIVE_OK); refusing to pack it "
                      "silently" % (t.name, t.type_name))
                return 1
            elif arch == "qwen35" and not name.endswith(QWEN35_NATIVE_OK):
                print("%s is %s: not on the qwen35 native set (QWEN35_NATIVE_OK); refusing to pack it silently"
                      % (t.name, t.type_name))
                return 1
            elif arch in ("laguna", "hy_v3") and not name.endswith(LAGUNA_NATIVE_OK):
                print("%s is %s: not on the laguna native set (LAGUNA_NATIVE_OK); refusing to pack it silently"
                      % (t.name, t.type_name))
                return 1
            elif arch in ("inkling2_loop", "inkling2") and not name.endswith(INKLING_NATIVE_OK):
                print("%s is %s: not on the inkling native set (INKLING_NATIVE_OK); refusing to pack it silently"
                      % (t.name, t.type_name))
                return 1
            elif arch == "bailingmoe3" and not name.endswith(LING_NATIVE_OK):
                print("%s is %s: not on the bailingmoe3 native set (LING_NATIVE_OK); refusing to pack it silently"
                      % (t.name, t.type_name))
                return 1
            elif arch == "raon1" and not name.endswith(RAON_NATIVE_OK):
                print("%s is %s: not on the raon1 native set (RAON_NATIVE_OK); refusing to pack it silently"
                      % (t.name, t.type_name))
                return 1
            elif arch == "ernie5_5" and not name.endswith(ERNIE5_NATIVE_OK):
                print("%s is %s: not on the ernie5_5 native set (ERNIE5_NATIVE_OK); refusing to pack it silently"
                      % (t.name, t.type_name))
                return 1
            elif arch == "gigachat4" and not name.endswith(GIGA_NATIVE_OK):
                print("%s is %s: not on the gigachat4 native set (GIGA_NATIVE_OK); refusing to pack it silently"
                      % (t.name, t.type_name))
                return 1
            elif arch in ("deepseek32", "glm-loop") and not name.endswith(DS32_NATIVE_OK):
                print("%s is %s: not on the deepseek32 native set (DS32_NATIVE_OK); refusing to pack it silently"
                      % (t.name, t.type_name))
                return 1
            elif arch == "nemochonk" and not name.endswith(NEMOCHONK_NATIVE_OK):
                print("%s is %s: not on the nemochonk native set (NEMOCHONK_NATIVE_OK) nor read as F32 "
                      "(NEMOCHONK_F32); refusing to pack it silently" % (t.name, t.type_name))
                return 1
            elif arch == "nemotron_h_moe" and not name.endswith(NEMOTRON_H_NATIVE_OK):
                print("%s is %s: not on the nemotron_h_moe native set (NEMOTRON_H_NATIVE_OK) nor read as F32 "
                      "(NEMOTRON_H_F32); refusing to pack it silently" % (t.name, t.type_name))
                return 1
            elif arch == "muse-glimmer" and not name.endswith(MUSE_NATIVE_OK):
                print("%s is %s: not on the muse-glimmer native set (MUSE_NATIVE_OK); refusing to pack it silently"
                      % (t.name, t.type_name))
                return 1
            elif arch == "llama" and not name.endswith(LLAMA_NATIVE_OK):
                print("%s is %s: not on the llama native set (LLAMA_NATIVE_OK); refusing to pack it silently"
                      % (t.name, t.type_name))
                return 1
            elif arch == "gemma4" and not name.endswith(GEMMA4_NATIVE_OK):
                print("%s is %s: not on the gemma4 native set (GEMMA4_NATIVE_OK); refusing to pack it silently"
                      % (t.name, t.type_name))
                return 1
            elif arch == "hy_v4_flash" and not name.endswith(HY4_NATIVE_OK):
                print("%s is %s: not on the hy_v4_flash native set (HY4_NATIVE_OK); refusing to pack it silently"
                      % (t.name, t.type_name))
                return 1
            elif arch == "qwen4exp-fast" and not name.endswith(QWEN4EXP_FAST_NATIVE_OK):
                print("%s is %s: not on the qwen4exp fast-path native set (QWEN4EXP_FAST_NATIVE_OK); refusing to "
                      "pack it silently" % (t.name, t.type_name))
                return 1
            else:
                served += 1
                rows.append([t.name, "0", "0", "0", "0", "0", "0", str(ne0), str(ne1), "8", "0", "32"] + ["0"] * 7)
    if arch == "gemma4" and "output.weight" not in model.where and "token_embd.weight" in model.where:
        # (the tied head: a served row the engine resolves to token_embd's bytes - gguf_reader.hpp's alias)
        ne0, ne1 = index_shape(model.where["token_embd.weight"][1].shape)
        served += 1
        rows.append(["output.weight", "0", "0", "0", "0", "0", "0", str(ne0), str(ne1), "8", "0", "32"] + ["0"] * 7)
        print("gemma4: output.weight tied to token_embd.weight (served from its bytes)")
    if dropped and arch == "nemochonk":
        # (nothing to re-pack for the drafter: the engine's load_mtp reads blk.{trunk} from the GGUF the index names)
        print("MTP: blk.%d+ (%d tensors) is not packed - the engine reads the draft block from the GGUF itself "
              "(opt-in: STRATA_NC_MTP=1)" % (block_count, dropped))
    elif dropped:
        print("NextN/MTP: dropped %d tensors of blk.%d+ (the runner skips MTP; re-pack when a "
              "GLM5-Next draft graph exists)" % (dropped, block_count))
    write_index(out, rows, src, served, 0)
    if arch == "nemochonk":
        # what dense.bin holds that the GGUF stores otherwise (none for a file whose F32 rows are F32: no file then)
        note = out / "converted.json"
        if converted:
            note.write_text(json.dumps({"source": str(src), "tensors": converted}, indent=2) + "\n", encoding="utf-8")
            by = {}
            for c in converted:
                k = (c["name"].split(".", 2)[2] if c["name"].startswith("blk.") else c["name"], c["source_type"])
                by[k] = by.get(k, 0) + 1
            print("nemochonk: %d tensors written as F32 (%s)" % (len(converted), ", ".join(
                "%d x %s %s" % (n, k[0], k[1]) for k, n in sorted(by.items()))))
        elif note.exists():
            note.unlink()
    if compat_bf16:
        (out / "compat-bf16.json").write_text(json.dumps({
            "source": str(src), "rounding": "nearest-even", "tensors": converted,
        }, indent=2) + "\n", encoding="utf-8")
        print("compat-bf16: %d tensors, %.2f GiB; expert and PLE table bytes unchanged"
              % (len(converted), sum(t["bytes"] for t in converted) / 2**30))
    return 0


# inkling2 in llama.cpp PR #32187's layout (peasantsmith's Inkling-2-Small IQ2_XXS-mix; the layout Maya's tools write):
# the same model under other names, the short convs' residual and output scale folded into their taps, the full layers'
# dynamic taps pre-scaled and the relative projection stored [d_rel][extent].  The engine's kernels take master's form
# (the one ggml-org's / unsloth's Mini files use): (x_t + sum_j w_j x_{t-3+j} [+ dyn]) * s, s = 1/sqrt(5) (1/3 beside
# dynamic taps), rel_bias [extent][d_rel].  So the F32 tensors are written under master's names in master's form.  The
# fold is f = fp32(w * s) for taps 0..2 and fp32(fp32(w + 1) * s) for the current tap, w the checkpoint's BF16 values;
# the dynamic taps fp32(w * fp32(1/3)).  The unfold takes the BF16 value whose fold gives the file's bytes - checked for
# every element (a tiny current-tap w can have more than one: the nearest to f / s - 1 is taken) - so the engine runs
# the checkpoint's own weights.  The native attn_r keeps its name (the engine reads either)
INKLING_PR_RENAME = {
    "attn_r_clip.weight": "attn_rel_clip.weight", "attn_rel_proj.weight": "attn_rel_bias.weight",
    "attn_res_score.weight": "attn_res_query.weight", "ffn_res_score.weight": "ffn_res_query.weight",
    "output_res_score.weight": "output_res_query.weight", "attn_q_in_norm.weight": "attn_q_inp_norm.weight",
    "attn_k_in_norm.weight": "attn_k_inp_norm.weight", "attn_v_in_norm.weight": "attn_v_inp_norm.weight",
    "shortconv_k.weight": "attn_k_conv.weight", "shortconv_v.weight": "attn_v_conv.weight",
    "shortconv_attn.weight": "attn_post_conv.weight", "shortconv_mlp.weight": "ffn_post_conv.weight",
    "shortconv_k_dyn.weight": "attn_k_conv_proj.weight", "shortconv_v_dyn.weight": "attn_v_conv_proj.weight",
}


def inkling_pr_layout(model: Model) -> bool:
    return "blk.0.shortconv_attn.weight" in model.where


def _bf16_unfold(f: np.ndarray, s: np.float32, plus_one: bool) -> np.ndarray | None:
    """the BF16 values w with fp32(w * s) == f (plus_one: fp32(fp32(w + 1) * s) == f), bit for bit; None if one has none"""
    x = f.astype(np.float64) / np.float64(s) - (1.0 if plus_one else 0.0)
    u = x.astype(np.float32).view(np.uint32).astype(np.uint64)
    base = (((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16).astype(np.int64)

    def fold(w):
        return ((w + np.float32(1)) * s if plus_one else w * s).astype(np.float32)

    out = base.astype(np.uint32).view(np.float32).copy()
    bad = fold(out).view(np.uint32) != f.view(np.uint32)
    if bad.any():   # (the neighbours, nearest first)
        for i in np.flatnonzero(bad):
            hit = None
            for d in sorted(range(-8, 9), key=abs):
                c = np.array([base[i] + (d << 16)], dtype=np.int64).astype(np.uint32).view(np.float32)
                if fold(c).view(np.uint32)[0] == f.view(np.uint32)[i]:
                    hit = c[0]
                    break
            if hit is None:
                return None
            out[i] = hit
    return out


def inkling_pr_rewrite(name, t, model: Model, put, converted) -> int:
    """one F32 tensor of an inkling2 PR #32187 file: master's name and form (INKLING_PR_RENAME above)"""
    if name.startswith("blk."):
        cut = name.index(".", 4) + 1   # "blk.N."
        P, base = name[:cut], name[cut:]
    else:
        P, base = "", name
    new = P + INKLING_PR_RENAME.get(base, base)
    raw = model.bytes(name).tobytes()
    ne0, ne1 = index_shape(t.shape)
    if base not in INKLING_PR_RENAME or base.endswith(("_clip.weight", "_score.weight", "_in_norm.weight")):
        if t.type_name not in FLOAT:
            print("%s is %s: an inkling2 tensor the engine reads as stored must be float" % (name, t.type_name))
            return 1
        put(new, raw, {"BF16": "4", "F16": "5", "F32": "2"}[t.type_name], ne0, ne1)
        return 0
    if t.type_name != "F32":
        print("%s is %s (F32 expected in PR #32187's layout)" % (name, t.type_name))
        return 1
    f = np.frombuffer(raw, dtype=np.float32)
    if base == "attn_rel_proj.weight":   # [d_rel][extent] -> [extent][d_rel]
        w = np.ascontiguousarray(f.reshape(ne1, ne0).T)
        put(new, w.tobytes(), "2", ne1, ne0)
        converted.append({"name": new, "source_type": "F32 " + name, "bytes": len(raw), "to": "F32 transposed"})
        return 0
    full = P + "shortconv_k_dyn.weight" in model.where
    if base.endswith("_dyn.weight"):
        w = _bf16_unfold(f, np.float32(1.0 / 3.0), False)
        what = "dynamic taps x 3"
    else:
        dyn = full and base in ("shortconv_k.weight", "shortconv_v.weight")
        s = np.float32(1.0 / np.sqrt(9.0 if dyn else 5.0))
        if ne0 != 4:
            print("%s: %s (4 taps expected)" % (name, t.shape))
            return 1
        rows = f.reshape(ne1, 4)
        cols = [_bf16_unfold(np.ascontiguousarray(rows[:, j]), s, j == 3) for j in range(4)]
        w = None if any(c is None for c in cols) else np.stack(cols, axis=1).reshape(-1)
        what = "unfolded (residual and scale out)"
    if w is None:
        print("%s: a value with no BF16 tap that folds to it - not the fold this packer knows" % name)
        return 1
    put(new, w.astype(np.float32).tobytes(), "2", ne0, ne1)
    converted.append({"name": new, "source_type": "F32 " + name, "bytes": len(raw), "to": "F32 " + what})
    return 0


def ernie5_rewrite(name, t, model: Model, put, converted) -> int:
    """ernie5_5: the router split into its two matrices (BF16), k_b + v_b joined into our F32 attn_kv_b (see
    ERNIE5_NATIVE_OK above).  v_b is written with k_b; its own row is skipped."""
    import gguf_io
    P = name[: name.rindex(".", 0, name.rindex(".")) + 1]   # "blk.N."
    if name.endswith("ffn_gate_inp.weight"):
        ne0, ne1 = int(t.shape[0]), int(t.shape[1])
        if t.type_name != "F32" or ne1 % 2:
            print("%s: %s %s (F32 [n_embd, 2 x n_expert] expected)" % (name, t.type_name, t.shape))
            return 1
        u = np.frombuffer(model.bytes(name).tobytes(), dtype=np.uint32).reshape(ne1, ne0)
        if np.count_nonzero(u & 0xFFFF):
            print("router %s holds values that are not BF16; the engine's routers are BF16" % name)
            return 1
        b = (u >> 16).astype(np.uint16)
        h = ne1 // 2
        put(name, b[:h].tobytes(), "4", ne0, h)
        put(P + "ffn_gate_inp_1.weight", b[h:].tobytes(), "4", ne0, h)
        converted.append({"name": name, "source_type": "F32", "bytes": int(b.nbytes),
                          "to": "BF16 ffn_gate_inp + ffn_gate_inp_1 (exact)"})
        return 0
    if name.endswith("attn_v_b.weight"):
        return 0
    vn = P + "attn_v_b.weight"
    if vn not in model.where:
        print("%s without %s" % (name, vn))
        return 1
    tv = model.where[vn][1]
    nope, lat, heads = (int(x) for x in t.shape)       # k_b: ne0 nope, ne1 latent, ne2 heads
    lat2, vdim, heads2 = (int(x) for x in tv.shape)    # v_b: ne0 latent, ne1 v, ne2 heads
    if lat != lat2 or heads != heads2:
        print("%s %s / %s %s: the latent or head counts disagree" % (name, t.shape, vn, tv.shape))
        return 1
    k = gguf_io.dequantize(model.bytes(name), t.type_name).astype(np.float32).reshape(heads, lat, nope)
    v = gguf_io.dequantize(model.bytes(vn), tv.type_name).astype(np.float32).reshape(heads, vdim, lat)
    kv = np.concatenate([k.transpose(0, 2, 1), v], axis=1)   # [heads][nope + v][latent]
    if not np.isfinite(kv).all():
        print("%s: non-finite values" % name)
        return 1
    put(P + "attn_kv_b.weight", np.ascontiguousarray(kv).tobytes(), "2", lat, heads * (nope + vdim))
    converted.append({"name": P + "attn_kv_b.weight", "source_type": "%s k_b + %s v_b" % (t.type_name, tv.type_name),
                      "bytes": int(kv.nbytes), "to": "F32 (exact)"})
    return 0


def write_index(out, rows, src, served, n_extra):
    at = 0
    for r in rows:
        r[5] = str(at)
        at += (int(r[6]) + ALIGN - 1) // ALIGN * ALIGN
    with open(out / "index.txt", "w", encoding="utf-8", newline="\n") as fo:
        fo.write("# strata pack index v3 -- generated by tools/iq_pack.py (native experts) from %s\n" % src.name)
        fo.write("# align %d pool %d tensors %d\n" % (ALIGN, at, len(rows)))
        for r in rows:
            fo.write(" ".join(r) + "\n")
    print("index.txt: %d tensors, %d served natively, %d in extra.bin, arena %.2f GiB"
          % (len(rows), served, n_extra, at / 2**30))


def index_from_base(a, src, base, out, g, T, mm) -> int:
    base_src = pathlib.Path(json.loads((base / "manifest.json").read_text(encoding="utf-8"))["source"]["shard1"])
    if not base_src.exists():
        print("cannot find the base pack's shard 1 from its manifest.json")
        return 1
    bg = G.GGUFFile(base_src)
    BT = {t.name: t for t in bg.tensors}
    bmm = np.memmap(base_src, dtype=np.uint8, mode="r")
    header, rows = read_index(base / "index.txt")
    new_rows, extra = [], []
    served = 0
    for name, f in rows.items():
        t, bt = T.get(name), BT.get(name)
        if t is None or bt is None:
            print("tensor %s missing from one of the models" % name)
            return 1
        if t.type_name in FLOAT and bt.type_name in FLOAT:
            if t.type_name != bt.type_name or t.shape != bt.shape or \
                    not np.array_equal(tensor_bytes(mm, g, t), tensor_bytes(bmm, bg, bt)):
                print("float tensor %s differs from the base model; this pack cannot reuse its dense.bin" % name)
                return 1
            new_rows.append(list(f))
        elif t.type_name in FLOAT:
            if t.type_name != "BF16":
                print("unexpected float type %s for %s" % (t.type_name, name))
                return 1
            nbytes = t.expected_bytes()
            off = sum(len(b) + (-len(b)) % ALIGN for b in extra)
            extra.append(tensor_bytes(mm, g, t).tobytes())
            # file 3 = extra.bin, raw BF16 (index kind 4)
            new_rows.append([name, "3", "4", str(off), str(nbytes), "0", str(nbytes), f[7], f[8]] + ["0"] * 10)
        else:
            served += 1
            new_rows.append([name, f[1], "0", "0", "0", "0", "0", f[7], f[8], "8", "0", "32"] + ["0"] * 7)
    write_index(out, new_rows, src, served, len(extra))
    with open(out / "extra.bin", "wb") as fo:
        for b in extra:
            fo.write(b)
            fo.write(b"\0" * ((-len(b)) % ALIGN))
    dense = out / "dense.bin"
    if not dense.exists():
        try:
            os.link(base / "dense.bin", dense)
        except OSError:
            shutil.copyfile(base / "dense.bin", dense)
    if (base / "tokenizer").exists() and not (out / "tokenizer").exists():
        shutil.copytree(base / "tokenizer", out / "tokenizer")
    return 0


def write_vl_bias(out, g, model: Model) -> int:
    """deepseek41: the router bias of the image rows (blk.N.exp_probs_b_vl.bias, n_expert F32 a layer) as one raw
    exp_probs_b_vl.f32 (n_layers x n_expert x 4 bytes, layer order; a layer without one - the hash-routed ones, which
    never use a bias - holds zeros).  The engine reads it for an image request (STRATA_GLM_VL_BIAS names another file).
    A GGUF without it (the converters that drop it) writes nothing, as before."""
    import re
    ids = sorted(int(mo.group(1)) for n in model.where for mo in [re.fullmatch(r"blk\.(\d+)\.exp_probs_b_vl\.bias", n)] if mo)
    if not ids:
        return 0
    n_layers = int(g.metadata.get("deepseek41.block_count", ids[-1] + 1))
    rows = []
    ne = None
    for il in range(n_layers):
        name = "blk.%d.exp_probs_b_vl.bias" % il
        if name not in model.where:
            rows.append(None)
            continue
        v = np.asarray(model.bytes(name)).view(np.float32)
        if ne is None:
            ne = v.size
        if v.size != ne:
            print("deepseek41: %s has %d values, not %d" % (name, v.size, ne))
            return 1
        rows.append(v)
    arr = np.stack([r if r is not None else np.zeros(ne, np.float32) for r in rows]).astype("<f4")
    arr.tofile(out / "exp_probs_b_vl.f32")
    print("deepseek41: exp_probs_b_vl.f32 (%d layers x %d experts; %d layers carry one)" % (n_layers, ne, len(ids)))
    return 0


def write_engram(out, g, model: Model) -> int:
    """deepseek41: what the engine needs to read the Engram rows from the GGUF (worklog 2026-10-18_deepseek41-spec.md
    section 3): engram.txt (the row format, each table's absolute offset and row count, the primes and multipliers)
    and the token map as raw uint32 (engram_token_map.u32; the engine's GGUF reader keeps only an array's first
    items).  Layouts: ds4's (e4m3 + e8m0 rows of 264 bytes), unsloth's original MXFP8 rows (8 scale/code blocks,
    also 264 bytes), llama.cpp's converter (Q8_0 rows of 256, a table a layer) and llama.cpp PR 30817's
    (unsloth: deepseek41.ple.* keys, one per_layer_token_embd table)."""
    m = g.metadata
    p = "deepseek41.engram."
    llama = "deepseek41.block_count" in m
    if not llama and m.get(p + "encoding") != "e4m3_e8m0_32_row264":
        print("deepseek41: engram.encoding %r (only e4m3_e8m0_32_row264 is implemented)" % m.get(p + "encoding"))
        return 1
    # llama.cpp PR 30817 (unsloth's 1017 GGUFs): the hash keys under deepseek41.ple.*, both tables in one
    # per_layer_token_embd.weight (the second table's rows after the first's: offsets run on across both)
    ple = "deepseek41.ple.layers" in m
    if ple:
        q = "deepseek41.ple."
        layers = list(m[q + "layers"])
        primes, mult = list(m[q + "head_vocab_sizes"]), list(m[q + "layer_multipliers"])
        tmap = m[p + "token_map"]
        if int(m.get(q + "heads_per_ngram", 0)) != 8 or int(m.get(q + "ngram_size", 0)) != 4 or \
                int(m.get("deepseek41.embedding_length_per_layer_input", 0)) != 256:
            print("deepseek41: ple heads_per_ngram / ngram_size / embedding_length_per_layer_input are not 8 / 4 / 256")
            return 1
    else:   # (Project Maya's V4.1 GGUFs name the keys engram.layers / head_dim / pad_token_id)
        layers = list(m[p + "layer_ids"] if p + "layer_ids" in m else m[p + "layers"])
        # (ISTA-DASLab's / Strata's layout: the primes, offsets, multipliers and token map as I64 / I32 tensors,
        # [24, 2] / [24, 2] / [4, 2] - a table's values contiguous - and the head shape under deepseek41.engram_*)
        def tens(name, dtype):
            return [int(x) for x in model.bytes(name).view(dtype)] if name in model.where else None
        primes = list(m[p + "primes"]) if p + "primes" in m else tens("engram_primes.weight", np.int64)
        mult = list(m[p + "multipliers"]) if p + "multipliers" in m else tens("engram_multipliers.weight", np.int64)
        tmap = m[p + "token_map"] if p + "token_map" in m else tens("engram_token_map.weight", np.int32)
        if p + "offsets" not in m and "engram_offsets.weight" in model.where:
            m = dict(m)
            m[p + "offsets"] = tens("engram_offsets.weight", np.int64)
            for k in ("head_count", "key_length", "max_ngram_size", "pad_token_id"):
                alt = {"head_count": "deepseek41.engram_n_heads", "key_length": "deepseek41.engram_head_dim",
                       "max_ngram_size": "deepseek41.engram_max_ngram_size",
                       "pad_token_id": "deepseek41.engram_pad_token_id"}[k]
                if p + k not in m and alt in m:
                    m[p + k] = m[alt]
        if primes is None or mult is None or tmap is None:
            print("deepseek41: no Engram primes / multipliers / token map in the metadata or as tensors")
            return 1
    if len(layers) != 2 or len(primes) != 48 or len(mult) != 8:
        print("deepseek41: unexpected engram metadata (layers %d, primes %d, multipliers %d)"
              % (len(layers), len(primes), len(mult)))
        return 1
    if llama and not ple and (int(m.get(p + "head_count", 0)) != 8 or
                              int(m.get(p + "key_length", m.get(p + "head_dim", 0))) != 256 or
                              int(m.get(p + "max_ngram_size", 0)) != 4):
        print("deepseek41: engram head_count / key_length / max_ngram_size are not 8 / 256 / 4")
        return 1
    # the same ple.* metadata with the tables kept per layer (Abiray's convert_ds41_upstream.py:
    # blk.N.engram_embd.weight instead of one per_layer_token_embd) - each table's rows start at its own 0
    split = ple and "per_layer_token_embd.weight" not in model.where and \
        all("blk.%d.engram_embd.weight" % il in model.where for il in layers)
    base = [0, 0]   # (ple: each table's first row in the one tensor)
    if llama:
        offs = list(m["deepseek41.ple.head_offsets" if ple else p + "offsets"])
        if len(offs) != 48:
            print("deepseek41: %d Engram head offsets, not 48" % len(offs))
            return 1
        run = 0
        for k in range(2):
            if not ple:
                run = 0
            base[k] = run
            for c in range(24):
                if int(offs[24 * k + c]) != run:
                    print("deepseek41: the Engram head offsets are not the running sum of the primes")
                    return 1
                run += int(primes[24 * k + c])
    fmt, lines = "row264 264", []
    # the tables as one per_layer_token_embd though the model names a table a layer (another GGUF's copy, --engram):
    # table k's rows begin after the tables before it
    one = not ple and llama and "blk.%d.engram_embd.weight" % layers[0] not in model.where and \
        "per_layer_token_embd.weight" in model.where
    if one or split:   # (split: per-layer tensors, but the ple offsets still run on across both tables)
        base = [sum(int(x) for x in primes[:24 * k]) for k in range(2)]
    for k, il in enumerate(layers):
        name = "per_layer_token_embd.weight" if (ple and not split) or one else "blk.%d.engram_embd.weight" % il
        if name not in model.where:
            print("deepseek41: %s is missing" % name)
            return 1
        gg, t, _, path = model.where[name]
        need = sum(int(x) for x in primes[24 * k:24 * k + 24])
        rows = int(t.shape[1]) - (base[k] if (ple and not split) or one else 0)
        if one:
            rows = min(rows, need) if k == 0 else rows
        mxfp8 = t.type_id == 43 and name == "per_layer_token_embd.weight" and int(t.shape[0]) == 256
        if mxfp8:   # unsloth's original single-file table; type 43 alone also means plain F8_E4M3
            rb = 264
            fmt = "mxfp8 264"
            physical_end = gg.data_start + t.offset + int(t.shape[1]) * rb
            ok = (len(getattr(gg, "tensors", ())) == 1 and rows >= need
                  and physical_end == pathlib.Path(path).stat().st_size)
            ok = ok and (llama or rows == int(m[p + "rows"][k]))
        elif llama or t.type_name != "I8":   # any ggml row type (Q8_0 in the PR's converter, Q2_K in mrfakename's Q2_K,
            # IQ4_NL in unsloth's); the engine decodes with ggml's to_float
            rb = t.expected_bytes() // max(int(t.shape[1]), 1) if t.expected_bytes() else 0
            ok = int(t.shape[0]) == 256 and rows >= need and rb > 0 and rb <= 272
            fmt = "ggml %d %d" % (t.type_id, rb)
            ok = ok and (llama or rows == int(m[p + "rows"][k]))
        else:
            ok = t.type_name == "I8" and int(t.shape[0]) == 264 and rows == need == int(m[p + "rows"][k])
        if not ok:
            print("deepseek41: %s is %s %s for %d rows of buckets" % (name, t.type_name, list(t.shape), need))
            return 1
        if (ple and not split) or one:
            rows = need   # (the first table's rows end where the second's begin)
        lines.append("table %d %d %d %d %s" % (k, il, gg.data_start + t.offset + base[k] * (rb if (ple and not split) or one else 0), rows,
                                               pathlib.Path(path).resolve()))
    lines.insert(0, "format " + fmt)
    lines.append("primes " + " ".join(str(int(x)) for x in primes))
    lines.append("multipliers " + " ".join(str(int(x)) for x in mult))
    lines.append("pad %d" % int(m[p + ("pad_token_id" if ple or p + "pad_id" not in m else "pad_id")]))
    lines.append("vocab %d" % len(tmap))
    (out / "engram.txt").write_text("# deepseek41 Engram: format <name> <row bytes>; table <k> <layer> <abs offset> "
                                    "<rows> <file>\n" + "\n".join(lines) + "\n", encoding="utf-8")
    np.asarray(tmap, dtype=np.int64).astype(np.uint32).tofile(out / "engram_token_map.u32")
    print("deepseek41: engram.txt + engram_token_map.u32 (%d tokens, %s rows); the tables stay in the GGUF"
          % (len(tmap), fmt))
    return 0


def write_hy4_engram(out, g, model: Model) -> int:
    """hy_v4_flash: what the engine needs to read the Engram rows from shard 2 - engram.txt (the row bytes, the table's
    absolute offset and row count, the 4 layers, 3 multipliers a layer, the 64 heads' offsets and primes, the pad id)
    and the normalized-vocabulary map as raw uint32 (engram_token_map.u32)."""
    m = g.metadata
    p = "hy_v4_flash."
    keys = ("ple.layers", "ple.layer_multipliers", "ple.head_offsets", "ple.head_vocab_sizes", "engram.token_map",
            "engram.pad_token_id", "ple.heads_per_ngram", "ple.ngram_size", "embedding_length_per_layer_input")
    miss = [k for k in keys if p + k not in m]
    if miss:
        print("hy_v4_flash: Engram metadata missing: " + ", ".join(miss))
        return 1
    layers = [int(v) for v in m[p + "ple.layers"]]
    mult = [int(v) for v in m[p + "ple.layer_multipliers"]]
    offs = [int(v) for v in m[p + "ple.head_offsets"]]
    sizes = [int(v) for v in m[p + "ple.head_vocab_sizes"]]
    hpn, ng, dim = int(m[p + "ple.heads_per_ngram"]), int(m[p + "ple.ngram_size"]), \
        int(m[p + "embedding_length_per_layer_input"])
    heads = hpn * (ng - 1)
    if len(mult) != ng * len(layers) or len(offs) != heads * len(layers) or len(sizes) != len(offs):
        print("hy_v4_flash: Engram lists of unexpected lengths (layers %d, multipliers %d, offsets %d, sizes %d)"
              % (len(layers), len(mult), len(offs), len(sizes)))
        return 1
    if any(offs[i + 1] != offs[i] + sizes[i] for i in range(len(offs) - 1)):
        print("hy_v4_flash: the Engram head offsets are not the running sum of the head sizes")
        return 1
    name = "per_layer_token_embd.weight"
    if name not in model.where:
        print("hy_v4_flash: %s (the Engram table) is in none of the shards" % name)
        return 1
    gg, t, _, path = model.where[name]
    # the table's row format: whatever shard holds it, in any of the types a converter writes it in (Maya's GGUFs:
    # FP8 E4M3 codes without a scale; llama.cpp-fork GGUFs: IQ4_NL; orcarouter's: Q5_0 / Q5_1; the source precisions); the engine decodes a row
    # of `dim` values from `row bytes` bytes
    formats = {43: ("fp8_e4m3", 1, 1), 20: ("iq4_nl", 32, 18), 8: ("q8_0", 32, 34), 1: ("f16", 1, 2),
               30: ("bf16", 1, 2), 0: ("f32", 1, 4), 6: ("q5_0", 32, 22), 7: ("q5_1", 32, 24)}
    if t.type_id not in formats or int(t.shape[0]) != dim or int(t.shape[1]) < offs[-1] + sizes[-1] or \
            dim % formats[t.type_id][1]:
        print("hy_v4_flash: %s is type %d %s, not rows of %d (FP8 / IQ4_NL / Q5_0 / Q5_1 / Q8_0 / F16 / BF16 / F32) for %d buckets"
              % (name, t.type_id, list(t.shape), dim, offs[-1] + sizes[-1]))
        return 1
    fmt, blk, bb = formats[t.type_id]
    row_bytes = dim // blk * bb
    lines = ["# hy4 Engram: format <type> <values a row> <row bytes>; table <abs offset> <rows> <shard>; layers ...; "
             "mult <layer> <m0..m(n-1)>; head <k> <offset> <size>; pad <id>; ngram <n> <heads_per_ngram>",
             "format %s %d %d" % (fmt, dim, row_bytes),
             "table %d %d %s" % (gg.data_start + t.offset, int(t.shape[1]), path.name),
             "layers " + " ".join(str(v) for v in layers),
             "ngram %d %d" % (ng, hpn),
             "pad %d" % int(m[p + "engram.pad_token_id"])]
    for i, il in enumerate(layers):
        lines.append("mult %d %s" % (il, " ".join(str(v) for v in mult[ng * i: ng * i + ng])))
    for k, (o, s) in enumerate(zip(offs, sizes)):
        lines.append("head %d %d %d" % (k, o, s))
    (out / "engram.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmap = np.asarray(m[p + "engram.token_map"], dtype=np.int64)
    tmap.astype(np.uint32).tofile(out / "engram_token_map.u32")
    print("hy_v4_flash: engram.txt + engram_token_map.u32 (%d tokens, %d rows of %d %s values in %s)"
          % (tmap.size, int(t.shape[1]), dim, fmt, path.name))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True, help="the model's shard 1")
    ap.add_argument("--base", help="optional: a Q2_0 canonical pack whose dense.bin holds the shared float tensors")
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-experts", action="store_true", help="rewrite the index only")
    ap.add_argument("--first-wins", action="store_true",
                    help="a hybrid shard set: a tensor in several shards is taken from the first (e.g. shard 1 = "
                         "another file's dense weights, the rest = the experts' GGUF)")
    ap.add_argument("--engram", help="deepseek41: the GGUF holding the Engram tables when they are not in the shards "
                                     "(blk.N.engram_embd, per_layer_token_embd in unsloth's 1017 shards, or the "
                                     "single-file 1214 MXFP8 table; ambiguous type-43 layouts are refused)")
    ap.add_argument("--compat-bf16", action="store_true",
                    help="dequantize small non-native projections to BF16 for ordinary Qwen4Exp GGUFs "
                         "(rounds weights; leaves experts and the PLE table unchanged)")
    ap.add_argument("--fast", action="store_true",
                    help="qwen4exp: a pack for the fast path (--glm-pack) - nothing converted to BF16")
    ap.add_argument("--experts-bin", action="store_true",
                    help="also write experts.bin (the engine otherwise reads the experts from the GGUF itself)")
    a = ap.parse_args()
    if a.compat_bf16 and a.base:
        ap.error("--compat-bf16 cannot reuse --base dense weights")
    # HF snapshot files are symlinks to hash-named blobs. Keep the shard filename for discovery.
    src = pathlib.Path(a.gguf).absolute()
    base = pathlib.Path(a.base).resolve() if a.base else None
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    g = G.GGUFFile(src)
    mm = np.memmap(src, dtype=np.uint8, mode="r")
    arch = str(g.metadata.get("general.architecture", ""))
    if arch not in ARCHITECTURES:
        print("general.architecture is %r; the packer knows %s" % (arch, " and ".join(ARCHITECTURES)))
        return 1
    # sensenova_loop (SenseNova-Loop-9B): a dense qwen35 whose looped block is stored once (blk.28-51 have no tensors)
    # plus F32 mHC routers - packed exactly as a dense qwen35, its keys under the file's own prefix
    loop_prefix = None
    if arch == "sensenova_loop":
        loop_prefix, arch = "sensenova_loop.", "qwen35"
    if arch == "deepseek4":
        prefix = "deepseek4."
        print("deepseek4: packing for the Glm5Model runner's deepseek4 path (quantized dense served natively)")
    if arch == "deepseek41":
        prefix = "deepseek41."
        print("deepseek41: packing for the Glm5Model runner's deepseek4 path, V4.1 layout (the Engram tables stay "
              "in the GGUF)")
    if arch in ("glm5-next", "glm5next"):
        # two spellings in the wild: llama.cpp's canonical "glm5-next" (llama-arch.cpp L156) and
        # unsloth's "glm5next" - the KV PREFIX follows the same spelling, so it is read per file
        prefix = "glm5-next." if arch == "glm5-next" else "glm5next."
        print("%s: packing for the Glm5Model runner (quantized dense served natively; the driver "
              "gate remains closed until the pack wiring lands - docs/maya/GLM5-FLASH.md §9)" % arch)
    if arch == "laguna":
        prefix = "laguna."
        print("laguna: packing for the Glm5Model runner's qwen35moe path, laguna layers (every dense tensor served as "
              "stored)")
    if arch in ("inkling2_loop", "inkling2"):
        prefix = arch + "."
        print("%s: packing for the Glm5Model runner's qwen35moe path, inkling layers (every dense tensor served as "
              "stored; the fused gate_up experts read in place)" % arch)
    if arch == "bailingmoe3":
        prefix = "bailingmoe3."
        print("bailingmoe3: packing for the Glm5Model runner's qwen35moe path, ling layers (every dense tensor served as "
              "stored; the NextN block dropped)")
    if arch == "hy_v3":
        prefix = "hy_v3."
        print("hy_v3: packing for the Glm5Model runner's qwen35moe path, laguna layers without the output gate (every "
              "dense tensor served as stored)")
    if arch == "raon1":
        prefix = "raon1."
        print("raon1: packing for the Glm5Model runner's qwen35moe path, raon layers (every dense tensor served as "
              "stored)")
    if arch == "gigachat4":
        prefix = "gigachat4."
        print("gigachat4: packing for the Glm5Model runner's qwen35moe path, giga layers (every dense tensor served as "
              "stored; the NextN block dropped)")
    if arch == "deepseek32":
        prefix = "deepseek32."
        print("deepseek32: packing for the Glm5Model runner's qwen35moe path, ds32 layers (every dense tensor served as "
              "stored; the NextN block dropped)")
    if arch == "glm-loop":
        prefix = "glm-loop."
        print("glm-loop: packing for the Glm5Model runner's qwen35moe path, ds32 layers with a looped block (every dense "
              "tensor served as stored)")
    if arch == "gemma4":
        prefix = "gemma4."
        print("gemma4: packing for the Glm5Model runner's qwen35moe path, gemma4 layers (every dense tensor served as "
              "stored; the fused gate_up experts read in place, the head tied to token_embd)")
    if arch == "ernie5_5":
        prefix = "ernie5_5."
        print("ernie5_5: packing for the Glm5Model runner's deepseek4 path, ernie layers (quantized dense served "
              "natively; the router split, k_b / v_b joined into an F32 kv_b)")
    if arch == "hy_v4_flash":
        prefix = "hy_v4_flash."
        print("hy_v4_flash: packing for the Glm5Model runner's hy4 path (every dense tensor served as stored; the "
              "Engram table stays in shard 2)")
    if arch == "nemochonk":
        prefix = "nemochonk."
        print("nemochonk: packing for the Glm5Model runner's qwen35moe path, nemochonk layers (every matrix served as "
              "stored, the F32 rows written as F32; the up/down experts read in place, no gate role; the MTP block "
              "dropped)")
    if arch == "nemotron_h_moe":
        prefix = "nemotron_h_moe."
        print("nemotron_h_moe: packing for the Glm5Model runner's qwen35moe path, nemotron_h layers (every matrix "
              "served as stored, the F32 rows written as F32; the up/down experts read in place, no gate role)")
    if arch == "llama":
        prefix = "llama."
        print("llama: packing for the Glm5Model runner's qwen35moe path, laguna layers as a dense model (every tensor "
              "served as stored)")
    if arch == "muse-glimmer":
        prefix = "muse-glimmer."
        print("muse-glimmer: packing for the Glm5Model runner's qwen35moe path, laguna layers as a dense model (every "
              "matrix served as stored; no experts)")
    if arch == "qwen4exp":
        prefix = "qwen4exp."
    if arch in ("qwen35moe", "qwen35"):
        prefix = loop_prefix or arch + "."
        print("%s: packing for the Glm5Model runner's qwen35moe path (every dense tensor served as stored)" % arch)
    block_count = None
    trunk = None
    if arch in ("glm5-next", "glm5next", "deepseek4", "deepseek41", "qwen35moe", "qwen35", "laguna", "hy_v4_flash",
                "inkling2_loop", "inkling2", "bailingmoe3", "raon1", "hy_v3", "gigachat4", "ernie5_5", "gemma4",
                "deepseek32", "glm-loop", "qwen4exp", "nemochonk", "muse-glimmer", "nemotron_h_moe",
                "llama"):
        bc = g.metadata.get(prefix + "block_count", g.metadata.get(prefix + "num_hidden_layers"))
        if bc is None and arch == "qwen4exp":   # (no NextN block to tell apart: the whole file is the trunk)
            pass
        elif bc is None:
            print("%s: %sblock_count is missing; cannot tell the trunk from the NextN block" % (arch, prefix))
            return 1
        if bc is not None:
            block_count = int(bc)
            # the NextN/MTP layer counts INTO block_count in the wild (unsloth ships 46 with
            # nextn_predict_layers 1): the servable trunk is what is left after subtracting it
            nextn = int(g.metadata.get(prefix + "nextn_predict_layers", 0) or 0)
            trunk = block_count - nextn
            if trunk < 1:
                print("%s: block_count %d - nextn %d leaves no trunk" % (arch, block_count, nextn))
                return 1
    # deepseek41 with the Engram tables in a GGUF of their own (ISTA-DASLab's GSQ-RCO builds, Strata's layout:
    # deepseek41.engram.file names it, beside shard 1): --engram, else that file - or any GGUF holding the same tables,
    # e.g. unsloth's 1017 shard with per_layer_token_embd (the same IQ4_NL bytes: no second 110 GB download)
    extra = []
    eng_file = a.engram or (str(src.parent / str(g.metadata["deepseek41.engram.file"]))
                            if "deepseek41.engram.file" in g.metadata else None)
    # hy_v4_flash the same way (ISTA-DASLab's GSQ-RCO Hy4.1-flash: hy_v4_flash.ple.file names the table's GGUF)
    if eng_file is None and arch == "hy_v4_flash" and "hy_v4_flash.ple.file" in g.metadata:
        eng_file = str(src.parent / pathlib.PurePosixPath(str(g.metadata["hy_v4_flash.ple.file"])).name)
    if eng_file is None and arch == "qwen4exp" and "-of-" in src.name:
        # Qwen4 from unsloth: shard 2 holds only the PLE table (per_layer_token_embd), which its repo also ships once as
        # engram/<model>-engram-<type>.gguf_file - taken in place of a missing shard 2 when it is there; ISTA-DASLab's
        # GSQ-RCO builds ship no shard 2 at all, only ngram/<model>-ngram-<type>.gguf (setup takes the Q8_0)
        import re as _re
        m = _re.search(r"-(\d{5})-of-(\d{5})\.gguf$", src.name)
        if m and not all(src.with_name(src.name[:m.start()] + "-%05d-of-%05d.gguf" % (i, int(m.group(2)))).is_file()
                         for i in range(1, int(m.group(2)) + 1)):
            cands = sorted(src.parent.glob("*engram*.gguf*")) + sorted((src.parent.parent / "engram").glob("*engram*.gguf*"))
            for d in (src.parent, src.parent / "ngram"):   # (beside shard 1, as setup links it, or the repo's folder)
                cands += sorted(d.glob("*-ngram-Q8_0.gguf")) + sorted(d.glob("*-ngram-*.gguf"))
            if cands:
                eng_file = str(cands[0])
    if eng_file:
        if not pathlib.Path(eng_file).is_file():
            print("%s: the Engram tables' file %s is missing (download it, or pass --engram <a GGUF with "
                  "them>)" % (arch, eng_file))
            return 1
        extra.append(eng_file)
        print("%s: the Engram / PLE table from %s" % (arch, eng_file))
    model = Model(src, first_wins=a.first_wins, extra=extra)
    if getattr(model, "shadowed", 0):
        print("first-wins: %d tensors of the later shards shadowed by earlier ones" % model.shadowed)
    if arch == "deepseek4" and trunk is not None and trunk < block_count and \
            "blk.%d.hc_attn_fn.weight" % (block_count - 1) in model.where:
        # antirez's deepseek-v4-gguf (huihui-ai's copies too) says nextn_predict_layers 1 but ships no draft block:
        # the last block has the hyper-connections a NextN block lacks, so it is a trunk layer
        print("%s: nextn_predict_layers %d but blk.%d is a trunk layer (no draft block in the file)"
              % (arch, block_count - trunk, block_count - 1))
        trunk = block_count
    if arch == "inkling2" and int(g.metadata.get("inkling2.num_loops", 1)) > 1:
        # (unsloth's looped layout: block_count counts the layer applications; the file holds the physical layers)
        nl = int(g.metadata["inkling2.num_loops"])
        core = int(g.metadata.get("inkling2.loop.core_end", 18)) - int(g.metadata.get("inkling2.loop.core_start", 6))
        block_count = trunk = block_count - (nl - 1) * core
    if trunk is not None:
        print("%s: block_count %d -> trunk layers 0..%d" % (arch, block_count, trunk - 1))
    T = {n: w[1] for n, w in model.where.items()}
    if len(model.paths) > 1:
        print("model shards: " + ", ".join(p.name for p in model.paths))
    if a.base:
        if any(w[3] != src for w in model.where.values() if not w[1].name in NOT_IN_PACK):
            print("--base needs a model whose tensors are all in shard 1")
            return 1
        rc = index_from_base(a, src, base, out, g, {t.name: t for t in g.tensors}, mm)
    else:
        # --fast (qwen4exp): the fast path's pack - every tensor as the GGUF stores it, the F32 routers too
        rc = index_standalone(src, out, model, a.compat_bf16, "qwen4exp-fast" if a.fast and arch == "qwen4exp" else arch,
                              trunk)
    if rc:
        return rc
    if arch == "deepseek41":
        rc = write_engram(out, g, model) or write_vl_bias(out, g, model)
        if rc:
            return rc
    if arch == "hy_v4_flash":
        rc = write_hy4_engram(out, g, model)
        if rc:
            return rc
    pt = out / "ple_table.txt"
    if arch == "qwen4exp" and "per_layer_token_embd.weight" in model.where:
        # the PLE table's GGUF when it is not one of the -NNNNN-of-MMMMM shards (unsloth's engram/*.gguf_file in place of
        # shard 2): the engine reads its rows from there and does not look for the missing shard
        tp = pathlib.Path(model.where["per_layer_token_embd.weight"][3])
        if tp in model.paths[:1] or "-of-" in tp.name:
            if pt.exists():
                pt.unlink()
        else:
            pt.write_text(os.path.relpath(tp.resolve(), out.resolve()) + "\n", encoding="utf-8")
            print("qwen4exp: ple_table.txt -> %s (the PLE table's rows are read from there)" % tp)
    if not (out / "tokenizer" / "vocab.json").exists() or not (out / "tokenizer" / "chat_template.jinja").exists():
        # (-I passed on: a pack of a downloaded GGUF is run isolated, and so is the exporter that reads the same file)
        subprocess.run([sys.executable] + (["-I"] if sys.flags.isolated else []) +
                       [str(HERE / "strata_tokenizer.py"), "--gguf", str(src), "--out", str(out)],
                       check=True)   # writes <out>/tokenizer/
    if arch == "ernie5_5" and not (out / "tokenizer" / "chat_template.jinja").exists():
        # (Xylolabs' GGUFs carry no template - theirs is a separate file whose BOS the runtime adds): ours, which writes
        # <|ERNIE_MASK|> itself (the pack's tokenizer adds no BOS)
        shutil.copyfile(HERE / "ernie55_chat_template.jinja", out / "tokenizer" / "chat_template.jinja")
        print("ernie5_5: chat template tools/ernie55_chat_template.jinja")

    # ---- the experts (a dense qwen35 has none: native_experts.txt keeps the header the engine reads the shards from;
    # nor has a dense Qwen4 - qwen4exp with blk.N.ffn_gate / ffn_up / ffn_down and no routed experts)
    if arch in ("qwen35", "muse-glimmer", "llama") or (arch == "qwen4exp" and not any(n.endswith("_exps.weight") for n in T)):
        with open(out / "native_experts.txt", "w", encoding="utf-8", newline="\n") as fo:
            fo.write("# strata native experts v3: layer gu_type d_type offset blob_bytes gate_off up_off down_off "
                     "[shard | gate_shard up_shard down_shard] "
                     "(n_expert 0, total 0; absolute offsets in %s, or in the named shard(s) beside it)\n" % src.name)
        print("%s: a dense model - no experts to pack" % arch)
        return 0
    if trunk is not None:
        # the trunk only: the NextN/MTP layer ships its own experts (a full extra layer) and the
        # runner skips MTP - deriving n_layers from the max expert index would pack the NextN
        # layer as a servable layer the driver must never see
        n_layers = trunk
        trunk_experts = [n for n in T if n.endswith("_exps.weight")
                         and n.startswith("blk.") and 0 <= int(n.split(".")[1]) < trunk]
        if not trunk_experts:
            print("%s: no routed experts in the trunk; the pack has nothing to serve" % arch)
            return 1
        dropped_experts = sum(1 for n in T if n.startswith("blk.%d." % trunk) and n.endswith("_exps.weight"))
        if dropped_experts:
            print("%s: %d NextN expert tensors present (blk.%d.*); the trunk keeps layers 0..%d"
                  % (arch, dropped_experts, trunk, trunk - 1))
    else:
        n_layers = 1 + max(int(n.split(".")[1]) for n in T if n.startswith("blk.") and n.endswith("_exps.weight"))
    if arch in ("nemochonk", "nemotron_h_moe"):   # (nemotron_h_moe: the same up / down rows, ReLU^2 without the clamp)
        return nemochonk_experts(out, src, model, T, n_layers)
    # the MoE layers only: the leading dense blocks ship no router and no experts
    if arch in ("glm5-next", "glm5next", "deepseek4", "deepseek41", "qwen35moe", "laguna", "hy_v4_flash", "inkling2_loop",
                "inkling2", "bailingmoe3", "raon1", "gigachat4", "ernie5_5", "gemma4", "deepseek32", "glm-loop"):
        lead = int(g.metadata.get(prefix + "leading_dense_block_count", 0) or 0)
    elif arch == "hy_v3":   # (no leading_dense_block_count: the layers before the first router are dense)
        lead = 0
        while lead < n_layers and "blk.%d.ffn_gate_inp.weight" % lead not in T:
            lead += 1
    else:
        lead = int(g.metadata.get("qwen4exp.leading_dense_block_count", 0) or 0)
    moe_layers = [l for l in range(n_layers) if l >= lead]
    first_moe = moe_layers[0]
    rdiv = 2 if arch == "ernie5_5" else 1   # (ernie5_5: the two routers in one tensor)
    n_expert = int(T["blk.%d.ffn_gate_inp.weight" % first_moe].shape[1]) // rdiv  # router rows = experts kept
    if any(int(T["blk.%d.ffn_gate_inp.weight" % l].shape[1]) // rdiv != n_expert for l in moe_layers):
        print("the routers disagree on the expert count; a per-layer pruned model cannot be packed")
        return 1
    layout, offset = [], 0
    fused = {}   # layer -> the fused gate_up tensor's gate-rows bytes an expert (inkling)
    for l in moe_layers:
        fu = "blk.%d.ffn_gate_up_exps.weight" % l
        if fu in T and "blk.%d.ffn_gate_exps.weight" % l not in T:
            # gate and up in one tensor, an expert's gate rows then its up rows: the two roles are its halves
            t = T[fu]
            half = t.expected_bytes() // n_expert // 2
            if half * 2 * n_expert != t.expected_bytes():
                print("%s: the fused gate_up tensor does not split into two halves an expert" % fu)
                return 1
            ts = [t, t, T["blk.%d.ffn_down_exps.weight" % l]]
            per = [half, half, ts[2].expected_bytes() // n_expert]
            fused[l] = half
            gt = str(t.type_id)
            blob = per[0] + per[1] + per[2]
            layout.append((l, gt, ts[2].type_id, offset, blob, ts))
            offset += blob * n_expert
            continue
        ts = [T["blk.%d.ffn_%s_exps.weight" % (l, r)] for r in ROLES]
        per = [t.expected_bytes() // n_expert for t in ts]
        # gate and up may differ in type (unsloth's UD-IQ1_S Qwen3.8: IQ2_S gate + IQ2_XXS up in 13 layers): the row's
        # gu_type field is then "G,U" and the blob [gate | up | down] has each role at its own size.  A layer whose
        # roles agree writes the one type as before, so every other pack stays byte-identical
        gt = str(ts[0].type_id) if ts[0].type_id == ts[1].type_id else "%d,%d" % (ts[0].type_id, ts[1].type_id)
        blob = per[0] + per[1] + per[2]
        layout.append((l, gt, ts[2].type_id, offset, blob, ts))
        offset += blob * n_expert
    with open(out / "native_experts.txt", "w", encoding="utf-8", newline="\n") as fo:
        straddle = any(len({w[3] for w in (model.where[t.name] for t in ts)}) != 1
                       for _, _, _, _, _, ts in layout)
        version = "v4" if straddle else "v3"
        fo.write("# strata native experts %s: layer gu_type d_type offset blob_bytes gate_off up_off down_off "
                 "[shard | gate_shard up_shard down_shard] "
                 "(n_expert %d, total %d; absolute offsets in %s, or in the named shard(s) beside it)\n"
                 % (version, n_expert, offset, src.name))
        for l, gt, dt, off, blob, ts in layout:
            ws = [model.where[t.name] for t in ts]
            shards = [w[3] for w in ws]
            # each role's offset is absolute in ITS OWN named shard: the data_start of the
            # file that holds the tensor + the tensor's data-section offset.  (Using the
            # gate role's file for every role put layer 25's down 7616 bytes low in the
            # UD-IQ1_S pack: gate/up sat in one shard, down in another.)
            offs = [w[0].data_start + t.offset for w, t in zip(ws, ts)]
            if l in fused:   # (the up role: the fused tensor's gate rows' end)
                offs[1] += fused[l]
            if len(set(shards)) == 1:
                # v3 row: one shard for the whole blob (omitted when it is shard 1)
                line = "%d %s %d %d %d %d %d %d" % (l, gt, dt, off, blob, *offs)
                fo.write(line + ("" if shards[0] == src else " " + shards[0].name) + "\n")
            else:
                # v4 row: the layer straddles shards (a shard boundary inside a layer); each
                # role names its own file - shard 1 by name too: the engine splits the row on
                # whitespace, so an empty name would vanish and shift the others.  The engine
                # reads every role from its own shard (gate_shard / up_shard / down_shard) and
                # checks each offset against that shard's directory at load, so gate and up may
                # sit in different files too (a split by size can cut between them).
                names = [s.name for s in shards]
                fo.write("%d %s %d %d %d %d %d %d %s\n"
                         % (l, gt, dt, off, blob, *offs, " ".join(names)))
    if a.skip_experts or not a.experts_bin:
        if (out / "experts.bin").exists() and not a.experts_bin:
            print("note: %s/experts.bin exists; the engine reads it instead of the GGUF" % out)
        return 0
    if fused:
        print("--experts-bin: a fused gate_up model is read from its GGUF only")
        return 1
    path = out / "experts.bin"
    if path.exists() and path.stat().st_size == offset:
        print("experts.bin exists with the right size; not rewritten")
        return 0
    with open(path, "wb") as fo:
        for l, gt, dt, off, blob, ts in layout:
            parts = [model.bytes(t.name).reshape(n_expert, -1) for t in ts]
            chunk = np.concatenate(parts, axis=1)          # (n_expert, blob): gate | up | down per expert
            assert chunk.shape == (n_expert, blob)
            fo.write(chunk.tobytes())
            if l % 8 == 0:
                print("  layer %2d  %-8s/%-7s blob %8d  at %.2f GiB" % (l, ts[0].type_name if ts[0].type_id == ts[1].type_id
                                                                    else ts[0].type_name + "," + ts[1].type_name,
                                                                    ts[2].type_name, blob,
                                                                        off / 2**30), flush=True)
    print("experts.bin: %d layers, %.2f GiB" % (n_layers, offset / 2**30))
    return 0


def nemochonk_experts(out, src, model: Model, T, n_layers: int) -> int:
    """NemoChonk (Mistral 5): the routed experts are up / down only (relu(16 tanh(x / 16))^2, no gate), in the latent
    width, and the MoE layers sit between GDP / attention layers with no FFN or a dense one - so the rows name each MoE
    layer and the gate role is EMPTY: gate_off = up_off and no gate bytes in the blob [up | down].

    The row's gu_type is the UP type and d_type the down type, each role at its own size in the blob - up and down
    differ in the third-party files (AtomicChat's IQ2_XXS up + Q2_K down, Q4_K up + Q6_K down; ggml-org's IQ2_S up +
    IQ3_S down).  A layer in another shard names it (v3); a layer whose up and down sit in different shards
    (lmstudio-community's MXFP4_MOE cuts between blk.28's down and up) names a shard a role (v4: gate_shard up_shard
    down_shard, the empty gate role under the up role's shard), each offset absolute in its own shard."""
    moe = [l for l in range(n_layers) if "blk.%d.ffn_up_exps.weight" % l in T]
    if not moe:
        print("nemochonk: no routed experts in the trunk")
        return 1
    n_expert = int(T["blk.%d.ffn_gate_inp.weight" % moe[0]].shape[1])
    rows, offset, straddle, types = [], 0, [], {}
    for l in moe:
        if "blk.%d.ffn_gate_exps.weight" % l in T:
            print("nemochonk: blk.%d has a gate expert tensor; this layout has none" % l)
            return 1
        if "blk.%d.ffn_down_exps.weight" % l not in T:
            print("nemochonk: blk.%d has up experts and no down experts" % l)
            return 1
        ts = [T["blk.%d.ffn_up_exps.weight" % l], T["blk.%d.ffn_down_exps.weight" % l]]
        if int(T["blk.%d.ffn_gate_inp.weight" % l].shape[1]) != n_expert:
            print("nemochonk: blk.%d's router disagrees on the expert count" % l)
            return 1
        if any(len(t.shape) < 3 or int(t.shape[2]) != n_expert or any(int(x) != 1 for x in t.shape[3:]) for t in ts):
            print("nemochonk: blk.%d's experts are %s / %s, not [rows, cols, %d experts]"
                  % (l, list(ts[0].shape), list(ts[1].shape), n_expert))
            return 1
        if any(t.type_name in FLOAT for t in ts):
            print("nemochonk: blk.%d's experts are %s / %s; the expert kernels read quantized rows"
                  % (l, ts[0].type_name, ts[1].type_name))
            return 1
        per = [t.expected_bytes() // n_expert for t in ts]
        if any(p * n_expert != t.expected_bytes() for p, t in zip(per, ts)):
            print("nemochonk: blk.%d's experts do not split evenly" % l)
            return 1
        ws = [model.where[t.name] for t in ts]
        shards = [w[3] for w in ws]
        # each role's offset is absolute in ITS OWN shard (the data_start of the file that holds the tensor)
        uo, do = (w[0].data_start + t.offset for w, t in zip(ws, ts))
        blob = per[0] + per[1]
        line = "%d %d %d %d %d %d %d %d" % (l, ts[0].type_id, ts[1].type_id, offset, blob, uo, uo, do)
        if shards[0] != shards[1]:
            straddle.append(l)
            line += " %s %s %s" % (shards[0].name, shards[0].name, shards[1].name)
        elif shards[0] != src:
            line += " " + shards[0].name
        rows.append(line)
        offset += blob * n_expert
        types.setdefault((ts[0].type_name, ts[1].type_name), []).append(l)
    with open(out / "native_experts.txt", "w", encoding="utf-8", newline="\n") as fo:
        fo.write("# strata native experts %s: layer gu_type d_type offset blob_bytes gate_off up_off down_off "
                 "[shard | gate_shard up_shard down_shard] "
                 "(n_expert %d, total %d; absolute offsets in %s, or in the named shard(s) beside it)\n"
                 % ("v4" if straddle else "v3", n_expert, offset, src.name))
        fo.write("# nemochonk: no gate role - gate_off = up_off, the blob is [up | down]\n")
        fo.write("\n".join(rows) + "\n")
    print("nemochonk: %d MoE layers (%s), %d experts, %.2f GiB of experts read in place"
          % (len(moe), ",".join(map(str, moe)), n_expert, offset / 2**30))
    if len(types) > 1 or any(u != d for u, d in types):
        print("nemochonk: expert types up / down: " + "; ".join(
            "%s / %s in %s" % (u, d, ",".join(map(str, ls))) for (u, d), ls in types.items()))
    if straddle:
        print("nemochonk: up and down in different shards in layer(s) %s (v4 rows)" % ",".join(map(str, straddle)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
