"""tools/q4_dflash2_convert.py - Qwen4-35B-A3B's DFlash 2 drafter (RadixArk/Qwen4-35B-A3B-Dflash2, one BF16
model.safetensors + config.json) to the GGUF Abyss's drafter path reads (src/core/dflash2.cu, STRATA_Q4X_DFLASH), with
no llama.cpp, gguf-py, safetensors or torch.

usage: q4_dflash2_convert.py <hf folder> <out.gguf> [--outtype=q8_0|bf16]

The tensor names are the dflash ones Abyss already reads (tools/ink_dflash2_convert.py's table: blk.N.attn_q / _k / _v /
_output, ffn_gate / _up / _down, attn_conv_proj / ffn_conv_proj, attn_conv_base / ffn_conv_base, the norms, fc,
enc.output_norm, output_norm, selector_hidden / _predecessor / _successor).  What differs from Qwen3.8-Flash-Next's
drafter is the layout and the keys:
  * 16 query heads over 2 KV heads of 128 at width 2048, ff 6144, RoPE base 1e7 (the GGUF says so; the engine reads it);
  * dflash.attention.causal true: a block row attends to the context and the block rows up to itself (SGLang's
    AttentionType.DECODER for is_causal), not the whole block;
  * the features: the checkpoint's target_layer_ids [19, 23, 27, 31, 35] are layer OUTPUT ids (SGLang maps a
    DFlash2DraftModel's ids + 1 the same way for its Muse targets), and each tap is the 4 hyper-connection streams' gated
    mix the next layer reads (its attention input), not the streams' mean Flash-Next's drafter reads: dflash.target_layers
    [20, 24, 28, 32, 36] (Abyss's dflash_capture point: the layer the tap enters) and dflash.target_feature
    "layer_input".  Measured on the engine (code prompt, 256 tokens, UD-Q4_K_XL, 7 drafts every step), the drafts kept a
    step: the streams' mean at the ids 1.95, at ids + 1 2.58, one stream 0.41-1.09, the mix at the ids 2.07, the mix at
    ids + 1 3.60 (the author's HumanEval acceptance, greedy, 4.93 = 3.93 kept);
  * no logit softcap (final_logit_softcapping null): score = logit + the selector's correction.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gguf_io as gio  # noqa: E402
from ink_dflash2_convert import SafeTensors, tensors  # noqa: E402

TAPS = [19, 23, 27, 31, 35]   # (the checkpoint's ids: layer outputs)
CAPS = [t + 1 for t in TAPS]   # (the layers they enter: Abyss's capture points)
SOURCE = "RadixArk/Qwen4-35B-A3B-Dflash2"


def check(cfg: dict) -> None:
    dc = cfg.get("dflash_config", {})
    want = {"hidden_size": 2048, "num_hidden_layers": 5, "num_attention_heads": 16, "num_key_value_heads": 2,
            "head_dim": 128, "intermediate_size": 6144, "vocab_size": 248320}
    bad = [k for k, v in want.items() if cfg.get(k) != v]
    if cfg.get("architectures") != ["DFlash2DraftModel"]:
        bad.append("architectures")
    if dc.get("target_layer_ids") != TAPS:
        bad.append("dflash_config.target_layer_ids")
    for k, v in {"block_size": 8, "conv_kernel_size": 2, "conv_group_size": 16, "selector_rank": 256,
                 "selector_top_k": 16, "mask_token_id": 248077}.items():
        if dc.get(k) != v:
            bad.append("dflash_config." + k)
    if dc.get("final_logit_softcapping") is not None or dc.get("output_multiplier", 1.0) != 1.0:
        bad.append("dflash_config.final_logit_softcapping / output_multiplier")
    if cfg.get("sliding_window") != 2048 or not cfg.get("is_causal", False):
        bad.append("sliding_window / is_causal")
    if cfg.get("partial_rotary_factor", 1.0) != 1.0 or cfg.get("use_gemma_norm", False):
        bad.append("partial_rotary_factor / use_gemma_norm")
    if bad:
        raise SystemExit("not Qwen4-35B-A3B's DFlash 2 drafter (config.json: %s)" % ", ".join(bad))


def rope_base(cfg: dict) -> float:
    return float(cfg.get("rope_parameters", {}).get("rope_theta", cfg.get("rope_theta", 10000.0)))


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    flags = dict((a.split("=", 1) + [""])[:2] for a in argv if a.startswith("--"))
    args = [a for a in argv if not a.startswith("--")]
    if len(args) != 2:
        print(__doc__)
        return 2
    src, out = Path(args[0]), Path(args[1])
    wt = {"q8_0": 8, "bf16": 30}.get(flags.get("--outtype", "q8_0").lower())
    if wt is None:
        raise SystemExit("--outtype: q8_0 or bf16")
    cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    check(cfg)
    convert(src, out, cfg, wt)
    return 0


def convert(src: Path, out: Path, cfg: dict, wt: int = 8) -> None:
    """The GGUF from the folder's tensors and its (checked) config.json."""
    dc = cfg["dflash_config"]
    st = SafeTensors(src)
    w = gio.Writer(out, arch="dflash")
    w.add_string("general.name", "Qwen4-35B-A3B-Dflash2")
    w.add_string("general.source.repo", SOURCE)
    rev = src / "REVISION"
    if rev.is_file():
        w.add_string("general.source.revision", rev.read_text(encoding="utf-8").split()[-1])
    a = "dflash."
    w.add_string(a + "target_arch", "qwen4exp")
    w.add_uint32(a + "block_count", cfg["num_hidden_layers"])
    w.add_uint32(a + "embedding_length", cfg["hidden_size"])
    w.add_uint32(a + "feed_forward_length", cfg["intermediate_size"])
    w.add_uint32(a + "attention.head_count", cfg["num_attention_heads"])
    w.add_uint32(a + "attention.head_count_kv", cfg["num_key_value_heads"])
    w.add_uint32(a + "attention.key_length", cfg["head_dim"])
    w.add_uint32(a + "attention.value_length", cfg["head_dim"])
    w.add_float32(a + "attention.layer_norm_rms_epsilon", cfg["rms_norm_eps"])
    w.add_uint32(a + "attention.sliding_window", cfg["sliding_window"])
    w.add_bool(a + "attention.causal", True)
    w.add_float32(a + "rope.freq_base", rope_base(cfg))
    w.add_uint32(a + "rope.dimension_count", cfg["head_dim"])
    w.add_uint32(a + "block_size", dc["block_size"])
    w.add_uint32(a + "conv_kernel_size", dc["conv_kernel_size"])
    w.add_uint32(a + "conv_group_size", dc["conv_group_size"])
    w.add_uint32(a + "selector_rank", dc["selector_rank"])
    w.add_uint32(a + "selector_top_k", dc["selector_top_k"])
    w.add_array(a + "target_layers", CAPS, gio.I32)
    w.add_string(a + "target_feature", "layer_input")
    w.add_uint32("tokenizer.ggml.mask_token_id", dc["mask_token_id"])
    total = 0
    for name, fn, kind in tensors(st, cfg):
        x = fn()
        shape = list(reversed(x.shape))   # (GGUF order: the row length first)
        t = wt if kind == "w" and x.ndim == 2 else 0
        data = gio.quantize(np.ascontiguousarray(x, dtype=np.float32), t)
        w.add_tensor(name, shape, t, data)
        total += data.nbytes
    t0 = time.time()
    w.write()
    print("%s: %d tensors, %.1f MB (%s weights), %.0f s" % (out, len(w.tensors), total / 1e6, gio.type_name(wt),
                                                          time.time() - t0))


if __name__ == "__main__":
    sys.exit(main())
