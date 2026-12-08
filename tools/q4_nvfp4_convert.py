"""tools/q4_nvfp4_convert.py - RadixArk's Qwen4-35B-A3B-NVFP4 (NVIDIA ModelOpt, experts-only NVFP4 W4A4 + FP8 PLE
table) from its Hugging Face safetensors to a two-shard qwen4exp GGUF Abyss reads, with no llama.cpp, gguf-py,
safetensors or torch, and without re-quantizing anything.

usage: q4_nvfp4_convert.py <hf folder> <out folder> --meta=<a qwen4exp GGUF of the same model> [--name=<file stem>]
                           [--dense=bf16|q8_0] [--layers=0,1,..] [--check]

  --meta    a GGUF of the same model (ggml-org's Qwen4-35B-A3B Q8_0): its keys and tokenizer are copied (the hparams
            are checked against config.json, the PLE hash keys against the checkpoint's own tensors)
  --check   compare every non-expert tensor written against the --meta file's (BF16 / F32 there: bit for bit; Q8_0
            there: the cosine of the dequantized values) and each layer's first experts' NVFP4 values against the
            --meta file's (Q8_0) - the name map, the transforms and the FP4 nibble order checked, nothing written

What is written (<out>/<name>-00001-of-00002.gguf and -00002-of-00002.gguf):

  * routed experts: ggml's NVFP4 (type 40) - blocks of 64 values = 4 UE4M3 sub-block scales (16 values each: the
    checkpoint's FP8-E4M3 weight_scale bytes, unchanged) + 32 bytes of E2M1 codes (the checkpoint's nibbles, only
    moved: ModelOpt packs values 2k / 2k+1 in byte k's low / high nibble, ggml's sub-block keeps value j and j + 8 in
    byte j) - and the per-expert second-level scale (weight_scale_2, F32) as ffn_{gate,up,down}_exps.scale [n_expert],
    the layout the engine's NVFP4 path reads (magnitudedev's Qwen3.8 NVFP4 GGUF, unsloth's Inkling).  The static
    activation scales (input_scale) are not written: the engine's default multiplies the FP4 weights by 8-bit
    activations, and its FP4-activation opt-in (STRATA_Q4X_FP4ACT) scales each 16 values on the fly.
  * the PLE n-gram table: shard 2, per_layer_token_embd.weight as the checkpoint's FP8-E4M3 codes (GGUF type 43,
    one byte a value, the 128 shards one after the other) and its one F32 scale as the key qwen4exp.ple.table_scale
    (the engine decodes a row as e4m3(code) * scale in float32: lossless, 20.5 GB on the SSD).
  * the shared expert (gate / up / down, 0.24 GB in BF16) and the output head (1.0 GB): Q8_0 - the precision
    changes, as the engine's shared-expert kernels and its head take quantized weights (the bytes equal ggml-org's
    Q8_0 GGUF's).  --dense=q8_0 also writes the attention / delta-net / PLE projections Q8_0 (ggml-org's Q8_0 file's
    types for them): fewer bytes a token, the experts unchanged.
  * everything else as the checkpoint stores it: BF16 matrices as BF16 (the same bits), the norms / A_log / dt_bias /
    conv / router in F32 (BF16 widened: exact; ssm_a = -exp(A_log) and the RMSNorm gammas stored as 1 + w are float32
    values, as every qwen4exp GGUF stores them).  The layout is llama.cpp's qwen4exp (ref/qwen4.py's docstring):
    hc_{attn,ffn}_down_inject = [down | inject], attn_qkv_gate = [qkv | z], ssm_beta_alpha = [beta | alpha], the delta
    net's value heads in the tiled order.
  * not written: the vision tower and the MTP block (the engine runs Qwen4 text-only with n-gram / DFlash 2 drafts).
"""
from __future__ import annotations

import json
import os
import re
import struct
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gguf_io as gio  # noqa: E402

P = "model.language_model."
# the changes of precision: the shared expert's three matrices and the output head go to Q8_0 (ggml's reference
# rounding: byte for byte ggml-org's Q8_0 GGUF's), the types the engine reads there - its shared-expert kernels are fused
# with the router and the routed experts' launches, and its head (decode, verify windows, prompts) takes quantized rows
# only; every other BF16 matrix stays BF16 (--dense=q8_0: all of them Q8_0, ggml-org's Q8_0 layout)
Q8_0_NAMES = ("ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight")


def to_q8_0(name: str, dense_q8: bool) -> bool:
    if name == "output.weight" or (name.startswith("blk.") and name.endswith(Q8_0_NAMES)):
        return True
    # --dense=q8_0: every matrix ggml-org's Q8_0 file stores as Q8_0 (the hyper-connections, delta-net gates, indexer
    # and the conv stay BF16 there too; the token embedding is read a row at a time and stays BF16)
    return dense_q8 and name.startswith("blk.") and name.endswith((
        "attn_qkv_gate.weight", "ssm_out.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight",
        "attn_output.weight", "ple_key.weight", "ple_value.weight"))
F8_E4M3 = 43   # ggml's type id for plain FP8 E4M3 codes (no block scale)


# ------------------------------------------------------------------------------------------------ safetensors
class SafeTensors:
    """name -> (file, dtype, shape, offset, nbytes) of a folder's *.safetensors; bytes via one memmap a file."""

    def __init__(self, folder: Path):
        self.t, self.mm = {}, {}
        for f in sorted(folder.glob("*.safetensors")):
            with open(f, "rb") as h:
                n = struct.unpack("<Q", h.read(8))[0]
                hdr = json.loads(h.read(n))
            base = 8 + n
            for k, v in hdr.items():
                if k == "__metadata__":
                    continue
                a, b = v["data_offsets"]
                self.t[k] = (f, v["dtype"], v["shape"], base + a, b - a)

    def raw(self, name: str) -> np.ndarray:
        f, dt, shape, off, nb = self.t[name]
        if f not in self.mm:
            self.mm[f] = np.memmap(f, dtype=np.uint8, mode="r")
        return self.mm[f][off:off + nb]

    def shape(self, name: str):
        return list(self.t[name][2])

    def bf16_bits(self, name: str) -> np.ndarray:
        assert self.t[name][1] == "BF16", (name, self.t[name][1])
        return np.ascontiguousarray(self.raw(name)).view("<u2").reshape(self.shape(name))

    def f32(self, name: str) -> np.ndarray:
        dt = self.t[name][1]
        r = np.ascontiguousarray(self.raw(name))
        if dt == "BF16":
            return (r.view("<u2").astype(np.uint32) << 16).view(np.float32).reshape(self.shape(name))
        if dt == "F32":
            return r.view("<f4").reshape(self.shape(name)).copy()
        if dt == "I64":
            return r.view("<i8").reshape(self.shape(name)).copy()
        raise ValueError("%s: dtype %s" % (name, dt))


def bf16_to_f32(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32)


# ------------------------------------------------------------------------------------------------ layout
def tiled_v(x: np.ndarray, axis: int, n_k: int, per_k: int, hd: int) -> np.ndarray:
    """Value heads grouped by key head (HF: k0's v0 v1 .., k1's ..) -> llama.cpp's tiled order (v0 of every key head,
    then v1 ..) along `axis` (its size n_k * per_k * hd).  Works on any dtype (BF16 bits move unchanged)."""
    x = np.moveaxis(x, axis, 0)
    rest = x.shape[1:]
    x = x.reshape(n_k, per_k, hd, *rest).swapaxes(0, 1).reshape(n_k * per_k * hd, *rest)
    return np.ascontiguousarray(np.moveaxis(x, 0, axis))


def dense_tensors(st: SafeTensors, cfg: dict):
    """(gguf name, kind, function) for every non-expert tensor: kind 'b' = BF16 bits (numpy order = GGUF shape
    reversed), 'f' = float32 values."""
    nk, nv = cfg["linear_num_key_heads"], cfg["linear_num_value_heads"]
    kd, vd = cfg["linear_key_head_dim"], cfg["linear_value_head_dim"]
    per = nv // nk
    qk = 2 * nk * kd
    ih, idim = cfg["indexer_n_heads"], cfg["indexer_head_dim"]
    one = lambda n: (lambda: 1.0 + st.f32(n))   # noqa: E731  (zero-centred RMSNorm gammas, stored as 1 + w)
    bits = lambda n: (lambda: st.bf16_bits(n))  # noqa: E731
    f32 = lambda n: (lambda: st.f32(n))         # noqa: E731

    yield "token_embd.weight", "b", bits(P + "embed_tokens.weight")
    yield "output.weight", "b", bits("lm_head.weight")
    H = P + "hyper_connection_mixer."
    yield "output_hc_norm.weight", "f", one(H + "hc_norm.weight")
    yield "output_hc_down.weight", "b", bits(H + "input_mix_weight_down.weight")
    yield "output_hc_up.weight", "b", bits(H + "input_mix_weight_up.weight")
    for il, lt in enumerate(cfg["layer_types"]):
        L, B = P + "layers.%d." % il, "blk.%d." % il
        for hn, gn in (("attn_hyper_connection.", "hc_attn_"), ("mlp_hyper_connection.", "hc_ffn_")):
            yield B + gn + "norm.weight", "f", one(L + hn + "hc_norm.weight")
            yield B + gn + "down_inject.weight", "b", (lambda L=L, hn=hn: np.concatenate(
                [st.bf16_bits(L + hn + "input_mix_weight_down.weight"),
                 st.bf16_bits(L + hn + "block_inject_weight.weight")], 0))
            yield B + gn + "up.weight", "b", bits(L + hn + "input_mix_weight_up.weight")
        if lt == "linear_attention":
            A = L + "linear_attn."

            def qkv_gate(A=A):
                w = st.bf16_bits(A + "in_proj_qkv.weight")
                z = st.bf16_bits(A + "in_proj_z.weight")
                return np.concatenate([w[:qk], tiled_v(w[qk:], 0, nk, per, vd), tiled_v(z, 0, nk, per, vd)], 0)

            def conv(A=A):
                w = st.f32(A + "conv1d.weight").reshape(-1, cfg["linear_conv_kernel_dim"])
                return np.concatenate([w[:qk], tiled_v(w[qk:], 0, nk, per, vd)], 0)

            yield B + "attn_qkv_gate.weight", "b", qkv_gate
            yield B + "ssm_beta_alpha.weight", "b", (lambda A=A: np.concatenate(
                [tiled_v(st.bf16_bits(A + "in_proj_b.weight"), 0, nk, per, 1),
                 tiled_v(st.bf16_bits(A + "in_proj_a.weight"), 0, nk, per, 1)], 0))
            yield B + "ssm_conv1d.weight", "f", conv
            yield B + "ssm_dt.bias", "f", (lambda A=A: tiled_v(st.f32(A + "dt_bias"), 0, nk, per, 1))
            # (-exp in float64, rounded once to float32: within 1 ulp of ggml-org's on a few heads)
            yield B + "ssm_a", "f", (lambda A=A: (-np.exp(tiled_v(st.f32(A + "A_log"), 0, nk, per, 1).astype(np.float64)))
                                     .astype(np.float32))
            yield B + "ssm_norm.weight", "f", f32(A + "norm.weight")
            yield B + "ssm_out.weight", "b", (lambda A=A: tiled_v(st.bf16_bits(A + "out_proj.weight"), 1, nk, per, vd))
        else:
            A = L + "self_attn."
            yield B + "attn_q.weight", "b", bits(A + "q_proj.weight")
            yield B + "attn_k.weight", "b", bits(A + "k_proj.weight")
            yield B + "attn_v.weight", "b", bits(A + "v_proj.weight")
            yield B + "attn_output.weight", "b", bits(A + "o_proj.weight")
            yield B + "attn_q_norm.weight", "f", one(A + "q_norm.weight")
            yield B + "attn_k_norm.weight", "f", one(A + "k_norm.weight")
            I = A + "indexer."
            yield B + "indexer.q_proj.weight", "b", (lambda I=I: st.bf16_bits(I + "index_qk_proj.weight")[:ih * idim])
            yield B + "indexer.k_proj.weight", "b", (lambda I=I: st.bf16_bits(I + "index_qk_proj.weight")[ih * idim:])
            yield B + "indexer.q_norm.weight", "f", one(I + "q_layernorm.weight")
            yield B + "indexer.k_norm.weight", "f", one(I + "k_layernorm.weight")
        if il in cfg.get("ple_layer_ids_gguf", []):
            E = L + "ple."
            yield B + "ple_conv1d.weight", "b", (lambda E=E: st.bf16_bits(E + "conv1d.weight").reshape(
                -1, cfg["ple_conv_kernel_size"]))
            yield B + "ple_key.weight", "b", bits(E + "key_proj.weight")
            yield B + "ple_value.weight", "b", bits(E + "value_proj.weight")
            yield B + "ple_norm_conv.weight", "f", one(E + "norm_conv.weight")
            yield B + "ple_norm_key.weight", "f", one(E + "norm_key.weight")
            yield B + "ple_norm_query.weight", "f", one(E + "norm_query.weight")
        M = L + "mlp."
        yield B + "ffn_gate_inp.weight", "f", f32(M + "gate.weight")
        yield B + "ffn_gate_inp_shexp.weight", "f", (lambda M=M: st.f32(M + "shared_expert_gate.weight").reshape(-1))
        yield B + "ffn_gate_shexp.weight", "b", bits(M + "shared_expert.gate_proj.weight")
        yield B + "ffn_up_shexp.weight", "b", bits(M + "shared_expert.up_proj.weight")
        yield B + "ffn_down_shexp.weight", "b", bits(M + "shared_expert.down_proj.weight")


# ------------------------------------------------------------------------------------------------ NVFP4
def nvfp4_blocks(packed: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """ModelOpt NVFP4 rows -> ggml block_nvfp4 rows.  packed: uint8 [rows, n/2] (value 2k in byte k's low nibble,
    2k + 1 in its high one); scale: uint8 [rows, n/16] (FP8 E4M3, one a 16 values).  Returns uint8 [rows, n/64 * 36]:
    per 64 values the 4 scale bytes, then for sub-block s bytes 8s..8s+7 holding value 16s + j (low) and 16s + j + 8
    (high).  Only moves bytes and nibbles."""
    rows, half = packed.shape
    n = half * 2
    assert n % 64 == 0 and scale.shape == (rows, n // 16), (packed.shape, scale.shape)
    codes = np.empty((rows, n), dtype=np.uint8)
    codes[:, 0::2] = packed & 0x0F
    codes[:, 1::2] = packed >> 4
    c = codes.reshape(rows, n // 64, 4, 16)
    qs = (c[..., :8] | (c[..., 8:] << 4)).reshape(rows, n // 64, 32)
    out = np.concatenate([scale.reshape(rows, n // 64, 4), qs], axis=2)
    return out.reshape(rows, (n // 64) * 36)


E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)


def e4m3_lut() -> np.ndarray:
    """FP8 E4M3 (fn) code -> float32 (0x7F / 0xFF: NaN)."""
    out = np.empty(256, dtype=np.float32)
    for c in range(256):
        s = -1.0 if c & 0x80 else 1.0
        e, m = (c >> 3) & 0xF, c & 7
        if e == 15 and m == 7:
            out[c] = np.nan
        elif e == 0:
            out[c] = s * m * 2.0 ** -9
        else:
            out[c] = s * (1 + m / 8.0) * 2.0 ** (e - 7)
    return out


def nvfp4_dequant_ggml(blocks: np.ndarray, n: int, scale2: float) -> np.ndarray:
    """ggml block_nvfp4 rows (uint8 [rows, n/64*36]) -> float32 [rows, n], times the second-level scale."""
    rows = blocks.shape[0]
    b = blocks.reshape(rows, n // 64, 36)
    d = e4m3_lut()[b[..., :4]]                          # [rows, nb, 4]
    qs = b[..., 4:].reshape(rows, n // 64, 4, 8)
    v = np.concatenate([E2M1[qs & 0x0F], E2M1[qs >> 4]], axis=3)   # [rows, nb, 4, 16]
    return (v * d[..., None]).reshape(rows, n) * np.float32(scale2)


class Experts:
    """One layer's routed experts: the NVFP4 blocks of each projection and the per-expert second-level scales."""

    def __init__(self, st: SafeTensors, il: int, n_expert: int):
        self.st, self.il, self.ne = st, il, n_expert
        self.base = P + "layers.%d.mlp.experts." % il
        self._s2 = {}

    def name(self, e, proj, what):
        return "%s%d.%s_proj.%s" % (self.base, e, proj, what)

    def scale2(self, proj: str) -> np.ndarray:
        if proj not in self._s2:
            self._s2[proj] = np.array([float(self.st.f32(self.name(e, proj, "weight_scale_2")).reshape(-1)[0])
                                       for e in range(self.ne)], dtype=np.float32)
        return self._s2[proj]

    def input_scale(self, proj: str) -> np.ndarray:
        return np.array([float(self.st.f32(self.name(e, proj, "input_scale")).reshape(-1)[0]) for e in range(self.ne)],
                        dtype=np.float32)

    def blocks(self, e: int, proj: str) -> np.ndarray:
        w, s = self.name(e, proj, "weight"), self.name(e, proj, "weight_scale")
        assert self.st.t[w][1] == "U8" and self.st.t[s][1] == "F8_E4M3", (self.st.t[w][1], self.st.t[s][1])
        sc = np.ascontiguousarray(self.st.raw(s)).reshape(self.st.shape(s))
        if (sc & 0x80).any() or (sc == 0x7F).any():
            raise ValueError("%s: a negative or NaN block scale" % s)
        pk = np.ascontiguousarray(self.st.raw(w)).reshape(self.st.shape(w))
        return nvfp4_blocks(pk, sc)

    def tensor(self, proj: str) -> np.ndarray:
        return np.concatenate([self.blocks(e, proj).reshape(-1) for e in range(self.ne)])


def meta_tensors(meta) -> list:
    """The --meta GGUF's tensors, from every shard when it is shard 1 of a split (ggml-org's Qwen4-35B-A3B since its
    2026-12-07 upload: shard 1 holds the keys and no tensor, shards 2-3 the tensors): <stem>-0000k-of-0000N.gguf beside
    it.  The keys stay shard 1's."""
    n = int(meta.get("split.count", 1) or 1)
    out = list(meta.tensors)
    if n <= 1:
        return out
    m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", meta.path.name)
    if not m or int(m.group(1)) != 1:
        sys.exit("--meta %s: split.count %d - give shard 1 (<name>-00001-of-%05d.gguf)" % (meta.path, n, n))
    stem = meta.path.name[:m.start()]
    for k in range(2, n + 1):
        sp = meta.path.with_name("%s-%05d-of-%05d.gguf" % (stem, k, n))
        if not sp.is_file():
            sys.exit("--meta: shard %d of %d is missing: %s" % (k, n, sp))
        out += gio.Reader(sp).tensors
    return out


# ------------------------------------------------------------------------------------------------ main
def main() -> int:
    flags = dict((a.split("=", 1) + [""])[:2] for a in sys.argv[1:] if a.startswith("--"))
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 2 or "--meta" not in flags:
        print(__doc__)
        return 2
    hf, out = Path(args[0]), Path(args[1])
    full = json.loads((hf / "config.json").read_text())
    cfg = dict(full["text_config"])
    st = SafeTensors(hf)
    meta = gio.Reader(flags["--meta"])
    mt = {t.name: t for t in meta_tensors(meta)}
    nl, ne = cfg["num_hidden_layers"], cfg["num_experts"]
    hd, ff = cfg["hidden_size"], cfg["moe_intermediate_size"]
    # llama.cpp numbers the PLE layer from 0 as HF does (ple.layers [1] in the GGUF; config.json says [2] - HF counts
    # it 1-based there, its tensors sit under layers.1): take the GGUF's list, check the tensors are there
    ple_layers = [int(x) for x in meta.get("qwen4exp.ple.layers", [])]
    for il in ple_layers:
        if P + "layers.%d.ple.key_proj.weight" % il not in st.t:
            sys.exit("PLE layer %d: no layers.%d.ple.* in the checkpoint" % (il, il))
    cfg["ple_layer_ids_gguf"] = ple_layers
    need = {"qwen4exp.block_count": nl, "qwen4exp.embedding_length": hd,
            "qwen4exp.attention.head_count": cfg["num_attention_heads"],
            "qwen4exp.attention.head_count_kv": cfg["num_key_value_heads"], "qwen4exp.expert_count": ne,
            "qwen4exp.expert_used_count": cfg["num_experts_per_tok"], "qwen4exp.attention.key_length": cfg["head_dim"],
            "qwen4exp.expert_feed_forward_length": ff,
            "qwen4exp.expert_shared_feed_forward_length": cfg["shared_expert_intermediate_size"],
            "qwen4exp.ssm.state_size": cfg["linear_key_head_dim"], "qwen4exp.ssm.group_count": cfg["linear_num_key_heads"],
            "qwen4exp.ssm.time_step_rank": cfg["linear_num_value_heads"],
            "qwen4exp.hyper_connection.count": cfg["hc_count"], "qwen4exp.hyper_connection.low_rank": cfg["hc_lowrank"],
            "qwen4exp.attention.indexer.head_count": cfg["indexer_n_heads"],
            "qwen4exp.attention.indexer.key_length": cfg["indexer_head_dim"],
            "qwen4exp.full_attention_interval": cfg["full_attention_interval"]}
    for k, v in need.items():
        if int(meta.get(k)) != int(v):
            sys.exit("%s: %s in the meta file, %s in config.json" % (k, meta.get(k), v))
    E = P + "layers.%d.ple.ple_embedding." % ple_layers[0]
    for key, src in (("qwen4exp.ple.layer_multipliers", "layer_multipliers"),
                     ("qwen4exp.ple.head_offsets", "ngram_heads_offsets"),
                     ("qwen4exp.ple.head_vocab_sizes", "ngram_heads_vocab_sizes")):
        a = np.array(meta.get(key), dtype=np.int64).reshape(-1)
        b = st.f32(E + src).astype(np.int64).reshape(-1)
        if a.shape != b.shape or (a != b).any():
            sys.exit("%s differs from the checkpoint's %s: %s vs %s" % (key, src, a[:4], b[:4]))
    print("hparams and PLE hash keys match the meta file")

    if "--check" in flags:
        return check(st, cfg, meta, mt, flags)

    out.mkdir(parents=True, exist_ok=True)
    stem = flags.get("--name") or "Qwen4-35B-A3B-NVFP4"
    p1, p2 = out / ("%s-00001-of-00002.gguf" % stem), out / ("%s-00002-of-00002.gguf" % stem)
    t0 = time.time()

    # ---- shard 2: the PLE table, FP8 codes (written first: it does not depend on the rest)
    shards = sorted((k for k in st.t if re.match(re.escape(E) + r"ngram_embedding\.shard_\d+\.weight$", k)),
                    key=lambda k: int(re.search(r"shard_(\d+)", k).group(1)))
    rows = 0
    width = None
    for k in shards:
        if st.t[k][1] != "F8_E4M3":
            sys.exit("%s: %s, not F8_E4M3" % (k, st.t[k][1]))
        r, w_ = st.shape(k)
        width = w_ if width is None else width
        if w_ != width:
            sys.exit("%s: width %d" % (k, w_))
        rows += r
    tab = mt["per_layer_token_embd.weight"]
    if [width, rows] != [int(x) for x in tab.shape]:
        sys.exit("PLE table [%d, %d], the meta file's %s" % (width, rows, tab.shape))
    scale = float(st.f32(E + "ngram_embedding.weight_scale").reshape(-1)[0])
    if not p2.exists() or "--redo-table" in flags:
        w2 = gio.Writer(p2, arch="qwen4exp")
        w2.add_uint32("split.no", 1)
        w2.add_uint32("split.count", 2)
        w2.add_int32("split.tensors.count", 0)   # (fixed below)
        w2.add_float32("qwen4exp.ple.table_scale", scale)
        w2.add_tensor("per_layer_token_embd.weight", [width, rows], F8_E4M3, lambda: None)
        stream_write(w2, {"per_layer_token_embd.weight": shards}, st)
        print("shard 2: %d rows of %d FP8 codes, scale %.9g (%.0f s)" % (rows, width, scale, time.time() - t0),
              flush=True)

    # ---- shard 1: the rest
    w = gio.Writer(p1, arch="qwen4exp")
    skip = {"general.file_type", "general.name", "split.no", "split.count", "split.tensors.count"}
    w.add_string("general.name", "Qwen4 35B A3B NVFP4 (RadixArk, ModelOpt)")
    w.add_uint32("split.no", 0)
    w.add_uint32("split.count", 2)
    w.add_int32("split.tensors.count", 0)
    gio.copy_fields(meta, w, skip=lambda k: k in skip)
    only = set(int(x) for x in flags["--layers"].split(",")) if flags.get("--layers") else None
    dense_q8 = flags.get("--dense", "bf16") == "q8_0"
    for name, kind, fn in dense_tensors(st, cfg):
        m = re.match(r"blk\.(\d+)\.", name)
        if only is not None and m and int(m.group(1)) not in only:
            continue
        ref = mt.get(name)
        if ref is None:
            sys.exit("%s is not in the meta file" % name)
        if kind == "b" and to_q8_0(name, dense_q8):
            arr = bf16_to_f32(fn())
            w.add_tensor(name, [int(x) for x in ref.shape], "Q8_0", gio.quantize(arr.reshape(-1, arr.shape[-1]), 8))
        elif kind == "b":
            arr = fn()
            if list(reversed(arr.shape)) != [int(x) for x in ref.shape][:arr.ndim] and \
                    int(np.prod(arr.shape)) != int(np.prod(ref.shape)):
                sys.exit("%s: shape %s vs the meta file's %s" % (name, list(reversed(arr.shape)), ref.shape))
            w.add_tensor(name, [int(x) for x in ref.shape], "BF16", np.ascontiguousarray(arr).view(np.uint8).reshape(-1))
        else:
            arr = np.ascontiguousarray(fn(), dtype=np.float32)
            if arr.size != int(np.prod(ref.shape)):
                sys.exit("%s: %d values vs the meta file's %s" % (name, arr.size, ref.shape))
            w.add_tensor(name, [int(x) for x in ref.shape], "F32", arr.view(np.uint8).reshape(-1))
    n_diff = 0
    for il in range(nl):
        if only is not None and il not in only:
            continue
        X = Experts(st, il, ne)
        sg, su, sd = X.scale2("gate"), X.scale2("up"), X.scale2("down")
        n_diff += int((sg != su).sum())
        B = "blk.%d." % il
        for proj, n_in, n_out in (("gate", hd, ff), ("up", hd, ff), ("down", ff, hd)):
            w.add_tensor(B + "ffn_%s_exps.weight" % proj, [n_in, n_out, ne], "NVFP4",
                         (lambda X=X, proj=proj, il=il: _timed(X.tensor(proj), il, proj, t0)))
        for proj, s in (("gate", sg), ("up", su), ("down", sd)):
            w.add_tensor(B + "ffn_%s_exps.scale" % proj, [ne], "F32", s.astype(np.float32).view(np.uint8))
    if n_diff:
        print("NOTE: %d experts have gate scale_2 != up scale_2" % n_diff)
    w.kv["split.tensors.count"] = (gio.I32, len(w.tensors), None)
    w.write()
    print("wrote %s (%.1f GB) and %s (%.1f GB) in %.0f s" % (p1, p1.stat().st_size / 1e9, p2, p2.stat().st_size / 1e9,
                                                           time.time() - t0))
    return 0


def _timed(b, il, proj, t0):
    print("  blk.%d %s experts %.0f s" % (il, proj, time.time() - t0), flush=True)
    return b


def stream_write(w: gio.Writer, parts: dict, st: SafeTensors) -> None:
    """Writes a Writer whose tensors are the concatenation of safetensors (parts[name] = their names), streaming
    each part's bytes (no copy of the whole tensor in memory)."""
    w.kv["split.tensors.count"] = (gio.I32, len(w.tensors), None)
    with open(w.path, "wb") as f:
        f.write(w.header_bytes())
        for name, shape, t, _ in w.tensors:
            n = 0
            for k in parts[name]:
                b = st.raw(k)
                for o in range(0, len(b), 1 << 28):
                    f.write(memoryview(np.ascontiguousarray(b[o:o + (1 << 28)])))
                n += len(b)
            if n != gio.nbytes(t, shape):
                raise ValueError("%s: %d bytes for %d" % (name, n, gio.nbytes(t, shape)))
            f.write(b"\0" * ((-n) % w.alignment))


# ------------------------------------------------------------------------------------------------ --check
def check(st, cfg, meta, mt, flags) -> int:
    bad = 0
    only = set(int(x) for x in flags["--layers"].split(",")) if flags.get("--layers") else None
    for name, kind, fn in dense_tensors(st, cfg):
        m = re.match(r"blk\.(\d+)\.", name)
        if only is not None and m and int(m.group(1)) not in only:
            continue
        ref = mt[name]
        try:
            a = fn()
        except KeyError as e:   # (a checkpoint still downloading: what is there is checked)
            print("%-40s not in the checkpoint's files (%s)" % (name, e))
            continue
        a = bf16_to_f32(a) if kind == "b" else np.asarray(a, dtype=np.float32)
        a = a.reshape(-1)
        rv = gio.dequantize(ref.data, ref.type).reshape(-1)
        if ref.type_name in ("BF16", "F32", "F16"):
            same = np.array_equal(a.view(np.uint32), rv.astype(np.float32).view(np.uint32))
            md = float(np.max(np.abs(a - rv)))
            ok = same or md <= 1e-6 * max(1.0, float(np.max(np.abs(rv))))
            print("%-40s %-5s %s (max |d| %.3g)" % (name, ref.type_name, "same bits" if same else
                                                   ("~same" if ok else "DIFFERENT"), md))
        else:
            cos = float(a @ rv / (np.linalg.norm(a) * np.linalg.norm(rv) + 1e-30))
            ok = cos > 0.999
            print("%-40s %-5s cos %.6f%s" % (name, ref.type_name, cos, "" if ok else "  <-- DIFFERENT"))
        bad += not ok
    hd, ff, ne = cfg["hidden_size"], cfg["moe_intermediate_size"], cfg["num_experts"]
    for il in range(cfg["num_hidden_layers"]):
        if only is not None and il not in only:
            continue
        X = Experts(st, il, ne)
        for proj, n_in, n_out in (("gate", hd, ff), ("up", hd, ff), ("down", ff, hd)):
            ref = mt["blk.%d.ffn_%s_exps.weight" % (il, proj)]
            rb = gio.row_bytes(ref.type, n_in)
            s2 = X.scale2(proj)
            for e in (0, 1, ne - 1):
                v = nvfp4_dequant_ggml(X.blocks(e, proj), n_in, s2[e]).reshape(-1)
                r = gio.dequantize(ref.data[e * n_out * rb:(e + 1) * n_out * rb], ref.type).reshape(-1)
                cos = float(v @ r / (np.linalg.norm(v) * np.linalg.norm(r) + 1e-30))
                ok = cos > 0.98
                bad += not ok
                print("blk.%d.ffn_%s_exps[%d] NVFP4 vs %s cos %.5f%s" % (il, proj, e, ref.type_name, cos,
                                                                       "" if ok else "  <-- DIFFERENT"))
        sg, su = X.scale2("gate"), X.scale2("up")
        print("blk.%d scale_2 gate==up for %d/%d experts; input_scale gate/up/down e0 %.4g %.4g %.4g" % (
            il, int((sg == su).sum()), ne, X.input_scale("gate")[0], X.input_scale("up")[0], X.input_scale("down")[0]))
    # the PLE table: a few rows against the meta file's
    E = P + "layers.%d.ple.ple_embedding." % cfg["ple_layer_ids_gguf"][0]
    shards = sorted((k for k in st.t if re.match(re.escape(E) + r"ngram_embedding\.shard_\d+\.weight$", k)),
                    key=lambda k: int(re.search(r"shard_(\d+)", k).group(1)))
    scale = float(st.f32(E + "ngram_embedding.weight_scale").reshape(-1)[0])
    tab = mt["per_layer_token_embd.weight"]
    width = int(tab.shape[0])
    rb = gio.row_bytes(tab.type, width)
    lut = e4m3_lut()
    row0 = 0
    for k in shards:
        n = st.shape(k)[0]
        if k.endswith(("shard_0.weight", "shard_1.weight", "shard_64.weight", "shard_127.weight")):
            raw = st.raw(k)
            for r in (0, 1, n // 2, n - 1):
                v = lut[np.asarray(raw[r * width:(r + 1) * width])] * np.float32(scale)
                g = row0 + r
                ref = gio.dequantize(tab.data[g * rb:(g + 1) * rb], tab.type).reshape(-1)
                cos = float(v @ ref / (np.linalg.norm(v) * np.linalg.norm(ref) + 1e-30)) if np.any(v) else \
                    (1.0 if not np.any(ref) else 0.0)
                ok = cos > 0.999
                bad += not ok
                print("PLE row %d (%s row %d) cos %.6f%s" % (g, k.split(".")[-2], r, cos, "" if ok else "  <-- DIFFERENT"))
        row0 += n
    print("PLE scale %.9g, %d shards, %d rows" % (scale, len(shards), row0))
    print("check: %d mismatches" % bad)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
