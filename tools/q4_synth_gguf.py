"""tools/q4_synth_gguf.py - tiny random-weight qwen4exp GGUFs (Qwen4 dense, Qwen4-MoE / Qwen4-Exp) for parity runs.

Qwen4's weights are not public yet; these files give ref/qwen4.py and the engine the same model to agree on.  They use
llama.cpp's qwen4exp tensor names and metadata keys (PR #33626 "model: qwen4": conversion/qwen4exp.py,
src/models/qwen4exp.cpp), so the engine's loader sees what a llama.cpp conversion of Qwen4 will give it:

  * dense: no expert_count key, feed_forward_length, blk.N.ffn_gate / ffn_up / ffn_down (Qwen4 dense);
  * moe:   expert_count / expert_used_count / expert_feed_forward_length, the routed experts, the gated shared expert;
  * --merged: llama.cpp's merged tensors instead of the pairs - hc_{attn,ffn}_down_inject = [down | inject],
    attn_qkv_gate = [qkv | gate] and ssm_beta_alpha = [beta | alpha] on the linear-attention layers (what the converter
    writes by default from an unquantized checkpoint);
  * --ple: an n-gram PLE layer (ple.* keys, per_layer_token_embd with tiny head tables) - for the reference only (the
    engine's PLE kernels are Qwen3.8-Flash-Next's shape);
  * attention.recurrent_layers is always written (llama.cpp writes it from layer_types); --layout picks the pattern.

Shapes are small but legal for Abyss's kernels: n_embd 512 (the indexer's BF16 rows stay BF16 in a pack from 64K values), head_dim 256 with 24 / 2 heads and n_rot 64 and the QSA
indexer at 4 x 128 (top_k 2048) - the shapes the QSA kernels take today - hc 4, hc_lr 64, ssm_state 128.  The big
matrices are Q8_0 (ggml's reference quantizer, tools/gguf_io.py), the norms / conv / gates F32, the indexer BF16, as
in the released Flash-Next GGUFs.  Norm gammas are stored as 1 + w where llama.cpp stores them so; ssm_a = -exp(A_log).

Usage:
    python tools/q4_synth_gguf.py --out q4-dense.gguf --kind dense [--merged] [--layout 2,5] [--seed 1]
    python tools/q4_synth_gguf.py --out q4-moe.gguf --kind moe [--merged] [--ple]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gguf_io as G  # noqa: E402

P = "qwen4exp."
F32, BF16, Q8 = 0, 30, 8

GEOM = dict(n_embd=512, n_vocab=2048, n_head=24, n_head_kv=2, head_dim=256, n_rot=64, hc=4, hc_lr=64,
            idx_heads=4, idx_dim=128, idx_top_k=2048, ratio=4, d_conv=4, ssm_state=128, ssm_k_heads=2, ssm_v_heads=4,
            n_expert=8, n_used=2, n_ff_exp=256, n_ff_shexp=256, n_ff=512, rope_base=1.0e7)


def build(path: Path, kind: str, merged: bool, ple: bool, attn_layers: list[int], n_layers: int, seed: int) -> None:
    g = GEOM
    E, HC, LR = g["n_embd"], g["hc"], g["hc_lr"]
    HE = HC * E
    H, KV, D = g["n_head"], g["n_head_kv"], g["head_dim"]
    S, HK, HV = g["ssm_state"], g["ssm_k_heads"], g["ssm_v_heads"]
    V = HV * S
    C = 2 * HK * S + V
    rng = np.random.default_rng(seed)
    recr = [il not in attn_layers for il in range(n_layers)]

    def w(n_out, n_in, scale=1.0):          # (out, in), ~unit-variance outputs for unit-variance inputs
        return (rng.standard_normal((n_out, n_in)) * scale / np.sqrt(n_in)).astype(np.float32)

    def gain(n, spread=0.1):                # a stored RMS gain (1 + w)
        return (1.0 + rng.standard_normal(n) * spread).astype(np.float32)

    wr = G.Writer(path, "qwen4exp")
    wr.add_string("general.name", "q4-synth-%s%s%s" % (kind, "-merged" if merged else "", "-ple" if ple else ""))
    wr.add_uint32(P + "block_count", n_layers)
    wr.add_uint32(P + "context_length", 262144)
    wr.add_uint32(P + "embedding_length", E)
    wr.add_uint32(P + "attention.head_count", H)
    wr.add_uint32(P + "attention.head_count_kv", KV)
    wr.add_array(P + "rope.dimension_sections", [11, 11, 10, 0], G.I32)
    wr.add_float32(P + "rope.freq_base", g["rope_base"])
    wr.add_float32(P + "attention.layer_norm_rms_epsilon", 1e-6)
    if kind == "moe":
        wr.add_uint32(P + "expert_count", g["n_expert"])
        wr.add_uint32(P + "expert_used_count", g["n_used"])
        wr.add_uint32(P + "expert_feed_forward_length", g["n_ff_exp"])
        wr.add_uint32(P + "expert_shared_feed_forward_length", g["n_ff_shexp"])
    else:
        wr.add_uint32(P + "feed_forward_length", g["n_ff"])
    wr.add_uint32(P + "attention.key_length", D)
    wr.add_uint32(P + "attention.value_length", D)
    wr.add_uint32(P + "ssm.conv_kernel", g["d_conv"])
    wr.add_uint32(P + "ssm.state_size", S)
    wr.add_uint32(P + "ssm.group_count", HK)
    wr.add_uint32(P + "ssm.time_step_rank", HV)
    wr.add_uint32(P + "ssm.inner_size", V)
    wr.add_array(P + "attention.recurrent_layers", recr, G.BOOL)
    wr.add_uint32(P + "full_attention_interval", 4)
    wr.add_uint32(P + "rope.dimension_count", g["n_rot"])
    wr.add_uint32(P + "hyper_connection.count", HC)
    wr.add_uint32(P + "hyper_connection.low_rank", LR)
    wr.add_uint32(P + "attention.indexer.head_count", g["idx_heads"])
    wr.add_uint32(P + "attention.indexer.key_length", g["idx_dim"])
    wr.add_uint32(P + "attention.indexer.top_k", g["idx_top_k"])
    wr.add_array(P + "attention.compress_ratios", [0 if r else g["ratio"] for r in recr], G.I32)
    ple_layer = 1
    if ple:
        if not recr[ple_layer]:
            raise SystemExit("--ple: layer 1 must be a linear-attention layer")
        heads, hpn = 16, 8
        sizes = []
        p = 61
        while len(sizes) < heads:           # small primes as the head tables (the real ones are ~20M rows)
            p += 1
            if all(p % d for d in range(2, int(p ** 0.5) + 1)):
                sizes.append(p)
        offs = list(np.cumsum([0] + sizes[:-1]))
        wr.add_array(P + "ple.layers", [ple_layer], G.I32)
        wr.add_uint32(P + "ple.ngram_size", 3)
        wr.add_uint32(P + "ple.heads_per_ngram", hpn)
        wr.add_uint32(P + "ple.conv_kernel", 4)
        wr.add_uint32(P + "ple.eos_token_id", g["n_vocab"] - 1)
        wr.add_uint32(P + "embedding_length_per_layer_input", E // heads)
        wr.add_array(P + "ple.layer_multipliers", [2 * int(rng.integers(1, 1 << 40)) + 1 for _ in range(3)], G.U64)
        wr.add_array(P + "ple.head_offsets", [int(v) for v in offs], G.U64)
        wr.add_array(P + "ple.head_vocab_sizes", sizes, G.U64)
    wr.add_string("tokenizer.ggml.model", "gpt2")
    wr.add_string("tokenizer.ggml.pre", "qwen35")
    wr.add_array("tokenizer.ggml.tokens", ["<t%d>" % i for i in range(g["n_vocab"])], G.STRING)
    wr.add_array("tokenizer.ggml.token_type", [1] * g["n_vocab"], G.I32)
    wr.add_uint32("tokenizer.ggml.eos_token_id", g["n_vocab"] - 1)

    def add(name, values, t):
        values = np.ascontiguousarray(values, dtype=np.float32)
        wr.add_tensor(name, list(reversed(values.shape)), t, G.quantize(values, t))

    add("token_embd.weight", rng.standard_normal((g["n_vocab"], E)).astype(np.float32), Q8)
    add("output.weight", w(g["n_vocab"], E, 4.0), Q8)
    add("output_hc_norm.weight", gain(HE), F32)
    add("output_hc_down.weight", w(LR, HE, 2.0), Q8)
    add("output_hc_up.weight", w(HE, LR, 2.0), Q8)
    if ple:
        add("per_layer_token_embd.weight",
            rng.standard_normal((int(offs[-1]) + sizes[-1] + 32, E // heads)).astype(np.float32), F32)
    for il in range(n_layers):
        b = "blk.%d." % il
        for h in ("attn", "ffn"):
            add(b + "hc_%s_norm.weight" % h, gain(HE), F32)
            down, inject = w(LR, HE, 2.0), w(HC, HE, 2.0)
            if merged:
                add(b + "hc_%s_down_inject.weight" % h, np.concatenate([down, inject]), Q8)
            else:
                add(b + "hc_%s_down.weight" % h, down, Q8)
                add(b + "hc_%s_inject.weight" % h, inject, F32)
            add(b + "hc_%s_up.weight" % h, w(HE, LR, 2.0), Q8)
        if recr[il]:
            qkv, z = w(C, E), w(V, E)
            beta, alpha = w(HV, E), w(HV, E)
            if merged:
                add(b + "attn_qkv_gate.weight", np.concatenate([qkv, z]), Q8)
                add(b + "ssm_beta_alpha.weight", np.concatenate([beta, alpha]), F32)
            else:
                add(b + "attn_qkv.weight", qkv, Q8)
                add(b + "attn_gate.weight", z, Q8)
                add(b + "ssm_beta.weight", beta, F32)
                add(b + "ssm_alpha.weight", alpha, F32)
            add(b + "ssm_conv1d.weight", (rng.standard_normal((C, g["d_conv"])) * 0.4).astype(np.float32), F32)
            add(b + "ssm_dt.bias", (rng.standard_normal(HV) * 0.5).astype(np.float32), F32)
            add(b + "ssm_a", (-np.exp(rng.uniform(np.log(0.05), np.log(2.0), HV))).astype(np.float32), F32)
            add(b + "ssm_norm.weight", gain(S), F32)
            add(b + "ssm_out.weight", w(E, V), Q8)
            if ple and il == ple_layer:
                add(b + "ple_key.weight", w(HE, E), Q8)
                add(b + "ple_value.weight", w(E, E), Q8)
                add(b + "ple_norm_key.weight", gain(HE), F32)
                add(b + "ple_norm_query.weight", gain(HE), F32)
                add(b + "ple_norm_conv.weight", gain(HE), F32)
                add(b + "ple_conv1d.weight", (rng.standard_normal((HE, 4)) * 0.3).astype(np.float32), F32)
        else:
            add(b + "attn_q.weight", w(H * 2 * D, E), Q8)
            add(b + "attn_k.weight", w(KV * D, E), Q8)
            add(b + "attn_v.weight", w(KV * D, E), Q8)
            add(b + "attn_output.weight", w(E, H * D), Q8)
            add(b + "attn_q_norm.weight", gain(D), F32)
            add(b + "attn_k_norm.weight", gain(D), F32)
            add(b + "indexer.q_proj.weight", w(g["idx_heads"] * g["idx_dim"], E), BF16)
            add(b + "indexer.k_proj.weight", w(g["idx_dim"], E), BF16)
            add(b + "indexer.q_norm.weight", gain(g["idx_dim"]), F32)
            add(b + "indexer.k_norm.weight", gain(g["idx_dim"]), F32)
        if kind == "moe":
            NE, FF, SF = g["n_expert"], g["n_ff_exp"], g["n_ff_shexp"]
            add(b + "ffn_gate_inp.weight", w(NE, E, 2.0), F32)
            add(b + "ffn_gate_exps.weight", np.stack([w(FF, E) for _ in range(NE)]), Q8)
            add(b + "ffn_up_exps.weight", np.stack([w(FF, E) for _ in range(NE)]), Q8)
            add(b + "ffn_down_exps.weight", np.stack([w(E, FF) for _ in range(NE)]), Q8)
            add(b + "ffn_gate_inp_shexp.weight", w(1, E).reshape(E), F32)
            add(b + "ffn_gate_shexp.weight", w(SF, E), Q8)
            add(b + "ffn_up_shexp.weight", w(SF, E), Q8)
            add(b + "ffn_down_shexp.weight", w(E, SF), Q8)
        else:
            FF = g["n_ff"]
            add(b + "ffn_gate.weight", w(FF, E), Q8)
            add(b + "ffn_up.weight", w(FF, E), Q8)
            add(b + "ffn_down.weight", w(E, FF), Q8)
    wr.write()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--kind", choices=("dense", "moe"), required=True)
    ap.add_argument("--merged", action="store_true", help="llama.cpp's merged tensors instead of the pairs")
    ap.add_argument("--ple", action="store_true", help="a PLE layer at layer 1 (reference only)")
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--layout", default=None,
                    help="the attention layers, comma-separated (default: every 4th - 3, 7, ...)")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    attn = [int(v) for v in a.layout.split(",")] if a.layout else [il for il in range(a.layers) if (il + 1) % 4 == 0]
    build(Path(a.out), a.kind, a.merged, a.ple, attn, a.layers, a.seed)
    print("wrote %s (%s%s%s, %d layers, attention at %s)" % (a.out, a.kind, ", merged" if a.merged else "",
                                                            ", PLE" if a.ple else "", a.layers, attn))
    return 0


if __name__ == "__main__":
    sys.exit(main())
