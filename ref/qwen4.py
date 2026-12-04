"""ref/qwen4.py - a Qwen4 / Qwen4-MoE / Qwen4-Exp (GGUF arch qwen4exp) reference forward pass in numpy.

Written for Abyss from the model definitions in transformers (models/qwen4, qwen4_moe, qwen4_exp: the classes
Qwen4ExpText{RMSNorm,RMSNormGated,GatedDeltaNet,QSAIndexer,Attention,MLP,SparseMoeBlock,GatedResidual,
NGramEmbedding,PLELayer,DecoderLayer,Model}) - read to understand the semantics, not transcribed - and run on a GGUF in
llama.cpp's qwen4exp layout (PR #33626 "model: qwen4": conversion/qwen4exp.py, conversion/qwen.py).  Same weights,
float64 numpy arithmetic, no fusion: the yardstick the engine's token path is compared to.

The three models are one graph:
  * Qwen4-Exp (Qwen3.8-Flash-Next): MoE FFN, PLE n-gram embeddings on the layers in ple.layers;
  * Qwen4-MoE: the same graph (other defaults only: the indexer's shape);
  * Qwen4 (dense): a SwiGLU FFN (blk.N.ffn_gate / ffn_up / ffn_down, feed_forward_length) in place of the MoE, no
    PLE.  llama.cpp writes it under the same arch name; no expert_count key is what says "dense".

What a token does (text only: the three M-RoPE planes are the token's position, so the interleaved M-RoPE is plain
NEOX RoPE over the first rope.dimension_count dims of a head):
  * R = the token's embedding copied into hc streams (hc x n_embd)
  * per layer: [PLE: R += ple(R, token history)] ->
      mix_a: xn = per-stream RMS(R) * w; lo = silu(down . xn / hc); x = mean_c xn_c * sigmoid(up . lo)_c;
             inj = 2 sigmoid(inject . xn / hc)
      y = mixer(x): a gated delta net (linear layers) or gated QSA attention (the others)
      R = R + inj_c * y (each stream)
      mix_f (the same with the FFN's weights) -> y = MoE(x) or SwiGLU(x) -> R = R + inj_c * y
  * head: the output mixer (mix without inject) -> output . x (no separate final norm)

The GGUF layout (what the converter did to the HF tensors, so the reference reads them as stored):
  * RMSNorm gammas are stored as 1 + w (hc_*_norm, attn_q/k_norm, indexer.q/k_norm, output_hc_norm, ple_norm_*);
    the GDN gated norm (ssm_norm) is stored as w;
  * ssm_a = -exp(A_log); ssm_dt.bias = dt_bias; ssm_conv1d = (conv_dim, d_conv);
  * the delta net's value heads are in llama.cpp's TILED order (value head j reads key head j % n_k_heads) in
    attn_qkv's v rows, attn_gate, ssm_alpha / ssm_beta, ssm_a / ssm_dt and ssm_out's columns - a permutation of HF's
    grouped order applied consistently, so computing in the tiled order is the HF math;
  * attn_q holds [q | gate] per head (head_dim each); indexer.q_proj / k_proj are index_qk_proj's two parts;
  * merged tensors (written by default from unquantized checkpoints): hc_{attn,ffn}_down_inject = [down | inject],
    attn_qkv_gate = [qkv | gate] and ssm_beta_alpha = [beta | alpha] (rows) - split here.

The GDN output gate: HF applies output_gate_type (default hidden_act = silu); llama.cpp's qwen4exp graph and Abyss
apply sigmoid (Qwen3.8-Flash-Next's).  The GGUF has no key for it: --gdn-gate picks (default sigmoid).

Usage:
    python ref/qwen4.py MODEL.gguf --tokens 1,2,3 [--gdn-gate sigmoid|silu] [--logits OUT.npy]
        [--ref-dump OUT.f32 --score-from C]       # log-softmax rows in STRATA_GLM_SCORE_DUMP's layout
        [--compare ENGINE_DUMP.f32 --score-from C] # KL / max |diff| per position against the engine's dump
"""
from __future__ import annotations

import argparse
import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "tools"))
import gguf_io  # noqa: E402

F64 = np.float64
P = "qwen4exp."


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def silu(x):
    return x * sigmoid(x)


def softplus(x):
    return np.where(x > 20.0, x, np.log1p(np.exp(np.minimum(x, 20.0))))


def rms(x, w, eps):
    """RMS over the last axis, times w (w already 1 + gamma where the GGUF stores it so)."""
    y = x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + eps)
    return y if w is None else y * w


def rope_neox(x, pos, n_rot, base):
    """NEOX RoPE on the first n_rot dims of the last axis (rotate_half over those dims), position pos."""
    half = n_rot // 2
    inv = 1.0 / (base ** (np.arange(0, n_rot, 2, dtype=F64) / n_rot))
    ang = pos * inv
    c, s = np.cos(ang), np.sin(ang)
    out = x.copy()
    a, b = x[..., :half], x[..., half:n_rot]
    out[..., :half] = a * c - b * s
    out[..., half:n_rot] = b * c + a * s
    return out


class Qwen4Ref:
    def __init__(self, path: str, gdn_gate: str = "sigmoid", table: str | None = None):
        self.r = gguf_io.Reader(path)
        # the PLE table's GGUF when it is not in this file (unsloth's shard 2 or its engram/*.gguf_file)
        self.tab_r = gguf_io.Reader(table) if table else self.r
        g = self.r.get
        if g("general.architecture") != "qwen4exp":
            raise ValueError("%s: arch %r, not qwen4exp" % (path, g("general.architecture")))
        num = lambda k, d=None: g(P + k, d)  # noqa: E731
        self.E = int(num("embedding_length"))
        self.L = int(num("block_count"))
        self.n_head = int(num("attention.head_count"))
        self.n_kv = int(num("attention.head_count_kv"))
        self.D = int(num("attention.key_length"))
        self.eps = float(num("attention.layer_norm_rms_epsilon", 1e-6))
        self.n_rot = int(num("rope.dimension_count"))
        self.base = float(num("rope.freq_base", 1e7))
        self.hc = int(num("hyper_connection.count"))
        self.hc_lr = int(num("hyper_connection.low_rank"))
        self.idx_heads = int(num("attention.indexer.head_count"))
        self.idx_dim = int(num("attention.indexer.key_length"))
        self.idx_top_k = int(num("attention.indexer.top_k"))
        ratios = num("attention.compress_ratios")
        self.ratio = int(max(ratios)) if ratios is not None and max(ratios) > 0 else 4
        rec = num("attention.recurrent_layers")
        if rec is not None:
            self.recr = [bool(v) for v in rec][: self.L]
        else:
            every = int(num("full_attention_interval", 4))
            self.recr = [(il + 1) % every != 0 for il in range(self.L)]
        self.d_conv = int(num("ssm.conv_kernel"))
        self.S = int(num("ssm.state_size"))
        self.HK = int(num("ssm.group_count"))
        self.HV = int(num("ssm.time_step_rank"))
        self.V = self.HV * self.S
        self.C = 2 * self.HK * self.S + self.V
        self.moe = num("expert_count") is not None and int(num("expert_count")) > 0
        if self.moe:
            self.n_exp = int(num("expert_count"))
            self.n_used = int(num("expert_used_count"))
            self.norm_topk = bool(num("expert_weights_norm", True))
        else:
            self.n_ff = int(num("feed_forward_length"))
        self.ple_layers = [int(v) for v in (num("ple.layers") or [])]
        if self.ple_layers:
            self.ngram = int(num("ple.ngram_size"))
            self.ple_hpn = int(num("ple.heads_per_ngram"))
            self.ple_k = int(num("ple.conv_kernel"))
            self.ple_eos = int(num("ple.eos_token_id"))
            self.ple_mult = [int(v) for v in num("ple.layer_multipliers")]
            self.ple_off = [int(v) for v in num("ple.head_offsets")]
            self.ple_size = [int(v) for v in num("ple.head_vocab_sizes")]
            if len(self.ple_layers) != 1:
                # each PLE layer hashes with its own multipliers / head ranges (ple_layer_index); the file carries
                # one set, as llama.cpp's loader reads it
                raise ValueError("more than one PLE layer: the GGUF's single multiplier set does not cover it")
        if gdn_gate not in ("sigmoid", "silu"):
            raise ValueError("--gdn-gate: sigmoid or silu")
        self.gdn_gate = sigmoid if gdn_gate == "sigmoid" else silu
        self._cache: dict[str, np.ndarray] = {}

    # ---- weights: (out, in) float64, y = W @ x
    def has(self, name: str) -> bool:
        return name in self.r.by_name

    def t(self, name: str) -> np.ndarray:
        if name not in self._cache:
            t = self.r.by_name[name]
            v = gguf_io.dequantize_any(np.asarray(t.data), t.type).astype(F64)
            self._cache[name] = v.reshape(tuple(reversed(t.shape)))
        return self._cache[name]

    def lt(self, il: int, base: str) -> np.ndarray:
        return self.t("blk.%d.%s" % (il, base))

    def pair(self, il: int, merged: str, a: str, b: str, n_a: int):
        """The two halves of a merged [a | b] tensor (rows), or the two separate tensors."""
        name = "blk.%d.%s.weight" % (il, merged)
        if self.has(name):
            w = self.t(name)
            return w[:n_a], w[n_a:]
        return self.lt(il, a + ".weight"), self.lt(il, b + ".weight")

    def expert(self, il: int, base: str, e: int) -> np.ndarray:
        """One routed expert's (out, in) matrix, read out of the stacked tensor alone (a real model's 256 experts a
        layer are not dequantized whole, nor kept)."""
        name = "blk.%d.%s" % (il, base)
        if name in self._cache:
            return self._cache[name][e]
        t = self.r.by_name[name]
        n_e = int(t.shape[2])
        if n_e <= 16:                                   # (a synthetic model: whole and cached, as before)
            return self.lt(il, base)[e]
        per = t.nbytes // n_e
        raw = np.asarray(t.data[e * per:(e + 1) * per])
        return gguf_io.dequantize_any(raw, t.type).astype(F64).reshape(int(t.shape[1]), int(t.shape[0]))

    def row(self, name: str, r: int) -> np.ndarray:
        """Row r of a 2-D tensor (the token embedding), without dequantizing the rest."""
        if name in self._cache:
            return self._cache[name][r]
        t = self.r.by_name[name]
        rb = gguf_io.row_bytes(t.type, int(t.shape[0]))
        return gguf_io.dequantize_any(np.asarray(t.data[r * rb:(r + 1) * rb]), t.type).astype(F64)

    # ---- the hyper-connection mixer (GatedResidual): returns x (E), inj (hc) or None
    def mix(self, R, norm, down, up, inject):
        hc, E = self.hc, self.E
        xn = rms(R, norm.reshape(hc, E), self.eps)                       # per-stream RMS, (1 + w) as stored
        flat = xn.reshape(hc * E)
        lo = silu((down @ flat) / hc)
        gate = sigmoid(up @ lo).reshape(hc, E)
        x = (gate * xn).mean(axis=0)
        inj = None if inject is None else 2.0 * sigmoid((inject @ flat) / hc)
        return x, inj

    def mix_layer(self, il, which, R):
        n = "hc_%s_" % which
        down, inject = self.pair(il, n + "down_inject", n + "down", n + "inject", self.hc_lr)
        return self.mix(R, self.lt(il, n + "norm.weight"), down, self.lt(il, n + "up.weight"), inject)

    # ---- the gated delta net (one token, recurrent form)
    def gdn(self, il, x, st):
        S, HK, HV, V, C = self.S, self.HK, self.HV, self.V, self.C
        wqkv, wz = self.pair(il, "attn_qkv_gate", "attn_qkv", "attn_gate", C)
        wb, wa = self.pair(il, "ssm_beta_alpha", "ssm_beta", "ssm_alpha", HV)
        qkv = wqkv @ x
        z = (wz @ x).reshape(HV, S)
        beta = sigmoid(wb @ x)
        a = wa @ x
        g = self.lt(il, "ssm_a") * softplus(a + self.lt(il, "ssm_dt.bias"))   # ssm_a = -exp(A_log)
        # the causal depthwise conv over the last d_conv inputs (zeros before the start), then silu
        hist = st["conv"]                                                   # (d_conv - 1, C)
        win = np.concatenate([hist, qkv[None, :]], axis=0)                  # (d_conv, C), oldest first
        st["conv"] = win[1:]
        w = self.lt(il, "ssm_conv1d.weight")                                # (C, d_conv)
        h = silu((win * w.T).sum(axis=0))
        q = h[: HK * S].reshape(HK, S)
        k = h[HK * S: 2 * HK * S].reshape(HK, S)
        v = h[2 * HK * S:].reshape(HV, S)
        q = q / np.sqrt((q * q).sum(axis=-1, keepdims=True) + 1e-6) / math.sqrt(S)
        k = k / np.sqrt((k * k).sum(axis=-1, keepdims=True) + 1e-6)
        out = np.empty((HV, S))
        Sst = st["state"]                                                   # (HV, S_k, S_v)
        for j in range(HV):
            kj, qj = k[j % HK], q[j % HK]                                   # tiled value-head order
            Sj = Sst[j] * math.exp(g[j])
            delta = (v[j] - kj @ Sj) * beta[j]
            Sj = Sj + np.outer(kj, delta)
            Sst[j] = Sj
            out[j] = qj @ Sj
        y = rms(out, self.lt(il, "ssm_norm.weight"), self.eps) * self.gdn_gate(z)
        return self.lt(il, "ssm_out.weight") @ y.reshape(V)

    # ---- QSA: the indexer's block selection, then gated attention over the selected cells
    def attn(self, il, x, p, st):
        H, KV, D = self.n_head, self.n_kv, self.D
        qg = (self.lt(il, "attn_q.weight") @ x).reshape(H, 2 * D)
        q, gate = qg[:, :D], qg[:, D:].reshape(H * D)
        q = rope_neox(rms(q, self.lt(il, "attn_q_norm.weight"), self.eps), p, self.n_rot, self.base)
        k = rms((self.lt(il, "attn_k.weight") @ x).reshape(KV, D), self.lt(il, "attn_k_norm.weight"), self.eps)
        k = rope_neox(k, p, self.n_rot, self.base)
        v = (self.lt(il, "attn_v.weight") @ x).reshape(KV, D)
        st["k"].append(k)
        st["v"].append(v)
        sel = self.qsa_select(il, x, p, st)
        K = np.stack([st["k"][i] for i in sel])                             # (n, KV, D)
        Vv = np.stack([st["v"][i] for i in sel])
        o = np.empty((H, D))
        rep = H // KV
        for h in range(H):
            sc = (K[:, h // rep, :] @ q[h]) / math.sqrt(D)
            w = np.exp(sc - sc.max())
            w /= w.sum()
            o[h] = w @ Vv[:, h // rep, :]
        o = o.reshape(H * D) * sigmoid(gate)
        return self.lt(il, "attn_output.weight") @ o

    def qsa_select(self, il, x, p, st):
        """Qwen4ExpTextQSAIndexer + select_compression_indices for one query at position p (cells 0..p cached)."""
        ID, G = self.idx_dim, self.ratio
        iq = (self.lt(il, "indexer.q_proj.weight") @ x).reshape(self.idx_heads, ID)
        iq = rope_neox(rms(iq, self.lt(il, "indexer.q_norm.weight"), self.eps), p, self.n_rot, self.base)
        st["ik"].append(self.lt(il, "indexer.k_proj.weight") @ x)          # the raw key, pooled per block of G
        n = p + 1
        complete = n // G
        while len(st["pooled"]) < complete:                                 # a block completes: mean -> norm -> rope
            b = len(st["pooled"])
            kb = np.mean(np.stack(st["ik"][b * G:(b + 1) * G]), axis=0)
            kb = rms(kb, self.lt(il, "indexer.k_norm.weight"), self.eps)
            st["pooled"].append(rope_neox(kb, b * G, self.n_rot, self.base))
        budget = self.idx_top_k // G
        if complete <= budget:
            blocks = list(range(complete))
        else:
            pk = np.stack(st["pooled"])                                     # (complete, ID)
            sc = np.maximum(iq @ pk.T, 0.0).sum(axis=0) / math.sqrt(ID)
            order = np.argsort(-sc, kind="stable")                          # ties: the lowest block first
            blocks = sorted(int(b) for b in order[:budget])
        cells = [b * G + j for b in blocks for j in range(G)]
        cells += list(range(complete * G, n))                              # the unfinished block (<= G - 1 cells)
        return cells

    # ---- FFNs
    def ffn(self, il, x):
        if not self.moe:
            gt = self.lt(il, "ffn_gate.weight") @ x
            up = self.lt(il, "ffn_up.weight") @ x
            return self.lt(il, "ffn_down.weight") @ (silu(gt) * up)
        logits = self.lt(il, "ffn_gate_inp.weight") @ x
        pr = np.exp(logits - logits.max())
        pr /= pr.sum()
        top = np.argsort(-pr, kind="stable")[: self.n_used]
        wt = pr[top]
        if self.norm_topk:
            wt = wt / wt.sum()
        y = np.zeros(self.E)
        for e, w in zip(top, wt):
            gt = self.expert(il, "ffn_gate_exps.weight", int(e)) @ x
            up = self.expert(il, "ffn_up_exps.weight", int(e)) @ x
            y += w * (self.expert(il, "ffn_down_exps.weight", int(e)) @ (silu(gt) * up))
        sg = sigmoid(self.lt(il, "ffn_gate_inp_shexp.weight") @ x)
        gt = self.lt(il, "ffn_gate_shexp.weight") @ x
        up = self.lt(il, "ffn_up_shexp.weight") @ x
        return y + sg * (self.lt(il, "ffn_down_shexp.weight") @ (silu(gt) * up))

    # ---- PLE (Qwen4ExpTextNGramEmbedding + Qwen4ExpTextPLELayer), one token
    def ple_ids(self, toks, p):
        """The token's 2..ngram-gram hash rows; history before the start (or an earlier eos's segment) is eos."""
        def shifted(s):
            src = p - s
            if src < 0:
                return self.ple_eos
            for j in range(src, p):          # an eos at src..p-1 starts a new segment after it
                if toks[j] == self.ple_eos:
                    return self.ple_eos
            return toks[src]
        sh = [shifted(s) for s in range(self.ngram)]
        rows = []
        for n in range(2, self.ngram + 1):
            mixed = sh[0] * self.ple_mult[0]
            for j in range(1, n):
                mixed ^= sh[j] * self.ple_mult[j]
            for h in range((n - 2) * self.ple_hpn, (n - 1) * self.ple_hpn):
                rows.append(mixed % self.ple_size[h] + self.ple_off[h])
        return rows

    def ple(self, il, R, toks, p, st):
        hc, E = self.hc, self.E
        tab = self.tab_r.by_name["per_layer_token_embd.weight"]
        rd = int(tab.shape[0])
        rb = gguf_io.row_bytes(tab.type, rd)
        emb = np.concatenate([gguf_io.dequantize_any(np.asarray(tab.data[r * rb:(r + 1) * rb]), tab.type).astype(F64)
                              for r in self.ple_ids(toks, p)])
        if self.has("per_layer_token_embd.scale"):
            emb = emb * float(self.t("per_layer_token_embd.scale").reshape(-1)[0])
        key = rms((self.lt(il, "ple_key.weight") @ emb).reshape(hc, E), self.lt(il, "ple_norm_key.weight").reshape(hc, E),
                  self.eps)
        val = self.lt(il, "ple_value.weight") @ emb
        qn = rms(R, self.lt(il, "ple_norm_query.weight").reshape(hc, E), self.eps)
        gt = (key * qn).sum(axis=-1) / math.sqrt(E)
        gt = np.sqrt(np.maximum(np.abs(gt), 1e-6)) * np.sign(gt)
        gated = sigmoid(gt)[:, None] * val[None, :]                         # (hc, E)
        normed = rms(gated, self.lt(il, "ple_norm_conv.weight").reshape(hc, E), self.eps).reshape(hc * E)
        # the dilated depthwise conv (kernel ple_k, dilation ngram) over the normed rows, zeros before the start
        hist = st["ple_hist"]
        hist.append(normed)
        w = self.lt(il, "ple_conv1d.weight").reshape(hc * E, self.ple_k)    # tap 0 the oldest
        conv = np.zeros(hc * E)
        for k in range(self.ple_k):
            back = (self.ple_k - 1 - k) * self.ngram
            if len(hist) - 1 - back >= 0:
                conv += w[:, k] * hist[len(hist) - 1 - back]
        return R + gated + silu(conv).reshape(hc, E)

    # ---- the whole sequence, teacher-forced, one token at a time (the decode's recurrences and caches)
    def forward(self, toks) -> np.ndarray:
        hc, E = self.hc, self.E
        out_w = self.t("output.weight") if self.has("output.weight") else self.t("token_embd.weight")
        states = []
        for il in range(self.L):
            if self.recr[il]:
                states.append({"conv": np.zeros((self.d_conv - 1, self.C)), "state": np.zeros((self.HV, self.S, self.S))})
            else:
                states.append({"k": [], "v": [], "ik": [], "pooled": []})
            if il in self.ple_layers:
                states[il]["ple_hist"] = []
        logits = np.empty((len(toks), out_w.shape[0]))
        for p, tok in enumerate(toks):
            R = np.repeat(self.row("token_embd.weight", tok)[None, :], hc, axis=0)
            for il in range(self.L):
                st = states[il]
                if il in self.ple_layers:
                    R = self.ple(il, R, toks, p, st)
                x, inj = self.mix_layer(il, "attn", R)
                y = self.gdn(il, x, st) if self.recr[il] else self.attn(il, x, p, st)
                R = R + inj[:, None] * y[None, :]
                x, inj = self.mix_layer(il, "ffn", R)
                R = R + inj[:, None] * self.ffn(il, x)[None, :]
            x, _ = self.mix(R, self.t("output_hc_norm.weight"), self.t("output_hc_down.weight"),
                            self.t("output_hc_up.weight"), None)
            logits[p] = out_w @ x
        return logits


def log_softmax(lg):
    m = lg.max(axis=-1, keepdims=True)
    return lg - m - np.log(np.exp(lg - m).sum(axis=-1, keepdims=True))


def compare(ref_lg: np.ndarray, eng_ls: np.ndarray) -> list[tuple[float, float, bool]]:
    """Per row: KL(ref || engine), max |log p_ref - log p_engine|, the same top token."""
    rl = log_softmax(ref_lg)
    out = []
    for i in range(rl.shape[0]):
        pr = np.exp(rl[i])
        out.append((float((pr * (rl[i] - eng_ls[i])).sum()), float(np.abs(rl[i] - eng_ls[i]).max()),
                    int(rl[i].argmax()) == int(eng_ls[i].argmax())))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf")
    ap.add_argument("--tokens", required=True, help="comma-separated token ids")
    ap.add_argument("--gdn-gate", default="sigmoid", choices=("sigmoid", "silu"))
    ap.add_argument("--logits", default=None, help="write the logits (T x n_vocab float64) as .npy")
    ap.add_argument("--score-from", type=int, default=0,
                    help="the first scored row: rows predict tokens c+1.. from positions c..T-2 (STRATA_GLM_SCORE=c)")
    ap.add_argument("--ref-dump", default=None, help="write the scored rows' log-softmax (float32), the engine's layout")
    ap.add_argument("--table", default=None, help="the GGUF holding per_layer_token_embd when the model file has none")
    ap.add_argument("--compare", default=None, help="an engine STRATA_GLM_SCORE_DUMP file of the same tokens")
    a = ap.parse_args()
    m = Qwen4Ref(a.gguf, a.gdn_gate, a.table)
    toks = [int(v) for v in a.tokens.split(",") if v]
    lg = m.forward(toks)
    if a.logits:
        np.save(a.logits, lg)
    rows = lg[a.score_from: len(toks) - 1]
    if a.ref_dump:
        log_softmax(rows).astype(np.float32).tofile(a.ref_dump)
    if a.compare:
        eng = np.fromfile(a.compare, dtype=np.float32).reshape(-1, lg.shape[1]).astype(F64)
        if eng.shape[0] != rows.shape[0]:
            print("the engine dump has %d rows, the reference %d" % (eng.shape[0], rows.shape[0]))
            return 1
        res = compare(rows, eng)
        for i, (kl, mx, same) in enumerate(res):
            print("pos %4d  KL %.3e  max|dlogp| %.3e  top1 %s" % (a.score_from + i, kl, mx, "same" if same else "DIFF"))
        kls = [r[0] for r in res]
        print("SUMMARY rows %d  KL mean %.3e max %.3e  max|dlogp| %.3e  top1 same %d/%d" % (
            len(res), float(np.mean(kls)), float(np.max(kls)), max(r[1] for r in res), sum(r[2] for r in res), len(res)))
    elif not a.ref_dump and not a.logits:
        for p in range(len(toks)):
            top = np.argsort(-lg[p])[:5]
            print(p, toks[p], "->", list(map(int, top)), [round(float(lg[p, i]), 3) for i in top])
    return 0


if __name__ == "__main__":
    sys.exit(main())
