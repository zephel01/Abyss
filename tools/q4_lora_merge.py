#!/usr/bin/env python3
"""tools/q4_lora_merge.py - a GGUF with a LoRA adapter (PEFT, or llama.cpp's GGUF) added into its weights.

    python tools/q4_lora_merge.py <base shard 1 .gguf> <adapter .gguf> <out shard 1 .gguf> [--name=...]
    python tools/q4_lora_merge.py <base shard 1 .gguf> <adapter .gguf | PEFT folder> <out folder> --split [--check] [--name=...]

The adapter: a llama.cpp LoRA GGUF, or - for a qwen4exp base (Qwen4-35B-A3B, Qwen3.8-Flash-Next) - a PEFT folder
(adapter_config.json + adapter_model.safetensors) as Hugging Face has them.  A PEFT adapter's parts are put where the GGUF
keeps them (PEFT_QWEN4: the fused qkv + gate and beta + alpha matrices, the value heads in the tiled order).  rsLoRA and
rank / alpha patterns are followed; DoRA, bias terms, whole replaced modules (modules_to_save), and parts the table does not
name (the routed experts, the embeddings, the MTP block, the vision tower) are refused before anything is written.

--split reads every shard of the base (-0000N-of-0000M beside shard 1), writes the shards the adapter changes into the
folder under their own names and hard-links the others (a symlink across disks).  --check only lists what would change.

Abyss has no run-time LoRA: the adapter's deltas are written into the weights once, as llama.cpp's
`--lora` applies them on the fly - W' = W + (alpha / rank) * B A, where A is `<name>.lora_a` (ne [n_in, rank]) and B
`<name>.lora_b` (ne [rank, n_out]).  Made for AtomicChat's Qwen4-35B-A3B-Uncensored Repair LoRA (rank 8, alpha 8, on
`output.weight` only: the v6 GGUFs' optional output adapter), but any adapter over 2-D tensors works.

A changed tensor keeps the base's type when it is F32 / F16 / BF16 / Q8_0, else it becomes Q8_0 (AtomicChat's
AD-IQ3_S / AD-IQ4_XS / AD-Q4_K_M heads are Q8_0 already; AD-IQ2_XXS / AD-IQ2_XS's Q6_K head grows 0.42 -> 0.54 GB).
Not the base's own low-bit type: a small delta written back into the grid the weights already sit on is rounded away
(GLM-5.3-Flash, a delta of 1% of the weights: Q4_K and IQ2_XXS keep ~1% of it, Q8_0 all).  Stacked (3-D)
tensors are refused: the routed experts as Q8_0 would be ~4x the file.
Every other tensor's bytes are copied unchanged.  The n-gram (PLE) table is not touched: link the base's shard 2
beside the output (setup does).
"""
from __future__ import annotations

import json
import math
import os
import re
import struct
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gguf_io as gio  # noqa: E402

KEEP_TYPES = ("F32", "F16", "BF16", "Q8_0")
FUSED = ("attn_qkv_gate.weight", "ssm_beta_alpha.weight")   # (an adapter may change some of their rows only)


def adapter_deltas(ad: gio.Reader) -> dict:
    """{base tensor name: [(A [rank, n_in] float32, B [n_out, rank] float32, alpha / rank, first row 0)]}."""
    if str(ad.get("general.type", "")) != "adapter" or str(ad.get("adapter.type", "")) != "lora":
        sys.exit("the adapter is not a llama.cpp LoRA GGUF (general.type adapter, adapter.type lora)")
    alpha = ad.get("adapter.lora.alpha", None)
    if alpha is None:
        alpha = ad.get("adapter.lora_alpha", None)
    by = ad.by_name
    out = {}
    for t in ad.tensors:
        if not t.name.endswith(".lora_a"):
            continue
        base = t.name[: -len(".lora_a")]
        tb = by.get(base + ".lora_b")
        if tb is None:
            sys.exit("%s has no lora_b" % base)
        if len(t.shape) != 2 or len(tb.shape) != 2:
            sys.exit("%s: only 2-D adapters (ne %s / %s)" % (base, t.shape, tb.shape))
        n_in, rank = int(t.shape[0]), int(t.shape[1])
        if int(tb.shape[0]) != rank:
            sys.exit("%s: lora_a rank %d, lora_b rank %d" % (base, rank, int(tb.shape[0])))
        a = gio.dequantize_any(t.data, t.type).reshape(rank, n_in).astype(np.float32)
        b = gio.dequantize_any(tb.data, tb.type).reshape(int(tb.shape[1]), rank).astype(np.float32)
        scale = float(alpha) / rank if alpha else 1.0
        out[base] = [(a, b, scale, 0)]
    if not out:
        sys.exit("the adapter has no lora_a / lora_b pairs")
    return out


# ------------------------------------------------------------------------------------------------ PEFT
# PEFT module (after "layers.N.") -> (the GGUF tensor, where its rows start, the rows / columns in the tiled value order).
# The delta net's fused matrices: attn_qkv_gate = [q k | v (tiled) | z (tiled)], ssm_beta_alpha = [b (tiled) | a (tiled)]
PEFT_QWEN4 = {
    "self_attn.q_proj": ("attn_q", 0, ""),
    "self_attn.k_proj": ("attn_k", 0, ""),
    "self_attn.v_proj": ("attn_v", 0, ""),
    "self_attn.o_proj": ("attn_output", 0, ""),
    "linear_attn.in_proj_qkv": ("attn_qkv_gate", 0, "qkv"),
    "linear_attn.in_proj_z": ("attn_qkv_gate", "qkv", "rows"),
    "linear_attn.in_proj_b": ("ssm_beta_alpha", 0, "rows1"),
    "linear_attn.in_proj_a": ("ssm_beta_alpha", "heads", "rows1"),
    "linear_attn.out_proj": ("ssm_out", 0, "cols"),
    "mlp.shared_expert.gate_proj": ("ffn_gate_shexp", 0, ""),
    "mlp.shared_expert.up_proj": ("ffn_up_shexp", 0, ""),
    "mlp.shared_expert.down_proj": ("ffn_down_shexp", 0, ""),
}


def tile(x: np.ndarray, n_k: int, per: int, hd: int) -> np.ndarray:
    """Axis 0 from Hugging Face's value head order (k0's v0 v1 .., k1's ..) to the GGUF's (v0 of every key head, then v1)."""
    return np.ascontiguousarray(x.reshape(n_k, per, hd, -1).swapaxes(0, 1).reshape(x.shape))


def linear_heads(base_readers: list) -> tuple:
    """(key heads, value heads a key head, value head size, the q + k rows) of the delta net, from its tensors' shapes."""
    by = {n: t for r in base_readers for n, t in r.by_name.items()}
    il = next((n.split(".")[1] for n in by if n.endswith(".ssm_beta_alpha.weight")), None)
    if il is None:
        sys.exit("the base has no delta-net layers with fused matrices (ssm_beta_alpha): not a qwen4exp GGUF")
    nv = int(by["blk.%s.ssm_beta_alpha.weight" % il].shape[1]) // 2
    v = int(by["blk.%s.ssm_out.weight" % il].shape[0])
    qk = int(by["blk.%s.attn_qkv_gate.weight" % il].shape[1]) - 2 * v
    arch = next(a for a in (r.get("general.architecture") for r in base_readers) if a)
    nk = next((int(x) for x in (r.get(arch + ".ssm.key_head_count", None) for r in base_readers) if x), 0)
    if not nk:   # (q and k: n_k heads of the value heads' size each, as every qwen4exp so far)
        nk = qk // 2 // (v // nv)
    if nk <= 0 or nv % nk or v % nv or qk <= 0:
        sys.exit("the delta net's heads do not fit: %d value heads, v %d, q + k %d" % (nv, v, qk))
    return nk, nv // nk, v // nv, qk


def place(module: str, a: np.ndarray, b: np.ndarray, heads: tuple) -> tuple:
    """A PEFT module's A [rank, n_in] and B [n_out, rank] in the GGUF's order: (tensor's name, first row, A, B)."""
    nk, per, vd, qk = heads
    name, row, how = PEFT_QWEN4[module]
    nv = nk * per
    want = {"qkv": ("B", qk + nv * vd), "rows": ("B", nv * vd), "rows1": ("B", nv), "cols": ("A", nv * vd)}.get(how)
    if want and (b.shape[0] if want[0] == "B" else a.shape[1]) != want[1]:
        sys.exit("%s: A %s B %s, the base's delta net needs %d" % (module, a.shape, b.shape, want[1]))
    if how == "qkv":
        b = np.concatenate([b[:qk], tile(b[qk:], nk, per, vd)], 0)
    elif how == "rows":
        b = tile(b, nk, per, vd)
    elif how == "rows1":
        b = tile(b, nk, per, 1)
    elif how == "cols":
        a = tile(a.T, nk, per, vd).T
    return name, {"qkv": qk + nv * vd, "heads": nv}.get(row, row), a, b


def read_safetensors(p: Path) -> dict:
    """{name: float32 array} of a small safetensors file (F32 / F16 / BF16)."""
    raw = p.read_bytes()
    n = struct.unpack("<Q", raw[:8])[0]
    out = {}
    for k, v in json.loads(raw[8:8 + n]).items():
        if k == "__metadata__":
            continue
        x = np.frombuffer(raw, np.uint8, v["data_offsets"][1] - v["data_offsets"][0], 8 + n + v["data_offsets"][0])
        if v["dtype"] == "BF16":
            x = (x.view("<u2").astype(np.uint32) << 16).view(np.float32)
        elif v["dtype"] in ("F32", "F16"):
            x = x.view("<f4" if v["dtype"] == "F32" else "<f2").astype(np.float32)
        else:
            sys.exit("%s: dtype %s" % (k, v["dtype"]))
        out[k] = x.reshape(v["shape"])
    return out


def peft_deltas(folder: Path, base_readers: list) -> dict:
    """{base tensor name: [(A, B, scale, first row), ...]} of a PEFT adapter folder."""
    cfg_p, st_p = folder / "adapter_config.json", folder / "adapter_model.safetensors"
    for p in (cfg_p, st_p):
        if not p.is_file():
            sys.exit("%s: no %s (a PEFT adapter has both)" % (folder, p.name))
    arch = next((a for a in (r.get("general.architecture", None) for r in base_readers) if a), None)
    if arch != "qwen4exp":
        sys.exit("a PEFT adapter goes into a qwen4exp GGUF (Qwen4, Qwen3.8-Flash-Next) only; this base is %s: convert the "
                 "adapter with llama.cpp's convert_lora_to_gguf.py and give the GGUF" % arch)
    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    if str(cfg.get("peft_type", "")).upper() != "LORA":
        sys.exit("peft_type %s: only LORA" % cfg.get("peft_type"))
    for key, ok in (("use_dora", (None, False)), ("use_qalora", (None, False)), ("use_bdlora", (None, False)),
                    ("fan_in_fan_out", (None, False)), ("bias", (None, "none")), ("lora_bias", (None, False)),
                    ("modules_to_save", (None, [])), ("layer_replication", (None, [])),
                    ("trainable_token_indices", (None, [], {})), ("alora_invocation_tokens", (None, []))):
        if cfg.get(key) not in ok:
            sys.exit("the adapter uses %s (%s): not supported" % (key, json.dumps(cfg[key])[:80]))

    def pattern(name, module, default):   # (PEFT: a key matches the module's whole name or its end after a dot)
        for k, v in (cfg.get(name) or {}).items():
            if re.match(r"(.*\.)?(%s)$" % k, module):
                return v
        return default
    heads = linear_heads(base_readers)
    ten, pairs, bad = read_safetensors(st_p), {}, []
    for k in ten:
        m = re.match(r"(.*)\.lora_([AB])(?:\.default)?\.weight$", k)
        if m is None:
            bad.append(k)
        else:
            pairs.setdefault(m.group(1), {})[m.group(2)] = ten[k]
    out = {}
    for full, ab in pairs.items():
        mod = re.sub(r"^base_model\.model\.", "", full)
        m = re.match(r"(?:model\.)?(?:language_model\.)?(?:model\.)?layers\.(\d+)\.(.*)$", mod)
        if mod == "lm_head":
            tensor, row, a, b = "output.weight", 0, ab.get("A"), ab.get("B")
        elif m is not None and m.group(2) in PEFT_QWEN4 and len(ab) == 2:
            name, row, a, b = place(m.group(2), ab["A"], ab["B"], heads)
            tensor = "blk.%s.%s.weight" % (m.group(1), name)
        else:
            bad.append(full)
            continue
        if a is None or b is None or a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1]:
            sys.exit("%s: lora_A and lora_B do not fit" % full)
        r = int(pattern("rank_pattern", mod, cfg["r"]))
        if r != a.shape[0]:
            sys.exit("%s: rank %d in the config, %d in the file" % (full, r, a.shape[0]))
        alpha = float(pattern("alpha_pattern", mod, cfg["lora_alpha"]))
        out.setdefault(tensor, []).append((a, b, alpha / (math.sqrt(r) if cfg.get("use_rslora") else r), row))
    if bad:
        sys.exit("%d parts of the adapter have no place in the GGUF, so it is not merged: %s%s"
                 % (len(bad), ", ".join(bad[:4]), " ..." if len(bad) > 4 else ""))
    if not out:
        sys.exit("the adapter has no lora_A / lora_B pairs")
    return out


def merged_tensor(t, parts) -> tuple:
    """(the output type, a function giving the merged bytes, its log line's start) - computed when the writer gets there.
    parts: [(A, B, scale, the tensor's first row they change)]"""
    if len(t.shape) > 2 and int(np.prod(t.shape[2:])) > 1:
        sys.exit("%s: a stacked (3-D) tensor (routed experts, per-head attention): not supported" % t.name)
    n_in, n_out = int(t.shape[0]), int(np.prod(t.shape[1:]))
    for a, b, _, row in parts:
        if a.shape[1] != n_in or (row + b.shape[0] > n_out if len(parts) > 1 or t.name.endswith(FUSED) else b.shape[0] != n_out):
            sys.exit("%s: base ne %s, adapter A %s B %s" % (t.name, t.shape, a.shape, b.shape))
    typ = t.type_name if t.type_name in KEEP_TYPES else "Q8_0"

    def make():
        x = gio.dequantize_any(t.data, t.type).reshape(n_out, n_in).astype(np.float32)
        for a, b, scale, row in parts:
            x[row:row + b.shape[0]] += (b @ a) * np.float32(scale)
        return gio.quantize(np.ascontiguousarray(x), typ)
    return typ, make, "%s %s->%s (scale %g, rank %d)" % (t.name, t.type_name, typ, parts[0][2], parts[0][0].shape[0])


def shards_of(first: Path) -> list:
    m = re.match(r"(.*)-(\d{5})-of-(\d{5})\.gguf$", first.name)
    if m is None:
        return [first]
    if int(m.group(2)) != 1:
        sys.exit("%s: give shard 1" % first.name)
    out = [first.with_name("%s-%05d-of-%s.gguf" % (m.group(1), i, m.group(3))) for i in range(1, int(m.group(3)) + 1)]
    gone = [p.name for p in out if not p.is_file()]
    if gone:
        sys.exit("missing shards: %s" % ", ".join(gone))
    return out


def merge_file(base: gio.Reader, out_p: Path, deltas: dict, name: str | None) -> list:
    """One GGUF with its tensors in `deltas` merged; the log lines."""
    w = gio.Writer(out_p, arch=base.get("general.architecture"))
    gio.copy_fields(base, w, skip=lambda k: k == "general.name")
    if name:
        w.add_string("general.name", name)
    done = []
    for t in base.tensors:
        if t.name in deltas:
            typ, make, line = merged_tensor(t, deltas[t.name])
            w.add_tensor(t.name, t.shape, typ, make)
            done.append(line)
        else:
            w.add_tensor(t.name, t.shape, t.type, t.data)
    w.write()
    return done


def main() -> int:
    flags = dict((a.split("=", 1) + [""])[:2] for a in sys.argv[1:] if a.startswith("--"))
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 3 or set(flags) - {"--name", "--split", "--check"}:
        print(__doc__)
        return 2
    base_p, ad_p, out_p = Path(args[0]), Path(args[1]), Path(args[2])
    split, check = "--split" in flags, "--check" in flags
    t0 = time.time()
    readers = [gio.Reader(p) for p in (shards_of(base_p) if split else [base_p])]
    if ad_p.name in ("adapter_model.safetensors", "adapter_config.json"):
        ad_p = ad_p.parent
    deltas = peft_deltas(ad_p, readers) if ad_p.is_dir() else adapter_deltas(gio.Reader(ad_p))
    missing = sorted(set(deltas) - {n for r in readers for n in r.by_name})
    if missing:
        sys.exit("the base has no %s" % missing + ("" if split else " (a split base: --split reads every shard)"))
    old = new = 0
    for r in readers:   # (every refusal before the first byte is written)
        for t in r.tensors:
            if t.name in deltas:
                typ, _, line = merged_tensor(t, deltas[t.name])
                old += t.nbytes
                new += gio.nbytes(gio.type_id(typ), t.shape)
                if check:
                    print("would merge", line)
    print("%d tensors: %.2f -> %.2f GB" % (len(deltas), old / 1e9, new / 1e9), flush=True)
    if check:
        return 0
    if split:
        out_p.mkdir(parents=True, exist_ok=True)
        if out_p.resolve() == base_p.resolve().parent:
            sys.exit("the output folder is the base's own")
    for i, r in enumerate(readers):
        src = Path(r.path)
        dst = out_p / src.name if split else out_p
        base_name = r.get("general.name", None if i else base_p.stem)
        name = None if base_name is None else flags.get("--name") or "%s + %s" % (base_name, ad_p.resolve().name if ad_p.is_dir() else ad_p.stem)
        if split and not any(n in deltas for n in r.by_name):
            if not dst.exists():
                try:
                    os.link(src.resolve(), dst)
                except OSError:
                    dst.symlink_to(src.resolve())
            print("linked %s (unchanged)" % dst.name, flush=True)
            continue
        tmp = dst.with_name(dst.name + ".part") if split else dst
        done = merge_file(r, tmp, deltas, name)
        if split:
            tmp.replace(dst)
        for x in done:
            print("merged", x)
        print("wrote %s (%.2f GB, %d tensors changed) in %.0f s" % (dst, dst.stat().st_size / 1e9, len(done),
                                                                  time.time() - t0), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
