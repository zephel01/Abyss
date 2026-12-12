#!/usr/bin/env python3
"""tools/q4_lora_merge.py - a GGUF shard with a llama.cpp LoRA adapter (GGUF) added into its weights.

    python tools/q4_lora_merge.py <base shard 1 .gguf> <adapter .gguf> <out shard 1 .gguf> [--name=...]

Abyss has no run-time LoRA: the adapter's deltas are written into the weights once, as llama.cpp's
`--lora` applies them on the fly - W' = W + (alpha / rank) * B A, where A is `<name>.lora_a` (ne [n_in, rank]) and B
`<name>.lora_b` (ne [rank, n_out]).  Made for AtomicChat's Qwen4-35B-A3B-Uncensored Repair LoRA (rank 8, alpha 8, on
`output.weight` only: the v6 GGUFs' optional output adapter), but any adapter over 2-D tensors works.

A changed tensor keeps the base's type when it is F32 / F16 / BF16 / Q8_0, else it becomes Q8_0 (AtomicChat's
AD-IQ3_S / AD-IQ4_XS / AD-Q4_K_M heads are Q8_0 already; AD-IQ2_XXS / AD-IQ2_XS's Q6_K head grows 0.42 -> 0.54 GB).
Every other tensor's bytes are copied unchanged.  The n-gram (PLE) table is not touched: link the base's shard 2
beside the output (setup does).
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gguf_io as gio  # noqa: E402

KEEP_TYPES = ("F32", "F16", "BF16", "Q8_0")


def adapter_deltas(ad: gio.Reader) -> dict:
    """{base tensor name: (A [rank, n_in] float32, B [n_out, rank] float32)} and the scale alpha / rank."""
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
        out[base] = (a, b, scale)
    if not out:
        sys.exit("the adapter has no lora_a / lora_b pairs")
    return out


def main() -> int:
    flags = dict((a.split("=", 1) + [""])[:2] for a in sys.argv[1:] if a.startswith("--"))
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 3:
        print(__doc__)
        return 2
    base_p, ad_p, out_p = Path(args[0]), Path(args[1]), Path(args[2])
    t0 = time.time()
    base = gio.Reader(base_p)
    deltas = adapter_deltas(gio.Reader(ad_p))
    missing = sorted(set(deltas) - set(base.by_name))
    if missing:
        sys.exit("the base has no %s" % missing)

    w = gio.Writer(out_p, arch=str(base.get("general.architecture")))
    gio.copy_fields(base, w, skip=lambda k: k == "general.name")
    w.add_string("general.name", flags.get("--name") or "%s + %s" % (base.get("general.name", base_p.stem), ad_p.stem))
    done = []
    for t in base.tensors:
        if t.name not in deltas:
            w.add_tensor(t.name, t.shape, t.type, t.data)
            continue
        a, b, scale = deltas.pop(t.name)
        n_in, n_out = int(t.shape[0]), int(np.prod(t.shape[1:]))
        if a.shape[1] != n_in or b.shape[0] != n_out:
            sys.exit("%s: base ne %s, adapter A %s B %s" % (t.name, t.shape, a.shape, b.shape))
        x = gio.dequantize_any(t.data, t.type).reshape(n_out, n_in).astype(np.float32)
        d = (b @ a) * np.float32(scale)
        x += d
        typ = t.type_name if t.type_name in KEEP_TYPES else "Q8_0"
        w.add_tensor(t.name, t.shape, typ, gio.quantize(np.ascontiguousarray(x), typ))
        done.append("%s %s->%s (scale %g, rank %d, max |delta| %.3g)" % (t.name, t.type_name, typ, scale, a.shape[0],
                                                                         float(np.abs(d).max())))
    w.write()
    for r in done:
        print("merged", r)
    print("wrote %s (%.2f GB, %d tensors changed) in %.0f s" % (out_p, out_p.stat().st_size / 1e9, len(done),
                                                              time.time() - t0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
