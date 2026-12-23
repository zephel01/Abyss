#!/usr/bin/env python3
"""tools/q4_lora_merge.py - a GGUF shard with a llama.cpp LoRA adapter (GGUF) added into its weights.

    python tools/q4_lora_merge.py <base shard 1 .gguf> <adapter .gguf> <out shard 1 .gguf> [--name=...]
    python tools/q4_lora_merge.py <base shard 1 .gguf> <adapter .gguf> <out folder> --split [--check] [--name=...]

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

import os
import re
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


def merged_tensor(t, delta) -> tuple:
    """(the output type, a function giving the merged bytes, its log line's start) - computed when the writer gets there."""
    a, b, scale = delta
    if len(t.shape) > 2 and int(np.prod(t.shape[2:])) > 1:
        sys.exit("%s: a stacked (3-D) tensor (routed experts, per-head attention): not supported" % t.name)
    n_in, n_out = int(t.shape[0]), int(np.prod(t.shape[1:]))
    if a.shape[1] != n_in or b.shape[0] != n_out:
        sys.exit("%s: base ne %s, adapter A %s B %s" % (t.name, t.shape, a.shape, b.shape))
    typ = t.type_name if t.type_name in KEEP_TYPES else "Q8_0"

    def make():
        x = gio.dequantize_any(t.data, t.type).reshape(n_out, n_in).astype(np.float32)
        x += (b @ a) * np.float32(scale)
        return gio.quantize(np.ascontiguousarray(x), typ)
    return typ, make, "%s %s->%s (scale %g, rank %d)" % (t.name, t.type_name, typ, scale, a.shape[0])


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
    deltas = adapter_deltas(gio.Reader(ad_p))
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
        name = None if base_name is None else flags.get("--name") or "%s + %s" % (base_name, ad_p.stem)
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
