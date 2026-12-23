#!/usr/bin/env python3
"""tools/gguf_tensor_patch.py - some tensors of a GGUF set replaced by a patch GGUF's, everything else byte for byte.

    python tools/gguf_tensor_patch.py <patch .gguf> <key file> <out folder> <shard .gguf> [<shard .gguf> ...] --blocks=8-28

Made for huihui-ai's 1214 patch (Huihui-DeepSeek-V4.1-Flash-1214-GGUF, patch-unsloth/): whole abliterated tensors, not
deltas, named <tensor>_<ggml type id>, XORed with the text of the .key file beside it.  Each shard is copied into the
folder under its own name; attn_output_b and ffn_down_shexp of the blocks (both ends included) then get the patch's
bytes of the same type and shape, in place: the size and the header stay.  A tensor the patch has only in another type
is refused before anything is written.  The maker's script does the same through gguf-py; it is not run or copied here.
"""
from __future__ import annotations

import os
import re
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gguf_io as gio  # noqa: E402

TARGET = re.compile(r"blk\.(\d+)\.(attn_output_b|ffn_down_shexp)\.weight$")


def plan(shard: Path, patch: gio.Reader, lo: int, hi: int) -> list:
    """[(byte offset in the shard, the patch's tensor)] for the shard's target tensors."""
    r = gio.Reader(shard)
    out = []
    for t in r.tensors:
        m = TARGET.match(t.name)
        if not m or not lo <= int(m.group(1)) <= hi:
            continue
        p = patch.by_name.get("%s_%d" % (t.name, t.type))
        dims = [int(x) for x in t.shape if int(x) != 1]
        if p is None or p.type != t.type or [int(x) for x in p.shape if int(x) != 1] != dims or p.nbytes != t.nbytes:
            sys.exit("%s (%s): the patch has no tensor of this type and shape" % (t.name, t.type_name))
        out.append((r.data_start + t.offset, p))
    return out


def main() -> int:
    flags = dict((a.split("=", 1) + [""])[:2] for a in sys.argv[1:] if a.startswith("--"))
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    m = re.fullmatch(r"(\d+)-(\d+)", flags.get("--blocks", ""))
    if len(args) < 4 or not m or set(flags) != {"--blocks"}:
        print(__doc__)
        return 2
    patch, out = gio.Reader(args[0]), Path(args[2])
    key = np.frombuffer(Path(args[1]).read_text(encoding="utf-8").strip().encode(), dtype=np.uint8)
    if not key.size:
        sys.exit("the key file is empty")
    plans = [(Path(s), plan(Path(s), patch, int(m.group(1)), int(m.group(2)))) for s in args[3:]]
    out.mkdir(parents=True, exist_ok=True)
    for src, todo in plans:
        dst = out / src.name
        if dst.exists() and os.path.samefile(src, dst):
            sys.exit("%s: the output is the input" % dst)
        tmp = dst.with_name(dst.name + ".part")
        shutil.copyfile(src, tmp)
        with open(tmp, "r+b") as f:
            for at, p in todo:
                raw = np.asarray(p.data, dtype=np.uint8).reshape(-1)
                f.seek(at)
                f.write((raw ^ np.resize(key, raw.size)).tobytes())
        os.replace(tmp, dst)
        print("%s: %d tensors replaced" % (dst.name, len(todo)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
