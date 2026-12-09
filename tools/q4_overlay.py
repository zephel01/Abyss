#!/usr/bin/env python3
"""tools/q4_overlay.py - a Qwen4-35B-A3B GGUF with some tensors taken from a Hugging Face checkpoint's safetensors.

    python tools/q4_overlay.py <base shard 1 .gguf> <HF folder> <out shard 1 .gguf> [--layers=34-39] [--name=...]

For fine-tunes that change a few dense tensors and leave the experts alone - skillbridge's Qwen4-35B-A3B-ja-clean
(satost112/Qwen4-35B-A3B-ja-clean, Apache-2.0: lm_head and layers 34-39's attention projections - q/k/v/o on the full
attention layers, in_proj_z / out_proj on the delta-net ones - trained so a Japanese answer stays Japanese).  Only the
checkpoint's shards that hold those tensors are needed (ja-clean: model-00030..33 of 33, 13 GB of its 70 GB).

The output is the base's shard 1 with these tensors replaced and every other tensor's bytes copied unchanged:
  * output.weight (the head; the MTP block reads the same head, so its drafts follow)
  * per layer in --layers: attn_q / attn_k / attn_v / attn_output (full attention), or attn_qkv_gate and ssm_out
    (delta net; attn_qkv_gate is rebuilt from in_proj_qkv and in_proj_z, as tools/q4_nvfp4_convert.py lays it out)
A replaced tensor keeps the base's type when it is F32 / F16 / BF16 / Q8_0, else it becomes Q8_0 (unsloth's
UD-Q4_K_XL stores these projections Q8_0 already; its head is Q6_K, so the head grows 0.42 -> 0.54 GB).  The other
dense tensors in those layers (hyper-connections, norms, conv, gates) are the base's, as the fine-tune did not train
them - --check compares them with the checkpoint's and reports the largest difference.

The n-gram (PLE) table is not touched: link the base's shard 2 / engram file beside the output (setup does).
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gguf_io as gio  # noqa: E402
from q4_nvfp4_convert import SafeTensors, bf16_to_f32, dense_tensors  # noqa: E402

KEEP_TYPES = ("F32", "F16", "BF16", "Q8_0")
ATTN = ("attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "attn_qkv_gate.weight",
        "ssm_out.weight")


def layers_arg(s: str) -> set[int]:
    out = set()
    for part in s.split(","):
        a, _, b = part.partition("-")
        out |= set(range(int(a), int(b or a) + 1))
    return out


def targets(name: str, layers: set[int]) -> bool:
    if name == "output.weight":
        return True
    m = re.match(r"blk\.(\d+)\.(.+)$", name)
    return bool(m) and int(m.group(1)) in layers and m.group(2) in ATTN


def main() -> int:
    flags = dict((a.split("=", 1) + [""])[:2] for a in sys.argv[1:] if a.startswith("--"))
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 3:
        print(__doc__)
        return 2
    base_p, hf, out_p = Path(args[0]), Path(args[1]), Path(args[2])
    layers = layers_arg(flags.get("--layers") or "34-39")
    cfg = dict(json.loads((hf / "config.json").read_text())["text_config"])
    base = gio.Reader(base_p)
    cfg["ple_layer_ids_gguf"] = [int(x) for x in base.get("qwen4exp.ple.layers", [])]
    st = SafeTensors(hf)
    t0 = time.time()

    # the replacement tensors: (gguf name) -> float32 values or BF16 bits, from the checkpoint
    new = {}
    for name, kind, fn in dense_tensors(st, cfg):
        if not targets(name, layers):
            continue
        try:
            v = fn()
        except KeyError as e:
            sys.exit("%s: the checkpoint has no %s (download the shard that holds it)" % (name, e))
        new[name] = (kind, v)
    want = {t.name for t in base.tensors if targets(t.name, layers)}
    if set(new) != want:
        sys.exit("tensors: the base has %s, the checkpoint gave %s" % (sorted(want - set(new)), sorted(set(new) - want)))

    if "--check" in flags:   # the untouched dense tensors of those layers against the checkpoint's
        bt = base.by_name
        for name, kind, fn in dense_tensors(st, cfg):
            m = re.match(r"blk\.(\d+)\.", name)
            if not m or int(m.group(1)) not in layers or targets(name, layers) or name not in bt:
                continue
            try:
                v = fn()
            except KeyError:
                continue
            ref = gio.dequantize_any(bt[name].data, bt[name].type).reshape(-1)
            x = (bf16_to_f32(v) if kind == "b" else np.asarray(v, dtype=np.float32)).reshape(-1)
            if x.size == ref.size:
                d = float(np.abs(x - ref).max())
                rel = d / max(1e-12, float(np.abs(ref).max()))
                print("check %-40s %-5s max |diff| %.3g (%.2g of max)" % (name, bt[name].type_name, d, rel))

    w = gio.Writer(out_p, arch=str(base.get("general.architecture")))
    gio.copy_fields(base, w, skip=lambda k: k == "general.name")
    w.add_string("general.name", flags.get("--name") or "%s + %s" % (base.get("general.name", base_p.stem), hf.name))
    replaced = []
    for t in base.tensors:
        if t.name not in new:
            w.add_tensor(t.name, t.shape, t.type, t.data)
            continue
        kind, v = new.pop(t.name)
        typ = t.type_name if t.type_name in KEEP_TYPES else "Q8_0"
        x = bf16_to_f32(v) if kind == "b" else np.asarray(v, dtype=np.float32)
        x = np.ascontiguousarray(x.reshape(-1, int(t.shape[0])))
        if x.size != int(np.prod(t.shape)):
            sys.exit("%s: %d values for the base's %s" % (t.name, x.size, t.shape))
        if typ == "BF16" and kind == "b":
            data = np.ascontiguousarray(v).view(np.uint8).reshape(-1)
        else:
            data = gio.quantize(x, typ)
        w.add_tensor(t.name, t.shape, typ, data)
        replaced.append("%s %s->%s" % (t.name, t.type_name, typ))
    w.write()
    for r in replaced:
        print("replaced", r)
    print("wrote %s (%.2f GB, %d tensors replaced) in %.0f s" % (out_p, out_p.stat().st_size / 1e9, len(replaced),
                                                               time.time() - t0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
