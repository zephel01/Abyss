"""tools/agnes_dflash2_convert.py - Agnes-3.1-Pro's DFlash 2 drafter (Dyluhn/Agnes-3.1-Pro-DFlash2, Apache-2.0: one BF16
model.safetensors + config.json) to the GGUF Abyss's drafter path reads (src/core/dflash2.cu, STRATA_Q4X_DFLASH).

usage: agnes_dflash2_convert.py <hf folder> <out.gguf> [--outtype=q8_0|bf16]

It is Qwen3.8-Flash-Next's drafter (32 query heads over 8 KV heads of 128 at width 2560, ff 7680, the whole block
attended, the mean of the 4 hyper-connection streams as the features) tuned on Agnes-3.1-Pro, whose 56 layers hold
Flash-Next's layers 20-23 three times: the taps 25 / 35 / 45 are 33 / 43 / 53 here.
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

TAPS = [5, 15, 33, 43, 53]
SOURCE = "Dyluhn/Agnes-3.1-Pro-DFlash2"


def check(cfg: dict) -> None:
    dc = cfg.get("dflash_config", {})
    want = {"architectures": ["DFlash2DraftModel"], "hidden_size": 2560, "num_hidden_layers": 5, "num_target_layers": 56,
            "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128, "intermediate_size": 7680,
            "vocab_size": 248320, "sliding_window": 2048, "is_causal": False}
    bad = [k for k, v in want.items() if cfg.get(k) != v]
    for k, v in {"target_layer_ids": TAPS, "stream_mean": 1, "block_size": 8, "conv_kernel_size": 2, "conv_group_size": 16,
                 "selector_rank": 256, "selector_top_k": 16, "mask_token_id": 248077}.items():
        if dc.get(k) != v:
            bad.append("dflash_config." + k)
    if dc.get("final_logit_softcapping") is not None or dc.get("output_multiplier", 1.0) != 1.0:
        bad.append("dflash_config.final_logit_softcapping / output_multiplier")
    if bad:
        raise SystemExit("not Agnes-3.1-Pro's DFlash 2 drafter (config.json: %s)" % ", ".join(bad))


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    flags = dict((a.split("=", 1) + [""])[:2] for a in argv if a.startswith("--"))
    args = [a for a in argv if not a.startswith("--")]
    wt = {"q8_0": 8, "bf16": 30}.get(flags.get("--outtype", "q8_0").lower())
    if len(args) != 2 or wt is None:
        print(__doc__)
        return 2
    src = Path(args[0])
    cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    check(cfg)
    convert(src, Path(args[1]), cfg, wt)
    return 0


def convert(src: Path, out: Path, cfg: dict, wt: int = 8, layers: list[int] | None = None) -> None:
    """The GGUF from the folder's tensors and its (checked) config.json."""
    dc = cfg["dflash_config"]
    w = gio.Writer(out, arch="dflash")
    w.add_string("general.name", "Agnes-3.1-Pro-DFlash2")
    w.add_string("general.source.repo", SOURCE)
    a = "dflash."
    w.add_string(a + "target_arch", "qwen4exp")
    for k, v in (("block_count", "num_hidden_layers"), ("embedding_length", "hidden_size"),
                 ("feed_forward_length", "intermediate_size"), ("attention.head_count", "num_attention_heads"),
                 ("attention.head_count_kv", "num_key_value_heads"), ("attention.key_length", "head_dim"),
                 ("attention.value_length", "head_dim"), ("attention.sliding_window", "sliding_window"),
                 ("rope.dimension_count", "head_dim")):
        w.add_uint32(a + k, cfg[v])
    w.add_float32(a + "attention.layer_norm_rms_epsilon", cfg["rms_norm_eps"])
    w.add_bool(a + "attention.causal", False)
    w.add_float32(a + "rope.freq_base", float(cfg["rope_parameters"]["rope_theta"]))
    for k in ("block_size", "conv_kernel_size", "conv_group_size", "selector_rank", "selector_top_k"):
        w.add_uint32(a + k, dc[k])
    w.add_array(a + "target_layers", layers or LAYERS, gio.I32)
    w.add_string(a + "target_feature", "stream_mean")
    w.add_uint32("tokenizer.ggml.mask_token_id", dc["mask_token_id"])
    total, t0 = 0, time.time()
    for name, fn, kind in tensors(SafeTensors(src), cfg):
        x = fn()
        t = wt if kind == "w" and x.ndim == 2 else 0
        data = gio.quantize(np.ascontiguousarray(x, dtype=np.float32), t)
        w.add_tensor(name, list(reversed(x.shape)), t, data)
        total += data.nbytes
    w.write()
    print("%s: %d tensors, %.1f MB (%s weights), %.0f s" % (out, len(w.tensors), total / 1e6, gio.type_name(wt),
                                                          time.time() - t0))


LAYERS = [t + 1 for t in TAPS]   # (the layers the taps enter: Abyss's capture points)


if __name__ == "__main__":
    sys.exit(main())
