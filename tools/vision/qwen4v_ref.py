"""tools/vision/qwen4v_ref.py - the float64 numpy reference for Qwen4-35B-A3B's image encoder (Qwen4MoeVisionModel,
the mmproj's projector type qwen3vl_merger), on the mmproj's own weights.

Written for Abyss from the HF model's code (transformers' modeling_qwen4_moe.py, Qwen2VLImageProcessorFast) - read
for the semantics, not transcribed, and nothing of it is imported or run.  The tower is Ling-3.2-air's (ling3vl_ref.py,
whose helpers this reuses): the same 27-block ViT (1152 wide, 16 heads of 72, 2-D rotary on NEOX halves of 36,
theta 10000), the 48 x 48 learned position grid resampled bilinearly with corners aligned, the 3-D patch conv on one
frame repeated (the two time slices' kernels added).  What differs:

  preprocessing: smart_resize to multiples of 32 within [65536, cap * 1024] pixels, mean / std 0.5 (the mmproj's
      clip.vision.image_mean / image_std) instead of CLIP's.
  merger: LayerNorm per patch (v.post_ln, eps 1e-6) -> 2x2 patches side by side (4608) -> mm.0 4608 -> 4608 + bias,
      GELU (erf), mm.2 4608 -> 2048 + bias.  No DeepStack (deepstack_visual_indexes is empty).
  out: one row per 2x2 block, raster order over the merged grid (nx = columns / 2, ny = rows / 2) - the order the
      HF processor's merge-block patch layout gives the image tokens.

    python qwen4v_ref.py ref --mmproj mmproj-BF16.gguf --image x.png --out ref.npy [--cap 1024]
    python qwen4v_ref.py prep --image x.png --out x.lvi [--cap 1024]   # abyss-vision's input, by hand
    python qwen4v_ref.py compare --ref ref.npy --sve out.sve
    (the test pictures: ling3vl_ref.py images --out DIR)
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import struct
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import ling3vl_ref as L  # noqa: E402

FACTOR = 32
MIN_PIXELS = 65536


def load_rgb(path, cap: int):
    """-> uint8 [h][w][3], resized as the HF processor does (multiples of 32, at least 65536 pixels)."""
    from PIL import Image
    im = Image.open(path).convert("RGB")
    w, h = im.size
    rh, rw = L.smart_resize(h, w, factor=FACTOR, min_pixels=MIN_PIXELS, max_pixels=cap * FACTOR * FACTOR)
    if (rw, rh) != (w, h):
        im = im.resize((rw, rh), Image.BICUBIC)
    return np.asarray(im, dtype=np.uint8)


def file_array(W, key, default):
    try:
        v = W.r.get(key)
        return np.array([float(x) for x in v]) if v is not None else np.array(default)
    except Exception:
        return np.array(default)


def encode(W: L.Weights, rgb: np.ndarray, log=print):
    h, w, _ = rgb.shape
    P = L.PATCH
    gh, gw = h // P, w // P
    mean = file_array(W, "clip.vision.image_mean", [0.5, 0.5, 0.5])
    std = file_array(W, "clip.vision.image_std", [0.5, 0.5, 0.5])
    x = (rgb.astype(np.float64) / 255.0 - mean) / std
    p = x.reshape(gh, P, gw, P, 3).transpose(0, 2, 4, 1, 3).reshape(gh * gw, 3 * P * P)
    k = (W("v.patch_embd.weight") + W("v.patch_embd.weight.1")).reshape(-1, 3 * P * P)
    hs = p @ k.T + W("v.patch_embd.bias")
    hs = hs + L.pos_grid(W("v.position_embd.weight"), gh, gw)
    ys, xs = np.repeat(np.arange(gh), gw).astype(np.float64), np.tile(np.arange(gw), gh).astype(np.float64)
    nl = int(W.r.get("clip.vision.block_count"))
    nh = int(W.r.get("clip.vision.attention.head_count"))
    eps = float(W.r.get("clip.vision.attention.layer_norm_epsilon") or 1e-6)
    C = hs.shape[1]
    dh = C // nh
    for il in range(nl):
        B = f"v.blk.{il}."
        y = L.layer_norm(hs, W(B + "ln1.weight"), W(B + "ln1.bias"), eps)
        qkv = y @ W(B + "attn_qkv.weight").T + W(B + "attn_qkv.bias")
        q, kk, v = (qkv[:, i * C:(i + 1) * C].reshape(-1, nh, dh) for i in range(3))
        q, kk = L.rope2d(q, ys, xs), L.rope2d(kk, ys, xs)
        o = np.empty_like(q)
        for hh in range(nh):
            sc = q[:, hh] @ kk[:, hh].T * dh ** -0.5
            sc = np.exp(sc - sc.max(1, keepdims=True))
            o[:, hh] = (sc / sc.sum(1, keepdims=True)) @ v[:, hh]
        hs = hs + o.reshape(-1, C) @ W(B + "attn_out.weight").T + W(B + "attn_out.bias")
        y = L.layer_norm(hs, W(B + "ln2.weight"), W(B + "ln2.bias"), eps)
        y = L.gelu_tanh(y @ W(B + "ffn_up.weight").T + W(B + "ffn_up.bias"))
        hs = hs + y @ W(B + "ffn_down.weight").T + W(B + "ffn_down.bias")
        if log and (il % 9 == 8 or il == nl - 1):
            log(f"  block {il + 1}/{nl}")
    hs = L.layer_norm(hs, W("v.post_ln.weight"), W("v.post_ln.bias"), eps)
    m = hs.reshape(gh // 2, 2, gw // 2, 2, C).transpose(0, 2, 1, 3, 4).reshape(-1, 4 * C)   # (dy, dx) row-major
    m = L.gelu_erf(m @ W("mm.0.weight").T + W("mm.0.bias"))
    m = m @ W("mm.2.weight").T + W("mm.2.bias")
    return m, gw // 2, gh // 2


def cmd_ref(a):
    rgb = load_rgb(a.image, a.cap)
    W = L.Weights(a.mmproj)
    print(f"{a.image}: {rgb.shape[1]}x{rgb.shape[0]} pixels -> {rgb.shape[1] // 32}x{rgb.shape[0] // 32} rows")
    emb, nx, ny = encode(W, rgb)
    np.save(a.out, emb)
    pathlib.Path(a.out).with_suffix(".grid.json").write_text(json.dumps({"nx": nx, "ny": ny}))
    print(f"wrote {a.out}: {emb.shape[0]} rows x {emb.shape[1]} (grid {nx}x{ny})")


def cmd_prep(a):
    rgb = load_rgb(a.image, a.cap)
    with open(a.out, "wb") as f:
        f.write(struct.pack("<3i", 0x3149564C, rgb.shape[1], rgb.shape[0]))
        f.write(rgb.tobytes())
    print(f"wrote {a.out}: {rgb.shape[1]}x{rgb.shape[0]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ref")
    p.add_argument("--mmproj", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--cap", type=int, default=1024, help="image token cap (max pixels = cap * 1024)")
    p = sub.add_parser("prep")
    p.add_argument("--image", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--cap", type=int, default=1024)
    p = sub.add_parser("compare")
    p.add_argument("--ref", required=True)
    p.add_argument("--sve", required=True)
    a = ap.parse_args()
    {"ref": cmd_ref, "prep": cmd_prep, "compare": L.cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
