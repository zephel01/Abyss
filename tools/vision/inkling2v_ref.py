"""tools/vision/inkling2v_ref.py - the float64 numpy reference for Inkling 2's image encoder (Thinking Machines'
Inkling2VisionModel: a 23-block ViT with layer scale and a class token, axial 2-D rotary, and a two-layer projector),
on the mmproj's own weights (ggml-org's mmproj-Inkling-2-Mini-BF16.gguf, clip.projector_type "inkling2v").

Written for Abyss from the HF model's code (transformers' modeling_inkling2.py, image_processing_inkling2.py,
vision_utils.py) - read for the semantics, not transcribed, and nothing of it is imported or run.  The weights are
read with Abyss's own tools/gguf_io.py.

  preprocessing (HF's processor: no resize): RGB (an image with transparency composited onto an 8-pixel checkerboard
      of 204 / 153, (rgb * a + bg * (255 - a) + 127) // 255), padded at the right and bottom to multiples of 40 with
      -1 on the 0-255 scale, then (x / 255 - 0.5) / 0.5.  One image token = one 40 x 40 block = 2 x 2 patches of 20.
      Abyss adds a cap: a picture over `cap` image tokens is scaled down first (aspect kept, PIL bicubic) - the HF
      processor never resizes, llama.cpp bounds the tokens the same way.
  tower: the patches in merge-block order (token by token in raster order, its 2 x 2 patches row-major inside) ->
      Linear 1200 -> 1024 without bias on the patch's (row, column, channel) pixels (the GGUF stores it as a conv
      kernel [C][3][20][20]) + the learned 32 x 32 position table resampled bilinearly to the patch grid with
      half-pixel centres (align_corners False, the border clamped) -> a class token in front (class_embd +
      class_position_embd) -> pre LayerNorm (eps 1e-5) -> 23 blocks: x += ls1 * out(attn(LN1 x)), x += ls2 *
      fc2(GELU-erf(fc1(LN2 x))), the projections with biases; attention over all the picture's rows (the class
      token too), 16 heads of 64, scale 1/8, q and k rotated pairwise (interleaved pairs (2i, 2i+1)): pairs 0..15 by
      the column, 16..31 by the row, frequency 10000^(-2j/32), the patches' positions 1-based and the class token's
      (0, 0) -> the class token dropped, each token's four patch rows side by side (4096) -> mm.1 (4096 -> 4096, no
      bias), GELU-erf, mm.2 (4096 -> 2304, no bias).  No final LayerNorm.
  out: one row per image token, raster order (nx = ceil(width / 40) columns, ny = ceil(height / 40) rows).

    python inkling2v_ref.py images --out DIR                       # the test pictures (text, shapes, colours, alpha)
    python inkling2v_ref.py prep --image x.png --out x.lvi [--cap 4096]   # abyss-vision's input, as the server writes it
    python inkling2v_ref.py ref --mmproj mmproj.gguf --lvi x.lvi --out ref.npy
    python inkling2v_ref.py compare --ref ref.npy --sve out.sve
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import struct
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import gguf_io  # noqa: E402

PATCH, MERGE, TOKEN = 20, 2, 40
GRID = 32            # the learned position table's side
THETA = 10000.0      # (axial rope; transformers' default, which llama.cpp's converter also requires)


def fit_cap(w: int, h: int, cap: int) -> tuple[int, int]:
    """The size a picture is scaled to so that it takes at most cap image tokens (unchanged when it already does)."""
    if math.ceil(w / TOKEN) * math.ceil(h / TOKEN) <= cap:
        return w, h
    s = math.sqrt(cap * TOKEN * TOKEN / (w * h))
    while True:
        nw, nh = max(1, int(w * s)), max(1, int(h * s))
        if math.ceil(nw / TOKEN) * math.ceil(nh / TOKEN) <= cap:
            return nw, nh
        s *= 0.995


def to_rgb(im):
    """PIL image -> uint8 [h][w][3] as the HF processor converts it (alpha onto its checkerboard)."""
    has_alpha = im.has_transparency_data if hasattr(im, "has_transparency_data") else \
        (im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info)
    if not has_alpha:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)
    a = np.asarray(im.convert("RGBA"), dtype=np.int64)
    h, w = a.shape[:2]
    bg = np.where(((np.arange(h)[:, None] // 8) + (np.arange(w)[None, :] // 8)) % 2 == 0, 204, 153)[..., None]
    al = a[..., 3:4]
    return ((a[..., :3] * al + bg * (255 - al) + 127) // 255).astype(np.uint8)


def prepare(data_or_path, cap: int) -> bytes:
    """The server's prepared picture (Vision.prepare_inkling in serve/server.py writes the same bytes): int32
    {'LVI1', width, height} + RGB, the picture as it is (abyss-vision pads it), scaled down only over the cap."""
    import io
    from PIL import Image
    im = Image.open(io.BytesIO(data_or_path) if isinstance(data_or_path, bytes) else data_or_path)
    im.load()
    rgb = to_rgb(im)
    h, w = rgb.shape[:2]
    nw, nh = fit_cap(w, h, cap)
    if (nw, nh) != (w, h):   # (after the alpha is composited, as the processor sees the picture)
        rgb = np.asarray(Image.fromarray(rgb).resize((nw, nh), Image.BICUBIC), dtype=np.uint8)
    return struct.pack("<3i", 0x3149564C, rgb.shape[1], rgb.shape[0]) + rgb.tobytes()


def read_lvi(path):
    b = pathlib.Path(path).read_bytes()
    magic, w, h = struct.unpack("<3i", b[:12])
    assert magic == 0x3149564C, "not a prepared picture"
    return np.frombuffer(b[12:12 + w * h * 3], dtype=np.uint8).reshape(h, w, 3)


class Weights:
    def __init__(self, path):
        self.r = gguf_io.Reader(path)

    def get(self, key):
        return self.r.fields[key].value

    def __call__(self, name):
        t = self.r.by_name[name]
        v = gguf_io.dequantize(t.data, t.type).astype(np.float64)
        return v.reshape(list(reversed([int(x) for x in t.shape])))


def layer_norm(x, w, b, eps):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * w + b


_erf = np.frompyfunc(math.erf, 1, 1)


def gelu_erf(x):
    return 0.5 * x * (1.0 + _erf(x / math.sqrt(2.0)).astype(np.float64))


def axis_taps(i, n, side=GRID):
    """Bilinear taps along one axis, half-pixel centres, the border clamped: -> (index0, index1, w0, w1)."""
    src = (i + 0.5) * side / n - 0.5
    f = np.floor(src)
    t0, t1 = np.clip(f, 0, side - 1).astype(np.int64), np.clip(f + 1, 0, side - 1).astype(np.int64)
    w0, w1 = np.maximum(0.0, 1 - np.abs(src - f)), np.maximum(0.0, 1 - np.abs(src - f - 1))
    return t0, t1, w0, w1


def rope(x, ys, xs):
    """x [n][heads][64]: interleaved pairs; pair j < 16 by the column (xs), pair 16 + j by the row (ys)."""
    d = x.shape[-1]
    nf = d // 4
    inv = 1.0 / THETA ** (np.arange(0, d // 2, 2, dtype=np.float64) / (d // 2))   # [16]
    ang = np.concatenate([xs[:, None] * inv, ys[:, None] * inv], 1)              # [n][32]
    assert ang.shape[1] == 2 * nf
    c, s = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
    a, b = x[..., 0::2], x[..., 1::2]
    out = np.empty_like(x)
    out[..., 0::2] = a * c - b * s
    out[..., 1::2] = b * c + a * s
    return out


def encode(W: Weights, rgb: np.ndarray, log=print):
    h, w, _ = rgb.shape
    ny, nx = math.ceil(h / TOKEN), math.ceil(w / TOKEN)
    gh, gw = ny * MERGE, nx * MERGE
    full = np.full((ny * TOKEN, nx * TOKEN, 3), -1.0)
    full[:h, :w] = rgb.astype(np.float64)
    x = (full / 255.0 - 0.5) / 0.5
    # patches in merge-block order: (token row, token col, in-row, in-col), each patch's pixels (c, ky, kx)
    p = x.reshape(ny, MERGE, PATCH, nx, MERGE, PATCH, 3).transpose(0, 3, 1, 4, 6, 2, 5)
    p = p.reshape(ny * nx * MERGE * MERGE, 3 * PATCH * PATCH)
    tr = np.arange(ny)[:, None, None, None]
    tc = np.arange(nx)[None, :, None, None]
    iy = np.arange(MERGE)[None, None, :, None]
    ix = np.arange(MERGE)[None, None, None, :]
    prow = np.broadcast_to(tr * MERGE + iy, (ny, nx, MERGE, MERGE)).reshape(-1).astype(np.float64)
    pcol = np.broadcast_to(tc * MERGE + ix, (ny, nx, MERGE, MERGE)).reshape(-1).astype(np.float64)
    hs = p @ W("v.patch_embd.weight").reshape(-1, 3 * PATCH * PATCH).T
    pe = W("v.position_embd.weight")
    h0, h1, hw0, hw1 = axis_taps(prow, gh)
    c0, c1, cw0, cw1 = axis_taps(pcol, gw)
    hs = hs + (pe[h0 * GRID + c0] * (hw0 * cw0)[:, None] + pe[h0 * GRID + c1] * (hw0 * cw1)[:, None] +
               pe[h1 * GRID + c0] * (hw1 * cw0)[:, None] + pe[h1 * GRID + c1] * (hw1 * cw1)[:, None])
    cls = W("v.class_embd") + W("v.class_position_embd.weight")
    hs = np.concatenate([cls[None, :], hs], 0)
    ys = np.concatenate([[0.0], prow + 1])
    xs = np.concatenate([[0.0], pcol + 1])
    eps = float(W.get("clip.vision.attention.layer_norm_epsilon"))
    hs = layer_norm(hs, W("v.pre_ln.weight"), W("v.pre_ln.bias"), eps)
    nl = int(W.get("clip.vision.block_count"))
    nh = int(W.get("clip.vision.attention.head_count"))
    C = hs.shape[1]
    dh = C // nh
    for il in range(nl):
        P = f"v.blk.{il}."
        y = layer_norm(hs, W(P + "ln1.weight"), W(P + "ln1.bias"), eps)
        q = (y @ W(P + "attn_q.weight").T + W(P + "attn_q.bias")).reshape(-1, nh, dh)
        k = (y @ W(P + "attn_k.weight").T + W(P + "attn_k.bias")).reshape(-1, nh, dh)
        v = (y @ W(P + "attn_v.weight").T + W(P + "attn_v.bias")).reshape(-1, nh, dh)
        q, k = rope(q, ys, xs), rope(k, ys, xs)
        o = np.empty_like(q)
        for hh in range(nh):
            sc = q[:, hh] @ k[:, hh].T * dh ** -0.5
            sc = np.exp(sc - sc.max(1, keepdims=True))
            o[:, hh] = (sc / sc.sum(1, keepdims=True)) @ v[:, hh]
        a = o.reshape(-1, C) @ W(P + "attn_out.weight").T + W(P + "attn_out.bias")
        hs = hs + W(P + "ls1.weight") * a
        y = layer_norm(hs, W(P + "ln2.weight"), W(P + "ln2.bias"), eps)
        y = gelu_erf(y @ W(P + "ffn_up.weight").T + W(P + "ffn_up.bias"))
        hs = hs + W(P + "ls2.weight") * (y @ W(P + "ffn_down.weight").T + W(P + "ffn_down.bias"))
        if log and (il % 8 == 7 or il == nl - 1):
            log(f"  block {il + 1}/{nl}")
    m = hs[1:].reshape(-1, MERGE * MERGE * C)
    m = gelu_erf(m @ W("mm.1.weight").T)
    m = m @ W("mm.2.weight").T
    return m, nx, ny


def cmd_ref(a):
    rgb = read_lvi(a.lvi)
    W = Weights(a.mmproj)
    print(f"{a.lvi}: {rgb.shape[1]}x{rgb.shape[0]} pixels")
    emb, nx, ny = encode(W, rgb)
    np.save(a.out, emb)
    print(f"wrote {a.out}: {emb.shape[0]} rows x {emb.shape[1]} (grid {nx}x{ny})")


def cmd_prep(a):
    b = prepare(a.image, a.cap)
    pathlib.Path(a.out).write_bytes(b)
    w, h = struct.unpack("<2i", b[4:12])
    print(f"wrote {a.out}: {w}x{h} -> {math.ceil(w / TOKEN)}x{math.ceil(h / TOKEN)} image tokens")


def read_sve(path):
    b = pathlib.Path(path).read_bytes()
    magic, n, nx, ny, e = struct.unpack("<5i", b[:20])
    assert magic == 0x31455653, "not a strata-vision record"
    return np.frombuffer(b[20:20 + 4 * n * e], dtype=np.float32).reshape(n, e).astype(np.float64), nx, ny


def cmd_compare(a):
    ref = np.load(a.ref)
    got, nx, ny = read_sve(a.sve)
    assert got.shape == ref.shape, f"shapes differ: {got.shape} vs {ref.shape}"
    cos = (got * ref).sum(1) / (np.linalg.norm(got, axis=1) * np.linalg.norm(ref, axis=1) + 1e-30)
    rel = np.linalg.norm(got - ref) / np.linalg.norm(ref)
    mx = np.abs(got - ref).max()
    print(f"{got.shape[0]} rows x {got.shape[1]} (grid {nx}x{ny}): cosine per row min {cos.min():.6f} mean "
          f"{cos.mean():.6f}, max abs error {mx:.3e} (largest |ref| {np.abs(ref).max():.3e}), relative error {rel:.2e}")


def cmd_images(a):
    """Simple local test pictures: words, shapes, colour bars, a transparent logo, a wide strip."""
    from PIL import Image, ImageDraw, ImageFont
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    def font(n):
        for f in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "DejaVuSans-Bold.ttf"):
            try:
                return ImageFont.truetype(f, n)
            except OSError:
                pass
        return ImageFont.load_default()

    im = Image.new("RGB", (640, 360), "white")
    d = ImageDraw.Draw(im)
    d.text((40, 120), "ABYSS 2026", fill="black", font=font(80))
    d.text((40, 240), "blue sky, red sun", fill=(30, 60, 200), font=font(36))
    im.save(out / "text.png")
    im = Image.new("RGB", (600, 400), (235, 235, 235))
    d = ImageDraw.Draw(im)
    d.ellipse((40, 100, 220, 280), fill=(220, 30, 30))
    d.rectangle((250, 100, 400, 280), fill=(30, 160, 60))
    d.polygon([(430, 280), (505, 100), (580, 280)], fill=(30, 60, 220))
    im.save(out / "shapes.png")
    im = Image.new("RGB", (480, 320))
    d = ImageDraw.Draw(im)
    for i, c in enumerate([(255, 0, 0), (255, 165, 0), (255, 255, 0), (0, 160, 0), (0, 0, 255), (128, 0, 128)]):
        d.rectangle((i * 80, 0, i * 80 + 79, 319), fill=c)
    im.save(out / "colors.png")
    im = Image.new("RGBA", (300, 300), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.ellipse((50, 50, 250, 250), fill=(250, 200, 0, 255))
    d.text((95, 120), "OK", fill=(0, 0, 0, 255), font=font(60))
    im.save(out / "alpha.png")
    im = Image.new("RGB", (1000, 130), "navy")
    ImageDraw.Draw(im).text((20, 30), "3 + 4 = ?", fill="white", font=font(64))
    im.save(out / "wide.png")
    print("wrote", ", ".join(sorted(p.name for p in out.glob("*.png"))))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("images")
    p.add_argument("--out", required=True)
    p = sub.add_parser("prep")
    p.add_argument("--image", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--cap", type=int, default=4096)
    p = sub.add_parser("ref")
    p.add_argument("--mmproj", required=True)
    p.add_argument("--lvi", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("compare")
    p.add_argument("--ref", required=True)
    p.add_argument("--sve", required=True)
    a = ap.parse_args()
    {"images": cmd_images, "prep": cmd_prep, "ref": cmd_ref, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
