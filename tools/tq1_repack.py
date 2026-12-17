"""tools/tq1_repack.py - a GGUF's TQ1_0 tensors rewritten as PTQ1_0, losslessly (LoyalAI's Loyal 6GB).

    python tools/tq1_repack.py --gguf loyal-6gb.gguf --out loyal-6gb-PTQ1_0.gguf

TQ1_0 (ggml) and PTQ1_0 (PrismML's, the Ternary Bonsai files) hold the same thing - ternary values (-1 / 0 / 1) times an
FP16 scale, five trits a byte - in different blocks:

  TQ1_0   256 values in 54 bytes: qs[48], qh[4], d.  Element r (ggml's dequantize_row_tq1_0): r < 160 -> qs[r % 32],
          trit r / 32; r < 240 -> qs[32 + (r - 160) % 16], trit (r - 160) / 16; else qh[(r - 240) % 4], trit (r - 240) / 4.
  PTQ1_0  128 values in 28 bytes: qs[24], qh[2], d.  Element e (qtypes.cpp's dq_ptq1_0): e < 80 -> qs[e % 16], trit
          e / 16; e < 120 -> qs[16 + (e - 80) % 8], trit (e - 80) / 8; else qh[24 + (e - 120) % 2], trit (e - 120) / 2.

Trit n of a byte b is ((uint8) (b * 3^n) * 3) >> 8 (0..2 meaning -1..1) in both.  Each TQ1_0 block becomes two PTQ1_0
blocks with the same d: the values are the same floats, bit for bit (test_tq1_repack.py), and every PTQ1_0 path of the
engine (the token GEMV, the prompt GEMM, the CPU lane) reads them unchanged.  The file grows by 2 bytes a 256 values
(+3.7% on those tensors).  Every other tensor and every key is copied as it is; the key abyss.tq1_repack records the
step.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gguf_io as G  # noqa: E402

TQ1_0, PTQ1_0 = 34, 143
_P3 = np.array([1, 3, 9, 27, 81], dtype=np.uint32)
# TRIT[b, n]: trit n (0..2) of byte b - the decoders' arithmetic
TRIT = ((((np.arange(256, dtype=np.uint32)[:, None] * _P3[None, :]) & 0xFF) * 3) >> 8).astype(np.uint8)


def _encode(t: np.ndarray, ntrits: int) -> np.ndarray:
    """(..., ntrits) trits 0..2 (trit n first) -> bytes, ggml's quantize_row_tq1_0 arithmetic: q = sum t_n 3^(4-n) (a
    4-trit byte as if its fifth were 0), byte = (q * 256 + 242) / 243."""
    q = np.zeros(t.shape[:-1], dtype=np.uint32)
    for n in range(5):
        q = q * 3 + (t[..., n].astype(np.uint32) if n < ntrits else 0)
    return ((q * 256 + 242) // 243).astype(np.uint8)


def tq1_trits(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """TQ1_0 blocks -> (trits (nb, 256) uint8 in element order, d bytes (nb, 2))."""
    b = np.ascontiguousarray(raw).reshape(-1).view(np.uint8).reshape(-1, 54)
    nb = b.shape[0]
    t = np.empty((nb, 256), dtype=np.uint8)
    t[:, 0:160] = TRIT[b[:, 0:32]].transpose(0, 2, 1).reshape(nb, 160)          # n * 32 + m
    t[:, 160:240] = TRIT[b[:, 32:48]].transpose(0, 2, 1).reshape(nb, 80)        # 160 + n * 16 + m
    t[:, 240:256] = TRIT[b[:, 48:52]][:, :, :4].transpose(0, 2, 1).reshape(nb, 16)   # 240 + n * 4 + j
    return t, b[:, 52:54]


def ptq1_trits(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """PTQ1_0 blocks -> (trits (nb, 128) uint8 in element order, d bytes (nb, 2))."""
    b = np.ascontiguousarray(raw).reshape(-1).view(np.uint8).reshape(-1, 28)
    nb = b.shape[0]
    t = np.empty((nb, 128), dtype=np.uint8)
    t[:, 0:80] = TRIT[b[:, 0:16]].transpose(0, 2, 1).reshape(nb, 80)            # n * 16 + m
    t[:, 80:120] = TRIT[b[:, 16:24]].transpose(0, 2, 1).reshape(nb, 40)         # 80 + n * 8 + m
    t[:, 120:128] = TRIT[b[:, 24:26]][:, :, :4].transpose(0, 2, 1).reshape(nb, 8)    # 120 + n * 2 + h
    return t, b[:, 26:28]


def repack(raw: np.ndarray) -> np.ndarray:
    """TQ1_0 blocks (a flat byte array, n * 54) -> PTQ1_0 blocks (n * 2 * 28 bytes), the same values."""
    t, d = tq1_trits(raw)
    nb = t.shape[0]
    h = t.reshape(nb * 2, 128)                                   # each half one PTQ1_0 block
    out = np.empty((nb * 2, 28), dtype=np.uint8)
    out[:, 0:16] = _encode(h[:, 0:80].reshape(-1, 5, 16).transpose(0, 2, 1), 5)
    out[:, 16:24] = _encode(h[:, 80:120].reshape(-1, 5, 8).transpose(0, 2, 1), 5)
    out[:, 24:26] = _encode(h[:, 120:128].reshape(-1, 4, 2).transpose(0, 2, 1), 4)
    out[:, 26:28] = np.repeat(d, 2, axis=0)
    return out.reshape(-1)


def dequantize(raw: np.ndarray, t: int) -> np.ndarray:
    """TQ1_0 or PTQ1_0 blocks -> float32 values: (trit - 1) * d, the decoders' products."""
    tr, d = tq1_trits(raw) if t == TQ1_0 else ptq1_trits(raw)
    df = np.ascontiguousarray(d).view("<f2").astype(np.float32)          # (nb, 1)
    return ((tr.astype(np.float32) - 1.0) * df).reshape(-1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--gguf", required=True, help="the TQ1_0 GGUF")
    ap.add_argument("--out", required=True, help="the PTQ1_0 GGUF to write")
    a = ap.parse_args(argv)
    src, out = Path(a.gguf), Path(a.out)
    if src.resolve() == out.resolve():
        print("tq1_repack: --out must be another file")
        return 1
    r = G.Reader(src)
    n_tq = sum(t.type == TQ1_0 for t in r.tensors)
    if n_tq == 0:
        print("tq1_repack: %s has no TQ1_0 tensor" % src)
        return 1
    if "abyss.tq1_repack" in r.fields:
        print("tq1_repack: %s was repacked already" % src)
        return 1
    arch = r.get("general.architecture")
    tmp = out.with_name(out.name + ".part")
    w = G.Writer(tmp, arch)
    G.copy_fields(r, w)
    w.add_string("abyss.tq1_repack", "TQ1_0 -> PTQ1_0 (the same ternary values, two PTQ1_0 blocks a TQ1_0 block)")
    for t in r.tensors:
        if t.type == TQ1_0:
            w.add_tensor(t.name, t.shape, PTQ1_0, (lambda t=t: repack(t.data)))
        else:
            w.add_tensor(t.name, t.shape, t.type, t.data)
    done = [0]

    def progress(name):
        done[0] += 1
        if done[0] % 50 == 0 or done[0] == len(r.tensors):
            print("  %d / %d tensors" % (done[0], len(r.tensors)), flush=True)

    w.write(progress)
    os.replace(tmp, out)
    print("tq1_repack: %d TQ1_0 tensors -> PTQ1_0: %s (%.2f GB)" % (n_tq, out, out.stat().st_size / 1e9))
    return 0


if __name__ == "__main__":
    sys.exit(main())
