"""tools/tq1_repack.py: TQ1_0 blocks rewritten as PTQ1_0 give the same floats, bit for bit - against straight
transliterations of ggml's dequantize_row_tq1_0 and the engine's dq_ptq1_0 (src/kernels/qtypes.cpp); every trit
tuple encodes and decodes back; a small GGUF goes through the tool with its keys and other tensors untouched."""
from __future__ import annotations

import itertools
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gguf_io as G  # noqa: E402
import tq1_repack as R  # noqa: E402

POW3 = [1, 3, 9, 27, 81, 243]


def trit(b: int, n: int) -> int:
    return (((b * POW3[n]) & 0xFF) * 3 >> 8) - 1


def f16(b: bytes) -> float:
    return float(np.frombuffer(b, dtype="<f2")[0])


def ggml_tq1_0(raw: bytes) -> list[np.float32]:
    """ggml-quants.c dequantize_row_tq1_0, loop for loop."""
    y = []
    for i in range(len(raw) // 54):
        x = raw[54 * i:54 * (i + 1)]
        qs, qh, d = x[0:48], x[48:52], np.float32(f16(x[52:54]))
        for j in range(0, 48 - 48 % 32, 32):
            for n in range(5):
                for m in range(32):
                    y.append(np.float32(trit(qs[j + m], n)) * d)
        for j in range(48 - 48 % 32, 48, 16):
            for n in range(5):
                for m in range(16):
                    y.append(np.float32(trit(qs[j + m], n)) * d)
        for n in range(4):
            for j in range(4):
                y.append(np.float32(trit(qh[j], n)) * d)
    return y


def engine_ptq1_0(raw: bytes) -> list[np.float32]:
    """qtypes.cpp dq_ptq1_0, loop for loop."""
    y = []
    for i in range(len(raw) // 28):
        b = raw[28 * i:28 * (i + 1)]
        d = np.float32(f16(b[26:28]))
        blk = [None] * 128
        for t in range(5):
            for m in range(16):
                blk[t * 16 + m] = np.float32(trit(b[m], t)) * d
        for t in range(5):
            for m in range(8):
                blk[80 + t * 8 + m] = np.float32(trit(b[16 + m], t)) * d
        for t in range(4):
            for h in range(2):
                blk[120 + t * 2 + h] = np.float32(trit(b[24 + h], t)) * d
        y += blk
    return y


def random_tq1(rng, nblocks: int) -> np.ndarray:
    b = rng.integers(0, 256, size=(nblocks, 54), dtype=np.uint8)   # any byte decodes to trits: also non-canonical ones
    b[:, 52:54] = rng.uniform(-0.05, 0.05, size=(nblocks, 1)).astype("<f2").view(np.uint8)
    return b.reshape(-1)


class Repack(unittest.TestCase):
    def test_encode_roundtrip(self):
        for k in (5, 4):
            tup = np.array(list(itertools.product(range(3), repeat=k)), dtype=np.uint8)
            b = R._encode(tup, k)
            self.assertTrue(np.array_equal(R.TRIT[b][:, :k], tup), "every %d-trit tuple decodes back" % k)

    def test_same_floats_as_ggml(self):
        rng = np.random.default_rng(7)
        raw = random_tq1(rng, 24)
        ref = np.array(ggml_tq1_0(raw.tobytes()), dtype=np.float32)
        out = R.repack(raw)
        self.assertEqual(out.size, 24 * 2 * 28)
        got = np.array(engine_ptq1_0(out.tobytes()), dtype=np.float32)
        self.assertTrue(np.array_equal(ref.view(np.uint32), got.view(np.uint32)))
        # the vectorized decoders agree with the loops too
        self.assertTrue(np.array_equal(R.dequantize(raw, R.TQ1_0).view(np.uint32), ref.view(np.uint32)))
        self.assertTrue(np.array_equal(G.dequantize(out, R.PTQ1_0).view(np.uint32), ref.view(np.uint32)))

    def test_canonical_bytes_unchanged_by_second_pass(self):
        # a PTQ1_0 block re-encoded from its own trits is the same bytes (the encoding is canonical)
        rng = np.random.default_rng(3)
        out = R.repack(random_tq1(rng, 8)).reshape(-1, 28)
        tr, _ = R.ptq1_trits(out)
        again = np.empty_like(out)
        again[:, 0:16] = R._encode(tr[:, 0:80].reshape(-1, 5, 16).transpose(0, 2, 1), 5)
        again[:, 16:24] = R._encode(tr[:, 80:120].reshape(-1, 5, 8).transpose(0, 2, 1), 5)
        again[:, 24:26] = R._encode(tr[:, 120:128].reshape(-1, 4, 2).transpose(0, 2, 1), 4)
        again[:, 26:28] = out[:, 26:28]
        self.assertTrue(np.array_equal(again, out))

    def test_file(self):
        rng = np.random.default_rng(11)
        with tempfile.TemporaryDirectory() as d:
            src, dst = Path(d) / "m.gguf", Path(d) / "m-PTQ1_0.gguf"
            w = G.Writer(src, "qwen35")
            w.add_uint32("qwen35.block_count", 2)
            w.add_string("prism.hadamard.sign_mode", "explicit-post")
            w.add_array("prism.hadamard.sign_widths", [512], G.I32)
            tq = random_tq1(rng, 2 * 4)          # [512, 4]: 2 blocks a row
            f32 = rng.standard_normal(512).astype("<f4")
            w.add_tensor("blk.0.ffn_up.weight", [512, 4], "TQ1_0", tq)
            w.add_tensor("blk.0.attn_norm.weight", [512], "F32", f32.view(np.uint8))
            w.write()
            self.assertEqual(R.main(["--gguf", str(src), "--out", str(dst)]), 0)
            r = G.Reader(dst)
            self.assertEqual(r.get("prism.hadamard.sign_mode"), "explicit-post")
            self.assertEqual(r.get("qwen35.block_count"), 2)
            self.assertIn("abyss.tq1_repack", r.fields)
            up = r.by_name["blk.0.ffn_up.weight"]
            self.assertEqual((up.type, up.shape), (R.PTQ1_0, [512, 4]))
            self.assertTrue(np.array_equal(G.dequantize(up.data, R.PTQ1_0), R.dequantize(tq, R.TQ1_0)))
            self.assertTrue(np.array_equal(r.by_name["blk.0.attn_norm.weight"].data, f32.view(np.uint8)))
            # a second pass refuses (nothing left to repack)
            self.assertEqual(R.main(["--gguf", str(dst), "--out", str(Path(d) / "x.gguf")]), 1)
            del r, up


if __name__ == "__main__":
    unittest.main()
