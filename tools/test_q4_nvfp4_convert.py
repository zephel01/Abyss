"""tools/q4_nvfp4_convert.py: ModelOpt's NVFP4 rows to ggml's block_nvfp4 only move bytes and nibbles - the values the
engine's dw<40> / dq_nvfp4 read (ggml's layout: a block's 4 UE4M3 scales, then sub-block s's value j in byte 8s + j's low
nibble and value j + 8 in its high one) are the ones ModelOpt's packing means (value 2k in byte k's low nibble, 2k + 1
in its high one, a scale a 16 values); the FP8 E4M3 table is the standard one.  No model needed."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gguf_io as G  # noqa: E402
import q4_nvfp4_convert as C  # noqa: E402


def modelopt_values(packed: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """The values a ModelOpt NVFP4 row means (the second-level scale left out)."""
    rows, half = packed.shape
    codes = np.empty((rows, half * 2), dtype=np.uint8)
    codes[:, 0::2] = packed & 0x0F
    codes[:, 1::2] = packed >> 4
    s = C.e4m3_lut()[scale]
    return C.E2M1[codes] * np.repeat(s, 16, axis=1)


class T(unittest.TestCase):
    def test_repack_values(self):
        rng = np.random.default_rng(1)
        rows, n = 5, 256
        packed = rng.integers(0, 256, (rows, n // 2), dtype=np.uint8)
        scale = rng.integers(1, 0x7F, (rows, n // 16), dtype=np.uint8)   # positive, not NaN
        b = C.nvfp4_blocks(packed, scale)
        self.assertEqual(b.shape, (rows, n // 64 * 36))
        self.assertEqual(b.nbytes, G.nbytes(G.TYPE_ID["NVFP4"], [n, rows]))
        got = C.nvfp4_dequant_ggml(b, n, 1.0)
        np.testing.assert_array_equal(got, modelopt_values(packed, scale))
        # the second-level scale multiplies every value
        np.testing.assert_array_equal(C.nvfp4_dequant_ggml(b, n, 0.25), got * np.float32(0.25))

    def test_layout_bytes(self):
        # one block: value i = code i % 16 so each nibble's place is visible
        codes = (np.arange(64) % 16).astype(np.uint8)
        packed = (codes[0::2] | (codes[1::2] << 4)).reshape(1, 32)
        scale = np.array([[0x38, 0x40, 0x48, 0x30]], dtype=np.uint8)
        b = C.nvfp4_blocks(packed, scale).reshape(-1)
        self.assertEqual(list(b[:4]), [0x38, 0x40, 0x48, 0x30])
        for s in range(4):
            for j in range(8):
                byte = b[4 + 8 * s + j]
                self.assertEqual(byte & 0xF, codes[16 * s + j])
                self.assertEqual(byte >> 4, codes[16 * s + j + 8])

    def test_e4m3(self):
        lut = C.e4m3_lut()
        self.assertEqual(lut[0x38], 1.0)      # exponent 7 = bias
        self.assertEqual(lut[0x7E], 448.0)    # the largest finite
        self.assertEqual(lut[0x01], 2.0 ** -9)  # the smallest subnormal
        self.assertEqual(lut[0xB8], -1.0)
        self.assertTrue(np.isnan(lut[0x7F]))

    def test_tiled_v(self):
        # value heads grouped by key head (k0: v0 v1, k1: v0 v1) -> tiled (v0 of each key head, then v1)
        x = np.arange(8).reshape(4, 2)   # n_k 2, per_k 2, hd 1, two columns
        np.testing.assert_array_equal(C.tiled_v(x, 0, 2, 2, 1)[:, 0], [0, 4, 2, 6])


if __name__ == "__main__":
    unittest.main()
