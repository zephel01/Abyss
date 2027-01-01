"""DeepSeek 4.1 Engram pack layouts: pure-function tests, no model file or GPU."""
from __future__ import annotations

import contextlib
import io
import pathlib
import sys
import tempfile
import unittest
from types import SimpleNamespace

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import iq_pack  # noqa: E402


class FakeTensor:
    def __init__(self, type_id, type_name, rows, physical_row_bytes, expected_row_bytes):
        self.type_id = type_id
        self.type_name = type_name
        self.shape = [256, rows]
        self.offset = 0
        self.physical_row_bytes = physical_row_bytes
        self.expected_row_bytes = expected_row_bytes

    def expected_bytes(self):
        return self.expected_row_bytes * self.shape[1]


def metadata():
    return {
        "deepseek41.block_count": 40,
        "deepseek41.ple.layers": [1, 14],
        "deepseek41.ple.head_vocab_sizes": [1] * 48,
        "deepseek41.ple.layer_multipliers": [1] * 8,
        "deepseek41.ple.heads_per_ngram": 8,
        "deepseek41.ple.ngram_size": 4,
        "deepseek41.ple.head_offsets": list(range(48)),
        "deepseek41.embedding_length_per_layer_input": 256,
        "deepseek41.engram.token_map": [0, 1, 2, 3],
        "deepseek41.engram.pad_token_id": 0,
    }


def one_metadata():
    m = metadata()
    for key in [k for k in m if k.startswith("deepseek41.ple.")]:
        del m[key]
    m.update({
        "deepseek41.engram.layers": [1, 14],
        "deepseek41.engram.primes": [1] * 48,
        "deepseek41.engram.multipliers": [1] * 8,
        "deepseek41.engram.offsets": list(range(24)) * 2,
        "deepseek41.engram.head_count": 8,
        "deepseek41.engram.key_length": 256,
        "deepseek41.engram.max_ngram_size": 4,
    })
    return m


def write_table(root, type_id=43, type_name="F8_E4M3", physical=264, expected=256, short=False, trailing=0,
                extra_tensors=0, one=False):
    rows = 48
    src = root / "engram.gguf"
    size = 192 + rows * physical - (1 if short else 0) + trailing
    src.write_bytes(b"\0" * size)
    tensor = FakeTensor(type_id, type_name, rows, physical, expected)
    gg = SimpleNamespace(data_start=192, tensors=[tensor] + [object() for _ in range(extra_tensors)])
    model = SimpleNamespace(where={"per_layer_token_embd.weight": (gg, tensor, None, src)})
    return src, SimpleNamespace(metadata=one_metadata() if one else metadata()), model


class Deepseek41EngramLayout(unittest.TestCase):
    def pack(self, root, **kwargs):
        src, g, model = write_table(root, **kwargs)
        out = root / "pack"
        out.mkdir()
        with contextlib.redirect_stdout(io.StringIO()):
            rc = iq_pack.write_engram(out, g, model)
        return rc, src, out

    def test_original_mxfp8_rows_and_offsets(self):
        with tempfile.TemporaryDirectory() as d:
            rc, src, out = self.pack(pathlib.Path(d))
            self.assertEqual(rc, 0)
            lines = (out / "engram.txt").read_text().splitlines()
            self.assertIn("format mxfp8 264", lines)
            self.assertIn(f"table 0 1 192 24 {src.resolve()}", lines)
            self.assertIn(f"table 1 14 6528 24 {src.resolve()}", lines)

    def test_original_mxfp8_one_branch_rows_and_offsets(self):
        with tempfile.TemporaryDirectory() as d:
            rc, src, out = self.pack(pathlib.Path(d), one=True)
            self.assertEqual(rc, 0)
            lines = (out / "engram.txt").read_text().splitlines()
            self.assertIn("format mxfp8 264", lines)
            self.assertIn(f"table 0 1 192 24 {src.resolve()}", lines)
            self.assertIn(f"table 1 14 6528 24 {src.resolve()}", lines)

    def test_original_mxfp8_short_file_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            rc, _, out = self.pack(pathlib.Path(d), short=True)
            self.assertEqual(rc, 1)
            self.assertFalse((out / "engram.txt").exists())

    def test_plain_f8_rows_with_a_later_tensor_are_refused(self):
        with tempfile.TemporaryDirectory() as d:
            rc, _, out = self.pack(pathlib.Path(d), physical=256, expected=256, trailing=48 * 8, extra_tensors=1)
            self.assertEqual(rc, 1)
            self.assertFalse((out / "engram.txt").exists())

    def test_original_mxfp8_requires_a_single_tensor_file(self):
        with tempfile.TemporaryDirectory() as d:
            rc, _, out = self.pack(pathlib.Path(d), extra_tensors=1)
            self.assertEqual(rc, 1)
            self.assertFalse((out / "engram.txt").exists())

    def test_ggml_rows_keep_their_existing_format(self):
        with tempfile.TemporaryDirectory() as d:
            rc, src, out = self.pack(pathlib.Path(d), type_id=8, type_name="Q8_0", physical=272, expected=272)
            self.assertEqual(rc, 0)
            lines = (out / "engram.txt").read_text().splitlines()
            self.assertIn("format ggml 8 272", lines)
            self.assertIn(f"table 0 1 192 24 {src.resolve()}", lines)
            self.assertIn(f"table 1 14 6720 24 {src.resolve()}", lines)

    def test_ple_keys_with_a_table_a_layer(self):   # (#109: convert_ds41_upstream.py's blk.N.engram_embd.weight)
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            where = {}
            for il, data_start in ((1, 192), (14, 320)):
                src = root / ("t%d.gguf" % il)
                src.write_bytes(b"\0" * (data_start + 24 * 272))
                tensor = FakeTensor(8, "Q8_0", 24, 272, 272)
                where["blk.%d.engram_embd.weight" % il] = (SimpleNamespace(data_start=data_start, tensors=[tensor]), tensor, None, src)
            out = root / "pack"
            out.mkdir()
            with contextlib.redirect_stdout(io.StringIO()):
                rc = iq_pack.write_engram(out, SimpleNamespace(metadata=metadata()), SimpleNamespace(where=where))
            self.assertEqual(rc, 0)
            lines = (out / "engram.txt").read_text().splitlines()
            self.assertIn("format ggml 8 272", lines)
            self.assertIn(f"table 0 1 192 24 {(root / 't1.gguf').resolve()}", lines)
            self.assertIn(f"table 1 14 320 24 {(root / 't14.gguf').resolve()}", lines)


if __name__ == "__main__":
    unittest.main()
