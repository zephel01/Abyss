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


def write_table(root, type_id=43, type_name="F8_E4M3", physical=264, expected=256, short=False):
    rows = 48
    src = root / "engram.gguf"
    size = 192 + rows * physical - (1 if short else 0)
    src.write_bytes(b"\0" * size)
    tensor = FakeTensor(type_id, type_name, rows, physical, expected)
    gg = SimpleNamespace(data_start=192)
    model = SimpleNamespace(where={"per_layer_token_embd.weight": (gg, tensor, None, src)})
    return src, SimpleNamespace(metadata=metadata()), model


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

    def test_original_mxfp8_short_file_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            rc, _, out = self.pack(pathlib.Path(d), short=True)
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


if __name__ == "__main__":
    unittest.main()
