"""tools/gguf_tensor_patch.py on small synthetic GGUFs."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gguf_io as gio  # noqa: E402

KEY = b"0123456789abc"


def q8(seed):
    return gio.quantize(np.random.default_rng(seed).standard_normal(64 * 4).astype(np.float32), "Q8_0")


class TensorPatch(unittest.TestCase):
    def test_only_the_blocks_tensors_change(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            names = ["blk.%d.%s.weight" % (i, k) for i in range(4) for k in ("attn_output_b", "ffn_down_shexp", "attn_q_b")]
            w = gio.Writer(d / "m.gguf", arch="deepseek41")
            for i, n in enumerate(names):
                w.add_tensor(n, [64, 4], "Q8_0", q8(i))
            w.write()
            p = gio.Writer(d / "p.gguf", arch="deepseek41")
            for i, n in enumerate(names):
                x = q8(100 + i)
                p.add_tensor(n + "_8", [64, 4, 1, 1], "Q8_0", x ^ np.resize(np.frombuffer(KEY, np.uint8), x.size))
            p.write()
            (d / "p.key").write_bytes(KEY + b"\n")
            run = lambda *a: subprocess.run([sys.executable, str(HERE / "gguf_tensor_patch.py"), *map(str, a)],
                                            capture_output=True, text=True)
            r = run(d / "p.gguf", d / "p.key", d / "out", d / "m.gguf", "--blocks=1-2")
            self.assertEqual(r.returncode, 0, r.stderr)
            got = gio.Reader(d / "out" / "m.gguf").by_name
            for i, n in enumerate(names):
                hit = n.split(".")[1] in "12" and "attn_q_b" not in n
                np.testing.assert_array_equal(got[n].data, q8(100 + i if hit else i), n)
            self.assertEqual((d / "out" / "m.gguf").stat().st_size, (d / "m.gguf").stat().st_size)
            w = gio.Writer(d / "f.gguf", arch="deepseek41")   # (a type the patch does not have)
            w.add_tensor(names[3], [64, 4], "F16", np.zeros(256, np.float16).view(np.uint8))
            w.write()
            r = run(d / "p.gguf", d / "p.key", d / "o2", d / "f.gguf", "--blocks=1-2")
            self.assertIn("no tensor of this type", r.stderr)
            self.assertFalse((d / "o2").exists())


if __name__ == "__main__":
    unittest.main()
