"""tools/q4_lora_merge.py on small synthetic GGUFs: one file, a split base (--split), the refusals."""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gguf_io as gio  # noqa: E402

NI, NO, R = 64, 32, 4


def rnd(seed, *shape):
    return np.random.default_rng(seed).standard_normal(shape).astype(np.float32)


def base_file(path, tensors, first=True):
    w = gio.Writer(path, arch="test" if first else None)
    if first:
        w.add_string("general.name", "Base")
    w.add_uint32("split.count", 3)
    for name, shape, typ, x in tensors:
        w.add_tensor(name, shape, typ, gio.quantize(x, typ))
    w.write()


def adapter(path, names, alpha=8.0, scale=1.0):
    w = gio.Writer(path, arch="test")
    w.add_string("general.type", "adapter")
    w.add_string("adapter.type", "lora")
    w.add_float32("adapter.lora.alpha", alpha)
    out = {}
    for i, n in enumerate(names):
        a, b = rnd(100 + i, R, NI) * scale, rnd(200 + i, NO, R) * scale
        w.add_tensor(n + ".lora_a", [NI, R], "F32", gio.quantize(a, "F32"))
        w.add_tensor(n + ".lora_b", [R, NO], "F32", gio.quantize(b, "F32"))
        out[n] = (b @ a) * (alpha / R)
    w.write()
    return out


class LoraMerge(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.x = {n: rnd(i, NO, NI) for i, n in enumerate(("blk.0.a.weight", "blk.1.a.weight", "blk.2.a.weight"))}
        self.b = [self.d / ("m-%05d-of-00003.gguf" % i) for i in (1, 2, 3)]
        for i, (n, x) in enumerate(self.x.items()):
            t = [(n, [NI, NO], ("F32", "Q8_0", "BF16")[i], x)]
            if i == 2:
                t.append(("blk.2.ffn_up_exps.weight", [NI, NO, 3], "F32", rnd(9, 3, NO, NI)))
            base_file(self.b[i], t, first=i == 0)

    def tearDown(self):
        self.tmp.cleanup()

    def run_tool(self, *a):
        return subprocess.run([sys.executable, str(HERE / "q4_lora_merge.py"), *map(str, a)], capture_output=True, text=True)

    def values(self, path, name):
        t = gio.Reader(path).by_name[name]
        return t.type_name, gio.dequantize_any(t.data, t.type).reshape(NO, NI)

    def test_one_file(self):
        d = adapter(self.d / "l.gguf", ["blk.0.a.weight"])
        r = self.run_tool(self.b[0], self.d / "l.gguf", self.d / "o.gguf", "--name=X")
        self.assertEqual(r.returncode, 0, r.stderr)
        typ, y = self.values(self.d / "o.gguf", "blk.0.a.weight")
        self.assertEqual(typ, "F32")
        np.testing.assert_allclose(y, self.x["blk.0.a.weight"] + d["blk.0.a.weight"], atol=1e-5)
        self.assertEqual(gio.Reader(self.d / "o.gguf").get("general.name"), "X")

    def test_split(self):
        names = ["blk.0.a.weight", "blk.1.a.weight"]
        d = adapter(self.d / "l.gguf", names)
        r = self.run_tool(self.b[0], self.d / "l.gguf", self.d / "out")
        self.assertIn("--split reads every shard", r.stderr)
        r = self.run_tool(self.b[0], self.d / "l.gguf", self.d / "out", "--split")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(sorted(p.name for p in (self.d / "out").iterdir()), [p.name for p in self.b])
        for i, n in enumerate(names):
            _, y = self.values(self.d / "out" / self.b[i].name, n)
            np.testing.assert_allclose(y, self.x[n] + d[n], atol=0.1 if i else 1e-5)
        self.assertTrue(os.path.samefile(self.d / "out" / self.b[2].name, self.b[2]))   # (unchanged: linked)
        r2 = gio.Reader(self.d / "out" / self.b[1].name)
        self.assertEqual([r2.get("general.architecture"), r2.get("general.name"), r2.get("split.count")], [None, None, 3])

    def test_refusals_write_nothing(self):
        adapter(self.d / "l.gguf", ["blk.0.a.weight", "blk.2.ffn_up_exps.weight"])
        r = self.run_tool(self.b[0], self.d / "l.gguf", self.d / "out", "--split")
        self.assertIn("per-head attention): not supported", r.stderr)
        self.assertFalse((self.d / "out").exists())
        adapter(self.d / "l.gguf", ["blk.0.a.weight"])
        self.assertIn("the base's own", self.run_tool(self.b[0], self.d / "l.gguf", self.d, "--split").stderr)
        r = self.run_tool(self.b[0], self.d / "l.gguf", self.d / "out", "--split", "--check")
        self.assertIn("would merge blk.0.a.weight F32->F32", r.stdout)
        self.assertFalse((self.d / "out").exists())


if __name__ == "__main__":
    unittest.main()
