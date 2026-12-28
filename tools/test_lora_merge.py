"""tools/q4_lora_merge.py on small synthetic GGUFs: one file, a split base (--split), the refusals."""
import json
import os
import struct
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


NK, PER, HD, NE = 4, 2, 4, 16   # (a tiny delta net: 8 value heads of 4, q + k 32 rows)
V, QK = NK * PER * HD, 2 * NK * HD


def tiled(x, hd):
    """rows k0v0 k0v1 k1v0 .. -> k0v0 k1v0 .. k0v1 .., written out head by head"""
    heads = [x[i * hd:(i + 1) * hd] for i in range(NK * PER)]
    return np.concatenate([heads[k * PER + v] for v in range(PER) for k in range(NK)], 0)


class PeftMerge(unittest.TestCase):
    """A PEFT folder into a qwen4exp GGUF: each part lands where the GGUF keeps it."""
    P = "base_model.model.model.language_model.layers."

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.shape = {"blk.0.attn_qkv_gate.weight": (QK + 2 * V, NE), "blk.0.ssm_beta_alpha.weight": (2 * NK * PER, NE),
                      "blk.0.ssm_out.weight": (NE, V), "blk.3.attn_q.weight": (24, NE), "blk.0.ffn_up_shexp.weight": (8, NE)}
        self.x = {n: rnd(i, *sh) for i, (n, sh) in enumerate(self.shape.items())}
        self.base("qwen4exp")

    def base(self, arch):
        w = gio.Writer(self.d / "b.gguf", arch=arch)
        w.add_uint32(arch + ".ssm.key_head_count", NK)
        for n, x in self.x.items():
            w.add_tensor(n, [x.shape[1], x.shape[0]], "F32", gio.quantize(x, "F32"))
        w.write()

    def tearDown(self):
        self.tmp.cleanup()

    def peft(self, mods, **cfg):
        """mods {module: (n_out, n_in)}; the HF-order deltas (without the scale)"""
        f = self.d / "ad"
        f.mkdir(exist_ok=True)
        c = {"peft_type": "LORA", "r": R, "lora_alpha": 8, "bias": "none", **cfg}
        (f / "adapter_config.json").write_text(json.dumps(c), encoding="utf-8")
        hdr, blob, out = {}, b"", {}
        for i, (m, (no, ni)) in enumerate(mods.items()):
            a, b = rnd(300 + i, R, ni), rnd(400 + i, no, R)
            out[m] = b @ a
            for k, t in (("A", a), ("B", b)):
                hdr["%s%s.lora_%s.weight" % (self.P, m, k)] = {"dtype": "F32", "shape": list(t.shape),
                                                              "data_offsets": [len(blob), len(blob) + t.nbytes]}
                blob += t.tobytes()
        h = json.dumps(hdr).encode()
        (f / "adapter_model.safetensors").write_bytes(struct.pack("<Q", len(h)) + h + blob)
        return f, out

    def run_tool(self, f, *more):
        return subprocess.run([sys.executable, str(HERE / "q4_lora_merge.py"), str(self.d / "b.gguf"), str(f),
                               str(self.d / "o.gguf"), *more], capture_output=True, text=True)

    def delta(self, name):
        t = gio.Reader(self.d / "o.gguf").by_name[name]
        return gio.dequantize_any(t.data, t.type).reshape(self.shape[name]) - self.x[name]

    def test_places(self):
        L = "0.linear_attn."
        f, d = self.peft({L + "in_proj_qkv": (QK + V, NE), L + "in_proj_z": (V, NE), L + "in_proj_a": (NK * PER, NE),
                          L + "in_proj_b": (NK * PER, NE), L + "out_proj": (NE, V), "3.self_attn.q_proj": (24, NE),
                          "0.mlp.shared_expert.up_proj": (8, NE)})
        r = self.run_tool(f)
        self.assertEqual(r.returncode, 0, r.stderr)
        qkv = d[L + "in_proj_qkv"]
        want = {"blk.0.attn_qkv_gate.weight": np.concatenate([qkv[:QK], tiled(qkv[QK:], HD), tiled(d[L + "in_proj_z"], HD)]),
                "blk.0.ssm_beta_alpha.weight": np.concatenate([tiled(d[L + "in_proj_b"], 1), tiled(d[L + "in_proj_a"], 1)]),
                "blk.0.ssm_out.weight": tiled(d[L + "out_proj"].T, HD).T,
                "blk.3.attn_q.weight": d["3.self_attn.q_proj"], "blk.0.ffn_up_shexp.weight": d["0.mlp.shared_expert.up_proj"]}
        for n, w in want.items():
            np.testing.assert_allclose(self.delta(n), w * 2, atol=1e-4, err_msg=n)   # (alpha 8 / rank 4)

    def test_part_of_a_fused_matrix(self):
        f, d = self.peft({"0.linear_attn.in_proj_z": (V, NE)})
        self.assertEqual(self.run_tool(f).returncode, 0)
        y = self.delta("blk.0.attn_qkv_gate.weight")
        self.assertEqual(float(np.abs(y[:QK + V]).max()), 0.0)
        np.testing.assert_allclose(y[QK + V:], tiled(d["0.linear_attn.in_proj_z"], HD) * 2, atol=1e-4)

    def test_scales(self):
        for cfg, k in (({"use_rslora": True}, 4.0), ({"alpha_pattern": {"self_attn.q_proj": 2}}, 0.5)):
            f, d = self.peft({"3.self_attn.q_proj": (24, NE)}, **cfg)
            self.assertEqual(self.run_tool(f).returncode, 0)
            np.testing.assert_allclose(self.delta("blk.3.attn_q.weight"), d["3.self_attn.q_proj"] * k, atol=1e-4)

    def test_refusals_write_nothing(self):
        q = {"3.self_attn.q_proj": (24, NE)}
        for mods, cfg, why in ((q, {"use_dora": True}, "use_dora"), (q, {"bias": "all"}, "bias"),
                               (q, {"modules_to_save": ["lm_head"]}, "modules_to_save"), (q, {"r": 8}, "rank 8 in the config"),
                               ({**q, "0.mlp.experts.5.up_proj": (8, NE)}, {}, "no place in the GGUF"),
                               ({"3.self_attn.q_proj": (20, NE)}, {}, "base ne")):
            r = self.run_tool(self.peft(mods, **cfg)[0])
            self.assertNotEqual(r.returncode, 0)
            self.assertIn(why, r.stderr)
            self.assertFalse((self.d / "o.gguf").exists(), why)
        self.base("glm5moe")
        self.assertIn("qwen4exp GGUF", self.run_tool(self.peft(q)[0]).stderr)


if __name__ == "__main__":
    unittest.main()
