"""Inkling pack tests: Q8_0 loop controllers widen to F32 exactly; run .venv/bin/python -m unittest discover -s tools
-p test_iq_pack_inkling.py."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))   # runnable from the repo root too

import gguf_io as G
import iq_pack

F32, Q8_0 = 0, 8


def write_gguf(path, tensors):
    writer = G.Writer(path, "inkling2_loop")
    for name, values, kind in tensors:
        writer.add_tensor(name, list(reversed(np.shape(values))), kind, G.quantize(values, kind))
    writer.write()


def pack(root, tag, tensors):
    source, out = root / (tag + ".gguf"), root / tag
    out.mkdir()
    write_gguf(source, tensors)
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        rc = iq_pack.index_standalone(source, out, iq_pack.Model(source), False, "inkling2_loop")
    return rc, out, log.getvalue()


class InklingControllerTests(unittest.TestCase):
    def test_q8_controllers_pack_as_their_f32_values(self):
        rng = np.random.default_rng(7)
        down = rng.standard_normal((4, 64)).astype(np.float32)    # (a 4608 x 64 down, cut to 4 rows)
        gain = rng.standard_normal((2, 96)).astype(np.float32)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            q = [("blk.6.loop_q_ctrl_down.weight", down, Q8_0), ("blk.6.loop_ffn_ctrl_gain.weight", gain, Q8_0),
                 ("blk.6.attn_q_clip.weight", gain[0], F32)]
            rc, out_q, _ = pack(root, "q8", q)
            self.assertEqual(rc, 0)
            # the same values as an F32 source: what Q8_0 holds, dequantized
            exact = [(n, G.dequantize(G.quantize(v, k), "Q8_0").reshape(v.shape) if k == Q8_0 else v, F32)
                     for n, v, k in q]
            rc, out_f, _ = pack(root, "f32", exact)
            self.assertEqual(rc, 0)
            self.assertEqual((out_q / "dense.bin").read_bytes(), (out_f / "dense.bin").read_bytes())
            _, rq = iq_pack.read_index(out_q / "index.txt")
            _, rf = iq_pack.read_index(out_f / "index.txt")
            for name, *_ in q:
                self.assertEqual(rq[name], rf[name])
            got = np.frombuffer((out_q / "dense.bin").read_bytes()[:down.size * 4], np.float32).reshape(down.shape)
            np.testing.assert_allclose(got, down, atol=np.abs(down).max() / 127)   # (Q8_0's rounding, no more)

    def test_other_q8_tensors_still_refused(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            for name in ("blk.6.loop_msg_query.weight", "blk.0.ffn_gate_inp.weight", "blk.6.loop_q_ctrl_bias.weight"):
                rc, _, log = pack(Path(tmp), name.replace(".", "_"), [(name, np.ones((2, 32), np.float32), Q8_0)])
                self.assertEqual(rc, 1, name)
                self.assertIn("refusing to pack it silently", log)


def bf16(x):
    """x rounded to BF16 values (as F32)"""
    u = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    return (((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16).astype(np.uint32).view(np.float32)


class InklingPrLayoutTests(unittest.TestCase):
    """llama.cpp PR #32187's inkling2 layout (Inkling-2-Small): the F32 tensors under master's names, the short convs
    unfolded back to the checkpoint's BF16 taps, the dynamic taps x 3, the relative projection transposed"""

    def test_master_names_and_form(self):
        rng = np.random.default_rng(11)
        w = bf16(rng.standard_normal((8, 4)) * 0.3)                 # 8 channels x 4 taps (tap 3 the current row)
        w[0, 3] = bf16(-7e-6)                                        # (a current tap the fold cannot tell apart)
        wk = bf16(rng.standard_normal((8, 4)) * 0.3)
        dyn = bf16(rng.standard_normal((4, 16)))                     # [heads x 4 lags][n_embd]
        rel = rng.standard_normal((16, 32)).astype(np.float32)       # [d_rel][extent]

        def fold(w, s):
            f = (w * s).astype(np.float32)
            f[:, 3] = ((w[:, 3] + np.float32(1)) * s).astype(np.float32)
            return f
        s5, s9 = np.float32(1 / np.sqrt(5.0)), np.float32(1 / 3.0)
        t = [("blk.5.shortconv_attn.weight", fold(w, s5), F32), ("blk.5.shortconv_k.weight", fold(wk, s9), F32),
             ("blk.5.shortconv_k_dyn.weight", (dyn * np.float32(1 / 3.0)).astype(np.float32), F32),
             ("blk.5.attn_rel_proj.weight", rel, F32), ("blk.5.attn_res_score.weight", rel[:3], F32),
             ("blk.0.shortconv_attn.weight", fold(w, s5), F32)]
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            source, out = root / "pr.gguf", root / "pr"
            out.mkdir()
            writer = G.Writer(source, "inkling2")
            for name, values, kind in t:
                writer.add_tensor(name, list(reversed(np.shape(values))), kind, G.quantize(values, kind))
            writer.write()
            with contextlib.redirect_stdout(io.StringIO()):
                rc = iq_pack.index_standalone(source, out, iq_pack.Model(source), False, "inkling2")
            self.assertEqual(rc, 0)
            _, rows = iq_pack.read_index(out / "index.txt")
            dense = (out / "dense.bin").read_bytes()

            def get(name, shape):
                r = rows[name]
                return np.frombuffer(dense[int(r[3]):int(r[3]) + int(r[4])], np.float32).reshape(shape)
        self.assertNotIn("blk.5.shortconv_attn.weight", rows)
        got = get("blk.5.attn_post_conv.weight", (8, 4))
        self.assertEqual(got[0, 3].view(np.uint32) & 0xFFFF, 0)      # a BF16 value whose fold is the file's
        self.assertEqual(fold(got, s5).tobytes(), fold(w, s5).tobytes())
        np.testing.assert_array_equal(np.delete(got.ravel(), 3), np.delete(w.ravel(), 3))
        np.testing.assert_array_equal(get("blk.5.attn_k_conv.weight", (8, 4)), wk)
        np.testing.assert_array_equal(get("blk.5.attn_k_conv_proj.weight", (4, 16)), dyn)
        np.testing.assert_array_equal(get("blk.5.attn_rel_bias.weight", (32, 16)), rel.T)
        np.testing.assert_array_equal(get("blk.5.attn_res_query.weight", (3, 32)), rel[:3])
        self.assertEqual(rows["blk.5.attn_rel_bias.weight"][7:9], ["16", "32"])


if __name__ == "__main__":
    unittest.main()
