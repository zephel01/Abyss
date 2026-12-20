"""NemoChonk pack tests (the third-party GGUFs' forms): the rows read as F32 are written as F32 from F16 / BF16 / Q8_0
exactly, the quantized matrices are served as stored and anything else is refused; the expert rows carry the up and the
down type each (no gate role), name a shard a layer (v3) or a shard a role when up and down sit in different shards
(v4), and drop the MTP block.  CPU only, no model file; run .venv/bin/python -m unittest discover -s tools
-p test_iq_pack_nemochonk.py."""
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

F32, F16, Q8_0, BF16 = 0, 1, 8, 30
Q2_K, Q4_K, Q6_K, IQ2_XXS, IQ3_S, IQ2_S, MXFP4 = 10, 12, 14, 16, 21, 22, 39
N_EXPERT, LATENT, N_FF = 4, 256, 512   # (the model: 512 experts, 768 -> 4096 -> 768)


def write_gguf(path, tensors, meta=()):
    """tensors: (name, values, type) - values a float array (rows of ne0) quantized here, or (shape, bytes) raw"""
    writer = G.Writer(path, "nemochonk")
    for k, v in meta:
        writer.add_uint32(k, v)
    for name, values, kind in tensors:
        if isinstance(values, tuple):
            writer.add_tensor(name, values[0], kind, values[1])
        else:
            writer.add_tensor(name, list(reversed(np.shape(values))), kind, G.quantize(values, kind))
    writer.write()


def dense(root, tag, tensors, trunk=None):
    source, out = root / (tag + ".gguf"), root / tag
    out.mkdir()
    write_gguf(source, tensors)
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        rc = iq_pack.index_standalone(source, out, iq_pack.Model(source), False, "nemochonk", trunk)
    return rc, out, log.getvalue()


def expert_bytes(rng, kind, ne0, ne1, ne3=False):
    """an expert tensor [ne0, ne1, N_EXPERT] of `kind`: random block bytes (the packer never decodes experts);
    ne3: with llama-quantize's trailing 1"""
    shape = [ne0, ne1, N_EXPERT]
    return shape + [1] * ne3, rng.integers(0, 256, G.nbytes(kind, shape), dtype=np.uint8)


def moe_layer(rng, l, up, down):
    return [("blk.%d.ffn_gate_inp.weight" % l, rng.standard_normal((N_EXPERT, 32)).astype(np.float32), F32),
            ("blk.%d.ffn_up_exps.weight" % l, expert_bytes(rng, up, LATENT, N_FF, l % 2 == 1), up),
            ("blk.%d.ffn_down_exps.weight" % l, expert_bytes(rng, down, N_FF, LATENT, l % 2 == 1), down)]


def experts(sources, n_layers=8):
    """nemochonk_experts over the shard set whose first file is sources[0]; the rows as lists of fields"""
    src = sources[0]
    out = src.parent / "pack"
    out.mkdir(exist_ok=True)
    model = iq_pack.Model(src)
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        rc = iq_pack.nemochonk_experts(out, src, model, {n: w[1] for n, w in model.where.items()}, n_layers)
    text = (out / "native_experts.txt").read_text(encoding="utf-8") if rc == 0 else ""
    rows = [ln.split() for ln in text.splitlines() if ln and not ln.startswith("#")]
    return rc, text, rows, model, log.getvalue()


class NemoChonkDenseTests(unittest.TestCase):
    def test_f16_mix_and_q8_proj_pack_as_their_f32_values(self):
        rng = np.random.default_rng(5)
        mix = rng.standard_normal((3, 3)).astype(np.float32)          # hc_attn_mix [3, 3]: F16 in every third-party file
        proj = rng.standard_normal((4, 64)).astype(np.float32)        # indexer.proj [3072, 4] cut to 64: Q8_0 / Q4_K
        norm = rng.standard_normal(32).astype(np.float32)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            q = [("blk.3.hc_attn_mix.weight", mix, F16), ("blk.3.hc_ffn_mix.weight", mix.T.copy(), BF16),
                 ("blk.3.indexer.proj.weight", proj, Q8_0), ("blk.3.attn_norm.weight", norm, F32),
                 ("hc_head_read.weight", mix[0], F16)]
            rc, out_q, log = dense(root, "q", q)
            self.assertEqual(rc, 0, log)
            # the same values as an F32 source: what each type holds, widened
            exact = [(n, G.dequantize(G.quantize(v, k), k).reshape(v.shape), F32) for n, v, k in q]
            rc, out_f, _ = dense(root, "f", exact)
            self.assertEqual(rc, 0)
            self.assertEqual((out_q / "dense.bin").read_bytes(), (out_f / "dense.bin").read_bytes())
            _, rq = iq_pack.read_index(out_q / "index.txt")
            _, rf = iq_pack.read_index(out_f / "index.txt")
            for name, *_ in q:
                self.assertEqual(rq[name], rf[name])
                self.assertEqual(rq[name][2], "2", name)               # index kind 2 = F32
            self.assertEqual(rq["blk.3.hc_attn_mix.weight"][4], "36")   # 9 values x 4 bytes
            raw = (out_q / "dense.bin").read_bytes()
            at = int(rq["blk.3.hc_attn_mix.weight"][3])
            got = np.frombuffer(raw[at:at + 36], np.float32).reshape(3, 3)
            np.testing.assert_array_equal(got, mix.astype(np.float16).astype(np.float32))   # (F16 -> F32: exact)
            # the record of what dense.bin holds that the GGUF stores otherwise; none for an all-F32 source
            self.assertTrue((out_q / "converted.json").exists())
            self.assertFalse((out_f / "converted.json").exists())

    def test_quantized_matrices_served_as_stored_bf16_kept(self):
        rng = np.random.default_rng(6)
        w = rng.standard_normal((2, 64)).astype(np.float32)
        names = ["blk.0.attn_q.weight", "blk.0.attn_gate.weight", "blk.0.ssm_alpha.weight", "blk.0.ssm_beta.weight",
                 "blk.3.indexer.attn_k.weight", "blk.3.indexer.attn_q_b.weight", "blk.0.ffn_up.weight",
                 "blk.3.ffn_up_shexp.weight", "blk.3.ffn_down_shexp.weight", "blk.3.ffn_latent_down.weight",
                 "blk.3.ffn_latent_up.weight", "token_embd.weight", "output.weight", "nextn.eh_proj.weight"]
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            rc, out, log = dense(Path(tmp), "q8", [(n, w, Q8_0) for n in names] + [("blk.0.attn_k.weight", w, BF16)])
            self.assertEqual(rc, 0, log)
            _, rows = iq_pack.read_index(out / "index.txt")
            for n in names:   # a served row: shape only, no bytes in dense.bin
                self.assertEqual(rows[n][2:7] + rows[n][9:12], ["0", "0", "0", "0", "0", "8", "0", "32"], n)
                self.assertEqual(rows[n][7:9], ["64", "2"], n)
            self.assertEqual(rows["blk.0.attn_k.weight"][2], "4")    # BF16 as stored (our own file)
            self.assertEqual((out / "dense.bin").stat().st_size, 2 * 64 * 2)
            self.assertFalse((out / "converted.json").exists())

    def test_unlisted_or_f16_matrices_refused(self):
        w = np.ones((2, 32), np.float32)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            for name, kind in (("blk.0.attn_q.weight", F16),        # an F16 matrix: neither BF16 nor quantized
                               ("blk.0.ffn_gate.weight", Q8_0),     # (nemochonk's FFNs have no gate)
                               ("blk.0.some_new.weight", Q8_0)):
                rc, _, log = dense(Path(tmp), name.replace(".", "_") + str(kind), [(name, w, kind)])
                self.assertEqual(rc, 1, name)
                self.assertIn("refusing to pack it silently", log)

    def test_nemotron_h_bf16_mamba_projections(self):
        # nemotron_h_moe: ssm_in / ssm_out in BF16 go into dense.bin as stored (our M_BF16 files); any other BF16 or
        # F16 matrix is refused
        rng = np.random.default_rng(9)
        w = rng.standard_normal((2, 64)).astype(np.float32)

        def pack(root, tag, tensors):
            source, out = root / (tag + ".gguf"), root / tag
            out.mkdir()
            write_gguf(source, tensors)
            log = io.StringIO()
            with contextlib.redirect_stdout(log):
                rc = iq_pack.index_standalone(source, out, iq_pack.Model(source), False, "nemotron_h_moe", None)
            return rc, out, log.getvalue()

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            rc, out, log = pack(Path(tmp), "m", [("blk.0.ssm_in.weight", w, BF16), ("blk.0.ssm_out.weight", w, BF16),
                                                 ("blk.5.attn_q.weight", w, Q8_0)])
            self.assertEqual(rc, 0, log)
            _, rows = iq_pack.read_index(out / "index.txt")
            self.assertEqual(rows["blk.0.ssm_in.weight"][2], "4")
            self.assertEqual(rows["blk.0.ssm_out.weight"][2], "4")
            self.assertEqual(rows["blk.5.attn_q.weight"][2], "0")
            self.assertEqual((out / "dense.bin").stat().st_size, 2 * 2 * 64 * 2)
            for name, kind in (("blk.5.attn_q.weight", BF16), ("blk.0.ssm_in.weight", F16),
                               ("blk.1.ffn_up_shexp.weight", BF16)):
                rc, _, log = pack(Path(tmp), name.replace(".", "_") + str(kind), [(name, w, kind)])
                self.assertEqual(rc, 1, name)
                self.assertIn("refusing to pack it silently", log)

    def test_trailing_one_dimensions(self):
        # llama-quantize's output: [3, 3, 1, 1] for the [3, 3] mix, [3, 1, 1, 1] for a [3], [64, 2, 1, 1] matrices -
        # the same rows as the 2-D / 1-D forms, byte for byte
        rng = np.random.default_rng(8)
        mix, w = rng.standard_normal((3, 3)).astype(np.float32), rng.standard_normal((2, 64)).astype(np.float32)

        def t(name, v, kind, pad):
            shape = list(reversed(v.shape))
            return name, (shape + [1] * (4 - len(shape)) if pad else shape, G.quantize(v, kind)), kind

        def model(pad):
            return [t("blk.0.hc_attn_mix.weight", mix, F16, pad), t("blk.0.hc_attn_read.weight", mix[0], F32, pad),
                    t("blk.0.attn_q.weight", w, Q8_0, pad), t("blk.0.ssm_conv1d.weight", w, F32, pad)]
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            rc, out4, log = dense(Path(tmp), "d4", model(True))
            self.assertEqual(rc, 0, log)
            rc, out2, log = dense(Path(tmp), "d2", model(False))
            self.assertEqual(rc, 0, log)
            self.assertEqual((out4 / "dense.bin").read_bytes(), (out2 / "dense.bin").read_bytes())
            _, r4 = iq_pack.read_index(out4 / "index.txt")
            _, r2 = iq_pack.read_index(out2 / "index.txt")
            self.assertEqual(r4, r2)
            self.assertEqual(r4["blk.0.hc_attn_mix.weight"][7:9], ["3", "3"])
            self.assertEqual(r4["blk.0.hc_attn_read.weight"][7:9], ["3", "0"])
            self.assertEqual(r4["blk.0.attn_q.weight"][7:9], ["64", "2"])

    def test_mtp_block_dropped(self):
        w = np.ones((2, 32), np.float32)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            rc, out, log = dense(Path(tmp), "mtp", [("blk.1.attn_q.weight", w, Q8_0), ("blk.2.attn_q.weight", w, Q8_0),
                                                    ("blk.2.hc_attn_mix.weight", w, F16)], trunk=2)
            self.assertEqual(rc, 0, log)
            _, rows = iq_pack.read_index(out / "index.txt")
            self.assertEqual(list(rows), ["blk.1.attn_q.weight"])
            # (the engine reads the draft block from the GGUF: the pack says so, and names the off switch)
            self.assertIn("MTP: blk.2+ (2 tensors) is not packed", log)
            self.assertIn("STRATA_NC_MTP=1", log)
            self.assertNotIn("the runner skips MTP", log)

    def test_not_a_bf16_arch(self):
        for n in ("blk.0.ssm_alpha.weight", "blk.0.ssm_beta.weight", "blk.3.indexer.proj.weight", "output.weight"):
            self.assertFalse(iq_pack.needs_bf16(n, "Q4_K", "nemochonk"), n)
        self.assertFalse(set(iq_pack.NEMOCHONK_NATIVE_OK) & set(iq_pack.NEMOCHONK_F32))
        for n in iq_pack.NEMOCHONK_F32:   # no F32 row's name ends as a served matrix's (endswith is the test used)
            self.assertFalse(n.endswith(iq_pack.NEMOCHONK_NATIVE_OK), n)
        for n in iq_pack.NEMOCHONK_NATIVE_OK:
            self.assertFalse(n.endswith(iq_pack.NEMOCHONK_F32), n)


class NemoChonkExpertTests(unittest.TestCase):
    def test_mixed_up_down_types(self):
        # AtomicChat IQ2_XXS (Q2_K down in 2 layers), Q4_K_M (Q6_K down), ggml-org IQ2_M (IQ2_S up, IQ3_S down), MXFP4
        rng = np.random.default_rng(11)
        cases = {3: (IQ2_XXS, Q2_K), 4: (IQ2_XXS, IQ2_XXS), 5: (Q4_K, Q6_K), 7: (IQ2_S, IQ3_S), 8: (MXFP4, MXFP4)}
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            src = Path(tmp) / "m.gguf"
            write_gguf(src, [t for l, (u, d) in cases.items() for t in moe_layer(rng, l, u, d)])
            rc, text, rows, model, log = experts([src], n_layers=9)
            self.assertEqual(rc, 0, log)
            self.assertIn("native experts v3:", text)
            self.assertIn("(n_expert %d, " % N_EXPERT, text)
            self.assertEqual([int(r[0]) for r in rows], sorted(cases))   # the MoE layers only (1, 2, 6 have none)
            at = 0
            for r in rows:
                l, (u, d) = int(r[0]), cases[int(r[0])]
                self.assertEqual(len(r), 8)                               # shard 1: no file name
                self.assertEqual((r[1], r[2]), (str(u), str(d)))          # gu_type = the up type, one number
                per_u = G.nbytes(u, [LATENT, N_FF])                       # an expert's up rows, then its down rows
                per_d = G.nbytes(d, [N_FF, LATENT])
                self.assertEqual(int(r[3]), at)
                self.assertEqual(int(r[4]), per_u + per_d)
                at += (per_u + per_d) * N_EXPERT
                self.assertEqual(r[5], r[6])                              # no gate role: gate_off = up_off
                for off, role in ((int(r[6]), "up"), (int(r[7]), "down")):
                    g, t, mm, _ = model.where["blk.%d.ffn_%s_exps.weight" % (l, role)]
                    self.assertEqual(off, g.data_start + t.offset)
                    n = t.expected_bytes()   # the bytes at the row's offset are the tensor's
                    self.assertTrue(np.array_equal(mm[off:off + n], model.bytes(t.name)))
            self.assertIn("total %d;" % at, text)
            self.assertIn("IQ2_XXS / Q2_K in 3", log)

    def test_shards_named_and_straddling_layer(self):
        # lmstudio-community's MXFP4_MOE: blk.28's down in shard 1, its up in shard 2; the layers after it in shard 2
        rng = np.random.default_rng(12)
        l3, l4, l5 = (moe_layer(rng, l, MXFP4, MXFP4) for l in (3, 4, 5))
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            s1, s2 = (Path(tmp) / ("m-%05d-of-00002.gguf" % i) for i in (1, 2))
            pad = [("blk.0.attn_norm.weight", np.ones(96, np.float32), F32)]   # (shard 2's data starts elsewhere)
            write_gguf(s1, l3 + [l4[2]])
            write_gguf(s2, pad + [l4[0], l4[1]] + l5)
            rc, text, rows, model, log = experts([s1, s2])
            self.assertEqual(rc, 0, log)
            self.assertIn("native experts v4:", text)
            r3, r4, r5 = rows
            self.assertEqual(len(r3), 8)                                       # all in shard 1
            self.assertEqual(r4[8:], [s2.name, s2.name, s1.name])              # gate (= up) shard, up shard, down shard
            self.assertEqual(r5[8:], [s2.name])                                # one shard for the layer
            for r, role, shard in ((r4, "up", s2), (r4, "down", s1), (r5, "up", s2), (r5, "down", s2)):
                g, t, mm, p = model.where["blk.%s.ffn_%s_exps.weight" % (r[0], role)]
                self.assertEqual(p, shard)
                off = int(r[6 if role == "up" else 7])
                self.assertEqual(off, g.data_start + t.offset)                 # absolute in its OWN shard
                own = np.memmap(shard, dtype=np.uint8, mode="r")
                self.assertTrue(np.array_equal(own[off:off + t.expected_bytes()], model.bytes(t.name)))
            self.assertEqual(r4[5], r4[6])
            self.assertIn("different shards in layer(s) 4", log)

    def test_no_straddle_stays_v3_and_mtp_layer_left_out(self):
        rng = np.random.default_rng(13)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            s1, s2 = (Path(tmp) / ("m-%05d-of-00002.gguf" % i) for i in (1, 2))
            write_gguf(s1, moe_layer(rng, 3, Q4_K, Q6_K))
            write_gguf(s2, moe_layer(rng, 5, Q4_K, Q4_K) + moe_layer(rng, 8, MXFP4, MXFP4))
            rc, text, rows, _, log = experts([s1, s2], n_layers=8)     # (blk.8 = the MTP block of an 8-layer trunk)
            self.assertEqual(rc, 0, log)
            self.assertIn("native experts v3:", text)
            self.assertEqual([r[0] for r in rows], ["3", "5"])
            self.assertEqual(rows[1][8:], [s2.name])

    def test_refusals(self):
        rng = np.random.default_rng(14)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            gate = ("blk.3.ffn_gate_exps.weight", expert_bytes(rng, Q4_K, LATENT, N_FF), Q4_K)
            bf = moe_layer(rng, 3, MXFP4, MXFP4)[:1] + [
                ("blk.3.ffn_up_exps.weight", expert_bytes(rng, BF16, LATENT, N_FF), BF16),
                ("blk.3.ffn_down_exps.weight", expert_bytes(rng, BF16, N_FF, LATENT), BF16)]
            for tag, tensors, what in (("gate", moe_layer(rng, 3, Q4_K, Q4_K) + [gate], "gate expert tensor"),
                                       ("nodown", moe_layer(rng, 3, Q4_K, Q4_K)[:2], "no down experts"),
                                       ("float", bf, "quantized rows"),
                                       ("shape", moe_layer(rng, 3, Q4_K, Q4_K)[:2] + [
                                           ("blk.3.ffn_down_exps.weight",
                                            ([N_FF, LATENT * N_EXPERT], expert_bytes(rng, Q4_K, N_FF, LATENT)[1]),
                                            Q4_K)], "experts]"),
                                       ("none", [("blk.0.attn_norm.weight", np.ones(32, np.float32), F32)],
                                        "no routed experts")):
                (root / tag).mkdir()
                src = root / tag / "m.gguf"
                write_gguf(src, tensors)
                rc, _, _, _, log = experts([src])
                self.assertEqual(rc, 1, tag)
                self.assertIn(what, log)


if __name__ == "__main__":
    unittest.main()
