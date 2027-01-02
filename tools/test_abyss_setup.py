"""tools/abyss_setup.py's Abyss-tools folder: made from ops/abyss-tools with Abyss's path, the scripts follow the
template (a changed one kept as .bak), the README is the user's once written.  The DSpark drafter's step: downloaded
(here a local file), checked and named in the config's env, kept, taken out.  Another toolkit than build/ was
configured with: configured from scratch (CMake drops every other -D otherwise, issue #1); a kept config takes the
engine's lib_dirs.  No GPU, no network.

    python -m unittest tools.test_abyss_setup
"""
import contextlib
import errno
import hashlib
import io
import json
import math
import os
import sys
import tempfile
import unittest
import urllib.error
from argparse import Namespace
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import abyss_setup as A  # noqa: E402


LIVE_URL = A.live_url   # (asks Hugging Face: its own test calls it, every other one gets the URL as it is)


def setUpModule():
    A.live_url = lambda url, sha: url


def tearDownModule():
    A.live_url = LIVE_URL


class AbyssTools(unittest.TestCase):
    def test_made_from_the_templates(self):
        with tempfile.TemporaryDirectory() as d:
            t = Path(d) / "Abyss-tools"
            A.make_tools(t)
            for name in ("abyss.sh", "common.sh", "README.md", "README.ja.md"):
                self.assertTrue((t / name).exists(), name)
            self.assertTrue((t / "logs").is_dir())
            common = (t / "common.sh").read_text(encoding="utf-8")
            self.assertIn(f'ABYSS="${{ABYSS_DIR:-{A.ROOT}}}"', common)
            self.assertNotIn("@ABYSS@", common)
            self.assertTrue((t / "abyss.sh").stat().st_mode & 0o111)

    def test_again_updates_the_scripts_and_keeps_the_readme(self):
        with tempfile.TemporaryDirectory() as d:
            t = Path(d) / "Abyss-tools"
            A.make_tools(t)
            (t / "README.md").write_text("my notes\n", encoding="utf-8")
            (t / "abyss.sh").write_text("old\n", encoding="utf-8")
            A.make_tools(t)
            self.assertEqual((t / "README.md").read_text(encoding="utf-8"), "my notes\n")
            self.assertEqual((t / "abyss.sh.bak").read_text(encoding="utf-8"), "old\n")
            self.assertEqual((t / "abyss.sh").read_text(encoding="utf-8"),
                             (A.TOOL_TEMPLATES / "abyss.sh").read_text(encoding="utf-8"))
            self.assertFalse((t / "common.sh.bak").exists())   # unchanged: no backup

    def test_the_tested_quant_is_known_offline(self):
        files = A.KNOWN["UD-Q2_K_XL"]
        self.assertEqual(len(files), 3)
        self.assertTrue(all(len(sha) == 64 for _, _, sha in files))



class PickQuant(unittest.TestCase):
    """fit_quant / pc_memory / choose_quant: the PC-size file for this PC's VRAM + RAM, with the sizes GPUs and RAM
    report (a 16 GB card 15.9, a 64 GB PC ~62)."""
    PCS = {"12/32": (11.99, 31.1), "16/64": (15.92, 62.5), "24/64": (23.99, 62.5), "32/96": (31.84, 93.9),
           "32/128": (31.84, 125.6), "32/123": (31.84, 123.0)}

    def pick(self, key, pc):
        vram, ram = self.PCS[pc]
        return A.fit_quant(key, vram, ram)

    def test_qwen38(self):
        self.assertEqual(self.pick("qwen38", "12/32")["quant"], "12G32G")
        self.assertEqual(self.pick("qwen38", "16/64")["quant"], "16G64G")
        self.assertEqual(self.pick("qwen38", "16/64")["others"], ["12G32G", "24G64G"])
        self.assertEqual(self.pick("qwen38", "24/64")["quant"], "24G64G")
        self.assertEqual(self.pick("qwen38", "32/128")["quant"], "24G64G")

    def test_v4(self):
        r = self.pick("v4", "12/32")
        self.assertEqual((r["quant"], r["fits"]), ("16G64G", False))   # the smallest, and why
        self.assertEqual(self.pick("v4", "16/64")["quant"], "16G64G")
        self.assertEqual(self.pick("v4", "24/64")["quant"], "16G64G")
        self.assertEqual(self.pick("v4", "32/96")["quant"], "32G96G")
        self.assertEqual(self.pick("v4", "32/128")["quant"], "32G96G")

    def test_glm(self):
        self.assertEqual(self.pick("glm", "16/64"), {"quant": "32G96G", "fits": False, "others": ["32G128G"],
                                                     "extra": None})
        self.assertEqual(self.pick("glm", "32/96")["quant"], "32G96G")
        self.assertEqual(self.pick("glm", "32/128")["quant"], "32G128G")
        self.assertEqual(self.pick("hydra", "32/96")["quant"], "32G96G")   # Hydra-1-Flash: one size (glm's engine path)
        self.assertEqual(self.pick("glm", "32/123")["quant"], "32G128G")   # 128 GB with an iGPU's carve-out

    def test_ornith_keeps_the_122b_and_names_the_397b(self):
        r = self.pick("ornith", "12/32")
        self.assertEqual((r["quant"], r["fits"], r["extra"]), ("IQ3_XXS-B", False, None))
        r = self.pick("ornith", "16/64")
        self.assertEqual((r["quant"], r["fits"], r["extra"]), ("IQ3_XXS-B", True, "16G64G"))
        self.assertEqual(r["others"], ["24G64G"])                         # the 397B ones are not among them
        self.assertEqual(self.pick("ornith", "24/64")["quant"], "24G64G")
        r = self.pick("ornith", "32/128")
        self.assertEqual((r["quant"], r["extra"]), ("24G64G", "32G128G"))

    def test_models_without_pc_sizes(self):
        for key in ("v41", "ornith35", "qwen35", "qwen38-27b", "bonsai27b", "qwen35-9b-qsa", "ornith-9b-qsa", "mimo-9b",
                    "sensenova-loop-9b", "mimo-9b-qsa"):
            self.assertIsNone(A.fit_quant(key, 32, 96))

    def test_no_gpu(self):
        vram, ram, shared = A.pc_memory([], 62.5)
        self.assertEqual((vram, shared), (0.0, False))
        r = A.fit_quant("qwen38", vram, ram, shared)
        self.assertEqual((r["quant"], r["fits"]), ("12G32G", False))

    def test_apu_counts_the_memory_once(self):
        # a Ryzen AI Max+ 395 with 128 GB: a 512 MB carve-out (~125 GB to the OS) or 96 GB of it (~31 GB to the OS)
        for vram_gb, ram in ((0.5, 125.0), (96.0, 31.0)):
            g = {"index": 0, "name": "AMD Radeon 8060S Graphics", "arch": "gfx1151", "vram_gb": vram_gb,
                 "vendor": "amd", "driver": "amdgpu"}
            vram, total, shared = A.pc_memory([g], ram)
            self.assertEqual((vram, shared), (0.0, True))
            self.assertAlmostEqual(total, ram + vram_gb)
            self.assertEqual(A.fit_quant("qwen38", vram, total, shared)["quant"], "24G64G")
            self.assertEqual(A.fit_quant("v4", vram, total, shared)["quant"], "32G96G")
            self.assertEqual(A.fit_quant("glm", vram, total, shared)["quant"], "32G96G")
            r = A.fit_quant("ornith", vram, total, shared)
            self.assertEqual((r["quant"], r["extra"]), ("24G64G", "16G64G"))
        # DGX Spark: its "VRAM" is the RAM itself
        spark = {"index": 0, "name": "NVIDIA GB10", "arch": "121", "vram_gb": 119.7, "integrated": True}
        self.assertEqual(A.pc_memory([spark], 119.7), (0.0, 119.7, True))

    def test_split_cards_add_up(self):
        cards = [{"index": 0, "name": "RTX 3090", "vram_gb": 23.99}, {"index": 1, "name": "RTX 3090", "vram_gb": 23.99}]
        vram, _, shared = A.pc_memory(cards, 62.5)
        self.assertEqual((round(vram), shared), (48, False))

    def choose(self, key, quant=None, yes=True, name=None, have=(), ram=62.5, vram=15.92):
        a = Namespace(quant=quant, yes=yes, name=name)
        said = []
        with tempfile.TemporaryDirectory() as d, mock.patch.object(A, "ROOT", Path(d)), \
                mock.patch.object(A.S, "ram_gb", return_value=ram), \
                mock.patch.object(A.S, "say", side_effect=lambda *x: said.append(" ".join(map(str, x)))):
            for q in have:
                (Path(d) / f"abyss-{A.MODELS[key]['prefix']}-{q.lower()}.json").write_text("{}", encoding="utf-8")
            got = A.choose_quant(a, key, [{"index": 0, "name": "GPU", "vram_gb": vram}])
        return got, "\n".join(said)

    def test_choose_takes_the_fit_with_yes(self):
        got, said = self.choose("qwen38")
        self.assertEqual(got, "16G64G")
        self.assertIn("this PC: 16 GB GPU + 62 GB RAM -> --quant 16G64G (the others: 12G32G, 24G64G)", said)
        got, said = self.choose("ornith")
        self.assertEqual(got, "IQ3_XXS-B")
        self.assertIn("Ornith-1.5-397B fits this PC too: --quant 16G64G", said)

    def test_explicit_quant_wins(self):
        self.assertEqual(self.choose("qwen38", quant="12G32G"), ("12G32G", ""))

    def test_v4_keeps_its_default_and_names_the_fit(self):
        got, said = self.choose("v4", ram=93.9, vram=31.84)
        self.assertEqual(got, "UD-Q2_K_XL")
        self.assertIn("--quant 32G96G is the file made for this size", said)

    def test_a_file_set_up_before_is_kept(self):
        got, said = self.choose("qwen38", have=("16G64G",), vram=23.99)
        self.assertEqual(got, "16G64G")
        self.assertIn("already set up here: 16G64G", said)
        self.assertEqual(self.choose("qwen38", have=("16G64G",), vram=23.99, name="mine")[0], "24G64G")

    def test_asks_with_the_fit_as_default(self):
        with mock.patch("builtins.input", return_value=""):
            self.assertEqual(self.choose("qwen38", yes=False, vram=23.99)[0], "24G64G")
        with mock.patch("builtins.input", return_value="12g32g"):
            self.assertEqual(self.choose("qwen38", yes=False)[0], "12G32G")


class V41RamTier(unittest.TestCase):
    def test_values(self):
        for ram, want in ((64, 30), (94, 60), (123, 89), (128, 94), (150, 116)):
            self.assertEqual(A.v41_ram_tier(ram), want, ram)

    def test_floor_and_drafter(self):
        self.assertEqual(A.v41_ram_tier(40), 16)
        self.assertEqual(A.v41_ram_tier(123, 6_940_214_304), 82)


class DSparkStep(unittest.TestCase):
    """dspark_step against a config in a temporary folder, the drafter 'downloaded' from a local file."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.data = d / "Abyss-data"
        self.cfg = d / "abyss-dsv4-test.json"
        self.cfg.write_text(json.dumps({"exe": "strata", "env": {"GPU_MAX_HW_QUEUES": "2"}}), encoding="utf-8")
        src = d / "src" / "drafter.gguf"
        src.parent.mkdir()
        src.write_bytes(b"GGUF drafter" * 100)
        sha = hashlib.sha256(src.read_bytes()).hexdigest()
        self.patches = [mock.patch.object(A, "DSPARK_URL", str(src.parent) + "/{file}"),
                        mock.patch.object(A, "DSPARK_FILE", ("drafter.gguf", src.stat().st_size, sha))]
        for pt in self.patches:
            pt.start()
        self.gpu = [{"index": 0, "vram_gb": 32.0}]
        self.dst = self.data / "models" / A.DSPARK_REPO / "drafter.gguf"

    def tearDown(self):
        for pt in self.patches:
            pt.stop()
        self.tmp.cleanup()

    def run_step(self, fresh=False, had=None, gpus=None, **kw):
        a = Namespace(dspark=kw.get("dspark", False), no_dspark=kw.get("no_dspark", False), yes=True)
        A.dspark_step(a, self.data, self.cfg, fresh, had, gpus or self.gpu, "hip")
        return json.loads(self.cfg.read_text(encoding="utf-8"))["env"]

    def test_a_new_config_asks_and_the_default_is_no(self):
        env = self.run_step(fresh=True)
        self.assertNotIn("STRATA_DS4_DSPARK", env)
        self.assertFalse(self.dst.exists())

    def test_dspark_downloads_checks_and_turns_it_on(self):
        env = self.run_step(dspark=True)
        self.assertEqual(env["STRATA_DS4_DSPARK"], str(self.dst))
        self.assertEqual(env["GPU_MAX_HW_QUEUES"], "2")   # the rest of the env stays
        self.assertTrue(self.dst.exists())
        self.assertTrue(self.dst.with_name("drafter.gguf.sha256").exists())

    def test_a_config_that_has_it_keeps_it_and_no_dspark_takes_it_out(self):
        self.run_step(dspark=True)
        self.assertIn("STRATA_DS4_DSPARK", self.run_step())
        env = self.run_step(no_dspark=True)
        self.assertNotIn("STRATA_DS4_DSPARK", env)
        self.assertTrue(self.dst.exists())   # the file stays

    def test_rewrite_config_keeps_the_drafter_it_had(self):
        self.run_step(dspark=True)
        self.cfg.write_text(json.dumps({"exe": "strata", "env": {}}), encoding="utf-8")   # written again
        env = self.run_step(fresh=True, had=str(self.dst))
        self.assertEqual(env["STRATA_DS4_DSPARK"], str(self.dst))

    def test_not_with_a_layer_split(self):
        env = self.run_step(dspark=True, gpus=self.gpu * 2)
        self.assertNotIn("STRATA_DS4_DSPARK", env)
        self.assertFalse(self.dst.exists())

    def test_a_wrong_file_stops(self):
        with mock.patch.object(A, "DSPARK_FILE", ("drafter.gguf", 1200, "0" * 64)):
            with self.assertRaises(SystemExit):
                self.run_step(dspark=True)
        self.assertFalse(self.dst.with_name("drafter.gguf.sha256").exists())


class InkDSparkStep(unittest.TestCase):
    """ink_dspark_step (Inkling 2 Mini's DSpark drafter) against a config in a temporary folder: nothing downloaded;
    the engine finds a file on disk itself (the config does not name it), --no-dspark writes STRATA_INK_DSPARK=0, a
    config that names the file setup found loses the line, one that names another file keeps it; CUDA, one GPU."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.mdir = d / "Abyss-data" / "models" / "unsloth" / "Inkling-2-Mini-GGUF" / "UD-Q4_K_XL"
        self.mdir.mkdir(parents=True)
        self.cfg = d / "abyss-inkling2mini-q4_k_xl.json"
        self.cfg.write_text(json.dumps({"exe": "abyss", "env": {"STRATA_LANG": "ja-en"}}), encoding="utf-8")
        self.gpu = [{"index": 0, "vram_gb": 32.0}]
        self.dst = self.mdir.parent / "dspark" / A.INK_DSPARK_NAME

    def tearDown(self):
        self.tmp.cleanup()

    def run_step(self, gpus=None, backend="cuda", **kw):
        a = Namespace(dspark=False, no_dspark=kw.get("no_dspark", False), yes=True)
        with mock.patch.object(A.S, "download", side_effect=AssertionError("no download")):
            A.ink_dspark_step(a, self.mdir, self.cfg, gpus or self.gpu, backend)
        return json.loads(self.cfg.read_text(encoding="utf-8"))["env"]

    def name(self, v):
        conf = json.loads(self.cfg.read_text(encoding="utf-8"))
        conf["env"]["STRATA_INK_DSPARK"] = v
        self.cfg.write_text(json.dumps(conf), encoding="utf-8")

    def put(self):
        self.dst.parent.mkdir(parents=True, exist_ok=True)
        self.dst.write_bytes(b"GGUF")

    def test_off_without_the_file(self):
        self.assertNotIn("STRATA_INK_DSPARK", self.run_step())

    def test_on_when_the_file_is_there_the_engine_finds_it(self):
        self.put()
        env = self.run_step()
        self.assertNotIn("STRATA_INK_DSPARK", env)   # (unset: the engine's auto mode)
        self.assertEqual(env["STRATA_LANG"], "ja-en")   # the rest of the env stays
        self.assertEqual(A.ink_dspark_found(self.mdir), self.dst)

    def test_the_file_beside_the_model_folder(self):
        f = self.mdir.parent / A.INK_DSPARK_NAME
        f.write_bytes(b"GGUF")
        self.assertEqual(A.ink_dspark_found(self.mdir), f)
        self.assertNotIn("STRATA_INK_DSPARK", self.run_step())

    def test_the_abliterated_model_uses_unsloths_drafter(self):
        # (--model inkling2mini-abl: orcarouter's repo has no drafter; unsloth's folder beside it serves it)
        self.put()
        self.mdir = self.mdir.parents[2] / "orcarouter" / "Inkling-2-Mini-abliterated-GGUF" / "Mix-16G"
        self.mdir.mkdir(parents=True)
        self.assertEqual(A.ink_dspark_found(self.mdir), self.dst)
        self.assertNotIn("STRATA_INK_DSPARK", self.run_step())
        m = A.MODELS["inkling2mini-abl"]
        self.assertEqual(m["prefix_tmpl"].format(q=m["quant"]), "Inkling-2-Mini-abliterated-Mix-16G.")
        self.assertIn("Mix-12G", m["quants"])

    def test_the_3d_coder_is_pinned_and_uses_unsloths_drafter(self):
        # (--model inkling2mini-3d: ccore's files in the repo's gguf/ at a pinned commit; unsloth's drafter beside it)
        self.put()
        self.mdir = self.mdir.parents[2] / "ccore" / "Inkling-2-Mini-3D-Coder" / "Q4_K_M"
        self.mdir.mkdir(parents=True)
        self.assertEqual(A.ink_dspark_found(self.mdir), self.dst)
        m = A.MODELS["inkling2mini-3d"]
        self.assertEqual(A.REVISIONS[m["repo"]], m["revision"])
        for q in m["quants"]:
            (path, size, sha), = m["files_by_quant"][q]
            self.assertTrue(path.startswith("gguf/") and path.endswith(f"-{q}.gguf"))
            self.assertEqual(len(sha), 64)
        self.assertEqual(m["quant"], "Q4_K_M")

    def test_the_derivatives_are_pinned_take_images_and_unsloths_drafter(self):
        # (--model inkling2mini-gsq / -unc / -cyber / -unbound: one file at each repo's top level at a pinned commit;
        # ggml-org's image encoder and unsloth's drafter as inkling2mini)
        self.put()
        want = {"inkling2mini-gsq": ("ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF", "IQ3_S", "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"),
                "inkling2mini-unc": ("AtomicChat/Inkling-2-Mini-Uncensored-GGUF", "AD-Q4_K",
                                     "Inkling-2-Mini-Uncensored-AD-Q4_K.gguf"),
                "inkling2mini-cyber": ("sergiogmn/Inkling-2-Mini-Cyber-GGUF", "IQ4_NL", "Inkling-2-Mini-Cyber-IQ4_NL.gguf"),
                "inkling2mini-unbound": ("nokeepai/Inkling-2-Mini-Unbound-GGUF", "Q5_K_M",
                                         "Inkling-2-Mini-Unbound-v3.1-Q5_K_M.gguf")}
        models = self.mdir.parents[2]
        for key, (repo, quant, fname) in want.items():
            m = A.MODELS[key]
            self.assertEqual((m["repo"], m["quant"], m["quants"][0]), (repo, quant, quant))
            self.assertEqual(A.REVISIONS[repo], m["revision"])
            self.assertEqual(len(m["revision"]), 40)
            (path, size, sha), = m["files_by_quant"][quant]
            self.assertEqual(path, fname)
            self.assertTrue(size > 11e9 and len(sha) == 64)
            self.assertEqual(m["prefix_tmpl"].format(q=quant), fname[:-len("gguf")])
            self.assertIn(key, A.INK2M_KEYS)
            self.assertIn(key, A.INK2M_IMAGES)
            self.assertEqual(A.ink_dspark_found(models / repo / quant), self.dst)
            self.assertEqual(A.hf_file(repo, path), f"https://huggingface.co/{repo}/resolve/{m['revision']}/{path}")
        self.assertEqual(len({A.MODELS[k]["model_name"] for k in A.INK2M_KEYS}), len(A.INK2M_KEYS))
        self.assertIn("inkling2mini-abl", A.INK2M_IMAGES)   # (v1.3.277: its repo has none; the original's reads its pictures)
        m = A.MODELS["inkling2mini-unbound"]   # (v1.3.256: its Q4_K_M too, 17.8 GB)
        self.assertEqual(m["quants"], ("Q5_K_M", "Q4_K_M"))
        (path, size, sha), = m["files_by_quant"]["Q4_K_M"]
        self.assertEqual((path, size, len(sha)), ("Inkling-2-Mini-Unbound-v3.1-Q4_K_M.gguf", 17782517280, 64))
        self.assertEqual(m["gb_by_quant"]["Q4_K_M"], 18)

    def test_cyber_and_dsflash_quants_are_pinned_at_the_repo_top_level(self):
        # (--model inkling2mini-cyber --quant AP-Q3_K_XL / Q6_K / Q8_0 and --model inkling2mini-dsflash [--quant Q6_K]:
        # every file at one commit a repo, each quant in its own folder, images and unsloth's drafter as inkling2mini)
        self.put()
        models = self.mdir.parents[2]
        want = {"inkling2mini-cyber": ("sergiogmn/Inkling-2-Mini-Cyber-GGUF", ("IQ4_NL", "AP-Q3_K_XL", "Q6_K", "Q8_0"),
                                       "Inkling-2-Mini-Cyber-{}.gguf"),
                "inkling2mini-dsflash": ("Jackrong/Inkling-2-Mini-DSFlash-GGUF", ("Q4_K_M", "Q6_K"),
                                         "Inkling-2-Mini-DSFlash-{}.gguf")}
        for key, (repo, quants, tmpl) in want.items():
            m = A.MODELS[key]
            self.assertEqual((m["repo"], m["quants"], m["folder"]), (repo, quants, ""))
            self.assertEqual(A.REVISIONS[repo], m["revision"])
            for quant in quants:
                (path, size, sha), = m["files_by_quant"][quant]
                self.assertEqual(path, tmpl.format(quant))
                self.assertTrue(13e9 < size < 28e9 and len(sha) == 64)
                self.assertEqual(m["prefix_tmpl"].format(q=quant), path[:-len("gguf")])
                self.assertEqual(m.get("gb_by_quant", {}).get(quant, m["gb"]), -(-size // 10 ** 9))
                self.assertEqual(A.ink_dspark_found(models / repo / quant), self.dst)
            self.assertIn(key, A.INK2M_IMAGES)

    def test_three_cyber_models_are_pinned_at_the_repo_top_level(self):
        # (--model cyber-tiel-35b / qwen38-27b-cyber / cyber-ornith-9b: one file a quant at one commit a repo, the sizes
        # rounded up for "gb"; the two dense ones size their GPU from the files and fetch no unsloth NextN block)
        want = {"cyber-tiel-35b": ("peculiar-ragdoll/Cyber-Tiel-Coder-35B-A3B-GGUF-MTP", ("UD-Q4_K_XL", "UD-IQ3_XXS"),
                                   "Cyber-Tiel-Coder-35B-A3B-MTP-{}.gguf"),
                "qwen38-27b-cyber": ("philbert440/Qwen3.8-27B-Uncensored-Cyber-GGUF", ("Q4_K_M", "Q8_0"),
                                     "Qwen3.8-27B-Uncensored-Cyber-{}.gguf"),
                "cyber-ornith-9b": ("mradermacher/Cyber-Ornith-1.5-9B-OBLITERATED-i1-GGUF", ("i1-Q4_K_M", "i1-Q6_K"),
                                    "Cyber-Ornith-1.5-9B-OBLITERATED.{}.gguf")}
        for key, (repo, quants, tmpl) in want.items():
            m = A.MODELS[key]
            self.assertEqual((m["repo"], m["quants"], m["folder"], m["quant"]), (repo, quants, "", quants[0]))
            self.assertEqual(A.REVISIONS[repo], m["revision"])
            for quant in quants:
                (path, size, sha), = m["files_by_quant"][quant]
                self.assertEqual(path, tmpl.format(quant))
                self.assertTrue(5e9 < size < 29e9 and len(sha) == 64)
                self.assertEqual(m["prefix_tmpl"].format(q=quant), path[:-len("gguf")])
                self.assertEqual(m.get("gb_by_quant", {}).get(quant, m["gb"]), -(-size // 10 ** 9))
                if "quant_gb" in m:
                    self.assertAlmostEqual(m["quant_gb"][quant][0], size / 1e9, delta=0.01)
                    self.assertTrue(m["quant_gb"][quant][1])
        self.assertIn("qwen38-27b-cyber", A.ORCA27)
        self.assertFalse(A.MODELS["qwen38-27b-cyber"].get("text_only"))   # (v1.3.277: its own mmproj)
        self.assertIs(A.MODELS["qwen38-27b-cyber"]["mmproj"], A.Q27CYBER_MMPROJ)
        self.assertAlmostEqual(A.dense_shift("qwen38-27b-cyber", "Q8_0")[0], 9.63, delta=0.01)
        path, size, sha = A.MODELS["qwen38-27b-cyber"]["mtp_file"]
        self.assertEqual((path, size, len(sha)), ("mtp-Qwen3.8-27B-Uncensored-Cyber-Q4_0.gguf", 1680272000, 64))

    def test_minicpmo55_is_pinned(self):
        # (--model minicpmo55: the maker's plain GGUFs - not the LCO-* ones, whose experts are packed for its own runtime -
        # at one commit; the language model only, the maker's sampling)
        m = A.MODELS["minicpmo55"]
        self.assertEqual((m["repo"], m["quant"], m["quants"]),
                         ("openbmb/MiniCPM-o-5_5-gguf", "Q4_K_M", ("Q4_K_M", "mix_q3gud_im", "Q8_0")))
        self.assertEqual(A.REVISIONS[m["repo"]], m["revision"])
        for quant in m["quants"]:
            (path, size, sha), = m["files_by_quant"][quant]
            self.assertEqual(path, "MiniCPM-o-5_5-%s.gguf" % quant)
            self.assertEqual(m["prefix_tmpl"].format(q=quant), path[:-len("gguf")])
            self.assertEqual((m["gb_by_quant"].get(quant, m["gb"]), len(sha)), (-(-size // 10 ** 9), 64))
        self.assertEqual(m["sampling"], {"temperature": 0.6, "top_p": 0.95, "top_k": 20})
        self.assertTrue(m["text_only"])
        self.assertIn("enable_thinking is defined and enable_thinking is true",   # (thinking off unless asked)
                      m["chat_template"].read_text(encoding="utf-8"))

    def test_qwen4_35b_is_pinned_in_both_layouts(self):
        # (--model qwen4-35b: unsloth's shard 1 of a quant's folder plus the engram/ table file in place of shard 2;
        # --model qwen4-35b-ggml: ggml-org's one file with the table inside; both packed --fast for the qwen4exp path)
        u = A.MODELS["qwen4-35b"]
        self.assertEqual((u["repo"], u["quants"], u["quant"]), ("unsloth/Qwen4-35B-A3B-GGUF", ("UD-Q4_K_XL", "UD-IQ2_XXS"),
                                                                "UD-Q4_K_XL"))
        for quant in u["quants"]:
            (p1, s1, h1), (p2, s2, h2) = u["files_by_quant"][quant]
            self.assertEqual(p1, "%s/Qwen4-35B-A3B-%s-00001-of-00002.gguf" % (quant, quant))
            self.assertEqual(p2, "engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file")
            self.assertEqual(s2, 11520258240)
            self.assertTrue(len(h1) == len(h2) == 64)
            self.assertEqual(u.get("gb_by_quant", {}).get(quant, u["gb"]), -(-s1 // 10 ** 9))
        g = A.MODELS["qwen4-35b-ggml"]
        for quant in g["quants"]:
            files = g["files_by_quant"][quant]    # (three shards since ggml-org's 2026-12-07 upload)
            self.assertEqual([f[0] for f in files], ["Qwen4-35B-A3B-%s-%05d-of-00003.gguf" % (quant, k) for k in (1, 2, 3)])
            self.assertTrue(all(len(f[2]) == 64 for f in files))
            self.assertTrue(files[0][0].startswith(g["prefix_tmpl"].format(q=quant)))
            self.assertEqual(g.get("gb_by_quant", {}).get(quant, g["gb"]), -(-sum(f[1] for f in files) // 10 ** 9))
        # unsloth's shard 1 replaced in place on 2026-12-07 (Qwen's new MTP block) and 2026-12-28 (Dynamic v3.5): the
        # earlier bytes still accepted
        for quant in u["quants"]:
            (p1, s1, h1), _ = u["files_by_quant"][quant]
            self.assertEqual(len(set(A.SUPERSEDED_SHA[h1])), 2 if quant == "UD-Q4_K_XL" else 1)
            self.assertNotIn(h1, A.SUPERSEDED_SHA[h1])
            # (UD-IQ2_XXS stays at the commit before v3.5: the new file is further from Q8_0)
            self.assertEqual("/%s/" % u["revision"] in A.hf_file(u["repo"], p1), quant == "UD-Q4_K_XL")
            self.assertEqual(len(A.hf_file(u["repo"], p1).split("/resolve/")[1].split("/")[0]), 40)
        for m in (u, g):
            self.assertEqual(A.REVISIONS[m["repo"]], m["revision"])
            self.assertEqual(m["pack_args"], ["--fast"])

    def test_the_qwen4_derivatives_are_pinned(self):
        # (Dark-Frost-35B: unsloth's layout, shard 2 the table only; LangCohesive v3.7: one file, the table inside;
        # both on the qwen4exp path: packed --fast, the Qwen4 drafter steps, a VRAM figure for DFlash 2's fit)
        d = A.MODELS["dark-frost-35b"]
        (p1, s1, h1), (p2, s2, h2) = d["files_by_quant"]["UD-IQ4_XS"]
        self.assertEqual((p1, p2), ("UD-IQ4_XS/Dark-Frost-35B-UD-IQ4_XS-00001-of-00002.gguf",
                                    "UD-IQ4_XS/Dark-Frost-35B-UD-IQ4_XS-00002-of-00002.gguf"))
        self.assertEqual(d["gb"], -(-(s1 + s2) // 10 ** 9))
        lc = A.MODELS["langcohesive-35b"]
        ((p, s, h),) = lc["files_by_quant"]["Q4_K_M-Pro"]
        self.assertTrue(p.startswith(lc["prefix_tmpl"].format(q="Q4_K_M-Pro")))
        self.assertEqual(lc["gb"], -(-s // 10 ** 9))
        for key, m in (("dark-frost-35b", d), ("langcohesive-35b", lc)):
            self.assertIn(key, A.QWEN4_KEYS)
            self.assertIn(key, A.QWEN4_MTP_IN_FILE)
            self.assertEqual(A.REVISIONS[m["repo"]], m["revision"])
            self.assertEqual(m["pack_args"], ["--fast"])
            self.assertIn(m["quant"], A.QWEN4_VRAM_GB)
            self.assertTrue(all(len(f[2]) == 64 for f in m["files_by_quant"][m["quant"]]))

    def test_gsq_rco_takes_the_q8_table_and_its_mtp_block(self):
        # (ISTA-DASLab's GSQ-RCO: shard 1 + the repo's ngram/ Q8_0 table in place of the shard 2 it never uploaded, the
        # same table for every quant; the 12-07 MTP block in the file, setup's default drafter)
        m = A.MODELS["qwen4-35b-gsq"]
        self.assertEqual(A.REVISIONS[m["repo"]], m["revision"])
        for q in m["quants"]:
            (p1, s1, h1), (p2, s2, h2) = m["files_by_quant"][q]
            self.assertEqual(p1, f"Qwen4-35B-A3B-GSQ-RCO-{q}-00001-of-00002.gguf")
            self.assertEqual((p2, s2), ("ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf", 21760487616))
            self.assertEqual(m.get("gb_by_quant", {}).get(q, m["gb"]), -(-(s1 + s2) // 10 ** 9))
            self.assertIn(q, A.QWEN4_VRAM_GB)
            self.assertTrue(len(h1) == len(h2) == 64)
        self.assertIn("qwen4-35b-gsq", A.QWEN4_KEYS)
        self.assertIn("qwen4-35b-gsq", A.QWEN4_MTP_IN_FILE)

    def test_agnes31_flash_pins_numaros_files_and_its_own_encoder(self):
        # (Numaro's Agnes-3.1-Flash GGUFs: a folder a quant of two shards, shard 2 the same n-gram table in each)
        m = A.MODELS["agnes31-flash"]
        self.assertEqual(A.REVISIONS[m["repo"]], m["revision"])
        self.assertEqual((m["quant"], m["pack_args"]), ("Q4_K_M", ["--fast"]))
        own = m["quant_repo"]["Q4_K_M-zephel01"]   # (our own file, the table inside)
        self.assertEqual(A.REVISIONS[own["repo"]], own["revision"])
        self.assertEqual(len(own["revision"]), 40)
        self.assertEqual(m["gb_by_quant"]["Q4_K_M-zephel01"], -(-own["files"][0][1] // 10 ** 9))
        self.assertEqual(sorted(m["quants"]), sorted([*m["files_by_quant"], *m["quant_repo"]]))
        tables = set()
        for q in m["files_by_quant"]:
            (p1, s1, h1), (p2, s2, h2) = m["files_by_quant"][q]
            self.assertEqual(p1, f"{q}/Agnes-3.1-Flash-NumaroQ-{q}-00001-of-00002.gguf")
            self.assertEqual(p2, f"{q}/Agnes-3.1-Flash-NumaroQ-{q}-00002-of-00002.gguf")
            self.assertEqual(m["gb_by_quant"].get(q, m["gb"]), -(-(s1 + s2) // 10 ** 9))
            self.assertTrue(len(h1) == len(h2) == 64)
            tables.add((s2, h2))
        self.assertEqual(len(tables), 1)
        self.assertIn("agnes31-flash", A.QWEN4_KEYS)
        self.assertIn("agnes31-flash", A.QWEN4_MTP_IN_FILE)
        self.assertEqual((A.AGNES31_MMPROJ["repo"], A.AGNES31_MMPROJ["revision"]), (m["repo"], m["revision"]))
        self.assertNotEqual(A.AGNES31_MMPROJ["file"][2], A.QWEN4_MMPROJ["file"][2])

    def test_agnes31_flash_abliterated_shares_one_table_and_drafts_with_mtp(self):
        m = A.MODELS["agnes31-flash-abl"]
        self.assertEqual(A.REVISIONS[m["repo"]], m["revision"])
        self.assertEqual((m["quant"], m["pack_args"], sorted(m["quants"])),
                         ("Q4_K_XL", ["--fast"], sorted(m["files_by_quant"])))
        tables = set()
        for q, files in m["files_by_quant"].items():
            (p1, s1, h1), table = files
            self.assertTrue(p1.startswith(q + "/") and p1.endswith(f"-{q}-00001-of-00002.gguf") and len(h1) == 64)
            self.assertEqual(m["gb_by_quant"].get(q, m["gb"]), -(-(s1 + table[1]) // 10 ** 9))
            tables.add(table)
        self.assertEqual(len(tables), 1)
        self.assertIn("-engram-", tables.pop()[0])   # (the name iq_pack.py looks for beside shard 1)
        for keys in (A.QWEN4_KEYS, A.QWEN4_MTP_IN_FILE, A.AGNES31_FLASH_KEYS):
            self.assertIn("agnes31-flash-abl", keys)
        self.assertEqual((A.AGNES31_ABL_MMPROJ["repo"], A.AGNES31_ABL_MMPROJ["revision"]), (m["repo"], m["revision"]))
        self.assertNotEqual(A.AGNES31_ABL_MMPROJ["file"][2], A.AGNES31_MMPROJ["file"][2])
        with tempfile.TemporaryDirectory() as d, mock.patch.object(A, "S"):
            cfg = Path(d) / "c.json"
            cfg.write_text("{}", encoding="utf-8")
            a = Namespace(model="agnes31-flash-abl", mtp=False, no_mtp=False, dflash=False, no_dflash=False, yes=True)
            self.assertTrue(A.mtp_q4_step(a, cfg, a.model, "Q4_K_XL", "cuda", [{"vram_gb": 32.0}]))
            self.assertEqual(json.loads(cfg.read_text(encoding="utf-8"))["env"], {"STRATA_Q4X_MTP": "1"})

    def test_agnes31_flash_drafts_with_mtp_on_amd_too(self):
        # (R9700, abliterated Q4_K_XL: code 100 -> 162, Japanese 102 -> 109 tok/s; Qwen4-35B-A3B keeps its own rule)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(A, "S"):
            cfg = Path(d) / "c.json"
            one, two = [{"vram_gb": 32.0}], [{"vram_gb": 32.0}] * 2
            for key in A.AGNES31_FLASH_KEYS:
                a = Namespace(model=key, mtp=False, no_mtp=False, dflash=False, no_dflash=False, yes=True)
                cfg.write_text("{}", encoding="utf-8")
                self.assertFalse(A.mtp_q4_step(a, cfg, key, "Q4_K_XL", "hip", two))
                self.assertTrue(A.mtp_q4_step(a, cfg, key, "Q4_K_XL", "hip", one))
                self.assertEqual(json.loads(cfg.read_text(encoding="utf-8"))["env"], {"STRATA_Q4X_MTP": "1"})
                a.no_mtp = True
                self.assertFalse(A.mtp_q4_step(a, cfg, key, "Q4_K_XL", "hip", one))
                self.assertEqual(json.loads(cfg.read_text(encoding="utf-8"))["env"], {})

    def test_agnes31_flash_drafts_with_its_own_mtp_block(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(A, "S"):
            cfg = Path(d) / "c.json"
            gpus = [{"vram_gb": 32.0}]
            a = Namespace(model="agnes31-flash", mtp=False, no_mtp=False, dflash=False, no_dflash=False, yes=True)
            cfg.write_text("{}", encoding="utf-8")
            self.assertTrue(A.mtp_q4_step(a, cfg, a.model, "Q4_K_M", "cuda", gpus))
            self.assertEqual(json.loads(cfg.read_text(encoding="utf-8"))["env"], {"STRATA_Q4X_MTP": "1"})
            a.no_mtp = True   # (n-gram drafts then: Qwen4's DFlash 2 drafter is not fetched for it)
            self.assertFalse(A.mtp_q4_step(a, cfg, a.model, "Q4_K_M", "cuda", gpus))
            A.dflash_q4_step(a, Path(d), cfg, gpus, "cuda", "Q4_K_M")
            self.assertEqual(json.loads(cfg.read_text(encoding="utf-8"))["env"], {})

    def test_atomicchat_uncensored_pins_both_shards_and_merges_the_repair_lora(self):
        # (AtomicChat's Qwen4-35B-A3B-Uncensored: shard 1 + shard 2 (the n-gram table alone) at the repo's top level, a
        # pinned commit; the Repair LoRA merged into <quant>-repair/ unless --no-repair, which names the config apart)
        m = A.MODELS["qwen4-35b-unc"]
        self.assertEqual(A.REVISIONS[m["repo"]], m["revision"])
        self.assertEqual(m["quant"], "AD-IQ4_XS")
        for q in m["quants"]:
            (p1, s1, h1), (p2, s2, h2) = m["files_by_quant"][q]
            self.assertEqual(p1, f"Qwen4-35B-A3B-Uncensored-{q}-00001-of-00002.gguf")
            self.assertEqual(p2, f"Qwen4-35B-A3B-Uncensored-{q}-00002-of-00002.gguf")
            self.assertEqual(m.get("gb_by_quant", {}).get(q, m["gb"]), -(-(s1 + s2) // 10 ** 9))
            self.assertIn(q, A.QWEN4_VRAM_GB)
            self.assertTrue(len(h1) == len(h2) == 64)
        path, size, sha = m["repair_lora"]
        self.assertEqual((path, size, len(sha)), ("Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf", 4006208, 64))
        self.assertIn("qwen4-35b-unc", A.QWEN4_KEYS)
        self.assertIn("qwen4-35b-unc", A.QWEN4_MTP_IN_FILE)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(A, "fetch_files") as ff, \
                mock.patch.object(A.S, "run") as run, mock.patch.object(A.S, "check_shards"), \
                mock.patch.object(A.S, "ok"):
            mdir = Path(d) / "models" / m["repo"] / "AD-IQ3_S"
            mdir.mkdir(parents=True)
            files = list(m["files_by_quant"]["AD-IQ3_S"])
            (mdir / files[1][0]).write_bytes(b"t")
            run.side_effect = lambda cmd, **k: Path(cmd[4]).write_bytes(b"merged")
            rdir, got = A.repair_step(Namespace(), Path(d), m, mdir, files)
            self.assertEqual(rdir, mdir.with_name("AD-IQ3_S-repair"))
            self.assertEqual(ff.call_args[0][2], [(m["repo"], mdir, [m["repair_lora"]])])
            self.assertEqual(Path(run.call_args[0][0][1]).name, "q4_lora_merge.py")
            self.assertEqual((rdir / files[0][0]).read_bytes(), b"merged")
            self.assertTrue(os.path.samefile(rdir / files[1][0], mdir / files[1][0]))
            self.assertEqual([f[0] for f in got], [files[0][0], files[1][0]])
            A.repair_step(Namespace(), Path(d), m, mdir, files)
            self.assertEqual(run.call_count, 1)   # (merged once)

    def test_an_earlier_upload_is_kept_with_a_note(self):
        # (a file the repo replaced in place, downloaded before: kept with a warning, read once, not read again on the
        # next run; other bytes of the right size still stop setup)
        old_body, new_body = b"o" * 100, b"n" * 100
        old, new = hashlib.sha256(old_body).hexdigest(), hashlib.sha256(new_body).hexdigest()
        a = Namespace(download_model=True, yes=True)
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(A.SUPERSEDED_SHA, {new: (old,)}), \
                mock.patch.object(A.S, "say"), mock.patch.object(A.S, "ok"), mock.patch.object(A.S, "check_shards"), \
                mock.patch.object(A.S, "download"):
            f = Path(d) / "m.gguf"
            f.write_bytes(old_body)
            groups = [("r/x", Path(d), [("q/m.gguf", 100, new)])]
            for _ in range(2):
                with mock.patch.object(A.S, "warn") as w, mock.patch.object(A, "sha256_of", wraps=A.sha256_of) as h:
                    A.fetch_files(a, Path(d), groups)
                    self.assertEqual(w.call_count, 1)
                reads = h.call_count
            self.assertEqual(reads, 0)    # (the second run: the mark)
            os.utime(f, (1, 1))
            f.write_bytes(b"y" * 100)
            for m in Path(d).glob("*.sha256"):
                m.unlink()
            with mock.patch.object(A.S, "warn"), self.assertRaises(SystemExit):
                A.fetch_files(a, Path(d), groups)

    def test_huihuis_two_files_are_pinned_in_their_folders(self):
        # (--model inkling2mini-huihui / -huihui-gsq: one repo, a file in its ggml-org / GSQ-RCO folder each, at one
        # commit; set up in their own quant folders, images and unsloth's drafter as inkling2mini)
        self.put()
        repo = "huihui-ai/Huihui-Inkling-2-Mini-abliterated-GGUF"
        models = self.mdir.parents[2]
        for key, quant, folder in (("inkling2mini-huihui", "IQ4_NL", "ggml-org"), ("inkling2mini-huihui-gsq", "IQ3_S", "GSQ-RCO")):
            m = A.MODELS[key]
            self.assertEqual((m["repo"], m["quant"], m["quants"], m["folder"]), (repo, quant, (quant,), folder))
            (path, size, sha), = m["files_by_quant"][quant]
            self.assertTrue(path.startswith(folder + "/") and size > 11e9 and len(sha) == 64)
            self.assertEqual(m["prefix_tmpl"].format(q=quant), path.split("/")[1][:-len("gguf")])
            self.assertEqual(A.hf_file(repo, path), f"https://huggingface.co/{repo}/resolve/{m['revision']}/{path}")
            self.assertIn(key, A.INK2M_IMAGES)
            self.assertEqual(A.ink_dspark_found(models / repo / quant), self.dst)
        self.assertEqual(A.MODELS["inkling2mini-huihui"]["revision"], A.MODELS["inkling2mini-huihui-gsq"]["revision"])

    def test_oras_two_sizes_are_pinned_at_the_top_level(self):
        # (--model inkling2mini-ora [--quant 2.4bpw]: one repo, a file a size at its top level, at one commit; set up in
        # their own quant folders, images and unsloth's drafter as inkling2mini)
        self.put()
        repo = "oracomputing/Inkling-2-Mini-Ora-GGUF"
        models = self.mdir.parents[2]
        m = A.MODELS["inkling2mini-ora"]
        self.assertEqual((m["repo"], m["quant"], m["quants"], m["folder"]), (repo, "2.6bpw", ("2.6bpw", "2.4bpw"), ""))
        self.assertEqual(A.REVISIONS[repo], m["revision"])
        for quant in m["quants"]:
            (path, size, sha), = m["files_by_quant"][quant]
            self.assertEqual(path, f"Inkling-2-Mini-Ora-{quant}.gguf")
            self.assertTrue(7e9 < size < 9e9 and len(sha) == 64)
            self.assertEqual(m["prefix_tmpl"].format(q=quant), path[:-len("gguf")])
            self.assertEqual(m.get("gb_by_quant", {}).get(quant, m["gb"]), -(-size // 10 ** 9))
            self.assertEqual(A.hf_file(repo, path), f"https://huggingface.co/{repo}/resolve/{m['revision']}/{path}")
            self.assertEqual(A.ink_dspark_found(models / repo / quant), self.dst)
        self.assertIn("inkling2mini-ora", A.INK2M_IMAGES)

    def test_the_japanese_tuning_two_files_are_pinned_in_the_unsloth_folder(self):
        # (--model inkling2mini-jp [--quant UD-Q3_K_XL]: Aikimi's repo, two files of its unsloth folder at one commit; set
        # up in their own quant folders, images and unsloth's drafter as inkling2mini)
        self.put()
        repo = "Aikimi/Inkling-2-Mini-Abliterated-JP-GGUF"
        models = self.mdir.parents[2]
        m = A.MODELS["inkling2mini-jp"]
        self.assertEqual((m["repo"], m["quant"], m["quants"], m["folder"]),
                         (repo, "UD-Q4_K_XL", ("UD-Q4_K_XL", "UD-Q3_K_XL"), "unsloth"))
        self.assertEqual(A.REVISIONS[repo], m["revision"])
        for quant in m["quants"]:
            (path, size, sha), = m["files_by_quant"][quant]
            self.assertEqual(path, f"unsloth/Inkling-2-Mini-JP-test-{quant}.gguf")
            self.assertTrue(13e9 < size < 18e9 and len(sha) == 64)
            self.assertEqual(m["prefix_tmpl"].format(q=quant), path.split("/")[1][:-len("gguf")])
            self.assertEqual(m.get("gb_by_quant", {}).get(quant, m["gb"]), -(-size // 10 ** 9))
            self.assertEqual(A.hf_file(repo, path), f"https://huggingface.co/{repo}/resolve/{m['revision']}/{path}")
            self.assertEqual(A.ink_dspark_found(models / repo / quant), self.dst)
        self.assertIn("inkling2mini-jp", A.INK2M_IMAGES)

    def test_an_old_config_naming_the_found_file_loses_the_line(self):
        # (v1.3.195-v1.3.199 setups wrote the path: loaded whatever the VRAM; now the engine's check applies)
        self.put()
        self.name(str(self.dst))
        self.assertNotIn("STRATA_INK_DSPARK", self.run_step())

    def test_a_config_that_names_another_file_keeps_it_and_no_dspark_writes_0(self):
        self.name("/elsewhere/d.gguf")
        self.put()
        self.assertEqual(self.run_step()["STRATA_INK_DSPARK"], "/elsewhere/d.gguf")
        self.assertEqual(self.run_step(no_dspark=True)["STRATA_INK_DSPARK"], "0")
        self.assertTrue(self.dst.exists())   # the file stays
        self.assertEqual(self.run_step(no_dspark=True)["STRATA_INK_DSPARK"], "0")
        self.assertEqual(self.run_step()["STRATA_INK_DSPARK"], "0")   # (off stays off)

    def test_not_with_a_layer_split_or_amd(self):
        self.put()
        self.name(str(self.dst))
        self.assertNotIn("STRATA_INK_DSPARK", self.run_step(gpus=self.gpu * 2))
        self.name("/elsewhere/d.gguf")
        self.assertNotIn("STRATA_INK_DSPARK", self.run_step(backend="hip"))

    def drafter(self, f: Path, names) -> Path:
        import numpy as np
        import gguf_io
        f.parent.mkdir(parents=True, exist_ok=True)
        w = gguf_io.Writer(f, arch="dflash")
        for n in names:
            w.add_tensor(n, [4], "F32", np.zeros(4, np.float32))
        return w.write()

    def test_the_newer_layout_is_read_and_the_old_file_wins(self):
        # (unsloth, 2026-11-23: dspark-Inkling-2-Mini-Q8_0.gguf became the newer dflash layout, the old one _Old;
        # the engine reads both since v1.3.213 and prefers _Old where both are)
        new = self.drafter(self.dst, ["markov_w1.weight", "markov_w2.weight", "markov_w2.bias", "mask_embd.weight"])
        self.assertTrue(A.ink_dspark_new_layout(new))
        self.assertEqual(A.ink_dspark_found(self.mdir), new)
        with mock.patch.object(A.S, "warn") as warn, mock.patch.object(A.S, "ok") as ok:
            self.assertNotIn("STRATA_INK_DSPARK", self.run_step())
        warn.assert_not_called()
        self.assertIn("the newer layout", ok.call_args[0][0])
        old = self.drafter(self.dst.with_name(A.INK_DSPARK_OLD), ["markov_w1.weight", "dspark_fuse.weight"])
        self.assertFalse(A.ink_dspark_new_layout(old))
        self.assertEqual(A.ink_dspark_found(self.mdir), old)
        with mock.patch.object(A.S, "warn") as warn, mock.patch.object(A.S, "ok") as ok:
            self.assertNotIn("STRATA_INK_DSPARK", self.run_step())
        warn.assert_not_called()
        self.assertIn("the older layout", ok.call_args[0][0])


class MuseDflashStep(unittest.TestCase):
    """muse_dflash_step (Muse-Glimmer-1.5-30B's DFlash 2 drafter) against a config in a temporary folder, the drafter
    'downloaded' from a local file: opt-in with --dflash (size and SHA-256 checked), --no-dflash takes it out."""

    PINNED = dict(A.MUSE_DFLASH)   # (read before setUp patches it)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.data = d / "Abyss-data"
        self.cfg = d / "abyss-muse-glimmer-test.json"
        self.cfg.write_text(json.dumps({"exe": "abyss", "env": {"STRATA_LANG": "ja-en"}}), encoding="utf-8")
        src = d / "src" / "dflash" / "drafter.gguf"
        src.parent.mkdir(parents=True)
        src.write_bytes(b"GGUF dflash" * 100)
        self.sha = hashlib.sha256(src.read_bytes()).hexdigest()
        self.size = src.stat().st_size
        self.patches = [mock.patch.object(A, "DSPARK_URL", str(d / "src") + "/{file}"),
                        mock.patch.dict(A.MUSE_DFLASH, {"file": ("drafter.gguf", self.size, self.sha)})]
        for pt in self.patches:
            pt.start()
        self.gpu = [{"index": 0, "vram_gb": 32.0}]
        self.dst = self.data / "models" / A.MUSE_DFLASH["repo"] / "dflash" / "drafter.gguf"

    def tearDown(self):
        for pt in self.patches:
            pt.stop()
        self.tmp.cleanup()

    def run_step(self, fits=True, gpus=None, **kw):
        a = Namespace(dflash=kw.get("dflash", False), no_dflash=kw.get("no_dflash", False), yes=True)
        A.muse_dflash_step(a, self.data, self.cfg, gpus or self.gpu, fits)
        return json.loads(self.cfg.read_text(encoding="utf-8"))["env"]

    def test_opt_in(self):
        self.assertNotIn("STRATA_MUSE_DFLASH", self.run_step())
        self.assertFalse(self.dst.exists())
        env = self.run_step(dflash=True)
        self.assertEqual(env["STRATA_MUSE_DFLASH"], str(self.dst))
        self.assertEqual(env["STRATA_LANG"], "ja-en")   # the rest of the env stays
        self.assertEqual(self.run_step()["STRATA_MUSE_DFLASH"], str(self.dst))   # setup again keeps it

    def test_where_it_does_not_fit_it_warns(self):
        with mock.patch.object(A.S, "warn") as warn:
            self.assertEqual(self.run_step(fits=False, dflash=True)["STRATA_MUSE_DFLASH"], str(self.dst))
        self.assertEqual(warn.call_count, 1)

    def test_no_dflash_takes_it_out(self):
        self.run_step(dflash=True)
        self.assertNotIn("STRATA_MUSE_DFLASH", self.run_step(no_dflash=True))
        self.assertTrue(self.dst.exists())   # the file stays

    def test_not_with_two_gpus(self):
        self.assertNotIn("STRATA_MUSE_DFLASH", self.run_step(gpus=self.gpu * 2, dflash=True))
        self.assertFalse(self.dst.exists())

    def test_a_wrong_file_stops(self):
        for bad in (("drafter.gguf", self.size, "0" * 64), ("drafter.gguf", self.size + 1, self.sha)):
            with mock.patch.dict(A.MUSE_DFLASH, {"file": bad}):
                with self.assertRaises(SystemExit):
                    self.run_step(dflash=True)

    def test_a_drafter_already_there_is_checked_not_fetched(self):
        # (a plain mirror of the repo - Meta's drafter sits in muse-glimmer-meta's own model folder): no download, not
        # even the server's HEAD request
        self.dst.parent.mkdir(parents=True)
        self.dst.write_bytes(b"GGUF dflash" * 100)
        with mock.patch.object(A.S, "download", side_effect=AssertionError("fetched again")):
            self.assertEqual(self.run_step(dflash=True)["STRATA_MUSE_DFLASH"], str(self.dst))

    def test_every_muse_key_takes_the_flags(self):
        # (setup's option check let --dflash / --no-dflash through for Qwen's keys only: muse-glimmer --dflash stopped
        # there before its drafter step was reached)
        for key in A.MUSE_KEYS:
            for flag in ("--dflash", "--no-dflash"):
                with mock.patch.object(sys, "argv", ["abyss_setup.py", "--model", key, flag]), \
                        mock.patch.object(A.S, "step", side_effect=RuntimeError("past the option check")), \
                        self.assertRaisesRegex(RuntimeError, "past the option check"):
                    A.main()

    def test_the_pin(self):
        name, size, sha = self.PINNED["file"]
        self.assertEqual((name, self.PINNED["folder"]), ("dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf", "dflash"))
        self.assertEqual(self.PINNED["repo"], A.MODELS["muse-glimmer"]["repo"])
        self.assertEqual(self.PINNED["rev"], A.MUSE_MMPROJ["revision"])   # (the commit the GGUFs are pinned to)
        self.assertTrue(2.9e9 < size < 3.0e9 and len(sha) == 64 and int(sha, 16) >= 0)


class DFlash27Step(unittest.TestCase):
    """dflash27_step (Qwen3.8-27B's DFlash 2 drafter) against a config in a temporary folder, the drafter 'downloaded'
    from a local file: on by default where it fits, --no-dflash takes it out, --dflash sets it up where it does not."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.data = d / "Abyss-data"
        self.cfg = d / "abyss-qwen38-27b-test.json"
        self.cfg.write_text(json.dumps({"exe": "abyss", "env": {"STRATA_LANG": "ja-en"}}), encoding="utf-8")
        src = d / "src" / "drafter27.gguf"
        src.parent.mkdir()
        src.write_bytes(b"GGUF dflash" * 100)
        sha = hashlib.sha256(src.read_bytes()).hexdigest()
        self.patches = [mock.patch.object(A, "DSPARK_URL", str(src.parent) + "/{file}"),
                        mock.patch.object(A, "DFLASH27_FILE", ("drafter27.gguf", src.stat().st_size, sha))]
        for pt in self.patches:
            pt.start()
        self.gpu = [{"index": 0, "vram_gb": 32.0}]
        self.dst = self.data / "models" / A.DFLASH27_REPO / "drafter27.gguf"

    def tearDown(self):
        for pt in self.patches:
            pt.stop()
        self.tmp.cleanup()

    def run_step(self, fits=True, gpus=None, **kw):
        a = Namespace(dflash=kw.get("dflash", False), no_dflash=kw.get("no_dflash", False), yes=True)
        A.dflash27_step(a, self.data, self.cfg, gpus or self.gpu, fits)
        return json.loads(self.cfg.read_text(encoding="utf-8"))["env"]

    def test_on_by_default_where_it_fits(self):
        env = self.run_step()
        self.assertEqual(env["STRATA_Q35_DFLASH"], str(self.dst))
        self.assertEqual(env["STRATA_LANG"], "ja-en")   # the rest of the env stays
        self.assertTrue(self.dst.with_name("drafter27.gguf.sha256").exists())

    def test_off_where_it_does_not_fit_unless_dflash(self):
        self.assertNotIn("STRATA_Q35_DFLASH", self.run_step(fits=False))
        self.assertFalse(self.dst.exists())
        self.assertEqual(self.run_step(fits=False, dflash=True)["STRATA_Q35_DFLASH"], str(self.dst))

    def test_no_dflash_skips_it_and_takes_it_out(self):
        self.assertNotIn("STRATA_Q35_DFLASH", self.run_step(no_dflash=True))
        self.assertFalse(self.dst.exists())
        self.run_step()
        env = self.run_step(no_dflash=True)
        self.assertNotIn("STRATA_Q35_DFLASH", env)
        self.assertTrue(self.dst.exists())   # the file stays

    def test_not_with_a_layer_split(self):
        env = self.run_step(gpus=self.gpu * 2)
        self.assertNotIn("STRATA_Q35_DFLASH", env)
        self.assertFalse(self.dst.exists())

    def test_a_wrong_file_stops(self):
        with mock.patch.object(A, "DFLASH27_FILE", ("drafter27.gguf", 1100, "0" * 64)):
            with self.assertRaises(SystemExit):
                self.run_step()
        self.assertFalse(self.dst.with_name("drafter27.gguf.sha256").exists())

    PINNED = A.DFLASH27_FILE   # (read before setUp patches it)

    def test_the_pinned_file(self):
        name, size, sha = self.PINNED
        self.assertEqual((name, size), ("Qwen3.8-27B-DFlash2-Q4_K_M.gguf", 1143006816))
        self.assertTrue(sha.startswith("1a25c568") and len(sha) == 64)


class DFlashQ4Step(unittest.TestCase):
    """dflash_q4_step (Qwen4-35B-A3B's DFlash 2 drafter) against a config in a temporary folder: the checkpoint
    'downloaded' from local files, its conversion stubbed (tools/q4_dflash2_convert.py has its own test): on by default
    where the file and the drafter fit in VRAM, --no-dflash takes it out, --dflash sets it up where they do not."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.data = d / "Abyss-data"
        self.cfg = d / "abyss-qwen4-35b-test.json"
        self.cfg.write_text(json.dumps({"exe": "abyss", "env": {"STRATA_LANG": "ja-en"}}), encoding="utf-8")
        srcd = d / "src"
        srcd.mkdir()
        files = []
        for name, body in (("model.safetensors", b"safetensors" * 100), ("config.json", b'{"x": 1}')):
            (srcd / name).write_bytes(body)
            files.append((name, len(body), hashlib.sha256(body).hexdigest()))
        self.converted = []

        def convert(cmd, *args, **kw):
            self.converted.append(cmd)
            Path(cmd[-1]).write_bytes(b"GGUF")
            return mock.Mock(returncode=0)

        self.patches = [mock.patch.object(A, "DSPARK_URL", str(srcd) + "/{file}"),
                        mock.patch.object(A, "DFLASH_Q4_FILES", tuple(files)),
                        mock.patch("subprocess.run", side_effect=convert)]
        for pt in self.patches:
            pt.start()
        self.gpu = [{"index": 0, "vram_gb": 32.0}]
        self.dst = self.data / "models" / A.DFLASH_Q4_REPO / A.DFLASH_Q4_GGUF

    def tearDown(self):
        for pt in self.patches:
            pt.stop()
        self.tmp.cleanup()

    def run_step(self, quant="UD-Q4_K_XL", gpus=None, backend="cuda", **kw):
        a = Namespace(dflash=kw.get("dflash", False), no_dflash=kw.get("no_dflash", False), yes=True)
        A.dflash_q4_step(a, self.data, self.cfg, gpus or self.gpu, backend, quant)
        return json.loads(self.cfg.read_text(encoding="utf-8"))["env"]

    def test_on_by_default_where_it_fits(self):
        env = self.run_step()
        self.assertEqual(env["STRATA_Q4X_DFLASH"], str(self.dst))
        self.assertEqual(env["STRATA_LANG"], "ja-en")
        self.assertTrue(self.dst.exists())
        self.assertEqual(len(self.converted), 1)
        self.assertTrue(self.converted[0][1].endswith("q4_dflash2_convert.py"))
        self.run_step()   # (set up already: no second conversion)
        self.assertEqual(len(self.converted), 1)

    def test_off_where_it_does_not_fit_unless_dflash(self):
        small = [{"index": 0, "vram_gb": 24.0}]
        self.assertNotIn("STRATA_Q4X_DFLASH", self.run_step(gpus=small))
        self.assertNotIn("STRATA_Q4X_DFLASH", self.run_step(quant="Q8_0"))   # (not measured)
        self.assertFalse(self.dst.exists())
        self.assertEqual(self.run_step(quant="UD-IQ2_XXS", gpus=[{"index": 0, "vram_gb": 16.0}])["STRATA_Q4X_DFLASH"],
                         str(self.dst))
        self.cfg.write_text(json.dumps({"env": {}}), encoding="utf-8")
        self.assertEqual(self.run_step(gpus=small, dflash=True)["STRATA_Q4X_DFLASH"], str(self.dst))

    def test_an_amd_card_with_its_own_vram_and_one_gpu(self):
        # (v1.3.256, issue #71: an AMD card's VRAM - an R9700 - takes it too; an APU's shared memory does not, nor a
        # layer split, nor another backend)
        apu = [{"index": 0, "vram_gb": 96.0, "arch": "gfx1151", "name": "AMD Radeon 8060S"}]
        self.assertNotIn("STRATA_Q4X_DFLASH", self.run_step(backend="hip", gpus=apu))
        self.assertNotIn("STRATA_Q4X_DFLASH", self.run_step(gpus=self.gpu * 2))
        self.assertNotIn("STRATA_Q4X_DFLASH", self.run_step(backend="vulkan"))
        self.assertFalse(self.dst.exists())
        r9700 = [{"index": 0, "vram_gb": 31.86, "arch": "gfx1201", "name": "AMD Radeon AI PRO R9700"}]
        self.assertEqual(self.run_step(backend="hip", gpus=r9700)["STRATA_Q4X_DFLASH"], str(self.dst))

    def test_no_dflash_takes_it_out(self):
        self.run_step()
        env = self.run_step(no_dflash=True)
        self.assertNotIn("STRATA_Q4X_DFLASH", env)
        self.assertTrue(self.dst.exists())   # the file stays

    PINNED = A.DFLASH_Q4_FILES

    def test_the_pinned_files(self):
        (n1, s1, h1), (n2, s2, h2) = self.PINNED
        self.assertEqual((n1, s1, n2, s2), ("model.safetensors", 790326352, "config.json", 2072))
        self.assertTrue(h1.startswith("50dd263e") and h2.startswith("62812584"))
        self.assertEqual(len(A.DFLASH_Q4_REV), 40)


class MtpQ4Step(unittest.TestCase):
    """mtp_q4_step (Qwen4-35B-A3B's own MTP block): on by default for UD-IQ2_XXS on one NVIDIA GPU, --mtp sets
    STRATA_Q4X_MTP=1 for UD-Q4_K_XL too and takes DFlash 2 out, --no-mtp / --dflash keep it off; ggml-org's files have
    no block (a note, nothing set)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cfg = Path(self.tmp.name) / "abyss-qwen4-35b-test.json"
        self.cfg.write_text(json.dumps({"env": {"STRATA_LANG": "ja-en", "STRATA_Q4X_DFLASH": "/x/d.gguf"}}),
                            encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def run_step(self, model="qwen4-35b", quant="UD-Q4_K_XL", backend="cuda", gpus=None, **kw):
        a = Namespace(mtp=kw.get("mtp", False), no_mtp=kw.get("no_mtp", False), dflash=kw.get("dflash", False), yes=True)
        on = A.mtp_q4_step(a, self.cfg, model, quant, backend, gpus or [{"index": 0, "vram_gb": 16.0}])
        return on, json.loads(self.cfg.read_text(encoding="utf-8"))["env"]

    def test_on_by_default_for_iq2_xxs(self):
        on, env = self.run_step(quant="UD-IQ2_XXS")
        self.assertTrue(on)
        self.assertEqual(env["STRATA_Q4X_MTP"], "1")
        self.assertNotIn("STRATA_Q4X_DFLASH", env)

    def test_iq2_xxs_overrides(self):
        on, env = self.run_step(quant="UD-IQ2_XXS", no_mtp=True)
        self.assertFalse(on)
        self.assertNotIn("STRATA_Q4X_MTP", env)
        self.run_step(quant="UD-IQ2_XXS")
        on, env = self.run_step(quant="UD-IQ2_XXS", dflash=True)   # (--dflash: the DFlash step sets it up)
        self.assertFalse(on)
        self.assertNotIn("STRATA_Q4X_MTP", env)
        self.assertFalse(self.run_step(quant="UD-IQ2_XXS", backend="hip")[0])
        self.assertFalse(self.run_step(quant="UD-IQ2_XXS", gpus=[{"index": 0}, {"index": 1}])[0])

    def test_off_without_the_flag(self):
        on, env = self.run_step()
        self.assertFalse(on)
        self.assertNotIn("STRATA_Q4X_MTP", env)
        self.assertEqual(env["STRATA_Q4X_DFLASH"], "/x/d.gguf")

    def test_mtp_on_takes_dflash_out_and_stays(self):
        on, env = self.run_step(mtp=True)
        self.assertTrue(on)
        self.assertEqual(env["STRATA_Q4X_MTP"], "1")
        self.assertNotIn("STRATA_Q4X_DFLASH", env)
        self.assertEqual(env["STRATA_LANG"], "ja-en")
        self.assertTrue(self.run_step()[0])   # (a later setup without the flag keeps it)
        on, env = self.run_step(no_mtp=True)
        self.assertFalse(on)
        self.assertNotIn("STRATA_Q4X_MTP", env)

    def test_dark_frost_takes_its_mtp_block_by_default(self):
        # (Dark-Frost-35B carries Qwen's 12-07 MTP block: faster than DFlash 2 there on code and Japanese)
        on, env = self.run_step(model="dark-frost-35b", quant="UD-IQ4_XS")
        self.assertTrue(on)
        self.assertEqual(env["STRATA_Q4X_MTP"], "1")
        self.assertNotIn("STRATA_Q4X_DFLASH", env)
        self.assertFalse(self.run_step(model="dark-frost-35b", quant="UD-IQ4_XS", no_mtp=True)[0])

    def test_langcohesive_keeps_dflash_unless_asked(self):
        on, env = self.run_step(model="langcohesive-35b", quant="Q4_K_M-Pro")
        self.assertFalse(on)
        self.assertEqual(env["STRATA_Q4X_DFLASH"], "/x/d.gguf")
        self.assertTrue(self.run_step(model="langcohesive-35b", quant="Q4_K_M-Pro", mtp=True)[0])

    def test_ggml_files_have_no_block(self):
        on, env = self.run_step(model="qwen4-35b-ggml", mtp=True)
        self.assertFalse(on)
        self.assertNotIn("STRATA_Q4X_MTP", env)


class ToolkitSwitch(unittest.TestCase):
    """Setup again after a switch to another ROCm / CUDA toolkit (issue #1: ROCm 7.0 -> 10)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "build").mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def cache(self, **entries):
        (self.root / "build" / "CMakeCache.txt").write_text(
            "# This is the CMakeCache file.\n" + "".join(f"{k}:STRING={v}\n" for k, v in entries.items()),
            encoding="utf-8")

    def test_fresh_only_when_the_cache_names_another_compiler(self):
        build = self.root / "build"

        def fresh(clang):
            return A.S.cmake_fresh(build, ["cmake", "-DSTRATA_ENABLE_HIP=ON", f"-DCMAKE_HIP_COMPILER={clang}"])
        rocm10 = "/opt/rocm/core-10.0/llvm/bin/clang++"
        self.assertEqual(fresh(rocm10), [])   # no cache yet
        self.cache(CMAKE_HIP_COMPILER="/home/u/rocm_sdk/lib/llvm/bin/clang++")
        self.assertEqual(fresh(rocm10), ["--fresh"])
        self.assertEqual(A.S.cmake_fresh(build, ["cmake", "-DSTRATA_ENABLE_HIP=ON"]), [])   # no compiler given
        self.cache(CMAKE_HIP_COMPILER=rocm10)
        self.assertEqual(fresh(rocm10), [])
        self.assertEqual(fresh("/opt/rocm/core-10.0//llvm/bin/./clang++"), [])   # the same path written otherwise
        self.assertEqual(fresh("/opt/rocm/llvm/bin/clang++"), ["--fresh"])   # (a link: compared as written)
        self.cache(CMAKE_CUDA_COMPILER="/usr/local/cuda-13.0/bin/nvcc", CMAKE_CUDA_HOST_COMPILER="/usr/bin/g++-14")
        self.assertEqual(A.S.cmake_fresh(build, ["-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.0/bin/nvcc",
                                                 "-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13"]), ["--fresh"])

    def build(self, nvcc_arg=None):
        gpus = [{"arch": "120", "name": "RTX 5090"}]
        with mock.patch.object(A, "ROOT", self.root), mock.patch.object(A.S, "run") as run:
            A.build_engine(None, gpus, nvcc_arg)
        return [[str(c) for c in call.args[0]] for call in run.call_args_list]

    def test_another_nvcc_configures_build_from_scratch(self):
        (self.root / "build" / "build.ninja").touch()
        nvcc = self.root / "cuda-12.9" / "bin" / "nvcc"
        nvcc.parent.mkdir(parents=True)
        nvcc.touch()
        self.cache(CMAKE_CUDA_COMPILER="/usr/local/cuda-13.0/bin/nvcc", CMAKE_CUDA_ARCHITECTURES="120a")
        conf, build = self.build(str(nvcc))
        self.assertIn("--fresh", conf)
        for want in ("-DSTRATA_ENABLE_CUDA=ON", f"-DCMAKE_CUDA_COMPILER={nvcc}", "-DCMAKE_CUDA_ARCHITECTURES=120a"):
            self.assertIn(want, conf)
        self.assertIn("--build", build)
        # the toolkit build/ has (by --nvcc, or none given): only the build
        self.cache(CMAKE_CUDA_COMPILER=str(nvcc), CMAKE_CUDA_ARCHITECTURES="120a")
        self.assertEqual(len(self.build(str(nvcc))), 1)
        self.cache(CMAKE_CUDA_COMPILER="/usr/local/cuda-13.0/bin/nvcc", CMAKE_CUDA_ARCHITECTURES="120a")
        self.assertEqual(len(self.build()), 1)

    def test_a_kept_config_takes_the_engines_lib_dirs(self):
        cfg = self.root / "abyss-dsv4-r9700.json"
        # (an exe under the test's folder: a relative "build-hip/strata" became build-hip/abyss - migrate_config_exe -
        # when the tests ran from a checkout with a HIP build in it, and the comparison below failed)
        exe = str(self.root / "build-hip" / "strata")
        mine = {"exe": exe, "backend": "hip", "lib_dirs": ["/home/u/rocm_sdk/lib"], "port": 8082,
                "env": {"GPU_MAX_HW_QUEUES": "2", "STRATA_GLM_RAM_GB": "80"}}
        cfg.write_text(json.dumps(mine), encoding="utf-8")
        extra = {"exe": exe, "backend": "hip", "lib_dirs": ["/opt/rocm/core-10.0/lib"], "env": {}}
        with mock.patch.object(A, "ROOT", self.root):
            A.write_config("dsv4-r9700", self.root / "pack", 65536, 8080, False, None, extra)
            got = json.loads(cfg.read_text(encoding="utf-8"))
            self.assertEqual(got, dict(mine, lib_dirs=["/opt/rocm/core-10.0/lib"]))   # the rest is the user's
            # (an engine stamp without lib_dirs: what the config has stays)
            A.write_config("dsv4-r9700", self.root / "pack", 65536, 8080, False, None, dict(extra, lib_dirs=[]))
            self.assertEqual(json.loads(cfg.read_text(encoding="utf-8"))["lib_dirs"], ["/opt/rocm/core-10.0/lib"])


    def test_rewrite_config_keeps_the_server_settings(self):
        # (Maya #1089) the model's part is written again; port, API key, host and the other server keys stay
        cfg = self.root / "abyss-dsv41-132g.json"
        mine = {"exe": "old/strata", "args": ["--glm-pack", "old"], "port": 9001, "host": "0.0.0.0", "api_key": "sk-x",
                "allow_shutdown": False, "mcp_servers": {"fs": {"command": "mcp-fs"}}, "thinking_budget": 4096,
                "env": {"STRATA_GLM_RAM_GB": "80"}}
        cfg.write_text(json.dumps(mine), encoding="utf-8")
        m = A.MODELS["v41"]
        with mock.patch.object(A, "ROOT", self.root):
            _, run = A.write_config("dsv41-132g", self.root / "pack", 65536, None, True, None, {"env": dict(m["env"])}, m)
            got = json.loads(cfg.read_text(encoding="utf-8"))
            for k in ("port", "host", "api_key", "allow_shutdown", "mcp_servers", "thinking_budget"):
                self.assertEqual(got[k], mine[k], k)
            self.assertEqual(got["args"][:2], ["--glm-pack", str(self.root / "pack")])   # the model's part: new
            self.assertNotIn("STRATA_GLM_RAM_GB", got["env"])
            self.assertIn('"--port" "9001"', run.read_text(encoding="utf-8"))
            # a port given on the command line wins; a new config without one: 8082
            A.write_config("dsv41-132g", self.root / "pack", 65536, 8090, True, None, None, m)
            got = json.loads(cfg.read_text(encoding="utf-8"))
            self.assertEqual((got["port"], got["api_key"]), (8090, "sk-x"))
            cfg.unlink()
            A.write_config("dsv41-132g", self.root / "pack", 65536, None, True, None, None, m)
            got = json.loads(cfg.read_text(encoding="utf-8"))
            self.assertEqual(got["port"], 8082)
            self.assertNotIn("api_key", got)

    def test_v41_config_has_its_name_and_settings(self):
        m = A.MODELS["v41"]
        extra = {"env": dict(m["env"], GPU_MAX_HW_QUEUES="2")}
        with mock.patch.object(A, "ROOT", self.root):
            cfg, run = A.write_config("dsv41-132g", self.root / "pack", 65536, 8082, False, None, extra, m)
            got = json.loads(cfg.read_text(encoding="utf-8"))
        self.assertEqual(got["model_name"], "deepseek-v4.1-flash-1017")
        self.assertEqual(got["env"]["STRATA_GLM_TAIL_SKIP"], "4")
        self.assertEqual(got["env"]["GPU_MAX_HW_QUEUES"], "2")
        self.assertIn("DeepSeek V4.1 Flash 1017", run.read_text(encoding="utf-8"))
        self.assertEqual(m["quants"], ("132G", "139G"))

    def test_root_level_repo_files_by_prefix(self):
        items = [{"type": "file", "path": p, "size": 1, "lfs": {"oid": "x"}} for p in (
            "Ornith-1.5-122B-IQ3_XXS-B-00002-of-00002.gguf", "Ornith-1.5-122B-IQ3_XXS-B-00001-of-00002.gguf",
            "imatrix-ornith122b.gguf", "README.md")]
        m = A.MODELS["ornith"]

        class R:
            def read(self):
                return json.dumps(items).encode()
        with mock.patch.object(A.urllib.request, "urlopen", return_value=R()):
            got = A.quant_files(m["quant"], m["repo"], m["folder"], m["prefix_file"])
        self.assertEqual([g[0] for g in got], ["Ornith-1.5-122B-IQ3_XXS-B-00001-of-00002.gguf",
                                               "Ornith-1.5-122B-IQ3_XXS-B-00002-of-00002.gguf"])
        with mock.patch.object(A, "ROOT", self.root):
            cfg, _ = A.write_config("ornith-iq3_xxs-b", self.root / "pack", 65536, 8082, False, None, None, m)
        self.assertEqual(json.loads(cfg.read_text(encoding="utf-8"))["sampling"]["top_k"], 20)



class BonsaiAllInVram(unittest.TestCase):
    """--model bonsai27b (prism-ml's Ternary Bonsai 2.5 27B): its own VRAM table, the PTQ1_0 file by its prefix."""
    KEY = "bonsai27b"

    def test_the_context_a_gpu_holds(self):
        f = A.dense_context
        self.assertEqual(f(self.KEY, 7.6, 65536), 8192)
        self.assertEqual(f(self.KEY, 11.6, 65536), 65536)
        self.assertEqual(f(self.KEY, 15.6, 131072), 131072)
        self.assertIsNone(f(self.KEY, 5.9, 8192))
        self.assertEqual(f(self.KEY, 11.6, 65536, "Q2_0"), 32768)   # (+1.44 GB for the Q2_0 file)

    def test_the_file_names(self):
        m = A.MODELS[self.KEY]
        self.assertTrue("Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf".startswith(m["prefix_tmpl"].format(q="PTQ1_0")))
        self.assertTrue("Ternary-Bonsai-2.5-27B-Q2_0.gguf".startswith(m["prefix_tmpl"].format(q="Q2_0")))
        self.assertFalse("Ternary-Bonsai-2.5-27B-Q2_0.gguf".startswith(m["prefix_tmpl"].format(q="PTQ1_0")))


class LoyalAllInVram(unittest.TestCase):
    """--model loyal6gb (LoyalAI's Loyal 6GB): the file pinned by commit, size and SHA-256; its VRAM table; the TQ1_0 file
    rewritten as PTQ1_0 beside it before the pack; Qwen3.8-27B's NextN block borrowed (the file has none)."""
    KEY = "loyal6gb"

    def test_the_file(self):
        m = A.MODELS[self.KEY]
        self.assertEqual(m["repo"], "LoyalAI/loyal-6gb")
        self.assertEqual(A.REVISIONS[m["repo"]], "0508997ee518ecf7372cddf59200c83a694ab27f")
        self.assertEqual(m["files_by_quant"]["TQ1_0"], (("loyal-6gb.gguf", 6163839520,
                                                          "fd6c4ab8bad7bd626b70c14fe139818b2501c54ced96130672afc01aed8ec079"),))
        self.assertIn("/0508997ee518ecf7372cddf59200c83a694ab27f/", A.hf_file(m["repo"], "loyal-6gb.gguf"))
        self.assertTrue(m["tq1_repack"] and m["text_only"])
        self.assertTrue("loyal-6gb.gguf".startswith(m["prefix_tmpl"].format(q="TQ1_0")))

    def test_the_repacked_name(self):
        self.assertEqual(A.tq1_repack_name(Path("/m/loyal-6gb.gguf")), Path("/m/loyal-6gb-PTQ1_0.gguf"))

    def test_the_borrowed_draft_block(self):
        repo, path, size, sha = A.MODELS[self.KEY]["mtp_borrow"]
        self.assertEqual((repo, path, size), ("unsloth/Qwen3.8-27B-GGUF", "MTP/mtp-Qwen3.8-27B-Q4_0.gguf", 1369590656))
        self.assertEqual(len(sha), 64)

    def test_the_context_a_gpu_holds(self):
        f = A.dense_context
        self.assertEqual(f(self.KEY, 7.6, 65536), 8192)
        self.assertEqual(f(self.KEY, 15.6, 131072), 131072)
        self.assertIsNone(f(self.KEY, 5.9, 8192))

    def test_the_repack_step_runs_once(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "loyal-6gb.gguf"
            src.write_bytes(b"x")
            ran = []
            with mock.patch.object(A.S, "run", side_effect=lambda cmd, **k: (ran.append(cmd), A.tq1_repack_name(src).write_bytes(b"y"))), \
                    mock.patch.object(A.S, "say"), mock.patch.object(A.S, "ok"):
                self.assertEqual(A.tq1_repack_step(src), A.tq1_repack_name(src))
                self.assertEqual(A.tq1_repack_step(src), A.tq1_repack_name(src))
            self.assertEqual(len(ran), 1)
            self.assertIn("tq1_repack.py", str(ran[0][1]))


class LoyalChips(unittest.TestCase):
    """--model loyal6gb-chips (Kujirachan's Loyal 6GB CHiPS-Abliterated): both files pinned by commit, size and SHA-256,
    set up as loyal6gb (rewritten as PTQ1_0, Qwen3.8-27B's NextN block borrowed, its VRAM table)."""
    KEY = "loyal6gb-chips"

    def test_the_files(self):
        m = A.MODELS[self.KEY]
        self.assertEqual(A.REVISIONS[m["repo"]], "69fc5ea82026bcd211b42d9d2c97cc979a1b9c2c")
        self.assertEqual(m["quants"], ("TQ1_0", "Q8_0-edits"))
        self.assertEqual([f[:2] for q in m["quants"] for f in m["files_by_quant"][q]],
                         [("loyal-6gb-CHiPS-Abliterated.gguf", 6163839520),
                          ("loyal-6gb-CHiPS-Abliterated-Q8_0-edits.gguf", 6373677600)])
        for q in m["quants"]:
            self.assertTrue(m["files_by_quant"][q][0][0].startswith(m["prefix_tmpl"].format(q=q)))
        self.assertIn("/69fc5ea82026bcd211b42d9d2c97cc979a1b9c2c/", A.hf_file(m["repo"], "loyal-6gb-CHiPS-Abliterated.gguf"))

    def test_set_up_as_loyal6gb(self):
        m, base = A.MODELS[self.KEY], A.MODELS["loyal6gb"]
        for k in ("tq1_repack", "mtp_borrow", "text_only", "vram_ctx", "ffn_gb", "sampling", "gpu_min", "ram_min"):
            self.assertEqual(m[k], base[k], k)
        self.assertEqual(A.dense_context(self.KEY, 7.6, 65536), 8192)

    def test_the_borrowed_block_is_linked_from_another_model(self):
        repo, path, _, _ = A.MODELS[self.KEY]["mtp_borrow"]
        with tempfile.TemporaryDirectory() as d:
            models = Path(d) / "models"
            old = models / "LoyalAI" / "loyal-6gb" / "TQ1_0" / path
            old.parent.mkdir(parents=True)
            old.write_bytes(b"abc")
            sha = hashlib.sha256(b"abc").hexdigest()
            st = old.stat()
            old.with_name(old.name + ".sha256").write_text(f"{sha} {st.st_size} {int(st.st_mtime)}")
            mdir = models / "Kujirachan" / "Loyal-6GB-CHiPS-Abliterated-GGUF" / "Q8_0-edits"
            a = mock.Mock(download_model=False, yes=True)
            with mock.patch.object(A.S, "download") as dl, mock.patch.object(A.S, "say"), mock.patch.object(A.S, "ok"):
                got = A.side_file(a, repo, path, mdir, "block", (path, 3, sha))
            dl.assert_not_called()
            self.assertTrue(os.path.samefile(got, old))


class DenseAllInVram(unittest.TestCase):
    """--model qwen38-27b (Qwen3.8-27B, the whole file in one GPU's VRAM): the context a GPU holds, a stop on a GPU too
    small (before any download or build), one GPU only, unsloth's file picked by its prefix."""
    KEY = "qwen38-27b"

    def check(self, vram, context=65536, gpus=1, backend="cuda", shared=False, ram=96.0):
        a = Namespace(context=context)
        said = []
        cards = [{"index": i, "name": "GPU", "vram_gb": vram} for i in range(gpus)]
        with mock.patch.object(A.S, "say", side_effect=lambda *x: said.append(" ".join(map(str, x)))):
            try:
                got = A.dense_gpu_check(a, self.KEY, cards, backend, shared, ram)
            except SystemExit:
                got = "stopped"
        return got, "\n".join(said)

    def test_the_context_a_gpu_holds(self):
        f = A.dense_context
        self.assertIsNone(f(self.KEY, 15.92, 8192))
        self.assertIsNone(f(self.KEY, 19.99, 8192))   # (8K ran with 19.1 GB free: no room for the desktop)
        self.assertEqual(f(self.KEY, 23.99, 65536), 32768)
        self.assertEqual(f(self.KEY, 23.99, 16384), 16384)
        self.assertEqual(f(self.KEY, 31.84, 65536), 65536)
        self.assertEqual(f(self.KEY, 31.84, 131072), 131072)
        self.assertEqual(f(self.KEY, 31.84, 262144), 131072)
        self.assertEqual(f(self.KEY, 47.99, 262144), 262144)
        self.assertEqual(f(self.KEY, 95.0, 1 << 20), 262144)   # (longer than measured: the longest)

    def test_the_context_a_smaller_gpu_holds_with_the_ffn_in_ram(self):
        f = A.dense_split_context
        self.assertIsNone(f(self.KEY, 7.99, 8192))
        self.assertEqual(f(self.KEY, 11.99, 65536), 8192)
        self.assertEqual(f(self.KEY, 15.92, 65536), 32768)
        self.assertEqual(f(self.KEY, 23.99, 65536), 65536)

    def test_a_small_gpu_stops_with_the_reason(self):
        got, said = self.check(5.99)
        self.assertEqual(got, "stopped")
        self.assertIn("needs a GPU with 8 GB or more", said)
        self.assertIn("--model qwen38", said)

    def test_an_8_gb_gpu_gets_8k_with_the_head_partly_on_the_cpu(self):
        got, said = self.check(7.99)
        self.assertEqual(got, 8192)
        self.assertIn("part of the FFN in RAM", said)

    def test_a_12_16_gb_gpu_runs_with_the_ffn_partly_in_ram(self):
        got, said = self.check(11.99)
        self.assertEqual(got, 8192)
        self.assertIn("part of the FFN in RAM", said)
        got, said = self.check(15.92, context=32768)
        self.assertEqual(got, 32768)
        got, said = self.check(15.92, ram=16.0)
        self.assertEqual(got, "stopped")
        self.assertIn("needs 32 GB of RAM", said)

    def test_a_24_gb_gpu_gets_32k_all_in_vram_or_64k_with_the_ffn_in_ram(self):
        got, said = self.check(23.99, context=32768)
        self.assertEqual(got, 32768)
        self.assertIn("the whole file in VRAM", said)
        got, said = self.check(23.99)   # (64K: all in VRAM needs ~26 GB, so the FFN partly in RAM)
        self.assertEqual(got, 65536)
        self.assertIn("part of the FFN in RAM", said)
        self.assertEqual(self.check(31.84), (65536, self.check(31.84)[1]))

    def test_one_gpu_only(self):
        self.assertEqual(self.check(23.99, gpus=2)[0], "stopped")

    def test_shared_memory_and_amd_go_on_with_a_note(self):
        got, said = self.check(0.0, shared=True)
        self.assertEqual(got, 65536)
        self.assertIn("untested", said)
        got, said = self.check(31.84, backend="hip")
        self.assertEqual(got, 65536)
        self.assertIn("on AMD it is untested", said)

    def test_the_file_and_the_config(self):
        m = A.MODELS[self.KEY]
        self.assertEqual((m["repo"], m["quant"]), ("unsloth/Qwen3.8-27B-GGUF", "UD-Q4_K_XL"))
        items = [{"type": "file", "path": p, "size": 1, "lfs": {"oid": "x"}} for p in (
            "Qwen3.8-27B-UD-Q4_K_XL.gguf", "Qwen3.8-27B-UD-Q4_K_M.gguf", "Qwen3.8-27B-Q4_0.gguf", "mmproj-F16.gguf",
            "imatrix_unsloth.gguf", "README.md")]

        class R:
            def read(self):
                return json.dumps(items).encode()
        with mock.patch.object(A.urllib.request, "urlopen", return_value=R()):
            got = A.quant_files(m["quant"], m["repo"], m["folder"], m["prefix_tmpl"].format(q=m["quant"]))
        self.assertEqual([g[0] for g in got], ["Qwen3.8-27B-UD-Q4_K_XL.gguf"])
        with tempfile.TemporaryDirectory() as d, mock.patch.object(A, "ROOT", Path(d)):
            cfg, run = A.write_config("qwen38-27b-q4_k_xl", Path(d) / "pack", 32768, 8082, False, None, None, m)
            got = json.loads(cfg.read_text(encoding="utf-8"))
            self.assertIn("Qwen3.8-27B", run.read_text(encoding="utf-8"))
        self.assertEqual(got["model_name"], "qwen3.8-27b")
        self.assertEqual(got["args"][got["args"].index("--max-context") + 1], "32768")
        self.assertEqual(got["sampling"]["top_k"], 20)
        self.assertNotIn("env", got)   # (no RAM tier: nothing of it is in RAM)


class DenseOtherFiles(unittest.TestCase):
    """--model qwen38-27b --quant <any file of unsloth's repo>: the VRAM a context needs moves with the file's size, the
    PC-size proposal names the file a GPU holds (the default stays UD-Q4_K_XL), a file without the NextN block gets
    unsloth's separate one (size + SHA-256 checked), an unknown name stops."""
    KEY = "qwen38-27b"

    def test_every_file_of_the_repo_is_offered(self):
        m = A.MODELS[self.KEY]
        self.assertEqual(m["quant"], "UD-Q4_K_XL")
        for q in ("UD-IQ1_S", "UD-IQ2_XXS", "UD-IQ3_XXS", "UD-Q6_K", "Q4_0", "Q4_1", "Q8_0", "UD-Q8_K_XL", "BF16"):
            self.assertIn(q, m["quants"])
        no_nextn = sorted(q for q, (_, nx) in m["quant_gb"].items() if not nx)
        self.assertEqual(no_nextn, ["UD-IQ1_M", "UD-IQ1_S", "UD-IQ2_S", "UD-IQ2_XS", "UD-IQ2_XXS"])

    def test_the_vram_moves_with_the_file(self):
        self.assertAlmostEqual(A.dense_need(self.KEY, 32768, "UD-Q4_K_XL"), 23.5)
        self.assertAlmostEqual(A.dense_need(self.KEY, 32768, "UD-Q6_K"), 23.5 + 21.98 - 17.66)
        self.assertEqual(A.dense_context(self.KEY, 31.84, 65536, "UD-Q6_K"), 65536)
        self.assertEqual(A.dense_context(self.KEY, 31.84, 65536, "Q8_0"), None)   # (29 GB + caches: not all in VRAM)
        self.assertEqual(A.dense_context(self.KEY, 11.99, 8192, "UD-IQ2_XXS"), 8192)

    def test_the_pc_size_proposal(self):
        self.assertEqual(A.dense_pick(self.KEY, 31.84), "UD-Q6_K")
        self.assertEqual(A.dense_pick(self.KEY, 23.99), "UD-Q4_K_XL")
        self.assertEqual(A.dense_pick(self.KEY, 15.92), "UD-IQ3_XXS")
        self.assertEqual(A.dense_pick(self.KEY, 11.99), "UD-IQ2_XXS")
        self.assertIsNone(A.dense_pick(self.KEY, 7.99))
        a = Namespace(quant=None, yes=True, name=None)
        with mock.patch.object(A.S, "ram_gb", return_value=96.0), mock.patch.object(A.S, "say"):
            got = A.choose_quant(a, self.KEY, [{"index": 0, "name": "GPU", "vram_gb": 31.84}])
        self.assertEqual(got, "UD-Q4_K_XL")   # (--yes: the default stays)
        with self.assertRaises(SystemExit), mock.patch.object(A.S, "say"):
            A.choose_quant(Namespace(quant="Q3_K_M", yes=True, name=None), self.KEY, [])

    def test_an_8_gb_gpu_and_a_large_file(self):
        a = Namespace(context=8192)
        cards = [{"index": 0, "name": "GPU", "vram_gb": 7.99}]
        with mock.patch.object(A.S, "say"):
            self.assertEqual(A.dense_gpu_check(a, self.KEY, cards, "cuda", False, 96.0, quant="UD-IQ2_XXS"), 8192)
            with self.assertRaises(SystemExit):
                A.dense_gpu_check(a, self.KEY, cards, "cuda", False, 96.0, quant="Q8_0")

    def test_the_side_files_are_size_and_sha_checked(self):
        body = b"x" * 100
        sha = hashlib.sha256(body).hexdigest()
        items = [{"type": "file", "path": "MTP/mtp-Qwen3.8-27B-Q4_0.gguf", "size": 100, "lfs": {"oid": sha}}]

        class R:
            def read(self):
                return json.dumps(items).encode()
        a = Namespace(download_model=True, yes=True)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(A.urllib.request, "urlopen", return_value=R()), \
                mock.patch.object(A.S, "say"), mock.patch.object(A.S, "ok"):
            def good(url, dst, what=None):
                Path(dst).write_bytes(body)
            with mock.patch.object(A.S, "download", side_effect=good) as dl:
                got = A.side_file(a, "unsloth/Qwen3.8-27B-GGUF", A.DENSE27_MTP, Path(d), "block")
                self.assertEqual(got, Path(d) / "MTP" / "mtp-Qwen3.8-27B-Q4_0.gguf")
                self.assertIn("MTP/mtp-Qwen3.8-27B-Q4_0.gguf", dl.call_args[0][0])
            got.unlink()
            for f in Path(d, "MTP").glob("*.sha256"):
                f.unlink()

            def bad(url, dst, what=None):   # (a proxy's other bytes: right size, wrong content)
                Path(dst).write_bytes(b"y" * 100)
            with mock.patch.object(A.S, "download", side_effect=bad), self.assertRaises(SystemExit):
                A.side_file(a, "unsloth/Qwen3.8-27B-GGUF", A.DENSE27_MTP, Path(d), "block")


class OrcaQwen27(unittest.TestCase):
    """--model orcacyber-nano / orcasaq2-cyber-unc (orcarouter's Qwen3.8-27B derivatives): pinned files with sizes and
    SHA-256, Qwen3.8-27B's VRAM tables, their own NextN block (no MTP/ side file); OrcaCyber-Nano with its own drafter
    and image encoder, OrcaSAQ-2 text only and without a drafter."""

    def test_the_files_are_pinned(self):
        for key, quants in (("orcacyber-nano", ("Mix-13G", "Mix-15.7G")), ("orcasaq2-cyber-unc", ("SAQ2",))):
            m = A.MODELS[key]
            self.assertTrue(m["repo"].startswith("orcarouter/"))
            self.assertEqual(A.REVISIONS[m["repo"]], m["revision"])
            self.assertEqual(len(m["revision"]), 40)
            self.assertEqual(m["quants"], quants)
            self.assertEqual(m["quant"], quants[0])
            for q in quants:
                (path, size, sha), = m["files_by_quant"][q]
                self.assertNotIn("/", path)
                self.assertTrue(path.endswith(".gguf") and size > 12e9 and len(sha) == 64)
            self.assertIs(m["vram_ctx"], A.DENSE27_VRAM)
            self.assertNotIn("quant_gb", m)   # (no MTP/ side file: each file has its NextN block; the table unshifted)
            self.assertAlmostEqual(A.dense_need(key, 32768, quants[-1]), A.dense_need("qwen38-27b", 32768))
            self.assertEqual(m["sampling"], A.MODELS["qwen38-27b"]["sampling"])
        self.assertEqual(A.hf_file(A.ORCANANO_REPO, "x.gguf"),
                         f"https://huggingface.co/{A.ORCANANO_REPO}/resolve/{A.ORCANANO_REV}/x.gguf")

    def test_nano_has_its_own_drafter_and_image_encoder(self):
        m = A.MODELS["orcacyber-nano"]
        self.assertIs(m["dflash27"], A.ORCANANO_DFLASH)
        self.assertEqual(m["dflash27"]["file"][0], "OrcaCyber-Nano-1.0-AI-Defense-DFlash2-Q8_0.gguf")
        self.assertEqual((m["dflash27"]["repo"], m["dflash27"]["rev"]), (m["repo"], m["revision"]))
        self.assertEqual(m["mmproj"][0], "mmproj-OrcaCyber-Nano-1.0-AI-Defense-F16.gguf")
        self.assertFalse(m.get("text_only"))

    def test_the_uncensored_one_is_text_only_without_a_drafter(self):
        m = A.MODELS["orcasaq2-cyber-unc"]
        self.assertIsNone(m["dflash27"])
        self.assertTrue(m["text_only"])
        self.assertNotIn("mmproj", m)

    def test_nanos_drafter_is_downloaded_at_the_pin_and_named(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            src = d / "src" / "nano-drafter.gguf"
            src.parent.mkdir()
            src.write_bytes(b"GGUF dflash" * 100)
            drafter = {**A.ORCANANO_DFLASH, "file": ("nano-drafter.gguf", src.stat().st_size,
                                                     hashlib.sha256(src.read_bytes()).hexdigest())}
            cfg = d / "abyss-orcacyber-nano-mix-13g.json"
            cfg.write_text(json.dumps({"exe": "abyss", "env": {}}), encoding="utf-8")
            urls = []

            def fetch(url, dst, what=None):
                urls.append(url)
                Path(dst).parent.mkdir(parents=True, exist_ok=True)
                Path(dst).write_bytes(src.read_bytes())
            a = Namespace(dflash=False, no_dflash=False, yes=True)
            with mock.patch.object(A.S, "download", side_effect=fetch), mock.patch.object(A.S, "say"), \
                    mock.patch.object(A.S, "ok"):
                A.dflash27_step(a, d / "data", cfg, [{"index": 0, "vram_gb": 32.0}], True, drafter)
            env = json.loads(cfg.read_text(encoding="utf-8"))["env"]
            self.assertEqual(env["STRATA_Q35_DFLASH"],
                             str(d / "data" / "models" / A.ORCANANO_REPO / "nano-drafter.gguf"))
            self.assertIn(f"/{A.ORCANANO_REPO}/resolve/{A.ORCANANO_REV}/nano-drafter.gguf", urls[0])

    def test_nanos_image_encoder_is_pinned_and_a_mirror_copy_is_linked(self):
        body = b"m" * 100
        known = ("mmproj-x.gguf", 100, hashlib.sha256(body).hexdigest())
        a = Namespace(download_model=True, yes=True)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(A.S, "say"), mock.patch.object(A.S, "ok"):
            mdir = Path(d) / A.ORCANANO_REPO / "Mix-13G"
            mdir.mkdir(parents=True)
            (mdir.parent / "mmproj-x.gguf").write_bytes(body)   # (a plain mirror of the repo above the quant folder)
            with mock.patch.object(A.S, "download") as dl, \
                    mock.patch.object(A, "quant_files", side_effect=AssertionError("no file list for a pinned file")):
                got = A.side_file(a, A.ORCANANO_REPO, known[0], mdir, "encoder", known)
            dl.assert_not_called()
            self.assertEqual(got, mdir / "mmproj-x.gguf")
            self.assertEqual(got.read_bytes(), body)
            got.unlink()
            (mdir.parent / "mmproj-x.gguf").unlink()

            def fetch(url, dst, what=None):
                Path(dst).write_bytes(body)
            with mock.patch.object(A.S, "download", side_effect=fetch) as dl:
                A.side_file(a, A.ORCANANO_REPO, known[0], mdir, "encoder", known)
            self.assertIn(f"/{A.ORCANANO_REPO}/resolve/{A.ORCANANO_REV}/mmproj-x.gguf", dl.call_args[0][0])


class Qwen35NineBQsa(unittest.TestCase):
    """--model qwen35-9b-qsa (zephel01's Qwen3.5-9B QSA, the whole file in one GPU): zephel01's repo, Q4_K_M by default,
    each file with its NextN block (no MTP/ side file), the measured 11 GB for every context up to 128K, a stop under it
    (before any download or build), text only."""
    KEY = "qwen35-9b-qsa"

    def check(self, vram, context=65536, quant=None):
        a = Namespace(context=context)
        said = []
        cards = [{"index": 0, "name": "GPU", "vram_gb": vram}]
        with mock.patch.object(A.S, "say", side_effect=lambda *x: said.append(" ".join(map(str, x)))):
            try:
                got = A.dense_gpu_check(a, self.KEY, cards, "cuda", False, 32.0, quant=quant)
            except SystemExit:
                got = "stopped"
        return got, "\n".join(said)

    def test_the_entry(self):
        m = A.MODELS[self.KEY]
        self.assertEqual((m["repo"], m["quant"], m["quants"]), ("zephel01/Qwen3.5-9B-QSA-GGUF", "Q4_K_M", ("Q4_K_M", "Q8_0")))
        self.assertTrue(all(nx for _, nx in m["quant_gb"].values()))   # (no separate NextN block to fetch)
        self.assertNotIn("ffn_gb", m)                                  # (not measured with the FFN in RAM by design)
        self.assertEqual(m["env"], {})                                 # (the engine reads the QSA layers from the file)

    def test_the_context_a_gpu_holds(self):
        f = A.dense_context
        self.assertEqual(f(self.KEY, 11.99, 131072), 131072)          # (a 12 GB card: 128K, measured with an 11 GB cap)
        self.assertEqual(f(self.KEY, 10.75, 65536), 65536)            # (an 11 GB card)
        self.assertIsNone(f(self.KEY, 9.99, 8192))                    # (10 GB: not measured)
        self.assertEqual(f(self.KEY, 31.84, 262144), 131072)          # (longer than measured: 128K)
        self.assertAlmostEqual(A.dense_need(self.KEY, 32768, "Q8_0"), 11.0 + 9.86 - 5.85)
        self.assertEqual(f(self.KEY, 15.92, 131072, "Q8_0"), 131072)
        self.assertIsNone(f(self.KEY, 11.99, 8192, "Q8_0"))

    def test_the_setup_check(self):
        got, said = self.check(11.99)
        self.assertEqual(got, 65536)
        self.assertIn("the whole file in VRAM", said)
        got, said = self.check(11.99, context=131072)
        self.assertEqual(got, 131072)
        got, said = self.check(31.84, context=262144)
        self.assertEqual(got, 131072)
        got, said = self.check(7.99)
        self.assertEqual(got, "stopped")
        self.assertIn("needs a GPU with 11 GB or more", said)
        self.assertNotIn("FFN", said)
        self.assertEqual(self.check(11.99, quant="Q8_0")[0], "stopped")

    def test_the_pc_size_proposal(self):
        self.assertEqual(A.dense_pick(self.KEY, 31.84), "Q8_0")
        self.assertEqual(A.dense_pick(self.KEY, 11.99), "Q4_K_M")
        self.assertIsNone(A.dense_pick(self.KEY, 7.99))
        a = Namespace(quant=None, yes=True, name=None)
        with mock.patch.object(A.S, "ram_gb", return_value=32.0), mock.patch.object(A.S, "say"):
            got = A.choose_quant(a, self.KEY, [{"index": 0, "name": "GPU", "vram_gb": 31.84}])
        self.assertEqual(got, "Q4_K_M")   # (--yes: the default stays)

    def test_the_file_and_the_config(self):
        m = A.MODELS[self.KEY]
        items = [{"type": "file", "path": p, "size": 1, "lfs": {"oid": "x"}} for p in (
            "Qwen3.5-9B-QSA-Q4_K_M.gguf", "Qwen3.5-9B-QSA-Q8_0.gguf", "README.md", ".gitattributes")]

        class R:
            def read(self):
                return json.dumps(items).encode()
        for q in m["quants"]:
            with mock.patch.object(A.urllib.request, "urlopen", return_value=R()):
                got = A.quant_files(q, m["repo"], m["folder"], m["prefix_tmpl"].format(q=q))
            self.assertEqual([g[0] for g in got], [f"Qwen3.5-9B-QSA-{q}.gguf"])
        with tempfile.TemporaryDirectory() as d, mock.patch.object(A, "ROOT", Path(d)):
            cfg, run = A.write_config("qwen35-9b-qsa-q4_k_m", Path(d) / "pack", 131072, 8082, False, None, None, m)
            got = json.loads(cfg.read_text(encoding="utf-8"))
            self.assertIn("Qwen3.5-9B QSA", run.read_text(encoding="utf-8"))
        self.assertEqual(got["model_name"], "qwen3.5-9b-qsa")
        self.assertEqual(got["args"][got["args"].index("--max-context") + 1], "131072")
        self.assertNotIn("env", got)
        self.assertNotIn("vision", got)



class OrnithNineBQsa(Qwen35NineBQsa):
    """--model ornith-9b-qsa (zephel01's Ornith-1.5-9B QSA): every check of Qwen3.5-9B QSA again (same shapes, same VRAM
    table), with Ornith's repo, file names and model name"""
    KEY = "ornith-9b-qsa"

    def test_the_entry(self):
        m = A.MODELS[self.KEY]
        self.assertEqual((m["repo"], m["quant"], m["quants"]), ("zephel01/Ornith-1.5-9B-QSA-GGUF", "Q4_K_M", ("Q4_K_M", "Q8_0")))
        self.assertTrue(all(nx for _, nx in m["quant_gb"].values()))
        self.assertEqual(m["env"], {})
        self.assertEqual(m["vram_ctx"], A.MODELS["qwen35-9b-qsa"]["vram_ctx"])
        self.assertEqual(m["gpu_min"], A.MODELS["qwen35-9b-qsa"]["gpu_min"])
        self.assertEqual(m["sampling"], {"temperature": 0.6, "top_p": 0.95, "top_k": 20})

    def test_the_file_and_the_config(self):
        m = A.MODELS[self.KEY]
        items = [{"type": "file", "path": p, "size": 1, "lfs": {"oid": "x"}} for p in (
            "Ornith-1.5-9B-QSA-Q4_K_M.gguf", "Ornith-1.5-9B-QSA-Q8_0.gguf", "README.md", ".gitattributes")]

        class R:
            def read(self):
                return json.dumps(items).encode()
        for q in m["quants"]:
            with mock.patch.object(A.urllib.request, "urlopen", return_value=R()):
                got = A.quant_files(q, m["repo"], m["folder"], m["prefix_tmpl"].format(q=q))
            self.assertEqual([g[0] for g in got], [f"Ornith-1.5-9B-QSA-{q}.gguf"])
        with tempfile.TemporaryDirectory() as d, mock.patch.object(A, "ROOT", Path(d)):
            cfg, run = A.write_config("ornith-9b-qsa-q4_k_m", Path(d) / "pack", 131072, 8082, False, None, None, m)
            got = json.loads(cfg.read_text(encoding="utf-8"))
            self.assertIn("Ornith-1.5-9B QSA", run.read_text(encoding="utf-8"))
        self.assertEqual(got["model_name"], "ornith-1.5-9b-qsa")
        self.assertEqual(got["args"][got["args"].index("--max-context") + 1], "131072")
        self.assertNotIn("env", got)
        self.assertNotIn("vision", got)


class SensenovaLoopNineB(unittest.TestCase):
    """--model sensenova-loop-9b (guideboardlabs' SenseNova-Loop-9B GGUFs, the whole file in one GPU): its own VRAM table
    (the capped runs: 10 / 12 / 14 GB for 32K / 64K / 128K), four files, the GGUF's sampling, n-gram drafts, text only."""
    KEY = "sensenova-loop-9b"

    def check(self, vram, context=65536, quant=None):
        a = Namespace(context=context)
        said = []
        cards = [{"index": 0, "name": "GPU", "vram_gb": vram}]
        with mock.patch.object(A.S, "say", side_effect=lambda *x: said.append(" ".join(map(str, x)))):
            try:
                got = A.dense_gpu_check(a, self.KEY, cards, "cuda", False, 32.0, quant=quant)
            except SystemExit:
                got = "stopped"
        return got, "\n".join(said)

    def test_the_entry(self):
        m = A.MODELS[self.KEY]
        self.assertEqual((m["repo"], m["quant"], m["quants"]),
                         ("guideboardlabs/SenseNova-Loop-9B-GGUF", "Q4_K_M", ("Q3_K_M", "Q4_0", "Q4_K_M", "Q8_0")))
        self.assertTrue(all(nx for _, nx in m["quant_gb"].values()))   # (no draft block to fetch: none exists)
        self.assertEqual(m["env"], {})
        self.assertEqual(m["sampling"], {"temperature": 1.0, "top_p": 0.95})
        self.assertEqual(m["gpu_min"], 10)
        self.assertNotIn("ffn_gb", m)

    def test_the_context_a_gpu_holds(self):
        f = A.dense_context
        self.assertEqual(f(self.KEY, 9.6, 32768), 32768)              # (a 10 GB card: 32K, measured with a 10 GB cap)
        self.assertEqual(f(self.KEY, 11.99, 131072), 65536)           # (12 GB: 64K)
        self.assertEqual(f(self.KEY, 15.92, 131072), 131072)          # (16 GB: 128K)
        self.assertEqual(f(self.KEY, 31.84, 262144), 131072)          # (longer than measured: 128K)
        self.assertIsNone(f(self.KEY, 7.99, 8192))
        self.assertAlmostEqual(A.dense_need(self.KEY, 131072, "Q8_0"), 14.0 + 9.54 - 5.63)
        self.assertEqual(f(self.KEY, 11.99, 32768, "Q3_K_M"), 32768)

    def test_the_setup_check(self):
        self.assertEqual(self.check(11.99)[0], 65536)
        self.assertEqual(self.check(15.92, context=131072)[0], 131072)
        got, said = self.check(7.99)
        self.assertEqual(got, "stopped")
        self.assertIn("needs a GPU with 10 GB or more", said)

    def test_the_pc_size_proposal(self):
        self.assertEqual(A.dense_pick(self.KEY, 31.84), "Q8_0")
        self.assertEqual(A.dense_pick(self.KEY, 9.6), "Q4_K_M")

    def test_the_file_and_the_config(self):
        m = A.MODELS[self.KEY]
        sizes = {"Q3_K_M": 4642406752, "Q4_0": 5325947232, "Q4_K_M": 5628723552, "Q8_0": 9540092256}
        items = [{"type": "file", "path": f"SenseNova-Loop-9B-{q}.gguf", "size": n, "lfs": {"oid": q.lower()}}
                 for q, n in sizes.items()] + [{"type": "file", "path": p, "size": 1} for p in ("README.md", ".gitattributes")]

        class R:
            def read(self):
                return json.dumps(items).encode()
        for q in m["quants"]:
            with mock.patch.object(A.urllib.request, "urlopen", return_value=R()):
                got = A.quant_files(q, m["repo"], m["folder"], m["prefix_tmpl"].format(q=q))
            self.assertEqual(got, [(f"SenseNova-Loop-9B-{q}.gguf", sizes[q], q.lower())])
            self.assertAlmostEqual(m["quant_gb"][q][0], sizes[q] / 1e9, places=2)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(A, "ROOT", Path(d)):
            cfg, run = A.write_config("sensenova-loop-9b-q4_k_m", Path(d) / "pack", 65536, 8082, False, None, None, m)
            got = json.loads(cfg.read_text(encoding="utf-8"))
            self.assertIn("SenseNova-Loop-9B", run.read_text(encoding="utf-8"))
        self.assertEqual(got["model_name"], "sensenova-loop-9b")
        self.assertEqual(got["sampling"], {"temperature": 1.0, "top_p": 0.95})
        self.assertNotIn("env", got)
        self.assertNotIn("vision", got)


class MimoNineB(Qwen35NineBQsa):
    """--model mimo-9b (bartowski's MiMo-V2.6-Distill-Qwen-9B GGUFs): the checks of Qwen3.5-9B QSA (same shapes, same
    VRAM table) with bartowski's repo and file names, and Qwen3.5-9B's NextN block borrowed into MTP/ - or no draft
    block, without stopping, when its repo does not have it"""
    KEY = "mimo-9b"

    def test_the_entry(self):
        m = A.MODELS[self.KEY]
        self.assertEqual((m["repo"], m["quant"], m["quants"]),
                         ("bartowski/MiMo-V2.6-Distill-Qwen-9B-GGUF", "Q4_K_M", ("Q4_K_M", "Q8_0")))
        self.assertEqual(m["env"], {})
        self.assertEqual(m["vram_ctx"], A.MODELS["qwen35-9b-qsa"]["vram_ctx"])
        self.assertEqual(m["gpu_min"], 11)
        self.assertEqual(m["sampling"], {"temperature": 0.6, "top_p": 0.95, "top_k": 20})

    def test_the_context_a_gpu_holds(self):
        f = A.dense_context
        self.assertEqual(f(self.KEY, 11.99, 131072), 131072)
        self.assertIsNone(f(self.KEY, 9.99, 8192))
        self.assertAlmostEqual(A.dense_need(self.KEY, 32768, "Q8_0"), 11.0 + 9.55 - 5.84)
        self.assertEqual(f(self.KEY, 15.92, 131072, "Q8_0"), 131072)
        self.assertIsNone(f(self.KEY, 11.99, 8192, "Q8_0"))

    def test_the_file_and_the_config(self):
        m = A.MODELS[self.KEY]
        items = [{"type": "file", "path": p, "size": 1, "lfs": {"oid": "x"}} for p in (
            "MiMo-V2.6-Distill-Qwen-9B-Q4_K_M.gguf", "MiMo-V2.6-Distill-Qwen-9B-Q4_K_L.gguf",
            "MiMo-V2.6-Distill-Qwen-9B-Q8_0.gguf", "MiMo-V2.6-Distill-Qwen-9B-imatrix.gguf",
            "mmproj-MiMo-V2.6-Distill-Qwen-9B-f16.gguf", "README.md")]

        class R:
            def read(self):
                return json.dumps(items).encode()
        for q in m["quants"]:
            with mock.patch.object(A.urllib.request, "urlopen", return_value=R()):
                got = A.quant_files(q, m["repo"], m["folder"], m["prefix_tmpl"].format(q=q))
            self.assertEqual([g[0] for g in got], [f"MiMo-V2.6-Distill-Qwen-9B-{q}.gguf"])
        with tempfile.TemporaryDirectory() as d, mock.patch.object(A, "ROOT", Path(d)):
            cfg, run = A.write_config("mimo-9b-q4_k_m", Path(d) / "pack", 131072, 8082, False, None, None, m)
            got = json.loads(cfg.read_text(encoding="utf-8"))
            self.assertIn("MiMo-V2.6-Distill-Qwen-9B", run.read_text(encoding="utf-8"))
        self.assertEqual(got["model_name"], "mimo-v2.6-distill-qwen-9b")
        self.assertEqual(got["sampling"], {"temperature": 0.6, "top_p": 0.95, "top_k": 20})
        self.assertNotIn("env", got)

    def test_the_borrowed_draft_block(self):
        body = b"block"
        sha = hashlib.sha256(body).hexdigest()
        items = [{"type": "file", "path": A.MIMO9_MTP, "size": len(body), "lfs": {"oid": sha}}]

        class R:
            def read(self):
                return json.dumps(items).encode()
        a = Namespace(download_model=True, yes=True)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(A.S, "say"), mock.patch.object(A.S, "ok"), \
                mock.patch.object(A.urllib.request, "urlopen", return_value=R()), \
                mock.patch.object(A.S, "download", side_effect=lambda url, dst, name: Path(dst).write_bytes(body)) as dl:
            got = A.borrowed_mtp(a, A.MIMO9_MTP_REPO, A.MIMO9_MTP, Path(d), "MiMo")
            self.assertEqual(got, Path(d) / "MTP" / A.MIMO9_MTP)       # (where the engine takes it by itself)
            self.assertIn(A.MIMO9_MTP_REPO, dl.call_args[0][0])
            self.assertEqual(got.read_bytes(), body)

    def test_no_draft_block_does_not_stop(self):
        said = []
        a = Namespace(download_model=True, yes=True)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(A.S, "ok", side_effect=lambda *x: said.append(x[0])), \
                mock.patch.object(A.urllib.request, "urlopen", side_effect=urllib.error.HTTPError("u", 404, "nf", {}, None)):
            got = A.borrowed_mtp(a, A.MIMO9_MTP_REPO, A.MIMO9_MTP, Path(d), "MiMo")
        self.assertIsNone(got)
        self.assertIn("runs without it", said[-1])


class MimoNineBQsa(MimoNineB):
    """--model mimo-9b-qsa (zephel01's MiMo-V2.6-Distill-Qwen-9B QSA: bartowski's files with Qwen3.5-9B QSA's indexer): the
    checks of mimo-9b (the same VRAM table, the same borrowed draft block) with zephel01's repo and file names"""
    KEY = "mimo-9b-qsa"

    def test_the_entry(self):
        m = A.MODELS[self.KEY]
        self.assertEqual((m["repo"], m["quant"], m["quants"]),
                         ("zephel01/MiMo-V2.6-Distill-Qwen-9B-QSA-GGUF", "Q4_K_M", ("Q4_K_M", "Q8_0")))
        self.assertEqual(m["env"], {})                                 # (the engine reads the QSA layers from the file)
        self.assertEqual(m["vram_ctx"], {32768: 11.0, 131072: 12.0})   # (measured capped; 128K at 11 GB is FFN-in-RAM slow)
        self.assertEqual(m["gpu_min"], 11)
        self.assertEqual(m["sampling"], A.MODELS["mimo-9b"]["sampling"])

    def test_the_context_a_gpu_holds(self):
        f = A.dense_context
        self.assertEqual(f(self.KEY, 11.99, 131072), 131072)
        self.assertEqual(f(self.KEY, 10.9, 131072), 32768)           # an 11 GB card: 32K, not 128K
        self.assertIsNone(f(self.KEY, 9.99, 8192))
        self.assertAlmostEqual(A.dense_need(self.KEY, 32768, "Q8_0"), 11.0 + 9.62 - 5.91)
        self.assertEqual(f(self.KEY, 15.92, 131072, "Q8_0"), 131072)
        self.assertIsNone(f(self.KEY, 11.99, 8192, "Q8_0"))

    def test_the_file_and_the_config(self):
        m = A.MODELS[self.KEY]
        items = [{"type": "file", "path": p, "size": 1, "lfs": {"oid": "x"}} for p in (
            "MiMo-V2.6-Distill-Qwen-9B-QSA-Q4_K_M.gguf", "MiMo-V2.6-Distill-Qwen-9B-QSA-Q8_0.gguf", "README.md",
            "LICENSE", "LICENSE-Qwen3.5-9B")]

        class R:
            def read(self):
                return json.dumps(items).encode()
        for q in m["quants"]:
            with mock.patch.object(A.urllib.request, "urlopen", return_value=R()):
                got = A.quant_files(q, m["repo"], m["folder"], m["prefix_tmpl"].format(q=q))
            self.assertEqual([g[0] for g in got], [f"MiMo-V2.6-Distill-Qwen-9B-QSA-{q}.gguf"])
        with tempfile.TemporaryDirectory() as d, mock.patch.object(A, "ROOT", Path(d)):
            cfg, run = A.write_config("mimo-9b-qsa-q4_k_m", Path(d) / "pack", 131072, 8082, False, None, None, m)
            got = json.loads(cfg.read_text(encoding="utf-8"))
            self.assertIn("MiMo-V2.6-Distill-Qwen-9B QSA", run.read_text(encoding="utf-8"))
        self.assertEqual(got["model_name"], "mimo-v2.6-distill-qwen-9b-qsa")
        self.assertNotIn("env", got)


class TestVariants(unittest.TestCase):
    """--model qwen38 / glm / ornith: every quant the setup offers names a variant with a repo and a file prefix"""

    def test_variants_cover_the_quants(self):
        for name, m in A.MODELS.items():
            if "variants" not in m:
                continue
            if m["quants"] is not None:   # (v4: any folder of unsloth's repo, or one of zephel01's sizes)
                self.assertEqual(set(m["quants"]), set(m["variants"]), name)
                self.assertIn(m["quant"], m["variants"], name)
            for q, v in m["variants"].items():
                full = {**m, **v}
                # (another maker's file: pinned, every file with its SHA-256)
                self.assertTrue(full.get("repo", "").startswith("zephel01/") or v.get("revision") and v.get("files"), (name, q))
                self.assertTrue(full.get("prefix_file"), (name, q))
                self.assertGreater(full.get("gb", 0), 0, (name, q))


class LingAir(unittest.TestCase):
    """--model ling32air: bartowski's repo, a quant's folder of shards (Q4_K_M, the default) or a top-level file (the
    small ones) resolved the way main() asks quant_files; the config's sampling the model card's (1.0 / 0.95 / 20)."""

    def files(self, q, listing):
        m = A.MODELS["ling32air"]
        m = {**m, "prefix_file": m["prefix_tmpl"].format(q=q)}
        folder = (m.get("quant_folders") or {}).get(q, m.get("folder"))
        prefix = m["prefix_file"] if q not in m["quant_folders"] else m["prefix_file"].rstrip(".") + "-"
        seen = []

        class R:
            def read(self):
                return json.dumps([{"type": "file", "path": p, "size": 1, "lfs": {"oid": "x"}} for p in listing]).encode()

        def urlopen(req, timeout=0):
            seen.append(req.full_url)
            return R()
        with mock.patch.object(A.urllib.request, "urlopen", side_effect=urlopen):
            got = A.quant_files(q, m["repo"], folder, prefix)
        return [g[0] for g in got], seen[0]

    def test_the_default_shards(self):
        m = A.MODELS["ling32air"]
        self.assertEqual((m["repo"], m["quant"]), ("bartowski/Ling-3.2-air-GGUF", "Q4_K_M"))
        shards = ["Ling-3.2-air-Q4_K_M/Ling-3.2-air-Q4_K_M-0000%d-of-00003.gguf" % i for i in (1, 2, 3)]
        got, url = self.files("Q4_K_M", shards)
        self.assertEqual(got, shards)
        self.assertTrue(url.endswith("/tree/main/Ling-3.2-air-Q4_K_M"), url)

    def test_a_top_level_file(self):
        got, url = self.files("IQ2_XXS", ["Ling-3.2-air-IQ2_XXS.gguf", "Ling-3.2-air-IQ2_XS.gguf",
                                          "Ling-3.2-air-imatrix.gguf", "mmproj-Ling-3.2-air-f16.gguf"])
        self.assertEqual(got, ["Ling-3.2-air-IQ2_XXS.gguf"])

    def test_the_config(self):
        m = A.MODELS["ling32air"]
        with tempfile.TemporaryDirectory() as d, mock.patch.object(A, "ROOT", Path(d)):
            cfg, _ = A.write_config("ling32air-q4_k_m", Path(d) / "pack", 65536, 8082, False, None, None, m)
            got = json.loads(cfg.read_text(encoding="utf-8"))
        self.assertEqual(got["model_name"], "ling-3.2-air")
        self.assertEqual((got["sampling"]["temperature"], got["sampling"]["top_p"], got["sampling"]["top_k"]),
                         (1.0, 0.95, 20))


class MemT(unittest.TestCase):
    """--model memt-flash / memt-nano (MemTensor's MemT with its native memory, BETA): the entries, the Flash overlay's
    shards 2-4 linked to L97's under the overlay's name (a hard link where symlinks are not allowed), the downloads asked
    once and skipped when the base is already there, the config (16K, the Nano's generation_config), NVIDIA only."""

    def test_the_entries(self):
        f, n = A.MODELS["memt-flash"], A.MODELS["memt-nano"]
        self.assertEqual((f["repo"], f["quant"], f["base"]), ("zephel01/MemT-1.0-Flash-32G96G-GGUF", "32G96G", ("v4", "32G96G")))
        self.assertEqual(f["pack_args"], ["--compat-bf16", "--first-wins"])
        self.assertTrue("MemT-1.0-Flash-32G96G-00001-of-00004.gguf".startswith(f["prefix_file"]))
        base = {**A.MODELS["v4"], **A.MODELS["v4"]["variants"]["32G96G"]}
        self.assertEqual((base["folder"], base["prefix_file"]), ("L97", "DeepSeek-V4-Flash-0731-L97-"))
        self.assertEqual((n["repo"], n["quant"], n["pack_args"]), ("zephel01/MemT-1.0-Nano-Q4_K_M-GGUF", "Q4_K_M", []))
        self.assertTrue("MemT-1.0-Nano-Q4_K_M.gguf".startswith(n["prefix_tmpl"].format(q="Q4_K_M")))
        for m in (f, n):
            self.assertTrue(m["nvidia_only"])
            self.assertEqual(m["context"], 16384)

    def base_files(self, d: Path):
        base = d / "v4" / "32G96G"
        base.mkdir(parents=True)
        files = []
        for i in (1, 2, 3):
            name = f"DeepSeek-V4-Flash-0731-L97-0000{i}-of-00003.gguf"
            (base / name).write_bytes(b"L97-%d" % i)
            files.append(("L97/" + name, 5, ""))
        return base, files

    def test_the_overlay_links(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(A.S, "check_shards") as chk, \
                mock.patch.object(A.S, "ok"):
            base, files = self.base_files(Path(d))
            mdir = Path(d) / "memt" / "32G96G"
            mdir.mkdir(parents=True)
            (mdir / "MemT-1.0-Flash-32G96G-00001-of-00004.gguf").write_bytes(b"overlay")
            got = A.overlay_links(mdir, "MemT-1.0-Flash-32G96G-00001-of-00004.gguf", base, files)
            self.assertEqual([p.name for p in got], ["MemT-1.0-Flash-32G96G-0000%d-of-00004.gguf" % i for i in (1, 2, 3, 4)])
            for i in (2, 3, 4):
                self.assertTrue(got[i - 1].is_symlink())
                self.assertEqual(got[i - 1].read_bytes(), b"L97-%d" % (i - 1))
            chk.assert_called_with(got)
            # again: kept; a stale link (the base moved) is made again
            self.assertEqual(A.link_file(base / Path(files[0][0]).name, got[1]), "kept")
            got[2].unlink()
            got[2].symlink_to(Path(d) / "gone.gguf")
            A.overlay_links(mdir, got[0].name, base, files)
            self.assertEqual(got[2].read_bytes(), b"L97-2")
            # an overlay that is not shard 1 of (base + 1) stops
            with self.assertRaises(SystemExit), mock.patch.object(A.S, "say"):
                A.overlay_links(mdir, "MemT-1.0-Flash-32G96G-00001-of-00003.gguf", base, files)

    def test_a_hard_link_where_symlinks_are_not_allowed(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(Path, "symlink_to", side_effect=OSError("no privilege")):
            src = Path(d) / "a.gguf"
            src.write_bytes(b"x" * 10)
            self.assertEqual(A.link_file(src, Path(d) / "sub" / "b.gguf"), "hard link")
            self.assertTrue((Path(d) / "sub" / "b.gguf").samefile(src))
            with mock.patch.object(A.os, "link", side_effect=OSError("another disk")), mock.patch.object(A.S, "say"):
                self.assertEqual(A.link_file(src, Path(d) / "c.gguf"), "copy")
            self.assertEqual(A.link_file(src, Path(d) / "c.gguf"), "kept")

    def test_downloads_asked_once_and_the_base_kept(self):
        body = b"overlay shard"
        sha = hashlib.sha256(body).hexdigest()
        with tempfile.TemporaryDirectory() as d, mock.patch.object(A.S, "check_shards"), \
                mock.patch.object(A.S, "say"), mock.patch.object(A.S, "ok"):
            base, files = self.base_files(Path(d))
            mdir = Path(d) / "memt" / "32G96G"
            groups = [("zephel01/base", base, files),
                      ("zephel01/MemT-1.0-Flash-32G96G-GGUF", mdir,
                       [("MemT-1.0-Flash-32G96G-00001-of-00004.gguf", len(body), sha)])]
            got = []

            def dl(url, dst, name):
                got.append(url)
                if not Path(dst).exists():
                    Path(dst).parent.mkdir(parents=True, exist_ok=True)
                    Path(dst).write_bytes(body)
            a = Namespace(download_model=False, yes=False)
            with mock.patch.object(A.S, "download", side_effect=dl), \
                    mock.patch.object(A.S, "ask", return_value="y") as ask:
                A.fetch_files(a, Path(d), groups)
            self.assertEqual(ask.call_count, 1)   # (one question for the overlay; L97 is there)
            self.assertTrue(got[-1].endswith("/zephel01/MemT-1.0-Flash-32G96G-GGUF/resolve/main/"
                                             "MemT-1.0-Flash-32G96G-00001-of-00004.gguf"), got[-1])
            self.assertTrue((mdir / "MemT-1.0-Flash-32G96G-00001-of-00004.gguf.sha256").exists())
            with mock.patch.object(A.S, "download", side_effect=dl), mock.patch.object(A.S, "ask") as ask:
                A.fetch_files(a, Path(d), groups)   # (all there now: nothing asked)
            ask.assert_not_called()
            (mdir / "MemT-1.0-Flash-32G96G-00001-of-00004.gguf").write_bytes(b"something else")
            (mdir / "MemT-1.0-Flash-32G96G-00001-of-00004.gguf.sha256").unlink()
            with mock.patch.object(A.S, "download", side_effect=dl), self.assertRaises(SystemExit):
                A.fetch_files(a, Path(d), groups)

    def test_the_config(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(A, "ROOT", Path(d)):
            cfg, run = A.write_config("memt-nano-q4_k_m", Path(d) / "pack", 16384, None, False, None, None,
                                      A.MODELS["memt-nano"])
            got = json.loads(cfg.read_text(encoding="utf-8"))
            self.assertIn("--engine strata", run.read_text(encoding="utf-8"))
        self.assertEqual(got["args"], ["--glm-pack", str(Path(d) / "pack"), "--max-context", "16384", "--prefill", "auto"])
        self.assertEqual(got["tokenizer"], str(Path(d) / "pack" / "tokenizer"))
        self.assertEqual(got["sampling"], {"temperature": 0.7, "top_p": 0.95, "top_k": 40})
        self.assertNotIn("env", got)

    def test_nvidia_only(self):
        for key in ("memt-flash", "memt-nano"):
            argv = ["abyss_setup.py", "--model", key, "--backend", "hip"]
            with mock.patch.object(sys, "argv", argv), mock.patch.object(A.S, "say"), mock.patch.object(A.S, "step"), \
                    mock.patch.object(A, "hip_engine", side_effect=AssertionError("no ROCm step")), \
                    mock.patch.object(A.S, "fail", side_effect=SystemExit) as fail, self.assertRaises(SystemExit):
                A.main()
            self.assertIn("NVIDIA GPUs only", fail.call_args.args[0])

    def test_one_gpu(self):
        gpu = {"index": 0, "name": "RTX 5090", "vram_gb": 32.0, "arch": "120", "count": 2}
        argv = ["abyss_setup.py", "--model", "memt-nano", "--gpus", "0,1"]
        with mock.patch.object(sys, "argv", argv), mock.patch.object(A.S, "say"), mock.patch.object(A.S, "step"), \
                mock.patch.object(A.S, "ok"), mock.patch.object(A.S, "gpu_info", return_value=gpu), \
                mock.patch.object(A.S, "gpus", return_value=[gpu, {**gpu, "index": 1}]), \
                mock.patch.object(A, "use_prebuilt", side_effect=AssertionError("stopped before the engine")), \
                mock.patch.object(A.S, "fail", side_effect=SystemExit) as fail, self.assertRaises(SystemExit):
            A.main()
        self.assertIn("runs on one GPU", fail.call_args.args[0])

    def test_dspark_is_v4_only(self):
        with mock.patch.object(sys, "argv", ["abyss_setup.py", "--model", "memt-flash", "--dspark"]), \
                mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            A.main()


class Hy4(unittest.TestCase):
    """--model hy4 (Tencent's Hy4-flash, zephel01's 32G96G GGUF, BETA): the entry, the two shards by their prefix (the
    imatrix file beside them skipped), a plain mirror of the repo linked with nothing downloaded, the config (64K, the
    card's sampling, V4.1's RAM tier), NVIDIA only, one GPU."""
    SHARDS = ("Hy4-flash-32G96G-00001-of-00002.gguf", "Hy4-flash-32G96G-00002-of-00002.gguf")

    def test_the_entry(self):
        m = A.MODELS["hy4"]
        self.assertEqual((m["repo"], m["quant"], m["quants"], m["folder"]),
                         ("zephel01/Hy4-flash-32G96G-GGUF", "32G96G", ("32G96G",), ""))
        self.assertEqual((m["model_name"], m["prefix"], m["pack_args"]), ("hy4-flash", "hy4", []))
        self.assertEqual(m["sampling"], {"temperature": 0.9, "top_p": 1.0})
        self.assertTrue(m["nvidia_only"])
        self.assertNotIn("context", m)   # (64K: the prompt path's needle runs at 63K answered all four)
        for f in self.SHARDS:
            self.assertTrue(f.startswith(m["prefix_file"]))

    def test_the_shards_without_the_imatrix(self):
        items = [{"type": "file", "path": p, "size": 1, "lfs": {"oid": "x"}} for p in (
            self.SHARDS[1], self.SHARDS[0], "Hy4-flash-own.imatrix.gguf", "README.md", "SHA256SUMS", ".gitattributes")]
        m = A.MODELS["hy4"]

        class R:
            def read(self):
                return json.dumps(items).encode()
        with mock.patch.object(A.urllib.request, "urlopen", return_value=R()):
            got = A.quant_files(m["quant"], m["repo"], m["folder"], m["prefix_file"])
        self.assertEqual([g[0] for g in got], list(self.SHARDS))

    @staticmethod
    def no_fetch(url, dst, name):
        """(S.download on a file already there only marks it - nothing fetched; one missing would be downloaded)"""
        if not Path(dst).exists():
            raise AssertionError(f"{name} would be downloaded")

    def run_setup(self, d: Path, argv, ram=94.0):
        """main() for --model hy4 on a 32 GB GPU with a plain mirror of the repo under <d>/data: no build, no network."""
        data = d / "data"
        flat = data / "models" / "zephel01" / "Hy4-flash-32G96G-GGUF"
        flat.mkdir(parents=True)
        files = []
        for i, name in enumerate(self.SHARDS):
            body = b"shard %d" % i
            (flat / name).write_bytes(body)
            files.append((name, len(body), hashlib.sha256(body).hexdigest()))
        pack = flat / "32G96G" / "pack"
        (pack / "tokenizer").mkdir(parents=True)
        (pack / "native_experts.txt").write_text("x")
        (pack / "tokenizer" / "chat_template.jinja").write_text("x")
        gpu = {"index": 0, "name": "RTX 5090", "vram_gb": 32.0, "arch": "120", "count": 1}
        tune = Namespace(gpu_tune=mock.Mock())
        with mock.patch.object(sys, "argv", ["abyss_setup.py", "--model", "hy4", "--data-dir", str(data), *argv]), \
                mock.patch.object(A, "ROOT", d), mock.patch.dict(sys.modules, {"abyss": tune}), \
                mock.patch.object(A.S, "gpu_info", return_value=gpu), mock.patch.object(A.S, "ram_gb", return_value=ram), \
                mock.patch.object(A, "use_prebuilt", return_value=False), mock.patch.object(A, "build_engine"), \
                mock.patch.object(A.S, "pip_install"), mock.patch.object(A.S, "llama_cpp_reasons", return_value=[]), \
                mock.patch.object(A, "quant_files", return_value=files), mock.patch.object(A.S, "check_shards"), \
                mock.patch.object(A.S, "download", side_effect=self.no_fetch), \
                mock.patch.object(A.S, "ask", side_effect=AssertionError("nothing to ask")), \
                mock.patch.object(A.S, "run", side_effect=AssertionError("the pack is there")), \
                mock.patch.object(A, "make_tools"), mock.patch.object(A.S, "step"), mock.patch.object(A.S, "say"), \
                mock.patch.object(A.S, "ok"), mock.patch.object(A.S, "warn") as warn, \
                mock.patch.object(A, "vision_sv_step") as self.vis:
            self.assertEqual(A.main(), 0)
        return flat, warn

    def test_the_local_mirror_and_the_config(self):
        with tempfile.TemporaryDirectory() as d:
            flat, warn = self.run_setup(Path(d), [])
            for name in self.SHARDS:
                link = flat / "32G96G" / name
                self.assertTrue(link.is_symlink())
                self.assertTrue(link.samefile(flat / name))
                self.assertTrue((flat / "32G96G" / (name + ".sha256")).exists())
            got = json.loads((Path(d) / "abyss-hy4-32g96g.json").read_text(encoding="utf-8"))
            run = (Path(d) / "run-abyss-hy4-32g96g.sh").read_text(encoding="utf-8")
        warn.assert_not_called()
        self.assertEqual(got["args"], ["--glm-pack", str(flat / "32G96G" / "pack"), "--max-context", "65536",
                                       "--prefill", "auto"])
        self.assertEqual((got["model_name"], got["sampling"]), ("hy4-flash", {"temperature": 0.9, "top_p": 1.0}))
        self.assertEqual(got["env"], {"STRATA_GLM_RAM_GB": "60"})   # (the card's tier on a 94 GB PC)
        self.assertNotIn("gpu", got)
        self.assertIn("Hy4-flash", run)
        self.assertIn("--engine strata", run)
        # (images, v1.3.277: AngelSlim's mmproj through strata-vision, the vocabulary under qwen2vl)
        self.vis.assert_called_once()
        self.assertEqual(self.vis.call_args.args[7:10], (A.HY4_MMPROJ, "hy4", "Hy4-flash"))
        self.assertEqual(self.vis.call_args.args[3], flat / "32G96G" / "pack")

    def test_a_small_pc_is_warned_and_a_big_one_has_no_tier(self):
        with tempfile.TemporaryDirectory() as d:
            _, warn = self.run_setup(Path(d), [], ram=64.0)
            got = json.loads((Path(d) / "abyss-hy4-32g96g.json").read_text(encoding="utf-8"))
        self.assertIn("32 GB GPU + 94 GB RAM", warn.call_args.args[0])
        self.assertEqual(got["env"], {"STRATA_GLM_RAM_GB": "30"})
        with tempfile.TemporaryDirectory() as d:
            self.run_setup(Path(d), [], ram=192.0)
            self.assertNotIn("env", json.loads((Path(d) / "abyss-hy4-32g96g.json").read_text(encoding="utf-8")))

    def test_nvidia_only(self):
        argv = ["abyss_setup.py", "--model", "hy4", "--backend", "hip"]
        with mock.patch.object(sys, "argv", argv), mock.patch.object(A.S, "say"), mock.patch.object(A.S, "step"), \
                mock.patch.object(A, "hip_engine", side_effect=AssertionError("no ROCm step")), \
                mock.patch.object(A.S, "fail", side_effect=SystemExit) as fail, self.assertRaises(SystemExit):
            A.main()
        self.assertIn("Hy4-flash runs on NVIDIA GPUs only", fail.call_args.args[0])
        self.assertNotIn("memory", fail.call_args.args[1])

    def test_one_gpu(self):
        gpu = {"index": 0, "name": "RTX 5090", "vram_gb": 32.0, "arch": "120", "count": 2}
        argv = ["abyss_setup.py", "--model", "hy4", "--gpus", "0,1"]
        with mock.patch.object(sys, "argv", argv), mock.patch.object(A.S, "say"), mock.patch.object(A.S, "step"), \
                mock.patch.object(A.S, "ok"), mock.patch.object(A.S, "gpu_info", return_value=gpu), \
                mock.patch.object(A.S, "gpus", return_value=[gpu, {**gpu, "index": 1}]), \
                mock.patch.object(A, "use_prebuilt", side_effect=AssertionError("stopped before the engine")), \
                mock.patch.object(A.S, "fail", side_effect=SystemExit) as fail, self.assertRaises(SystemExit):
            A.main()
        self.assertIn("no layer split for Hy4", fail.call_args.args[0])

    def test_hy41_the_entry(self):
        m, old = A.MODELS["hy41"], A.MODELS["hy4"]
        self.assertEqual((m["repo"], m["quant"], m["quants"], m["gb"], m["model_name"]),
                         ("Xylolabs/Hy4.1-flash-GGUF", "IQ2_M", ("IQ2_M",), 92, "hy4.1-flash"))
        self.assertEqual(len(m["revision"]), 40)
        fs = m["files_by_quant"]["IQ2_M"]
        self.assertEqual([f[0] for f in fs], [f"Hy4.1-flash-IQ2_M-0000{i}-of-00002.gguf" for i in (1, 2)])
        self.assertTrue(all(len(f[2]) == 64 for f in fs))
        self.assertEqual(m["gb"], math.ceil(sum(f[1] for f in fs) / 1e9))
        for k in ("sampling", "pack_args", "nvidia_only", "one_gpu_why"):   # (the same architecture: hy4's settings)
            self.assertEqual(m[k], old[k])
        self.assertNotIn("context", m)
        # (images: its own encoder, not Hy4's - the weights were retrained)
        self.assertEqual((A.HY41_MMPROJ["repo"], A.HY41_MMPROJ["revision"]), (m["repo"], m["revision"]))
        self.assertNotEqual(A.HY41_MMPROJ["file"][2], A.HY4_MMPROJ["file"][2])

    def test_hy41_abl_the_entry(self):
        m, base = A.MODELS["hy41-abl"], A.MODELS["hy41"]
        self.assertEqual((m["repo"], m["quant"], m["quants"], m["model_name"]),
                         ("orcarouter/Hy4.1-flash-abliterated-GGUF", "Mix-128G", ("Mix-128G",), "hy4.1-flash-abliterated"))
        self.assertEqual(len(m["revision"]), 40)
        fs = m["files_by_quant"]["Mix-128G"]
        self.assertEqual([f[0] for f in fs],
                         [f"Hy4.1-flash-abliterated-Mix-128G-0000{i}-of-00004.gguf" for i in (1, 2, 3, 4)])
        self.assertTrue(all(len(f[2]) == 64 for f in fs))
        self.assertEqual(m["gb"], math.ceil(sum(f[1] for f in fs) / 1e9))
        for k in ("sampling", "pack_args", "nvidia_only", "one_gpu_why", "env"):   # (the same model: hy41's settings)
            self.assertEqual(m[k], base[k])
        self.assertNotEqual(m["prefix"], base["prefix"])
        self.assertEqual(A.HY4_KEYS, ("hy4", "hy41", "hy41-gsq", "hy41-abl"))

    def test_hy41_gsq_the_entry(self):
        m, base = A.MODELS["hy41-gsq"], A.MODELS["hy41"]
        self.assertEqual((m["repo"], m["model_name"]), ("ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF", "hy4.1-flash-gsq"))
        self.assertEqual(m["quants"], ("IQ2_XXS", "IQ2_S", "Q2_K_XL", "Q3_K_S"))
        self.assertIn(m["quant"], m["quants"])
        self.assertEqual(len(m["revision"]), 40)
        for q in m["quants"]:   # (each its own model file and the one Engram table)
            f, table = m["files_by_quant"][q]
            self.assertEqual(f[0], f"Hy4.1-flash-GSQ-RCO-{q}.gguf")
            self.assertIs(table, A.HY41_GSQ_ENGRAM)
            self.assertEqual((len(f[2]), len(table[2])), (64, 64))
            self.assertEqual(m["gb_by_quant"][q], math.ceil((f[1] + table[1]) / 1e9))
        self.assertEqual(m["gb"], m["gb_by_quant"][m["quant"]])
        self.assertEqual(len({m["files_by_quant"][q][0][2] for q in m["quants"]}), 4)
        for k in ("sampling", "pack_args", "nvidia_only", "one_gpu_why"):
            self.assertEqual(m[k], base[k])

    def test_hy41_dfly(self):
        """the DFly2.1 drafter: beside the model's GGUF, fetched once, at the GSQ entry's commit"""
        name, size, sha = A.HY41_DFLY["file"]
        self.assertEqual(A.HY41_DFLY["rev"], A.MODELS["hy41-gsq"]["revision"])
        self.assertEqual((A.HY41_DFLY["repo"], len(sha)), (A.MODELS["hy41-gsq"]["repo"], 64))
        self.assertEqual(A.HY41_DFLY_KEYS, ("hy41", "hy41-gsq"))
        with tempfile.TemporaryDirectory() as d:
            data = Path(d)
            gguf = data / "models" / "x" / "IQ2_S" / "m.gguf"
            gguf.parent.mkdir(parents=True)

            def fetch(url, dst, what):
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(b"dfly")
            with mock.patch.dict(A.HY41_DFLY, {"file": (name, 4, sha)}), mock.patch.object(A, "verified", return_value=True), \
                    mock.patch.object(A.S, "download", side_effect=fetch) as dl, mock.patch.object(A.S, "say"), \
                    mock.patch.object(A.S, "ok"):
                A.hy41_dfly_step(data, gguf)
                A.hy41_dfly_step(data, gguf)   # (there already: not fetched again)
            self.assertEqual(dl.call_count, 1)
            self.assertIn(A.HY41_DFLY["rev"], dl.call_args.args[0])
            self.assertEqual((gguf.parent / name).read_bytes(), b"dfly")

    def test_a_pinned_commit_that_is_gone(self):
        """live_url: the pinned commit while it answers; after a squash main's file if its SHA-256 is the pinned one,
        else setup stops"""
        url, main = (f"https://huggingface.co/a/b/resolve/{r}/d/x.gguf" for r in ("0" * 40, "main"))
        gone = A.urllib.error.HTTPError(url, 404, "gone", {}, None)

        def hub(there, oid):
            def opened(req, timeout=0):
                if req.get_method() == "HEAD":
                    if not there:
                        raise gone
                    return mock.MagicMock()
                self.assertIn("/api/models/a/b/tree/main/d", req.full_url)
                return io.BytesIO(json.dumps([{"path": "d/x.gguf", "lfs": {"oid": oid}}]).encode())
            return mock.patch.object(A.urllib.request, "urlopen", side_effect=opened)
        with mock.patch.object(A.S, "hf_headers", return_value={}), mock.patch.object(A.S, "say"), \
                mock.patch.object(A.S, "fail", side_effect=SystemExit) as fail:
            with hub(True, "s"):
                self.assertEqual(LIVE_URL(url, "s"), url)
            with hub(False, "s"):
                self.assertEqual(LIVE_URL(url, "s"), main)
            with hub(False, "other"), self.assertRaises(SystemExit):
                LIVE_URL(url, "s")
            self.assertIn("no longer has", fail.call_args.args[0])
            with mock.patch.object(A.urllib.request, "urlopen", side_effect=AssertionError("nothing to look up")):
                self.assertEqual(LIVE_URL(main, "s"), main)

    def test_hy41_nvidia_only(self):
        argv = ["abyss_setup.py", "--model", "hy41", "--backend", "hip"]
        with mock.patch.object(sys, "argv", argv), mock.patch.object(A.S, "say"), mock.patch.object(A.S, "step"), \
                mock.patch.object(A, "hip_engine", side_effect=AssertionError("no ROCm step")), \
                mock.patch.object(A.S, "fail", side_effect=SystemExit) as fail, self.assertRaises(SystemExit):
            A.main()
        self.assertIn("Hy4.1-flash runs on NVIDIA GPUs only", fail.call_args.args[0])
        self.assertNotIn("memory", fail.call_args.args[1])


class Agnes31Pro(unittest.TestCase):
    """--model agnes31-pro: Me-Daniel's 67G or our Q4_K_M by the PC's size, each pinned; its own encoder and its own
    DFlash 2 drafter (Dyluhn's checkpoint, converted) on one NVIDIA GPU."""

    def test_the_files_are_pinned(self):
        m = A.MODELS["agnes31-pro"]
        self.assertEqual((m["quants"], m["pack_args"]), (("67G", "Q4_K_M"), ["--fast"]))
        for q, v in m["variants"].items():
            self.assertEqual((A.REVISIONS[v["repo"]], len(v["revision"])), (v["revision"], 40))
            self.assertEqual(v["gb"], -(-sum(f[1] for f in v["files"]) // 10 ** 9))
            self.assertEqual(len({f[2] for f in v["files"]}), 3)
            for i, (name, _, sha) in enumerate(v["files"]):
                self.assertEqual((name, len(sha)), (f"Agnes-3.1-Pro-{q}-{i + 1:05d}-of-00003.gguf", 64))
        e = A.QWEN35_MMPROJ["agnes31-pro"]
        self.assertEqual(A.REVISIONS[e["repo"]], e["revision"])
        self.assertNotEqual(e["file"][2], A.QWEN35_MMPROJ["qwen38"]["file"][2])

    def test_the_size_by_the_pc(self):
        for vram, ram, q, fits in ((24.0, 62.0, "67G", True), (32.0, 94.0, "Q4_K_M", True), (31.8, 188.0, "Q4_K_M", True),
                                   (24.0, 124.0, "67G", True), (16.0, 62.0, "67G", False)):
            got = A.fit_quant("agnes31-pro", vram, ram)
            self.assertEqual((got["quant"], got["fits"]), (q, fits))

    def test_the_drafter(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(A, "S"):
            d = Path(d)
            files = []
            for name, body in (("model.safetensors", b"st" * 100), ("config.json", b"{}")):
                files.append((name, len(body), hashlib.sha256(body).hexdigest()))
                p = d / "models" / A.DFLASH_PRO_REPO / name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(body)
            cfg, made = d / "c.json", []
            cfg.write_text("{}", encoding="utf-8")

            def convert(cmd, *args, **kw):
                made.append(cmd)
                Path(cmd[-1]).write_bytes(b"GGUF")
                return mock.Mock(returncode=0)

            one = [{"vram_gb": 32.0}]

            def step(gpus=one, backend="cuda", **kw):
                a = Namespace(dflash=kw.get("dflash", False), no_dflash=kw.get("no_dflash", False), yes=True)
                A.dflash_pro_step(a, d, cfg, gpus, backend)
                return json.loads(cfg.read_text(encoding="utf-8")).get("env", {})

            with mock.patch.object(A, "DFLASH_PRO_FILES", tuple(files)), mock.patch("subprocess.run", side_effect=convert):
                self.assertEqual(step(backend="cpu"), {})
                self.assertEqual(step(gpus=one * 2), {})
                out = str(d / "models" / A.DFLASH_PRO_REPO / A.DFLASH_PRO_GGUF)
                self.assertEqual(step(), {"STRATA_Q4X_DFLASH": out})
                self.assertTrue(made[0][1].endswith("agnes_dflash2_convert.py"))
                step()
                self.assertEqual(len(made), 1)   # (set up already)
                self.assertEqual(step(no_dflash=True), {})
                self.assertEqual(step(backend="hip", no_dflash=True), {})
                self.assertEqual(step(backend="hip"), {"STRATA_Q4X_DFLASH": out})   # (on by default there too)


class Xing41Flash(unittest.TestCase):
    """--model xing41-flash (zephel01's own GGUFs of Xing4.1-Flash): one repo, a folder a PC size, the size by the RAM."""

    def test_the_entry(self):
        m = A.MODELS["xing41-flash"]
        self.assertEqual((m["quant"], m["quants"], m["context"], m["pack_args"]), ("32G96G", ("32G96G", "32G128G"), 32768, []))
        self.assertTrue(m["nvidia_only"])
        self.assertIn("xing41-flash", A.XING41_KEYS)
        for q, v in m["variants"].items():
            self.assertEqual((v["repo"], v["folder"], v["prefix_file"]),
                             ("zephel01/Xing4.1-Flash-GGUF", q, f"Xing4.1-Flash-{q}-"))

    def test_the_size_by_the_ram(self):
        for vram, ram, q, fits in ((32.0, 94.0, "32G96G", True), (32.0, 124.0, "32G128G", True), (31.8, 188.0, "32G128G", True),
                                   (24.0, 62.0, "32G96G", False)):
            got = A.fit_quant("xing41-flash", vram, ram)
            self.assertEqual((got["quant"], got["fits"]), (q, fits))


class Xing41(unittest.TestCase):
    """--model xing41 (XingChen-AGI's Xing4.1-Preview, zephel01's 32G96G GGUF, BETA): the entry, the two shards by their
    prefix (the imatrix file beside them skipped), a plain mirror of the repo linked with nothing downloaded, the config
    (32K, the card's sampling, V4.1's RAM tier), NVIDIA only, one GPU."""
    SHARDS = ("Xing4.1-Preview-32G96G-00001-of-00002.gguf", "Xing4.1-Preview-32G96G-00002-of-00002.gguf")

    def test_the_entry(self):
        m = A.MODELS["xing41"]
        self.assertEqual((m["repo"], m["quant"], m["quants"], m["folder"]),
                         ("zephel01/Xing4.1-Preview-32G96G-GGUF", "32G96G", ("32G96G",), ""))
        self.assertEqual((m["model_name"], m["prefix"], m["pack_args"]), ("xing4.1-preview", "xing41", []))
        self.assertEqual(m["sampling"], {"temperature": 0.8, "top_p": 0.95})
        self.assertTrue(m["nvidia_only"])
        self.assertEqual(m["context"], 32768)   # (the beta's checked context)
        for f in self.SHARDS:
            self.assertTrue(f.startswith(m["prefix_file"]))

    def test_the_shards_without_the_imatrix(self):
        items = [{"type": "file", "path": p, "size": 1, "lfs": {"oid": "x"}} for p in (
            self.SHARDS[1], self.SHARDS[0], "Xing4.1-Preview-32G96G.imatrix.gguf", "README.md", ".gitattributes")]
        m = A.MODELS["xing41"]

        class R:
            def read(self):
                return json.dumps(items).encode()
        with mock.patch.object(A.urllib.request, "urlopen", return_value=R()):
            got = A.quant_files(m["quant"], m["repo"], m["folder"], m["prefix_file"])
        self.assertEqual([g[0] for g in got], list(self.SHARDS))

    def run_setup(self, d: Path, argv, ram=94.0):
        """main() for --model xing41 on a 32 GB GPU with a plain mirror of the repo under <d>/data: no build, no network."""
        data = d / "data"
        flat = data / "models" / "zephel01" / "Xing4.1-Preview-32G96G-GGUF"
        flat.mkdir(parents=True)
        files = []
        for i, name in enumerate(self.SHARDS):
            body = b"shard %d" % i
            (flat / name).write_bytes(body)
            files.append((name, len(body), hashlib.sha256(body).hexdigest()))
        pack = flat / "32G96G" / "pack"
        (pack / "tokenizer").mkdir(parents=True)
        (pack / "native_experts.txt").write_text("x")
        (pack / "tokenizer" / "chat_template.jinja").write_text("x")
        gpu = {"index": 0, "name": "RTX 5090", "vram_gb": 32.0, "arch": "120", "count": 1}
        tune = Namespace(gpu_tune=mock.Mock())
        with mock.patch.object(sys, "argv", ["abyss_setup.py", "--model", "xing41", "--data-dir", str(data), *argv]), \
                mock.patch.object(A, "ROOT", d), mock.patch.dict(sys.modules, {"abyss": tune}), \
                mock.patch.object(A.S, "gpu_info", return_value=gpu), mock.patch.object(A.S, "ram_gb", return_value=ram), \
                mock.patch.object(A, "use_prebuilt", return_value=False), mock.patch.object(A, "build_engine"), \
                mock.patch.object(A.S, "pip_install"), mock.patch.object(A.S, "llama_cpp_reasons", return_value=[]), \
                mock.patch.object(A, "quant_files", return_value=files), mock.patch.object(A.S, "check_shards"), \
                mock.patch.object(A.S, "download", side_effect=Hy4.no_fetch), \
                mock.patch.object(A.S, "ask", side_effect=AssertionError("nothing to ask")), \
                mock.patch.object(A.S, "run", side_effect=AssertionError("the pack is there")), \
                mock.patch.object(A, "make_tools"), mock.patch.object(A.S, "step"), mock.patch.object(A.S, "say"), \
                mock.patch.object(A.S, "ok"), mock.patch.object(A.S, "warn") as warn:
            self.assertEqual(A.main(), 0)
        return flat, warn

    def test_the_local_mirror_and_the_config(self):
        with tempfile.TemporaryDirectory() as d:
            flat, warn = self.run_setup(Path(d), [])
            for name in self.SHARDS:
                link = flat / "32G96G" / name
                self.assertTrue(link.is_symlink())
                self.assertTrue(link.samefile(flat / name))
            got = json.loads((Path(d) / "abyss-xing41-32g96g.json").read_text(encoding="utf-8"))
            run = (Path(d) / "run-abyss-xing41-32g96g.sh").read_text(encoding="utf-8")
        warn.assert_not_called()
        self.assertEqual(got["args"], ["--glm-pack", str(flat / "32G96G" / "pack"), "--max-context", "32768",
                                       "--prefill", "auto"])
        self.assertEqual((got["model_name"], got["sampling"]), ("xing4.1-preview", {"temperature": 0.8, "top_p": 0.95}))
        self.assertEqual(got["env"], {"STRATA_GLM_RAM_GB": "60"})   # (V4.1's tier on a 94 GB PC)
        self.assertNotIn("gpu", got)
        self.assertIn("Xing4.1-Preview", run)
        self.assertIn("--engine strata", run)

    def test_a_small_pc_is_warned(self):
        with tempfile.TemporaryDirectory() as d:
            _, warn = self.run_setup(Path(d), [], ram=64.0)
            got = json.loads((Path(d) / "abyss-xing41-32g96g.json").read_text(encoding="utf-8"))
        self.assertIn("32 GB GPU + 94 GB RAM", warn.call_args.args[0])
        self.assertEqual(got["env"], {"STRATA_GLM_RAM_GB": "30"})

    def test_nvidia_only(self):
        argv = ["abyss_setup.py", "--model", "xing41", "--backend", "hip"]
        with mock.patch.object(sys, "argv", argv), mock.patch.object(A.S, "say"), mock.patch.object(A.S, "step"), \
                mock.patch.object(A, "hip_engine", side_effect=AssertionError("no ROCm step")), \
                mock.patch.object(A.S, "fail", side_effect=SystemExit) as fail, self.assertRaises(SystemExit):
            A.main()
        self.assertIn("Xing4.1-Preview runs on NVIDIA GPUs only", fail.call_args.args[0])
        self.assertNotIn("memory", fail.call_args.args[1])

    def test_one_gpu(self):
        gpu = {"index": 0, "name": "RTX 5090", "vram_gb": 32.0, "arch": "120", "count": 2}
        argv = ["abyss_setup.py", "--model", "xing41", "--gpus", "0,1"]
        with mock.patch.object(sys, "argv", argv), mock.patch.object(A.S, "say"), mock.patch.object(A.S, "step"), \
                mock.patch.object(A.S, "ok"), mock.patch.object(A.S, "gpu_info", return_value=gpu), \
                mock.patch.object(A.S, "gpus", return_value=[gpu, {**gpu, "index": 1}]), \
                mock.patch.object(A, "use_prebuilt", side_effect=AssertionError("stopped before the engine")), \
                mock.patch.object(A.S, "fail", side_effect=SystemExit) as fail, self.assertRaises(SystemExit):
            A.main()
        self.assertIn("no layer split for Xing4.1", fail.call_args.args[0])


class HyMT3(unittest.TestCase):
    """--model hymt3 (Tencent's Hy-MT3-30B-A3B, its own Q4_K_M / Q8_0, BETA): the entry, and the one file of the quant
    by its prefix (the other quant beside it skipped)."""

    def test_the_entry(self):
        m = A.MODELS["hymt3"]
        self.assertEqual((m["repo"], m["quant"], m["quants"], m["folder"]),
                         ("tencent/Hy-MT3-30B-A3B-GGUF", "Q4_K_M", ("Q4_K_M", "Q8_0"), ""))
        self.assertEqual((m["model_name"], m["prefix"], m["pack_args"]), ("hy-mt3-30b-a3b", "hymt3", []))
        self.assertEqual(m["sampling"], {"temperature": 0.7, "top_p": 1.0})
        self.assertTrue(m["nvidia_only"])

    def test_the_file_only(self):
        items = [{"type": "file", "path": p, "size": 1, "lfs": {"oid": "x"}} for p in (
            "Hy-MT3-30B-A3B-Q4_K_M.gguf", "Hy-MT3-30B-A3B-Q8_0.gguf", "LICENSE.txt", "README.md")]
        m = A.MODELS["hymt3"]

        class R:
            def read(self):
                return json.dumps(items).encode()
        for q in m["quants"]:
            with mock.patch.object(A.urllib.request, "urlopen", return_value=R()):
                got = A.quant_files(q, m["repo"], m["folder"], m["prefix_tmpl"].format(q=q))
            self.assertEqual([g[0] for g in got], ["Hy-MT3-30B-A3B-%s.gguf" % q])


class Raon(unittest.TestCase):
    """--model raon (KRAFTON's Raon-1 mini, its own Q4_K_M, BETA): the entry, the one file by its prefix (the other quants
    and the DFlash drafter beside it skipped), a plain mirror of the repo linked with nothing downloaded, the config
    (64K, the card's chat sampling without the penalty the engine does not apply, no RAM tier), NVIDIA only, one GPU."""
    FILE = "raon-1-mini-Q4_K_M.gguf"

    def test_the_entry(self):
        m = A.MODELS["raon"]
        self.assertEqual((m["repo"], m["quant"], m["quants"], m["folder"]),
                         ("KRAFTON/Raon-1-mini-gguf", "Q4_K_M", ("Q4_K_M",), ""))
        self.assertEqual((m["model_name"], m["prefix"], m["pack_args"]), ("raon-1-mini", "raon", []))
        self.assertEqual(m["sampling"], {"temperature": 1.0, "top_p": 0.95, "top_k": 20})
        self.assertTrue(m["nvidia_only"])
        self.assertNotIn("context", m)   # (64K)

    def test_the_file_only(self):
        items = [{"type": "file", "path": p, "size": 1, "lfs": {"oid": "x"}} for p in (
            "dflash-raon-1-mini-Q8_0.gguf", "raon-1-mini-IQ4_XS.gguf", self.FILE, "raon-1-mini-Q5_K_M.gguf",
            "raon-1-mini-Q8_0.gguf", "README.md", "SHA256SUMS")]
        m = A.MODELS["raon"]

        class R:
            def read(self):
                return json.dumps(items).encode()
        with mock.patch.object(A.urllib.request, "urlopen", return_value=R()):
            got = A.quant_files(m["quant"], m["repo"], m["folder"], m["prefix_tmpl"].format(q=m["quant"]))
        self.assertEqual([g[0] for g in got], [self.FILE])

    def run_setup(self, d: Path, argv, ram=64.0, vram=16.0):
        """main() for --model raon with a plain mirror of the repo under <d>/data: no build, no network."""
        data = d / "data"
        flat = data / "models" / "KRAFTON" / "Raon-1-mini-gguf"
        flat.mkdir(parents=True)
        body = b"raon"
        (flat / self.FILE).write_bytes(body)
        files = [(self.FILE, len(body), hashlib.sha256(body).hexdigest())]
        pack = flat / "Q4_K_M" / "pack"
        (pack / "tokenizer").mkdir(parents=True)
        (pack / "native_experts.txt").write_text("x")
        (pack / "tokenizer" / "chat_template.jinja").write_text("x")
        gpu = {"index": 0, "name": "RTX 4080", "vram_gb": vram, "arch": "89", "count": 1}
        tune = Namespace(gpu_tune=mock.Mock())
        with mock.patch.object(sys, "argv", ["abyss_setup.py", "--model", "raon", "--data-dir", str(data), *argv]), \
                mock.patch.object(A, "ROOT", d), mock.patch.dict(sys.modules, {"abyss": tune}), \
                mock.patch.object(A.S, "gpu_info", return_value=gpu), mock.patch.object(A.S, "ram_gb", return_value=ram), \
                mock.patch.object(A, "use_prebuilt", return_value=False), mock.patch.object(A, "build_engine"), \
                mock.patch.object(A.S, "pip_install"), mock.patch.object(A.S, "llama_cpp_reasons", return_value=[]), \
                mock.patch.object(A, "quant_files", return_value=files), mock.patch.object(A.S, "check_shards"), \
                mock.patch.object(A.S, "download", side_effect=Hy4.no_fetch), \
                mock.patch.object(A.S, "ask", side_effect=AssertionError("nothing to ask")), \
                mock.patch.object(A.S, "run", side_effect=AssertionError("the pack is there")), \
                mock.patch.object(A, "make_tools"), mock.patch.object(A.S, "step"), mock.patch.object(A.S, "say"), \
                mock.patch.object(A.S, "ok"), mock.patch.object(A.S, "warn") as warn:
            self.assertEqual(A.main(), 0)
        return flat, warn

    def test_the_local_mirror_and_the_config(self):
        with tempfile.TemporaryDirectory() as d:
            flat, warn = self.run_setup(Path(d), [])
            link = flat / "Q4_K_M" / self.FILE
            self.assertTrue(link.is_symlink())
            self.assertTrue(link.samefile(flat / self.FILE))
            got = json.loads((Path(d) / "abyss-raon-q4_k_m.json").read_text(encoding="utf-8"))
            run = (Path(d) / "run-abyss-raon-q4_k_m.sh").read_text(encoding="utf-8")
        warn.assert_not_called()
        self.assertEqual(got["args"], ["--glm-pack", str(flat / "Q4_K_M" / "pack"), "--max-context", "65536",
                                       "--prefill", "auto"])
        self.assertEqual((got["model_name"], got["sampling"]),
                         ("raon-1-mini", {"temperature": 1.0, "top_p": 0.95, "top_k": 20}))
        self.assertNotIn("presence_penalty", got["sampling"])   # (the --glm-pack path does not apply penalties)
        self.assertNotIn("env", got)
        self.assertNotIn("gpu", got)
        self.assertIn("Raon-1 mini", run)

    def test_little_ram_is_warned(self):
        with tempfile.TemporaryDirectory() as d:
            _, warn = self.run_setup(Path(d), [], ram=16.0)
        self.assertIn("under 32 GB of RAM", warn.call_args.args[0])

    def test_nvidia_only(self):
        argv = ["abyss_setup.py", "--model", "raon", "--backend", "hip"]
        with mock.patch.object(sys, "argv", argv), mock.patch.object(A.S, "say"), mock.patch.object(A.S, "step"), \
                mock.patch.object(A, "hip_engine", side_effect=AssertionError("no ROCm step")), \
                mock.patch.object(A.S, "fail", side_effect=SystemExit) as fail, self.assertRaises(SystemExit):
            A.main()
        self.assertIn("Raon-1 mini runs on NVIDIA GPUs only", fail.call_args.args[0])
        self.assertNotIn("memory", fail.call_args.args[1])

    def test_one_gpu(self):
        gpu = {"index": 0, "name": "RTX 5090", "vram_gb": 32.0, "arch": "120", "count": 2}
        argv = ["abyss_setup.py", "--model", "raon", "--gpus", "0,1"]
        with mock.patch.object(sys, "argv", argv), mock.patch.object(A.S, "say"), mock.patch.object(A.S, "step"), \
                mock.patch.object(A.S, "ok"), mock.patch.object(A.S, "gpu_info", return_value=gpu), \
                mock.patch.object(A.S, "gpus", return_value=[gpu, {**gpu, "index": 1}]), \
                mock.patch.object(A, "use_prebuilt", side_effect=AssertionError("stopped before the engine")), \
                mock.patch.object(A.S, "fail", side_effect=SystemExit) as fail, self.assertRaises(SystemExit):
            A.main()
        self.assertIn("no layer split for Raon-1", fail.call_args.args[0])


class Giga4(unittest.TestCase):
    """--model giga4 (ai-sage's GigaChat4-37B-A4B, its own Q4_K_M in the repo's GigaChat4-37B-A4B-Q4_K_M folder, BETA):
    the entry, the one file of the folder, a plain mirror of the repo linked with nothing downloaded, the config, NVIDIA
    only."""
    FOLDER = "GigaChat4-37B-A4B-Q4_K_M"
    FILE = FOLDER + "/GigaChat4-37B-A4B-Q4_K_M.gguf"

    def test_the_entry(self):
        m = A.MODELS["giga4"]
        self.assertEqual((m["repo"], m["quant"], m["quants"], m["folder"]),
                         ("ai-sage/GigaChat4-37B-A4B-GGUF", "Q4_K_M", ("Q4_K_M",), self.FOLDER))
        self.assertEqual((m["model_name"], m["prefix"], m["pack_args"]), ("gigachat4-37b-a4b", "giga4", []))
        self.assertTrue(m["nvidia_only"])

    def test_the_file_only(self):
        items = [{"type": "file", "path": p, "size": 1, "lfs": {"oid": "x"}} for p in (self.FILE, "README.md")]
        m = A.MODELS["giga4"]

        class R:
            def read(self):
                return json.dumps(items).encode()
        with mock.patch.object(A.urllib.request, "urlopen", return_value=R()) as u:
            got = A.quant_files(m["quant"], m["repo"], m["folder"], m["prefix_tmpl"].format(q=m["quant"]))
        self.assertEqual([g[0] for g in got], [self.FILE])
        self.assertIn("/tree/main/" + self.FOLDER, u.call_args.args[0].full_url)

    def test_the_local_mirror_and_the_config(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            data = d / "data"
            flat = data / "models" / "ai-sage" / "GigaChat4-37B-A4B-GGUF"
            (flat / self.FOLDER).mkdir(parents=True)
            body = b"giga"
            (flat / self.FILE).write_bytes(body)
            files = [(self.FILE, len(body), hashlib.sha256(body).hexdigest())]
            pack = flat / "Q4_K_M" / "pack"
            (pack / "tokenizer").mkdir(parents=True)
            (pack / "native_experts.txt").write_text("x")
            (pack / "tokenizer" / "chat_template.jinja").write_text("x")
            gpu = {"index": 0, "name": "RTX 4080", "vram_gb": 16.0, "arch": "89", "count": 1}
            tune = Namespace(gpu_tune=mock.Mock())
            with mock.patch.object(sys, "argv", ["abyss_setup.py", "--model", "giga4", "--data-dir", str(data)]), \
                    mock.patch.object(A, "ROOT", d), mock.patch.dict(sys.modules, {"abyss": tune}), \
                    mock.patch.object(A.S, "gpu_info", return_value=gpu), mock.patch.object(A.S, "ram_gb", return_value=64.0), \
                    mock.patch.object(A, "use_prebuilt", return_value=False), mock.patch.object(A, "build_engine"), \
                    mock.patch.object(A.S, "pip_install"), mock.patch.object(A.S, "llama_cpp_reasons", return_value=[]), \
                    mock.patch.object(A, "quant_files", return_value=files), mock.patch.object(A.S, "check_shards"), \
                    mock.patch.object(A.S, "download", side_effect=Hy4.no_fetch), \
                    mock.patch.object(A.S, "ask", side_effect=AssertionError("nothing to ask")), \
                    mock.patch.object(A.S, "run", side_effect=AssertionError("the pack is there")), \
                    mock.patch.object(A, "make_tools"), mock.patch.object(A.S, "step"), mock.patch.object(A.S, "say"), \
                    mock.patch.object(A.S, "ok"), mock.patch.object(A.S, "warn"):
                self.assertEqual(A.main(), 0)
            link = flat / "Q4_K_M" / "GigaChat4-37B-A4B-Q4_K_M.gguf"
            self.assertTrue(link.is_symlink())
            self.assertTrue(link.samefile(flat / self.FILE))
            got = json.loads((d / "abyss-giga4-q4_k_m.json").read_text(encoding="utf-8"))
        self.assertEqual(got["args"][:2], ["--glm-pack", str(pack)])
        self.assertEqual((got["model_name"], got["sampling"]), ("gigachat4-37b-a4b", {"temperature": 1.0, "top_p": 0.95}))

    def test_nvidia_only(self):
        argv = ["abyss_setup.py", "--model", "giga4", "--backend", "hip"]
        with mock.patch.object(sys, "argv", argv), mock.patch.object(A.S, "say"), mock.patch.object(A.S, "step"), \
                mock.patch.object(A, "hip_engine", side_effect=AssertionError("no ROCm step")), \
                mock.patch.object(A.S, "fail", side_effect=SystemExit) as fail, self.assertRaises(SystemExit):
            A.main()
        self.assertIn("GigaChat4-37B-A4B runs on NVIDIA GPUs only", fail.call_args.args[0])


class Ernie55(unittest.TestCase):
    """--model ernie55 (Xylolabs' ERNIE-5.5-Flash-Preview IQ2_XXS, 5 parts at the repo's top level, BETA): the entry, the
    quant's parts only (not IQ1_M's or the MXFP4 ones), a plain mirror linked, the config (the RAM tier by the box's
    RAM, the 16K context, the GGUF's sampling), NVIDIA only."""
    PARTS = [f"ERNIE-5.5-Flash-Preview-IQ2_XXS-0000{i}-of-00005.gguf" for i in range(1, 6)]

    def test_the_entry(self):
        m = A.MODELS["ernie55"]
        self.assertEqual((m["repo"], m["quant"], m["quants"], m["folder"]),
                         ("Xylolabs/ERNIE-5.5-Flash-Preview-GGUF", "IQ2_XXS", ("IQ2_XXS",), ""))
        self.assertEqual((m["prefix"], m["pack_args"], m["context"]), ("ernie55", ["--compat-bf16"], 16384))
        self.assertTrue(m["nvidia_only"])

    def test_the_ram_tier(self):
        self.assertEqual([A.ernie_ram_tier(r) for r in (32, 48, 64, 94, 96, 123, 128, 256)],
                         [20, 30, 46, 60, 60, 60, 60, 60])

    def test_the_parts_only(self):
        names = self.PARTS + ["ERNIE-5.5-Flash-Preview-IQ1_M-00001-of-00005.gguf",
                              "ERNIE-5.5-Flash-Preview-MXFP4-BF16-00001-of-00005.gguf", "README.md"]
        items = [{"type": "file", "path": p, "size": 1, "lfs": {"oid": "x"}} for p in names]
        m = A.MODELS["ernie55"]

        class R:
            def read(self):
                return json.dumps(items).encode()
        with mock.patch.object(A.urllib.request, "urlopen", return_value=R()):
            got = A.quant_files(m["quant"], m["repo"], m["folder"], m["prefix_tmpl"].format(q=m["quant"]))
        self.assertEqual([g[0] for g in got], self.PARTS)

    def test_the_local_mirror_and_the_config(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            data = d / "data"
            flat = data / "models" / "Xylolabs" / "ERNIE-5.5-Flash-Preview-GGUF"
            flat.mkdir(parents=True)
            files = []
            for p in self.PARTS:
                body = p.encode()
                (flat / p).write_bytes(body)
                files.append((p, len(body), hashlib.sha256(body).hexdigest()))
            pack = flat / "IQ2_XXS" / "pack"
            (pack / "tokenizer").mkdir(parents=True)
            (pack / "native_experts.txt").write_text("x")
            (pack / "tokenizer" / "chat_template.jinja").write_text("x")
            gpu = {"index": 0, "name": "RTX 5090", "vram_gb": 32.0, "arch": "120", "count": 1}
            tune = Namespace(gpu_tune=mock.Mock())
            with mock.patch.object(sys, "argv", ["abyss_setup.py", "--model", "ernie55", "--data-dir", str(data)]), \
                    mock.patch.object(A, "ROOT", d), mock.patch.dict(sys.modules, {"abyss": tune}), \
                    mock.patch.object(A.S, "gpu_info", return_value=gpu), mock.patch.object(A.S, "ram_gb", return_value=64.0), \
                    mock.patch.object(A, "use_prebuilt", return_value=False), mock.patch.object(A, "build_engine"), \
                    mock.patch.object(A.S, "pip_install"), mock.patch.object(A.S, "llama_cpp_reasons", return_value=[]), \
                    mock.patch.object(A, "quant_files", return_value=files), mock.patch.object(A.S, "check_shards"), \
                    mock.patch.object(A.S, "download", side_effect=Hy4.no_fetch), \
                    mock.patch.object(A.S, "ask", side_effect=AssertionError("nothing to ask")), \
                    mock.patch.object(A.S, "run", side_effect=AssertionError("the pack is there")), \
                    mock.patch.object(A, "make_tools"), mock.patch.object(A.S, "step"), mock.patch.object(A.S, "say"), \
                    mock.patch.object(A.S, "ok"), mock.patch.object(A.S, "warn"):
                self.assertEqual(A.main(), 0)
            for p in self.PARTS:
                self.assertTrue((flat / "IQ2_XXS" / p).samefile(flat / p))
            got = json.loads((d / "abyss-ernie55-iq2_xxs.json").read_text(encoding="utf-8"))
        self.assertEqual(got["args"], ["--glm-pack", str(pack), "--max-context", "16384", "--prefill", "auto"])
        self.assertEqual((got["model_name"], got["sampling"]), ("ernie-5.5-flash-preview", {"temperature": 1.0, "top_p": 0.95}))
        self.assertEqual(got["env"]["STRATA_GLM_RAM_GB"], "46")

    def test_nvidia_only(self):
        argv = ["abyss_setup.py", "--model", "ernie55", "--backend", "hip"]
        with mock.patch.object(sys, "argv", argv), mock.patch.object(A.S, "say"), mock.patch.object(A.S, "step"), \
                mock.patch.object(A, "hip_engine", side_effect=AssertionError("no ROCm step")), \
                mock.patch.object(A.S, "fail", side_effect=SystemExit) as fail, self.assertRaises(SystemExit):
            A.main()
        self.assertIn("ERNIE-5.5-Flash-Preview runs on NVIDIA GPUs only", fail.call_args.args[0])


class NemoChonk(unittest.TestCase):
    """--model nemochonk-nano / -unc / -ggml / -lms / -ud (Mistral's NemoChonk-Nano-95B-A7B-Preview, third-party GGUFs,
    BETA): the five entries and their pinned files, the context setup writes (one constant), the RAM tier, a plain mirror
    of a repo linked (a folder of two shards; one file at the top level), the config, Mistral's chat template in place
    of AtomicChat's simplified one, --context held to the constant, NVIDIA only."""
    P = "NemoChonk-Nano-95B-A7B-Preview-"
    GPU = {"index": 0, "name": "RTX 5090", "vram_gb": 32.0, "arch": "120", "count": 1}

    def test_the_entries(self):
        self.assertEqual(A.NEMOCHONK_KEYS, ("nemochonk-nano", "nemochonk-nano-unc", "nemochonk-nano-ggml",
                                            "nemochonk-nano-lms", "nemochonk-nano-ud",
                                            "nemochonk-nano-q6", "nemochonk-nano-q4", "nemochonk-nano-chips"))
        want = {"nemochonk-nano": ("AtomicChat/NemoChonk-Nano-95B-A7B-GGUF", "IQ2_XXS", ("IQ2_XXS", "Q4_K_M")),
                "nemochonk-nano-unc": ("AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF", "IQ2_XXS",
                                       ("IQ2_XXS", "Q4_K_M")),
                "nemochonk-nano-ggml": ("ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF", "IQ2_M", ("IQ2_M", "MXFP4")),
                "nemochonk-nano-lms": ("lmstudio-community/NemoChonk-Nano-95B-A7B-Preview-GGUF", "MXFP4_MOE",
                                       ("MXFP4_MOE",)),
                "nemochonk-nano-ud": ("unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF", "UD-Q4_K_XL", ("UD-Q4_K_XL",)),
                "nemochonk-nano-q6": ("zephel01/NemoChonk-Nano-95B-A7B-Preview-GGUF", "Q6_K-MXFP4", ("Q6_K-MXFP4",)),
                "nemochonk-nano-q4": ("zephel01/NemoChonk-Nano-95B-A7B-Preview-GGUF", "Q4_K-MXFP4", ("Q4_K-MXFP4",)),
                "nemochonk-nano-chips": ("Kujirachan/NemoChonk-Nano-95B-A7B-Preview-CHiPS-Abliterated-GGUF", "UD-Q4_K_XL",
                                         ("UD-Q4_K_XL", "UD-Q8_K_XL", "UD-Q3_K_XL", "UD-IQ3_XXS", "UD-Q2_K_XL",
                                          "UD-IQ2_XXS"))}
        for key, (repo, quant, quants) in want.items():
            m = A.MODELS[key]
            self.assertEqual((m["repo"], m["quant"], m["quants"], m["prefix"]), (repo, quant, quants, key), key)
            self.assertRegex(m["revision"], r"^[0-9a-f]{40}$", key)
            self.assertEqual(A.REVISIONS[repo], m["revision"], key)
            self.assertEqual((m["context"], m["pack_args"], m["env"]), (A.NEMOCHONK_CONTEXT, [], {}), key)
            self.assertEqual(m["sampling"], {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}, key)
            self.assertTrue(m["nvidia_only"] and m["one_gpu_why"], key)
            self.assertEqual(set(m["files_by_quant"]), set(quants), key)
            for q, files in m["files_by_quant"].items():
                names = [Path(f[0]).name for f in files]
                self.assertTrue(all(n.startswith(self.P) and n.endswith(".gguf") for n in names), (key, q))
                self.assertEqual(names, sorted(names), (key, q))          # (shard 1 first: the pack is made from it)
                self.assertTrue(all(len(f[2]) == 64 and f[1] > 10**9 for f in files), (key, q))   # (unsloth's 2nd shard: 3.9 GB)
                self.assertEqual(m["gb_by_quant"][q], -(-sum(f[1] for f in files) // 10**9), (key, q))
                self.assertIn(q, A.NEMOCHONK_EXPERTS_GB, (key, q))
                self.assertLess(A.NEMOCHONK_EXPERTS_GB[q], sum(f[1] for f in files) / 1e9, (key, q))
        self.assertEqual(A.MODELS["nemochonk-nano"]["model_name"], "nemochonk-nano-95b-a7b")
        self.assertEqual(A.MODELS["nemochonk-nano-unc"]["model_name"], "nemochonk-nano-95b-a7b-uncensored")
        # the file sizes (bytes): AtomicChat's IQ2_XXS 28.9 GB and Q4_K_M 59.1 GB, ggml-org's 37.0, lmstudio's 55.2
        size = {(k, q): sum(f[1] for f in fs) for k in want for q, fs in A.MODELS[k]["files_by_quant"].items()}
        self.assertEqual(size, {("nemochonk-nano", "IQ2_XXS"): 28946523744, ("nemochonk-nano", "Q4_K_M"): 59052890624,
                                ("nemochonk-nano-unc", "IQ2_XXS"): 28946523744,
                                ("nemochonk-nano-unc", "Q4_K_M"): 59052890656,
                                ("nemochonk-nano-ggml", "IQ2_M"): 37037981248,
                                ("nemochonk-nano-ggml", "MXFP4"): 59897383776,
                                ("nemochonk-nano-lms", "MXFP4_MOE"): 55182539680,
                                ("nemochonk-nano-ud", "UD-Q4_K_XL"): 53382844864,
                                ("nemochonk-nano-q6", "Q6_K-MXFP4"): 54159606464,
                                ("nemochonk-nano-q4", "Q4_K-MXFP4"): 53418823520,
                                ("nemochonk-nano-chips", "UD-Q4_K_XL"): 53382844864,
                                ("nemochonk-nano-chips", "UD-Q8_K_XL"): 58024759744,
                                ("nemochonk-nano-chips", "UD-Q3_K_XL"): 49906151968,
                                ("nemochonk-nano-chips", "UD-IQ3_XXS"): 41400149536,
                                ("nemochonk-nano-chips", "UD-Q2_K_XL"): 38325811744,
                                ("nemochonk-nano-chips", "UD-IQ2_XXS"): 26760020512})
        # AtomicChat's files: Mistral's template goes into the pack; the two others carry it
        self.assertEqual([bool(A.MODELS[k].get("chat_template")) for k in want], [True, True] + [False] * 6)
        # zephel01's two files: one repo, one pinned commit (the imatrix remake, 2026-12-22)
        self.assertEqual(A.MODELS["nemochonk-nano-q6"]["revision"], A.MODELS["nemochonk-nano-q4"]["revision"])

    def test_chips(self):
        # Kujirachan's: unsloth's UD-Q4_K_XL with 62 tensors rewritten - the same shard sizes, other bytes; a name of
        # its own; every quant sets up (its config without the "ud-", the GGUF's own template kept)
        c, u = (A.NEMOCHONK_FILES[k]["UD-Q4_K_XL"] for k in ("nemochonk-nano-chips", "nemochonk-nano-ud"))
        self.assertEqual([f[1] for f in c], [f[1] for f in u])
        self.assertFalse({f[2] for f in c} & {f[2] for f in u})
        for q, fs in A.NEMOCHONK_FILES["nemochonk-nano-chips"].items():
            self.assertTrue(all(f[0].endswith(".gguf") and f"-CHiPS-Abliterated-{q}" in f[0] for f in fs), q)
            with tempfile.TemporaryDirectory() as d:
                _, mdir, pack, got, warns, said = self.run_setup(Path(d), "nemochonk-nano-chips", q, 121.0)
                self.assertTrue((mdir / Path(fs[0][0]).name).exists(), q)
                self.assertEqual((pack / "tokenizer" / "chat_template.jinja").read_text(), "the GGUF's", q)
            self.assertEqual(got["model_name"], "nemochonk-nano-95b-a7b-chips-abliterated", q)
            self.assertEqual((got["env"], warns), ({"STRATA_GLM_RAM_GB": "60"}, []), q)
            self.assertNotIn("simplified chat template", said, q)

    def test_glm54(self):
        for key, repo in (("glm54", "AtomicChat/GLM-5.4-GSQ-RCO-GGUF"), ("glm54-unc", "AtomicChat/GLM-5.4-Uncensored-GSQ-RCO-GGUF")):
            m = A.MODELS[key]
            self.assertEqual((m["repo"], m["quant"], m["gb"], m["context"]), (repo, "IQ1_M", 185, 32768))
            self.assertEqual(len(m["revision"]), 40)
            fs = m["files_by_quant"]["IQ1_M"]
            self.assertEqual(len(fs), 5)
            self.assertTrue(all(len(f[2]) == 64 for f in fs))
            self.assertEqual(m["env"]["STRATA_GLM_TAIL_SKIP"], "3")
            self.assertLess(int(m["env"]["STRATA_GLM_KV_MIN"]), m["context"])   # (else the KV stays fixed)
        # the same sizes, no shard in common (the edited tensors are in every one)
        p, u = (A.GLM54_FILES[k]["IQ1_M"] for k in ("glm54", "glm54-unc"))
        self.assertEqual([f[1] for f in p], [f[1] for f in u])
        self.assertFalse({f[2] for f in p} & {f[2] for f in u})

    def test_ling33(self):
        m = A.MODELS["ling33"]
        self.assertEqual((m["repo"], m["quant"], m["gb"], m["context"]), ("Xylolabs/Ling-3.3-flash-GGUF", "IQ2_M", 195, 65536))
        self.assertEqual((len(m["revision"]), m["revision"]), (40, A.LING33_MMPROJ["revision"]))
        fs = m["files_by_quant"]["IQ2_M"]
        self.assertEqual(len(fs), 5)
        self.assertTrue(all(len(f[2]) == 64 for f in (*fs, A.LING33_MMPROJ["file"])))
        self.assertTrue(m["nvidia_only"] and m["one_gpu_why"])

    def test_flash(self):
        m = A.MODELS["nemochonk-flash"]
        self.assertEqual(A.NEMOCHONK_FLASH_KEYS, ("nemochonk-flash",))
        self.assertNotIn("nemochonk-flash", A.NEMOCHONK_KEYS)
        self.assertEqual((m["quant"], m["quants"], m["context"]), ("IQ2_XXS", ("IQ2_XXS", "IQ2_XS"), A.NEMOCHONK_CONTEXT))
        self.assertEqual({q: sum(f[1] for f in fs) for q, fs in m["files_by_quant"].items()},
                         {"IQ2_XXS": 124707234752, "IQ2_XS": 138198233120})
        for q, fs in m["files_by_quant"].items():
            self.assertTrue(all(f[0].startswith(q + "/") and len(f[2]) == 64 for f in fs))
            self.assertEqual([f"-{i:05d}-of-{len(fs):05d}." in f[0] for i, f in enumerate(fs, 1)], [True] * len(fs))
            self.assertLess(A.NEMOCHONK_FLASH_EXPERTS_GB[q], sum(f[1] for f in fs) / 1e9)
        # the RAM tier: V4.1's margin, at most every expert
        self.assertEqual([A.nemochonk_flash_ram_tier(r, 112.6) for r in (96, 121, 192)], [62, 87, 113])
        self.assertEqual(A.VISION_VOCAB_ARCH["nemochonk-flash"][1]["embedding_length"], 5632)
        self.assertEqual(len(A.NEMOCHONK_FLASH_MMPROJ["file"][2]), 64)
        # (its GGUF has no chat template: Mistral's is written; a second run leaves it)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(A.S, "ok"), mock.patch.object(A.S, "warn") as warn:
            (Path(d) / "tokenizer").mkdir()
            self.assertTrue(A.template_step(Path(d), m["chat_template"], m["title"]))
            self.assertFalse(A.template_step(Path(d), m["chat_template"], m["title"]))
            self.assertEqual((Path(d) / "tokenizer" / "chat_template.jinja").read_bytes(), A.NEMOCHONK_TEMPLATE.read_bytes())
            warn.assert_not_called()

    def test_a_pack_of_another_file_is_seen(self):
        # zephel01's Q6_K-MXFP4 was remade in its folder under new names: a pack of the old shards must not be reused
        with tempfile.TemporaryDirectory() as d:
            pack = Path(d) / "pack"
            self.assertFalse(A.pack_source_differs(pack, "x.gguf"))          # (no pack: nothing to compare)
            pack.mkdir()
            (pack / "index.txt").write_text("# strata pack index v3 -- generated by tools/iq_pack.py (native experts) "
                                            "from " + self.P + "Q6_K-MXFP4-54G-00001-of-00002.gguf\n")
            self.assertTrue(A.pack_source_differs(pack, self.P + "Q6_K-MXFP4-imat-54G-00001-of-00002.gguf"))
            self.assertFalse(A.pack_source_differs(pack, self.P + "Q6_K-MXFP4-54G-00001-of-00002.gguf"))
            (pack / "index.txt").write_text("# strata pack index v2\n")
            self.assertFalse(A.pack_source_differs(pack, "x.gguf"))

    def test_the_download_urls_are_pinned(self):
        m = A.MODELS["nemochonk-nano"]
        path = m["files_by_quant"]["Q4_K_M"][0][0]
        self.assertEqual(path, self.P + "Q4_K_M/" + self.P + "Q4_K_M-00001-of-00002.gguf")
        self.assertEqual(A.hf_file(m["repo"], path), "https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-GGUF/"
                         "resolve/00da9f5e09de51131679705f0e655ecf7e0412be/" + path)

    def test_the_context_is_one_constant(self):
        self.assertEqual(A.NEMOCHONK_CONTEXT, 131072)   # (the context the server was measured at: change it there)
        self.assertEqual({A.MODELS[k]["context"] for k in A.NEMOCHONK_KEYS}, {A.NEMOCHONK_CONTEXT})
        # (the places that spell the number out, which a new value must reach too: the help text, the manuals)
        self.assertIn(f"a {A.NEMOCHONK_CONTEXT:,}-token context in this version", " ".join(A.__doc__.split()))
        for page in ("MANUAL.md", "MANUAL.ja.md"):
            text = (A.ROOT / "docs" / page).read_text(encoding="utf-8")
            self.assertIn(f"`--max-context {A.NEMOCHONK_CONTEXT}`", text, page)

    def test_the_ram_tier(self):
        self.assertEqual([A.nemochonk_ram_tier(r) for r in (32, 48, 64, 94, 96, 121, 128, 256)],
                         [20, 30, 46, 60, 60, 60, 60, 60])
        self.assertGreaterEqual(60, max(A.NEMOCHONK_EXPERTS_GB.values()))   # (the cap holds every expert of any file)

    def test_the_mistral_template_is_shipped(self):
        src = A.NEMOCHONK_TEMPLATE.read_text(encoding="utf-8")
        for mark in ("[SYSTEM_PROMPT]", "[TOOL_CALLS]", "[ARGS]", "[INST]", "[MODEL_SETTINGS]", "[THINK]"):
            self.assertIn(mark, src)

    def test_template_step(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(A.S, "ok"), mock.patch.object(A.S, "warn") as warn:
            pack = Path(d) / "pack"
            (pack / "tokenizer").mkdir(parents=True)
            tpl = pack / "tokenizer" / "chat_template.jinja"
            tpl.write_text("simplified")
            self.assertTrue(A.template_step(pack, A.NEMOCHONK_TEMPLATE, "NemoChonk-Nano"))
            self.assertEqual(tpl.read_bytes(), A.NEMOCHONK_TEMPLATE.read_bytes())
            self.assertEqual((pack / "tokenizer" / "chat_template.gguf.jinja").read_text(), "simplified")
            self.assertFalse(A.template_step(pack, A.NEMOCHONK_TEMPLATE, "NemoChonk-Nano"))   # (again: nothing to do)
            tpl.write_text("edited by hand")
            self.assertTrue(A.template_step(pack, A.NEMOCHONK_TEMPLATE, "NemoChonk-Nano"))
            self.assertEqual((pack / "tokenizer" / "chat_template.gguf.jinja").read_text(), "simplified")  # (the GGUF's stays)
            warn.assert_not_called()
            self.assertFalse(A.template_step(pack, Path(d) / "none.jinja", "NemoChonk-Nano"))   # (no source: left alone)
            self.assertEqual(tpl.read_bytes(), A.NEMOCHONK_TEMPLATE.read_bytes())
            warn.assert_called_once()

    def run_setup(self, d: Path, key: str, quant: str | None, ram: float, extra=(), gpu=None):
        """main() for a nemochonk model with a plain mirror of its repo under <d>/data and its pack made: no build, no
        network.  -> (the mirror, the quant's setup folder, the pack, the config, the warnings)"""
        m = A.MODELS[key]
        q = quant or m["quant"]
        data = d / "data"
        flat = data / "models" / m["repo"]
        for f in m["files_by_quant"][q]:
            (flat / f[0]).parent.mkdir(parents=True, exist_ok=True)
            (flat / f[0]).write_bytes(Path(f[0]).name.encode())
        pack = flat / q / "pack"
        (pack / "tokenizer").mkdir(parents=True)
        (pack / "native_experts.txt").write_text("x")
        (pack / "tokenizer" / "chat_template.jinja").write_text("the GGUF's")
        tune = Namespace(gpu_tune=mock.Mock())
        argv = ["abyss_setup.py", "--model", key, "--data-dir", str(data), *(["--quant", quant] if quant else []), *extra]
        pats = [mock.patch.object(sys, "argv", argv), mock.patch.object(A, "ROOT", d),
                mock.patch.dict(sys.modules, {"abyss": tune}),
                mock.patch.object(A.S, "gpu_info", return_value=gpu or self.GPU),
                mock.patch.object(A.S, "ram_gb", return_value=ram),
                mock.patch.object(A, "use_prebuilt", return_value=False), mock.patch.object(A, "build_engine"),
                mock.patch.object(A.S, "pip_install"), mock.patch.object(A.S, "llama_cpp_reasons", return_value=[]),
                mock.patch.object(A, "quant_files", side_effect=AssertionError("pinned: no file list")),
                mock.patch.object(A, "verified", return_value=True), mock.patch.object(A.S, "check_shards"),
                mock.patch.object(A.S, "download", side_effect=Hy4.no_fetch),
                mock.patch.object(A.S, "ask", side_effect=AssertionError("nothing to ask")),
                mock.patch.object(A.S, "run", side_effect=AssertionError("the pack is there")),
                mock.patch.object(A, "make_tools"), mock.patch.object(A.S, "step"), mock.patch.object(A.S, "say"),
                mock.patch.object(A.S, "ok")]
        with contextlib.ExitStack() as st:
            for pt in pats:
                st.enter_context(pt)
            warn = st.enter_context(mock.patch.object(A.S, "warn"))
            self.vis = st.enter_context(mock.patch.object(A, "vision_sv_step"))   # (the images step: its own tests)
            say = A.S.say
            self.assertEqual(A.main(), 0)
            said = " ".join(str(c.args[0]) for c in say.call_args_list if c.args)
        name = f"abyss-{key}-{q.lower().removeprefix('ud-')}.json" if key in ("nemochonk-nano-ud", "nemochonk-nano-chips") else \
            f"abyss-{key}-{q.lower()}.json"
        return flat, flat / q, pack, json.loads((d / name).read_text(encoding="utf-8")), \
            [c.args[0] for c in warn.call_args_list], said

    def test_two_shards_in_a_folder(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            flat, mdir, pack, got, warns, said = self.run_setup(d, "nemochonk-nano", "Q4_K_M", 121.0)
            for f in A.MODELS["nemochonk-nano"]["files_by_quant"]["Q4_K_M"]:
                # (beside the pack's folder under its own name: the engine opens <pack>/../<shard 1>)
                self.assertTrue((mdir / Path(f[0]).name).samefile(flat / f[0]))
            self.assertEqual((pack / "tokenizer" / "chat_template.jinja").read_bytes(), A.NEMOCHONK_TEMPLATE.read_bytes())
            self.assertEqual((pack / "tokenizer" / "chat_template.gguf.jinja").read_text(), "the GGUF's")
            self.assertTrue((d / "run-abyss-nemochonk-nano-q4_k_m.sh").exists())
        self.assertEqual(got["args"], ["--glm-pack", str(pack), "--max-context", str(A.NEMOCHONK_CONTEXT),
                                       "--prefill", "auto"])
        self.assertEqual((got["model_name"], got["port"]), ("nemochonk-nano-95b-a7b", 8082))
        self.assertEqual(got["sampling"], {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005})
        self.assertEqual(got["env"], {"STRATA_GLM_RAM_GB": "60"})   # (a 121 GB box: 60, never the generic 87)
        self.assertEqual(warns, [])
        self.assertIn("Mistral 5 Ecosystem Open-Weight License", said)
        self.assertIn("simplified chat template", said)

    def test_one_file_at_the_top_level_keeps_its_template(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            flat, mdir, pack, got, warns, said = self.run_setup(d, "nemochonk-nano-ggml", None, 64.0)
            name = self.P + "IQ2_M.gguf"
            self.assertTrue((mdir / name).samefile(flat / name))
            self.assertEqual((pack / "tokenizer" / "chat_template.jinja").read_text(), "the GGUF's")
            self.assertFalse((pack / "tokenizer" / "chat_template.gguf.jinja").exists())
        self.assertEqual(got["args"][2:4], ["--max-context", str(A.NEMOCHONK_CONTEXT)])
        self.assertEqual(got["env"], {"STRATA_GLM_RAM_GB": "46"})
        self.assertEqual(warns, [])
        self.assertIn("Mistral 5 Ecosystem Open-Weight License", said)
        self.assertNotIn("simplified chat template", said)

    def test_the_default_quant_and_the_uncensored_name(self):
        with tempfile.TemporaryDirectory() as d:
            _, _, _, got, _, said = self.run_setup(Path(d), "nemochonk-nano-unc", None, 96.0)
        self.assertEqual(got["model_name"], "nemochonk-nano-95b-a7b-uncensored")   # (abyss-nemochonk-nano-unc-iq2_xxs.json)
        self.assertEqual(self.vis.call_count, 1)   # (images on every key: unsloth's mmproj)
        self.assertEqual(self.vis.call_args.args[7:9], (A.NEMOCHONK_MMPROJ, "nemochonk"))
        self.assertIn("images too", said)

    def test_every_key_sets_up_images(self):
        # the images step: shard 1 (the vocabulary's source), the pack, the pinned mmproj, llama.cpp's default cap
        with tempfile.TemporaryDirectory() as d:
            flat, mdir, pack, got, warns, said = self.run_setup(Path(d), "nemochonk-nano-ud", None, 121.0)
            first = Path(A.MODELS["nemochonk-nano-ud"]["files_by_quant"]["UD-Q4_K_XL"][0][0]).name
            self.assertEqual(self.vis.call_count, 1)
            self.assertEqual(self.vis.call_args.args[2:4], (mdir / first, pack))
            self.assertEqual(self.vis.call_args.args[7:], (A.NEMOCHONK_MMPROJ, "nemochonk", "NemoChonk-Nano",
                                                           {"max_tokens": 2116}))
        self.assertIn("images too", said)
        self.assertNotIn("text only", said)
        # the other keys too: their own first file for the vocabulary, their own pack, unsloth's mmproj
        for key in A.NEMOCHONK_KEYS:
            with tempfile.TemporaryDirectory() as d:
                flat, mdir, pack, got, warns, said = self.run_setup(Path(d), key, None, 121.0)
                m = A.MODELS[key]
                first = Path(m["files_by_quant"][m["quant"]][0][0]).name
                self.assertEqual(self.vis.call_count, 1, key)
                self.assertEqual(self.vis.call_args.args[2:4], (mdir / first, pack), key)
                self.assertEqual(self.vis.call_args.args[7:9], (A.NEMOCHONK_MMPROJ, "nemochonk"), key)
                self.assertEqual(self.vis.call_args.args[10], {"max_tokens": 2116}, key)
            self.assertIn("images too", said, key)

    def test_the_image_encoder_pin(self):
        pin, m = A.NEMOCHONK_MMPROJ, A.MODELS["nemochonk-nano-ud"]
        self.assertEqual(A.NEMOCHONK_VISION_KEYS, A.NEMOCHONK_KEYS)   # (one tower: every key reads unsloth's rows)
        self.assertEqual((pin["repo"], pin["revision"]), (m["repo"], m["revision"]))   # (the commit the GGUFs are pinned to)
        self.assertEqual(pin["file"], ("mmproj-BF16.gguf", 3375479264,
                                       "6bbdcc3e5c69bc909d19fbd9f7eaaf35096018354398ec723198d932b0b1087b"))
        self.assertEqual(A.NEMOCHONK_IMAGE_TOKENS, 46 * 46)
        # (the pinned llama.cpp does not know arch nemochonk: a stand-in vocabulary of the model's width)
        self.assertEqual(A.VISION_VOCAB_ARCH["nemochonk"][0], "llama")
        self.assertEqual(A.VISION_VOCAB_ARCH["nemochonk"][1]["embedding_length"], 3072)
        src = Path(A.__file__).read_text(encoding="utf-8")
        self.assertIn("if a.model in NEMOCHONK_VISION_KEYS:   # (strata-vision", src)
        root = Path(A.__file__).parent.parent
        self.assertIn("nemochonkv_patch.py", (root / "abyss.py").read_text(encoding="utf-8"))

    def test_the_patch_is_anchored_and_idempotent(self):
        # tools/vision/nemochonkv_patch.py on stand-ins for the four files: each edit once, a second run changes
        # nothing, a file without its anchor is refused and nothing of it is written
        import importlib.util
        spec = importlib.util.spec_from_file_location("nemochonkv_patch",
                                                      Path(A.__file__).parent / "vision" / "nemochonkv_patch.py")
        P = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(P)
        files = {"clip-model.h": (P.H_OLD, P.H_NEW), "clip.cpp": (P.C_OLD, P.C_NEW), "mtmd.cpp": (P.M_OLD, P.M_NEW),
                 "mtmd-image.cpp": (P.I_OLD, P.I_NEW)}
        with tempfile.TemporaryDirectory() as t:
            mtmd = Path(t) / "tools" / "mtmd"
            mtmd.mkdir(parents=True)
            for name, (old, _) in files.items():
                (mtmd / name).write_text("// before\n" + old + "\n// after\n", encoding="utf-8")
            with mock.patch("builtins.print"):
                self.assertEqual(P.main(["x", t]), 0)
                once = {name: (mtmd / name).read_text(encoding="utf-8") for name in files}
                self.assertEqual(P.main(["x", t]), 0)
            for name, (old, new) in files.items():
                self.assertEqual((mtmd / name).read_text(encoding="utf-8"), once[name], name)
                self.assertEqual(once[name], "// before\n" + new + "\n// after\n", name)
            for line in ("hparams.image_resize_opencv = true;", "std::min(nc_side * nc_side, 46 * 46)",
                         'nc_algo == "bicubic_opencv"', "hparams.set_limit_image_tokens(8, 1024);"):
                self.assertEqual(once["clip.cpp"].count(line), 1, line)
            self.assertIn("return nemochonkv_preprocess(hparams, img);", once["mtmd-image.cpp"])
            self.assertIn("constexpr float a = -0.75f;", once["mtmd-image.cpp"])
            (mtmd / "mtmd.cpp").write_text("nothing here\n", encoding="utf-8")
            with self.assertRaises(SystemExit):
                P.main(["x", t])
            self.assertEqual((mtmd / "mtmd.cpp").read_text(encoding="utf-8"), "nothing here\n")

    def test_a_longer_context_is_held_to_the_engines(self):
        with tempfile.TemporaryDirectory() as d:
            _, _, _, got, warns, _ = self.run_setup(Path(d), "nemochonk-nano-lms", None, 96.0, ("--context", "524288"))
        self.assertEqual(got["args"][2:4], ["--max-context", str(A.NEMOCHONK_CONTEXT_MAX)])
        self.assertEqual(len(warns), 1)
        self.assertIn("the context the server was measured at", warns[0])
        self.assertNotIn("DSA indexer", warns[0])
        # (up to the longest measured context --context is taken as given, without a warning)
        self.assertEqual((A.NEMOCHONK_CONTEXT, A.NEMOCHONK_CONTEXT_MAX), (131072, 262144))
        with tempfile.TemporaryDirectory() as d:
            _, _, _, got, warns, _ = self.run_setup(Path(d), "nemochonk-nano-lms", None, 96.0, ("--context", "262144"))
        self.assertEqual(got["args"][2:4], ["--max-context", "262144"])
        self.assertEqual(warns, [])

    def test_small_pcs_are_warned(self):
        gpu = dict(self.GPU, name="RTX 4080", vram_gb=16.0, arch="89")
        with tempfile.TemporaryDirectory() as d:
            _, _, _, got, warns, _ = self.run_setup(Path(d), "nemochonk-nano", "Q4_K_M", 32.0, gpu=gpu)
        self.assertEqual(got["env"], {"STRATA_GLM_RAM_GB": "20"})
        self.assertTrue(any("32 GB GPU only" in w for w in warns), warns)
        self.assertTrue(any("read from the SSD" in w and "--quant IQ2_XXS" in w for w in warns), warns)

    def test_nvidia_only(self):
        for key in A.NEMOCHONK_KEYS:
            argv = ["abyss_setup.py", "--model", key, "--backend", "hip"]
            with mock.patch.object(sys, "argv", argv), mock.patch.object(A.S, "say"), mock.patch.object(A.S, "step"), \
                    mock.patch.object(A, "hip_engine", side_effect=AssertionError("no ROCm step")), \
                    mock.patch.object(A.S, "fail", side_effect=SystemExit) as fail, self.assertRaises(SystemExit):
                A.main()
            self.assertIn("NemoChonk-Nano runs on NVIDIA GPUs only", fail.call_args.args[0])
            self.assertNotIn("without the memory", fail.call_args.args[1])

    def test_only_its_own_quants(self):
        argv = ["abyss_setup.py", "--model", "nemochonk-nano-ggml", "--quant", "Q4_K_M"]
        with mock.patch.object(sys, "argv", argv), self.assertRaises(SystemExit), \
                mock.patch.object(A.argparse.ArgumentParser, "error", side_effect=SystemExit) as err:
            A.main()
        self.assertIn("IQ2_M", err.call_args.args[0])


class Inkling2Small(unittest.TestCase):
    """--model inkling2small (peasantsmith's Inkling-2-Small IQ2_XXS-mix, 4 shards at the repo's top level, pinned to a
    commit): the entry, the pinned files (no file list asked for; the downloads at the commit), a plain mirror linked,
    the config (64K, RAM - 34 GB, the model's sampling), NVIDIA only, one GPU."""
    SHARDS = [f"Inkling-2-Small-IQ2_XXS-mix-0000{i}-of-00004.gguf" for i in range(1, 5)]

    def test_the_entry(self):
        m = A.MODELS["inkling2small"]
        self.assertEqual((m["repo"], m["quant"], m["quants"], m["folder"], m["revision"]),
                         ("peasantsmith/Inkling-2-Small-GGUF", "IQ2_XXS-mix", ("IQ2_XXS-mix",), "",
                          "929dc580eef5d7bbf32c53bcbce1c2280813f3c7"))
        self.assertEqual([f[0] for f in m["files"]], self.SHARDS)
        self.assertEqual(sum(f[1] for f in m["files"]), 150_012_050_176)
        self.assertTrue(all(len(f[2]) == 64 for f in m["files"]))
        self.assertEqual((m["prefix"], m["pack_args"], m["sampling"]), ("inkling2small", [], {"temperature": 1.0, "top_p": 1.0}))
        self.assertTrue(m["nvidia_only"])

    def test_the_download_url_is_pinned(self):
        self.assertEqual(A.hf_file("peasantsmith/Inkling-2-Small-GGUF", self.SHARDS[0]),
                         "https://huggingface.co/peasantsmith/Inkling-2-Small-GGUF/resolve/"
                         "929dc580eef5d7bbf32c53bcbce1c2280813f3c7/" + self.SHARDS[0])
        self.assertEqual(A.hf_file("unsloth/Inkling-2-Mini-GGUF", "x.gguf"),
                         "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/x.gguf")

    def test_the_local_mirror_and_the_config(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            data = d / "data"
            flat = data / "models" / "peasantsmith" / "Inkling-2-Small-GGUF"
            flat.mkdir(parents=True)
            for p in self.SHARDS:
                (flat / p).write_bytes(p.encode())
            pack = flat / "IQ2_XXS-mix" / "pack"
            (pack / "tokenizer").mkdir(parents=True)
            (pack / "native_experts.txt").write_text("x")
            (pack / "tokenizer" / "chat_template.jinja").write_text("x")
            gpu = {"index": 0, "name": "RTX 5090", "vram_gb": 32.0, "arch": "120", "count": 1}
            tune = Namespace(gpu_tune=mock.Mock())
            pats = [mock.patch.object(sys, "argv", ["abyss_setup.py", "--model", "inkling2small", "--data-dir", str(data)]),
                    mock.patch.object(A, "ROOT", d), mock.patch.dict(sys.modules, {"abyss": tune}),
                    mock.patch.object(A.S, "gpu_info", return_value=gpu), mock.patch.object(A.S, "ram_gb", return_value=123.0),
                    mock.patch.object(A, "use_prebuilt", return_value=False), mock.patch.object(A, "build_engine"),
                    mock.patch.object(A.S, "pip_install"), mock.patch.object(A.S, "llama_cpp_reasons", return_value=[]),
                    mock.patch.object(A, "quant_files", side_effect=AssertionError("pinned: no file list")),
                    mock.patch.object(A, "verified", return_value=True), mock.patch.object(A.S, "check_shards"),
                    mock.patch.object(A.S, "download", side_effect=Hy4.no_fetch),
                    mock.patch.object(A.S, "ask", side_effect=AssertionError("nothing to ask")),
                    mock.patch.object(A.S, "run", side_effect=AssertionError("the pack is there")),
                    mock.patch.object(A, "make_tools"), mock.patch.object(A.S, "step"), mock.patch.object(A.S, "say"),
                    mock.patch.object(A.S, "ok"), mock.patch.object(A.S, "warn")]
            with contextlib.ExitStack() as st:
                for pt in pats:
                    st.enter_context(pt)
                self.assertEqual(A.main(), 0)
            for p in self.SHARDS:
                self.assertTrue((flat / "IQ2_XXS-mix" / p).samefile(flat / p))
            got = json.loads((d / "abyss-inkling2small-iq2_xxs-mix.json").read_text(encoding="utf-8"))
        self.assertEqual(got["args"][:4], ["--glm-pack", str(pack), "--max-context", "65536"])
        self.assertEqual((got["model_name"], got["sampling"]), ("inkling-2-small", {"temperature": 1.0, "top_p": 1.0}))
        self.assertEqual(got["env"]["STRATA_GLM_RAM_GB"], "89")

    def test_nvidia_only(self):
        argv = ["abyss_setup.py", "--model", "inkling2small", "--backend", "hip"]
        with mock.patch.object(sys, "argv", argv), mock.patch.object(A.S, "say"), mock.patch.object(A.S, "step"), \
                mock.patch.object(A, "hip_engine", side_effect=AssertionError("no ROCm step")), \
                mock.patch.object(A.S, "fail", side_effect=SystemExit) as fail, self.assertRaises(SystemExit):
            A.main()
        self.assertIn("Inkling 2 Small runs on NVIDIA GPUs only", fail.call_args.args[0])


class InklingMiniIQ4NL(unittest.TestCase):
    """--model inkling2mini --quant IQ4_NL (v1.3.230): ggml-org's file from its own repo at the pinned commit (no file
    list asked for), a plain mirror linked, the config (the Mini's name and sampling); the default stays unsloth's."""
    FILE = "Inkling-2-Mini-IQ4_NL.gguf"
    REV = "0bdc580634ceac4c4d921f452777bf44228de9af"

    def test_the_entry_and_the_pinned_url(self):
        m = A.MODELS["inkling2mini"]
        self.assertEqual((m["repo"], m["quant"]), ("unsloth/Inkling-2-Mini-GGUF", "UD-Q4_K_XL"))
        self.assertIn("IQ4_NL", m["quants"])
        r = m["quant_repo"]["IQ4_NL"]
        self.assertEqual((r["repo"], r["revision"]), ("ggml-org/Inkling-2-Mini-GGUF", self.REV))
        self.assertEqual([(f[0], f[1]) for f in r["files"]], [(self.FILE, 17627940768)])
        self.assertEqual(len(r["files"][0][2]), 64)
        self.assertEqual(A.hf_file("ggml-org/Inkling-2-Mini-GGUF", self.FILE),
                         f"https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/resolve/{self.REV}/{self.FILE}")
        self.assertEqual(A.hf_file("unsloth/Inkling-2-Mini-GGUF", "x.gguf"),
                         "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/x.gguf")

    def test_the_local_mirror_and_the_config(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            data = d / "data"
            flat = data / "models" / "ggml-org" / "Inkling-2-Mini-GGUF"
            flat.mkdir(parents=True)
            (flat / self.FILE).write_bytes(b"GGUF")
            pack = flat / "IQ4_NL" / "pack"
            (pack / "tokenizer").mkdir(parents=True)
            (pack / "native_experts.txt").write_text("x")
            (pack / "tokenizer" / "chat_template.jinja").write_text("x")
            gpu = {"index": 0, "name": "RTX 5090", "vram_gb": 32.0, "arch": "120", "count": 1}
            tune = Namespace(gpu_tune=mock.Mock())
            argv = ["abyss_setup.py", "--model", "inkling2mini", "--quant", "IQ4_NL", "--data-dir", str(data)]
            pats = [mock.patch.object(sys, "argv", argv),
                    mock.patch.object(A, "ROOT", d), mock.patch.dict(sys.modules, {"abyss": tune}),
                    mock.patch.object(A.S, "gpu_info", return_value=gpu), mock.patch.object(A.S, "ram_gb", return_value=123.0),
                    mock.patch.object(A, "use_prebuilt", return_value=False), mock.patch.object(A, "build_engine"),
                    mock.patch.object(A.S, "pip_install"), mock.patch.object(A.S, "llama_cpp_reasons", return_value=[]),
                    mock.patch.object(A, "quant_files", side_effect=AssertionError("pinned: no file list")),
                    mock.patch.object(A, "verified", return_value=True), mock.patch.object(A.S, "check_shards"),
                    mock.patch.object(A.S, "download", side_effect=Hy4.no_fetch),
                    mock.patch.object(A.S, "ask", side_effect=AssertionError("nothing to ask")),
                    mock.patch.object(A.S, "run", side_effect=AssertionError("the pack is there")),
                    mock.patch.object(A, "make_tools"), mock.patch.object(A.S, "step"), mock.patch.object(A.S, "say"),
                    mock.patch.object(A.S, "ok"), mock.patch.object(A.S, "warn")]
            with contextlib.ExitStack() as st:
                for pt in pats:
                    st.enter_context(pt)
                self.assertEqual(A.main(), 0)
            self.assertTrue((flat / "IQ4_NL" / self.FILE).samefile(flat / self.FILE))
            got = json.loads((d / "abyss-inkling2mini-iq4_nl.json").read_text(encoding="utf-8"))
        self.assertEqual(got["args"][:2], ["--glm-pack", str(pack)])
        self.assertEqual((got["model_name"], got["sampling"]), ("inkling-2-mini", {"temperature": 1.0, "top_k": 50}))


class Gemma4(unittest.TestCase):
    """--model gemma4 (unsloth's Gemma 4 26B-A4B-it GGUFs, one file a quant at the repo's top level, pinned to a commit):
    the entry, the pinned file of each quant (no file list asked for), the default UD-Q4_K_XL and --quant Q8_0 through a
    plain mirror, the config (the context by VRAM, the generic RAM tier, the card's sampling), NVIDIA only, one GPU."""
    REV = "c099eb48e663fd284577b04978a94ffccb261841"

    def test_the_entry(self):
        m = A.MODELS["gemma4"]
        self.assertEqual((m["repo"], m["quant"], m["revision"], m["folder"]),
                         ("unsloth/gemma-4-26B-A4B-it-GGUF", "UD-Q4_K_XL", self.REV, ""))
        self.assertEqual(m["quants"][:2], ("UD-Q4_K_XL", "Q8_0"))
        self.assertNotIn("MXFP4_MOE", m["quants"])
        self.assertEqual(m["files_by_quant"]["UD-Q4_K_XL"],
                         (("gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf", 17010980576,
                           "ef728c8e0c337fd1067b947af006e38a9ef2419e56feced4fd29b4bf0636e30c"),))
        self.assertEqual(m["files_by_quant"]["Q8_0"][0][1:], (26859861728,
                         "5f7cbd0f4564e84342fc34321a09acb54b1a3da9215124e5bf444baa6dda152c"))
        for q in m["quants"]:
            (f, n, h), = m["files_by_quant"][q]
            self.assertEqual((f, len(h), m["gb_by_quant"][q]), (f"gemma-4-26B-A4B-it-{q}.gguf", 64, -(-n // 10 ** 9)))
        self.assertEqual((m["model_name"], m["prefix"], m["pack_args"], m["sampling"]),
                         ("gemma-4-26b-a4b-it", "gemma4", [], {"temperature": 1.0, "top_p": 0.95, "top_k": 64}))
        self.assertTrue(m["nvidia_only"])
        self.assertEqual(A.hf_file(m["repo"], "x.gguf"),
                         f"https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/{self.REV}/x.gguf")

    def test_context_by_vram(self):
        self.assertEqual([A.gemma4_context(v) for v in (8, 12, 16, 19.4, 20, 24, 32)],
                         [65536, 65536, 65536, 65536, 131072, 131072, 131072])

    def test_mtp_step(self):
        """the drafter: downloaded from the pinned commit, checked, linked beside the quant's GGUF"""
        with tempfile.TemporaryDirectory() as d:
            data = Path(d)
            flat = data / "models" / "unsloth" / "gemma-4-26B-A4B-it-GGUF"
            gguf = flat / "Q8_0" / "gemma-4-26B-A4B-it-Q8_0.gguf"
            gguf.parent.mkdir(parents=True)
            name = A.GEMMA4_MTP["file"][0]
            pin = {**A.GEMMA4_MTP, "file": (name, 3, "0" * 64)}
            with mock.patch.object(A, "GEMMA4_MTP", pin), mock.patch.object(A, "verified", return_value=True), \
                    mock.patch.object(A.S, "ok"), mock.patch.object(A.S, "say"), \
                    mock.patch.object(A.S, "download", side_effect=lambda u, p, n: p.write_bytes(b"mtp")) as dl:
                A.gemma4_mtp_step(data, gguf)
                A.gemma4_mtp_step(data, gguf)   # (there already: not fetched again)
            self.assertEqual(dl.call_count, 1)
            self.assertIn(self.REV, dl.call_args.args[0])
            self.assertEqual((gguf.parent / name).read_bytes(), b"mtp")

    def setup_run(self, argv, vram, ram, quant):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            data = d / "data"
            flat = data / "models" / "unsloth" / "gemma-4-26B-A4B-it-GGUF"
            flat.mkdir(parents=True)
            name = f"gemma-4-26B-A4B-it-{quant}.gguf"
            (flat / name).write_bytes(b"gemma")
            pack = flat / quant / "pack"
            (pack / "tokenizer").mkdir(parents=True)
            (pack / "native_experts.txt").write_text("x")
            (pack / "tokenizer" / "chat_template.jinja").write_text("x")
            gpu = {"index": 0, "name": "RTX 4080", "vram_gb": vram, "arch": "89", "count": 1}
            tune = Namespace(gpu_tune=mock.Mock())
            pats = [mock.patch.object(sys, "argv", ["abyss_setup.py", "--model", "gemma4", "--data-dir", str(data), *argv]),
                    mock.patch.object(A, "ROOT", d), mock.patch.dict(sys.modules, {"abyss": tune}),
                    mock.patch.object(A.S, "gpu_info", return_value=gpu), mock.patch.object(A.S, "ram_gb", return_value=ram),
                    mock.patch.object(A, "use_prebuilt", return_value=False), mock.patch.object(A, "build_engine"),
                    mock.patch.object(A.S, "pip_install"), mock.patch.object(A.S, "llama_cpp_reasons", return_value=[]),
                    mock.patch.object(A, "quant_files", side_effect=AssertionError("pinned: no file list")),
                    mock.patch.object(A, "verified", return_value=True), mock.patch.object(A.S, "check_shards"),
                    mock.patch.object(A.S, "download", side_effect=Hy4.no_fetch),
                    mock.patch.object(A.S, "ask", side_effect=AssertionError("nothing to ask")),
                    mock.patch.object(A.S, "run", side_effect=AssertionError("the pack is there")),
                    mock.patch.object(A, "make_tools"), mock.patch.object(A.S, "step"), mock.patch.object(A.S, "say"),
                    mock.patch.object(A.S, "ok"), mock.patch.object(A.S, "warn")]
            with contextlib.ExitStack() as st:
                for pt in pats:
                    st.enter_context(pt)
                mtp = st.enter_context(mock.patch.object(A, "gemma4_mtp_step"))
                vis = st.enter_context(mock.patch.object(A, "vision_sv_step"))
                self.assertEqual(A.main(), 0)
            self.assertTrue((flat / quant / name).samefile(flat / name))
            # the images step: the model's own GGUF, the pack, the pinned mmproj, 280 rows a picture
            self.assertEqual(mtp.call_args.args, (data, flat / quant / name))
            self.assertEqual(vis.call_count, 1)
            self.assertEqual(vis.call_args.args[2:4], (flat / quant / name, pack))
            self.assertEqual(vis.call_args.args[7:], (A.GEMMA4_MMPROJ, "gemma4", "Gemma 4 26B-A4B", {"max_tokens": 280}))
            got = json.loads((d / f"abyss-gemma4-{quant.lower().removeprefix('ud-')}.json").read_text(encoding="utf-8"))
        self.assertEqual(got["args"][:2], ["--glm-pack", str(pack)])
        self.assertEqual((got["model_name"], got["sampling"]),
                         ("gemma-4-26b-a4b-it", {"temperature": 1.0, "top_p": 0.95, "top_k": 64}))
        return got

    def test_default_on_16gb_64gb(self):
        got = self.setup_run([], 16.0, 64.0, "UD-Q4_K_XL")
        self.assertEqual(got["args"][2:4], ["--max-context", "65536"])
        self.assertEqual(got["env"]["STRATA_GLM_RAM_GB"], "46")   # (64 - 18, as the other small MoE rows)

    def test_q8_on_24gb_32gb(self):
        got = self.setup_run(["--quant", "Q8_0"], 24.0, 32.0, "Q8_0")
        self.assertEqual(got["args"][2:4], ["--max-context", "131072"])
        self.assertEqual(got["env"]["STRATA_GLM_RAM_GB"], "20")   # (32 - 12)

    def test_unknown_quant(self):
        with mock.patch.object(sys, "argv", ["abyss_setup.py", "--model", "gemma4", "--quant", "MXFP4_MOE"]), \
                mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            A.main()

    def test_nvidia_only(self):
        argv = ["abyss_setup.py", "--model", "gemma4", "--backend", "hip"]
        with mock.patch.object(sys, "argv", argv), mock.patch.object(A.S, "say"), mock.patch.object(A.S, "step"), \
                mock.patch.object(A, "hip_engine", side_effect=AssertionError("no ROCm step")), \
                mock.patch.object(A.S, "fail", side_effect=SystemExit) as fail, self.assertRaises(SystemExit):
            A.main()
        self.assertIn("Gemma 4 runs on NVIDIA GPUs only", fail.call_args.args[0])

    def test_the_image_encoder_pin(self):
        pin, m = A.GEMMA4_MMPROJ, A.MODELS["gemma4"]
        self.assertEqual((pin["repo"], pin["revision"]), (m["repo"], self.REV))   # (the commit the GGUFs are pinned to)
        self.assertEqual(pin["file"], ("mmproj-BF16.gguf", 1194828256,
                                       "41926ed5f1403cf5add23b0684992805ea6f97253096132e769e65646b8cef9d"))
        self.assertNotIn("text_only", m)
        self.assertNotIn("gemma4", A.VISION_VOCAB_ARCH)   # (the pinned llama.cpp knows gemma4: no stand-in vocabulary)
        src = Path(A.__file__).read_text(encoding="utf-8")
        self.assertIn('if a.model == "gemma4":   # (strata-vision', src)
        self.assertIn("gemma4: Gemma 4 26B-A4B (BETA, NVIDIA only, images too", src)
        root = Path(A.__file__).parent.parent
        self.assertIn("gemma4v_patch.py", (root / "abyss.py").read_text(encoding="utf-8"))

    def test_the_patch_is_anchored_and_idempotent(self):
        # tools/vision/gemma4v_patch.py on a stand-in clip.cpp: the three edits once, a second run changes nothing,
        # a file without the anchors is refused
        import importlib.util
        spec = importlib.util.spec_from_file_location("gemma4v_patch", Path(A.__file__).parent / "vision" / "gemma4v_patch.py")
        P = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(P)
        with tempfile.TemporaryDirectory() as t:
            clip = Path(t) / "tools" / "mtmd" / "clip.cpp"
            clip.parent.mkdir(parents=True)
            # (the case's lines as the pinned clip.cpp has them: OLD3 ends with the line OLD starts with)
            body = "case PROJECTOR_TYPE_GEMMA4V:\n{\n" + P.OLD3.rsplit("\n", 1)[0] + "\n" + P.OLD + "\n}\n" + P.OLD2 + "\n"
            self.assertEqual(body.count("RESIZE_ALGO_BICUBIC"), 1)
            clip.write_text(body, encoding="utf-8")
            with mock.patch("builtins.print"):
                self.assertEqual(P.main(["x", t]), 0)
                once = clip.read_text(encoding="utf-8")
                self.assertEqual(P.main(["x", t]), 0)
            self.assertEqual(clip.read_text(encoding="utf-8"), once)
            for line in ("hparams.ffn_op = FFN_GELU;", "hparams.image_resize_pad  = PAD_NONE;",
                         "hparams.set_limit_image_tokens(70, 280);"):
                self.assertEqual(once.count(line), 1, line)
            self.assertNotIn("set_limit_image_tokens(70, 1120)", once)
            clip.write_text("nothing here\n", encoding="utf-8")
            with self.assertRaises(SystemExit):
                P.main(["x", t])


class MuseGlimmer(unittest.TestCase):
    """--model muse-glimmer (unsloth's Muse-Glimmer-1.5-30B GGUFs, one file a quant at the repo's top level, pinned to a
    commit): the entry, the pinned file of each quant (the dflash- drafter and mmproj files beside them never fetched),
    the default UD-Q4_K_XL and --quant Q8_0 through a plain mirror, the config (the card's sampling), NVIDIA only."""
    REV = "29b3d2c34632b7d5f2df1a915c00cba1657d00b2"

    def test_the_entry(self):
        m = A.MODELS["muse-glimmer"]
        self.assertEqual((m["repo"], m["quant"], m["revision"], m["folder"], m["quants"]),
                         ("unsloth/Muse-Glimmer-1.5-30B-GGUF", "UD-Q4_K_XL", self.REV, "", ("UD-Q4_K_XL", "Q8_0")))
        self.assertEqual(m["files_by_quant"]["UD-Q4_K_XL"],
                         (("Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf", 15686273120,
                           "638bff03d01a73b9a6efb869f8044e629f42664e947d1fc41956cdc192d584fa"),))
        self.assertEqual(m["files_by_quant"]["Q8_0"],
                         (("Muse-Glimmer-1.5-30B-Q8_0.gguf", 29612982336,
                           "3ecb6a111c87cd1ebf51898b2f5472d2d4faeb639ca9dfa058d34fac19a3e77f"),))
        self.assertEqual(m["gb_by_quant"], {"UD-Q4_K_XL": 16, "Q8_0": 30})
        self.assertEqual((m["model_name"], m["prefix"], m["pack_args"], m["sampling"]),
                         ("muse-glimmer-1.5-30b", "muse-glimmer", [], {"temperature": 1.0, "top_p": 0.95, "top_k": 64}))
        self.assertTrue(m["nvidia_only"])
        self.assertEqual(A.hf_file(m["repo"], "x.gguf"),
                         f"https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/resolve/{self.REV}/x.gguf")

    def setup_run(self, argv, vram, ram, quant):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            data = d / "data"
            flat = data / "models" / "unsloth" / "Muse-Glimmer-1.5-30B-GGUF"
            flat.mkdir(parents=True)
            name = f"Muse-Glimmer-1.5-30B-{quant}.gguf"
            (flat / name).write_bytes(b"muse")
            pack = flat / quant / "pack"
            (pack / "tokenizer").mkdir(parents=True)
            (pack / "native_experts.txt").write_text("x")
            (pack / "tokenizer" / "chat_template.jinja").write_text("x")
            gpu = {"index": 0, "name": "RTX 4090", "vram_gb": vram, "arch": "89", "count": 1}
            tune = Namespace(gpu_tune=mock.Mock())
            pats = [mock.patch.object(sys, "argv", ["abyss_setup.py", "--model", "muse-glimmer", "--data-dir", str(data),
                                                    *argv]),
                    mock.patch.object(A, "ROOT", d), mock.patch.dict(sys.modules, {"abyss": tune}),
                    mock.patch.object(A.S, "gpu_info", return_value=gpu), mock.patch.object(A.S, "ram_gb", return_value=ram),
                    mock.patch.object(A, "use_prebuilt", return_value=False), mock.patch.object(A, "build_engine"),
                    mock.patch.object(A.S, "pip_install"), mock.patch.object(A.S, "llama_cpp_reasons", return_value=[]),
                    mock.patch.object(A, "quant_files", side_effect=AssertionError("pinned: no file list")),
                    mock.patch.object(A, "verified", return_value=True), mock.patch.object(A.S, "check_shards"),
                    mock.patch.object(A.S, "download", side_effect=Hy4.no_fetch),
                    mock.patch.object(A.S, "ask", side_effect=AssertionError("nothing to ask")),
                    mock.patch.object(A.S, "run", side_effect=AssertionError("the pack is there")),
                    mock.patch.object(A, "make_tools"), mock.patch.object(A.S, "step"), mock.patch.object(A.S, "say"),
                    mock.patch.object(A.S, "ok"), mock.patch.object(A.S, "warn")]
            with contextlib.ExitStack() as st:
                for pt in pats:
                    st.enter_context(pt)
                vis = st.enter_context(mock.patch.object(A, "vision_sv_step"))
                self.assertEqual(A.main(), 0)
            self.assertTrue((flat / quant / name).samefile(flat / name))
            # the images step: the model's GGUF, the pack, the pinned mmproj, 1,024 rows a picture; the encoder
            # resident only where the file, the encoder and the room for the context fit the GPU
            self.assertEqual(vis.call_count, 1)
            self.assertEqual(vis.call_args.args[2:4], (flat / quant / name, pack))
            self.assertEqual(vis.call_args.args[7:], (A.MUSE_MMPROJ, "muse", "Muse-Glimmer-1.5-30B", {"max_tokens": 1024}))
            self.resident = vis.call_args.kwargs["resident"]
            got = json.loads((d / f"abyss-muse-glimmer-{quant.lower().removeprefix('ud-')}.json")
                             .read_text(encoding="utf-8"))
        self.assertEqual(got["args"][:2], ["--glm-pack", str(pack)])
        self.assertEqual((got["model_name"], got["sampling"]),
                         ("muse-glimmer-1.5-30b", {"temperature": 1.0, "top_p": 0.95, "top_k": 64}))
        return got

    def test_default(self):
        got = self.setup_run([], 24.0, 64.0, "UD-Q4_K_XL")
        self.assertNotIn("STRATA_GLM_RAM_GB", got.get("env") or {})   # (the engine's own cap)
        self.assertFalse(self.resident)   # (15.7 GB + the encoder + the room: a 24 GB card would push FFN rows to RAM)

    def test_q8(self):
        self.setup_run(["--quant", "Q8_0"], 32.0, 64.0, "Q8_0")
        self.assertFalse(self.resident)   # (29.6 GB on a 32 GB card: the encoder on the CPU)

    def test_the_encoder_goes_to_the_cpu_on_a_small_card(self):
        self.setup_run([], 16.0, 64.0, "UD-Q4_K_XL")
        self.assertFalse(self.resident)
        self.setup_run([], 32.0, 64.0, "UD-Q4_K_XL")
        self.assertTrue(self.resident)
        self.setup_run(["--quant", "Q8_0"], 48.0, 64.0, "Q8_0")
        self.assertTrue(self.resident)

    def test_the_image_encoder_pin(self):
        pin, m = A.MUSE_MMPROJ, A.MODELS["muse-glimmer"]
        self.assertEqual((pin["repo"], pin["revision"]), (m["repo"], m["revision"]))   # (the commit the GGUFs are pinned to)
        self.assertEqual(pin["file"], ("mmproj-Muse-Glimmer-1.5-30B-BF16.gguf", 3852786720,
                                       "96ae317bb6741636efe642451abe709c223b6d435977b0ba3134e0483ad2f057"))
        self.assertNotIn("text_only", m)
        # (the pinned llama.cpp does not know the file's pre-tokenizer: a stand-in vocabulary of the model's width)
        self.assertEqual(A.VISION_VOCAB_ARCH["muse"][0], "llama")
        self.assertEqual(A.VISION_VOCAB_ARCH["muse"][1]["embedding_length"], 6656)
        src = Path(A.__file__).read_text(encoding="utf-8")
        self.assertIn('if a.model in MUSE_KEYS:   # (strata-vision', src)
        self.assertIn("muse-glimmer: Muse-Glimmer-1.5-30B (Meta's dense 30B; BETA, NVIDIA only, images too", src)
        root = Path(A.__file__).parent.parent
        self.assertIn("musev_patch.py", (root / "abyss.py").read_text(encoding="utf-8"))

    def test_the_patch_is_anchored_and_idempotent(self):
        # tools/vision/musev_patch.py on stand-in files: the edits once, a second run changes nothing, a file without
        # the anchors is refused
        import importlib.util
        spec = importlib.util.spec_from_file_location("musev_patch", Path(A.__file__).parent / "vision" / "musev_patch.py")
        P = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(P)
        with tempfile.TemporaryDirectory() as t:
            mtmd = Path(t) / "tools" / "mtmd"
            (mtmd / "models").mkdir(parents=True)
            files = {mtmd / "clip-impl.h": P.OLD_NAME + "\n    }\n}\n", mtmd / "clip.cpp": "{\n" + P.OLD_CAP + "\n}\n",
                     mtmd / "models" / "muse-glimmer.cpp": "{\n" + P.OLD_INP + "\n}\n"}
            for f, body in files.items():
                f.write_text(body, encoding="utf-8")
            with mock.patch("builtins.print"):
                self.assertEqual(P.main(["x", t]), 0)
                once = {f: f.read_text(encoding="utf-8") for f in files}
                self.assertEqual(P.main(["x", t]), 0)
            self.assertEqual({f: f.read_text(encoding="utf-8") for f in files}, once)
            self.assertEqual(once[mtmd / "clip-impl.h"].count('str == "muse-glimmer-1.5"'), 1)
            self.assertEqual(once[mtmd / "clip.cpp"].count("hparams.set_limit_image_tokens(1, 1024);"), 1)
            self.assertNotIn("set_limit_image_tokens(1, 4096)", once[mtmd / "clip.cpp"])
            g = once[mtmd / "models" / "muse-glimmer.cpp"]
            self.assertEqual(g.count("model.patch_embeddings_1, inp_raw"), 1)
            self.assertEqual(g.count("ggml_interpolate(ctx0, pos_embd, n_patches_y, n_patches_x"), 1)
            self.assertNotIn("resize_position_embeddings", g)
            (mtmd / "clip.cpp").write_text("nothing here\n", encoding="utf-8")
            with self.assertRaises(SystemExit):
                P.main(["x", t])

    def test_unknown_quant(self):
        with mock.patch.object(sys, "argv", ["abyss_setup.py", "--model", "muse-glimmer", "--quant", "NVFP4"]), \
                mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            A.main()

    def test_nvidia_only(self):
        argv = ["abyss_setup.py", "--model", "muse-glimmer", "--backend", "hip"]
        with mock.patch.object(sys, "argv", argv), mock.patch.object(A.S, "say"), mock.patch.object(A.S, "step"), \
                mock.patch.object(A, "hip_engine", side_effect=AssertionError("no ROCm step")), \
                mock.patch.object(A.S, "fail", side_effect=SystemExit) as fail, self.assertRaises(SystemExit):
            A.main()
        self.assertIn("Muse-Glimmer-1.5-30B runs on NVIDIA GPUs only", fail.call_args.args[0])


class LlmJp42(unittest.TestCase):
    """--model llmjp42-8b (LLM-jp's llm-jp-4.2-8b-thinking GGUFs, one file a quant at the repo's top level, pinned to a
    commit): the entry, the default Q4_K_M and --quant BF16, the config (the card's sampling), text and NVIDIA only."""
    REV = "65a67ffcb6a89e8227fde913a473d7eeb86db184"

    def test_the_entry(self):
        m = A.MODELS["llmjp42-8b"]
        self.assertEqual((m["repo"], m["quant"], m["revision"], m["folder"], m["quants"]),
                         ("llm-jp/llm-jp-4.2-8b-thinking-GGUF", "Q4_K_M", self.REV, "", ("Q4_K_M", "BF16")))
        self.assertEqual(m["files_by_quant"], {
            "Q4_K_M": (("llm-jp-4.2-8b-thinking-Q4_K_M.gguf", 5499921408,
                        "4eed346a5cea7985be814051375852179cfc7f4afbb1ebf5eb30ecea2df6a6ef"),),
            "BF16": (("llm-jp-4.2-8b-thinking-BF16.gguf", 17185776416,
                      "7405b84b4ff5ab86d9bb47963618b8338c02cccc58b932a525d95483fd303ef1"),)})
        self.assertEqual(m["sampling"], {"temperature": 0.8, "top_p": 1.0, "top_k": 64})
        self.assertTrue(m["nvidia_only"] and m["text_only"])

    def setup_run(self, argv, quant):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            data = d / "data"
            flat = data / "models" / "llm-jp" / "llm-jp-4.2-8b-thinking-GGUF"
            flat.mkdir(parents=True)
            name = f"llm-jp-4.2-8b-thinking-{quant}.gguf"
            (flat / name).write_bytes(b"jp")
            pack = flat / quant / "pack"
            (pack / "tokenizer").mkdir(parents=True)
            (pack / "native_experts.txt").write_text("x")
            (pack / "tokenizer" / "chat_template.jinja").write_text("x")
            gpu = {"index": 0, "name": "RTX 4090", "vram_gb": 24.0, "arch": "89", "count": 1}
            pats = [mock.patch.object(sys, "argv", ["abyss_setup.py", "--model", "llmjp42-8b", "--data-dir", str(data),
                                                    *argv]),
                    mock.patch.object(A, "ROOT", d),
                    mock.patch.dict(sys.modules, {"abyss": Namespace(gpu_tune=mock.Mock())}),
                    mock.patch.object(A.S, "gpu_info", return_value=gpu), mock.patch.object(A.S, "ram_gb", return_value=32.0),
                    mock.patch.object(A, "use_prebuilt", return_value=False), mock.patch.object(A, "build_engine"),
                    mock.patch.object(A.S, "pip_install"), mock.patch.object(A.S, "llama_cpp_reasons", return_value=[]),
                    mock.patch.object(A, "quant_files", side_effect=AssertionError("pinned: no file list")),
                    mock.patch.object(A, "verified", return_value=True), mock.patch.object(A.S, "check_shards"),
                    mock.patch.object(A.S, "download", side_effect=Hy4.no_fetch),
                    mock.patch.object(A.S, "ask", side_effect=AssertionError("nothing to ask")),
                    mock.patch.object(A.S, "run", side_effect=AssertionError("the pack is there")),
                    mock.patch.object(A, "make_tools"), mock.patch.object(A.S, "step"), mock.patch.object(A.S, "say"),
                    mock.patch.object(A.S, "ok"), mock.patch.object(A.S, "warn"),
                    mock.patch.object(A, "vision_sv_step", side_effect=AssertionError("text only"))]
            with contextlib.ExitStack() as st:
                for pt in pats:
                    st.enter_context(pt)
                self.assertEqual(A.main(), 0)
            got = json.loads((d / f"abyss-llmjp42-8b-{quant.lower()}.json").read_text(encoding="utf-8"))
        self.assertEqual(got["args"][:2], ["--glm-pack", str(pack)])
        self.assertEqual((got["model_name"], got["sampling"]),
                         ("llm-jp-4.2-8b-thinking", {"temperature": 0.8, "top_p": 1.0, "top_k": 64}))

    def test_default_and_bf16(self):
        self.setup_run([], "Q4_K_M")
        self.setup_run(["--quant", "BF16"], "BF16")

    def test_nvidia_only(self):
        argv = ["abyss_setup.py", "--model", "llmjp42-8b", "--backend", "hip"]
        with mock.patch.object(sys, "argv", argv), mock.patch.object(A.S, "say"), mock.patch.object(A.S, "step"), \
                mock.patch.object(A, "hip_engine", side_effect=AssertionError("no ROCm step")), \
                mock.patch.object(A.S, "fail", side_effect=SystemExit) as fail, self.assertRaises(SystemExit):
            A.main()
        self.assertIn("runs on NVIDIA GPUs only", fail.call_args.args[0])


class MuseGlimmerVariants(unittest.TestCase):
    """--model muse-glimmer-meta / -unc / -chips (Muse-Glimmer-1.5-30B from Meta and two other makers, one
    file a quant at each repo's top level, each repo pinned to a commit): the entries and their pinned files, the image
    encoder and the drafter each key takes, setup through a plain mirror, the config."""
    WANT = {
        "muse-glimmer-meta": ("meta-models/Muse-Glimmer-1.5-30B-GGUF", "916bf4e6737f6e99751310a7d4c569f21da516aa",
                              "INT4-Q4_K", "muse-glimmer-1.5-30b-int4", {
                                  "INT4-Q4_K": ("Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", 15686273440,
                                                "ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91")}),
        "muse-glimmer-unc": ("AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF", "8ef2a4b676103e8541a885c86f28203a9b0e49d4",
                             "Q4_K_M", "muse-glimmer-1.5-30b-uncensored", {
                                 "Q4_K_M": ("Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf", 16935316192,
                                            "8550cacbb313e343263de526873a3b2300da712b92e7600be4e3b1301c7381a3"),
                                 "IQ4_XS": ("Muse-Glimmer-1.5-30B-Uncensored-IQ4_XS.gguf", 15218454464,
                                            "be1dfc821e7e89b16e372dff19dd22302385d3dde77ecf9c0e4290695734f9c7")}),
        "muse-glimmer-chips": ("Kujirachan/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-GGUF",
                               "db97750adb89ea93fd3a4c0f612034ce87b877c8", "UD-Q4_K_XL",
                               "muse-glimmer-1.5-30b-chips-abliterated", {
                                   "UD-Q4_K_XL": ("Muse-Glimmer-1.5-30B-CHiPS-Abliterated-UD-Q4_K_XL.gguf", 15686273120,
                                                  "a88ad0ccadd5717d4ae8f3fb6bfa00ab637ff9685d4470f2c94cead00754d08c")}),
        "muse-glimmer-abl": ("orcarouter/Muse-Glimmer-1.5-30B-abliterated-GGUF",
                             "0b338279be2651a266a42f470bd71a278ab0371c", "Mix-18G", "muse-glimmer-1.5-30b-abliterated", {
                                 "Mix-18G": ("Muse-Glimmer-1.5-30B-abliterated-Mix-18G.gguf", 17962908416,
                                             "21d5602a58d5b7672508ed73b660c95b3c4437f7935d130b51dcd3cc88c3106c"),
                                 "Mix-12G": ("Muse-Glimmer-1.5-30B-abliterated-Mix-12G.gguf", 11964754176,
                                             "a52fbd72b9dc5a95f344181398c102c875eb45efb1b97cd39827cb3d8e1f85f8")}),
        "muse-glimmer-gsq": ("ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF",
                             "50d3ef7c9a9df569ab7ada95cb9bd816bb9279e1", "IQ3_XXS", "muse-glimmer-1.5-30b-gsq-rco", {
                                 "IQ3_XXS": ("Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf", 12627774976,
                                             "744d7b43e7b256047920671588dc3e6ad6fb23b99f5cc68e512cfc856c620762"),
                                 "IQ2_XS": ("Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS.gguf", 10989277440,
                                            "06ad2611f6118d314d478f52d9b99bc74e58e6185b6f7fe923e3d97ce81f9484"),
                                 "IQ2_S": ("Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_S.gguf", 11805729024,
                                           "fe871ecf9420538c62023caaa024f77c023e8df0509a75ae6e57b7282d2281d0"),
                                 "IQ3_S": ("Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf", 13442362880,
                                           "646f88d3fc5837a5d1c2a5e698c26669c800ca3a693ad069301708849ea984a5")}),
        "muse-glimmer-ora": ("oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF",
                             "58f7004c2a7fec4c466aa8ea4522209f01e1b626", "3.1bpw", "muse-glimmer-1.5-30b-ora", {
                                 "3.1bpw": ("Muse-Glimmer-1.5-30B-Ora-3.1bpw.gguf", 10740545472,
                                            "96dafa5e967489dd0b4fdecd9a1854588f6b667bcc1e86de1534bd3ca9e63c52"),
                                 "2.5bpw": ("Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf", 8878685888,
                                            "4d89510f733a0d9ef08eda22157f7ac7df6e1fdd0c3c3186085c9bb68a6567f8")}),
        "muse-glimmer-huihui": ("huihui-ai/Huihui-Muse-Glimmer-1.5-30B-abliterated-GGUF",
                                "fe43a2fd3bd3045da5ad4df7fac0a5e3969d4ddc", "UD-Q4_K_XL",
                                "muse-glimmer-1.5-30b-huihui-abliterated", {
                                    "UD-Q4_K_XL": ("unsloth/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf", 15686274784,
                                                   "3d4fcd75663decf3c268bb0e2f4099e18716dc9b842b2addf08802ad200d2987"),
                                    "Q8_0": ("unsloth/Muse-Glimmer-1.5-30B-Q8_0.gguf", 29612982336,
                                             "92d265f46155790a42f9dc5881769d24d84f335e32db5a91c81496e3952a6070")}),
        "muse-glimmer-heretic": ("synthetic0x/Muse-Glimmer-1.5-30B-Heretic-GGUF",
                                 "80365b3aefedb605a56026973f8fdb8c0263517e", "Q4_K_M", "muse-glimmer-1.5-30b-heretic", {
                                     "Q4_K_M": ("Muse-Glimmer-1.5-30B-Heretic-Q4_K_M.gguf", 16935316416,
                                                "e9b5694be23fa282df3104d422de0f094bc5ea2198248f3e4d8ba77af9b76d2c"),
                                     "IQ4_XS": ("Muse-Glimmer-1.5-30B-Heretic-IQ4_XS.gguf", 15218454464,
                                                "4582d536d2db475ecd630bc6ff875b71615c5784866d3c2bbef27cd155528f2e")}),
        "muse-glimmer-lucid": ("mrfakename/Muse-Glimmer-1.5-30B-abliterated-GGUF",
                               "765cb7ae2727d12af19b7b1ab97ff3bab1cf8e64", "INT4-Q4_K",
                               "muse-glimmer-1.5-30b-lucid-abliterated", {
                                   "INT4-Q4_K": ("Muse-Glimmer-1.5-30B-abliterated-INT4-Q4_K.gguf", 15686273440,
                                                 "2fee3a36c36d6365262601ea786c433ed03e3e5f2a3c3858e5f1276da61d85a3"),
                                   "Q4_K_M": ("Muse-Glimmer-1.5-30B-abliterated-Q4_K_M.gguf", 16935316096,
                                              "3712b0120e79bc4803c1fbda239c291c3289a164576cbad8d0e41b93579a69b3")}),
    }

    def test_the_entries(self):
        self.assertEqual(A.MUSE_KEYS, ("muse-glimmer", *self.WANT))
        for key, (repo, rev, quant, name, files) in self.WANT.items():
            m = A.MODELS[key]
            self.assertEqual((m["repo"], m["revision"], m["quant"], m["quants"], m["folder"]),
                             (repo, rev, quant, tuple(files), ""), key)
            self.assertEqual(m["files_by_quant"], {q: (f,) for q, f in files.items()}, key)
            self.assertEqual(m["gb_by_quant"], {q: math.ceil(f[1] / 1e9) for q, f in files.items()}, key)
            self.assertEqual((m["model_name"], m["prefix"], m["pack_args"], m["sampling"]),
                             (name, key, [], {"temperature": 1.0, "top_p": 0.95, "top_k": 64}), key)
            self.assertTrue(m["nvidia_only"], key)
            # the quant's file name out of the template, the download at the pinned commit
            for q, f in files.items():
                self.assertEqual(m["prefix_tmpl"].format(q=q) + "gguf", Path(f[0]).name, key)
                self.assertEqual(A.hf_file(repo, f[0]), f"https://huggingface.co/{repo}/resolve/{rev}/{f[0]}")
        # one served name and one config a key
        names = [A.MODELS[k]["model_name"] for k in A.MUSE_KEYS]
        self.assertEqual(len(set(names)), len(names))

    def test_the_image_encoder_and_the_drafter_of_each_key(self):
        meta = A.MODELS["muse-glimmer-meta"]
        self.assertEqual(A.MUSE_MMPROJ_BY_KEY, {"muse-glimmer": A.MUSE_MMPROJ, "muse-glimmer-meta": A.MUSE_META_MMPROJ,
                                                "muse-glimmer-unc": A.MUSE_MMPROJ, "muse-glimmer-chips": A.MUSE_MMPROJ,
                                                "muse-glimmer-abl": A.MUSE_ABL_MMPROJ, "muse-glimmer-gsq": A.MUSE_MMPROJ,
                                                "muse-glimmer-ora": A.MUSE_MMPROJ,
                                                "muse-glimmer-huihui": A.MUSE_MMPROJ,
                                                "muse-glimmer-heretic": A.MUSE_MMPROJ,
                                                "muse-glimmer-lucid": A.MUSE_META_MMPROJ})
        # orcarouter's own Q8_0 mmproj, at the commit its entry is pinned to
        abl = A.MODELS["muse-glimmer-abl"]
        self.assertEqual((A.MUSE_ABL_MMPROJ["repo"], A.MUSE_ABL_MMPROJ["revision"]), (abl["repo"], abl["revision"]))
        self.assertEqual(A.MUSE_ABL_MMPROJ["file"], ("mmproj-Muse-Glimmer-1.5-30B-abliterated-Q8_0.gguf", 2055298080,
                                                     "ee80aa388049941cda3c4a062614874c40b65ef6fd14c22ed0607ba7506fbcd0"))
        self.assertEqual((A.MUSE_META_MMPROJ["repo"], A.MUSE_META_MMPROJ["revision"]), (meta["repo"], meta["revision"]))
        self.assertEqual(A.MUSE_META_MMPROJ["file"], ("mmproj-Muse-Glimmer-1.5-30B-INT4.gguf", 1664293760,
                                                      "7b7ccaf0d05732d42c6c41add16616086cffdf426c7c55b9460db82429da2827"))
        # unsloth's drafter for unsloth's files; Meta's INT4 one for its own file and the two edited ones
        self.assertEqual(A.MUSE_DFLASH_BY_KEY, {"muse-glimmer": A.MUSE_DFLASH, **{k: A.MUSE_META_DFLASH for k in self.WANT}})
        self.assertEqual((A.MUSE_META_DFLASH["repo"], A.MUSE_META_DFLASH["rev"], A.MUSE_META_DFLASH["folder"]),
                         (meta["repo"], meta["revision"], ""))
        self.assertEqual(A.MUSE_META_DFLASH["file"], ("dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", 1883980192,
                                                      "f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2"))
        self.assertIn("USAGE_POLICY.md", A.MUSE_META_LICENSE)
        self.assertIn("Apache-2.0", A.MUSE_META_LICENSE)
        for w in ("USAGE_POLICY.md", "Apache-2.0", "gated"):
            self.assertIn(w, A.MUSE_ABL_LICENSE)

    def setup_run(self, key, argv, vram, quant):
        repo, _, _, model_name, files = self.WANT[key]
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            data = d / "data"
            flat = data / "models" / repo
            flat.mkdir(parents=True)
            path = files[quant][0]        # (huihui-ai's: in the repo's unsloth/ folder)
            name = Path(path).name
            (flat / path).parent.mkdir(exist_ok=True)
            (flat / path).write_bytes(b"muse")
            pack = flat / quant / "pack"
            (pack / "tokenizer").mkdir(parents=True)
            (pack / "native_experts.txt").write_text("x")
            (pack / "tokenizer" / "chat_template.jinja").write_text("x")
            gpu = {"index": 0, "name": "RTX 5090", "vram_gb": vram, "arch": "120", "count": 1}
            tune = Namespace(gpu_tune=mock.Mock())
            pats = [mock.patch.object(sys, "argv", ["abyss_setup.py", "--model", key, "--data-dir", str(data), *argv]),
                    mock.patch.object(A, "ROOT", d), mock.patch.dict(sys.modules, {"abyss": tune}),
                    mock.patch.object(A.S, "gpu_info", return_value=gpu), mock.patch.object(A.S, "ram_gb", return_value=64.0),
                    mock.patch.object(A, "use_prebuilt", return_value=False), mock.patch.object(A, "build_engine"),
                    mock.patch.object(A.S, "pip_install"), mock.patch.object(A.S, "llama_cpp_reasons", return_value=[]),
                    mock.patch.object(A, "quant_files", side_effect=AssertionError("pinned: no file list")),
                    mock.patch.object(A, "verified", return_value=True), mock.patch.object(A.S, "check_shards"),
                    mock.patch.object(A.S, "download", side_effect=Hy4.no_fetch),
                    mock.patch.object(A.S, "ask", side_effect=AssertionError("nothing to ask")),
                    mock.patch.object(A.S, "run", side_effect=AssertionError("the pack is there")),
                    mock.patch.object(A, "make_tools"), mock.patch.object(A.S, "step"),
                    mock.patch.object(A.S, "ok"), mock.patch.object(A.S, "warn")]
            with contextlib.ExitStack() as st:
                for pt in pats:
                    st.enter_context(pt)
                say = st.enter_context(mock.patch.object(A.S, "say"))
                vis = st.enter_context(mock.patch.object(A, "vision_sv_step"))
                dfl = st.enter_context(mock.patch.object(A, "muse_dflash_step"))
                self.assertEqual(A.main(), 0)
            self.assertTrue((flat / quant / name).samefile(flat / path))
            self.assertEqual(vis.call_count, 1)
            self.assertEqual(vis.call_args.args[2:4], (flat / quant / name, pack))
            self.assertEqual(vis.call_args.args[7:], (A.MUSE_MMPROJ_BY_KEY[key], "muse", A.MODELS[key]["title"],
                                                      {"max_tokens": 1024}))
            self.assertEqual(dfl.call_count, 1)
            self.assertIs(dfl.call_args.args[5], A.MUSE_META_DFLASH)
            self.resident, self.dflash_fits = vis.call_args.kwargs["resident"], dfl.call_args.args[4]
            self.said = " ".join(str(c.args[0]) for c in say.call_args_list if c.args)
            got = json.loads((d / f"abyss-{key}-{quant.lower().removeprefix('ud-')}.json").read_text(encoding="utf-8"))
        self.assertEqual(got["args"][:2], ["--glm-pack", str(pack)])
        self.assertEqual((got["model_name"], got["sampling"]), (model_name, {"temperature": 1.0, "top_p": 0.95, "top_k": 64}))
        return got

    def test_each_key_sets_up(self):
        for key, (_, _, quant, _, files) in self.WANT.items():
            for q in files:
                got = self.setup_run(key, [] if q == quant else ["--quant", q], 32.0, q)
                self.assertNotIn("STRATA_GLM_RAM_GB", got.get("env") or {}, key)
                # (12.0-18.0 GB + the encoder + the room on a 32 GB card; Q8_0's 29.6 GB leave none)
                self.assertEqual(self.resident, q != "Q8_0", (key, q))
                self.assertEqual(self.dflash_fits, q != "Q8_0", (key, q))
                self.assertEqual("USAGE_POLICY.md" in self.said, key in ("muse-glimmer-meta", "muse-glimmer-abl"), key)
                self.assertEqual("gated" in self.said, key == "muse-glimmer-abl", key)
                # (Mix-12G: its maker's caveat said at setup)
                self.assertEqual("long reasoning and math" in self.said, q == "Mix-12G", (key, q))

    def test_the_encoder_goes_to_the_cpu_on_a_small_card(self):
        for key in self.WANT:
            self.setup_run(key, [], 24.0, self.WANT[key][2])
            # (ISTA-DASLab's IQ3_XXS, ~10 GB on the GPU, keeps the encoder resident on a 24 GB card; on 16 GB it goes)
            self.assertEqual(self.resident, key in ("muse-glimmer-gsq", "muse-glimmer-ora"), key)
        self.setup_run("muse-glimmer-gsq", [], 16.0, "IQ3_XXS")
        self.assertFalse(self.resident)
        self.setup_run("muse-glimmer-ora", [], 16.0, "3.1bpw")
        self.assertFalse(self.resident)

    def test_unknown_quant(self):
        for key, quant in (("muse-glimmer-meta", "UD-Q4_K_XL"), ("muse-glimmer-unc", "Q8_0"),
                           ("muse-glimmer-chips", "Q4_K_M"), ("muse-glimmer-abl", "Mix-16G"),
                           ("muse-glimmer-gsq", "IQ2_M"), ("muse-glimmer-ora", "3.5bpw"),
                           ("muse-glimmer-huihui", "UD-Q5_K_XL"), ("muse-glimmer-heretic", "Q4_K_L"),
                           ("muse-glimmer-lucid", "Q6_K")):
            with mock.patch.object(sys, "argv", ["abyss_setup.py", "--model", key, "--quant", quant]), \
                    mock.patch("sys.stderr"), self.assertRaises(SystemExit):
                A.main()

    def test_obliteratus_file_is_not_offered(self):
        # (OBLITERATUS's OBLITERATED was measured for v1.3.284 but is not registered: no key, no pinned file)
        self.assertNotIn("muse-glimmer-oblit", A.MODELS)
        self.assertFalse(any("OBLITERATUS" in str(m.get("repo", "")) for m in A.MODELS.values()))
        with mock.patch.object(sys, "argv", ["abyss_setup.py", "--model", "muse-glimmer-oblit"]), \
                mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            A.main()

    def test_nvidia_only(self):
        for key in self.WANT:
            argv = ["abyss_setup.py", "--model", key, "--backend", "hip"]
            with mock.patch.object(sys, "argv", argv), mock.patch.object(A.S, "say"), mock.patch.object(A.S, "step"), \
                    mock.patch.object(A, "hip_engine", side_effect=AssertionError("no ROCm step")), \
                    mock.patch.object(A.S, "fail", side_effect=SystemExit) as fail, self.assertRaises(SystemExit):
                A.main()
            self.assertIn("Muse-Glimmer-1.5-30B runs on NVIDIA GPUs only", fail.call_args.args[0])
            self.assertNotIn("without the memory", fail.call_args.args[1])

    def test_the_help_names_them(self):
        src = Path(A.__file__).read_text(encoding="utf-8")
        for key in self.WANT:
            self.assertIn(f"./setup-deepseek.sh --model {key} ", src)
            self.assertIn(f"{key}: ", src)


class MuseDflashStepVariants(unittest.TestCase):
    """muse_dflash_step with another pin than unsloth's: Meta's INT4 drafter, at its repo's top level."""

    URL = A.DSPARK_URL   # (read before setUp points it at a local folder)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.data = d / "Abyss-data"
        self.cfg = d / "abyss-muse-glimmer-meta-test.json"
        self.cfg.write_text(json.dumps({"exe": "abyss", "env": {}}), encoding="utf-8")
        src = d / "src" / "drafter.gguf"
        src.parent.mkdir(parents=True)
        src.write_bytes(b"GGUF dflash int4" * 100)
        self.pin = {**A.MUSE_META_DFLASH, "file": ("drafter.gguf", src.stat().st_size,
                                                   hashlib.sha256(src.read_bytes()).hexdigest())}
        self.url = mock.patch.object(A, "DSPARK_URL", str(d / "src") + "/{file}")
        self.url.start()
        self.gpu = [{"index": 0, "vram_gb": 32.0}]

    def tearDown(self):
        self.url.stop()
        self.tmp.cleanup()

    def run_step(self, pin, **kw):
        a = Namespace(dflash=kw.get("dflash", False), no_dflash=kw.get("no_dflash", False), yes=True)
        A.muse_dflash_step(a, self.data, self.cfg, self.gpu, True, pin)
        return json.loads(self.cfg.read_text(encoding="utf-8"))["env"]

    def test_metas_drafter_at_the_top_of_its_repo(self):
        dst = self.data / "models" / "meta-models" / "Muse-Glimmer-1.5-30B-GGUF" / "drafter.gguf"
        self.assertNotIn("STRATA_MUSE_DFLASH", self.run_step(self.pin))
        self.assertEqual(self.run_step(self.pin, dflash=True)["STRATA_MUSE_DFLASH"], str(dst))
        self.assertTrue(dst.exists())
        self.assertNotIn("STRATA_MUSE_DFLASH", self.run_step(self.pin, no_dflash=True))

    def test_the_url_is_the_pinned_commit(self):
        with mock.patch.object(A, "DSPARK_URL", self.URL), mock.patch.object(A.S, "download") as dl, \
                self.assertRaises((SystemExit, FileNotFoundError)):
            self.run_step(A.MUSE_META_DFLASH, dflash=True)
        self.assertEqual(dl.call_args.args[0], "https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/resolve/"
                         "916bf4e6737f6e99751310a7d4c569f21da516aa/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")


class Cascade3(unittest.TestCase):
    """--model cascade3 (zephel01's Nemotron-Labs Cascade-3-30B-A3B GGUFs, one file a quant at the repo's top level,
    pinned to a commit): the entry, the pinned file of each quant (the repo's Q8_0 refused), IQ4_NL by default and
    --quant Q4_0 / Q5_0 through a plain mirror, the config (NVIDIA's sampling, a 64K context, no RAM tier), the GPU
    check before anything is downloaded (the whole file in VRAM), NVIDIA only, one GPU."""
    REV = "5ef65e7e1899374e4e4e3d5d9bae85dba8c42063"
    REPO = "zephel01/Nemotron-Labs-Cascade-3-30B-A3B-GGUF"

    def test_the_entry(self):
        m = A.MODELS["cascade3"]
        self.assertEqual((m["repo"], m["quant"], m["revision"], m["folder"], m["quants"]),
                         (self.REPO, "IQ4_NL", self.REV, "", ("IQ4_NL", "Q4_0", "Q5_0")))
        self.assertEqual(m["files_by_quant"], {
            "IQ4_NL": (("Cascade-3-30B-A3B-E_IQ4_NL-R_Q8_0-18.9G.gguf", 18898099424,
                        "5f967d848a00a6e44abcc5024efa2819b7a8d794affdebc490c6b1bffbc98a77"),),
            "Q4_0": (("Cascade-3-30B-A3B-E_Q4_0-R_Q8_0-18.9G.gguf", 18898099424,
                      "4a76453b4e497308693a14ea5b77f9f6fe81f2c5d3e5cca697eb2eb2b15d8995"),),
            "Q5_0": (("Cascade-3-30B-A3B-E_Q5_0-R_Q8_0-22.6G.gguf", 22569950432,
                      "89e5b4c307d3e15f0bf58b0ed991a5a9ec295987e97829b915e46375c16bcace"),)})
        self.assertEqual(m["gb_by_quant"], {"IQ4_NL": 19, "Q4_0": 19, "Q5_0": 23})
        self.assertEqual((m["model_name"], m["prefix"], m["pack_args"], m["sampling"], m["context"]),
                         ("nemotron-labs-cascade-3-30b-a3b", "cascade3", [], {"temperature": 1.0, "top_p": 0.95}, 65536))
        self.assertTrue(m["nvidia_only"])
        self.assertNotIn("chat_template", m)   # (the GGUF's own template: ChatML with <think>, Qwen3-Coder tool calls)
        self.assertEqual(A.hf_file(m["repo"], "x.gguf"), f"https://huggingface.co/{self.REPO}/resolve/{self.REV}/x.gguf")
        self.assertIn("OpenMDW-1.1", A.CASCADE3_LICENSE)

    def test_what_the_gpu_needs(self):
        # (the file, the room beside it and the KV cache of 6 attention layers: IQ4_NL at 64K ~21.8 GB - measured with
        # the VRAM held to 22 GB, every expert stayed in VRAM; Q5_0 ~25.5 GB, a 32 GB card)
        self.assertAlmostEqual(A.cascade3_need("IQ4_NL", 65536), 21.80, places=1)
        self.assertAlmostEqual(A.cascade3_need("Q5_0", 65536), 25.47, places=1)
        self.assertEqual(A.cascade3_need("Q4_0", 65536), A.cascade3_need("IQ4_NL", 65536))

    def setup_run(self, argv, vram, quant):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            data = d / "data"
            flat = data / "models" / self.REPO
            flat.mkdir(parents=True)
            name = A.CASCADE3_FILES[quant][0]
            (flat / name).write_bytes(b"cascade")
            pack = flat / quant / "pack"
            (pack / "tokenizer").mkdir(parents=True)
            (pack / "native_experts.txt").write_text("x")
            (pack / "tokenizer" / "chat_template.jinja").write_text("x")
            gpu = {"index": 0, "name": "RTX 5090", "vram_gb": vram, "arch": "120", "count": 1}
            tune = Namespace(gpu_tune=mock.Mock())
            pats = [mock.patch.object(sys, "argv", ["abyss_setup.py", "--model", "cascade3", "--data-dir", str(data),
                                                    *argv]),
                    mock.patch.object(A, "ROOT", d), mock.patch.dict(sys.modules, {"abyss": tune}),
                    mock.patch.object(A.S, "gpu_info", return_value=gpu), mock.patch.object(A.S, "ram_gb", return_value=64.0),
                    mock.patch.object(A, "use_prebuilt", return_value=False), mock.patch.object(A, "build_engine"),
                    mock.patch.object(A.S, "pip_install"), mock.patch.object(A.S, "llama_cpp_reasons", return_value=[]),
                    mock.patch.object(A, "quant_files", side_effect=AssertionError("pinned: no file list")),
                    mock.patch.object(A, "verified", return_value=True), mock.patch.object(A.S, "check_shards"),
                    mock.patch.object(A.S, "download", side_effect=Hy4.no_fetch),
                    mock.patch.object(A.S, "ask", side_effect=AssertionError("nothing to ask")),
                    mock.patch.object(A.S, "run", side_effect=AssertionError("the pack is there")),
                    mock.patch.object(A, "make_tools"), mock.patch.object(A.S, "step"), mock.patch.object(A.S, "say"),
                    mock.patch.object(A.S, "ok"), mock.patch.object(A.S, "warn")]
            with contextlib.ExitStack() as st:
                for pt in pats:
                    st.enter_context(pt)
                self.assertEqual(A.main(), 0)
            self.assertTrue((flat / quant / name).samefile(flat / name))
            got = json.loads((d / f"abyss-cascade3-{quant.lower()}.json").read_text(encoding="utf-8"))
        self.assertEqual(got["args"], ["--glm-pack", str(pack), "--max-context", "65536", "--prefill", "auto"])
        self.assertEqual((got["model_name"], got["sampling"]),
                         ("nemotron-labs-cascade-3-30b-a3b", {"temperature": 1.0, "top_p": 0.95}))
        self.assertNotIn("env", got)   # (no RAM tier: every expert is in VRAM)
        return got

    def test_default(self):
        self.setup_run([], 24.0, "IQ4_NL")

    def test_the_drafter_is_opt_in(self):
        pin = A.CASCADE3_DFLASH
        name, size, sha = pin["file"]
        self.assertEqual((pin["repo"], pin["rev"], size), ("LeVraiCNL/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2-GGUF",
                                                           "7c4af53f6846770f5f0e5c3af15ee0c77788bf83", 569423424))
        self.assertEqual(len(sha), 64)
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            cfg = d / "abyss-cascade3-iq4_nl.json"
            cfg.write_text(json.dumps({"exe": "abyss"}), encoding="utf-8")
            dst = d / "models" / pin["repo"] / name
            dst.parent.mkdir(parents=True)
            dst.write_bytes(b"GGUF" * 10)
            small = {**pin, "file": (name, 40, hashlib.sha256(b"GGUF" * 10).hexdigest())}

            def step(fits=True, gpus=1, **kw):
                a = Namespace(dflash=kw.get("dflash", False), no_dflash=kw.get("no_dflash", False), yes=True)
                A.muse_dflash_step(a, d, cfg, [{"index": 0, "vram_gb": 32.0}] * gpus, fits, small, "STRATA_NH_DFLASH",
                                   A.CASCADE3_DFLASH_GB)
                return json.loads(cfg.read_text(encoding="utf-8")).get("env", {})
            self.assertEqual(step(), {})
            self.assertEqual(step(dflash=True), {"STRATA_NH_DFLASH": str(dst)})
            self.assertEqual(step(), {"STRATA_NH_DFLASH": str(dst)})   # (setup again keeps it)
            self.assertEqual(step(no_dflash=True), {})
            self.assertEqual(step(gpus=2, dflash=True), {})
        for flag in ("--dflash", "--no-dflash"):   # (the option check lets the model through)
            with mock.patch.object(sys, "argv", ["abyss_setup.py", "--model", "cascade3", flag]), \
                    mock.patch.object(A.S, "step", side_effect=RuntimeError("past the option check")), \
                    self.assertRaisesRegex(RuntimeError, "past the option check"):
                A.main()

    def test_q4_0_and_q5_0(self):
        self.setup_run(["--quant", "Q4_0"], 24.0, "Q4_0")
        self.setup_run(["--quant", "Q5_0"], 32.0, "Q5_0")

    def stopped(self, argv, vram=32.0, gpus=None):
        """main() up to the stop: the message and the hint S.fail got (nothing downloaded or compiled before it)."""
        gpu = {"index": 0, "name": "RTX 4080", "vram_gb": vram, "arch": "89", "count": 1}
        with mock.patch.object(sys, "argv", ["abyss_setup.py", "--model", "cascade3", *argv]), \
                mock.patch.object(A.S, "gpu_info", return_value=gpu), mock.patch.object(A.S, "ram_gb", return_value=64.0), \
                mock.patch.object(A.S, "gpus", return_value=gpus or [gpu]), \
                mock.patch.object(A, "use_prebuilt", return_value=False), \
                mock.patch.object(A.S, "pip_install", side_effect=AssertionError("stopped in step 1")), \
                mock.patch.object(A.S, "say"), mock.patch.object(A.S, "step"), mock.patch.object(A.S, "ok"), \
                mock.patch.object(A.S, "fail", side_effect=SystemExit) as fail, self.assertRaises(SystemExit):
            A.main()
        return fail.call_args.args

    def test_a_gpu_too_small_stops_before_the_download(self):
        msg, hint = self.stopped([], vram=16.0)
        self.assertIn("the IQ4_NL file and a 65,536-token context need ~21.8 GB, and this GPU has 16 GB", msg)
        self.assertIn("a GPU with 24 GB or more", hint)
        msg, hint = self.stopped(["--quant", "Q5_0"], vram=24.0)   # (Q5_0 on a 24 GB card: IQ4_NL fits it)
        self.assertIn("the Q5_0 file", msg)
        self.assertIn("--quant IQ4_NL", hint)

    def test_q8_0_is_refused(self):
        with mock.patch.object(sys, "argv", ["abyss_setup.py", "--model", "cascade3", "--quant", "Q8_0"]), \
                mock.patch("sys.stderr") as err, self.assertRaises(SystemExit):
            A.main()
        self.assertIn("does not fit a 32 GB GPU", "".join(str(c.args[0]) for c in err.write.call_args_list))

    def test_one_gpu(self):
        g = [{"index": i, "name": "RTX 5090", "vram_gb": 32.0, "arch": "120", "count": 2} for i in (0, 1)]
        msg, _ = self.stopped(["--gpus", "0,1"], gpus=g)
        self.assertIn("runs on one GPU (the engine has no layer split for Nemotron-H)", msg)

    def test_nvidia_only(self):
        argv = ["abyss_setup.py", "--model", "cascade3", "--backend", "hip"]
        with mock.patch.object(sys, "argv", argv), mock.patch.object(A.S, "say"), mock.patch.object(A.S, "step"), \
                mock.patch.object(A, "hip_engine", side_effect=AssertionError("no ROCm step")), \
                mock.patch.object(A.S, "fail", side_effect=SystemExit) as fail, self.assertRaises(SystemExit):
            A.main()
        self.assertIn("Nemotron-Labs Cascade-3-30B-A3B runs on NVIDIA GPUs only", fail.call_args.args[0])


class Qwen4Vision(unittest.TestCase):
    """Qwen4-35B-A3B's images: unsloth's mmproj-BF16.gguf pinned (the commit abyss-vision was checked against), set up
    through vision_ink_step with prep qwen3vl_merger, kept once in unsloth's folder for every Qwen4 key."""

    def test_the_pinned_file(self):
        m = A.QWEN4_MMPROJ
        self.assertEqual((m["repo"], m["revision"]),
                         ("unsloth/Qwen4-35B-A3B-GGUF", "252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c"))
        self.assertEqual(m["file"], ("mmproj-BF16.gguf", 902822144,
                                     "db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e"))

    def test_named_with_its_prep(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            exe = d / "build" / "abyss"
            exe.parent.mkdir()
            exe.write_text("")
            exe.with_name("abyss-vision").write_text("")
            cfg = d / "abyss-qwen4-35b-q4_k_xl.json"
            cfg.write_text(json.dumps({"exe": str(exe)}), encoding="utf-8")
            urls = []

            def fetch(url, dst, name):
                urls.append(url)
                Path(dst).write_bytes(b"\0" * 16)
            a = Namespace(no_vision=False, yes=True, download_model=True)
            pin = {**A.QWEN4_MMPROJ, "file": ("mmproj-BF16.gguf", 16, "0" * 64)}
            with mock.patch.object(A.S, "download", side_effect=fetch), mock.patch.object(A, "verified", return_value=True), \
                    mock.patch.object(A.S, "step"), mock.patch.object(A.S, "ok"), mock.patch.object(A.S, "say"), \
                    mock.patch.object(A.S, "fail", side_effect=SystemExit):
                A.vision_ink_step(a, d / "data", d / "q.gguf", cfg, [{"index": 0}], "cuda", pin, "qwen3vl_merger")
            v = json.loads(cfg.read_text(encoding="utf-8"))["vision"]
            self.assertEqual(urls, ["https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/"
                                    "252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c/mmproj-BF16.gguf"])
            self.assertEqual(v["prep"], "qwen3vl_merger")
            self.assertEqual(v["mmproj"], str(d / "data" / "models" / "unsloth" / "Qwen4-35B-A3B-GGUF" / "mmproj-BF16.gguf"))


class TierAVision(unittest.TestCase):
    """v1.3.277: images on models that reuse an encoder Abyss has.  Qwen3.8-27B-Uncensored-Cyber and Ternary Bonsai
    take their repos' BF16 mmproj with strata-vision (Bonsai's vocabulary from a header copy: llama.cpp does not know
    PTQ1_0 / Q2_0); Qwen3.8-Flash-Next, Qwen3.5-122B, Ornith-1.5-35B and Cyber-Tiel take a pinned qwen3vl_merger
    mmproj with abyss-vision, as Qwen4 does; the abliterated Inkling 2 Mini the original's."""

    def test_the_27b_files(self):
        self.assertEqual(A.Q27CYBER_MMPROJ, ("mmproj-Qwen3.8-27B-Uncensored-Cyber-BF16.gguf", 931146272,
                                             "560b365631576403a0a8be887ddeb0109309148cbc60785355da07d6dd17b4cb"))
        self.assertEqual(A.REVISIONS["philbert440/Qwen3.8-27B-Uncensored-Cyber-GGUF"],
                         "52bdd5ab4e9ba97ca8238436919764c093c51299")
        b = A.MODELS["bonsai27b"]
        self.assertEqual(b["mmproj"], ("Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf", 931145856,
                                       "e287342d92332fa3577ed1d42e921dac9370c08da58ba9337fa450f6cc76cfd7"))
        self.assertEqual(b["mmproj_rev"], "28a7093cc25bc151cc2b284c5570f12ce343fdcf")
        self.assertTrue(b["vision_vocab"] and not b.get("text_only"))
        self.assertNotIn(b["repo"], A.REVISIONS)   # (the model's own files still from main)

    def test_the_moe_files(self):
        want = {"qwen38": ("unsloth/Qwen3.8-Flash-Next-GGUF", "f5d175de2cf7f720d45d6064019a81fcf056e986",
                           "mmproj-BF16.gguf", 907542944),
                "agnes31-pro": ("Me-Daniel/Agnes-3.1-Pro-GGUF", "6df1153d753445f1e280a67f664dd8599cfd0c29",
                                "mmproj-Agnes-3.1-Pro-BF16.gguf", 907542944),
                "qwen35": ("unsloth/Qwen3.5-122B-A10B-GGUF", "51eab4d59d53f573fb9206cb3ce613f1d0aa392b",
                           "mmproj-BF16.gguf", 912263904),
                "ornith35": ("ornith-ai/Ornith-1.5-35B-A3B-GGUF", "12393612fd4f730ff5aadc23e9b8f9648aa49ceb",
                             "mmproj-Ornith-1.5-35B-BF16.gguf", 902822240),
                "cyber-tiel-35b": ("peculiar-ragdoll/Cyber-Tiel-Coder-35B-A3B-GGUF-MTP",
                                   "04b28a94b55965c0124c87c4096e141017116338", "mmproj-BF16.gguf", 902822016),
                "sensenova-loop-9b": ("sensenova/SenseNova-Loop-9B-GGUF", "921744aac9f0f2d4b55908b2e06def8056236867",
                                      "mmproj-SenseNova-Loop-9B-F16.gguf", 918165984)}
        self.assertEqual(set(A.QWEN35_MMPROJ), set(want))
        for key, (repo, rev, fname, size) in want.items():
            m = A.QWEN35_MMPROJ[key]
            self.assertIn(key, A.MODELS)
            self.assertNotIn(key, A.QWEN4_KEYS)
            self.assertEqual((m["repo"], m["revision"], m["file"][0], m["file"][1]), (repo, rev, fname, size))
            self.assertEqual(len(m["file"][2]), 64)
        self.assertEqual(A.QWEN35_MMPROJ["cyber-tiel-35b"]["revision"], A.MODELS["cyber-tiel-35b"]["revision"])

    def test_a_moe_model_names_abyss_vision_with_its_pin(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            exe = d / "build" / "abyss"
            exe.parent.mkdir()
            exe.write_text("")
            exe.with_name("abyss-vision").write_text("")
            for key in A.QWEN35_MMPROJ:
                cfg = d / f"abyss-{key}.json"
                cfg.write_text(json.dumps({"exe": str(exe)}), encoding="utf-8")
                urls = []

                def fetch(url, dst, name):
                    urls.append(url)
                    Path(dst).write_bytes(b"\0" * 16)
                pin = A.QWEN35_MMPROJ[key]
                pin = {**pin, "file": (pin["file"][0], 16, "0" * 64)}
                a = Namespace(no_vision=False, yes=True, download_model=True)
                with mock.patch.object(A.S, "download", side_effect=fetch), \
                        mock.patch.object(A, "verified", return_value=True), mock.patch.object(A.S, "step"), \
                        mock.patch.object(A.S, "ok"), mock.patch.object(A.S, "say"), \
                        mock.patch.object(A.S, "fail", side_effect=SystemExit):
                    A.vision_ink_step(a, d / "data", d / "q.gguf", cfg, [{"index": 0}], "cuda", pin, "qwen3vl_merger")
                v = json.loads(cfg.read_text(encoding="utf-8"))["vision"]
                self.assertEqual(urls, [f"https://huggingface.co/{pin['repo']}/resolve/{pin['revision']}/{pin['file'][0]}"])
                self.assertEqual((v["exe"], v["prep"], v["gpu"]), (str(exe.with_name("abyss-vision")), "qwen3vl_merger", True))
                self.assertEqual(v["mmproj"], str(d / "data" / "models" / pin["repo"] / pin["file"][0]))

    def test_the_setup_asks_for_images(self):
        # (the images step runs for every tier-A key: the main flow's branches)
        src = Path(A.__file__).read_text(encoding="utf-8")
        self.assertIn("if a.model in QWEN35_MMPROJ:", src)
        self.assertIn('if a.model == "bonsai27b":', src)
        for key in ("qwen38-27b-cyber", "bonsai27b"):
            self.assertIn("mmproj", A.MODELS[key])
        self.assertIn("qwen38-27b-cyber", A.ORCA27)

    def test_bonsai_mmproj_is_fetched_at_its_commit(self):
        body = b"m" * 100
        known = ("mmproj-b.gguf", 100, hashlib.sha256(body).hexdigest())
        a = Namespace(download_model=True, yes=True)

        def fetch(url, dst, what=None):
            Path(dst).write_bytes(body)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(A.S, "say"), mock.patch.object(A.S, "ok"), \
                mock.patch.object(A.S, "download", side_effect=fetch) as dl:
            mdir = Path(d) / "prism-ml" / "Ternary-Bonsai-2.5-27B-GGUF" / "PTQ1_0"
            mdir.mkdir(parents=True)
            A.side_file(a, "prism-ml/Ternary-Bonsai-2.5-27B-GGUF", known[0], mdir, "encoder", known,
                        A.BONSAI27_MMPROJ_REV)
        self.assertEqual(dl.call_args[0][0], "https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/resolve/"
                                             f"{A.BONSAI27_MMPROJ_REV}/mmproj-b.gguf")

    def test_vocab_gguf_keeps_the_header_without_tensors(self):
        import gguf_reader
        import gguf_writer
        import numpy as np
        with tempfile.TemporaryDirectory() as d:
            w = gguf_writer.GGUFWriter()
            w.add("general.architecture", "qwen35")
            w.add("tokenizer.ggml.tokens", ["a", "b", "<|image_pad|>"])
            w.add("tokenizer.ggml.token_type", [1, 1, 3])
            w.add("qwen35.block_count", 64)
            w.add("qwen35.rope.dimension_sections", [11, 11, 10, 0])
            w.add_f32("token_embd.weight", np.ones((3, 4), np.float32))
            src = w.write(Path(d) / "m.gguf")
            dst = A.vocab_gguf(Path(src))
            self.assertEqual(dst, Path(d) / "m-vocab.gguf")
            g, h = gguf_reader.GGUFFile(src), gguf_reader.GGUFFile(dst)
            self.assertEqual(h.metadata, g.metadata)
            self.assertEqual((len(g.tensors), len(h.tensors)), (1, 0))
            self.assertLess(dst.stat().st_size, Path(src).stat().st_size)
            t = dst.stat().st_mtime_ns
            self.assertEqual(A.vocab_gguf(Path(src)), dst)   # (not written again while the source is older)
            self.assertEqual(dst.stat().st_mtime_ns, t)


class TierCVision(unittest.TestCase):
    """v1.3.277: images on DeepSeek V4.1 (every V4.1 key) and Hy4-flash through strata-vision, SenseNova-Loop-9B through
    abyss-vision."""

    @staticmethod
    def gguf(path: Path, kv: list) -> None:
        def s_(v):
            b = v.encode()
            return len(b).to_bytes(8, "little") + b
        out = []
        for k, v in kv:
            if isinstance(v, str):
                out.append(s_(k) + (8).to_bytes(4, "little") + s_(v))
            elif isinstance(v, list):
                out.append(s_(k) + (9).to_bytes(4, "little") + (8).to_bytes(4, "little") +
                           len(v).to_bytes(8, "little") + b"".join(s_(x) for x in v))
            else:
                out.append(s_(k) + (4).to_bytes(4, "little") + int(v).to_bytes(4, "little"))
        hdr = (0x46554747).to_bytes(4, "little") + (3).to_bytes(4, "little") + (7).to_bytes(8, "little") + \
            len(out).to_bytes(8, "little")
        path.write_bytes(hdr + b"".join(out) + b"\0" * 64)   # (tensor infos / data: not read)

    def test_the_pins(self):
        self.assertEqual(A.DS41_MMPROJ["1017"]["repo"], "unsloth/DeepSeek-V4.1-Flash-1017-GGUF")
        self.assertEqual(A.DS41_MMPROJ["1214"]["repo"], "unsloth/DeepSeek-V4.1-Flash-1214-GGUF")
        # (1214's at the commit its GGUFs are pinned to; a retrained tower: not 1017's file)
        self.assertEqual(A.DS41_MMPROJ["1214"]["revision"], A.MODELS["v41-1214-ud"]["revision"])
        self.assertNotEqual(A.DS41_MMPROJ["1017"]["file"][2], A.DS41_MMPROJ["1214"]["file"][2])
        self.assertEqual(A.HY4_MMPROJ["file"][:2], ("mmproj-Hy4-flash-bf16.gguf", 1044397440))
        for pin in (*A.DS41_MMPROJ.values(), A.HY4_MMPROJ):
            self.assertEqual(len(pin["revision"]), 40)
            self.assertEqual(len(pin["file"][2]), 64)

    def test_vision_vocab_keeps_the_tokenizer_under_a_known_arch(self):
        import gguf_reader
        with tempfile.TemporaryDirectory() as t:
            src = Path(t) / "m-00001-of-00002.gguf"
            self.gguf(src, [("general.architecture", "deepseek41"), ("deepseek41.block_count", 43),
                            ("tokenizer.ggml.model", "gpt2"), ("tokenizer.ggml.pre", "joyai-llm"),
                            ("tokenizer.ggml.tokens", ["a", "b", "<|x|>"]), ("tokenizer.ggml.bos_token_id", 0)])
            for which, arch, width in (("dsv41", "llama", 5120), ("hy4", "qwen2vl", 3072)):
                dst = A.vision_vocab_gguf(src, which, Path(t) / f"{which}.gguf")
                g = gguf_reader.GGUFFile(str(dst))
                md = g.metadata
                self.assertEqual(md["general.architecture"], arch)
                self.assertEqual(md[f"{arch}.embedding_length"], width)
                self.assertEqual(md["tokenizer.ggml.pre"], "default")
                self.assertEqual(md["tokenizer.ggml.tokens"], ["a", "b", "<|x|>"])
                self.assertEqual(md["tokenizer.ggml.bos_token_id"], 0)
                self.assertNotIn("deepseek41.block_count", md)
                self.assertEqual(len(g.tensors), 0)
            self.assertEqual(gguf_reader.GGUFFile(str(Path(t) / "hy4.gguf")).metadata["qwen2vl.rope.dimension_sections"],
                             [12, 10, 10, 0])

    def run_step(self, d: Path, key: str, pin: dict, which: str, extra=None, bias=True, gpus=({"index": 0},),
                 backend="cuda", **kw):
        import abyss as M
        cfg = d / f"abyss-{key}.json"
        cfg.write_text(json.dumps({"exe": "x"}), encoding="utf-8")
        pack = d / "pack"
        pack.mkdir(exist_ok=True)
        if bias:
            (pack / "exp_probs_b_vl.f32").write_bytes(b"\0" * 4)
        src = d / "m.gguf"
        self.gguf(src, [("general.architecture", "deepseek41"), ("tokenizer.ggml.model", "gpt2")])
        vexe = d / "strata-vision"
        vexe.write_text("")
        urls = []

        def fetch(url, dst, name):
            urls.append(url)
            Path(dst).write_bytes(b"\0" * 16)
        pin = {**pin, "file": (pin["file"][0], 16, "0" * 64)}
        a = Namespace(no_vision=False, yes=True, download_model=True, nvcc=None, arch=None, _prebuilt=False)
        with mock.patch.object(A.S, "download", side_effect=fetch), mock.patch.object(A, "verified", return_value=True), \
                mock.patch.object(A.S, "step"), mock.patch.object(A.S, "ok"), mock.patch.object(A.S, "say"), \
                mock.patch.object(A.S, "fail", side_effect=SystemExit), mock.patch.object(M, "VEXE", vexe), \
                mock.patch.object(M, "read_json", return_value={"src": "h", "archs": ["120a"]}), \
                mock.patch.object(A.S, "source_hash", return_value="h"), \
                mock.patch.object(A, "cuda_archs", return_value="120a"), \
                mock.patch.object(M, "compile_vision") as comp:
            A.vision_sv_step(a, d / "data", src, pack, cfg, list(gpus), backend, pin, which, "T", extra, **kw)
        comp.assert_not_called()
        return json.loads(cfg.read_text(encoding="utf-8")).get("vision"), urls, pin

    def test_dsv41_names_strata_vision_its_pin_and_a_vocab(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            v, urls, pin = self.run_step(d, "v41-1214", A.DS41_MMPROJ["1214"], "dsv41", {"no_flash_attn": True})
            self.assertEqual(urls, [f"https://huggingface.co/{pin['repo']}/resolve/{pin['revision']}/{pin['file'][0]}"])
            self.assertEqual(v, {"exe": str(d / "strata-vision"), "mmproj": str(d / "data" / "models" / pin["repo"] /
                                                                              pin["file"][0]),
                                 "model": str(d / "pack" / "vision-vocab.gguf"), "gpu": True, "no_flash_attn": True})
            self.assertTrue((d / "pack" / "vision-vocab.gguf").exists())

    def test_muse_resident_or_on_the_cpu(self):
        # (a dense model: no expert cache to lend - the encoder resident on the GPU, or on the CPU; a stand-in vocabulary)
        for resident, where in ((True, {"gpu": True, "resident": True}), (False, {"gpu": False})):
            with tempfile.TemporaryDirectory() as t:
                d = Path(t)
                v, urls, pin = self.run_step(d, "muse-glimmer", A.MUSE_MMPROJ, "muse", {"max_tokens": 1024}, bias=False,
                                             resident=resident)
                self.assertEqual(urls, [f"https://huggingface.co/{pin['repo']}/resolve/{pin['revision']}/{pin['file'][0]}"])
                self.assertEqual(v, {"exe": str(d / "strata-vision"),
                                     "mmproj": str(d / "data" / "models" / pin["repo"] / pin["file"][0]),
                                     "model": str(d / "pack" / "vision-vocab.gguf"), "max_tokens": 1024, **where})

    def test_dsv41_without_the_router_bias_stays_text_only(self):
        with tempfile.TemporaryDirectory() as t:
            v, urls, _ = self.run_step(Path(t), "v41", A.DS41_MMPROJ["1017"], "dsv41", bias=False)
            self.assertIsNone(v)
            self.assertEqual(urls, [])

    def test_hy4_and_the_skips(self):
        with tempfile.TemporaryDirectory() as t:
            v, _, _ = self.run_step(Path(t), "hy4", A.HY4_MMPROJ, "hy4")
            self.assertEqual((v["gpu"], "no_flash_attn" in v), (True, False))
        for kw in ({"backend": "hip"}, {"gpus": ({"index": 0}, {"index": 1})}):
            with tempfile.TemporaryDirectory() as t:
                self.assertIsNone(self.run_step(Path(t), "hy4", A.HY4_MMPROJ, "hy4", **kw)[0])

    def test_gemma4_reads_the_vocabulary_from_the_model(self):
        # (the pinned llama.cpp knows gemma4: the model's own GGUF, no vision-vocab.gguf; 280 rows a picture)
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            v, urls, pin = self.run_step(d, "gemma4", A.GEMMA4_MMPROJ, "gemma4", {"max_tokens": 280}, bias=False)
            self.assertEqual(urls, [f"https://huggingface.co/{pin['repo']}/resolve/{pin['revision']}/mmproj-BF16.gguf"])
            self.assertEqual(v, {"exe": str(d / "strata-vision"), "mmproj": str(d / "data" / "models" / pin["repo"] /
                                                                              "mmproj-BF16.gguf"),
                                 "model": str(d / "m.gguf"), "gpu": True, "max_tokens": 280})
            self.assertFalse((d / "pack" / "vision-vocab.gguf").exists())
        for kw in ({"backend": "hip"}, {"gpus": ({"index": 0}, {"index": 1})}):
            with tempfile.TemporaryDirectory() as t:
                self.assertIsNone(self.run_step(Path(t), "gemma4", A.GEMMA4_MMPROJ, "gemma4", bias=False, **kw)[0])

    def test_nemochonk_names_its_pin_a_vocab_and_the_cap(self):
        # (the pinned llama.cpp does not know nemochonk: the pack's vision-vocab.gguf; 2,116 image tokens a picture)
        import gguf_reader
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            v, urls, pin = self.run_step(d, "nemochonk-nano-ud", A.NEMOCHONK_MMPROJ, "nemochonk",
                                         {"max_tokens": A.NEMOCHONK_IMAGE_TOKENS}, bias=False)
            self.assertEqual(urls, [f"https://huggingface.co/{pin['repo']}/resolve/{pin['revision']}/mmproj-BF16.gguf"])
            self.assertEqual(v, {"exe": str(d / "strata-vision"), "mmproj": str(d / "data" / "models" / pin["repo"] /
                                                                              "mmproj-BF16.gguf"),
                                 "model": str(d / "pack" / "vision-vocab.gguf"), "gpu": True, "max_tokens": 2116})
            md = gguf_reader.GGUFFile(str(d / "pack" / "vision-vocab.gguf")).metadata
            self.assertEqual((md["general.architecture"], md["llama.embedding_length"]), ("llama", 3072))
        for kw in ({"backend": "hip"}, {"gpus": ({"index": 0}, {"index": 1})}):
            with tempfile.TemporaryDirectory() as t:
                self.assertIsNone(self.run_step(Path(t), "nemochonk-nano-ud", A.NEMOCHONK_MMPROJ, "nemochonk",
                                                bias=False, **kw)[0])

    def test_the_setup_asks_for_images(self):
        src = Path(A.__file__).read_text(encoding="utf-8")
        self.assertIn("if a.model in V41_KEYS:   # (strata-vision", src)
        self.assertIn('DS41_MMPROJ["1017" if a.model in V41_1017_KEYS else "1214"]', src)
        self.assertIn('if a.model in HY4_KEYS:   # (strata-vision', src)
        self.assertIn("sensenova-loop-9b", A.QWEN35_MMPROJ)
        self.assertIn("dsv41v_patch.py", (Path(A.__file__).parent.parent / "abyss.py").read_text(encoding="utf-8"))


class InklingMiniVision(unittest.TestCase):
    """vision_ink_step (Inkling 2 Mini's images): ggml-org's BF16 mmproj at the pinned commit (size and SHA-256 fixed),
    downloaded once into the repo's folder and named in the config's "vision" (prep inkling2v); nothing on AMD, with two
    GPUs, --no-vision or an engine without abyss-vision."""
    REV = "0bdc580634ceac4c4d921f452777bf44228de9af"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.data = d / "data"
        self.exe = d / "build" / "abyss"
        self.exe.parent.mkdir()
        self.exe.write_text("")
        self.exe.with_name("abyss-vision").write_text("")
        self.cfg = d / "abyss-inkling2mini-q4_k_xl.json"
        self.cfg.write_text(json.dumps({"exe": str(self.exe)}), encoding="utf-8")
        self.gguf = d / "Inkling-2-Mini-UD-Q4_K_XL.gguf"
        self.fname, self.size, _ = A.INK2M_MMPROJ["file"]
        self.dst = self.data / "models" / "ggml-org" / "Inkling-2-Mini-GGUF" / self.fname

    def tearDown(self):
        self.tmp.cleanup()

    def fetch(self, url, dst, name):
        self.urls.append(url)
        Path(dst).write_bytes(b"\0" * 16)

    def run_step(self, gpus=None, backend="cuda", no_vision=False):
        self.urls = []
        a = Namespace(no_vision=no_vision, yes=True, download_model=True)
        with mock.patch.object(A.S, "download", side_effect=self.fetch), mock.patch.object(A, "verified", return_value=True), \
                mock.patch.object(A.S, "step"), mock.patch.object(A.S, "ok"), mock.patch.object(A.S, "say"), \
                mock.patch.object(A.S, "fail", side_effect=SystemExit), \
                mock.patch.object(A, "INK2M_MMPROJ", {**A.INK2M_MMPROJ, "file": (self.fname, 16, "0" * 64)}):
            A.vision_ink_step(a, self.data, self.gguf, self.cfg, gpus or [{"index": 0}], backend)
        return json.loads(self.cfg.read_text(encoding="utf-8")).get("vision")

    def test_the_pinned_file(self):
        m = A.INK2M_MMPROJ
        self.assertEqual((m["repo"], m["revision"]), ("ggml-org/Inkling-2-Mini-GGUF", self.REV))
        self.assertEqual(m["file"][:2], ("mmproj-Inkling-2-Mini-BF16.gguf", 641805984))
        self.assertEqual(len(m["file"][2]), 64)

    def test_downloaded_once_and_named(self):
        v = self.run_step()
        self.assertEqual(self.urls, [f"https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/resolve/{self.REV}/{self.fname}"])
        self.assertEqual(v, {"exe": str(self.exe.with_name("abyss-vision")), "mmproj": str(self.dst),
                             "model": str(self.gguf), "gpu": True, "prep": "inkling2v"})
        self.run_step()   # (set up already: nothing fetched again)
        self.assertEqual(self.urls, [])
        conf = json.loads(self.cfg.read_text(encoding="utf-8"))
        del conf["vision"]
        self.cfg.write_text(json.dumps(conf), encoding="utf-8")
        self.assertEqual(self.run_step()["mmproj"], str(self.dst))   # (a new config: the file on disk, no download)
        self.assertEqual(self.urls, [])

    def test_skipped(self):
        self.assertIsNone(self.run_step(no_vision=True))
        self.assertIsNone(self.run_step(backend="hip"))
        self.assertIsNone(self.run_step(gpus=[{"index": 0}, {"index": 1}]))
        self.exe.with_name("abyss-vision").unlink()
        self.assertIsNone(self.run_step())
        self.assertEqual(self.urls, [])


class VenvLayout(unittest.TestCase):
    """The .venv's programs where Windows puts them (issue #39): Scripts/<name>.exe, bin/<name> elsewhere."""

    def test_windows_and_posix_paths(self):
        with mock.patch.object(A, "ROOT", Path("/abyss")):
            self.assertEqual(A.venv_bin("cmake", windows=True), Path("/abyss/.venv/Scripts/cmake.exe"))
            self.assertEqual(A.venv_bin("python", windows=False), Path("/abyss/.venv/bin/python"))

    def test_build_engine_uses_the_windows_layout(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(A, "ROOT", Path(d)), \
                mock.patch.object(A, "WIN", True), mock.patch.object(A.S, "run") as run, \
                mock.patch.object(A, "configured_archs", return_value=None):
            (Path(d) / "build").mkdir()
            nvcc = Path(d) / "nvcc"
            nvcc.touch()
            A.build_engine(None, [{"arch": "89", "name": "RTX 4090"}], str(nvcc))
            calls = [[str(c) for c in call.args[0]] for call in run.call_args_list]
        scripts = str(Path(d) / ".venv" / "Scripts")
        self.assertEqual(calls[0][0], str(Path(scripts) / "cmake.exe"))
        self.assertIn(f"-DCMAKE_MAKE_PROGRAM={Path(scripts) / 'ninja.exe'}", calls[0])
        self.assertEqual(calls[-1][0], str(Path(scripts) / "cmake.exe"))


class LinkMirror(unittest.TestCase):
    """#56: a plain mirror of the Hugging Face repo (a quant's file at the repo's top level) is linked into setup's
    quant folder instead of stopping at "the model is not downloaded"."""

    def test_links_a_flat_mirror(self):
        with tempfile.TemporaryDirectory() as d:
            flat, mdir = Path(d) / "unsloth" / "Inkling-2-Mini-GGUF", Path(d) / "unsloth" / "Inkling-2-Mini-GGUF" / "UD-Q4_K_XL"
            flat.mkdir(parents=True)
            (flat / "Inkling-2-Mini-UD-Q4_K_XL.gguf").write_bytes(b"GGUF")
            self.assertTrue(A.link_mirror(flat, mdir, ["Inkling-2-Mini-UD-Q4_K_XL.gguf"]))
            link = mdir / "Inkling-2-Mini-UD-Q4_K_XL.gguf"
            self.assertTrue(link.is_symlink())
            self.assertEqual(link.read_bytes(), b"GGUF")
            self.assertTrue((flat / "Inkling-2-Mini-UD-Q4_K_XL.gguf").is_file())   # (the mirror is left as it is)

    def test_links_nothing_when_a_file_is_missing(self):
        with tempfile.TemporaryDirectory() as d:
            flat, mdir = Path(d) / "r", Path(d) / "r" / "Q4_K_M"
            (flat / "Q4_K_M").mkdir(parents=True)
            (flat / "Q4_K_M" / "a-00001-of-00002.gguf").write_bytes(b"1")
            self.assertFalse(A.link_mirror(flat, mdir, ["Q4_K_M/a-00001-of-00002.gguf", "Q4_K_M/a-00002-of-00002.gguf"]))
            self.assertFalse((mdir / "a-00002-of-00002.gguf").exists())
            self.assertFalse((mdir / "a-00001-of-00002.gguf").is_symlink())


class SameBytesRepos(unittest.TestCase):
    """huihui-ai's 1214 abliterated keeps unsloth's shards 4-5: a checked unsloth file of the same SHA-256 is
    hard-linked into huihui's quant folder instead of downloaded again."""

    def test_huihuis_patch_over_gsq(self):
        m, g = A.MODELS["v41-1214-gsq-hh"], A.MODELS["v41-1214-gsq"]
        self.assertEqual((m["repo"], m["revision"]), (g["repo"], g["revision"]))
        self.assertTrue(all("v41-1214-gsq-hh" in k for k in (A.V41_KEYS, A.DSPARK_1214_KEYS)))
        files = [(p, 4, h) for p, _, h in m["files_by_quant"]["IQ1_M"]]
        names = [Path(f[0]).name for f in files]
        with tempfile.TemporaryDirectory() as d, mock.patch.object(A, "side_file", side_effect=lambda a, r, p, *x: Path(p)) as sf, \
                mock.patch.object(A.S, "run") as run, mock.patch.object(A.S, "check_shards"), \
                mock.patch.object(A.S, "ok"), mock.patch.object(A.S, "say"), mock.patch.object(A, "verified", return_value=True) as ver:
            mdir = Path(d) / "models" / m["repo"] / "IQ1_M"
            mdir.mkdir(parents=True)
            for n in names:
                (mdir / n).write_bytes(b"base")
            run.side_effect = lambda cmd, **k: [(Path(cmd[4]) / Path(c).name).write_bytes(b"hhhh") for c in cmd[5:-1]]
            rdir, got = A.tensor_patch_step(Namespace(), Path(d), m, mdir, files)
            self.assertEqual(rdir, mdir.with_name("IQ1_M-huihui"))
            self.assertEqual([(rdir / n).read_bytes() for n in names], [b"base"] * 3 + [b"hhhh"] * 3 + [b"base"])
            self.assertTrue(all((mdir / n).read_bytes() == b"base" for n in names))
            self.assertEqual([f[0] for f in got], names)
            self.assertEqual({c[0][6] for c in sf.call_args_list}, {m["tensor_patch"]["revision"]})
            A.tensor_patch_step(Namespace(), Path(d), m, mdir, files)
            self.assertEqual(run.call_count, 1)   # (written once)
            ver.return_value = False
            with self.assertRaises(SystemExit):
                A.tensor_patch_step(Namespace(), Path(d), m, mdir, files)

    def test_atomics_uncensored_keeps_the_gsq_shards_1_to_3(self):
        m, g = A.MODELS["v41-1214-gsq-unc"], A.MODELS["v41-1214-gsq"]
        self.assertEqual(A.SAME_BYTES_REPOS[m["repo"]], (g["repo"],))
        self.assertTrue(all(m["repo"] != g["repo"] and "v41-1214-gsq-unc" in k for k in (A.V41_KEYS, A.DSPARK_1214_KEYS)))
        self.assertNotIn("v41-1214-gsq-unc", A.ABL_FILES)
        for q in m["quants"]:
            pairs = list(zip(m["files_by_quant"][q], g["files_by_quant"][q]))
            self.assertEqual(len(pairs), 7)
            self.assertTrue(all(Path(x[0]).name == Path(y[0]).name and len(x[2]) == 64 for x, y in pairs))
            self.assertEqual([x[2] == y[2] for x, y in pairs], [True] * 3 + [False] * 4)

    def test_e312_takes_istas_engram_file(self):
        m, src = A.MODELS["v41-1214-e312"], A.MODELS["v41-1214-ista-gsq"]
        self.assertEqual(A.REVISIONS[m["repo"]], m["revision"])
        self.assertTrue(all("v41-1214-e312" in k for k in (A.V41_KEYS, A.DSPARK_1214_KEYS)))
        self.assertNotIn("v41-1214-e312", A.V41_1017_KEYS)
        self.assertNotIn("v41-1214-e312", A.ABL_FILES)
        files = m["files_by_quant"]["IQ2_XXS"]
        self.assertEqual([f[0][-19:] for f in files], [f"{k:05d}-of-00006.gguf" for k in range(1, 7)])
        self.assertEqual(m["gb"], -(-sum(f[1] for f in files) // 10 ** 9))
        repo, mdir, (eng,) = A.engram_from_group(m, Path("/m"))
        self.assertEqual((repo, mdir), (src["repo"], Path("/m")))
        self.assertIn(eng, src["files_by_quant"]["IQ1_M"])
        self.assertEqual(A.iq_pack_args(m, Path("/m"))[-2:], ["--engram", str(Path("/m") / eng[0])])

    def test_huihui_links_unsloths_shard(self):
        hh = A.MODELS["v41-1214-huihui"]["files_by_quant"]["UD-IQ1_M"]
        ud = dict((Path(p).name, h) for p, _, h in A.MODELS["v41-1214-ud"]["files_by_quant"]["UD-IQ1_M"])
        shared = [f for f in hh if ud.get(Path(f[0]).name) == f[2]]
        self.assertEqual([Path(f[0]).name[-14:] for f in shared], ["00004-of-00005.gguf"[-14:], "00005-of-00005.gguf"[-14:]])
        with tempfile.TemporaryDirectory() as d:
            src_dir = Path(d) / "unsloth" / "DeepSeek-V4.1-Flash-1214-GGUF" / "UD-IQ1_M"
            src_dir.mkdir(parents=True)
            path, _, sha = shared[0]
            src = src_dir / Path(path).name
            src.write_bytes(b"GGUF")
            st = src.stat()
            src.with_name(src.name + ".sha256").write_text(f"{sha} {st.st_size} {int(st.st_mtime)}")
            mdir = Path(d) / "huihui-ai" / "Huihui-DeepSeek-V4.1-Flash-1214-GGUF" / "UD-IQ1_M"
            repos = ("huihui-ai/Huihui-DeepSeek-V4.1-Flash-1214-GGUF",
                     *A.SAME_BYTES_REPOS["huihui-ai/Huihui-DeepSeek-V4.1-Flash-1214-GGUF"])
            f = (path, 4, sha)
            self.assertTrue(any(A.same_file_linked(Path(d) / r, mdir, f) for r in repos))
            self.assertTrue(os.path.samefile(src, mdir / src.name))
            self.assertFalse(A.same_file_linked(Path(d) / repos[0], mdir / "x", (hh[0][0], 4, hh[0][2])))


class IstaEngramShard(unittest.TestCase):
    """ISTA-DASLab's V4.1 1017 GSQ-RCO and its Coder: 5 backbone shards + one Engram file (the same SHA-256 in both
    repos and every quant) that setup hard-links as shard 6, the name iq_pack.py opens."""

    def test_entries(self):
        eng = {}
        for key in ("v41-gsq", "v41-coder"):
            m = A.MODELS[key]
            self.assertIn(key, A.V41_KEYS)
            self.assertIn(key, A.V41_1017_KEYS)
            self.assertNotIn(key, A.DSPARK_1214_KEYS)
            for q in m["quants"]:
                files = m["files_by_quant"][q]
                self.assertEqual(len(files), 6)
                self.assertTrue(all(len(h) == 64 for _, _, h in files))
                self.assertTrue(Path(files[0][0]).name.endswith("-00001-of-00006.gguf"))
                e = [f for f in files if Path(f[0]).name == A.ENGRAM_SHARD6[m["repo"]]]
                self.assertEqual(len(e), 1)
                eng[(key, q)] = e[0][2]
        self.assertEqual(len(set(eng.values())), 1)

    def test_link_as_shard6(self):
        repo = "ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF"
        files = A.MODELS["v41-gsq"]["files_by_quant"]["IQ2_XXS"]
        with tempfile.TemporaryDirectory() as d:
            mdir = Path(d)
            (mdir / A.ENGRAM_SHARD6[repo]).write_bytes(b"GGUF")
            got = A.engram_shard_link(repo, mdir, files)
            self.assertEqual([p.name for p in got], ["DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00006-of-00006.gguf"])
            self.assertTrue(os.path.samefile(got[0], mdir / A.ENGRAM_SHARD6[repo]))
            self.assertEqual(A.engram_shard_link(repo, mdir, files), got)   # (again: kept)
        self.assertEqual(A.engram_shard_link("unsloth/DeepSeek-V4.1-Flash-1214-GGUF", Path("/nonexistent"), files), [])

    def test_coder_takes_the_engram_of_the_unpruned_repo(self):
        self.assertIn("ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF",
                      A.SAME_BYTES_REPOS["ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF"])


class DownloadErrors(unittest.TestCase):
    """Local disk exhaustion is not a network failure and must not enter the retry loop."""

    def test_enospc_stops_instead_of_retrying(self):
        with tempfile.TemporaryDirectory() as d:
            dst = Path(d) / "file.gguf"
            head = mock.Mock()
            head.headers = {"Content-Length": "100"}
            with mock.patch.object(A.S.urllib.request, "urlopen",
                                   side_effect=[head, OSError(errno.ENOSPC, "No space left")]) as opened, \
                    mock.patch.object(A.S, "fail", side_effect=RuntimeError("stop")) as fail, \
                    mock.patch.object(A.S, "hf_refused") as refused, \
                    mock.patch.object(A.S.time, "sleep") as sleep, mock.patch.object(A.S, "progress"):
                with self.assertRaisesRegex(RuntimeError, "stop"):
                    A.S.download("https://example.invalid/file", dst, "file")
            self.assertEqual(opened.call_count, 2)
            self.assertIn("disk space", fail.call_args.args[0])
            refused.assert_not_called()
            sleep.assert_not_called()


class Ista1214Engram(unittest.TestCase):
    """ISTA-DASLab's 1214 GSQ-RCO: 5 backbone shards named of-00005 plus a separate Engram file, passed to the packer
    with --engram instead of linked as shard 6 (which would collide with shard 5)."""

    KEY = "v41-1214-ista-gsq"
    REPO = "ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF"

    def test_entry(self):
        m = A.MODELS[self.KEY]
        self.assertEqual((m["repo"], m["revision"]), (self.REPO, "02631ea947c2548e52b520d72a8fe63d43804bf5"))
        self.assertEqual((m["quant"], m["quants"]), ("IQ1_M", ("IQ1_M", "IQ1_S", "IQ2_XXS")))
        self.assertEqual((m["prefix"], m["model_name"]),
                         ("dsv41-1214-ista-gsq", "deepseek-v4.1-flash-1214-ista-gsq-rco"))
        self.assertIn(self.KEY, A.V41_KEYS)
        self.assertIn(self.KEY, A.DSPARK_1214_KEYS)
        self.assertNotIn(self.KEY, A.V41_1017_KEYS)
        self.assertEqual(m["engram_file"], "DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf")
        self.assertNotIn(self.REPO, A.ENGRAM_SHARD6)
        self.assertEqual(set(m["files_by_quant"]), set(m["quants"]))
        want = {
            "IQ1_M": [
                ("00001-of-00005.gguf", 5779749,
                 "d382675d3c36746e39bc332d8917df124b4f27c8383c4ae3700cf436d4dcbf60"),
                ("00002-of-00005.gguf", 39906244064,
                 "733b153bb47ba1e4e988f0ce4e293a2181c76379cdd8987342ef5aa204dc43e8"),
                ("00003-of-00005.gguf", 39052700384,
                 "d1847b0e7cffc0fca110de5107ecb17055c06dcce3140e84b30e28ad301291ca"),
                ("00004-of-00005.gguf", 39715165312,
                 "ce383262780b36df5e2ab1f0395b4c0eb0f95d37d1c722dfd5b543ab71f34665"),
                ("00005-of-00005.gguf", 2359809152,
                 "9d989b9513fee606692b72cbcd64ea443d99fec89cd634074c1beaa5f35fa105"),
            ],
            "IQ1_S": [
                ("00001-of-00005.gguf", 5779749,
                 "ff517301221edbf118db71da53ac416d99e2b0de1222eab9d75d633e1b44e3f2"),
                ("00002-of-00005.gguf", 20674880256,
                 "57b587cdfea6fcb396cd8935a9accc7d696a062d7cf8c90e1861d28b364a806e"),
                ("00003-of-00005.gguf", 19119145088,
                 "5579211f9f7efe8cbdeac62a7ddf322b614a2600f0dffb8a740be216036e30fe"),
                ("00004-of-00005.gguf", 39443632000,
                 "888a290b3c3462187c3bd5ea44bc19c90c54f9e8decd8ebe8dad27ce1ec2e564"),
                ("00005-of-00005.gguf", 24596993728,
                 "d7b32ac2e780d6fe4ccd9785c41d380df6c7b003d7d737f4f72c301152a15db8"),
            ],
            "IQ2_XXS": [
                ("00001-of-00005.gguf", 5779751,
                 "821a0a6fed78fd0e20cddb78a2fca1b48279dc68041f0d7d15b6b25dad69cbbf"),
                ("00002-of-00005.gguf", 39822993184,
                 "735a420392c1d334efeeb51d6e419aae7ddd8ed72489c8d2f9f35293933db723"),
                ("00003-of-00005.gguf", 39185697280,
                 "d1e2283185acfb61d0829f524f5397dbbdbdffaadd0491705c7b8415847099d7"),
                ("00004-of-00005.gguf", 38856356416,
                 "440ee858b909d66a2e1cb09a39dbda60901ad2a25ce2d919e777ff4249988735"),
                ("00005-of-00005.gguf", 20934862400,
                 "d94ab5ae0c9d0ec6807d1c47b485c1afd6af512b7202835c7ac459b63b4f4f5d"),
            ],
        }
        eng = ("DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf", 110595290720,
               "ddac0174e07f396ddf1933e651b6e595681cadee1bb8719179ccae79fd3c214a")
        for q in m["quants"]:
            files = m["files_by_quant"][q]
            self.assertEqual(len(files), 6)
            self.assertEqual([Path(p).name for p, _, _ in files[:-1]],
                             [m["prefix_tmpl"].format(q=q) + tail for tail, _, _ in want[q]])
            self.assertEqual([(s, h) for _, s, h in files[:-1]], [(s, h) for _, s, h in want[q]])
            self.assertEqual(Path(files[-1][0]).name, m["engram_file"])
            self.assertEqual(files[-1][1:], eng[1:])
            self.assertEqual(files[-1][2], eng[2])
        self.assertEqual(m["gb_by_quant"], {"IQ1_S": 104, "IQ2_XXS": 139})

    def test_does_not_link_as_shard6_and_packs_with_engram_arg(self):
        m = A.MODELS[self.KEY]
        files = m["files_by_quant"]["IQ1_M"]
        with tempfile.TemporaryDirectory() as d:
            mdir = Path(d)
            # Real shard 5 + separate Engram: a shard-6 link helper would target and potentially keep shard 5.
            for p, _, _ in files:
                (mdir / Path(p).name).write_bytes(b"GGUF")
            before = {p.name: p.read_bytes() for p in mdir.iterdir()}
            self.assertEqual(A.engram_shard_link(self.REPO, mdir, files), [])
            self.assertEqual({p.name: p.read_bytes() for p in mdir.iterdir()}, before)
            self.assertEqual(len(list(mdir.glob("*-of-00005.gguf"))), 5)
            self.assertFalse(list(mdir.glob("*-of-00006.gguf")))
            want = ["--compat-bf16", "--engram", str(mdir / m["engram_file"])]
            self.assertEqual(A.iq_pack_args(m, mdir), want)
            self.assertEqual(A.iq_pack_args(m, mdir), want)   # (no mutation of the model's pack_args)
            self.assertNotIn("pack_args", m)
        self.assertEqual(A.iq_pack_args(A.MODELS["v41-1214-gsq"], Path("/x")), ["--compat-bf16"])

    def test_mxfp8_option_applies_to_every_quant(self):
        m = A.MODELS[self.KEY]
        opt = A.engram_option(m, "mxfp8")
        self.assertEqual(opt["repo"], "unsloth/DeepSeek-V4.1-Flash-1214-GGUF")
        self.assertEqual(opt["revision"], "931179adaf9343a371ad5db25364c5e49b3a7cde")
        self.assertEqual(opt["file"], (
            "engram/DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file", 202758032592,
            "74c016d8a6e0a60c42691bf811750b8de39001e46262bd93334d692270ebbb80"))
        self.assertIsNone(A.engram_option(m, None))
        self.assertIsNone(A.engram_option(m, "iq4nl"))
        for q in m["quants"]:
            files = m["files_by_quant"][q]
            self.assertEqual(len(A.engram_files(m, files, None)), 6)
            selected = A.engram_files(m, files, opt)
            self.assertEqual(len(selected), 5)
            self.assertEqual(selected, list(files[:-1]))
            with tempfile.TemporaryDirectory() as d:
                mdir = Path(d)
                alternate = mdir / opt["file"][0]
                self.assertEqual(A.iq_pack_args(m, mdir, alternate),
                                 ["--compat-bf16", "--engram", str(alternate)])
        with self.assertRaisesRegex(ValueError, "--engram mxfp8"):
            A.engram_option(A.MODELS["v41-1214-gsq"], "mxfp8")

    def test_mxfp8_side_file_uses_the_source_repo_mirror(self):
        m = A.MODELS[self.KEY]
        opt = m["engram_mxfp8"]
        rel = opt["file"][0]
        body = b"GGUF"
        sha = hashlib.sha256(body).hexdigest()
        with tempfile.TemporaryDirectory() as d:
            models = Path(d) / "models"
            mirror = models / opt["repo"] / rel
            mirror.parent.mkdir(parents=True)
            mirror.write_bytes(body)   # a plain mirror: no .sha256 sidecar required
            mdir = models / self.REPO / "IQ1_S"
            a = Namespace(download_model=False, yes=False)
            with mock.patch.object(A, "verified", return_value=True), \
                    mock.patch.object(A.S, "download") as dl, mock.patch.object(A.S, "say"), mock.patch.object(A.S, "ok"):
                got = A.side_file(a, opt["repo"], rel, mdir, "table", (rel, len(body), sha), opt["revision"])
            dl.assert_not_called()
            self.assertTrue(os.path.samefile(got, mirror))

    def test_mxfp8_side_file_checks_free_space_before_download(self):
        opt = A.MODELS[self.KEY]["engram_mxfp8"]
        rel, size, sha = opt["file"]
        with tempfile.TemporaryDirectory() as d:
            mdir = Path(d) / "models" / self.REPO / "IQ1_S"
            a = Namespace(download_model=True, yes=True)
            with mock.patch.object(A.shutil, "disk_usage", return_value=Namespace(free=1)), \
                    mock.patch.object(A.S, "download") as dl, \
                    mock.patch.object(A.S, "fail", side_effect=SystemExit("space")) as fail, \
                    mock.patch.object(A.S, "say"):
                with self.assertRaises(SystemExit):
                    A.side_file(a, opt["repo"], rel, mdir, "table", (rel, size, sha), opt["revision"])
            dl.assert_not_called()
            self.assertIn("needs", fail.call_args.args[0])

    def test_side_file_space_check_allows_exact_remaining_space(self):
        opt = A.MODELS[self.KEY]["engram_mxfp8"]
        rel = opt["file"][0]
        body = b"GGUF-data"
        sha = hashlib.sha256(body).hexdigest()
        with tempfile.TemporaryDirectory() as d:
            mdir = Path(d) / "models" / self.REPO / "IQ1_S"
            dst = mdir / rel
            dst.parent.mkdir(parents=True)
            dst.with_name(dst.name + ".part").write_bytes(body[:2])

            def complete(url, path, what):
                path.write_bytes(body)

            a = Namespace(download_model=True, yes=True)
            with mock.patch.object(A.shutil, "disk_usage", return_value=Namespace(free=len(body) - 2)), \
                    mock.patch.object(A.S, "download", side_effect=complete) as dl, \
                    mock.patch.object(A, "verified", return_value=True), \
                    mock.patch.object(A.S, "say"), mock.patch.object(A.S, "ok"):
                got = A.side_file(a, opt["repo"], rel, mdir, "table", (rel, len(body), sha), opt["revision"])
            self.assertEqual(got, dst)
            dl.assert_called_once()

    def test_a_config_naming_another_pack_is_rewritten(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = Path(d) / "abyss-test.json"
            pack = Path(d) / "pack"
            other = Path(d) / "pack-mxfp8"
            self.assertFalse(A.config_pack_differs(cfg, pack))
            cfg.write_text(json.dumps({"args": ["--glm-pack", str(pack), "--max-context", "262144"]}))
            self.assertFalse(A.config_pack_differs(cfg, pack))
            self.assertTrue(A.config_pack_differs(cfg, other))
            cfg.write_text("not json")
            self.assertFalse(A.config_pack_differs(cfg, other))

    def test_automatic_pack_rewrite_preserves_user_settings(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            cfg = root / "abyss-test.json"
            pack = root / "pack-mxfp8"
            old = {
                "exe": "old/strata",
                "args": ["--glm-pack", str(root / "pack"), "--max-context", "12345", "--prefill", "custom"],
                "port": 9001,
                "lib_dirs": ["/old/rocm"],
                "vision": {"exe": "/vision", "mmproj": "/mmproj",
                           "model": str(root / "pack" / "vision-vocab.gguf"), "prep": "dsv41", "max_tokens": 77},
                "sampling": {"temperature": 0.3},
                "env": {"CUSTOM": "keep"},
                "custom": {"x": 1},
            }
            cfg.write_text(json.dumps(old), encoding="utf-8")

            def migrate(path):
                conf = json.loads(path.read_text(encoding="utf-8"))
                conf["exe"] = "new/abyss"
                path.write_text(json.dumps(conf), encoding="utf-8")
                return True

            with mock.patch.object(A, "ROOT", root), \
                    mock.patch.object(A.S, "engine_path", return_value=Path("/engine")), \
                    mock.patch.object(A, "venv_bin", return_value="/python"), \
                    mock.patch.object(A.S, "migrate_config_exe", side_effect=migrate) as migrated, \
                    mock.patch.object(A.S, "ok") as ok:
                A.write_config("test", pack, 262144, None, True, None,
                               {"env": {"NEW": "1"}, "lib_dirs": ["/new/rocm"]},
                               A.MODELS[self.KEY], preserve_user=True)
            got = json.loads(cfg.read_text(encoding="utf-8"))
            self.assertEqual(got["args"], ["--glm-pack", str(pack), "--max-context", "12345", "--prefill", "custom"])
            self.assertEqual(got["tokenizer"], str(pack / "tokenizer"))
            self.assertEqual(got["exe"], "new/abyss")
            self.assertEqual(got["lib_dirs"], ["/new/rocm"])
            self.assertEqual(got["vision"], {**old["vision"], "model": str(pack / "vision-vocab.gguf")})
            for key in ("port", "sampling", "env", "custom"):
                self.assertEqual(got[key], old[key], key)
            migrated.assert_called_once_with(cfg)
            messages = [call.args[0] for call in ok.call_args_list if call.args]
            self.assertTrue(any("context 12345" in message for message in messages))
            self.assertFalse(any("context 262144" in message for message in messages))

    def test_automatic_pack_rewrite_keeps_external_vision(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            cfg = root / "abyss-test.json"
            custom = root / "custom-vocab.gguf"
            old = {"args": ["--glm-pack", str(root / "pack")],
                   "vision": {"model": str(custom), "prep": "custom"}}
            cfg.write_text(json.dumps(old), encoding="utf-8")
            with mock.patch.object(A, "ROOT", root), \
                    mock.patch.object(A.S, "engine_path", return_value=Path("/engine")), \
                    mock.patch.object(A, "venv_bin", return_value="/python"), \
                    mock.patch.object(A.S, "migrate_config_exe", return_value=False), mock.patch.object(A.S, "ok"):
                A.write_config("test", root / "pack-mxfp8", 4096, None, True, None, None,
                               A.MODELS[self.KEY], preserve_user=True)
            got = json.loads(cfg.read_text(encoding="utf-8"))
            self.assertEqual(got["vision"], old["vision"])

    def test_config_rewrite_mode(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = Path(d) / "abyss-test.json"
            pack = Path(d) / "pack"
            other = Path(d) / "pack-mxfp8"
            self.assertEqual(A.config_rewrite_mode(cfg, pack, False, True), (False, True, False))
            cfg.write_text(json.dumps({"args": ["--glm-pack", str(pack)]}), encoding="utf-8")
            self.assertEqual(A.config_rewrite_mode(cfg, pack, False, True), (False, False, False))
            self.assertEqual(A.config_rewrite_mode(cfg, other, False, True), (True, False, True))
            self.assertEqual(A.config_rewrite_mode(cfg, other, True, True), (True, True, False))
            # another model: a pack path edited by hand stays, --rewrite-config still writes
            self.assertEqual(A.config_rewrite_mode(cfg, other, False, False), (False, False, False))
            self.assertEqual(A.config_rewrite_mode(cfg, other, True, False), (True, True, False))
            cfg.write_text("not json", encoding="utf-8")
            self.assertEqual(A.config_rewrite_mode(cfg, other, False, True), (False, False, False))

    def test_preserve_user_with_invalid_config_writes_full_config(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            cfg = root / "abyss-test.json"
            cfg.write_text("not json", encoding="utf-8")
            with mock.patch.object(A, "ROOT", root), \
                    mock.patch.object(A.S, "engine_path", return_value=Path("/engine")), \
                    mock.patch.object(A, "venv_bin", return_value="/python"), mock.patch.object(A.S, "ok"):
                A.write_config("test", root / "pack", 4096, None, True, None, None,
                               A.MODELS[self.KEY], preserve_user=True)
            got = json.loads(cfg.read_text(encoding="utf-8"))
            for key in ("exe", "cwd", "model_name", "sampling", "log", "args", "tokenizer"):
                self.assertIn(key, got)

    def test_pack_change_regenerates_missing_vision_vocab(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            pack = root / "pack-mxfp8"
            pack.mkdir()
            (pack / "exp_probs_b_vl.f32").write_bytes(b"")
            exe = root / "vision-engine"
            mmproj = root / "mmproj.gguf"
            exe.write_bytes(b"engine")
            mmproj.write_bytes(b"mmproj")
            source = root / "model.gguf"
            source.write_bytes(b"model")
            vocab_path = pack / "vision-vocab.gguf"
            cfg = root / "abyss-test.json"
            cfg.write_text(json.dumps({"vision": {"exe": str(exe), "mmproj": str(mmproj),
                                                   "model": str(vocab_path), "max_tokens": 77}}), encoding="utf-8")

            def make_vocab(src, which, dst):
                dst.write_bytes(b"vocab")
                return dst

            a = Namespace(no_vision=False, _prebuilt=False, yes=True)
            with mock.patch.dict(sys.modules, {"abyss": mock.Mock()}), \
                    mock.patch.object(A, "vision_vocab_gguf", side_effect=make_vocab) as vocab, \
                    mock.patch.object(A.S, "ask") as ask, mock.patch.object(A.S, "step"), mock.patch.object(A.S, "ok"):
                A.vision_sv_step(a, root, source, pack, cfg, [{"index": 0}], "cuda", {}, "dsv41", "title",
                                 {"max_tokens": 77})
            vocab.assert_called_once_with(source, "dsv41", vocab_path)
            ask.assert_not_called()
            got = json.loads(cfg.read_text(encoding="utf-8"))["vision"]
            self.assertEqual(got["model"], str(vocab_path))
            self.assertEqual(got["max_tokens"], 77)

    def test_second_quant_shares_the_checked_engram(self):
        m = A.MODELS[self.KEY]
        with tempfile.TemporaryDirectory() as d:
            data = Path(d)
            q1 = data / "models" / self.REPO / "IQ1_M"
            q1.mkdir(parents=True)
            eng = m["engram_file"]
            src = q1 / eng
            src.write_bytes(b"GGUF")
            st = src.stat()
            import hashlib
            sha = hashlib.sha256(b"GGUF").hexdigest()
            (q1 / (eng + ".sha256")).write_text(f"{sha} {st.st_size} {int(st.st_mtime)}")
            for q2_name in ("IQ1_S", "IQ2_XXS"):
                q2 = data / "models" / self.REPO / q2_name
                f = [(p, st.st_size if Path(p).name == eng else 4, sha)
                     for p, _, _ in m["files_by_quant"][q2_name]]
                with mock.patch.object(A, "verified", return_value=True), \
                        mock.patch.object(A.S, "say"), mock.patch.object(A.S, "ok"), \
                        mock.patch.object(A.S, "fail", side_effect=SystemExit):
                    self.assertTrue(any(A.same_file_linked(data / "models" / r, q2, f[-1])
                                        for r in (self.REPO, *A.SAME_BYTES_REPOS.get(self.REPO, ()))))
                self.assertTrue(os.path.samefile(src, q2 / eng))
                self.assertEqual(len(m["files_by_quant"][q2_name]), 6)
                self.assertEqual(Path(m["files_by_quant"][q2_name][-1][0]).name, eng)

    def test_fetch_files_checks_the_six_real_paths_without_a_shard6_alias(self):
        m = A.MODELS[self.KEY]
        files = m["files_by_quant"]["IQ1_M"]
        with tempfile.TemporaryDirectory() as d:
            data = Path(d)
            mdir = data / "models" / self.REPO / "IQ1_M"
            mdir.mkdir(parents=True)
            for p, _, _ in files:
                (mdir / Path(p).name).write_bytes(b"GGUF")
            seen = []
            with mock.patch.object(A.S, "say"), mock.patch.object(A.S, "ok"), \
                    mock.patch.object(A.S, "download"), \
                    mock.patch.object(A, "verified", side_effect=lambda path, sha: sha), \
                    mock.patch.object(A.S, "check_shards", side_effect=lambda paths: seen.extend(paths)):
                A.fetch_files(Namespace(download_model=False, yes=False), data, [(self.REPO, mdir, files)])
            self.assertEqual([p.name for p in seen], [Path(p[0]).name for p in files])
            self.assertEqual(len(seen), 6)
            self.assertNotIn(Path("DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00006-of-00006.gguf"),
                             [p.name for p in seen])



class VramTierEnv(unittest.TestCase):
    """The per VRAM / RAM tier env (v1.3.228)."""

    def test_glm_window(self):
        f = lambda v, r: A.vram_tier_env("glm", "cuda", v, r).get("STRATA_GLM_WINDOW")
        self.assertEqual([f(12, 96), f(16, 96), f(24, 96), f(32, 123), f(8, 96)], ["2", "2", "2", "2", None])
        self.assertEqual([f(16, 64), f(24, 64), f(32, 64)], [None, None, None])

    def test_dense_tier(self):
        f = lambda m, v, r=96: A.vram_tier_env(m, "cuda", v, r).get("STRATA_GLM_PREFILL_DENSE_TIER")
        self.assertEqual([f("v41", 16), f("v41", 12, 64), f("v4", 16), f("v4", 16, 64), f("glm", 16), f("v41", 24),
                          f("qwen38", 16)], ["1", "1", "1", None, None, None, None])

    def test_cuda_only(self):
        self.assertEqual(A.vram_tier_env("glm", "hip", 16, 96), {})
        self.assertEqual(A.vram_tier_env("hydra", "cuda", 16, 96), {"STRATA_GLM_WINDOW": "2"})
        self.assertEqual(A.vram_tier_env("v41", "cuda", 0, 96), {})


class GatedRepo(unittest.TestCase):
    """#67: a gated repo (orcarouter's Inkling 2 Mini abliterated) - the token, the message, a file put there by hand."""

    def test_token_only_to_huggingface(self):
        with mock.patch.dict(A.os.environ, {"HF_TOKEN": "hf_x"}):
            self.assertEqual(A.S.hf_headers("https://huggingface.co/a/b/resolve/main/f.gguf")["Authorization"], "Bearer hf_x")
            self.assertNotIn("Authorization", A.S.hf_headers("https://github.com/a/b/releases/x.zip"))
            self.assertNotIn("Authorization", A.S.hf_headers("https://huggingface.co.evil.example/a"))

    def test_token_from_hf_login(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(A.os.environ, {"HF_HOME": d}, clear=False):
            A.os.environ.pop("HF_TOKEN", None)
            A.os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)
            self.assertEqual(A.S.hf_token(), "")
            (Path(d) / "token").write_text("hf_saved\n")
            self.assertEqual(A.S.hf_token(), "hf_saved")

    def test_401_stops_with_the_gated_hint(self):
        e = urllib.error.HTTPError("https://huggingface.co/o/r/resolve/main/f.gguf", 401, "Unauthorized", {}, None)
        with mock.patch.object(A.S, "fail", side_effect=SystemExit) as fail, self.assertRaises(SystemExit):
            A.S.hf_refused("https://huggingface.co/o/r/resolve/main/f.gguf", e)
        self.assertIn("gated", fail.call_args[0][0])
        self.assertIn("o/r", fail.call_args[0][0])
        A.S.hf_refused("https://huggingface.co/o/r/resolve/main/f.gguf", OSError("timed out"))   # (not a refusal: no stop)

    def test_a_file_put_there_by_hand_is_used(self):
        body = b"a gguf from the browser"
        sha = hashlib.sha256(body).hexdigest()
        with tempfile.TemporaryDirectory() as d, mock.patch.object(A.S, "check_shards"), \
                mock.patch.object(A.S, "say"), mock.patch.object(A.S, "ok"):
            mdir = Path(d) / "orcarouter" / "Inkling-2-Mini-abliterated-GGUF" / "Mix-16G"
            mdir.mkdir(parents=True)
            (mdir / "m.gguf").write_bytes(body)
            groups = [("orcarouter/Inkling-2-Mini-abliterated-GGUF", mdir, [("m.gguf", len(body), sha)])]
            with mock.patch("urllib.request.urlopen", side_effect=AssertionError("asked the server")), \
                    mock.patch.object(A.S, "ask") as ask:
                A.fetch_files(Namespace(download_model=False, yes=False), Path(d), groups)
            ask.assert_not_called()
            self.assertTrue((mdir / "m.gguf.done").exists())


class UncensorStep(unittest.TestCase):
    """--uncensor: the shipped edit for the model's base (1017 / 1214) into the config; --no-uncensor takes it out."""

    def run_step(self, model, cfg, on=True):
        with mock.patch.object(A.S, "ok"), mock.patch.object(A.S, "warn") as warn:
            A.uncensor_step(Namespace(model=model, uncensor=on, no_uncensor=not on), cfg)
        return json.loads(cfg.read_text(encoding="utf-8")), warn

    def test_files_shipped(self):
        for f in set(A.ABL_FILES.values()):
            p = A.ROOT / "data" / "abl" / f
            self.assertTrue(p.is_file(), p)
            self.assertEqual(p.read_bytes()[:4], b"ABL2")

    def test_base_picks_file_and_off_removes(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = Path(d) / "abyss-x.json"
            for model, f in (("v41", "dsv41-1017.abl"), ("v41-1214", "dsv41-1214.abl"), ("v41-1214-maya", "dsv41-1214.abl")):
                cfg.write_text(json.dumps({"exe": "e", "args": []}), encoding="utf-8")
                c, _ = self.run_step(model, cfg)
                self.assertEqual(Path(c["uncensor"]).name, f)
                self.assertEqual(c["exe"], "e")
                c, _ = self.run_step(model, cfg, on=False)
                self.assertNotIn("uncensor", c)

    def test_other_models_left_alone(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = Path(d) / "abyss-x.json"
            for model in ("v41-1214-abl", "v41-1214-huihui", "v41-1214-gsq-unc", "v41-1214-gsq-hh", "v4", "qwen4-35b"):
                cfg.write_text(json.dumps({"exe": "e"}), encoding="utf-8")
                c, warn = self.run_step(model, cfg)
                self.assertNotIn("uncensor", c)
                warn.assert_called_once()


if __name__ == "__main__":
    unittest.main()
