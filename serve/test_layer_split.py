"""The server's --layer-split with several GPUs (#77): the expert helper and an env-only STRATA_GLM_SPLIT=0 keep the
model unsplit, and the startup line says what the engine really gets."""
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import serve.server as S  # noqa: E402


class LayerSplit(unittest.TestCase):
    def setUp(self):
        p = mock.patch.dict(os.environ, {}, clear=False)
        p.start()
        self.addCleanup(p.stop)
        for k in ("STRATA_GLM_SPLIT", "STRATA_GLM_EXPERT_HELPER"):
            os.environ.pop(k, None)

    def cfg(self, **kw):
        c = {"args": ["--glm-pack", "p"], "gpu": [0, 1]}
        c.update(kw)
        return c

    def split(self, cfg):
        a = S.engine_args(cfg)
        return a[a.index("--layer-split") + 1] if "--layer-split" in a else None

    def test_default_auto(self):
        self.assertEqual(self.split(self.cfg()), "auto")
        self.assertIn("layer split across GPUs [0, 1] (auto)", S.layer_split_note(self.cfg()))

    def test_config_value(self):
        self.assertEqual(self.split(self.cfg(layer_split="18")), "18")

    def test_env_split_zero_wins(self):
        c = self.cfg(env={"STRATA_GLM_SPLIT": "0"})
        self.assertEqual(self.split(c), "0")
        self.assertIn("no layer split (layer split off)", S.layer_split_note(c))

    def test_helper_turns_split_off(self):
        c = self.cfg(env={"STRATA_GLM_EXPERT_HELPER": "1"})
        self.assertEqual(self.split(c), "0")
        self.assertIn("no layer split (the expert helper on GPU 1)", S.layer_split_note(c))

    def test_helper_zero_is_off(self):
        self.assertEqual(self.split(self.cfg(env={"STRATA_GLM_EXPERT_HELPER": "0"})), "auto")

    def test_args_given_are_kept(self):
        c = self.cfg(args=["--glm-pack", "p", "--layer-split", "0"])
        self.assertEqual(S.engine_args(c).count("--layer-split"), 1)
        self.assertIn("no layer split", S.layer_split_note(c))

    def test_one_gpu(self):
        c = {"args": ["--glm-pack", "p"], "gpu": [0]}
        self.assertNotIn("--layer-split", S.engine_args(c))
        self.assertIsNone(S.layer_split_note(c))


if __name__ == "__main__":
    unittest.main()
