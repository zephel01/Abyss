"""The prebuilt archives carry the license of every adapted project (ops/prebuilt/third_party.py)."""
import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("third_party_licenses", ROOT / "ops" / "prebuilt" / "third_party.py")
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)


class Licenses(unittest.TestCase):
    def test_every_license_is_in_the_text(self):
        text = T.text()
        found = sorted((ROOT / "third_party").glob("*/LICENSE"))
        self.assertTrue({"basalt", "ds4", "exllamav3", "ggml", "infernix", "ninfer"} <= {p.parent.name for p in found})
        for p in found:
            self.assertIn(p.read_text(encoding="utf-8").strip("\r\n"), text, p.parent.name)

    def test_both_archives_take_it(self):
        yml = (ROOT / ".github" / "workflows" / "prebuilt.yml").read_text(encoding="utf-8")
        self.assertEqual(yml.count("ops/prebuilt/third_party.py"), 2)
        self.assertEqual(yml.count(T.NAME), 2)


if __name__ == "__main__":
    unittest.main()
