"""Docs lint: the Japanese pages are mirrors of an English base.  English is the default, so every `*.ja.md` needs its
base file, the base links the mirror (a reader of the English page finds the Japanese one) and the mirror links the
base.  Run by CI with the other tools tests (`python -m unittest discover -s tools -p "test_*.py"`)."""
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP = {".git", ".venv", "build", "build-hip", "third_party", "node_modules"}


def pages() -> list[Path]:
    """Every *.ja.md in the tree, in path order (the vendored trees and the build folders skipped)."""
    out = []
    for p in ROOT.rglob("*.ja.md"):
        if SKIP.intersection(p.relative_to(ROOT).parts):
            continue
        out.append(p)
    return sorted(out)


class JapaneseMirrors(unittest.TestCase):
    def test_every_japanese_page_has_its_english_base(self):
        missing = [str(p.relative_to(ROOT)) for p in pages() if not p.with_name(p.name.replace(".ja.md", ".md")).is_file()]
        self.assertEqual(missing, [], "a *.ja.md without its English base")

    def test_the_english_page_links_its_japanese_page(self):
        unlinked = []
        for ja in pages():
            base = ja.with_name(ja.name.replace(".ja.md", ".md"))
            if base.is_file() and ja.name not in base.read_text(encoding="utf-8"):
                unlinked.append(f"{base.relative_to(ROOT)} -> {ja.name}")
        self.assertEqual(unlinked, [], "an English page that does not link its Japanese mirror")

    def test_the_japanese_page_links_its_english_page(self):
        unlinked = []
        for ja in pages():
            base = ja.with_name(ja.name.replace(".ja.md", ".md"))
            if base.is_file() and base.name not in ja.read_text(encoding="utf-8"):
                unlinked.append(f"{ja.relative_to(ROOT)} -> {base.name}")
        self.assertEqual(unlinked, [], "a Japanese mirror that does not link its English page")


if __name__ == "__main__":
    unittest.main()
