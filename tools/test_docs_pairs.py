"""Docs lint: the Japanese pages are mirrors of an English base.  English is the default, so every `*.ja.md` needs its
base file, the base links the mirror (a reader of the English page finds the Japanese one) and the mirror links the
base.  A folder's JA_ONLY file lists its Japanese-only pages (working notes with no English base: docs/metal/'s
development logs), one name a line, '#' comments; they are not mirrors and are skipped.  Run by CI with the other tools tests (`python -m unittest discover -s tools -p "test_*.py"`)."""
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP = {".git", ".venv", "build", "build-hip", "third_party", "node_modules"}


def ja_only(folder: Path) -> set[str]:
    """The names a folder's JA_ONLY file lists."""
    f = folder / "JA_ONLY"
    if not f.is_file():
        return set()
    names = (ln.split("#", 1)[0].strip() for ln in f.read_text(encoding="utf-8").splitlines())
    return {n for n in names if n}


def pages() -> list[Path]:
    """Every *.ja.md in the tree, in path order (the vendored trees, the build folders and JA_ONLY pages skipped)."""
    out = []
    for p in ROOT.rglob("*.ja.md"):
        if SKIP.intersection(p.relative_to(ROOT).parts) or p.name in ja_only(p.parent):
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


class JaOnlyList(unittest.TestCase):
    def test_every_listed_page_exists_and_has_no_english_base(self):
        # a stale line (the page renamed or gone) or a page that got its English base must leave the list
        stale = []
        for f in ROOT.rglob("JA_ONLY"):
            if SKIP.intersection(f.relative_to(ROOT).parts):
                continue
            for n in ja_only(f.parent):
                p = f.parent / n
                if not n.endswith(".ja.md") or not p.is_file() or p.with_name(n.replace(".ja.md", ".md")).is_file():
                    stale.append(str(p.relative_to(ROOT)))
        self.assertEqual(stale, [], "a JA_ONLY line that is not a Japanese-only page")


if __name__ == "__main__":
    unittest.main()
