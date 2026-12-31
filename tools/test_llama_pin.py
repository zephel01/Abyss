"""Every place that names the llama.cpp commit names the same one (setup.py, CMake, third_party/ggml, the workflows)."""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLACES = {   # file -> the pattern whose group is the commit
    "setup.py": r'^LLAMA_CPP_COMMIT = "([0-9a-f]{40})"',
    "CMakeLists.txt": r"FetchContent_Declare\(strata_llamacpp\s+GIT_REPOSITORY \S+\s+GIT_TAG ([0-9a-f]{40})",
    "third_party/ggml/VERSION.txt": r"^([0-9a-f]{40})\b",
    ".github/workflows/tests.yml": r"repository: ggml-org/llama\.cpp\s+ref: ([0-9a-f]{40})",
    ".github/workflows/windows-build.yml": r"^\s+LLAMA_CPP_COMMIT: ([0-9a-f]{40})",
    ".github/workflows/arm-build.yml": r"^\s+LLAMA_CPP_COMMIT: ([0-9a-f]{40})",
    ".github/workflows/prebuilt.yml": r"^\s+LLAMA_CPP_COMMIT: ([0-9a-f]{40})",
}


class LlamaPin(unittest.TestCase):
    def test_one_commit(self):
        found = {}
        for name, pat in PLACES.items():
            m = re.findall(pat, (ROOT / name).read_text(encoding="utf-8"), re.M)
            self.assertTrue(m, f"{name}: no llama.cpp commit found (moved? update PLACES)")
            found[name] = set(m)
        self.assertEqual(len(set().union(*found.values())), 1, found)


if __name__ == "__main__":
    unittest.main()
