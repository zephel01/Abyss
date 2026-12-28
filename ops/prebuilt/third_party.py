#!/usr/bin/env python3
"""The licenses of the code Abyss adapted (every third_party/*/LICENSE, with the folder's README.md) as one text, for the
prebuilt archives: MIT and Apache-2.0 ask for them beside a binary too.

    python ops/prebuilt/third_party.py <out file>
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NAME = "LICENSES-THIRD-PARTY.txt"


def text(root: Path = ROOT) -> str:
    parts = ["Abyss's engine contains code adapted from the projects below (Abyss's own license, with Project Maya's and\n"
             "Strata's copyright: LICENSE-Abyss.txt).  The source: https://github.com/zephel01/Abyss\n"]
    for lic in sorted((root / "third_party").glob("*/LICENSE")):
        parts.append(f"{'=' * 100}\n{lic.parent.name}\n{'=' * 100}\n")
        readme = lic.with_name("README.md")
        if readme.exists():
            parts.append(readme.read_text(encoding="utf-8").strip() + "\n")
        parts.append(lic.read_text(encoding="utf-8").strip("\r\n") + "\n")
    return "\n".join(parts)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    Path(sys.argv[1]).write_text(text(), encoding="utf-8", newline="\n")
