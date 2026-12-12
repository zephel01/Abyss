#!/bin/bash
# metal/tools/package.sh - the prebuilt archive of abyss-metal (macOS, Apple silicon).
#   metal/tools/package.sh <build dir> <out dir> [name]
# <build dir> holds abyss-metal and abyss.metallib (cmake -S metal -B <build dir>).  Writes <out dir>/<name>.tar.gz
# (default name abyss-metal-macos-arm64) and <name>.tar.gz.sha256.  The archive is one folder:
#   abyss-metal, abyss.metallib     the engine and its GPU kernels (the engine loads the metallib next to itself)
#   abyss-metal-test                the kernel tests against CPU references (no model; when the build has it)
#   start.sh, requirements.txt      this folder's own pinned Python (uv) + tokenizer + config on the first run, then
#                                   serve/server.py
#   serve/, tools/ (the modules serve/ imports), VERSION   the server (unchanged from the repository)
#   README.txt, LICENSE
set -euo pipefail
B=$1; O=$2; N=${3:-abyss-metal-macos-arm64}
R=$(cd "$(dirname "$0")/../.." && pwd)
[ -x "$B/abyss-metal" ] && [ -f "$B/abyss.metallib" ] || { echo "package.sh: no abyss-metal / abyss.metallib in $B" >&2; exit 1; }
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
D=$T/$N
mkdir -p "$D/tools" "$O"
cp "$B/abyss-metal" "$B/abyss.metallib" "$D/"
# the kernel tests (no model needed): a Mac other than the tested one can check its GPU before the 36 GB download
if [ -x "$B/abyss-metal-test" ]; then cp "$B/abyss-metal-test" "$D/"; fi
cp "$R/metal/dist/start.sh" "$R/metal/dist/README.txt" "$R/metal/dist/requirements.txt" "$R/LICENSE" "$R/VERSION" "$D/"
chmod +x "$D/start.sh" "$D/abyss-metal"
# the server: serve/ without its tests and test fixtures
(cd "$R" && find serve -type f ! -name 'test_*' ! -name '*.pyc' ! -path '*/__pycache__/*' ! -name 'mcp_fake_server.py' \
    ! -name 'chat_golden.json' -print0 | xargs -0 -I{} rsync -R {} "$D/")
# the tools/ modules serve/ imports, followed import by import (any import statement, also inside functions)
python3 - "$R" "$D" <<'PY'
import pathlib, re, shutil, sys
r, d = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
have = {p.stem for p in (r / "tools").glob("*.py")}
pat = re.compile(r"^\s*(?:import\s+([\w, ]+)|from\s+(\w+)\s+import)", re.M)
todo = [p for p in (d / "serve").glob("*.py")] + [r / "tools/strata_tokenizer.py"]
seen = set()
while todo:
    for m in pat.finditer(todo.pop().read_text(encoding="utf-8")):
        for name in ([n.split(" as ")[0].strip() for n in m.group(1).split(",")] if m.group(1) else [m.group(2)]):
            if name in have and name not in seen:
                seen.add(name)
                shutil.copy(r / "tools" / f"{name}.py", d / "tools")
                todo.append(r / "tools" / f"{name}.py")
print("tools:", " ".join(sorted(seen)))
PY
# the log reader start.sh --report uses (docs/metal/LOG.ja.md)
cp "$R/metal/tools/abyss_log.py" "$D/tools/"
# the build's commit, for reports
(cd "$R" && git rev-parse --short HEAD 2>/dev/null || echo unknown) > "$D/COMMIT"
if command -v codesign >/dev/null; then   # ad hoc (unsigned for Gatekeeper)
    for x in "$D/abyss-metal" "$D/abyss-metal-test"; do if [ -f "$x" ]; then codesign --force -s - "$x"; fi; done
fi
COPYFILE_DISABLE=1 tar -C "$T" -czf "$O/$N.tar.gz" "$N"
(cd "$O" && shasum -a 256 "$N.tar.gz" > "$N.tar.gz.sha256" && cat "$N.tar.gz.sha256")
