#!/bin/bash
# start.sh - abyss-metal's OpenAI-compatible server, from the prebuilt folder.
#   ./start.sh [--model GGUF] [--ple ENGRAM] [--port 8095] [--host 127.0.0.1] [--no-mtp] [--force]
# Defaults: the paths README.txt's download puts the files at (~/models/qwen4/...).  The first run makes .venv
# (jinja2, regex) and the tokenizer (tok/, from the GGUF) in this folder and writes metal.json; later runs reuse them
# (delete metal.json to write it again).  Any other ABYSS_* variable you export reaches the engine.
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
M=~/models/qwen4/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
E=~/models/qwen4/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file
PORT=8095
HOST=127.0.0.1
MTP=1
FORCE=${ABYSS_FORCE:-0}
while [ $# -gt 0 ]; do
    case $1 in
        --model) M=$2; shift 2 ;;
        --ple) E=$2; shift 2 ;;
        --port) PORT=$2; shift 2 ;;
        --host) HOST=$2; shift 2 ;;
        --no-mtp) MTP=0; shift ;;
        --force) FORCE=1; shift ;;
        -h|--help) sed -n 2,6p "$0"; exit 0 ;;
        *) echo "start.sh: unknown option $1 (see --help)" >&2; exit 2 ;;
    esac
done
# this Mac first (before the model's paths): Apple silicon, macOS 15+, memory; --force skips the memory check only
[ "$(sysctl -n hw.optional.arm64 2>/dev/null)" = 1 ] ||
    { echo "start.sh: abyss-metal needs Apple silicon (M1 or later); this Mac has an Intel CPU" >&2; exit 1; }
OS=$(sw_vers -productVersion 2>/dev/null || echo 0)
[ "${OS%%.*}" -ge 15 ] 2>/dev/null ||
    { echo "start.sh: abyss-metal needs macOS 15 or later; this Mac has macOS $OS" >&2; exit 1; }
GB=$(( $(sysctl -n hw.memsize 2>/dev/null || echo 0) / 1073741824 ))
if [ "$GB" -lt 48 ] && [ "$FORCE" != 1 ]; then
    echo "start.sh: the model needs a Mac with 48 GB of memory or more (64 GB recommended); this one has $GB GB." >&2
    echo "  The engine would refuse at startup.  --force tries anyway." >&2
    exit 1
fi
for f in "$M" "$E"; do
    [ -f "$f" ] || { echo "start.sh: $f not found (see README.txt, 'Model'; or pass --model / --ple)" >&2; exit 1; }
done
# macOS marks files from a browser download; the engine and the kernels must not be
xattr -dr com.apple.quarantine "$D" 2>/dev/null || true

# Python 3.10+: $PYTHON, else the first new enough of python.org's, Homebrew's and the PATH's (macOS's own python3,
# from the Xcode command line tools, is 3.9: too old; it is tried last, as its stub may offer to install the tools)
py_ok() { "$1" -c 'import sys; sys.exit(sys.version_info < (3, 10))' >/dev/null 2>&1; }
PY=
if [ ! -x "$D/.venv/bin/python" ]; then
    for c in ${PYTHON:+"$PYTHON"} python3.13 python3.12 python3.11 python3.10 \
             /Library/Frameworks/Python.framework/Versions/Current/bin/python3 /opt/homebrew/bin/python3 \
             /usr/local/bin/python3 python3; do
        if command -v "$c" >/dev/null 2>&1 && py_ok "$c"; then PY=$c; break; fi
    done
    if [ -z "$PY" ]; then
        echo "start.sh: Python 3.10 or newer is needed (macOS's own python3 is 3.9)." >&2
        echo "  Install python.org's (https://www.python.org/downloads/macos/) or Homebrew's (brew install python)," >&2
        echo "  or point PYTHON at one: PYTHON=/path/to/python3 ./start.sh" >&2
        exit 1
    fi
    echo "start.sh: making .venv with $PY (jinja2, regex) ..."
    "$PY" -m venv "$D/.venv"
    "$D/.venv/bin/python" -m pip install -q --disable-pip-version-check jinja2 regex   # not .venv/bin/pip: its #! line breaks on paths with spaces
fi
if [ ! -d "$D/tok/tokenizer" ]; then
    echo "start.sh: writing the tokenizer from the GGUF ..."
    "$D/.venv/bin/python" "$D/tools/strata_tokenizer.py" --gguf "$M" --out "$D/tok"
fi
CFG=$D/metal.json
if [ ! -f "$CFG" ]; then
    "$D/.venv/bin/python" - "$D" "$M" "$E" "$CFG" <<'EOF'
import json, sys
d, m, e, cfg = sys.argv[1:]
json.dump({"exe": f"{d}/abyss-metal", "args": ["--model", m, "--ple", e], "tokenizer": f"{d}/tok/tokenizer",
           "model_name": "qwen4-35b-a3b", "backend": "metal",  # serve's label (its default is "cuda")
           "log": f"{d}/abyss-metal.log"}, open(cfg, "w"), indent=2)
EOF
    echo "start.sh: wrote $CFG"
fi
export ABYSS_MTP=${ABYSS_MTP:-$MTP}
export MAYA_UPDATE_CHECK=0   # the update check looks at the CUDA releases; this folder is updated by a new archive
cd "$D"
echo "start.sh: if the engine stops before it is ready, the reason is in $D/abyss-metal.log"
exec "$D/.venv/bin/python" -m serve.server --engine strata --config "$CFG" --port "$PORT" --host "$HOST"
