#!/bin/bash
# start.sh - abyss-metal's OpenAI-compatible server, from the prebuilt folder.
#   ./start.sh [--model GGUF] [--ple ENGRAM] [--port 8095] [--host 127.0.0.1] [--no-mtp]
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
while [ $# -gt 0 ]; do
    case $1 in
        --model) M=$2; shift 2 ;;
        --ple) E=$2; shift 2 ;;
        --port) PORT=$2; shift 2 ;;
        --host) HOST=$2; shift 2 ;;
        --no-mtp) MTP=0; shift ;;
        -h|--help) sed -n 2,6p "$0"; exit 0 ;;
        *) echo "start.sh: unknown option $1 (see --help)" >&2; exit 2 ;;
    esac
done
for f in "$M" "$E"; do
    [ -f "$f" ] || { echo "start.sh: $f not found (see README.txt, 'Model'; or pass --model / --ple)" >&2; exit 1; }
done
# macOS marks files from a browser download; the engine and the kernels must not be
xattr -dr com.apple.quarantine "$D" 2>/dev/null || true

PY=${PYTHON:-python3}
"$PY" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null ||
    { echo "start.sh: Python 3.10 or newer is needed ($PY; the Xcode command line tools or python.org have one)" >&2; exit 1; }
if [ ! -x "$D/.venv/bin/python" ]; then
    echo "start.sh: making .venv (jinja2, regex) ..."
    "$PY" -m venv "$D/.venv"
    "$D/.venv/bin/pip" install -q jinja2 regex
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
exec "$D/.venv/bin/python" -m serve.server --engine strata --config "$CFG" --port "$PORT" --host "$HOST"
