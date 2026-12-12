#!/bin/bash
# start.sh - abyss-metal's OpenAI-compatible server, from the prebuilt folder.
#   ./start.sh [--model GGUF] [--ple ENGRAM] [--port 8095] [--host 127.0.0.1] [--no-mtp] [--force] [--debug]
#              [--display-sleep] [--allow-sleep]
#   ./start.sh --model <MLX folder> [--tok-gguf GGUF]   # the MLX build (no --ple: its PLE table is in the folder; the
#                                   # tokenizer and chat template come from the GGUF's header once; MTP off by default)
#   ./start.sh --report     # a report-<time>.tar.gz for an issue: this Mac, the build, the config, the log's tail
# Defaults: the paths README.txt's download puts the files at (~/models/qwen4/...).  The first run makes .venv
# (jinja2, regex, psutil) and the tokenizer (tok/, from the GGUF) in this folder; every run writes the model's paths
# into metal.json (keeping what the dashboard saved there).  --debug: the engine's ABYSS_LOG=1 records in
# abyss-metal.log (docs/metal/LOG.ja.md).  Any other ABYSS_* variable you export reaches the engine.
# While it runs the Mac stays awake, display included (caffeinate -dims: what a Mac left serving needs, or it sleeps
# and the server stops answering); --display-sleep lets the display go dark, --allow-sleep turns it all off.
# Before it starts it warns when the free memory is short of the model's size (it names the apps holding the most).
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
M=~/models/qwen4/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
E=~/models/qwen4/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file
PORT=8095
HOST=127.0.0.1
MTP=
TG=$M        # the GGUF the tokenizer (tok/) is written from, the first time
FORCE=${ABYSS_FORCE:-0}
REPORT=0
AWAKE=1
while [ $# -gt 0 ]; do
    case $1 in
        --model) M=$2; shift 2 ;;
        --ple) E=$2; shift 2 ;;
        --tok-gguf) TG=$2; shift 2 ;;
        --port) PORT=$2; shift 2 ;;
        --host) HOST=$2; shift 2 ;;
        --no-mtp) MTP=0; shift ;;
        --force) FORCE=1; shift ;;
        --debug) export ABYSS_LOG=${ABYSS_LOG:-1}; shift ;;
        --report) REPORT=1; shift ;;
        --allow-sleep) AWAKE=0; shift ;;
        --display-sleep) AWAKE=2; shift ;;
        -h|--help) sed -n 2,15p "$0"; exit 0 ;;
        *) echo "start.sh: unknown option $1 (see --help)" >&2; exit 2 ;;
    esac
done
# --report: what an issue needs, home folders as ~ (look inside before you attach it: it has the log's tail)
if [ "$REPORT" = 1 ]; then
    T=$(date +%Y%m%d-%H%M%S)
    R=$D/report-$T
    mkdir -p "$R"
    redact() { sed -e "s#$HOME#~#g" -e 's#/Users/[^/ "]*#/Users/~#g'; }
    {
        echo "date: $(date)"
        sw_vers 2>/dev/null || true
        echo "model: $(sysctl -n hw.model 2>/dev/null)  cpu: $(sysctl -n machdep.cpu.brand_string 2>/dev/null)"
        echo "memory: $(( $(sysctl -n hw.memsize 2>/dev/null || echo 0) / 1073741824 )) GB  cpus: $(sysctl -n hw.ncpu 2>/dev/null)"
        echo "arch: $(uname -m)  arm64: $(sysctl -n hw.optional.arm64 2>/dev/null)"
        echo "COMMIT: $(cat "$D/COMMIT" 2>/dev/null)  VERSION: $(cat "$D/VERSION" 2>/dev/null)"
        echo "python: $("$D/.venv/bin/python" --version 2>&1 || echo none)"
        echo "quarantined files: $(xattr -lr "$D" 2>/dev/null | grep -c com.apple.quarantine || true)"
    } | redact > "$R/system.txt"
    if [ -f "$D/metal.json" ]; then redact < "$D/metal.json" > "$R/metal.json"; fi
    if [ -f "$D/abyss-metal.log" ]; then
        tail -n 3000 "$D/abyss-metal.log" | redact > "$R/abyss-metal.log"
        PYR=$D/.venv/bin/python
        [ -x "$PYR" ] || PYR=python3
        "$PYR" "$D/tools/abyss_log.py" "$R/abyss-metal.log" --slots > "$R/summary.txt" 2>&1 || true
    fi
    (cd "$D" && tar -czf "report-$T.tar.gz" "report-$T" && rm -rf "report-$T")
    echo "start.sh: wrote $D/report-$T.tar.gz - look inside, then attach it to the issue"
    echo "  (more detail next time: ./start.sh --debug, then --report after the problem)"
    exit 0
fi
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
if [ "$GB" -lt 64 ]; then   # 48-63 GB: it fits, with about 10 GB left for macOS and every other app
    echo "start.sh: this Mac has $GB GB; the model keeps about 38 GB of it.  Close Chrome and other large apps" >&2
    echo "  while you use it: when macOS runs short it compresses and swaps, and generation stalls.  64 GB or more" >&2
    echo "  is recommended." >&2
fi
# --model a folder: the MLX build (config.json and its safetensors; the engine reads them, no --ple)
MLX=0
if [ -d "$M" ]; then
    MLX=1
    E=
    [ -f "$M/config.json" ] || { echo "start.sh: $M has no config.json (an MLX model folder is expected)" >&2; exit 1; }
    if [ ! -f "$D/tok/tokenizer/vocab.json" ] && [ ! -f "$TG" ]; then
        echo "start.sh: the tokenizer is written from a GGUF's header the first time; $TG not found" >&2
        echo "  (pass --tok-gguf <Qwen4-35B-A3B ...-00001-of-00002.gguf>; only its header is read)" >&2
        exit 1
    fi
else
    TG=$M
    for f in "$M" "$E"; do
        [ -f "$f" ] || { echo "start.sh: $f not found (see README.txt, 'Model'; or pass --model / --ple)" >&2; exit 1; }
    done
fi
# free memory now against the model's size (+4 GB for the engine's buffers and the server): a warning only, as
# macOS can make room by compressing; but a Mac that is already short stalls while generating
need_mb() {   # the files' sizes (a folder: every file in it), not du's blocks (APFS clones and sparse files read small)
    find -L "$@" -type f 2>/dev/null | while IFS= read -r f; do stat -c %s "$f" 2>/dev/null || stat -f %z "$f"; done |
        awk '{b += $1} END {print int(b / 1048576) + 4096}'
}
free_mb() {   # free + inactive + speculative + purgeable pages: what macOS hands out without swapping
    vm_stat 2>/dev/null | awk '/page size of/ {ps = $8}
        /^Pages (free|inactive|speculative|purgeable):/ {gsub(/\./, "", $NF); p += $NF}
        END {if (ps) print int(p * ps / 1048576); else print -1}'
}
NEED=$(need_mb "$M" ${E:+"$E"})
FREE=$(free_mb)
if [ "$FREE" -ge 0 ] && [ "$FREE" -lt "$NEED" ]; then
    echo "start.sh: about $((FREE / 1024)) GB is free now; the model needs about $((NEED / 1024)) GB.  It will start," >&2
    echo "  but generation may stall while macOS swaps.  The apps holding the most memory:" >&2
    ps -axo rss=,comm= 2>/dev/null | awk '{r = $1; $1 = ""; c = substr($0, 2)
            if (match(c, /[^\/]*\.app\//)) c = substr(c, RSTART, RLENGTH - 5); else sub(/.*\//, "", c)
            m[c] += r} END {for (c in m) if (m[c] >= 1048576) printf "%d\t%s\n", m[c] / 1024, c}' |
        sort -rn | head -5 | awk -F'\t' '{printf "    %5.1f GB  %s\n", $1 / 1024, $2}' >&2 || true
    echo "  (Chrome: Settings > Performance > Memory Saver frees the tabs you are not looking at.)" >&2
fi
# MTP: on for a GGUF, off for MLX (its verify reads the weights twice: slower below ~79% acceptance; ABYSS_MTP=1 on)
[ -n "$MTP" ] || { [ "$MLX" = 1 ] && MTP=0 || MTP=1; }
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
    echo "start.sh: making .venv with $PY (jinja2, regex, psutil) ..."
    "$PY" -m venv "$D/.venv"
    "$D/.venv/bin/python" -m pip install -q --disable-pip-version-check jinja2 regex   # not .venv/bin/pip: its #! line breaks on paths with spaces
fi
# psutil fills the dashboard's CPU / RAM / disk cards; a .venv from an older archive lacks it (not needed to run)
"$D/.venv/bin/python" -c 'import psutil' 2>/dev/null ||
    "$D/.venv/bin/python" -m pip install -q --disable-pip-version-check psutil 2>/dev/null ||
    echo "start.sh: psutil did not install (the dashboard's CPU / RAM cards stay empty; everything else works)" >&2
if [ ! -f "$D/tok/tokenizer/vocab.json" ]; then   # (a first run stopped half way leaves the folder without it)
    echo "start.sh: writing the tokenizer from the GGUF ..."
    "$D/.venv/bin/python" "$D/tools/strata_tokenizer.py" --gguf "$TG" --out "$D/tok"
fi
CFG=$D/metal.json
# every run: this folder's engine and today's --model / --ple; what else is there (the dashboard's --max-context,
# "env", "sampling", ...) stays
"$D/.venv/bin/python" - "$D" "$M" "$E" "$CFG" <<'EOF'
import json, os, sys
d, m, e, cfg = sys.argv[1:]
c = {}
if os.path.exists(cfg):
    try:
        c = json.load(open(cfg))
    except ValueError:
        os.replace(cfg, cfg + ".bad")
        print(f"start.sh: {cfg} did not read as JSON; kept as {cfg}.bad, writing a new one", file=sys.stderr)
args, out, i = c.get("args") or [], [], 0
while i < len(args):                                   # drop the old --model / --ple pairs
    if args[i] in ("--model", "--ple") and i + 1 < len(args):
        i += 2
        continue
    out.append(args[i])
    i += 1
c.update({"exe": f"{d}/abyss-metal", "args": ["--model", m] + (["--ple", e] if e else []) + out, "tokenizer": f"{d}/tok/tokenizer",
          "backend": "metal",                           # serve's label and its Metal paths (its default is "cuda")
          "log": f"{d}/abyss-metal.log"})
c.setdefault("model_name", "qwen4-35b-a3b")
env = c.setdefault("env", {})
env.setdefault("STRATA_ENGINE_WRAP_S", "0")             # the engine has no WRAP: a stop does not wait 40 s for it
new = json.dumps(c, indent=2)
if not os.path.exists(cfg) or open(cfg).read() != new:
    open(cfg, "w").write(new)
    print(f"start.sh: wrote {cfg}")
EOF
export ABYSS_MTP=${ABYSS_MTP:-$MTP}
export MAYA_UPDATE_CHECK=0   # the update check looks at the CUDA releases; this folder is updated by a new archive
cd "$D"
# awake while the server runs: -d display, -i idle sleep, -m disk, -s system sleep (on AC power); caffeinate watches
# this process, which exec below hands to the server, and ends with it.  (A laptop's closed lid still sleeps it.)
if [ "$AWAKE" != 0 ] && command -v caffeinate >/dev/null 2>&1; then
    if [ "$AWAKE" = 2 ]; then caffeinate -ims -w $$ & else caffeinate -dims -w $$ & fi
    echo "start.sh: this Mac stays awake while the server runs (--display-sleep / --allow-sleep to change)"
fi
echo "start.sh: if the engine stops before it is ready, the reason is in $D/abyss-metal.log"
exec "$D/.venv/bin/python" -m serve.server --engine strata --config "$CFG" --port "$PORT" --host "$HOST"
