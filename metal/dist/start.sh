#!/bin/bash
# start.sh - abyss-metal's OpenAI-compatible server, from the prebuilt folder.
#   ./start.sh [--model GGUF] [--ple ENGRAM] [--port 8095] [--host 127.0.0.1] [--no-mtp] [--force] [--debug]
#              [--display-sleep] [--allow-sleep]
#   ./start.sh --model <MLX folder> [--tok-gguf GGUF]   # the MLX build (no --ple: its PLE table is in the folder; the
#                                   # tokenizer and chat template come from the GGUF's header once; MTP on since 0.2.6)
#   ./start.sh --report     # a report-<time>.tar.gz for an issue: this Mac, the build, the config, the log's tail
#   ./start.sh --setup      # only this folder's own Python (.venv), then stop
# Defaults: the paths README.txt's download puts the files at (~/models/qwen4/...).  The first run sets up this
# folder's own Python (pinned; nothing to install by hand) and the tokenizer (tok/, from the GGUF); every run writes
# the model's paths into metal.json (keeping what the dashboard saved there).  --debug: the engine's ABYSS_LOG=1
# records in abyss-metal.log (docs/metal/LOG.ja.md).  Any other ABYSS_* variable you export reaches the engine.
# While it runs the Mac stays awake, display included (caffeinate -dims: what a Mac left serving needs, or it sleeps
# and the server stops answering); --display-sleep lets the display go dark, --allow-sleep turns it all off.
# Before it starts it warns when the free memory is short of the model's size (it names the apps holding the most).
# Below 36 GB of memory it takes a small-Mac setting: 24 to 35 GB UD-IQ2_M (no MTP layer, ubatch 512), 16 to 23
# GB UD-IQ2_XXS (no MTP layer, context 4096); when macOS's GPU limit is below the model it stops and names the
# sysctl that raises it.
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
M=~/models/qwen4/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
E=~/models/qwen4/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file
PORT=8095
HOST=127.0.0.1
MTP=
MSET=0
TG=$M        # the GGUF the tokenizer (tok/) is written from, the first time
FORCE=${ABYSS_FORCE:-0}
REPORT=0
SETUP=0
AWAKE=1
while [ $# -gt 0 ]; do
    case $1 in
        --model) M=$2; MSET=1; shift 2 ;;
        --ple) E=$2; shift 2 ;;
        --tok-gguf) TG=$2; shift 2 ;;
        --port) PORT=$2; shift 2 ;;
        --host) HOST=$2; shift 2 ;;
        --no-mtp) MTP=0; shift ;;
        --force) FORCE=1; shift ;;
        --debug) export ABYSS_LOG=${ABYSS_LOG:-1}; shift ;;
        --report) REPORT=1; shift ;;
        --setup) SETUP=1; shift ;;
        --allow-sleep) AWAKE=0; shift ;;
        --display-sleep) AWAKE=2; shift ;;
        -h|--help) sed -n 2,17p "$0"; exit 0 ;;
        *) echo "start.sh: unknown option $1 (see --help)" >&2; exit 2 ;;
    esac
done
# The server's Python: pinned, in this folder, not the Mac's.  uv (one pinned binary, checked by its SHA-256) puts
# CPython $PYV under .uv/ and makes .venv with requirements.txt's pinned, hashed packages.  Homebrew, pyenv, the PATH
# and the shell's files are not touched, and their upgrades cannot break it (a .venv made from Homebrew's python stops
# working when Homebrew moves on to the next version).  A .venv that no longer runs is made again.  Offline the first
# time: a Python 3.10+ already on this Mac, until a start with internet.
UVV=0.13.13
UVSHA=9e859ab62a9ad9a37ad8f33bb6982fd1529f1d6cd166355b77eb30fec703a5e5   # uv-aarch64-apple-darwin.tar.gz
UVT=aarch64-apple-darwin
PYV=3.12.16
PIN="uv $UVV, CPython $PYV"
U=$D/.uv/bin/uv
venv_ok() { "$D/.venv/bin/python" -c 'import jinja2, regex' >/dev/null 2>&1; }
get_uv() {
    if [ -x "$U" ] && [ "$("$U" --version 2>/dev/null | awk '{print $2}')" = "$UVV" ]; then return 0; fi
    local t ok=1
    t=$(mktemp -d) || return 1
    if curl -fsSL --connect-timeout 15 --retry 2 -o "$t/uv.tgz" \
            "https://github.com/astral-sh/uv/releases/download/$UVV/uv-$UVT.tar.gz" &&
        [ "$(shasum -a 256 "$t/uv.tgz" | awk '{print $1}')" = "$UVSHA" ] && tar -xzf "$t/uv.tgz" -C "$t" &&
        mkdir -p "$D/.uv/bin" && mv -f "$t/uv-$UVT/uv" "$U" && chmod +x "$U"; then ok=0; fi
    rm -rf "$t"
    return $ok
}
py_ok() { "$1" -c 'import sys; sys.exit(sys.version_info < (3, 10))' >/dev/null 2>&1; }
make_env() {
    if venv_ok && [ "$(cat "$D/.venv/abyss-pin" 2>/dev/null)" = "$PIN" ]; then return 0; fi
    echo "start.sh: setting up this folder's own Python ($PIN; about 40 MB, the first time only) ..."
    local old= c PY=
    if [ -e "$D/.venv" ]; then rm -rf "$D/.venv.old"; mv "$D/.venv" "$D/.venv.old"; old=1; fi
    if get_uv && UV_PYTHON_INSTALL_DIR=$D/.uv/python UV_CACHE_DIR=$D/.uv/cache UV_NO_CONFIG=1 \
            "$U" venv -q --managed-python --python "$PYV" "$D/.venv" &&
        UV_CACHE_DIR=$D/.uv/cache UV_NO_CONFIG=1 "$U" pip install -q --python "$D/.venv/bin/python" \
            --require-hashes -r "$D/requirements.txt" && venv_ok; then
        echo "$PIN" > "$D/.venv/abyss-pin"
        rm -rf "$D/.venv.old"
        return 0
    fi
    rm -rf "$D/.venv"
    if [ -n "$old" ]; then
        mv "$D/.venv.old" "$D/.venv"
        if venv_ok; then
            echo "start.sh: could not set up the pinned Python (offline?); using the one from before" >&2
            return 0
        fi
        rm -rf "$D/.venv"
    fi
    # no internet: a Python 3.10+ already here ($PYTHON, python.org's, Homebrew's, the PATH's; macOS's own python3 is
    # 3.9, tried last, as its stub may offer to install the command line tools)
    for c in ${PYTHON:+"$PYTHON"} python3.15 python3.14 python3.13 python3.12 python3.11 python3.10 \
             /Library/Frameworks/Python.framework/Versions/Current/bin/python3 /opt/homebrew/bin/python3 \
             /usr/local/bin/python3 python3; do
        if command -v "$c" >/dev/null 2>&1 && py_ok "$c"; then PY=$c; break; fi
    done
    if [ -n "$PY" ] && "$PY" -m venv "$D/.venv" &&   # python -m pip: .venv/bin/pip's #! line breaks on paths with spaces
        { "$D/.venv/bin/python" -m pip install -q --disable-pip-version-check --require-hashes \
              -r "$D/requirements.txt" ||
          "$D/.venv/bin/python" -m pip install -q --disable-pip-version-check jinja2 regex; } && venv_ok; then
        echo "system $("$D/.venv/bin/python" --version 2>&1)" > "$D/.venv/abyss-pin"
        echo "start.sh: using this Mac's $PY for now; a start with internet sets up the pinned one" >&2
        return 0
    fi
    rm -rf "$D/.venv"
    echo "start.sh: could not set up Python.  The first start downloads it (about 40 MB): connect to the internet" >&2
    echo "  and run ./start.sh again.  (Nothing needs installing by hand.)" >&2
    exit 1
}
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
        if [ -x "$D/.venv/bin/python" ]; then
            echo "python: $("$D/.venv/bin/python" --version 2>&1) ($(cat "$D/.venv/abyss-pin" 2>/dev/null || echo no pin))"
        else
            echo "python: not set up yet (start.sh stopped before it)"
        fi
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
if [ "$SETUP" = 1 ]; then
    make_env
    echo "start.sh: Python ready: $("$D/.venv/bin/python" --version 2>&1) ($(cat "$D/.venv/abyss-pin" 2>/dev/null || echo no pin))"
    exit 0
fi
# this Mac first (before the model's paths): Apple silicon, macOS 15+, memory; --force skips the memory check only
[ "$(sysctl -n hw.optional.arm64 2>/dev/null)" = 1 ] ||
    { echo "start.sh: abyss-metal needs Apple silicon (M1 or later); this Mac has an Intel CPU" >&2; exit 1; }
OS=$(sw_vers -productVersion 2>/dev/null || echo 0)
[ "${OS%%.*}" -ge 15 ] 2>/dev/null ||
    { echo "start.sh: abyss-metal needs macOS 15 or later; this Mac has macOS $OS" >&2; exit 1; }
GB=$(( $(sysctl -n hw.memsize 2>/dev/null || echo 0) / 1073741824 ))
# ABYSS_TEST_MEM_MB: pretend this Mac has that much memory (to try these checks on a large Mac; with the engine's
# ABYSS_TEST_WSET_MB for its own)
[ -z "${ABYSS_TEST_MEM_MB:-}" ] || GB=$(( ABYSS_TEST_MEM_MB / 1024 ))
# below 36 GB: a small-Mac setting.  What you export yourself stays.
#   24 to 35 GB (v0.2.4): UD-IQ2_M (15.1 GB), no MTP layer (with the IQ weights MTP's verify costs more than it
#     saves: on the M3 Max 2-25% slower, the same output), context 8192, ubatch 512: about 15.2 GB on the GPU;
#     without UD-IQ2_M, UD-IQ2_XXS if it is there (the same setting; a line says UD-IQ2_M answers better)
#   16 to 23 GB (v0.2.3): UD-IQ2_XXS (11.9 GB), no MTP layer, token_embd on the host, context 4096, ubatch 256:
#     about 11.5 GB on the GPU
SMALL=0
IQ2M=~/models/qwen4/UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf
IQ2XXS=~/models/qwen4/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
if [ ! -d "$M" ] && [ "$GB" -lt 36 ] && [ "$GB" -ge 24 ]; then
    SMALL=2
    if [ "$MSET" = 0 ]; then
        if [ -f "$IQ2M" ] || [ ! -f "$IQ2XXS" ]; then M=$IQ2M; else
            M=$IQ2XXS
            echo "start.sh: using UD-IQ2_XXS; on this Mac UD-IQ2_M (15.1 GB) answers better:" >&2
            echo "  hf download unsloth/Qwen4-35B-A3B-GGUF UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf --local-dir ~/models/qwen4" >&2
        fi
        TG=$M
    fi
    [ -n "$MTP" ] || MTP=0
    export ABYSS_UBATCH=${ABYSS_UBATCH:-512}
elif [ ! -d "$M" ] && [ "$GB" -lt 24 ]; then
    SMALL=1
    if [ "$MSET" = 0 ]; then M=$IQ2XXS; TG=$M; fi
    [ -n "$MTP" ] || MTP=0
    # (token_embd on the host needs the MTP layer left out and the engram on the host: ABYSS_MTP=1 or ABYSS_PLE=gpu
    # keeps token_embd on the GPU)
    if [ "${ABYSS_MTP:-$MTP}" = 0 ] && [ "${ABYSS_PLE:-host}" = host ]; then export ABYSS_EMBED=${ABYSS_EMBED:-host}; fi
    export ABYSS_CTX=${ABYSS_CTX:-4096} ABYSS_UBATCH=${ABYSS_UBATCH:-256}
fi
# the engram (11.5 GB) on the host (a GGUF's default since v0.2.2): about 26 GB stays resident; on the GPU
# (ABYSS_PLE=gpu, or an MLX folder) about 38 GB
if [ "$SMALL" = 1 ]; then MIN=16 RES=12; elif [ "$SMALL" = 2 ]; then MIN=24 RES=15; elif [ ! -d "$M" ] && [ "${ABYSS_PLE:-host}" != gpu ]; then MIN=36 RES=26; else MIN=48 RES=38; fi
if [ "$GB" -lt "$MIN" ] && [ "$FORCE" != 1 ]; then
    echo "start.sh: the model needs a Mac with $MIN GB of memory or more (64 GB recommended); this one has $GB GB." >&2
    echo "  It would not fit.  --force tries anyway." >&2
    exit 1
fi
if [ "$GB" -lt 64 ]; then   # below 64 GB: it fits, but other apps' memory decides whether macOS swaps
    echo "start.sh: this Mac has $GB GB; the model keeps about $RES GB of it.  Close Chrome and other large apps" >&2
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
# the small setting (0.2.7, #75): the engine's --mem-check, from the GGUF's header and this setting (no weight page
# read, no GPU buffer): the GPU memory it needs (buffers, nc-check, KV at the context) + a margin against the limit:
# iogpu.wired_limit_mb when it is set, else Metal's recommendedMaxWorkingSetSize - the macOS default, which changes with
# the version (16 GB: 10922 MB on macOS 27.2, 12124 MB on 27.3), so it is asked, not worked out.  The engine checks
# again at every start (its "memory:" line); ABYSS_TEST_MEM_MB / ABYSS_TEST_WSET_MB / ABYSS_TEST_WIRED_MB pretend
if [ "$SMALL" != 0 ]; then
    MC=$(ABYSS_MTP=${ABYSS_MTP:-$MTP} "$D/abyss-metal" --model "$M" --ple "$E" --mem-check 2>/dev/null | grep '^MEMCHECK ' || true)
    mc() { printf '%s\n' "$MC" | tr ' ' '\n' | sed -n "s/^$1=//p"; }
    if [ -z "$MC" ]; then
        echo "start.sh: the GPU memory check did not run; the engine checks again as it starts (abyss-metal.log)" >&2
    else
        if [ "$(mc source)" = sysctl ]; then SRC="iogpu.wired_limit_mb"
        else SRC="Metal's recommendedMaxWorkingSetSize (iogpu.wired_limit_mb is 0: the macOS default)"; fi
        echo "start.sh: GPU memory: need $(mc need_mb) MB + margin $(mc margin_mb) MB at context $(mc ctx), limit $(mc lim_mb) MB from $SRC; macOS $(mc macos), memory $(mc mem_mb) MB"
        if [ "$(mc fits)" != 1 ] && [ "$FORCE" != 1 ]; then
            if [ "$(mc too_small)" = 1 ]; then
                echo "start.sh: the model needs $(mc need_mb) MB of GPU memory (+ $(mc margin_mb) MB of room); that would leave macOS" >&2
                echo "  under 3 GB of this Mac's $(mc mem_mb) MB.  It would not fit.  --force tries anyway." >&2
                exit 1
            fi
            echo "start.sh: the model needs $(mc need_mb) MB of GPU memory (+ $(mc margin_mb) MB of room); macOS lets the GPU use" >&2
            echo "  $(mc lim_mb) MB.  Raise the limit, then start again:" >&2
            echo "    sudo sysctl iogpu.wired_limit_mb=$(mc suggest_mb)" >&2
            echo "  (a restart undoes it, or: sudo sysctl iogpu.wired_limit_mb=0).  Close other apps while it runs." >&2
            echo "  --force starts anyway (the engine warns; loading may fail, or generation stall)." >&2
            exit 1
        fi
    fi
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
# (the engram read on the host is not resident: the page cache keeps what it can, so it is not counted)
if [ "$MIN" != 48 ]; then NEED=$(need_mb "$M"); else NEED=$(need_mb "$M" ${E:+"$E"}); fi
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
# MTP: on (a GGUF, and an MLX folder since 0.2.6); --no-mtp or ABYSS_MTP=0 off
[ -n "$MTP" ] || MTP=1
# macOS marks files from a browser download; the engine and the kernels must not be
xattr -dr com.apple.quarantine "$D" 2>/dev/null || true

make_env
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
