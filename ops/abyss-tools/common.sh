# shared by the scripts: where Abyss is, and whether it is running
ABYSS="${ABYSS_DIR:-@ABYSS@}"      # (setup-deepseek.sh writes Abyss's folder here)
PY="$ABYSS/.venv/bin/python"
CMAKE="$ABYSS/.venv/bin/cmake"
TOOLS="$(cd "$(dirname "$0")" && pwd)"

# the server (python <Abyss>/serve/server.py) or the engine itself (<Abyss>/build/abyss, build-hip/abyss on AMD, the
# old name strata). Judged from the start of the command; Strata / Maya use the same names (serve/server.py, strata),
# so the path of Abyss's folder tells them apart
ABYSS_RE=$(printf '%s' "$ABYSS" | sed 's/[.[\*^$]/\\&/g')
SERVER_PAT="^[^ ]*python[0-9.]* $ABYSS_RE/serve/server\.py "
PAT="$SERVER_PAT|^$ABYSS_RE/(build|build-hip)/(abyss|strata)( |\$)"
procs() { pgrep -af "$PAT"; }
running() { pgrep -f "$PAT" >/dev/null; }
