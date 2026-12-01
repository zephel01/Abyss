#!/bin/sh
# Abyss's start / stop / update wrapper (this file is copied to <Abyss-tools>/abyss.sh by setup-deepseek.sh)
#   abyss.sh start [model]     rebuild the engine if the sources changed, then start it in the background (no
#                              name: the model of the last start)
#   abyss.sh start -f [model]  the same in this terminal (Ctrl+C stops it; this is the one for systemd)
#   abyss.sh stop              stop the running Abyss
#   abyss.sh restart [model]   stop, then start (no name: the running model)
#   abyss.sh status            the git position, whether the engine matches the sources, whether it runs
#   abyss.sh update            git pull, then rebuild the engine (does not start it)
#   abyss.sh build             just rebuild the engine (changed files only)
#   abyss.sh log [model]       follow the server's log (tail -f)
#   abyss.sh models            the models that can run (run-abyss-*.sh) and their ports
#   abyss.sh --calibrate       tune the CPU lane / PCIe split for this PC (stopped; 10-15 minutes)
#   (other Abyss options - --gpu-tune / --check / --bench / --terminal - go straight to abyss.py)
. "$(dirname "$0")/common.sh"
cd "$ABYSS" || exit 1

usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$TOOLS/abyss.sh"; exit 1; }

LAST="$TOOLS/logs/last-model"      # the name of the model started last

# the running model's name (from the server's --config .../abyss-<model>.json); empty when it is not running
running_model() {
  pgrep -af "$SERVER_PAT" | sed -n 's/.*--config [^ ]*\/abyss-\([^ ]*\)\.json.*/\1/p' | head -n 1
}

# the --port of a run script
port_of() { sed -n 's/.*"--port" "\([0-9]*\)".*/\1/p' "$1"; }

# the run script for model name $1 (optional), into $script
# no name: the only run-abyss-*.sh when there is one; else the running model, then the one started last
pick_script() {
  if [ -n "$1" ]; then
    script="$ABYSS/run-abyss-$1.sh"
  else
    set -- "$ABYSS"/run-abyss-*.sh
    if [ "$#" -eq 1 ]; then
      script="$1"
    else
      m=$(running_model)
      [ -z "$m" ] && [ -f "$LAST" ] && m=$(cat "$LAST")
      [ -n "$m" ] && [ -x "$ABYSS/run-abyss-$m.sh" ] || { echo "there is more than one run script: name the model: $(ls run-abyss-*.sh | sed 's/run-abyss-\(.*\)\.sh/\1/' | tr '\n' ' ')"; exit 1; }
      script="$ABYSS/run-abyss-$m.sh"
    fi
  fi
  [ -x "$script" ] || { echo "$script is missing (Abyss's setup-deepseek.sh writes it)"; exit 1; }
  model=$(basename "$script" .sh | sed 's/^run-abyss-//')
  cfg="$ABYSS/abyss-$model.json"
  log="$TOOLS/logs/server-$model.log"
}

# the engine's build folder: build/ for NVIDIA, build-hip/ for AMD (HIP); with both, the newer engine's
engine_dir() {
  best=""; bestt=0
  for d in "$ABYSS/build" "$ABYSS/build-hip"; do
    for e in "$d/abyss" "$d/strata"; do
      [ -x "$e" ] || continue
      t=$(stat -c %Y "$e" 2>/dev/null || echo 0)
      if [ "$t" -gt "$bestt" ]; then bestt=$t; best=$d; fi
    done
  done
  if [ -z "$best" ]; then
    for d in "$ABYSS/build" "$ABYSS/build-hip"; do
      [ -f "$d/CMakeCache.txt" ] && { best=$d; break; }
    done
  fi
  [ -n "$best" ] && printf '%s\n' "$best"
}

# rebuild the engine (changed files only); with no build folder, configure it as the README says first
build_engine() {
  d=$(engine_dir)
  [ -n "$d" ] || { echo "!! there is no engine build folder ($ABYSS/build or build-hip): run Abyss's setup-deepseek.sh"; return 1; }
  if [ -z "$(pending_build)" ]; then echo "== the engine is up to date"; return 0; fi
  echo "== rebuilding the engine (changed files only): $d"
  "$CMAKE" --build "$d" --target strata -j "$(nproc)" | grep -E "error|Linking (CXX|HIP) executable" || true
  [ -z "$(pending_build)" ]
}
# a clue that something is not built yet (empty when nothing is). Ninja: its -n listing; Makefiles: the sources' mtimes
pending_build() {
  d=$(engine_dir) || return 0
  eng="$d/abyss"
  [ -x "$eng" ] || eng="$d/strata"
  gen=$(sed -n 's/^CMAKE_GENERATOR:INTERNAL=//p' "$d/CMakeCache.txt" 2>/dev/null)
  case "$gen" in
    Ninja*) "$ABYSS/.venv/bin/ninja" -C "$d" -n strata 2>/dev/null |
              grep -v -e '^ninja: no work' -e '^ninja: Entering' ;;
    *)      find "$ABYSS/CMakeLists.txt" "$ABYSS/cmake" "$ABYSS/src" "$ABYSS/include" "$ABYSS/third_party/ggml" \
              -newer "$eng" -print -quit 2>/dev/null | sed 's|^|newer source: |' ;;
  esac
}

cmd_start() {
  fg=
  [ "$1" = "-f" ] && { fg=1; shift; }
  pick_script "$1"
  if running; then echo "Abyss is already running"; exit 1; fi

  build_engine || echo "!! the build failed - starting the current engine"
  mkdir -p "$TOOLS/logs"
  echo "$model" > "$LAST"
  echo "== model: $model  port: $(port_of "$script")"
  [ -n "$fg" ] && exec "$script"

  # background: detach from the terminal and wait for "ready" (Ctrl+C stops the wait; the server keeps running)
  : > "$log"
  setsid nohup "$script" >"$log" 2>&1 </dev/null &
  pid=$!
  echo "== starting (pid $pid)  log: $log"
  echo "   engine log: $ABYSS/abyss-$model.log"
  echo "   loading takes about a minute (the dense weights go to the GPU and every expert into VRAM and RAM)"
  while kill -0 "$pid" 2>/dev/null; do
    if grep -q '^ready:' "$log"; then
      grep -A1 '^ready:' "$log"
      echo "== started. Stop it with $TOOLS/abyss.sh stop"
      exit 0
    fi
    sleep 2
  done
  echo "!! it did not start. The log's last lines:"
  tail -n 20 "$log"
  exit 1
}

# wait $1 seconds; 0 when it stopped
wait_stop() {
  i=0
  while running; do
    [ "$i" -ge "$1" ] && return 1
    sleep 1; i=$((i + 1))
  done
}

# SIGTERM to the server only. server.py treats SIGTERM like Ctrl+C: it sends QUIT to the engine, tidies up and exits
# (not SIGINT: a server started by `setsid nohup ... &` inherits it ignored. Same as Maya-tools)
# a request in flight closes its answer within 40 s (STRATA_ENGINE_WRAP_S) and the engine's exit is waited for up to
# 50 s (STRATA_ENGINE_QUIT_S), so this waits 100 s; then SIGTERM -> SIGKILL to the engine too
cmd_stop() {
  if ! running; then echo "Abyss is not running"; return 0; fi
  procs | sed 's/^/  /'
  echo "== stopping (SIGTERM to the server)"
  pkill -TERM -f "$SERVER_PAT"
  wait_stop 100 && { echo "== stopped"; return 0; }
  echo "== still running: SIGTERM to the engine too"
  pkill -TERM -f "$PAT"
  wait_stop 10 && { echo "== stopped"; return 0; }
  echo "== forced (SIGKILL)"
  pkill -KILL -f "$PAT"
  wait_stop 5 && { echo "== stopped"; return 0; }
  echo "could not stop it:"; procs | sed 's/^/  /'
  exit 1
}

cmd_status() {
  echo "git        : $(git log -1 --format='%h %s' | cut -c1-90)"
  git fetch -q 2>/dev/null && echo "behind     : $(git rev-list --count HEAD..@{u} 2>/dev/null || echo '?') commits (origin)"
  eng=""
  d=$(engine_dir) || d=""
  if [ -n "$d" ]; then
    eng="$d/abyss"
    [ -x "$eng" ] || eng="$d/strata"   # (the name up to v1.3.163)
  fi
  if [ -n "$d" ] && [ -x "$eng" ]; then
    arch=$(sed -n -e 's/^CMAKE_HIP_ARCHITECTURES:[A-Z]*=//p' -e 's/^CMAKE_CUDA_ARCHITECTURES:[A-Z]*=//p' "$d/CMakeCache.txt" 2>/dev/null | head -n 1)
    echo "engine     : $eng  [arch $arch, $(date -r "$eng" '+%Y-%m-%d %H:%M')]"
    if [ -z "$(pending_build)" ]; then echo "src        : matches (up to date)"; else echo "src        : the sources are newer -> abyss.sh build"; fi
  else
    echo "engine     : not built (run Abyss's setup-deepseek.sh)"
  fi
  if running; then echo "server     : running ($(running_model))"; procs | sed 's/^/             /'; else echo "server     : stopped"; fi
}

# the run-abyss-*.sh list (* = running, > = the one a missing model name picks)
cmd_models() {
  cur=$(running_model)
  last=$(cat "$LAST" 2>/dev/null)
  for f in "$ABYSS"/run-abyss-*.sh; do
    [ -x "$f" ] || continue
    m=$(basename "$f" .sh | sed 's/^run-abyss-//')
    mark=" "
    [ "$m" = "$last" ] && mark=">"
    [ "$m" = "$cur" ] && mark="*"
    printf '%s %-22s port %s\n' "$mark" "$m" "$(port_of "$f")"
  done
  echo "(* running  > started last; start / restart without a model name uses it)"
}

need_stopped() {
  if running; then
    echo "Abyss is running. Stop it first:"
    procs | sed 's/^/  /'
    exit 1
  fi
}

cmd_update() {
  need_stopped
  if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    echo "Abyss has uncommitted changes. Commit them or move them aside with git stash first:"
    git status --short --untracked-files=no
    exit 1
  fi
  old=$(git rev-parse HEAD)
  git pull -q --ff-only || { echo "cannot fast-forward: rebase / reset by hand"; exit 1; }
  new=$(git rev-parse HEAD)
  if [ "$old" = "$new" ]; then
    echo "== no new commits"
  else
    echo "== commits taken in"
    git log --oneline "$old..$new" | cut -c1-120
    if git diff "$old" "$new" -- setup.py | grep -q '^[-+]LLAMA_CPP_COMMIT'; then
      echo "!! llama.cpp's pinned commit changed: rm -rf third_party/llama.cpp, then run Abyss's setup-deepseek.sh (it fetches it again)"
    fi
    if git diff "$old" "$new" -- tools/iq_pack.py tools/strata_tokenizer.py | grep -q '^[-+]'; then
      echo "!! the tools that make the pack changed: delete the pack and let Abyss's setup-deepseek.sh make it again if needed"
    fi
  fi
  build_engine
}

cmd_log() {
  pick_script "$1"
  [ -f "$log" ] || { echo "$log is missing (start writes it when it runs the server in the background)"; exit 1; }
  exec tail -n 50 -f "$log"
}

cmd="$1"
[ -n "$cmd" ] && shift
case "$cmd" in
  start)     cmd_start "$@" ;;
  stop)      cmd_stop ;;
  restart)   [ -z "$1" ] && set -- $(running_model); cmd_stop && cmd_start "$@" ;;
  status)    cmd_status ;;
  update)    cmd_update ;;
  build)     need_stopped; build_engine ;;
  log)       cmd_log "$@" ;;
  models)    cmd_models ;;
  --calibrate|--gpu-tune)
             if running; then echo "!! Abyss is running: $TOOLS/abyss.sh stop first"; exit 1; fi
             exec "$PY" "$ABYSS/abyss.py" "$cmd" "$@" ;;
  -*)        exec "$PY" "$ABYSS/abyss.py" "$cmd" "$@" ;;   # Abyss's own options: --check / --bench / --terminal ...
  *)         usage ;;
esac
