# Abyss-tools

**English** · [日本語](README.ja.md)

The operations folder around Abyss: starting, stopping and updating it. Abyss's own `setup-deepseek.sh` makes it (the
template lives in the repo's `ops/abyss-tools/`). It sits beside the repo so your own notes can live here too: this
README is not overwritten when the setup runs again; `abyss.sh` and `common.sh` are replaced when the template
changes, and the old ones are kept as `.bak`.

```
~/llm/apps/
  Abyss/         the repo (git): the engine build/, the configs abyss-<model>.json, the start scripts
                 run-abyss-<model>.sh
  Abyss-data/    the model files and packs (outside git; an update does not touch them)
  Abyss-tools/   this folder
```

Abyss is a fork of [Project Maya](https://github.com/mw00/project-maya) (MIT), which grew out of
[Strata](https://github.com/Niko1221/Strata) (MIT). The manual is the repo's `docs/MANUAL.md`
([Japanese](docs/MANUAL.ja.md)).

## Scripts

Everything goes through `./abyss.sh <command>` (no argument prints the list). It is not the repo's own `abyss.sh`,
which is the installer inherited from Maya.

| | |
| --- | --- |
| `./abyss.sh start [model]` | rebuild the engine if the sources changed, then start `run-abyss-<model>.sh` in the background and wait for `ready`. The log is `logs/server-<model>.log` |
| `./abyss.sh start -f [model]` | the same, in this terminal (Ctrl+C stops it). This is the one for systemd and other autostart |
| `./abyss.sh stop` | stop the running Abyss (SIGTERM to the server: the same cleanup as Ctrl+C; if it does not stop in 100 s, SIGTERM to the engine, then SIGKILL) |
| `./abyss.sh restart [model]` | stop, then start (no model name: the running model) |
| `./abyss.sh status` | the git position and the commits origin has that you do not, whether the engine matches the sources, whether it runs |
| `./abyss.sh update` | `git pull --ff-only`, then rebuild the engine (does not start it); refuses while it runs or with uncommitted changes |
| `./abyss.sh build` | just rebuild the engine (changed files only; stopped only) |
| `./abyss.sh log [model]` | `tail -f` the server's log |
| `./abyss.sh models` | the models that can run (`run-abyss-*.sh`) and their ports. `*` running, `>` started last |
| `./abyss.sh --calibrate` | tune the CPU lane / PCIe split for this PC (stopped, 10-15 minutes; CUDA only - on HIP use `--bench --deep`) |
| `./abyss.sh --bench --deep` | where a token's time goes, the bottleneck and the PCIe / CPU-lane share sweep |

`[model]` is the `<model>` part of `run-abyss-<model>.sh`. With no name: the only one when there is one, else the
running model, then the one started last. To drive an Abyss elsewhere: `ABYSS_DIR=/path/to/Abyss ./abyss.sh status`

## Starting and stopping

```sh
./abyss.sh start    # about a minute: the dense weights go to the GPU, the experts into VRAM and RAM
./abyss.sh log      # watch it (Ctrl+C leaves the server running)
./abyss.sh stop     # stop
```

- Dashboard: `http://127.0.0.1:<port>/`; OpenAI-compatible API: `http://127.0.0.1:<port>/v1`; Anthropic-compatible:
  `/v1/messages`
- Two logs: the server's (`logs/server-<model>.log`) and the engine's (the repo's `abyss-<model>.log`)
- To let it think, ask for a few thousand `max_tokens`: the server keeps at least 1024 tokens for the answer, so a few
  hundred close the reasoning almost at once

## Adding models, changing the settings

Run Abyss's `setup-deepseek.sh` again (steps already done are skipped). Another quant is `--quant`, the context
`--context`, the port `--port`. The config `abyss-<model>.json` can be edited by hand as well (the engine's settings
go in its `"env"`; `docs/SETTINGS.md` lists every key).

## Updating

```sh
./abyss.sh stop
./abyss.sh update    # git pull + rebuild the engine
./abyss.sh start
```
