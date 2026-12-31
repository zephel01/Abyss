# Contributing to Abyss

Reports and pull requests are welcome. Abyss is a fork of [Project Maya](https://github.com/mw00/project-maya):
an issue or a change that is about Maya's own parts (GLM-5.3-Flash, the installer, AMD) may belong upstream there.

## DeepSeek V4: a speed report, a bug, a new machine

Open an issue with:

- GPU(s) (model, VRAM, PCIe as `nvidia-smi` shows it), CPU, RAM, disk, CUDA version;
- the model file (repository and quant) and `--max-context`;
- your config (`abyss-*.json`, without an API key) and the engine log's `glm fast:`, `glm prefill:`, `deepseek4:` and
  `glm stat:` lines (the log is the config's `"log"`);
- what you did and what you saw (the request, the answer or the error).

An output problem is best shown against llama.cpp on the same GGUF: `tools/dsv4_logits_dump.cpp` and
`STRATA_GLM_SCORE_REF` ([docs/deepseek4/PORT.md](docs/deepseek4/PORT.md)).

The sections below are Maya's and apply to its GLM-5.3-Flash setup.

## A speed report or a new machine

Open an issue with:

- **`./abyss.sh --bench --deep`** (Abyss stopped), and paste `abyss-bench.txt` (the
  [speed report](https://github.com/zephel01/Abyss/issues/new?template=bench.md) template). It has the speeds, where a
  token's time goes, the likely bottleneck and a quality check; [docs/BENCH.md](docs/BENCH.md) explains each line.
  `./abyss.sh --report` adds the setup and the engine log (`abyss-report.txt`, includes the bench). Windows:
  `START-ABYSS.bat --bench --deep` / `--report`.
- **A build from source without the installer** is fine too. Send the same things by hand:
  - the exact engine command and environment (`STRATA_GLM_*` settings);
  - GPUs (model, VRAM, PCIe generation and width as `nvidia-smi` shows them), CPU, RAM, disk;
  - model and context length;
  - the engine log's `glm fast:`, `glm split`, `glm stat:` and `glm spec:` lines.

  For numbers comparable with the README's table, measure the way `--bench` does: three questions of 256 tokens,
  greedy, thinking off, one short warm-up first; prefill (reading the prompt) at 2048 and 8192 tokens.

Name your Abyss version (`VERSION`, or the commit). Say what you measured and what you didn't.

## A bug

Run `./abyss.sh --report` right after the failure and attach `abyss-report.txt`. If the engine stopped, add the end
of its log (the `.log` next to your `abyss-*.json` / `maya-*.json`). Wrong or garbled output: `./abyss.sh --bench`
too - its quality check tells a broken kernel on your GPU from a prompt problem.

## A pull request

- **Base it on `main`** and keep it to one topic.
- **Measure before and after** on your hardware, same harness, and put the numbers in the description. If the
  output changes (it can: which expert runs on the CPU or the GPU changes the last bits), say so.
- **New settings** are `STRATA_GLM_*` environment variables, off or at today's behaviour by default unless measured
  better, with a row in the README's Tuning table.
- **AMD (HIP) and other backends:** keep NVIDIA's code path unchanged (`#if defined(STRATA_USE_HIP)`). We can't test
  AMD ourselves, so we merge AMD changes on your measurements once NVIDIA builds and behaves the same.
- **A new CUDA call needs its AMD mapping.** The AMD build compiles the same sources with
  `include/strata/hip_compat/` forced in. A CUDA runtime or cuBLAS name without a `#define` there breaks every AMD build,
  as v1.0.21 did. `python tools/check_hip_compat.py` names any missing one.
- **Every branch push and pull request runs the checks** (GitHub Actions, `.github/workflows/tests.yml`), with no GPU needed:
  - the AMD-mapping check;
  - the server tests;
  - the installer and tools tests;
  - the public CPU build, its CTest inventory and declared llama.cpp pin consistency.

  A pull request is merged only when they pass. After configuring, run
  `python3 tools/ctest_inventory.py build --check-pins` to check CTest discovery without running test binaries;
  CI adds `--strict` to reject unlisted registrations. Keep `TEST_SPECS` in `tools/ctest_inventory.py` aligned with
  intentional registration changes; absences in the optional public-snapshot locations and fixtures are notes,
  while `--require` and `--require-feature` make them actionable failures. `--check-pins` compares the declared llama.cpp commit in
  `setup.py`, the CMake `FetchContent_Declare`, `third_party/ggml/VERSION.txt` and GitHub workflow/action checkout
  refs or `LLAMA_CPP_COMMIT` env declarations; unsupported declaration forms fail closed. Any function/macro-local
  `include()`/`add_subdirectory()` is rejected even in an unused body; move it to file scope or use a literal pin
  declaration. Reachable `block()`/`endblock()` and `return()` with arguments also fail closed. Literal builtin
  `include(GoogleTest)` is allowed only without a repo-local shadow or source-level `CMAKE_MODULE_PATH` override/taint;
  other module includes and externally supplied module paths remain unverified. The pre-existing explicit `FetchContent`
  builtin allowance is unchanged. This is a consistency check of those declarations, not a claim of full-source
  compatibility or a security audit of arbitrary scripts. Public CI checks the public-root registrations; model-level
  tests in `tests/CMakeLists.txt` are not modeled as default expectations and need explicit `TEST_SPECS` entries when
  a full-source checkout is checked with `--strict`.
- **A release is built on its `ci-v<version>` branch before the tag:** a push there runs every workflow (tests,
  arm-build, prebuilt with the Windows and Linux CUDA archives). The tag then runs only prebuilt, which attaches that
  branch run's archives to the release (checked against their SHA-256) instead of building them again; it builds them
  itself only when neither that run nor main's run of the same commit has them (artifacts are kept 14 days). Pushes
  to main run tests, arm-build and prebuilt (whose Windows job replaces windows-build there; windows-build is now
  by hand only).
- **Before merging, we build every NVIDIA target** and run on Tesla V100s (one GPU and two):
  - the engine's parity tests (`glm_*_parity --selftest`);
  - a decode / prefill A/B;
  - the server end to end.
- **Areas where help is welcome:**
  - decode speed when every expert fits in VRAM (kernel launches and host waits dominate there);
  - Windows with NVIDIA GPUs;
  - AMD;
  - consumer GPUs from 12 to 32 GB;
  - docs.

## Docs language

English is the default: pages, comments and the messages a script prints. A page's Japanese mirror is `<name>.ja.md`
next to it (`docs/amd/README.md` and `docs/amd/README.ja.md`), and the two link each other - the English page's first
lines to `[日本語](<name>.ja.md)`, the mirror to `[English](<name>.md)`. Change both in the same pull request: a mirror
that no longer matches the English page is worse than none. That includes the tools' own docs: `ops/abyss-tools/` has
`README.md` and `README.ja.md`, and the setup writes both into the user's `Abyss-tools` folder.
`tools/test_docs_pairs.py` fails on a `.ja.md` without its base, or on either page missing its link.

Every merged change ships in a release (`CHANGELOG.md`), with credit.
