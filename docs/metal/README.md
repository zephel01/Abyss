# abyss-metal (Apple silicon, preview)

Abyss's engine for Apple silicon (Metal). It runs Qwen4-35B-A3B (UD-Q4_K_XL) with its engram (PLE) on the Mac's GPU, and serves an OpenAI-compatible API through Abyss's shared `serve/server.py`.

**This is a preview.** Nothing outside "What was checked" below has been tested.

日本語：[README.ja.md](README.ja.md)

## What was checked

| Item | Checked |
|---|---|
| Mac | MacBook Pro, M3 Max (40-core GPU), 64 GB |
| macOS | 27.0 (26A428) |
| Context | up to 8192 tokens (the default and the limit) |
| Decoding | greedy and sampling (temperature, top_k, top_p, min_p, penalty_*, seed); with and without MTP (draft-and-verify) |
| Server | `serve/server.py` (unchanged): OpenAI-compatible `/v1/chat/completions`, streaming and non-streaming, a 2-turn chat, a client that disconnects mid-stream |
| Repeatability | the same input twice gives the same output (same md5) |

Other Macs (M1, M2, M4, 36 GB and 48 GB, ...) have not been tried yet.  Macs with 24 to 35 GB use UD-IQ2_M (from v0.2.4) and 16 to 23 GB UD-IQ2_XXS (from v0.2.3) (below), not tried on real hardware.

## Requirements

- Apple silicon (M1 or later: the Metal Apple7 family)
- macOS 15 or later (`MTLResidencySet`)
- GPU memory (`recommendedMaxWorkingSetSize`) above the total under "Memory" below
- To build: Xcode (the `metal` compiler; from Xcode 26 the Metal Toolchain is installed separately) and CMake 3.20 or later.  Not needed for the prebuilt one

### Memory (context 8192, measured)

| Part | Size |
|---|---|
| Model (UD-Q4_K_XL) | 24.72 GB |
| KV and work buffers (ub 2048) | about 1.4 GB |
| **Total (ub 2048, the default)** | **about 26.1 GB** |
| engram (IQ4_NL, 11.52 GB) | read from the SSD through the page cache; not resident on the GPU |
| Total with `ABYSS_PLE=gpu` (the engram on the GPU, as before v0.2.2) | 37.61 GB |

- From v0.2.2 the engram is read on the CPU (`ABYSS_PLE=host`, the default for a GGUF): only the rows each token needs (16 rows, about 1.2 KB).  macOS keeps the file in its page cache while memory allows; when it does not, the rows come from the SSD.  The output is the same as with `ABYSS_PLE=gpu`.
- On a 64 GB M3 Max, `recommendedMaxWorkingSetSize` is 53084 MB, which is enough.  A 36 GB Mac's is about 27 GB (75%), above 26.1 GB.  36 GB and 48 GB Macs have not been tried on real hardware.
- On a 36 GB Mac, the 26.1 GB resident plus the 11.5 GB engram file is more than 36 GB, so the engram cannot all stay in the page cache and some rows come from the SSD.  With every row read from the SSD (`ABYSS_PLE_NOCACHE=1`) on a 64 GB M3 Max, generation was about the same (within 1%) and the p4k prefill about 5% slower.  That was the M3 Max's internal SSD.  Some Macs (256 GB models, for example) have slower SSDs; not checked (a token reads only 16 rows, so it will most likely keep up).
- If the total is over `recommendedMaxWorkingSetSize`, the engine prints what it needs and this advice, then goes on (from v0.2.3; macOS may still find the room, or loading may fail).  `start.sh` checks first (from v0.2.7: `abyss-metal --mem-check` works out the GPU memory the settings need from the GGUF's metadata, without reading the weights, and adds a 512 MB margin; the limit is `iogpu.wired_limit_mb` when it is set, otherwise Metal's `recommendedMaxWorkingSetSize`; one `start.sh: GPU memory:` line prints both and where the limit came from), stops with the same advice, and goes on with `--force`.  The setting lasts until the next restart (or `sudo sysctl iogpu.wired_limit_mb=0`):

  ```
  sudo sysctl iogpu.wired_limit_mb=<the suggested value>
  ```

  Leave several GB for macOS and your other apps.

### Macs with less than 36 GB (from v0.2.3)

These Macs use a smaller file with the same engram: 24 to 35 GB UD-IQ2_M (15.09 GB, from v0.2.4), 16 to 23 GB UD-IQ2_XXS (11.88 GB).  Below 36 GB `./start.sh` picks the file and the setting below by itself.  **Not tried on a real 16, 24 or 32 GB Mac**: only pretended on the M3 Max (`ABYSS_TEST_MEM_MB`, `ABYSS_TEST_WSET_MB`).

```sh
hf download unsloth/Qwen4-35B-A3B-GGUF \
  UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf \
  engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file --local-dir ~/models/qwen4
```

(16 to 23 GB: `UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf` in place of the UD-IQ2_M line.  On 24 to 35 GB without UD-IQ2_M, `start.sh` uses UD-IQ2_XXS if it is there, with the UD-IQ2_M setting, and says UD-IQ2_M answers better.)

#### 24 to 35 GB: UD-IQ2_M (from v0.2.4)

| UD-IQ2_M (context 8192, ubatch 512) | On the GPU |
|---|---|
| With the MTP layer | 15.73 GB |
| No MTP layer (`ABYSS_MTP=0`): what `start.sh` uses on 24 to 35 GB | 15.21 GB |

- A 24 GB Mac's GPU limit is 2/3 of its memory (16384 MB, 17.18 GB): 15.21 GB fits without the sysctl.  About 9 GB is left for macOS and everything else: close Chrome and large apps while you use it.  A 32 GB Mac's limit is 21.8 GB, with about 17 GB left.
- MTP is off here: with these weights the two-column verify costs more than it saves.  On the M3 Max imitating this setting, 512 tokens with and without MTP: code 86.9 / 92.0, p4k 90.7 / 92.1, ja 72.0 / 90.4 tok/s, the same output.  A small Mac's GPU is smaller in about the same proportion as its memory bandwidth, so it is expected to be the same there.  `ABYSS_MTP=1` turns it on.
- The answers are the same as llama.cpp's on the same file (7 checks of STAGE1.ja.md, all within the line), and better than UD-IQ2_XXS's (on kl_ja, top-1 76.5% against 73.8% and KL 0.151 against 0.229; SMALL_MAC.ja.md steps 4 and 5).
- Speed: not measured on a 24 or 32 GB Mac.  The estimate (SMALL_MAC.ja.md) is about 29 tok/s on an M2 or M3 (100 GB/s).  The M3 Max imitating the setting gave 90 tok/s: that is not a 24 GB Mac's speed.
- On 24 GB the engram (11.5 GB) does not all stay in the page cache either, so many rows come from the SSD (see the 36 GB note above).

#### 16 to 23 GB: UD-IQ2_XXS (from v0.2.3)

| UD-IQ2_XXS | On the GPU |
|---|---|
| Defaults (MTP, context 8192) | 12.76 GB |
| No MTP layer (`ABYSS_MTP=0`), context 4096 (`ABYSS_CTX`), ubatch 256 | 11.76 GB |
| + token_embd on the CPU (`ABYSS_EMBED=host`): what `start.sh` uses on 16 to 23 GB | 11.48 GB |

- A 16 GB Mac's GPU limit depends on the macOS version: 10922 MB (2/3) up to macOS 27.2, 12124 MB on macOS 27.3 (reported on an M4).  The engine needs about 11.0 GB with these settings (from v0.2.7 counted exactly: 10999 MB at context 4096), plus the 512 MB margin.  At 12124 MB it fits; at 10922 MB `start.sh` stops and suggests `sudo sysctl iogpu.wired_limit_mb=12800` (above).  That leaves about 3.5 GB for macOS and everything else: quit the browser and other apps.  Do not set it higher.
- The answers are the same as llama.cpp's on the same file (7 checks of STAGE1.ja.md, all within the line: top-1 within 1.0 point, KL within 10%), but a 2-bit file answers less well than Q4.
- Speed: not measured on a small Mac.  The estimate (SMALL_MAC.ja.md, memory bandwidth × 0.64 ÷ bytes read per token) is about 21 tok/s on an M1 (68 GB/s), more in proportion on faster memory; a small GPU may be slower still, held back by the IQ decoding.  The M3 Max (400 GB/s) imitating the 16 GB setting gave 88 tok/s: that is not a 16 GB Mac's speed.
- The engram does not stay in the page cache next to the model on these Macs, so most rows come from the SSD (see the 36 GB note above).

## Prebuilt (recommended)

No compiler, Xcode or CMake needed.  This one line in Terminal installs the newest preview (the newest release whose tag starts with `metal-v`) to `~/abyss-metal/<tag>` and points `~/abyss-metal/current` at it:

```sh
curl -fsSL https://raw.githubusercontent.com/zephel01/Abyss/metal/metal/dist/install.sh | bash
```

- A given version: `... | bash -s -- --tag metal-v0.2.0-preview`.  Another place: `--dir <folder>`.
- It checks the download's SHA-256 before unpacking.  An older version stays where it was.
- Then follow `~/abyss-metal/current/README.txt` (`./abyss-metal-test`, the model download, `./start.sh`).
- Nothing else to install, Python included: the first `./start.sh` sets up the folder's own Python (uv, pinned versions, about 40 MB; Homebrew, pyenv and any Python you have are not touched).

By hand: download `abyss-metal-macos-arm64.tar.gz` from [Releases](https://github.com/zephel01/Abyss/releases) and unpack it.  The binaries are signed ad hoc, not notarised by Apple, so after a browser download macOS may say a file "cannot be opened" or "is damaged".  Then run this (not needed after a download with `curl`):

```sh
xattr -dr com.apple.quarantine <the unpacked folder>
```

## Build

From Xcode 26 the `metal` compiler is a separate component.  Check for it and install it when it is missing:

```sh
xcrun -sdk macosx metal --version || xcodebuild -downloadComponent MetalToolchain
```

The same line fixes a build that stops with `cannot execute tool 'metal' due to missing Metal Toolchain` or `unable to find utility "metal"`.  When `xcodebuild` is missing or points at the command line tools only, install Xcode, run `sudo xcode-select -s /Applications/Xcode.app`, and try again.  If it still does not build, use the prebuilt one above.

```sh
git clone https://github.com/zephel01/Abyss.git
cd Abyss
git checkout metal
cmake -S metal -B build-metal -DCMAKE_BUILD_TYPE=Release
cmake --build build-metal -j
./build-metal/abyss-metal-test        # unit tests (OK: 521 passed)
```

This builds `build-metal/abyss-metal` (the engine) and `build-metal/abyss.metallib` (the GPU kernels).

## Model files

| File | Example |
|---|---|
| Model (GGUF; give the first part of the split) | `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` |
| engram (PLE) | `Qwen4-35B-A3B-engram-IQ4_NL.gguf_file` |

Download (with the Hugging Face `hf` command):

```sh
hf download unsloth/Qwen4-35B-A3B-GGUF \
  UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file \
  --local-dir ~/models/qwen4
```

- The UD-Q4_K_XL part `00002-of-00002` is not needed. It holds the same data as the engram (the same 11.52 GB), and the engram is given separately with `--ple`.
- abyss-metal reads `00001` alone (checked: the engine starts with only `00001` in place).
- On 2026-12-07 unsloth updated the MTP layer (blk.40). abyss-metal was checked with this updated version (sha256 of `00001`: `df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6`). If you downloaded before 12/7, you can update the file this way:

```sh
hf download unsloth/Qwen4-35B-A3B-GGUF MTP/graft_mtp.py --local-dir <work dir>
python <work dir>/MTP/graft_mtp.py <path to 00001>
shasum -a 256 <path to 00001>   # updated when it prints df7f699d…
```

## Check that the engine starts

```sh
M=~/models/qwen4/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
E=~/models/qwen4/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file
echo QUIT | ./build-metal/abyss-metal --model $M --ple $E --serve
```

It prints lines like these on stderr, then `READY 8192 stop` when it is ready:

```
abyss-metal: system: chip Apple M3 Max, memory 64 GB, macOS 27.0 (26A428), recommendedMaxWorkingSetSize 53084 MB, iogpu.wired_limit_mb 0 (the macOS default)
abyss-metal: loaded in 1.2 s, ctx 8192, 26.09 GB resident
abyss-metal: prefill as GEMM, ubatch 2048
```

Copy the first line (`system:`) into bug reports.

When it cannot run, it says why, then prints `ERR ...` and exits.

| Cause | What it prints |
|---|---|
| macOS older than 15 | `macOS 15 or later is needed ...` |
| No Metal device, or a GPU older than M1 | `no Metal device ...`, `... is not Apple7 or later ...` |
| The metallib cannot be loaded | `cannot load <path>: <reason>` |
| Not enough GPU memory | what it needs, and the `sudo sysctl iogpu.wired_limit_mb=...` advice |
| Context over 8192 | `ERR context N > 8192 (the checked limit)` |

## Using it with server.py

1. Make a Python environment (`jinja2` and `regex` are needed):

   ```sh
   python3 -m venv .venv
   .venv/bin/pip install jinja2 regex
   ```

2. Export the tokenizer from the GGUF:

   ```sh
   .venv/bin/python tools/strata_tokenizer.py --gguf $M --out ~/models/qwen4/tok
   ```

   This writes `~/models/qwen4/tok/tokenizer/`.

3. Write a config file (e.g. `metal.json`) with your own paths:

   ```json
   {
     "exe": "/Users/you/Abyss/build-metal/abyss-metal",
     "args": ["--model", "/Users/you/models/qwen4/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
              "--ple", "/Users/you/models/qwen4/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file"],
     "tokenizer": "/Users/you/models/qwen4/tok/tokenizer",
     "model_name": "qwen4-35b-a3b",
     "log": "/Users/you/abyss-metal.log"
   }
   ```

   MTP is on by default. To turn it off, add `"env": {"ABYSS_MTP": "0"}`. The engine's stderr goes to the `log` file.

4. Start it:

   ```sh
   .venv/bin/python -m serve.server --engine strata --config metal.json --port 8095
   ```

   It is ready when it prints `ready: http://127.0.0.1:8095/v1 ... context 8192 tokens`.

5. Try it:

   ```sh
   curl -s http://127.0.0.1:8095/v1/chat/completions -H 'Content-Type: application/json' \
     -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"What is the capital of Japan? One sentence."}],"max_tokens":300}'
   ```

   Add `"stream": true` for streaming.

- `temperature`, `top_p`, `top_k`, `min_p`, `seed`, `penalty_repeat`, `penalty_freq`, `penalty_present` and `penalty_last_n` are supported. Without `temperature` (or with 0 or less) decoding is greedy. Sampling runs on the CPU (`metal/host/`, the same rules as the CUDA sampler), and with the same seed the output is the same with and without MTP. Without `seed`, one is taken from the clock (the engine log gets one line).

## Main environment variables

| Variable | Default | Meaning |
|---|---|---|
| `ABYSS_MTP` | 1 | MTP (one draft token, two columns verified together). Faster generation, the same output as without MTP (greedy, or sampling with the same seed). 0 turns it off, and leaves the MTP layer out of GPU memory (about 0.5 GB with UD-IQ2_XXS and UD-IQ2_M; `start.sh` sets 0 below 36 GB). On for MLX folders too from v0.2.6 (their MTP layer is loaded either way, so on costs no memory: 37.66 GB at context 8192, about 0.9 GB under a 48 GB Mac's GPU limit of 36864 MB; that margin is from the M3 Max imitating the limit, not tried on a 48 GB Mac) |
| `ABYSS_PREFILL` | gemm | How the prompt is read. `gemv`: the one-position-at-a-time reference path (slow) |
| `ABYSS_PREFILL_SMALL` | 32 | With `ABYSS_PREFILL=gemm`, a read of fewer tokens than this (a short follow-up turn, a short prompt) goes through the gemv path, which is faster there. 0: the GEMM path for every read |
| `ABYSS_PREFIX` | 0 | 1: serve's conversation cache. A request that starts with the last one's prompt and answer, or with a saved point (the last turn, or the end of a system prompt of 2048 tokens or more), reads only the rest. About 66 MB per saved point |
| `ABYSS_PREFIX_MAX` | 6 | How many points the cache keeps |
| `ABYSS_PREFIX_LIVE` | 1 | 0: resume only from saved points, never from the last request's state. With `ABYSS_PREFILL=gemm` that keeps the output exactly the same as without the cache (live: the answer went through generation, whose rounding is not the GEMM prefill's) |
| `ABYSS_PREFIX_CHECK` | 0 | 1: after each resume, compare the restored state with the same prompt read again from 0, on stderr (debug; with gemm a live resume's later tokens change) |
| `ABYSS_UBATCH` | 2048 | How many prompt tokens go to the GPU together. 512 saves about 0.7 GB but prefill is slower |
| `ABYSS_MM_X` | half | `float`: the GEMM's input in float (for measurements) |
| `ABYSS_METALLIB` | the built one | Where `abyss.metallib` is |
| `ABYSS_CTX_UNCHECKED` | 0 | 1: allow a context over 8192, with a warning (untested) |
| `ABYSS_MEM` | 0 | 1: print the allocated memory by buffer |
| `ABYSS_PLE` | host | Where the engram is read.  `host`: the CPU reads one row per token from the file (a GGUF's default from v0.2.2, about 11.5 GB less GPU memory).  `gpu`: the whole table resident on the GPU (before v0.2.2; an MLX folder always uses this).  The output is the same |
| `ABYSS_PLE_CACHE_MB` | 64 | With `ABYSS_PLE=host`, the size of the CPU's cache of recently read engram rows |
| `ABYSS_PLE_NOCACHE` | 0 | 1: open the engram file without the macOS page cache, so rows not in the CPU cache come from the SSD every time. For checking the speed when memory is short and the file does not stay in the cache (only with the engram as its own file, `--ple`). The output is the same |
| `ABYSS_EMBED` | gpu | `host`: token_embd stays in the file and the CPU copies each token's row (about 0.3 GB less GPU memory; needs `ABYSS_PLE=host` and `ABYSS_MTP=0`).  The output is the same.  `start.sh` sets it on 16 to 23 GB |
| `ABYSS_CTX` | 8192 | The context when there is no `--max-context` (`start.sh` sets 4096 on 16 to 23 GB) |
| `ABYSS_TIME_TRACE` | unset | A file: one line per generated token with the GPU end, completion-handler and next-start times, to find pauses ([LOG.ja.md](LOG.ja.md#abyss_time_trace生成中の停止を調べる)). The output is the same |
| `ABYSS_MTP_AUTO` | MLX: 1, GGUF: 0 | 1: when the last 32 drafts' acceptance is below the break-even (from the measured iteration and token times), generate 64 tokens without drafts, then try 16 drafts. The output is the same. Not with the host engram or sampling |
| `ABYSS_NC_CHECK` | 1 | 1: the first time each multi-column kernel meets a shape, it is run once on random input next to the path it would fall back to (one column at a time); if any bit differs, that shape uses the fallback from then on (a `[nc-check]` line on stderr with the GPU name). The run ends with `nc-check <GPU>: N ok / M off / T ms` (from v0.2.7 with `(pipelines P ms, gpu wait G ms)`: where the time went). `0` off, `log` a line for every shape, `fail:<part of the kernel name>` (`all`: every shape) forces the fallback for testing |
| `ABYSS_PSO_WARM` | 1 | 0: do not build the pipelines the first request uses (the prefill's, the decode's and the multi-column kernels') in the background while the model loads (v0.2.7); they are made when first used instead, as up to v0.2.6.  A request that comes before one is done waits for it.  On a cold shader cache (the first start after an install or a macOS update) building them ahead took about 0.3 s off the first answer on the M3 Max; on a warm cache it costs 10 to 30 ms |
| `ABYSS_QSA_SG` | 6144 | The indexer picks its blocks with `qsa_rank_sg` up to this many complete blocks (context 24576), above with `qsa_select` (v0.2.6; the same blocks either way, only the time differs). `0` always `qsa_select` (v0.2.5's way) |
| `ABYSS_MTP_PRE` | 1 | 0: do not encode MTP's next iteration ahead (MLX folders only) |
| `ABYSS_WAIT` | spin | `block`: generation waits by sleeping, as up to v0.2.4 (together with `ABYSS_CBEV=shared`) |

`--max-context N` (up to 8192) makes the context shorter.

`--mem-check` (v0.2.7, GGUF only) prints one `MEMCHECK need_mb=... lim_mb=... fits=...` line and exits (0 when it fits, 3 when not): the GPU memory the model and settings need, worked out from the GGUF's metadata without reading the weights or taking GPU memory (under 0.1 s), against the limit with a 512 MB margin.  `start.sh` uses it.

## Speed (M3 Max 40-core GPU, 64 GB, tok/s)

Measured on 2026-12-13 with v0.2.2's default (`ABYSS_PLE=host`), clean (Chrome quit), thermal state 0, median of 3 rounds (re-measured the same day; the engram was read once beforehand so that it was in the page cache). The previous version's numbers (`ABYSS_PLE=gpu`, 2026-12-12, median of 3 rounds, clean) are in brackets.

The llama.cpp rows were measured earlier (its Metal backend, llama-completion, `-fa on -b 4096 -ub 512`, the same model and engram).

### Prefill (reading the prompt)

| | p512 | p4k | p8k (7900 tokens) |
|---|---|---|---|
| llama.cpp Metal (earlier) | 1083.6 | 1025.0 | – |
| abyss-metal gemm, no MTP (ub 2048, the default) | 765.2 [779.4] | 874.2 [876.4] | 841.7 [844.4] |
| abyss-metal gemm, MTP | 691.1 [691.2] | 767.4 [769.0] | 742.6 [744.2] |
| abyss-metal gemv (the reference path) | 194.4 [194.4] | 185.7 [186.9] | – |

### Generation (without and with MTP)

| | short prompt, ja | short prompt, code | after p512 | after p4k |
|---|---|---|---|---|
| llama.cpp Metal (no MTP, earlier) | 60.9 | – | – | 60.0 |
| abyss-metal, no MTP | 83.7 [68.4] | 83.7 [68.9] | 83.8 [80.2] | 75.4 [72.5] |
| abyss-metal, MTP | 87.1 [87.2] | 95.7 [96.7] | 94.7 [94.3] | 84.6 [84.2] |

- ja and code generate 256 tokens; after p512 and p4k, 128 tokens.
- Prefill is within 0.3% of the previous version, except p512 without MTP (−1.8%). The first table for this version was one round and showed p4k at −5%; that was a single run's noise.
- Generation without MTP on ja and code is faster than before mainly because of fewer pauses: with the engram on the host, a clean 1024-token run had 0 pauses over 50 ms per 1000 tokens, against 1–2 with `ABYSS_PLE=gpu` (step 3). With Chrome in use pauses still come more often; not measured again for this version.
- How much MTP helps depends on the text (draft acceptance 0.57–0.78).
- Generation after p8k is left out. The p8k prompt is the same document twice, so the generated tokens copy the prompt and MTP acceptance is 1.000; that does not show the speed on ordinary text.

### v0.2.5 generation (2026-12-13, clean, gen 256, new and 0.2.4 alternating, median of 3 rounds)

| | ja new / 0.2.4 | code new / 0.2.4 | after p4k new / 0.2.4 |
|---|---|---|---|
| GGUF, no MTP | 83.3 / 83.8 | 84.0 / 83.5 | 75.4 / 75.5 |
| GGUF, MTP | 91.4 / 87.7 | 100.1 / 95.5 | 94.0 / 89.5 |
| MLX folder, no MTP | 90.4 / 85.3 | 89.8 / 75.4 | 81.1 / 69.1 |
| MLX folder, MTP | 96.3 / 91.8 | 95.6 / 90.9 | 91.1 / 86.4 |

- After p4k is 256 tokens here (128 in the table above).
- GGUF with MTP: a separate single run (88.3 / 96.4 / 81.9) was the same as the table above, so how much of the +4–5% is real is not settled.
- MLX without MTP, ja: the 0.2.4 value is from runs without late wake-ups (60.1 with them).
- MLX's automatic MTP switch (`ABYSS_MTP_AUTO`): gen 1024 ja 86.1–86.4 → 90.0–90.1, code 97.2 → 96.0 tok/s. Gen 256 unchanged.
- With Chrome in use: MLX without MTP, ja gen 1024, 81.4 → 90.5. GGUF without MTP 81.9 → 81.6, with MTP 83.9 → 87.9 (one run each). MLX ja gen 1024 over 4 rounds (median): no MTP 89.5, MTP 86.6, MTP with the automatic switch 89.6.

### v0.2.6 (2026-12-13, clean, gen 256, new and old alternating for 3 rounds, mean of rounds 2 and 3)

GGUF and the MLX folder were measured apart (all of GGUF first, then MLX). The first round after switching paths comes out slow for both builds (MLX ja without MTP: 65–76 tok/s), so it is left out and the table shows the mean of rounds 2 and 3. Both builds were given `ABYSS_MTP` explicitly (0.2.5's MLX default is off). The output md5 matched the reference in every run.

Generation (tok/s, new / 0.2.5):

| | ja | code | after p512 | after p4k |
|---|---|---|---|---|
| GGUF, no MTP | 83.5 / 83.5 | 84.6 / 84.9 | 84.7 / 84.6 | 80.7 / 76.2 |
| GGUF, MTP | 90.8 / 90.5 | 100.8 / 100.5 | 100.4 / 99.0 | 92.4 / 88.8 |
| MLX folder, no MTP | 89.8 / 89.8 | 90.0 / 90.5 | 89.3 / 88.8 | 87.1 / 81.6 |
| MLX folder, MTP | 95.7 / 96.0 | 94.3 / 95.3 | 100.1 / 100.3 | 95.2 / 90.7 |

Prefill (tok/s, new / 0.2.5):

| | p512 | p4k |
|---|---|---|
| GGUF, no MTP | 754.0 / 756.3 | 785.7 / 781.7 |
| GGUF, MTP | 684.5 / 666.2 | 713.8 / 694.3 |
| MLX folder, no MTP | 810.2 / 810.2 | 920.0 / 915.6 |
| MLX folder, MTP | 752.2 / 732.7 | 848.0 / 811.7 |

- Generation after p4k is faster because the indexer now picks its blocks with `qsa_rank_sg` (`ABYSS_QSA_SG`). Prefill with MTP is faster because the MTP layer's cache rows skip `wq` and `iq_proj`. The other differences are around 1%, within noise.
- MLX code with MTP alone came out 1% slower on 0.2.6. Measured again, two of each alternating: 94.3 / 94.3 and 94.0 / 94.4 tok/s, with the same GPU time per iteration (17.22–17.24 / 17.24–17.31 ms) and the same wake delay (0.13 ms). We take it as noise.
- These are M3 Max numbers. Everyday use (Chrome open) was not measured for this version.

## Known limits

- **Context up to 8192 tokens.** Longer contexts have not been checked (`ABYSS_CTX_UNCHECKED=1` runs them, without any promise).
- **No reuse of the conversation so far.** Every request reads the whole prompt again, so each turn of a long chat pays its prefill again.
- **Other Macs are untested.** Only M3 Max 64 GB on macOS 27.0.
- **Generation can pause for about 0.4 to 0.6 s.** With the default (`ABYSS_PLE=host`) a clean measurement saw none; with `ABYSS_PLE=gpu` 1 to 3 per 1000 tokens. It is a delay between the GPU finishing its work and macOS reporting it done, and Abyss cannot avoid it (measurements and how to see it with `ABYSS_TIME_TRACE`: [LOG.ja.md](LOG.ja.md#abyss_time_trace生成中の停止を調べる), Japanese).
- **Apps that use the GPU, such as Chrome, make these pauses more frequent while they are open** (in our measurements, 3 to 14 times per 1000 tokens; generation was up to about 30% slower in one measurement and barely slower in another, depending on the pages open). If speed matters, close those apps.
- The output's md5 does not match the CUDA build's or llama.cpp's (the sums are added in another order). Quality was checked against llama.cpp with the same criteria.

## Reporting a problem

Open an issue at https://github.com/zephel01/Abyss/issues with:

- the Mac model (e.g. MacBook Pro 14-inch, 2023)
- the chip (e.g. M3 Max, and the GPU core count)
- memory
- the macOS version
- the command you ran (with server.py, the config file too; you may hide your paths)
- the startup line (`abyss-metal: system: ...`) and the error lines (`ERR ...` and the lines just before it)
