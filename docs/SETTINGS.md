# Config files

[日本語](SETTINGS.ja.md)

Everything about Abyss's config files is on this page, written for someone using Abyss for the first time:
1. which files there are and where they are
2. where to change what you want to change
3. what to do after a change so that it takes effect

## Contents

- [Setup and config](#setup-and-config)
- [What to change where](#what-to-change-where)
- [Where the files are](#where-the-files-are)
- [Finding the config in use](#finding-the-config-in-use)
- [Changing a config](#changing-a-config)
- [A config file (example)](#a-config-file-example)
- [Every key](#every-key)
- [Keys Abyss writes itself](#keys-abyss-writes-itself)
- [Other files](#other-files)

## Setup and config

| | Setup | Config |
| --- | --- | --- |
| When | once at the start (again when you add a model) | afterwards, whenever you need to |
| What | checks the PC, builds the engine, downloads the model, makes the pack, **writes the config file and the start script** | open the config file it wrote, change it, restart the server |
| Where | [MANUAL: Setup in one command](MANUAL.md#setup-in-one-command) | this page |

The last thing setup writes is the "config file" this page is about. Running setup again keeps an existing config file
as it is (it writes it again only with `--rewrite-config`).

## What to change where

"The config file" here is `abyss-<name>.json` in the Abyss folder.

| To change | Where |
| --- | --- |
| the context length | the number after `"--max-context"` in the config's `"args"`. Changing it on the dashboard saves it there too |
| how random the answers are (temperature, ...) | the config's `"sampling"` |
| the default thinking depth | the config's `"reasoning_effort"` |
| the port | the config's `"port"` **and** `"--port"` in the start script `run-abyss-<name>.sh`, both |
| connecting from other PCs | `"host": "0.0.0.0"` and `"api_key": "<secret>"` in the config (always both) |
| which GPU | the config's `"gpu"` (AMD: `"gpu_pci"` too) |
| uncensoring | the config's `"uncensor"` ([UNCENSOR](UNCENSOR.md)) |
| fine engine tuning (how RAM is used, ...) | the config's `"env"` (the variables: [MANUAL: Settings](MANUAL.md#settings)) |
| the model name the API reports | the config's `"model_name"` |

Every change needs a **server restart** ([Changing a config](#changing-a-config)).

## Where the files are

With the clone in `~/llm/apps/Abyss`. Setup makes `Abyss-data` and `Abyss-tools` beside it.

```
~/llm/apps/
├── Abyss/                                  the program (updated with git)
│   ├── abyss-dsv4-q2_k_xl.json             * a config file (written by setup-deepseek.sh)
│   ├── run-abyss-dsv4-q2_k_xl.sh             its start script
│   ├── abyss-dsv4-q2_k_xl.log                the engine's log
│   ├── abyss-dsv4-q2_k_xl.shared-settings.json   the Chat page's shared settings (if any)
│   ├── maya-<model>.json                   * a config file (GLM-5.3-Flash, written by ./abyss.sh)
│   ├── run-maya-<model>.sh                   its start script
│   └── build/abyss                        the engine (AMD: build-hip/abyss)
├── Abyss-data/models/...                   the model files and packs (tens to hundreds of GB)
└── Abyss-tools/
    ├── abyss.sh                            start | stop | restart | status | log | models
    └── logs/
        ├── server-dsv4-q2_k_xl.log         the server's log (abyss.sh log shows it)
        └── last-model                      the model started last
```

Setup picks the `<name>`:

| Setup | Config file | Start script | Default port |
| --- | --- | --- | --- |
| `./setup-deepseek.sh` (DeepSeek V4 / V4.1 and every other `--model`, GLM-5.3-Flash's own GGUFs too) | `abyss-<name>.json`; the name defaults to `<model>-<quant>` (e.g. `abyss-dsv4-q2_k_xl.json`, `abyss-raon-q4_k_m.json`, `abyss-glm-32g96g.json`), `--name` changes it | `run-abyss-<name>.sh` | 8082 |
| `./abyss.sh` (GLM-5.3-Flash) | `maya-<model>.json`; on AMD `maya-<model>-hip.json` | `run-maya-<model>.sh` (Windows: `.bat`) | 8080 |
| by hand ([MANUAL: Configure and start](MANUAL.md#configure-and-start)) | any name, in the Abyss folder | none (`serve/server.py --config <file>`) | your choice |

With several models installed, each has its own config file and start script.

## Finding the config in use

A start script and its config share the name: `run-abyss-X.sh` uses `abyss-X.json`.

```sh
../Abyss-tools/abyss.sh models
```

prints, for example:

```
* dsv4-q2_k_xl           ポート 8082
> dsv41-iq2xxs           ポート 8082
(* 起動中  > 最後に start したモデル。start / restart でモデル名を省くとこれを使う)
```

`*` is the running model, `>` the one started last. Here `dsv4-q2_k_xl` runs, so its config is
`~/llm/apps/Abyss/abyss-dsv4-q2_k_xl.json`.

To be sure, look in the start script: the file after `--config` is its config.

```sh
grep -o -- '--config" "[^"]*' ~/llm/apps/Abyss/run-abyss-dsv4-q2_k_xl.sh
```

## Changing a config

1. **Make a backup**: `cp abyss-dsv4-q2_k_xl.json abyss-dsv4-q2_k_xl.json.bak`
2. **Open it in a text editor and change it.** It is JSON:
   - strings in `"` (numbers and `true` / `false` without)
   - a `,` between entries, none after the last one
   - in `"args"`, an option and its value are separate strings (`"--max-context", "65536"`)
3. **Restart the server**: `../Abyss-tools/abyss.sh restart` (GLM: stop it, then `./run-maya-<model>.sh`)
4. **Check the log**: `../Abyss-tools/abyss.sh log` shows the server's log (`Abyss-tools/logs/server-<name>.log`);
   a JSON mistake or the reason a start failed is there. The engine's detailed log is the file in the config's
   `"log"` (`Abyss/abyss-<name>.log`).

If it stops working, put the backup from step 1 back.

## A config file (example)

As `./setup-deepseek.sh` writes it (an AMD GPU, the DSpark drafter on):

```json
{
 "exe": "/home/you/llm/apps/Abyss/build-hip/abyss",
 "args": ["--glm-pack", "/home/you/llm/apps/Abyss-data/models/unsloth/DeepSeek-V4-Flash-0731-GGUF/UD-Q2_K_XL/pack",
          "--max-context", "65536", "--prefill", "auto"],
 "cwd": "/home/you/llm/apps/Abyss",
 "tokenizer": "/home/you/llm/apps/Abyss-data/models/unsloth/DeepSeek-V4-Flash-0731-GGUF/UD-Q2_K_XL/pack/tokenizer",
 "model_name": "deepseek-v4-flash",
 "gpu": [0],
 "sampling": {"temperature": 1.0, "top_p": 0.95},
 "port": 8082,
 "log": "/home/you/llm/apps/Abyss/abyss-dsv4-q2_k_xl.log",
 "backend": "hip",
 "lib_dirs": ["/opt/rocm/lib"],
 "gpu_pci": ["0000:c7:00.0"],
 "env": {"STRATA_GLM_PREFILL_SUB": "1024", "STRATA_DS4_DSPARK": "/home/you/llm/apps/Abyss-data/models/bleysg/..."}
}
```

## Every key

**The usual ones**

| Key | Meaning | Example |
| --- | --- | --- |
| `exe` | the engine | `".../Abyss/build/abyss"` (AMD: `build-hip/abyss`) |
| `args` | the engine's options: `--glm-pack` the pack folder, `--max-context` the context in tokens, `--prefill auto` how much of a prompt is read at once | the example above |
| `cwd` | the folder the engine runs in | the Abyss folder |
| `tokenizer` | the pack's `tokenizer` folder (it holds the chat template) | `".../pack/tokenizer"` |
| `model_name` | the model name the API reports | `"deepseek-v4-flash"` |
| `port` | the server's port; keep the start script's `--port` the same | `8082` |
| `log` | where the engine writes its log | `".../abyss-<name>.log"` |
| `sampling` | defaults for requests that leave them out: `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `repetition_penalty`, `frequency_penalty`, `penalty_last_n`, `seed`. A request's own value wins | `{"temperature": 1.0, "top_p": 0.95}` |
| `reasoning_effort` | the default thinking depth (`none`, `low`, `high`, `max`) | `"high"` |
| `thinking_budget` | the most tokens a thinking block may take (default 32768; 0 = no cap) | `16384` |
| `env` | fine engine settings (environment variables); the list is in [MANUAL: Settings](MANUAL.md#settings). The example fixes the RAM tier for a 123 GB box (66; 60 on a 94 GB box; unset = sized from the free RAM) | `{"STRATA_GLM_RAM_GB": "66"}` |
| `uncensor` | an uncensoring file ([UNCENSOR](UNCENSOR.md)) | `".../dsv4.abl"` |
| `parallel` | Inkling 2 Mini: how many requests are decoded together (`"auto"`: as many as leave every expert in VRAM, at most 8; default 1 = one at a time). Each gets its own KV cache, allocated at start ([MANUAL: Several requests at once](MANUAL.md#several-requests-at-once-parallel-inkling-2-mini-beta)); other models ignore it | `4` |

**GPUs**

| Key | Meaning | Example |
| --- | --- | --- |
| `gpu` | the GPU number(s); several split the layers (the first is the main card). An entry may also be the card's UUID or a unique start of it (`nvidia-smi -L` prints it; AMD: `rocm-smi --showuniqueid`; `build/abyss --list-gpus` lists every card with its number, UUID and PCI address): a number moves when a card is attached or removed (a USB4 card at a lower PCI bus comes first), the UUID does not. Setup writes numbers | `[0]`, `[0, 1]`, `["GPU-88044da7"]` |
| `layer_split` | with several GPUs, the first layer of each later GPU's share; default `"auto"` | `"18"`, `"16,32"` |
| `backend` | `"hip"` for AMD; left out for NVIDIA | `"hip"` |
| `gpu_pci` | AMD: the GPUs' PCI addresses, so the same cards are used when a reboot renumbers them (setup writes it) | `["0000:c7:00.0"]` |
| `lib_dirs` | AMD: where the ROCm libraries are (setup writes it) | `["/opt/rocm/lib"]` |

**Access and security**

| Key | Meaning | Example |
| --- | --- | --- |
| `host` | the address the server listens on; default `127.0.0.1` (this PC only), `0.0.0.0` lets other PCs in | `"0.0.0.0"` |
| `api_key` | the key `/v1/*` requires (`Authorization: Bearer ...` or `x-api-key`), several separated by commas. Always set it when `host` is open | `"my-secret"` |
| `allow_shutdown` | `false`: `POST /api/shutdown` (stopping the server and engine from another program, e.g. when the engine runs away) is refused. Default on: allowed with the `api_key`, or from this PC when there is no key. Over Tailscale, set an `api_key` ([MANUAL](MANUAL.md#using-it)) | `false` |
| `fit_max_tokens` | `true`: a `max_tokens` beyond the context left is shortened instead of refused with a 400. Left out: the Anthropic API (`/v1/messages`) shortens it (its `max_tokens` is a required ceiling: Claude Code sends its model's maximum, 128K, whatever the context) and the OpenAI API refuses; `false`: both refuse | `true` |
| `mcp_servers` | MCP servers the Chat page can use (Claude Desktop's format). A server does not inherit the server's secrets (variables named like `*TOKEN*`, `*KEY*`, `*SECRET*`, `*PASSWORD*`, `*AUTH*`, and proxy URLs with a password): give what it needs in its `"env"`, or `"inherit_secrets": true` | `{"name": {...}}` |
| `installer` | what setup chose (the model and quant, for the Monitor's label); setup writes it, nothing reads it to decide | `{"quant": "UD-IQ2_XXS"}` |

**Images (GLM-5.3-Flash by setup; DeepSeek V4.1 by hand, see below)**: `vision` holds the image encoder's settings (`exe`, `mmproj`, `model`, `gpu`,
`resident`, `lazy`, `threads`, `max_tokens`, `no_flash_attn`, `prep`). `./abyss.sh` writes it; it is normally left alone.

Unknown keys are ignored. A bad value in `sampling`, though, stops the server from starting (so a typo cannot quietly
change how it answers).

## Keys Abyss writes itself

These change part of the config file; the other keys stay as they are.

| Action | What changes |
| --- | --- |
| changing the context length on the dashboard | `--max-context` in `"args"` |
| running setup again | `"lib_dirs"` (AMD, after a ROCm switch); with `--dspark` / `--no-dspark`, `STRATA_DS4_DSPARK` in `"env"` |
| `./setup-deepseek.sh --rewrite-config` | **everything** except the server settings (`"port"`, `"host"`, `"api_key"`, `"allow_shutdown"`, `"reasoning_effort"`, `"thinking_budget"`, `"fit_max_tokens"`, `"mcp"`, `"mcp_servers"`): your other changes are lost; `--port` given with it sets a new port |
| `./abyss.sh --gpu-tune` | the faster kernel choices, into `"env"` |
| `./abyss.sh --calibrate` (GLM) | `STRATA_GLM_PCIE_SHARE`, `STRATA_GLM_CPU_LANE` in `"env"` |

## Other files

| File | What it holds | Edit it? |
| --- | --- | --- |
| `Abyss/<config name>.shared-settings.json` | the defaults chosen on the Chat page that other apps get too (`POST /settings`: temperature, the uncensoring switch, ...) | change them on the page; deleting the file restores the defaults |
| `Abyss/.abyss-gpu-tune-<GPU number>.json`, `Abyss/abyss-gpu-tune.txt` | `--gpu-tune`'s measurements and the report for an issue | no |
| `~/.config/project-maya/calibration.json` | `--calibrate`'s results (per PC, model, context, and the GPU's PCIe link and driver: a card moved to another slot or a driver update leaves the old result unused, with one line saying so) | no |
| `Abyss-tools/logs/last-model` | the model `abyss.sh start` started last | no |
| `Abyss-tools/abyss.sh`, `common.sh` | the start / stop tools; setup brings them up to date (the old ones kept as `.bak`) | no |

### Per-position log probabilities

Set `STRATA_GLM_LOGPOS` to a new output path to enable the engine command `LOGPOS <comma-separated-token-ids>`. It writes the target and top-k log probabilities for each next-token position as tab-separated rows and resets the model state. `STRATA_GLM_LOGPOS_TOPK` sets the number of top tokens (default 64). `STRATA_GLM_LOGPOS_PREFILL=1` uses the prompt path on a single-device DeepSeek V4.1 with prefill enabled; the default is the token path. The paths can differ numerically. Each tab-separated row contains position, target ID, target log probability, top ID, top log probability, hit (0 or 1), then top-k `ID:log_probability` fields. Multiple requests append to the same file and restart positions at zero; wait for `LPDONE` before sending `QUIT`.

### Images on DeepSeek V4.1

From v1.3.277 every DeepSeek V4.1 key of `./setup-deepseek.sh` (`v41`, `v41-gsq`, `v41-coder`, `v41-1214`, `v41-1214-gsq`, `v41-1214-ista-gsq`, `v41-1214-ud`, `v41-1214-abl`, `v41-1214-huihui`, `v41-1214-gsq-unc`, `v41-1214-gsq-hh`, `v41-1214-atomic`, `v41-1214-maya`, `v41-1214-e312`) asks whether to set up images (default yes; `--no-vision` skips it). Setup downloads unsloth's `mmproj-BF16.gguf` of the checkpoint (0.97 GB, pinned to a commit with its size and SHA-256: 1017's for `v41`, `v41-gsq` and `v41-coder`, 1214's for the 1214 keys - the 1214 vision tower is retrained, so the two files are not interchangeable), kept once under `<data>/models/unsloth/<repo>/`, builds `strata-vision` once (llama.cpp's image library with `tools/vision/dsv41v_patch.py`: the `deepseek41v` projector, which the pinned llama.cpp predates; 10-20 minutes) and writes `vision`: `exe` the encoder, `mmproj` the file, `model` = `<pack>/vision-vocab.gguf` (the model's tokenizer under an architecture the pinned llama.cpp knows: it does not know `deepseek41`), `"gpu": true` and `"no_flash_attn": true` (fp16 attention moved a few rows of a page of text to cosine 0.63 against llama.cpp's own encoder on 1017's tower; 0.9995 in full precision). The encoder starts when a picture arrives, in GPU memory the engine lends it from its expert cache (RTX 5090: 6.5 GB at 1,024 image tokens, the most a picture takes), and ends after the request's pictures. A picture becomes up to 1,024 rows in reading order (start, each row of the grid and a newline, end).

Abyss also carries a native DeepSeek-V4.1 encoder (`abyss-vision`, `"prep": "dsv41"`, built with the engine for HIP as well as CUDA; see `src/vision/dsv41_vision.cu`). Configure it by hand: add `--vision` to `args` and set `vision` to the `abyss-vision` executable, the mmproj GGUF, a vocabulary GGUF (`vision-vocab.gguf`, made from the model's tokenizer with `tools/abyss_setup.py`'s `vision_vocab_gguf`), `"prep": "dsv41"`, `"gpu": true` and `"max_tokens": 1024`. Its tower weights stay in host RAM and it borrows about 476 MiB of GPU memory per picture (1024-token cap), releasing it after each encode. On AMD/HIP (`"backend": "hip"`), `lazy` is the default for this native encoder: the encoder process starts with the first new picture of a request, encodes the request's pictures and stops before the prompt runs; cached pictures do not start it. Set `"lazy": false` or `"resident": true` to keep a resident encoder. Other encoders keep the on-demand default on AMD/HIP (the engine lends them GPU memory); set `"lazy": true` to opt one in. On NVIDIA a lazy encoder finds only what the engine left free (often under 476 MiB: "out of memory"), so keep the default there: the engine lends the memory. The engine keeps its full expert pool with lazy encoding, and text-only requests are unchanged.

`STRATA_GLM_VL_BIAS` names the file with the router bias for image positions (`exp_probs_b_vl`, layers x experts, little-endian F32, no header). Without it Abyss reads `exp_probs_b_vl.f32` next to the pack, which `tools/iq_pack.py` writes when the GGUF has `exp_probs_b_vl.bias` - every V4.1 GGUF setup takes has it (zephel01's, unsloth's, AtomicChat's, orcarouter's, peasantsmith's: the same values in all of them, 1017 and 1214). If neither exists the model still starts, a request with an image is refused, and setup leaves images off. At image positions the router uses this bias and the Engram adds nothing; text positions are unchanged. NVIDIA, one GPU; HIP builds have no images.

### Images on Gemma 4 26B-A4B

From v1.3.278 `./setup-deepseek.sh --model gemma4` asks whether to set up images (default yes; `--no-vision` skips it): it downloads unsloth's `mmproj-BF16.gguf` (1.19 GB, pinned to the commit of the GGUFs, size and SHA-256 checked) to `<data>/models/unsloth/gemma-4-26B-A4B-it-GGUF/`, builds `strata-vision` once (llama.cpp's image library; the pinned llama.cpp has the `gemma4v` projector, and `tools/vision/gemma4v_patch.py` sets its activation, its resize and its default size as llama.cpp later did; 10-20 minutes) and writes `vision`: `exe` the encoder, `mmproj` the file, `model` the model's own GGUF (the encoder reads only its vocabulary), `"gpu": true` and `"max_tokens": 280`. A picture becomes 70 to 280 rows, as with the HF processor's default (a row for every 48 x 48 pixels after the resize); set `"max_tokens"` to 560 or 1120 for more detail on large pictures (slower: every row is a prompt token, read at the prompt's speed). The encoder starts when a picture arrives, in GPU memory the engine lends it from its expert cache (RTX 5090: 2.2 GB at 280 rows, 2.8 GB at 1,120), and ends after the request's pictures. In the prompt a picture is `<|image>`, its rows, `<image|>`; in the sliding-window layers an image's rows also read the later rows of the same image, as the model was trained (the engine reads an image's rows together). Text-only requests are unchanged. NVIDIA, one GPU; HIP builds have no images.

### Images on NemoChonk-Nano

From v1.3.279 `./setup-deepseek.sh --model nemochonk-nano-ud` (and every other NemoChonk-Nano key) asks whether to set up images (default yes; `--no-vision` skips it): it downloads unsloth's `mmproj-BF16.gguf` (3.38 GB, pinned to the commit of the GGUFs, size and SHA-256 checked) to `<data>/models/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/`, builds `strata-vision` once (llama.cpp's image library; the pinned llama.cpp has the `pixtral` projector, and `tools/vision/nemochonkv_patch.py` adds the model's preprocessing as llama.cpp later wrote it; 10-20 minutes) and writes `vision`: `exe` the encoder, `mmproj` the file, `model` the pack's `vision-vocab.gguf` (the model's tokenizer under an architecture the pinned llama.cpp knows: the encoder reads only the vocabulary), `"gpu": true` and `"max_tokens": 2116`. A picture becomes a row for every 28 x 28 pixels plus one row a grid row: a 640 x 488 picture is 431 rows, a 550 x 368 one 293. Small pictures are not scaled up; a picture whose longer edge is above 1,540 pixels is scaled down to it, and one above 2,116 image tokens (46 x 46, llama.cpp's default cap) down to that (1920 x 1464: 2,119 rows). `"max_tokens": 3025` is the model's own limit (1540 x 1540); a lower number makes large pictures smaller. Every row is a prompt token, read at the prompt's speed. The encoder starts when a picture arrives, in GPU memory the engine lends it from its expert pool (RTX 5090: 4.9 GB measured at 2,116 image tokens, 5.8 GB lent; the experts of that part of the pool are served from the RAM tier meanwhile), and ends after the request's pictures (2-3 s a request with new pictures on an RTX 5090; a picture sent again is not encoded again). In the prompt a picture is one `[IMG]` a row, then `[IMG_END]`; the rows are read like text, in order. Text-only requests are unchanged. Every NemoChonk-Nano key uses this one file: the image tower is the base model's and the text quantizers do not touch it (ggml-org's and lmstudio-community's repos carry mmproj files of their own, which setup does not use; AtomicChat's carry none). With AtomicChat's files, images need Mistral's chat template, which setup puts in the pack. NVIDIA, one GPU; HIP builds have no images.

### Images on Hy4-flash

From v1.3.277 `./setup-deepseek.sh --model hy4` asks whether to set up images (default yes; `--no-vision` skips it): it downloads AngelSlim's `mmproj-Hy4-flash-bf16.gguf` (1.04 GB, pinned, size and SHA-256 checked; the same tower as peasantsmith's Maya mmproj files, at full precision), builds `strata-vision` once (with `tools/vision/hy4v_patch.py`) and writes `vision` with `model` = `<pack>/vision-vocab.gguf` (the tokenizer under qwen2vl, so the encoder lays the picture out as a grid) and `"gpu": true`. The rows go on the M-RoPE grid with a newline column, the chat template's own image markers around them. The encoder starts when a picture arrives, in GPU memory the engine lends it (RTX 5090: 2.5 GB at 4,096 image tokens). NVIDIA, one GPU.

### Images on Muse-Glimmer-1.5-30B

From v1.3.279 `./setup-deepseek.sh --model muse-glimmer` asks whether to set up images (default yes; `--no-vision` skips it): it downloads unsloth's `mmproj-Muse-Glimmer-1.5-30B-BF16.gguf` (3.85 GB, pinned to the commit of the GGUFs, size and SHA-256 checked) to `<data>/models/unsloth/Muse-Glimmer-1.5-30B-GGUF/`, builds `strata-vision` once (llama.cpp's image library; the pinned llama.cpp has the `muse-glimmer` vision tower, and `tools/vision/musev_patch.py` lets it read this file: the projector name `muse-glimmer-1.5`, the patch embedding's two kernels, and the position grid's resampling and the default size as llama.cpp later set them; 10-20 minutes) and writes `vision`: `exe` the encoder, `mmproj` the file, `model` the pack's `vision-vocab.gguf` (the model's vocabulary under an architecture the pinned llama.cpp reads) and `"max_tokens": 1024`. A picture becomes one row per 28 x 28 pixels, up to 1,024 rows (a larger picture is scaled down; a 640 x 488 page is 374 rows). `"max_tokens"` up to 4096 reads a large picture in more detail - slower, since a row is a prompt token, and the encoder then needs 5.9 GB of GPU memory instead of 4.1. Muse-Glimmer is a dense model: it has no expert cache to lend the encoder, so setup chooses where the encoder runs. On a GPU that holds the file, the encoder and the 64K context together (a 32 GB card with UD-Q4_K_XL: 4.6 GB for the encoder beside the model's 19.9 GB) it stays loaded there (`"gpu": true, "resident": true`; a picture encodes in 0.05-0.3 s). Otherwise it runs on the CPU (`"gpu": false`): a new picture takes 4-6 s at 250-370 rows and 17 s at 972 rows on a 16-core CPU, once - its rows are cached - and the text runs as fast as without images. That is setup's choice on a 24 GB card and for Q8_0 on a 32 GB card: with the encoder resident there the engine keeps part of the FFN in RAM (measured on an RTX 5090: UD-Q4_K_XL held to 24 GB 61 tok/s instead of 95, Q8_0 41 instead of 56). Edit `gpu` / `resident` in the config to choose otherwise. The DFlash-2 drafter (`STRATA_MUSE_DFLASH`, 3.1 GB) fits beside UD-Q4_K_XL and the resident encoder on a 32 GB card (27.9 GB in use, the same answers); with Q8_0 on 32 GB it is dropped, as without images. In the prompt a picture is `<|image_start|>`, its rows, `<|image_end|>`; the model reads the rows as it reads text (causally, on the text's own positions). NVIDIA, one GPU. From v1.3.284 the other Muse-Glimmer keys take images the same way: `muse-glimmer-meta` with Meta's own `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` (1.66 GB, Q4_1 / Q8_0 matrices; the resident encoder holds 2.5 GiB instead of 4.6), `muse-glimmer-unc` and `-chips` with unsloth's file above (the mmproj in AtomicChat's repo is the same file). From v1.3.285 `muse-glimmer-abl` takes orcarouter's own `mmproj-Muse-Glimmer-1.5-30B-abliterated-Q8_0.gguf` (2.06 GB: unsloth's tensors with the matrices in Q8_0; the resident encoder holds 2.9 GiB instead of 4.6; the repo's BF16 file is unsloth's byte for byte).

### Images on Qwen3.8-27B

`./setup-deepseek.sh --model qwen38-27b` asks whether to set up images (default yes; `--no-vision` skips it): it downloads unsloth's `mmproj-F16.gguf` (0.93 GB, size and SHA-256 checked), builds `strata-vision` once (llama.cpp's image library, 10-20 minutes) and writes the `vision` entry: `exe` the encoder, `mmproj` the projector file, `model` the model's GGUF (the encoder reads only its vocabulary). The dense model has no expert cache to lend the encoder, so on a GPU with ~1.5 GB to spare beside the model and its context the entry says `"gpu": true, "resident": true` (the encoder stays on the GPU, ~1 GB); otherwise `"gpu": false` (it runs on the CPU, slower). Images go in as OpenAI `image_url` items or Anthropic `image` blocks; the engine places each picture's rows on its 2-D grid (M-RoPE: the rotary positions follow the GGUF's `qwen35.rope.dimension_sections`), and the text after it continues from there. Text-only requests are unchanged. From v1.3.277 two derivatives take their repos' own BF16 mmproj the same way (the same tensors as unsloth's Qwen3.8-27B mmproj): `qwen38-27b-cyber`, and `bonsai27b`, whose vocabulary the encoder reads from a copy of the GGUF's header (`<file>-vocab.gguf` beside it: llama.cpp does not know the PTQ1_0 / Q2_0 types). HIP builds have no images.

### Images on the Qwen3.5 / 3.8 MoE models

From v1.3.277 `./setup-deepseek.sh --model qwen38` (Qwen3.8-Flash-Next), `--model qwen35` (Qwen3.5-122B-A10B), `--model ornith35`, `--model cyber-tiel-35b` and `--model sensenova-loop-9b` (dense and looped, the same encoder layout at width 4096) ask whether to set up images, as the Qwen4 keys do (default yes; `--no-vision` skips it). Setup downloads the model's `qwen3vl_merger` mmproj, pinned to a commit with its size and SHA-256 (unsloth's `mmproj-BF16.gguf` for Qwen3.8-Flash-Next, 0.91 GB, and for Qwen3.5-122B-A10B, 0.91 GB; ornith-ai's `mmproj-Ornith-1.5-35B-BF16.gguf` and peculiar-ragdoll's `mmproj-BF16.gguf`, 0.90 GB each; sensenova's `mmproj-SenseNova-Loop-9B-F16.gguf`, 0.92 GB, for SenseNova-Loop-9B: guideboardlabs' repo has none), kept once in the repo's folder, and writes `vision` with `exe` = `abyss-vision`, `"gpu": true` and `"prep": "qwen3vl_merger"` (the server resizes the picture as Qwen's processor does: sides multiples of 32, 65,536 pixels at least). The encoder starts when a picture arrives, in GPU memory the engine lends it from its expert cache (RTX 5090: ~2.9 GB at 4096 image tokens), and ends after the request's pictures (SenseNova-Loop-9B is dense, has no expert cache to lend, and encodes on the CPU). NVIDIA, one GPU; the prebuilt engine does not carry `abyss-vision` yet.

### Images on Ling-3.2-air

`./setup-deepseek.sh --model ling32air` asks whether to set up images (default yes; `--no-vision` skips it): it downloads
bartowski's `mmproj-Ling-3.2-air-f16.gguf` (0.87 GB) and writes `vision` with `exe` = `abyss-vision`, Abyss's own encoder
for this model (`src/vision/abyss_vision.cu`, compiled with the engine: no llama.cpp build), `"gpu": true` and
`"prep": "ling3vl"` (the server resizes the picture as the model's processor does - both sides multiples of 32, at most
`max_tokens` image tokens, 4096 by default - and hands the encoder its pixels). The encoder starts when a picture arrives,
in GPU memory the engine lends it from its expert cache (RTX 5090: 2.91 GB measured at 4096 image tokens), and ends after
the request's pictures. Pictures come as OpenAI `image_url` items and Anthropic `image` blocks, also inside a
`tool_result`. The rows take Ling's own positions (HF's `get_rope_index`: the grid centred on the picture's position,
the text after it one position later). Text-only requests are unchanged (the same tokens as before). NVIDIA only for now;
the prebuilt engine does not carry `abyss-vision` yet, so images need the compiled engine.
