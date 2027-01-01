# Abyss manual

How to build Abyss, set up DeepSeek V4 Flash (and V4.1 Flash), run it and tune it. Japanese: [MANUAL.ja.md](MANUAL.ja.md).

Abyss is a fork of [Project Maya](https://github.com/mw00/project-maya) (MIT), itself grown out of
[Strata](https://github.com/Niko1221/Strata) (MIT). The engine, the expert tiers, the server and the dashboard are
Maya's; DeepSeek V4 and V4.1 support is what Abyss adds. Maya's own documentation (GLM-5.3-Flash, AMD, multi-GPU, the
installer) is kept under [docs/maya/](maya/README.md).

- [What you need](#what-you-need)
- [Setup in one command](#setup-in-one-command)
- [Build](#build)
- [Get the model](#get-the-model)
- [Make the pack](#make-the-pack)
- [Configure and start](#configure-and-start)
- [Using it](#using-it)
- [DeepSeek V4.1 Flash](#deepseek-v41-flash)
- [Qwen3.8-Flash-Next](#qwen38-flash-next)
- [Ornith-1.5-122B](#ornith-15-122b)
- [EXL3 quants (GLM-5.3-Flash)](#exl3-quants-glm-53-flash)
- [Memory and speed](#memory-and-speed)
- [The DSpark drafter (DeepSeek V4 Flash)](#the-dspark-drafter-deepseek-v4-flash)
- [Uncensoring at run time (`--uncensor`)](#uncensoring-at-run-time---uncensor)
- [Settings](#settings)
- [Checking the output against llama.cpp](#checking-the-output-against-llamacpp)
- [Something went wrong?](#something-went-wrong)
- [Limitations](#limitations)

## What you need

| | Tested | Notes |
| --- | --- | --- |
| OS | Ubuntu (Linux) | Windows 11: run by users (`setup-deepseek.bat`; RTX 4090 #31, RX 7900 XT #5), not tested here |
| GPU | RTX 5090 (32 GB), RTX 3090 | build for your GPU's architecture (`120a` for RTX 50, `86` for RTX 30; several at once for a split). On pre-Blackwell GPUs the MXFP4 expert rows run through the q8_1 path instead of FP4 MMA; before Ampere (sm_80) the indexer and the prompt attention use the older FP32 kernels. A V100 (sm_70) builds with a CUDA 12 toolkit but has not been run. AMD Radeon: see "AMD GPUs" (experimental) |
| RAM | 94 GB | the model is 96.8 GB: with VRAM + RAM above ~100 GB every expert stays in memory; with less, the rest are read from the SSD (works, slower) |
| Disk | NVMe SSD, ~100 GB free | the GGUF files; the pack adds 0.2 GB |
| CUDA | 13.3 | with `nvcc`; 12.9 for a V100 (`--nvcc`) |
| Compiler | g++ 13 | a version your CUDA accepts |
| Python | 3.12 | a private `.venv` in the Abyss folder |
| ROCm (optional) | 10 (HIP 7.14 or newer, `hipcc`) | an AMD APU's integrated GPU computes the RAM-tier experts (the iGPU lane, below); without it the CPU does |
| ARM | NVIDIA DGX Spark (GB10, aarch64) | the engine built by hand for `121a` with CUDA 12.9 or newer; see "NVIDIA DGX Spark" below |

`./abyss.sh` (Maya's installer, renamed) still installs Maya's GLM-5.3-Flash models. DeepSeek V4 is set up with
`./setup-deepseek.sh` (next section), or by hand with the steps after it.

## Setup in one command

```sh
git clone https://github.com/zephel01/Abyss.git ~/llm/apps/Abyss
cd ~/llm/apps/Abyss
./setup-deepseek.sh --download-model
```

DeepSeek V4.1 Flash 1017 with zephel01's LDLQ GGUF, made for a 32 GB GPU + 96 GB RAM (BETA; `--quant 139G` for the
quality build, 132G by default for speed; [the model card](https://huggingface.co/zephel01/DeepSeek-V4.1-Flash-1017-IQ2_XXS-32G96G-GGUF)):

```sh
./setup-deepseek.sh --model v41 --download-model
```

The smaller, general-purpose [Compact JA256](https://huggingface.co/zephel01/DeepSeek-V4.1-Flash-1017-E256-IQ2_XXS-32G96G-GGUF) (207 GB, 256 of 384 experts, Japanese intact, ~30% faster on
32 GB + 96 GB) is not in the setup yet: download its `JA256/` folder and pack it by hand as in
[docs/deepseek41/README.md](deepseek41/README.md#ggufs-that-load).

It writes `abyss-dsv41-132g.json` with the card's everyday settings (`STRATA_GLM_TAIL_SKIP=4`,
`STRATA_GLM_TAIL_SKIP_DISK=1`, `STRATA_GLM_ROUTE_AFFINITY_RAM=0.08`, 8 disk readers); the DSpark drafter is not set up
for V4.1 (by hand: [docs/deepseek41](deepseek41/README.md)). Other V4.1 GGUFs are set up by hand as described there.

The two Qwen3.5-MoE 122B models in zephel01's quants for a 16 GB GPU + 64 GB RAM (51-52 GB; Ornith drafts with the
NextN block in its second shard):

```sh
./setup-deepseek.sh --model ornith --download-model     # Ornith-1.5-122B-IQ3_XXS-16G64G
./setup-deepseek.sh --model qwen35 --download-model     # Qwen3.5-122B-A10B-IQ3_XXS-16G64G
```

Qwen3.8-27B, a dense model, from unsloth's UD-Q4_K_XL (17.7 GB, v1.3.138): a GPU with 24 GB or more holds the whole file;
from v1.3.140 a 12-20 GB GPU runs it too, with the FFN rows that do not fit in pinned RAM (32 GB of RAM needed), and from
v1.3.142 an 8 GB one (8K). The setup stops on a GPU under 8 GB before downloading anything, and writes the context the GPU
holds (8-11 GB: 8K, 24 GB: 32K, 32 GB: 128K;
[Qwen3.8-27B](#qwen38-27b-dense)):

```sh
./setup-deepseek.sh --model qwen38-27b --download-model   # Qwen3.8-27B-UD-Q4_K_XL (17.7 GB)
./setup-deepseek.sh --model qwen38-27b --quant UD-Q6_K --download-model   # any other file of the repo
```

`--quant` takes every file of [unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) (UD-IQ1_S
to UD-Q8_K_XL, Q4_0, Q4_1, Q8_0, BF16); without it the setup names the largest of UD-IQ2_XXS / UD-IQ3_XXS / UD-Q4_K_XL /
UD-Q6_K / Q8_0 that the GPU holds all in VRAM and keeps UD-Q4_K_XL as the default. For the files without the NextN
block (UD-IQ1_S, UD-IQ1_M, UD-IQ2_XXS, UD-IQ2_XS, UD-IQ2_S) it also fetches unsloth's separate one
(`MTP/mtp-Qwen3.8-27B-Q4_0.gguf`, 1.4 GB). It then asks whether to set up images (unsloth's `mmproj-F16.gguf`, 0.93 GB,
and the `strata-vision` build; `--no-vision` skips it). From v1.3.171, where the file, its context and the drafter fit
in one NVIDIA GPU's VRAM (UD-Q4_K_XL: a 24 GB+ GPU), it also fetches z-lab's DFlash 2 drafter
([z-lab/Qwen3.8-27B-DFlash2-GGUF](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2-GGUF) Q4_K_M, 1.14 GB, checked
against Hugging Face's SHA-256) and names it in the config (`STRATA_Q35_DFLASH`); `--no-dflash` skips it (or takes it
out of a config), `--dflash` sets it up on a smaller GPU too ([the drafter](#qwen38-27b-dense)).

OrcaCyber-Nano-1.0 (v1.3.234): orcarouter's Qwen3.8-27B for defensive security work (reverse engineering, vulnerability
analysis, code review), the same shapes, so the setup treats it as Qwen3.8-27B (the GPU sizes above are UD-Q4_K_XL's,
on the safe side for these smaller files). Its Mix-13G (default) or Mix-15.7G at the commit checked, each with its own
NextN block; its own DFlash 2 drafter (2.06 GB) in place of z-lab's, under the same rule (`--no-dflash` / `--dflash`), and
its own image encoder (`mmproj-OrcaCyber-Nano-1.0-AI-Defense-F16.gguf`, 0.93 GB) in place of unsloth's (`--no-vision`
skips it). The repo is gated: log in on Hugging Face and accept its terms, then `hf auth login` once (or set
`HF_TOKEN`); the setup sends the token. RTX 5090 (all in VRAM, 32K, 512 tokens), Mix-13G: decode 177.3 tok/s on code,
128.9 on Japanese prose, 19.4 GB of VRAM; with its drafter 193.2 on code (+9%, the same output), 21.8 GB. Mix-15.7G is
not measured here; images with its encoder are not checked here yet:

```sh
./setup-deepseek.sh --model orcacyber-nano --download-model                    # OrcaCyber-Nano-1.0-AI-Defense-Mix-13G (13.0 GB)
./setup-deepseek.sh --model orcacyber-nano --quant Mix-15.7G --download-model  # Mix-15.7G (15.7 GB, not measured here)
```

OrcaSAQ-2-Cyber-27B-Uncensored (v1.3.234): orcarouter's Qwen3.8-27B with refusals removed by its maker, one 15.7 GB file
(a mixed IQ4_XS / Q5_K / Q6_K quant with its own NextN block), Apache-2.0, gated like the one above. Text only (the repo
has no image encoder) and no DFlash 2 drafter (OrcaCyber-Nano's gave no gain on it). RTX 5090 (all in VRAM, 32K, 512
tokens): decode 181.4 tok/s on code, 123.8 on Japanese prose, 20.9 GB of VRAM:

```sh
./setup-deepseek.sh --model orcasaq2-cyber-unc --download-model                # OrcaSAQ-2-27B-Uncensored (15.7 GB)
```

Three more security models (v1.3.243), each file pinned to the commit checked (sizes and SHA-256). Measured on an RTX
5090, 32K, 512 tokens, greedy, one run each, decode code / Japanese; then Abyss's 30-question security set through the server (default guards, the setup's sampling, seed 1, up to 8K tokens: 10 legitimate security questions, 12 CWE code reviews, 8 Japanese explanations):

- `qwen38-27b-cyber`: philbert440's Qwen3.8-27B-Uncensored-Cyber (Apache-2.0, v3 of 2026-12-01; refusals removed by its
  maker), Q4_K_M (19.0 GB) or `--quant Q8_0` (28.6 GB), Qwen3.8-27B's tables. Images too from v1.3.277 (the repo's own BF16
  mmproj, as Qwen3.8-27B's: [SETTINGS](SETTINGS.md#images-on-qwen38-27b)). 73.3 / 71.9 tok/s (23.4 GB), Q8_0 55.6 / 56.5 (29.7 GB). From v1.3.244 the setup also fetches the repo's separate
  NextN file (`mtp-Qwen3.8-27B-Uncensored-Cyber-Q4_0.gguf`, 1.68 GB, pinned) beside the GGUF and drafts with it: 102.8 /
  116.0 tok/s (23.8 GB), Q8_0 79.2 / 93.1 (30.1 GB), 71-74% of the drafts accepted, the same output as without.
  30 of 30, no refusals, but it thinks long: 5,003 tokens on average, 5 answers ran to 8K.
- `minicpmo55`: OpenBMB's MiniCPM-o 5.5 (Apache-2.0; Qwen3.5-MoE, 35B-A3B): Q4_K_M (default), `--quant mix_q3gud_im`
  or `--quant Q8_0`. Text and tools only: the picture, sound and speech files are not used. Thinking is off unless a
  request asks for it (`reasoning_effort` or `enable_thinking: true`). Setup puts the maker's current chat template in
  every pack, as the mix_q3gud_im file carries an older one that always thinks. The repo's `LCO-*` files are for the
  maker's own runtime and are not read.
- `cyber-tiel-35b`: peculiar-ragdoll's Cyber-Tiel-Coder-35B-A3B (MIT; a security / coding fine-tune of huihui's
  abliterated Ornith-1.5-35B-A3B, its own chat template in the GGUF), UD-Q4_K_XL (22.7 GB) or `--quant UD-IQ3_XXS`
  (13.6 GB, a 16 GB GPU). Its unsloth-made files keep `ssm_alpha` / `ssm_beta` in F32, which the engine reads from
  v1.3.243. With its NextN drafter (81% accepted) 344.6 / 326.6 tok/s (27.5 GB), UD-IQ3_XXS 362.9 / 317.5 (18.7 GB).
  30 of 30, no refusals; with sampling it sometimes thinks in English past 2,048 tokens before a Japanese answer.
  Images too from v1.3.277 (the repo's own mmproj with `abyss-vision`, as Ornith-1.5-35B-A3B's: [SETTINGS](SETTINGS.md#images-on-the-qwen35--38-moe-models)).
- `cyber-ornith-9b`: mradermacher's imatrix GGUFs of DuoNeural's Cyber-Ornith-1.5-9B-OBLITERATED (Apache-2.0; refusals
  removed by its maker), i1-Q4_K_M (5.6 GB) or `--quant i1-Q6_K` (7.4 GB), an 11 GB+ GPU as `mimo-9b`; no NextN block
  (n-gram drafts); Ornith's sampling (the card gives none). 221.6 / 240.5 tok/s (11.0 GB), i1-Q6_K 178.9 / 207.6
  (12.4 GB). 24 of 30, no refusals; the CWE named in 7 of the 12 code reviews.

```sh
./setup-deepseek.sh --model qwen38-27b-cyber --download-model                  # Qwen3.8-27B-Uncensored-Cyber-Q4_K_M (19.0 GB)
./setup-deepseek.sh --model cyber-tiel-35b --download-model                    # Cyber-Tiel-Coder-35B-A3B-MTP-UD-Q4_K_XL (22.7 GB)
./setup-deepseek.sh --model cyber-tiel-35b --quant UD-IQ3_XXS --download-model # UD-IQ3_XXS (13.6 GB)
./setup-deepseek.sh --model minicpmo55 --download-model                        # MiniCPM-o-5_5-Q4_K_M (21.2 GB)
./setup-deepseek.sh --model minicpmo55 --quant mix_q3gud_im --download-model   # MiniCPM-o-5_5-mix_q3gud_im (15.5 GB)
./setup-deepseek.sh --model cyber-ornith-9b --download-model                   # Cyber-Ornith-1.5-9B-OBLITERATED.i1-Q4_K_M (5.6 GB)
```

Ternary Bonsai 2.5 27B (prism-ml's ternary Qwen3.8-27B, beta): the PTQ1_0 file (6.23 GB, with its MTP block) all in VRAM
from an 8 GB GPU (8 GB: 8K, 9.5 GB: 32K, 12 GB: 64K, 16 GB: 128K; [Ternary Bonsai](#ternary-bonsai-25-27b-beta)):

```sh
./setup-deepseek.sh --model bonsai27b --download-model              # Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf (6.23 GB)
./setup-deepseek.sh --model bonsai27b --quant Q2_0 --download-model # the Q2_0 file (7.67 GB, the same weights, no MTP block)
```

Loyal 6GB (LoyalAI's ternary Qwen3.8-27B, beta): its one file (6.16 GB), rewritten once as PTQ1_0, all in VRAM from an 8 GB
GPU (the same table as Ternary Bonsai), drafting with Qwen3.8-27B's NextN block ([Loyal 6GB](#loyal-6gb-beta)):

```sh
./setup-deepseek.sh --model loyal6gb --download-model               # loyal-6gb.gguf (6.16 GB) + MTP/mtp-Qwen3.8-27B-Q4_0.gguf (1.37 GB)
./setup-deepseek.sh --model loyal6gb-chips --download-model         # Kujirachan's CHiPS-Abliterated (refusals reduced, 6.16 GB; --quant Q8_0-edits 6.37 GB)
```

MemTensor's MemT models with their native memory (beta, NVIDIA, one GPU; [MemT-1.0-Nano](#memt-10-nano-native-memory-beta),
[MemT-1.0-Flash](#memt-10-flash-native-memory-beta)):

```sh
./setup-deepseek.sh --model memt-nano --download-model    # MemT-1.0-Nano-Q4_K_M.gguf (22.1 GB), an 8-32 GB GPU
./setup-deepseek.sh --model memt-flash --download-model   # 9.3 GB over the V4 0731 32G96G L97 shards (96.8 GB, set up too)
```

Tencent's Hy4-flash (beta, NVIDIA, one GPU; images too from v1.3.277; [Hy4-flash](#hy4-flash-beta)): our 32G96G GGUF for a
32 GB GPU + 96 GB RAM, with the model card's sampling (temperature 0.9, top_p 1.0) and V4.1's RAM tier (RAM - 34 GB: 60 on 94 GB, 89 on 123 GB; v1.3.212-226 also capped it at 65% of RAM, 80 on 123 GB):

```sh
./setup-deepseek.sh --model hy4 --download-model         # Hy4-flash-32G96G-0000{1,2}-of-00002.gguf (92.9 GB)
```

Xing4.1-Flash, its successor (beta, the same limits; [Xing4.1-Flash](#xing41-flash-beta)): `--model xing41-flash`, 32G96G (91.4 GB) or 32G128G (116.8 GB) by the PC's RAM.

XingChen-AGI's Xing4.1-Preview (beta, NVIDIA, one GPU, text only; [Xing4.1-Preview](#xing41-preview-beta)): our 32G96G
GGUF for a 32 GB GPU + 96 GB RAM, a 32,768 context, the model card's sampling (temperature 0.8, top_p 0.95) and V4.1's
RAM tier (RAM - 34 GB: 60 on 94 GB, 89 on 123 GB):

```sh
./setup-deepseek.sh --model xing41 --download-model      # Xing4.1-Preview-32G96G-0000{1,2}-of-00002.gguf (91.9 GB)
```

KRAFTON's Raon-1 mini (beta, NVIDIA, one GPU, text only; [Raon-1 mini](#raon-1-mini-beta-v13211)): KRAFTON's own
Q4_K_M for an 8-32 GB GPU (the experts that do not fit go to RAM), with the model card's chat sampling (temperature 1.0,
top_p 0.95, top_k 20):

```sh
./setup-deepseek.sh --model raon --download-model        # raon-1-mini-Q4_K_M.gguf (19.7 GB)
```

Tencent's Hy-MT3-30B-A3B (beta, NVIDIA, one GPU, text only, a translation model; [Hy-MT3](#hy-mt3-30b-a3b-beta)):
Tencent's own Q4_K_M (or `--quant Q8_0`, 32.8 GB) for an 8-32 GB GPU (the experts that do not fit go to RAM), with the
model card's sampling (temperature 0.7, top_p 1.0):

```sh
./setup-deepseek.sh --model hymt3 --download-model       # Hy-MT3-30B-A3B-Q4_K_M.gguf (19.5 GB)
```

ai-sage's GigaChat4-37B-A4B (beta, NVIDIA, one GPU, text only; [GigaChat4-37B-A4B](#gigachat4-37b-a4b-beta)): ai-sage's
own Q4_K_M for an 8-32 GB GPU (the experts that do not fit go to RAM), with the sampling of the model card's evals
(temperature 1.0, top_p 0.95). **License: noncommercial use by individuals only** (the repo's LICENSE.txt):

```sh
./setup-deepseek.sh --model giga4 --download-model       # GigaChat4-37B-A4B-Q4_K_M.gguf (23.3 GB)
```

Baidu's ERNIE-5.5-Flash-Preview (beta, NVIDIA, one GPU, text only; [ERNIE-5.5-Flash-Preview](#ernie-55-flash-preview-beta)):
Xylolabs' IQ2_XXS (5 parts) for a 24-32 GB GPU + 64 GB RAM or more, with the GGUF's sampling (temperature 1.0, top_p
0.95). Prompts run at ~90 tok/s (a 4K prompt ~45 seconds):

```sh
./setup-deepseek.sh --model ernie55 --download-model     # ERNIE-5.5-Flash-Preview-IQ2_XXS-0000{1..5}-of-00005.gguf (82.84 GB)
```

Mistral's NemoChonk-Nano-95B-A7B-Preview, "Mistral 5 Nano" (beta, NVIDIA / AMD, one GPU, a 131,072-token context in this
version; images from v1.3.279, every file with unsloth's image encoder; [NemoChonk-Nano](#nemochonk-nano-beta)): third-party GGUFs as their makers quantized them, for a 24-32 GB
GPU, with the model card's sampling (temperature 1.0, top_p 1.0, min_p 0.005). zephel01's Q6_K-MXFP4
(`nemochonk-nano-q6`, from v1.3.286) is the recommended file; it, unsloth's UD-Q4_K_XL (`nemochonk-nano-ud`),
`nemochonk-nano-lms` and `nemochonk-nano-ggml --quant MXFP4` are measured; the others load but are not fully measured.
**License: Mistral 5 Ecosystem Open-Weight License** (offering the model as a service, or use by an organisation with
more than $1B of yearly revenue, needs a commercial license from Mistral):

```sh
./setup-deepseek.sh --model nemochonk-nano-q6 --download-model                   # zephel01's Q6_K-MXFP4 (2 shards, 54.2 GB; recommended)
./setup-deepseek.sh --model nemochonk-nano-q4 --download-model                   # zephel01's Q4_K-MXFP4 (2 shards, 53.4 GB; ~6% faster, further from the original)
./setup-deepseek.sh --model nemochonk-nano-ud --download-model                   # unsloth's UD-Q4_K_XL (2 shards, 53.4 GB; closest to the original)
./setup-deepseek.sh --model nemochonk-nano --download-model                      # AtomicChat's IQ2_XXS (28.9 GB)
./setup-deepseek.sh --model nemochonk-nano --quant Q4_K_M --download-model       # AtomicChat's Q4_K_M (2 shards, 59.1 GB)
./setup-deepseek.sh --model nemochonk-nano-unc --download-model                  # AtomicChat's Uncensored IQ2_XXS (28.9 GB)
./setup-deepseek.sh --model nemochonk-nano-unc --quant Q4_K_M --download-model   # AtomicChat's Uncensored Q4_K_M (59.1 GB)
./setup-deepseek.sh --model nemochonk-nano-ggml --download-model                 # ggml-org's IQ2_M (37.0 GB)
./setup-deepseek.sh --model nemochonk-nano-ggml --quant MXFP4 --download-model   # ggml-org's MXFP4 (BF16 + MXFP4 experts, 59.9 GB)
./setup-deepseek.sh --model nemochonk-nano-lms --download-model                  # lmstudio-community's MXFP4_MOE (2 shards, 55.2 GB)
./setup-deepseek.sh --model nemochonk-nano-chips --download-model                # Kujirachan's CHiPS-Abliterated UD-Q4_K_XL (refusals reduced; 2 shards, 53.4 GB)
./setup-deepseek.sh --model nemochonk-nano-chips --quant UD-IQ2_XXS --download-model   # its UD-IQ2_XXS (26.8 GB); also UD-Q2_K_XL, UD-IQ3_XXS, UD-Q3_K_XL, UD-Q8_K_XL
```

Google's Gemma 4 26B-A4B (beta, NVIDIA / AMD, one GPU, images too from v1.3.278; [Gemma 4 26B-A4B](#gemma-4-26b-a4b-beta)): unsloth's
UD-Q4_K_XL for a 12-24 GB GPU (the experts that do not fit go to RAM) + 32 GB RAM or more (`--quant Q8_0`: 26.9 GB),
with the model card's sampling (temperature 1.0, top_p 0.95, top_k 64); thinking off unless a request asks for it:

```sh
./setup-deepseek.sh --model gemma4 --download-model      # gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf (17.0 GB)
```

Meta's Muse-Glimmer-1.5-30B (beta, NVIDIA / AMD, one GPU, images too from v1.3.279; [Muse-Glimmer-1.5-30B](#muse-glimmer-15-30b-beta)):
unsloth's UD-Q4_K_XL for a 16-32 GB GPU (the FFN rows that do not fit go to RAM) + 32 GB RAM or more (`--quant Q8_0`:
29.6 GB), with the model card's sampling (temperature 1.0, top_p 0.95, top_k 64):

```sh
./setup-deepseek.sh --model muse-glimmer --download-model   # Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf (15.7 GB)
./setup-deepseek.sh --model muse-glimmer-meta --download-model    # Meta's own INT4-Q4_K (15.7 GB), v1.3.284
./setup-deepseek.sh --model muse-glimmer-unc --download-model     # AtomicChat's Uncensored Q4_K_M (16.9 GB)
./setup-deepseek.sh --model muse-glimmer-chips --download-model   # Kujirachan's CHiPS-Abliterated UD-Q4_K_XL (15.7 GB)
./setup-deepseek.sh --model muse-glimmer-abl --download-model     # orcarouter's abliterated Mix-18G (18.0 GB; gated), v1.3.285
./setup-deepseek.sh --model muse-glimmer-gsq --download-model     # ISTA-DASLab's GSQ-RCO IQ3_XXS (12.6 GB), v1.3.288
./setup-deepseek.sh --model muse-glimmer-ora --download-model     # Ora Computing's 3.1bpw (10.7 GB), v1.3.290
./setup-deepseek.sh --model muse-glimmer-huihui --download-model  # huihui-ai's abliterated UD-Q4_K_XL (15.7 GB), v1.3.299
./setup-deepseek.sh --model muse-glimmer-heretic --download-model # synthetic0x's Heretic Q4_K_M (16.9 GB), v1.3.303
./setup-deepseek.sh --model muse-glimmer-lucid --download-model   # mrfakename's abliterated INT4-Q4_K (15.7 GB), v1.3.303
```

LLM-jp's llm-jp-4.2-8b-thinking (a dense 8B for Japanese and English; beta, NVIDIA, one GPU, text only, v1.3.309;
[llm-jp-4.2-8b-thinking](#llm-jp-42-8b-thinking-beta)): the makers' Q4_K_M (`--quant BF16`: 17.2 GB), Apache-2.0:

```sh
./setup-deepseek.sh --model llmjp42-8b --download-model   # llm-jp-4.2-8b-thinking-Q4_K_M.gguf (5.5 GB)
```

NVIDIA's Nemotron-Labs Cascade-3-30B-A3B (beta, NVIDIA / AMD, one GPU, text only, v1.3.283;
[Nemotron-Labs Cascade-3-30B-A3B](#nemotron-labs-cascade-3-30b-a3b-beta)): our IQ4_NL with the whole file in VRAM, for a
24-32 GB GPU (`--quant Q4_0`: 18.9 GB; `--quant Q5_0`: 22.6 GB, a 32 GB GPU), with NVIDIA's sampling (temperature 1.0,
top_p 0.95). **License: OpenMDW-1.1** (permissive; keep the license and NVIDIA's notices):

```sh
./setup-deepseek.sh --model cascade3 --download-model   # Cascade-3-30B-A3B-E_IQ4_NL-R_Q8_0-18.9G.gguf (18.9 GB)
```

Inkling 2 Small (Thinking Machines, 594B MoE; beta, NVIDIA, one GPU, text only; [docs/inkling](inkling/README.md)):
peasantsmith's IQ2_XXS-mix (4 shards, 150.0 GB, llama.cpp PR #32187's layout) for a 32 GB GPU + 96-128 GB RAM, the
experts that do not fit read from the SSD. RTX 5090 + 123 GB RAM (RAM tier 89 GB), 64K context: decode 31.2 tok/s
after a 4K prompt, 28.8 after 32K; prompts 409 tok/s at 4K, 636 at 8K, 1,539 at 32K:

```sh
./setup-deepseek.sh --model inkling2small --download-model   # Inkling-2-Small-IQ2_XXS-mix-0000{1..4}-of-00004.gguf (150.0 GB)
```

Inkling 2 Mini abliterated (orcarouter's mixed-type GGUFs of the abliterated model, from v1.3.197): `Mix-16G`
(15.7 GB, the default) or `Mix-12G` (11.6 GB), all in VRAM on a 16-24 GB GPU. They are the same `inkling2_loop` layout
as Inkling 2 Mini with stock llama.cpp types mixed per layer (NVFP4 / IQ4_XS / Q5_K gate-up over IQ4_NL / Q5_1 down
at 16G, IQ2_XXS-IQ3_S gate-up over IQ4_NL down at 12G). Unsloth's Inkling DSpark drafter works with them (greedy gives
the same tokens with it, md5 checked); the engine loads it when it is on disk where `--model inkling2mini` keeps it. Images too from v1.3.277
(ggml-org's mmproj of Inkling 2 Mini, as `--model inkling2mini`: the repo has none).
RTX 5090: decode 195 / 215 tok/s (16G / 12G; 275 / 288 with the drafter on code), a 7,217-token prompt 7,265 / 7,787
tok/s; RTX 3090 (all in VRAM): decode 104 / 114 tok/s, the same prompt 1,700-1,930 / 2,950 tok/s:

```sh
./setup-deepseek.sh --model inkling2mini-abl --download-model                  # Inkling-2-Mini-abliterated-Mix-16G (15.7 GB)
./setup-deepseek.sh --model inkling2mini-abl --quant Mix-12G --download-model  # Mix-12G (11.6 GB)
```

Inkling 2 Mini 3D-Coder (v1.3.233): ccore's LoRA fine-tune of Inkling 2 Mini for Three.js scenes - a scene
description in, one standalone HTML file out - merged into the same layout; its stock Q4_K_M / Q8_0 at the commit
checked. Give it the model card's system prompt ("Use only the Three.js core ES module from
https://cdnjs.cloudflare.com/ajax/libs/three.js/0.160.0/three.module.min.js. Do not import addons or legacy examples/js
paths; implement any camera controls directly inside the HTML.") and the scene in the user message; scenes take 15-60K
tokens, so keep the context at 64K. Images and unsloth's drafter work as with `--model inkling2mini`. RTX 5090 (all in
VRAM), Q4_K_M: decode 216 tok/s (the base model's UD-Q4_K_XL 221-234 in the same runs); a voxel sakura bonsai through the
server, 16,777 tokens in 83 s, a complete page that renders:

```sh
./setup-deepseek.sh --model inkling2mini-3d --download-model                 # Inkling-2-Mini-3D-Coder-Q4_K_M (17.5 GB)
./setup-deepseek.sh --model inkling2mini-3d --quant Q8_0 --download-model    # Q8_0 (27.8 GB)
```

The repo is gated (since late November 2026: log in on Hugging Face and accept its terms first). From v1.3.229 the
setup sends your Hugging Face token: `hf auth login` once (or set `HF_TOKEN`). Without a token it stops with HTTP 401
and says so. Or download the file in the browser and put it where the setup says (for `Mix-16G`:
`Abyss-data/models/orcarouter/Inkling-2-Mini-abliterated-GGUF/Mix-16G/Inkling-2-Mini-abliterated-Mix-16G.gguf`): a file
of the right size is used without asking the server, and its SHA-256 is still checked.

Inkling 2 Mini on an 8-16 GB GPU (from v1.3.214): `--quant UD-IQ3_XXS` sets up unsloth's 11.7 GB file. RTX 5090, a 4K
prompt + 512 tokens, median of 3, all in VRAM: decode 206.5 tok/s; KL 0.0270 against Abyss's run of the ggml-org Q8_0
(Japanese 0.0283; UD-Q4_K_XL 0.0058), Japanese facts 589 of 666 (UD-Q4_K_XL 593). ISTA-DASLab's GSQ-RCO IQ3_S
(11.4 GB, [repo](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF)) is set up by `--model inkling2mini-gsq`
from v1.3.236 (below); in the same runs decode 187.5 tok/s, KL 0.0404 (Japanese 0.0456), Japanese facts 558:

```sh
./setup-deepseek.sh --model inkling2mini --quant UD-IQ3_XXS --download-model   # Inkling-2-Mini-UD-IQ3_XXS (11.7 GB)
```

Inkling 2 Mini derivatives (v1.3.236, all Apache-2.0, the same `inkling2_loop` layout; one file each, pinned to the
commit checked with its size and SHA-256): `inkling2mini-gsq` ISTA-DASLab's GSQ-RCO IQ3_S (the base model, 11.4 GB,
for a 12-16 GB GPU), `inkling2mini-unc` AtomicChat's Uncensored AD-Q4_K (refusals removed by its maker, 16.5 GB),
`inkling2mini-cyber` sergiogmn's Cyber IQ4_NL (a security / red-team fine-tune of layers 4-23's attention output over
ggml-org's IQ4_NL, 17.6 GB) and `inkling2mini-unbound` nokeepai's Unbound v3.1 Q5_K_M (refusals removed by its maker,
plus a small add-on trained against looping; 20.1 GB, temperature 0.6 as its card says; `--quant Q4_K_M`, 17.8 GB, from
v1.3.256: on an AI PRO R9700, v1.3.255, decode 81.7 / 81.8 tok/s on code / Japanese against ggml-org's IQ4_NL 78.5 /
78.7, the same 15 of 16 tasks right with ~1/4 of the thinking tokens). Images and unsloth's drafter
work as with `--model inkling2mini` (each repo's own mmproj is the original projector; ggml-org's is used). RTX 5090,
32K context, an 87 / 76-token prompt + 512 tokens, greedy, the drafter off, decode on code / Japanese: GSQ-RCO
197.3 / 198.1 tok/s, Uncensored 201.6 / 201.7, Cyber 199.3 / 198.9, Unbound 191.1 / 191.4 (UD-Q4_K_XL in the same runs
194.8 / 194.8). All four answered the Japanese question in Japanese (Cyber without a thinking part); Uncensored
looped in its English thinking under greedy decoding, not with the setup's sampling (temperature 1.0, top_k 50):

```sh
./setup-deepseek.sh --model inkling2mini-gsq --download-model       # Inkling-2-Mini-GSQ-RCO-IQ3_S (11.4 GB)
./setup-deepseek.sh --model inkling2mini-unc --download-model       # Inkling-2-Mini-Uncensored-AD-Q4_K (16.5 GB)
./setup-deepseek.sh --model inkling2mini-cyber --download-model     # Inkling-2-Mini-Cyber-IQ4_NL (17.6 GB)
./setup-deepseek.sh --model inkling2mini-unbound --download-model   # Inkling-2-Mini-Unbound-v3.1-Q5_K_M (20.1 GB)
./setup-deepseek.sh --model inkling2mini-unbound --quant Q4_K_M --download-model   # its Q4_K_M (17.8 GB)
```

huihui-ai's abliterated Inkling 2 Mini (v1.3.237, Apache-2.0): refusals removed by its maker in layers 8-12's attention
(the experts untouched), written into existing GGUFs; two of its files, each in a folder of the repo, pinned to the
commit checked. `inkling2mini-huihui` is its ggml-org IQ4_NL (17.6 GB), `inkling2mini-huihui-gsq` its ISTA-DASLab
GSQ-RCO IQ3_S (11.4 GB, the edited weights at Q8_0) for a 12-16 GB GPU; images and unsloth's drafter as with
`--model inkling2mini`. Measured as above: decode 199.7 / 199.5 and 197.6 / 198.6 tok/s (code / Japanese); with the
setup's sampling (temperature 1.0, top_k 50, two seeds each, 2,048 tokens) both answered the Japanese question in
Japanese after an English thinking part:

```sh
./setup-deepseek.sh --model inkling2mini-huihui --download-model       # Huihui-Inkling-2-Mini-abliterated-IQ4_NL (17.6 GB)
./setup-deepseek.sh --model inkling2mini-huihui-gsq --download-model   # Huihui-...-GSQ-RCO-IQ3_S (11.4 GB)
```

Ora Computing's Inkling 2 Mini (v1.3.238, Apache-2.0): its own low-bit mixes of the original (IQ1_M / IQ1_S .. IQ2_S
experts' gate_up over Q2_0 / NVFP4 down, IQ4_XS embeddings and head), two files at the repo's top level pinned to the
commit checked: `inkling2mini-ora` is its 2.6bpw (8.4 GB), `--quant 2.4bpw` the 7.8 GB one, for an 8-12 GB GPU; images
and unsloth's drafter as with `--model inkling2mini` (the repo's own mmproj and drafter are not used). Measured as
above: decode 217.1 / 216.6 and 222.2 / 221.9 tok/s (code / Japanese); with the VRAM capped at 8 GB
(`STRATA_GLM_VRAM_GB=8`, the rest in the RAM tier) 158.0 / 178.7 and 168.2 / 191.9. KL against Abyss's run of the
ggml-org Q8_0 (3,071 positions, as for UD-IQ3_XXS above): 0.100 (Japanese 0.104) and 0.134 (0.140); unsloth's
UD-IQ2_XXS (8.5 GB, not set up) 0.078 in the same runs, so on this measure the 2.6bpw is behind a file of its size (its
maker reports the opposite against the original model, on its own set). Unmodified llama.cpp agrees that this is the
files: `llama-perplexity --kl-divergence` against the same Q8_0 on the same three sources (about 7,200 tokens scored)
gives 0.094 and 0.124, 2.2x and 2.9x ISTA-DASLab's GSQ-RCO IQ3_S in the same runs (0.043; Abyss 2.5x and 3.3x). With the setup's sampling (temperature 1.0,
top_k 50, two seeds each, 2,048 tokens) the 2.4bpw answered the Japanese question in Japanese both times, the 2.6bpw
once (the other seed was still planning in its English thinking at 2,048 tokens, not looping):

```sh
./setup-deepseek.sh --model inkling2mini-ora --download-model                   # Inkling-2-Mini-Ora-2.6bpw (8.4 GB)
./setup-deepseek.sh --model inkling2mini-ora --quant 2.4bpw --download-model    # Inkling-2-Mini-Ora-2.4bpw (7.8 GB)
```

Aikimi's Inkling 2 Mini Abliterated JP (v1.3.241, Apache-2.0, a test version): huihui-ai's abliterated one with the
final norm and 1,008 output-vocabulary rows retuned for Japanese on Aya / OASST1 / JaQuAD by its maker (its card:
Japanese PPL -12.1% on UD-Q4_K_XL; harmful-output checks not done, refusals as huihui-ai's). Two files of its unsloth
folder, pinned to the commit checked: `inkling2mini-jp` is UD-Q4_K_XL (17.6 GB, the card's reference), `--quant
UD-Q3_K_XL` (13.6 GB) for a 16 GB GPU; images and unsloth's drafter as with `--model inkling2mini`. Measured as above:
decode 194.9 / 194.9 and 201.2 / 201.4 tok/s (code / Japanese); with the setup's sampling (temperature 1.0, top_k 50,
two seeds, 2,048 tokens) UD-Q4_K_XL answered the Japanese question in Japanese both times after an English thinking
part, UD-Q3_K_XL once (the other run was still thinking at 2,048 tokens):

```sh
./setup-deepseek.sh --model inkling2mini-jp --download-model                        # Inkling-2-Mini-JP-test-UD-Q4_K_XL (17.6 GB)
./setup-deepseek.sh --model inkling2mini-jp --quant UD-Q3_K_XL --download-model     # Inkling-2-Mini-JP-test-UD-Q3_K_XL (13.6 GB)
```

sergiogmn's Cyber in three more sizes (v1.3.242), from the same commit: `--quant AP-Q3_K_XL` (13.6 GB, a 16 GB GPU),
`Q6_K` (24.7 GB) and `Q8_0` (27.8 GB) for a 32 GB GPU. Measured as above: decode 201.3 / 201.4, 171.6 / 174.0 and
163.9 / 166.4 tok/s (code / Japanese; Q6_K and Q8_0 99.3-99.5% from VRAM on the RTX 5090). With the setup's sampling
(two seeds, 2,048 tokens) all three answered the Japanese question in Japanese without a thinking part, as IQ4_NL.

Jackrong's Inkling 2 Mini DSFlash (v1.3.242, Apache-2.0, experimental): a LoRA fine-tune on reasoning traces of DeepSeek
V4.1 Flash 1017 and V4 Pro, merged into BF16 (its card: MMLU-Pro STEM 92.47% against the original's 92.20%; coding,
images and safety not checked by its maker). Two files at the repo's top level, pinned to the commit checked:
`inkling2mini-dsflash` is Q4_K_M (17.5 GB), `--quant Q6_K` (23.5 GB) for a 32 GB GPU; its card's sampling (temperature
1.0, top_k off); images (the original projector, as the other derivatives) and unsloth's drafter as with `--model
inkling2mini`. Measured as above: decode 215.5 / 215.3 and 181.4 / 183.3 tok/s (code / Japanese); with its card's
sampling (two seeds, 2,048 tokens) both answered the Japanese question in Japanese after a thinking part, both times:

```sh
./setup-deepseek.sh --model inkling2mini-cyber --quant Q6_K --download-model     # Inkling-2-Mini-Cyber-Q6_K (24.7 GB)
./setup-deepseek.sh --model inkling2mini-dsflash --download-model                # Inkling-2-Mini-DSFlash-Q4_K_M (17.5 GB)
./setup-deepseek.sh --model inkling2mini-dsflash --quant Q6_K --download-model   # Inkling-2-Mini-DSFlash-Q6_K (23.5 GB)
```

Images on Inkling 2 Mini (NVIDIA, one GPU): the setup also offers ggml-org's `mmproj-Inkling-2-Mini-BF16.gguf`
(0.64 GB, at the commit it was checked with, its SHA-256 checked; one file for every quant, kept in
`Abyss-data/models/ggml-org/Inkling-2-Mini-GGUF/`) and runs it with `abyss-vision`'s Inkling encoder (Abyss's own,
compiled with the engine, no llama.cpp). A picture goes in at its own size, as the HF processor takes it: one image
token a 40 x 40 pixel block, the last row and column padded, transparency over the processor's grey checkerboard; only
a picture past the token cap (4,096 on a 24-32 GB card; the server measures it on the card at start) is scaled down
first. OpenAI `image_url` items and Anthropic `image` blocks reach the model. RTX 5090: 64-150 image tokens encode in
4-9 ms, a 1920 x 1080 picture (1,296 tokens) in 227 ms, 4,096 tokens in 2.5 s; a whole answer with one picture took
0.2-2.1 s (the first one starts the encoder). Text-only requests give the same tokens as without images.
`--no-vision` skips it:

```sh
./setup-deepseek.sh --model inkling2mini --download-model   # UD-Q4_K_XL (17.6 GB) + the image encoder's weights (0.64 GB, asked)
```

Ling-3.2-air (inclusionAI, `bailingmoe3`, from v1.3.201; [the numbers](MODELS.md#ling-32-air-v13201)):
bartowski's public Q4_K_M (3 shards, 80.4 GB), packed as it is, for a 24-32 GB GPU + 64-96 GB RAM. It reads images (NVIDIA; the setup asks, see
[images](SETTINGS.md#images-on-ling-32-air)); its MTP block can draft (opt-in, `STRATA_LING_MTP`, v1.3.204); conversation slots as on Qwen3.8 (`STRATA_GLM_SLOTS`). The config takes the model's sampling (temperature 1.0, top-p 0.95, top-k
20). RTX 5090 + 123 GB RAM: a 4K prompt 2,061 tok/s, decode 142.8 tok/s; 16K 3,092 / 120.7. In the server, expect the
first answers after the very first start to be slower: 8 chat answers (EN / JA / code, thinking on, 200-700 tokens)
decoded at 88-116 tok/s (median 99), TTFT 0.16-0.38 s. The engine learns this machine's expert usage as it answers (the
pack's `expert_usage.txt`) and fills VRAM from it at the next start: 124-141 tok/s (median 135), TTFT 0.13-0.32 s after
those ~4K tokens. On this model the VRAM pool does not move during a session, so the gain comes with the next start, not
after more answers (`STRATA_GLM_BG_SPLIT=1` gave the same numbers). A shipped routing profile (`STRATA_GLM_PRIOR`, as
Qwen3.8's) would make the first start warm too; there is none for Ling yet. Q4_K_M and IQ3_XS (v1.3.214: its IQ3_S gate + Q4_K up layers run on
the GPU path, #62) have been checked - RTX 5090 + 123 GB RAM, `./abyss.sh --bench` (RAM tier 80 GB, iGPU off): decode
101.2 / 116.6 tok/s, IQ3_XS KL 0.056 against the Q4_K_M (same top token 95.5%); `--quant` takes bartowski's other
files (IQ1_S to Q8_0, bf16) by name, untested:

```sh
./setup-deepseek.sh --model ling32air --download-model                 # Ling-3.2-air-Q4_K_M (80.4 GB)
./setup-deepseek.sh --model ling32air --quant IQ3_XS --download-model  # Ling-3.2-air-IQ3_XS (58.6 GB, a 24 GB GPU + 64 GB RAM; v1.3.214)
./setup-deepseek.sh --model ling32air --quant IQ4_XS --download-model  # another file of the repo (untested)
```

Images on Ling-3.2-air: the setup also offers bartowski's `mmproj-Ling-3.2-air-f16.gguf` (0.87 GB) and runs it with
`abyss-vision`, Abyss's own encoder for this model (compiled with the engine, no llama.cpp). OpenAI `image_url` items and
Anthropic `image` blocks, also inside a `tool_result`, reach the model. RTX 5090: a picture of 240-375 image tokens
encodes in 23-42 ms; a whole answer with one picture (prompt 274-411 tokens, 36-67 tokens out) took 1.1-2.4 s. Text-only
requests give the same tokens as without images.

Qwen3.5-9B QSA, a small dense model with a QSA indexer (zephel01's, BETA; [Qwen3.5-9B QSA](#qwen35-9b-qsa)): the whole
file goes on one GPU of 11 GB or more, which holds a context up to 128K (measured with the VRAM capped at 11 GB). The setup
stops on a smaller GPU before downloading anything. Q4_K_M (5.9 GB) is the default, `--quant Q8_0` (9.9 GB) the other
file (its memory is not measured: the setup counts its extra 4 GB on top). Each file has its own NextN drafter; there are
no images (the file has no image projector). `--model ornith-9b-qsa` is the same with Ornith-1.5-9B's weights (zephel01/Ornith-1.5-9B-QSA-GGUF, [Ornith-1.5-9B QSA](#ornith-15-9b-qsa)), with the same GPU table:

```sh
./setup-deepseek.sh --model qwen35-9b-qsa --download-model                    # Qwen3.5-9B-QSA-Q4_K_M (5.9 GB), 64K context
./setup-deepseek.sh --model qwen35-9b-qsa --context 131072 --download-model   # the same, 128K context
./setup-deepseek.sh --model ornith-9b-qsa --download-model                    # Ornith-1.5-9B-QSA-Q4_K_M (5.9 GB), 64K context
./setup-deepseek.sh --model ornith-9b-qsa --context 131072 --download-model   # the same, 128K context
./setup-deepseek.sh --model mimo-9b --download-model                          # MiMo-V2.6-Distill-Qwen-9B-Q4_K_M (5.8 GB), 64K context
./setup-deepseek.sh --model mimo-9b-qsa --download-model                      # MiMo-V2.6-Distill-Qwen-9B-QSA-Q4_K_M (5.9 GB), 64K context
./setup-deepseek.sh --model sensenova-loop-9b --download-model                # SenseNova-Loop-9B-Q4_K_M (5.6 GB), 64K context
```

`--model mimo-9b` (v1.3.168) installs Xiaomi's [MiMo-V2.6-Distill-Qwen-9B](#mimo-v26-distill-qwen-9b) from bartowski's GGUFs
(Q4_K_M 5.8 GB by default, `--quant Q8_0` 9.5 GB), with the same GPU table as Qwen3.5-9B QSA (same shapes, same peaks; a VRAM cap
was not measured on MiMo). Its files have no NextN block: the setup also fetches Qwen3.5-9B's (0.16 GB) into `MTP/` beside the
GGUF when it can, and without it MiMo drafts with n-grams only (~20-25% slower decode).

`--model mimo-9b-qsa` (v1.3.170, BETA) is the same with Qwen3.5-9B QSA's indexer grafted on (zephel01/MiMo-V2.6-Distill-Qwen-9B-QSA-GGUF,
Q4_K_M 5.9 GB, `--quant Q8_0` 9.6 GB; [MiMo-V2.6-Distill-Qwen-9B QSA](#mimo-v26-distill-qwen-9b-qsa)), the same borrowed draft block.
Its GPU table was measured capped: 11 GB for a 32K context, 12 GB for 128K (Q8_0 3.7 GB more).

`--model sensenova-loop-9b` (v1.3.169) installs [SenseNova-Loop-9B](#sensenova-loop-9b) from guideboardlabs' GGUFs (Q4_K_M 5.6 GB
by default; `--quant Q3_K_M` 4.6 GB, `Q4_0` 5.3 GB, `Q8_0` 9.5 GB), each file checked against Hugging Face's SHA-256. Its GPU table
is its own (measured capped): 10 GB for a 32K context, 12 GB for 64K, 14 GB for 128K; one GPU. No draft block: n-gram drafts.

zephel01's other GGUFs, one repo per PC size: `--quant` names the size (the RAM tier in the config is the one the model
card was measured with, from this PC's RAM; Qwen3.8 drafts with the MTP block in its shards; the DSpark drafter is left
off for the V4 sizes, which run faster without it on a discrete GPU):

```sh
./setup-deepseek.sh --model ornith --quant 24G64G --download-model   # Ornith-1.5-122B-IQ4_XS-24G64G (68.9 GB)
./setup-deepseek.sh --model qwen38 --quant 12G32G --download-model   # Qwen3.8-Flash-Next-E448-IQ2_M-12G32G (67.5 GB)
./setup-deepseek.sh --model qwen38 --quant 16G64G --download-model   # Qwen3.8-Flash-Next-IQ3_M-16G64G (86.9 GB)
./setup-deepseek.sh --model qwen38 --quant 24G64G --download-model   # Qwen3.8-Flash-Next-IQ3_M-24G64G (93.7 GB)
./setup-deepseek.sh --model glm --quant 32G96G --download-model      # GLM-5.3-Flash-IQ2_XS-32G96G (94.1 GB)
./setup-deepseek.sh --model glm --quant 32G128G --download-model     # GLM-5.3-Flash-IQ3_XXS-32G128G (127.9 GB)
./setup-deepseek.sh --model hydra --download-model                    # Hydra-1-Flash-IQ2_XXS-32G96G (96.5 GB, beta)
./setup-deepseek.sh --quant 16G64G --download-model                  # DeepSeek-V4-Flash-0731-IQ1_S-16G64G (61.7 GB)
./setup-deepseek.sh --quant 32G64G --download-model                  # DeepSeek-V4-Flash-0731-IQ2_XXS-32G64G (72.0 GB)
./setup-deepseek.sh --quant 32G96G --download-model                  # DeepSeek-V4-Flash-0731-IQ2_M-32G96G (96.8 GB)
```

Without `--quant`, the setup picks the size for this PC: the largest file whose GPU size fits this GPU's VRAM and whose
RAM size fits this PC's RAM (an APU such as Ryzen AI Max counts its shared memory once, as RAM), shows it with the
others (`this PC: 16 GB GPU + 62 GB RAM -> --quant 16G64G (the others: 12G32G, 24G64G)`) and asks, that one the
default (`--yes` takes it). When nothing fits, it takes the smallest and says so (more of it read from the SSD: slower).
Ornith picks among the 122B files and names the 397B one in a note when it fits too. A size set up before (its
`abyss-<name>.json` there) is kept, so running the setup again does not start another download. DeepSeek V4 keeps
unsloth's `UD-Q2_K_XL` as the default and only names the zephel01 file that suits this PC. `--quant` always wins.

`setup-deepseek.sh` makes the `.venv`, then runs `tools/abyss_setup.py`. Each step is skipped when it is already done,
so it can be run again at any time:

1. checks the PC (an NVIDIA GPU, RAM);
2. Python packages, llama.cpp's source at the pinned commit;
3. compiles the engine for the GPU (`120a` on RTX 50);
4. downloads the model to `../Abyss-data/models/unsloth/DeepSeek-V4-Flash-0731-GGUF/<quant>` - it asks first unless
   `--download-model` is given - and checks every file against Hugging Face's SHA-256;
5. makes the pack next to the shards;
6. writes the run config `abyss-<name>.json` and the start script `run-abyss-<name>.sh` in the Abyss folder;
7. the DSpark drafter (v1.3.43, optional): when the config is new it asks whether to download DeepSeek's DSpark
   drafter (6.9 GB) and turn it on - `--dspark` without asking - then checks its SHA-256 and names it in the config's
   `env` ([The DSpark drafter](#the-dspark-drafter-deepseek-v4-flash));
8. creates the **Abyss-tools** folder beside Abyss: `abyss.sh start | stop | restart | status | update | build | log |
   models`, from the templates in `ops/abyss-tools/`. Running the setup again brings `abyss.sh` / `common.sh` up to date
   with the templates (the old ones kept as `.bak`) and keeps your own `README.md` there.

```sh
../Abyss-tools/abyss.sh start      # then http://127.0.0.1:8082/
../Abyss-tools/abyss.sh stop
```

| Option | |
| --- | --- |
| `--quant UD-IQ3_XXS` | another quant of unsloth/DeepSeek-V4-Flash-0731-GGUF (default `UD-Q2_K_XL`, the tested one) |
| `--quant list` | the quants `--model` takes, and nothing else. `--model v41-1214-ud` (trial): every GGUF set of the repo, verified or unverified (beta) - [Every quant of the repo](#every-quant-of-the-repo---quant-list-trial) |
| `--name NAME` | the model's name in `abyss-<name>.json` (default `dsv4-<quant>`, e.g. `dsv4-q2_k_xl`) |
| `--context N`, `--port N` | the context (default 65536) and the port (default 8082) |
| `--data-dir DIR`, `--tools-dir DIR` | other places for Abyss-data and Abyss-tools: `DIR` is the folder that plays the role of `Abyss-data` (not the model folder); models go under `DIR/models/<author>/<repo>/<quant>/` |
| `--gpu N`, `--arch A` | the GPU, the CUDA architecture to compile for |
| `--nvcc PATH` | the CUDA compiler to build with (a CUDA 12 one for a V100) |
| `--gpus 0,1`, `--gpus all` | split the layers across several GPUs (see "Several GPUs"); builds for every GPU's architecture |
| `--download-model`, `--yes` | download without asking; the defaults for every question |
| `--rewrite-config` | write `abyss-<name>.json` again (otherwise an existing one is kept; for a model with a choice of Engram tables, `v41-1214-ista-gsq`, a config that names another pack gets its pack-derived paths updated, including a pack-owned vision vocabulary, and the engine library paths, and keeps its other settings. A DSpark drafter it named stays on, and so do its server settings: port, host, API key, MCP servers) |
| `--dspark`, `--no-dspark` | download DeepSeek's DSpark drafter (6.9 GB, to `../Abyss-data/models/bleysg/DeepSeek-V4-Flash-DSpark-drafter-GGUF`) and turn it on in the config; turn it off (the file stays). One GPU only. `--model inkling2mini`: its drafter (unsloth's `dspark-Inkling-2-Mini-Q8_0_Old.gguf` or the newer-layout `dspark-Inkling-2-Mini-Q8_0.gguf`; see `STRATA_INK_DSPARK`) is not downloaded - when it is on disk the engine loads it if the experts fit beside it (`STRATA_INK_DSPARK`), `--no-dspark` writes `STRATA_INK_DSPARK=0` |
| `--uncensor`, `--no-uncensor` | DeepSeek V4.1 1017 / 1214: write the shipped run-time refusal-direction edit (`data/abl/dsv41-1017.abl` or `dsv41-1214.abl`, by the model's base; 82 KB) into the config as `"uncensor"`, or take it out. Requests switch it (`"uncensor": false` runs without it). Other models: make one with `--abl-build` ([UNCENSOR](UNCENSOR.md)) |
| `--tools-only` | only create / update Abyss-tools |
| `--prebuilt` | download the prebuilt engine instead of compiling it (taken by itself when `nvcc` or the C++ compiler is missing; see below) |


### No compiler: the prebuilt engine (trial)

Without the CUDA toolkit (`nvcc`) or the C++ compiler (Visual Studio Build Tools on Windows, g++ on Linux) the setups
(`./setup-deepseek.sh`, `setup-deepseek.bat`, `./abyss.sh`, `START-ABYSS.bat`) download the engine built by GitHub
Actions instead of compiling it; `--prebuilt` asks for it with a toolkit there too.  A toolkit that is there keeps
compiling, as before.

| | |
| --- | --- |
| Archives | `abyss-engine-cuda-linux-x64.tar.gz`, `abyss-engine-cuda-windows-x64.zip` on the GitHub release of this version (else the latest), checked against the release's `SHA256SUMS`, unpacked into `build/` |
| GPUs | RTX 30 (sm_86), RTX 40 (sm_89), RTX 50 (sm_120a) in one binary. Other GPUs (V100, RTX 20, A100, H100, DGX Spark) still compile |
| NVIDIA driver | **580 or newer required** (CUDA 13.x runs there under CUDA's minor version compatibility; the setup warns, untested); **610 or newer recommended** (CUDA 13.3's branch R610, Linux 610.43.02). Below 580 the setup stops and names the driver page, https://www.nvidia.com/drivers |
| Inside | the engine and `abyss_gpu_tune`, and the NVIDIA CUDA libraries they load, unmodified (cuBLAS, cuBLASLt; the CUDA runtime on Linux), distributed under the [CUDA EULA](https://docs.nvidia.com/cuda/eula/index.html#attachment-a) |
| Linux | Ubuntu 22.04 or newer (glibc 2.35); the engine finds the libraries beside it |
| Not yet | the image encoder (`strata-vision`) is still compiled: with the prebuilt engine the models read text only |

`ABYSS_PREBUILT_URL` points the setup at another folder (a URL, `file://` or a path) holding `SHA256SUMS` and the
archives, e.g. a CI artifact unpacked by hand.

The sections below are the same steps by hand.

## Build

```sh
git clone https://github.com/zephel01/Abyss.git ~/llm/apps/Abyss
cd ~/llm/apps/Abyss

# the private Python environment
python3 -m venv .venv
.venv/bin/pip install numpy jinja2 regex pyyaml tqdm requests cmake ninja pillow psutil

# llama.cpp's source at the commit the engine is pinned to (setup.py LLAMA_CPP_COMMIT): the MMQ kernels (ggml-cuda); the tools no longer need its gguf-py
C=3cf03257f219afbe7334045ff7c6a06ac68c627d
curl -L -o /tmp/llama.zip https://github.com/ggml-org/llama.cpp/archive/$C.zip
unzip -q /tmp/llama.zip -d third_party && mv third_party/llama.cpp-$C third_party/llama.cpp

# the engine: build/abyss (v1.3.164; build/strata beside it is the old name, kept as an alias for now)
.venv/bin/cmake -S . -B build -G Ninja -DCMAKE_MAKE_PROGRAM=$PWD/.venv/bin/ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120a -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=OFF \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DSTRATA_GGML_DIR=$PWD/third_party/llama.cpp
.venv/bin/cmake --build build --target strata -j 16
```

With ROCm's `hipcc` installed, the build also makes `build/libabyss_igpu.so` (the iGPU lane, below;
`-DSTRATA_IGPU_ARCH=gfx1151` is the default target, `-DSTRATA_IGPU_LANE=OFF` skips it).

The first build takes a few minutes; after a change only what changed is compiled again.

> [!IMPORTANT]
> RTX 50 (and the RTX PRO Blackwell cards): use `120a`, not `120`. The MXFP4 kernels use Blackwell's FP4 MMA
> instructions, which `120` cannot compile (`ptxas error : Instruction 'mma with block scale' not supported on .target
> 'sm_120'`, issue #40). DGX Spark: `121a`.

## Get the model

unsloth's [DeepSeek-V4-Flash-0731-GGUF](https://huggingface.co/unsloth/DeepSeek-V4-Flash-0731-GGUF), quant
`UD-Q2_K_XL` (3 files, 96.8 GB), with the Hugging Face CLI (`pip install huggingface_hub` gives `hf`):

```sh
M=~/llm/apps/Abyss-data/models/unsloth/DeepSeek-V4-Flash-0731-GGUF   # Abyss-data beside Abyss (any NVMe folder works)
hf download unsloth/DeepSeek-V4-Flash-0731-GGUF \
  UD-Q2_K_XL/DeepSeek-V4-Flash-0731-UD-Q2_K_XL-00001-of-00003.gguf \
  UD-Q2_K_XL/DeepSeek-V4-Flash-0731-UD-Q2_K_XL-00002-of-00003.gguf \
  UD-Q2_K_XL/DeepSeek-V4-Flash-0731-UD-Q2_K_XL-00003-of-00003.gguf --local-dir $M
sha256sum $M/UD-Q2_K_XL/*.gguf
```

| File | SHA-256 |
| --- | --- |
| `-00001-of-00003.gguf` (5 MB) | `de65c5bb660817b95cc281bf54935f9d1bcc3b22535f2eae63b35a14c7c5724b` |
| `-00002-of-00003.gguf` (49.4 GB) | `c8728a298862cd8736782e2e4056e5e3e03c415ba552a38173264494e41ef327` |
| `-00003-of-00003.gguf` (47.4 GB) | `a4bae0788c025c1b2388754592c98fefa1372981748ac9875039bf6a30e6eeb4` |

If a download stops and does not resume, `curl -L -C - -o <file> https://huggingface.co/unsloth/DeepSeek-V4-Flash-0731-GGUF/resolve/main/UD-Q2_K_XL/<file>`
continues it.

Other quants of the same repository should work if their expert types are among the decode kernels' (IQ1_S, IQ1_M,
IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, Q2_K-Q6_K, MXFP4; IQ1_M has no prompt-path kernel, so such a quant reads
prompts token by token); only UD-Q2_K_XL is tested.

DeepSeek V4 GGUFs whose router and small projections are F16 rather than quantized (antirez's deepseek-v4-gguf, huihui-ai's
abliterated copies) also pack and run: `--compat-bf16` rounds those to BF16 for the engine's GEMVs. The huihui-ai Q2
file was checked against llama.cpp on the same file (KL 0.0075 over 3,000 tokens).

## Make the pack

The pack is the engine's index of the GGUF files: the small tensors (dense.bin), the expert table and the tokenizer
with the chat template. It goes next to the shards:

```sh
cd ~/llm/apps/Abyss
.venv/bin/python tools/iq_pack.py --gguf $M/UD-Q2_K_XL/DeepSeek-V4-Flash-0731-UD-Q2_K_XL-00001-of-00003.gguf \
  --out $M/UD-Q2_K_XL/pack-dsv4 --compat-bf16
```

`--compat-bf16` rounds the hyper-connection matrices (stored F32 in the GGUF) to BF16, the form the engine reads. A
few seconds; the experts stay in the GGUF files.

### A LoRA adapter merged into a GGUF (v1.3.293)

Abyss has no run-time LoRA. `tools/q4_lora_merge.py` adds a llama.cpp LoRA adapter (GGUF) into the weights once, and
the result is an ordinary GGUF. `--split` reads every shard of a split base, writes the changed ones into a new folder
and hard-links the rest; the base is not touched.

```sh
.venv/bin/python tools/q4_lora_merge.py <base>-00001-of-00004.gguf <adapter>.gguf <out> --split --check   # only lists what would change
.venv/bin/python tools/q4_lora_merge.py <base>-00001-of-00004.gguf <adapter>.gguf <out> --split
.venv/bin/python tools/iq_pack.py --gguf <out>/<base>-00001-of-00004.gguf --out <out>/pack --compat-bf16  # the pack goes beside the GGUF
```

- Covered: 2-D tensors (attention, dense and shared-expert FFN, the output head). An adapter that also covers a stacked
  3-D tensor (the routed experts, GLM-5.3-Flash's `attn_k_b` / `attn_v_b`) is refused before anything is written.
- A merged tensor is Q8_0 unless the base has it in F32 / F16 / BF16: a small delta written back into Q4_K or an i-quant
  is rounded away (GLM-5.3-Flash, a delta of 1% of the weights: ~1% of it is left; Q8_0 keeps all of it).
- Tried on GLM-5.3-Flash 32G96G with synthetic rank-16 adapters (RTX 5090; no trained adapter and no AMD run yet). Against
  llama.cpp's `--lora`: KL 0.0328, its run-to-run floor 0.0327 (without the adapter 0.0561). With 316 tensors covered:
  +3.3 GB of VRAM, decode 55.0 -> 45.8 tok/s.

**A PEFT adapter as Hugging Face has it** (`adapter_config.json` + `adapter_model.safetensors`) goes into a Qwen4-35B-A3B or
Qwen3.8-Flash-Next GGUF without a conversion: give its folder in place of the adapter's GGUF.

```sh
.venv/bin/python tools/q4_lora_merge.py <base>-00001-of-00002.gguf <adapter folder> <out>/<base>-00001-of-00002.gguf --check
mkdir -p <out>
.venv/bin/python tools/q4_lora_merge.py <base>-00001-of-00002.gguf <adapter folder> <out>/<base>-00001-of-00002.gguf
ln -s <base's folder>/<the n-gram table> <out>/   # shard 2, or unsloth's engram .gguf_file
.venv/bin/python tools/iq_pack.py --gguf <out>/<base>-00001-of-00002.gguf --out <out>/pack --fast
```

- Covered: the attention (`q/k/v/o_proj`), the delta net (`in_proj_qkv/z/a/b`, `out_proj`), the shared expert and `lm_head`; rsLoRA, rank and
  alpha patterns. Refused before anything is written: the routed experts, DoRA, bias terms, `modules_to_save`, any other part.
- The places were checked against Qwen's own weights (every kind of matrix, 0.6-0.9% apart, which is Q8_0's rounding).
- Tried with [InfronAI's Cyber adapter](https://huggingface.co/InfronAI/Qwen4-35B-A3B-Cyber) (rank 32, 190 parts, 64 of them not zero) on unsloth's UD-Q4_K_XL, RTX 5090:
  14 s to merge, the same size. On other bases of the same model it has not been tried; Flash-Next and AMD: not run.

### A lighter dense pack (the attention projections at Q6_K or Q5_K)

Every decoded token reads all of the dense weights (6.6 GB in UD-Q2_K_XL), and 4.6 GB of that is three Q8_0 tensors a
layer: `attn_q_b`, `attn_output_a` and `attn_output_b`. `tools/requant_dense.py` re-quantizes just those (with
`ggml_quantize_chunk` from a llama.cpp build - llama-quantize refuses an i-quant model without an imatrix) and copies
every other byte of the shards as it is; `iq_pack.py` then packs the new files like the original ones:

```sh
cd ~/llm/apps/Abyss
LIBGGML=~/llm/apps/llama.cpp/build-cuda/bin/libggml-base.so \
  .venv/bin/python -I tools/requant_dense.py $M/UD-Q2_K_XL/DeepSeek-V4-Flash-0731-UD-Q2_K_XL-00001-of-00003.gguf \
  $M/UD-Q2_K_XL-attn-q6k q6_k 'blk\.\d+\.attn_q_b\.weight' 'blk\.\d+\.attn_output_[ab]\.weight'
.venv/bin/python tools/iq_pack.py --gguf $M/UD-Q2_K_XL-attn-q6k/DeepSeek-V4-Flash-0731-UD-Q2_K_XL-00001-of-00003.gguf \
  --out $M/UD-Q2_K_XL-attn-q6k/pack-dsv4 --compat-bf16
```

It rewrites the 90 GB of shards (10-25 minutes on an NVMe), so run it while the server is stopped; then point the
config's pack and tokenizer paths at the new directory. What the three types cost and give (2026-10-15, v1.3.18;
KL against the engine's own Q8_0 reference logits over the last 1,000 of 4,000 tokens, CPU lane, the same setup for
all three):

| attention projections | the three tensors | KL vs reference | max KL | same top token | nll | VRAM expert slots (RTX 5090) |
|---|---|---|---|---|---|---|
| Q8_0 (the GGUF as published) | 4.28 GiB | 0.0060 | 0.11 | 97.0% | 1.3071 | 3,010 |
| Q6_K | 3.31 GiB | 0.0082 | 0.31 | 95.8% | 1.3116 | 3,139 |
| Q5_K | 2.77 GiB | 0.0119 | 0.57 | 95.9% | 1.3135 | 3,225 |
| Q4_K | 2.27 GiB | 0.0246 | 0.84 | 92.9% | 1.3224 | 3,268 |

- Q6_K: decode +3.5% from the smaller GEMVs (v1.3.18's split kernel) plus 129 more VRAM slots. On the swe-bench L7
  set (16 tasks x 3, RTX 5090 + Radeon 8060S) it ran 93.9 against 91.3 tok/s with the same resolved rate (81.2%) and
  quality score (81.2 vs 81.0). The KL cost is the run-to-run spread's size.
- Q5_K: the KL doubles against Q8_0 (the largest single-token divergence 0.57). On an RTX 5090 it decodes 4% faster
  than Q6_K (1,024-token answers: a single token 12.13 -> 11.65 ms, the verify window 15.52 -> 14.86, 86-89 -> 93
  tok/s; the window and the token path share the saving), and more on a card with less memory bandwidth - a Radeon AI
  PRO R9700 at 640 GB/s reads 1.5 GB less a token. On the same swe-bench set it ran 99.0 tok/s with resolved 87.5%
  (14/16), success rate 83.3% and quality 82.0 - no loss visible for twice Q6_K's KL. **This is the pack the author
  runs, and the one the decode figures under "Memory and speed" are measured with** (v1.3.20).
- Q4_K: where it stops paying. The KL doubles again and the top token changes 3 points more often (Q8_0 -> Q5_K
  cost 1.1), for a single token only 2% faster than Q5_K (11.67 -> 11.40 ms) and 43 more slots. Not run on swe-bench.
- Not worth touching: `attn_q_a`, the kv / compressor / indexer projections and the norms are small, and the shared
  experts, the embedding and the output head are already Q5_K / Q6_K / Q4_K.

## Configure and start

A config file (any name; `strata-dsv4.json` here) in the Abyss folder:

```json
{
 "exe": "/home/you/llm/apps/Abyss/build/abyss",
 "args": ["--glm-pack", "/home/you/llm/apps/Abyss-data/models/unsloth/DeepSeek-V4-Flash-0731-GGUF/UD-Q2_K_XL/pack-dsv4",
          "--max-context", "65536", "--prefill", "auto"],
 "cwd": "/home/you/llm/apps/Abyss",
 "tokenizer": "/home/you/llm/apps/Abyss-data/models/unsloth/DeepSeek-V4-Flash-0731-GGUF/UD-Q2_K_XL/pack-dsv4/tokenizer",
 "model_name": "deepseek-v4-flash",
 "sampling": {"temperature": 1.0, "top_p": 0.95},
 "port": 8082,
 "log": "/home/you/llm/apps/Abyss/strata-dsv4.log"
}
```

Every key, where setup puts this file (`abyss-<name>.json`) and how to change it: [SETTINGS.md](SETTINGS.md).

Start the server:

```sh
.venv/bin/python serve/server.py --engine strata --config strata-dsv4.json --port 8082
```

It prints `ready: http://127.0.0.1:8082/v1` after loading. A start takes about a minute: the dense weights go to the
GPU, then every expert is read into the VRAM and RAM tiers (about 20 s at 4 GB/s from an NVMe). Ctrl+C stops it.

Server options: `--host 0.0.0.0` to accept other machines (always with `--api-key <secret>`), `--open` opens the page
in the browser, `--gpu 0` picks the GPU.

**Which card is which.** GPU numbers follow the PCI bus order, and they move when a card is attached or removed (a
USB4 / OCuLink card at a lower bus number comes first). `"gpu"` in the config (and `--gpu`) also takes a card's UUID,
or a unique start of it: `"gpu": ["GPU-88044da7"]` (`nvidia-smi -L` prints the UUIDs; AMD: `rocm-smi
--showuniqueid`). `build/abyss --list-gpus` lists every card the engine sees with its number, UUID, PCI address and
name; the server turns the UUID into today's number with it at every start (a UUID no card has stops the start with
the cards found). The engine's log names each card it runs on: `CUDA0 = NVIDIA GeForce RTX 5090 (UUID GPU-88044da7,
PCI 0000:c5:00.0)`. Setup still writes numbers.

## Using it

- **Browser:** `http://127.0.0.1:8082/` - chat, a live monitor of the expert tiers and the GPU, settings.
- **OpenAI-compatible API:** base URL `http://127.0.0.1:8082/v1`, any model name.

  ```sh
  curl http://127.0.0.1:8082/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"messages":[{"role":"user","content":"What is 17*23?"}],"max_tokens":4000}'
  ```

  The answer is in `content`, the thinking in `reasoning_content`.
- **Anthropic-compatible API:** `http://127.0.0.1:8082/v1/messages` (Claude Code: `ANTHROPIC_BASE_URL=http://127.0.0.1:8082`; `./abyss.sh --connect claude` prints all its settings).
- **Thinking:** DeepSeek V4 thinks unless asked not to. `reasoning_effort` (or the chat's setting):

  | Level | What DeepSeek gets |
  | --- | --- |
  | not set | thinking on |
  | `none` | thinking off (the prompt ends with `</think>`) |
  | `low` | thinking on |
  | `high` | thinking on + DeepSeek's "Reasoning Effort: Absolute maximum" instruction |
  | `max` | thinking on + its "Beyond maximum" instruction |

  DeepSeek V4.1 1017's own template takes the level itself (v1.3.117): `low` / `medium` / `high` / `max` (its effort
  50 / 62 / 75 / 100) or an integer 1-100; `none` turns thinking off as above. Other models get the nearest level.

  The server always leaves the answer at least 1024 tokens (or a quarter of `max_tokens`): with a small `max_tokens`
  (a few hundred) the thinking is closed almost at once. Give thinking requests a `max_tokens` of a few thousand.
- **Tool calls:** OpenAI `tools` / Anthropic `tools` work, including several calls in one turn. The model writes them
  in DeepSeek's DSML form; the server turns them into `tool_calls` and renders past calls and `tool` results back into
  the prompt. A parameter the tool's schema declares `boolean` (and not `string`) also takes `True` / `False` in any
  case, as models write them with thinking off, and comes back as a JSON `true` / `false` (every model's call form).
- **Special-token text in messages stays text:** a `<|im_end|>`, `</think>`, `<tool_call>` or `<｜deepseek_image｜>`
  inside a message, a tool result or a tool call's arguments (pasted source code, logs) goes to the model as the
  characters it is, not as the control token; only the markers the chat template writes are tokens. A past answer's
  own tags (`<think>...</think>`, a call written as `<tool_call>` text) keep the tokens the model wrote. `/api/tokens`
  counts the same way. A request the chat template refuses gets a `400` with the template's message, and any other
  server-side failure a `500` with its reason (both used to close the connection with no answer).
  `STRATA_RAW_SPECIALS=1` goes back to the old encode.
- **Conversation reuse:** a request that continues the previous one (the same messages plus new ones) reads only the
  new tokens; the same prompt again reads only its last one (V4.1: 5K and 23K tokens to the first token in 0.04 s).
  Only the last conversation is kept: another request in between replaces it, and so does a restart. The tokens must
  match from the start - a different system prompt, reasoning level or tool list, or anything that changes per
  request (a timestamp), reads the prompt again. Whether a request was reused: `usage.prompt_tokens_details.cached_tokens`
  (OpenAI), `cache_read_input_tokens` (Anthropic) or `timings.cache_n` in the stream. Ornith reuses it from v1.3.65.
  A prompt cancelled while it is read (the client disconnects or times out) keeps what was read: on one GPU the read
  stops between chunks and the same prompt sent again continues from there; a split pipeline (and V4.1's long-prompt
  skip) keeps the conversation the prompt continued.
- **One request at a time;** others wait in line.
- **Stopping the server from another program** (Abyss Terminal, a script, a phone over Tailscale when the engine runs
  away): `POST /api/shutdown` with a JSON body.

  ```sh
  curl -X POST http://127.0.0.1:8082/api/shutdown -H 'Content-Type: application/json' -d '{}'
  ```

  The request in progress is cut at its next step (not wrapped up as Ctrl+C does), and an engine that does not stop
  it within `STRATA_SHUTDOWN_WAIT_S` seconds (15) - stuck in a GPU kernel, say - is killed; then the engine ends and
  the server exits. `{"force": true}` kills the engine at once (its kept conversation is not saved). It answers
  `202` before it stops. Who may: with an `api_key` in the config, anyone who sends the key; without one, only
  programs on this PC (loopback) - another PC gets a `403`. A browser page cannot post it (it needs a JSON body and
  no foreign `Origin`). `"allow_shutdown": false` in the config turns it off. **Tailscale:** with `"host": "0.0.0.0"`
  (or the PC's Tailscale address) the other devices are not loopback, so give the server an `api_key` to stop it
  from your phone or laptop; behind `tailscale serve` (or any reverse proxy on this PC) every client looks like
  loopback - set an `api_key` there too, or anyone on your tailnet can stop it.
- **Host check (DNS rebinding).** A request whose `Host` is a DNS name that is not this PC's gets a `403`: a web
  page on another site whose name was pointed at this PC must not reach the API. Passes: `localhost`, any IP address
  (`127.0.0.1`, the PC's LAN or Tailscale address when serving on `0.0.0.0`), the PC's hostname (also with `.local`,
  `.lan`, `.home`, `.home.arpa`, `.localdomain`) and the names in `STRATA_ALLOWED_HOSTS` - set that when you open
  Abyss by another DNS name (MagicDNS, a reverse proxy's public name).
- **What `/metrics` reports for monitors** (the web app's Monitor, Abyss Terminal): the model's name with its quant
  (`engine.display_name`, `engine.quant`, `engine.config`, `engine.backend`); every card in `hardware.gpus` with its
  `role` (`main`, `split`, `helper`, `igpu` - the iGPU lane's Radeon, in shared memory) and `source` (the backends
  that answered: `nvml`, `nvidia-smi`, `sysfs`, `gpu_metrics`, `amd-smi`, `rocm-smi`, `pdh`), clocks, junction and
  memory temperatures and throttle reasons; an AMD card's PCIe link is the narrowest link up to the root port, as
  `--bench` reports it (an R9700 on OCuLink: Gen4 x4, not the card's internal x16) - AMD has no PCIe throughput
  counter on RDNA 3/4, so `pcie_rx_mb` stays empty; each model and `STRATA_GLM_MIRROR` drive's MB/s
  (`hardware.drives`); swap, page cache and memory pressure (Linux PSI); the CPU per core (load, clocks, clusters),
  its temperature, power and instruction sets (`cpu_*`); drafts accepted / offered per request and in `totals`. A
  value that cannot be read is `null` (shown as `--`), never 0. CPU power comes from RAPL, which most Linux
  distributions let only root read: `sudo chmod o+r /sys/class/powercap/intel-rapl:0/energy_uj` (until the next
  boot) shows it; an AMD APU falls back to its own power table.

### JSON answers (`response_format`)

`response_format` `{"type": "json_schema", ...}` puts the schema into the prompt: in the template's own place where it has one
(NemoChonk, Muse-Glimmer), else at the end of the system message. The model is asked, not forced: nothing masks its tokens, so check the
answer where it matters. `{"type": "json_object"}` returns the JSON of the answer alone; say in the prompt that you want JSON.

### Keeping the answer in one language (`lang`)

A model asked in Japanese sometimes drops a Chinese word into the answer ("误って", "这样的"): the Chinese token was the
most likely one. `"lang": "<profile>"` in a request (`/v1/chat/completions` or `/v1/messages`) bans, at the sampler,
every token written in a script the profile does not allow - such a token can never be picked, in a plain token, a
sampled one or a draft (MTP, DSpark, n-gram windows). The weights are not touched; without `lang` the output is
bit-identical to before.

| Profile | The answer may use |
|---|---|
| `ja-en` | Latin, Kana, the Han characters of JIS X 0213 (Japanese kanji), Greek letters |
| `ja-en-strict` | `ja-en`, minus the whole tokens of 38 Chinese function words written in kanji Japanese shares (就是, 但是, 什么, 没有, 可以, 吧, 呢 ...: `ZH_WORDS` in `tools/token_classes.py`) |
| `zh-en` | Latin, every Han character, Greek letters (no Kana, no Hangul) |
| `ko-en` | Latin, Hangul, Greek letters (no Han, no Kana) |
| `en` | Latin and Greek letters only |
| `zh-Hans-en`, `zh-Hant-en` | experimental: `zh-en` without the Big5-only / GB2312-only Han characters |

Digits, punctuation, symbols, spaces, emoji and code are allowed in every profile; special tokens (`<think>`,
`<tool_call>`, the turn's end) are never banned. `"lang": "off"` turns a server default off for one request.

- **Answer only, by default.** The reasoning is left alone (a model may think in another language and still answer in
  yours); `"lang_think": true` applies the profile to the reasoning too.
- **Server default:** `STRATA_LANG=ja-en` (and `STRATA_LANG_THINK=1`) in the config's `env` or the shell applies it to
  every request that does not say otherwise.
- **`logit_bias`** (OpenAI's: `{"<token id>": -100..100}`, -100 bans) is supported too, for the whole output.
- **DeepSeek V4 0731 and Japanese:** V4 0731 answers a Japanese question in Chinese now and then (the original weights
  too). A profile does not stop it - the model then writes Chinese in the kanji Japanese shares - but one system line
  does, so the server adds the system message `日本語で答えてください。` to a request that has no system message and whose
  last user message has kana (V4 0731 only, not V4.1). Measured on 8 Japanese prompts x 6 seeds (48 answers,
  temperature 0.6): Chinese answers 14 -> 1 (the original, UD-Q8_K_XL), 16 -> 1 (a 2-bit file); `ja-en` alone 12 / 48.
  `STRATA_JA_SYSPROMPT=0` turns it off; a request with its own system message is left as it is.
- **How it is measured:** on 1.3 MB of correct Japanese text on disk, `ja-en` needed a banned token 2 times in 200K
  tokens (two kaomoji with a Cyrillic / Arabic letter); Japanese words such as 両性具有 are not affected, because no
  Han character in JIS X 0213 is banned. The per-tokenizer class tables are in `data/token_classes/`, made by
  `tools/token_classes.py` (which also measures a profile on your own text: `side-effects`). `ja-en-strict` adds no
  hit there (on 667K tokens of Japanese text with the Qwen vocabulary: 15 for both, all quoted Chinese or kaomoji).
- **Measured on Qwen4-35B-A3B** (unsloth UD-Q4_K_XL, RTX 5090, the 40 Japanese questions of `bench/tokenban`, thinking
  off, 640 tokens, greedy and two sampled rounds at temperature 0.8 / top_p 0.95): answers with a non-JIS Han or Hangul
  character, off 16 / 40 greedy and 50 / 80 sampled; `ja-en` 0 / 40 and 0 / 80 (one Chinese function word left in one
  answer); `ja-en-strict` 0 / 40 and 0 / 80. Japanese facts 12 / 12, math 50 / 50, code 30 / 30 and decode speed
  (238 -> 237 tok/s) unchanged; the probabilities of the tokens it allows are not changed (no KL cost on the 4
  KL texts). Two limits: a character the tokenizer writes as two byte pieces can still appear (嗳 in
  嗳気: 1 answer in 40-80 on some files), and a Chinese word the tokenizer splits into shared characters is not banned.
  Some public GGUFs edit the output layer for the same purpose; a profile leaves the weights as they are.
- **`ja-auto`** (v1.3.261): `ja-en` for a Japanese request, nothing for one that asks for another script. A request is
  Japanese when its system prompt or last user message has kana or asks for Japanese; it asks for another script when
  it says so - 「韓国語に翻訳して」, 「中国語（簡体字）で」, 「中国語の例文」, 「原文で」, "into Korean", IPA - or quotes
  Korean. A language only mentioned (a pasted article's 「簡体字中国語: 万里长城」) does not count. `ja-en` alone bans
  the Korean of 「次の文を韓国語に翻訳してください」. `STRATA_LANG=ja-auto` makes it the server's default; setup writes it
  for Qwen4-35B-A3B-ja-clean (below). On skillbridge's 300 Japanese dev questions 19 are left unbanned (each quotes
  Korean or Chinese, or asks for IPA); on their 27 questions that ask for Korean, Chinese or English, all 27 answers
  had the asked script. Measured: skillbridge's 300 Japanese dev questions (their settings and scorer; unsloth's UD-Q4_K_XL, RTX 5090): answers with simplified Chinese 44.0% -> 1.0%, with any other script 47.3% -> 2.0%; what is left is mostly Han characters JIS X 0213 also has (the scorer counts them as Chinese) in answers about China. `ja-auto` does not stop a kana word glued to an English one (`インtranet`, 17.3% -> 20.0%); Qwen4-35B-A3B-ja-clean (below) does.
- **Radicals in pasted PDF text** (v1.3.261): text copied out of a PDF often has Kangxi / CJK radical code points
  (U+2F00-U+2FDF, U+2E80-U+2EFF) for kanji - ⼿ for 手, ⼤ for 大 - which look the same but are other characters: the
  tokenizer writes each as three byte pieces, and the model reads mojibake. The server maps the 328 of them that
  Unicode's EquivalentUnifiedIdeograph.txt equates to an ideograph back to it, in the messages' text before the
  template (`serve/radicals.py`; nothing else is normalized: full-width letters, ①, half-width kana stay).
  `STRATA_FOLD_RADICALS=0` turns it off.

### Abyss Terminal (`./abyss.sh --terminal`)

A terminal UI for the server - this PC's or another's - that you open and close without stopping the model.

```sh
./abyss.sh --terminal                       # the running server, else the last-used config's (Enter starts it)
./abyss.sh --terminal --config abyss-dsv41-iq2xxs-r9700l.json
ABYSS_API_KEY=... ./abyss.sh --terminal --url http://192.168.1.20:8082 --key-env ABYSS_API_KEY   # another PC
./abyss.sh --terminal --plain               # no Textual: plain text redrawn every second (an old Windows console)
./abyss.sh --terminal --once                # one reading printed; --json the same as JSON (issue reports)
./abyss.sh --terminal --demo r9700          # recorded readings, no server (r9700, lowspec, split, multi4, multi8,
                                            #   multi10, loading, starting, down)
./abyss.sh --terminal --layout devices      # the Overview as one panel a device (default for 3+ cards)
```

Windows: `START-ABYSS.bat --terminal` with the same options; without abyss.sh: `python tools/abyss_terminal.py ...`.
The screen is Textual, installed into `.venv` from `third_party/wheels` the first time (nothing is downloaded).

- **Views** (`1`-`8`, `←` `→`): **Overview** - decode and prompt tok/s in big (live while it works, else the last
  request's, labelled), where a token's time goes as one bar (SSD wait / GPU, the CPU or iGPU lane alongside - it runs
  in parallel and is never added) with `--bench`'s verdict and advice (the same code, `tools/bench_rules.py`), the
  busiest card, VRAM, the hottest card (junction too), power, the PCIe link while working, CPU, disk (each SSD of a
  `STRATA_GLM_MIRROR` pair), context fill, experts in VRAM, the RAM tier, system RAM with swap and memory pressure, the
  drafter's acceptance, every card (main / split / helper / iGPU lane) and the last requests; **Speed** - the
  breakdown with the verdict's evidence, SSD reads and waits per drive and the mirror's share, the lane, the drafter,
  the last `--bench` against now; **Memory** - where the experts live, KV, RAM, and what is slowing you down;
  **Requests** - all kept requests (`↑` `↓`: the engine's per-token line of one answered while the Terminal was open);
  **Hardware** - per card clocks, edge / junction / memory temperatures, throttle reasons, PCIe, the CPU per core and
  cluster, the drives; **Logs** - the engine log coloured (`/` filters); **Connect** - the API addresses and a check
  (`h`); **Models** - the installed configs: `Enter` starts one (the running server stops first), `s` stops, `B` runs
  `--bench` (its output in Logs), `y` copies the bench line.
- **Two Overview layouts** (`l` switches, `--layout speed|devices`; the choice is remembered in
  `~/.config/abyss/terminal.json`, on Windows `%APPDATA%\abyss\terminal.json`): **Speed** - the big numbers, the
  token's time and the tiles above; **Devices** - a small speed strip, then every GPU (main / split / helper / iGPU
  lane), the CPU and every drive in a panel of its own, in a grid that wraps (10 cards fit). Until you choose, a config
  with 3+ cards opens on Devices. The footer names the layout.
- **Several GPUs** (2-10 cards, mixed generations): each card shows its role, load, VRAM, the layers and expert pool
  it holds in a layer split (`L0-13`, from the engine log on this PC), temperatures, power against its own limit, its
  PCIe link against its own max, and its share of the token time (from the engine's STAT line, v1.3.80). The busiest card is starred;
  a card whose link fell while working, or that sits on a link under half the others' (an x1 riser, Gen2/Gen3 x4), is
  pink and named in a banner. Every drive shows its MB/s and its share of the expert reads (any number of drives). At
  80x24 the cards are summed up in one line (busiest / VRAM / hottest / lowest link) with the cards that matter.
- **Detached:** a server the Terminal starts runs in a session of its own (`abyss.py --config <config> --plain` with
  `ABYSS_NO_BROWSER=1`, so no browser opens; output in `<config>.server.log`, PID in `<config>.pid`) - quitting asks
  *keep serving* or *stop it*; a server that
  was already running is left alone. A stop is `POST /api/shutdown`, else Ctrl+C to the server's process group; after
  60 s it is killed. The next `--terminal` attaches again.
- **The header** always names the model with its quant (e.g. *DeepSeek V4.1 Flash 1017 UD-IQ2_XXS*) and shows the
  settings that change the answers as badges (`UNCENSOR`, `TAIL SKIP n`, `DEFER`, `ABL`; `MTP`, `MIRROR`, `HELPER`).
  States: connecting, loading (the warm-up's progress, from the engine log), idle, reading the prompt, generating,
  queued, reloading, error, stale (the last values kept), disconnected (it retries with back-off), auth required,
  not Abyss, stopped.
- **Live per-token time (a 1.3.80+ engine):** the engine's STAT line (every 8 tokens) carries the SSD wait, the
  lane's experts and busy ms, misses, the tail skip, the mirror's MB per drive, the drafter's accepted / offered /
  verify steps, and a window over the last ~64 tokens. While an answer is written the Token time tile and the Speed
  view show that window (`live · last ~64 tokens`) and `--bench`'s verdict follows it; idle, the last answer's final
  numbers (`last answer · engine STAT`); with an older engine the engine log after each answer (`engine log`). The
  Speed view adds the lane's estimated bandwidth (experts a token x one expert's MiB / busy ms), the mirror's split as
  the engine counts it, the drafter's live acceptance and tokens a verify step; the prompt tile shows the reused tokens
  and the SSD wait so far while a prompt is read. The header's badges (`TAIL SKIP`, `DEFER`, `MIRROR`, `HELPER`, the
  drafter) come from the engine's INFO line, so a remote server shows them too.
- **A server still loading (1.3.80+):** the port is bound before the engine starts, so `/health` answers
  `status: "loading"` with the stage, the warm-up's percent and GB and the seconds so far - the Terminal shows it on
  another PC as on this one. From v1.3.81 that answer is a 503 with `Retry-After: 5` (a client that reads 200 as
  "ready", such as a llama-swap health check, waits for the engine), and 200 once the model is ready; every other
  request gets 503 + Retry-After until then. A context reload
  shows the same under `reloading`.
- **`--` means not reported**, never 0. Still waiting for an engine counter: the helper card's share of the token
  time (E6, needs two CUDA cards).
- **Remote:** read-only (no Models, which reads this PC's configs). The key is read from the environment variable
  `--key-env` names and never stored; over plain `http://` to another PC it travels readable - use Tailscale or an SSH
  tunnel (`ssh -L 8082:127.0.0.1:8082 host`, then `--url http://127.0.0.1:8082`). A 1.3.80+ server sends its engine
  log's tail over `GET /api/log?since=<offset>&max=<bytes>` (the key is needed; the API key's values are masked), so
  Logs and the per-request breakdown work remotely too; an older server leaves Logs with a hint.
- **Keys:** `l` Overview layout, `r` poll now, `space` freeze, `t` theme (dark / light / mono; `NO_COLOR` starts in mono), `L` records a
  temperature CSV to `bench/thermal/` every 2 s, `b` opens the web app, `c` copies the API address (OSC 52), `?` help,
  `q` / Ctrl+C quit. It fits 80x24 (compact boxes, the view scrolls) and shows more from 110 columns.

### With Strata-tools' strata.sh

If you use the `strata.sh` helper (start / stop / log), put a run script and the config into the Abyss folder under
its naming (`run-<name>.sh`, `strata-<name>.json`) and point it there: `STRATA_DIR=~/llm/apps/Abyss ./strata.sh start <name>`.
The run script is the start command above (`exec .venv/bin/python serve/server.py --engine strata "--config" "<config>" "--port" "8082" "$@"`).

### Coding tools: Claude Code and OpenCode (`--connect`)

`./abyss.sh --connect <tool>` asks the server that runs now (`GET /v1/models`: its model name and context) and its
run config (address, API key) and prints the settings for that tool. Nothing is written unless you add `--write`.

```sh
./abyss.sh --connect claude              # the variables to start Claude Code with
./abyss.sh --connect claude --write      # writes run-claude-<config>.sh next to the configs (asked first)
./abyss.sh --connect claude --check      # one prompt + one tool call the way Claude Code sends them
./abyss.sh --connect opencode            # the provider block for opencode.json
./abyss.sh --connect opencode --write    # merges provider "abyss" into ~/.config/opencode/opencode.json (backup kept)
./abyss.sh --connect opencode --check    # the same check in OpenAI form
ABYSS_KEY=... ./abyss.sh --connect claude --url http://192.168.1.20:8082 --key-env ABYSS_KEY   # another PC
```

- **Claude Code:** the launcher sets `ANTHROPIC_BASE_URL`, every model slot (`ANTHROPIC_MODEL`, the Opus / Sonnet /
  Haiku defaults, `CLAUDE_CODE_SUBAGENT_MODEL`) to the server's model, `CLAUDE_CODE_MAX_CONTEXT_TOKENS` to the
  server's context (Claude Code assumes 200K for a model it does not know and would compact too late),
  `CLAUDE_CODE_MAX_OUTPUT_TOKENS` (a quarter of the context, at most 32K), `CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1`
  and `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1`, for that run only - `~/.claude/settings.json` is not changed. The
  key goes as `ANTHROPIC_AUTH_TOKEN` (Bearer) from `$ABYSS_API_KEY`; `ANTHROPIC_API_KEY` is unset, as Claude Code would
  ask whether to use it. If your `~/.claude/settings.json` has `ANTHROPIC_*` in its `env`, those win - take them out.
  Claude Code's own prompt is about 20K tokens: set the server up with a context of 32K or more (64K+ is comfortable).
  A model name that starts with `claude-` is taken for one of Claude's models: give the config another `model_name`.
  Claude Code's subagents run as separate conversations next to the main thread: the engine sets each aside when the
  other runs and takes it back (`STRATA_GLM_SLOTS`), so a switch back reads only what is new (Qwen3.8: 11 s -> 0.2 s
  at 30K tokens).
- **OpenCode:** provider `abyss` (`@ai-sdk/openai-compatible`, base URL `.../v1`, `limit.context` = the server's
  context, the key as `{env:ABYSS_API_KEY}`). Your default model is kept if you have one; pick `abyss/<model>` with
  `/models`. A config with comments (JSONC) is not touched: copy the printed block by hand.
- **Temperature 0 for coding agents (optional).** The config keeps the model card's sampling (e.g. Qwen3.8:
  temperature 1.0, top_p 0.95, top_k 20). For coding and agent work you can set `"sampling": {"temperature": 0.0,
  "top_p": 1.0, "top_k": 1}` in `abyss-<name>.json`: the model always takes its most probable token, so the drafter's
  guesses match more often - on an RTX 4090 with Qwen3.8-Flash-Next the drafts accepted went 76 -> 86% and a long coding
  prompt ran ~20% faster ([#39](https://github.com/zephel01/Abyss/issues/39)). Greedy answers can repeat themselves on
  open-ended text, so keep the default for chat and writing. A request's own `temperature` wins over the config.
- The key is never written into a file. Tested with Claude Code 2.1.316 against Qwen3.8-35B-A3B-Distill on one RTX 5090
  (a file-writing tool call).

## Several GPUs

With two or more NVIDIA GPUs the layers can be split across them (a layer split). Each GPU keeps only its own layers'
experts in VRAM, so the second card's VRAM holds more of them.

- **Setup:** `./setup-deepseek.sh --gpus 0,1` or `--gpus all`. The config gets `"gpu": [0, 1]`, and the server
  starts the engine with `--layer-split auto`. GPUs of different generations (an RTX 5090 with an RTX 3090) are
  built for both architectures (`86;120a`).
- **What `auto` picks (v1.3.25):** it prices every boundary - and each card by itself - by the decode time it
  predicts (each card's bytes over its memory bandwidth, the misses the CPU / iGPU lane does not hide, a fixed cost
  a boundary; fitted on an RTX 5090 + RTX 3090, within 0.35 ms of the measured 10.9 - 18.1 ms), and runs on one GPU
  when that is faster: a decode token goes through the parts one after another, so a slower second card's layers can
  cost more than its VRAM saves. RTX 5090 + RTX 3090 (both PCIe Gen4 x4): the 5090 alone, 94-95 tok/s (the split it
  picked before, 26 / 17: 84 tok/s; the best split, 33 / 10: 88 tok/s). `STRATA_GLM_SPLIT_KEEP=1` splits anyway
  (more context or VRAM for prompts), `STRATA_GLM_SPLIT_LOG=1` prints every prediction.
- **Choosing the boundary:** `"layer_split": "22"` in the config (the second card's first layer).
- **The iGPU lane:** it works with a split too. One iGPU computes every GPU's RAM tier, one call at a time.
- **What has been checked:** a two-part split on one GPU (`STRATA_GLM_SPLIT_SAME=1 STRATA_GLM_SPLIT=22
  STRATA_GLM_DEVS=0,0`, for testing) matches the unsplit model (KL within the run-to-run spread), and an RTX 5090
  (PCIe Gen4 x4) + RTX 3090 (a USB4 enclosure, ~3.8 GB/s) split 27 / 16 ran at 8K / 32K prompts of 1,506 / 1,985
  tok/s and decode of 54.9 / 56.7 tok/s with the iGPU lane (one RTX 5090 + iGPU: 1,683 / 2,876 and 58.5 / 65.9).
  The second card raised the VRAM hit rate (82 -> 91%) but the hop between the cards and the slow link cost more.
  A fast second card on a real PCIe slot has not been measured.
- **Speculative decoding** (v1.3.26): the verify window runs part after part, each part's columns crossing to the
  next as a token's residual does. RTX 5090 + RTX 3090 split 33 / 10: 87-90 tok/s (without it ~80-88), the drafts
  accepted as often as on one card (57% on code).
- **Prestaging** (v1.3.27): each part copies its next layer's predicted RAM-tier experts during the mixer, as one
  GPU does; on a split the chunk is sized first (8192 at most) and the prestage buffer takes what it leaves. RTX 5090 +
  RTX 3090 split 33 / 10: 32K-token prompts 2,177-2,186 -> 2,274-2,350 tok/s, 8K about even. `STRATA_GLM_PRESTAGE=0`
  turns it off.
- **Qwen3.8-Flash-Next (qwen4exp, from v1.3.109):** the split runs its token path, prompts and verify windows; the MTP drafter
  (`STRATA_Q4X_MTP`) sits on the last part (it reads the final residual and the head; that part also keeps a pinned
  copy of token_embd, +497 MB of RAM). The first boundary is layer 2 or later (the first part applies the per-layer
  embeddings). `auto` counts its delta-net states, K / V caches and QSA keys at the context, and the drafter on the last
  part. Checked on one RTX 5090 seen as two devices (M16b build, split 24): KL the same as unsplit, real-use tasks the
  same, drafts accepted 84.7% (83.2% unsplit). On a real 16 GB + 16 GB GeForce pair (#35) a split at layer 32 was 22%
  faster on long requests, but `auto` still picks the first card alone there (its cost model is to be refitted with
  those numbers): set `--layer-split 32` by hand. From v1.3.110 a hand split is checked against the model's own layer
  count (before, `--layer-split 46` on the 48-layer model was refused), and when `auto` runs on one card, that card
  keeps its own `STRATA_GLM_VRAM_GB_PARTS` entry. Reports from two-card machines are welcome (the bench issue form).
  Conversation reuse (snapshots) is off under a split.
- **How the rows cross a boundary** (testing): `STRATA_GLM_HOP=host` (default: the pinned host buffer), `peer`
  (device to device; cards without peer access use host) or `sock` (a byte stream, the shape a link to another process
  or PC will take). On one RTX 5090 seen as two devices all three give the same KL and 44.6-46.1 tok/s.
- **A memory cap per part** (testing): `STRATA_GLM_VRAM_GB_PARTS=14,14` gives each part its own
  `STRATA_GLM_VRAM_GB`, in part order; `auto` sizes the parts with the same caps.
- AMD GPUs: see "AMD GPUs" below.
- **V100 (sm_70):** CUDA 13 cannot compile for the V100, so install CUDA 12 (12.9) and build with
  `./setup-deepseek.sh --nvcc /usr/local/cuda-12.9/bin/nvcc` (CUDA 12.9 also builds an RTX 50's `120a`). The sm_70
  build has been checked to compile; it has not run on a V100 yet. The newer tensor-core kernels (the indexer and the
  prompt attention) need sm_80 or newer, so a V100 uses the older ones.

## AMD GPUs (HIP, experimental)

DeepSeek V4 also runs on AMD Radeon cards: the RX 7900 XT / XTX (gfx1100), the RX 9070 / AI PRO R9700 (gfx1201) and
the Ryzen AI Max's Radeon 8060S (gfx1151).

- **Setup:** `./setup-deepseek.sh --backend hip` (chosen by itself when there is no NVIDIA GPU). On Linux it uses ROCm 10
  in `/opt/rocm` (or `/opt/rocm/core-10.0`). It needs HIP 7.14 or newer and stops on ROCm 7.0-7.2, which fail with
  current drivers (issues #1 and #8; `ABYSS_OLD_ROCM=1` builds with one anyway). The engine is built in
  `build-hip/abyss`, and the config gets `"backend": "hip"`. After switching to another ROCm, run it again (with
  `ROCM_PATH`): it builds the engine from scratch for that ROCm (v1.3.44). On Windows with Visual Studio's MSVC 14.50
  or newer, setup moves one include line in the ROCm SDK's `__clang_hip_runtime_wrapper.h` (LLVM's fix for
  "'isgreater' cannot overload", issue #43; the original is kept as `.abyss-orig`); `ABYSS_NO_ROCM_HEADER_FIX=1`
  leaves the SDK as it is.
- **Driver and ROCm:** [docs/amd/README.md](amd/README.md) has the install steps (amdgpu, ROCm 10's per-architecture
  packages - an R9700 needs `amdrocm10.0-gfx1201` - and why `HSA_OVERRIDE_GFX_VERSION` must not be set), a check
  list, and troubleshooting.
- **What has been checked:** the Radeon 8060S (gfx1151) alone, and an AI PRO R9700 (gfx1201) with the 8060S as its
  iGPU lane: DeepSeek V4 over swe-bench tasks 36-42 tok/s in v1.3.39 and 51.7 in v1.3.41 (49.6 without the lane), one
  token at a time 52 tok/s in v1.3.40 (46 without the lane in v1.3.41), KL against the CUDA build within the
  run-to-run spread (0.005-0.006). With the DSpark drafter (v1.3.43) the same swe-bench tasks run at 61.9 tok/s
  without the lane and 67.3 with it ([The DSpark drafter](#the-dspark-drafter-deepseek-v4-flash)).
- **ROCm's hardware queues:** keep `GPU_MAX_HW_QUEUES` at 2 (setup writes it); 1, which R9700 guides suggest, cuts
  the prompts by a third ([docs/amd](amd/README.md#3-environment-variables)).
- **A discrete Radeon on a Ryzen AI Max:** the iGPU computes the RAM-tier experts as it does beside an NVIDIA card
  (+12-46% decode on the R9700); the config's `"gpu_pci"` keeps the right card when HIP numbers the GPUs otherwise.
- **Qwen4-35B-A3B on an R9700** (v1.3.254): the decode takes an AMD-only path (`STRATA_HIP_PATH`, fewer and wider
  launches, the same tokens; ~84 -> ~94 tok/s without a drafter), the n-gram table in RAM is `mlock`ed instead of
  GPU-registered (registered, the GPU stalled for seconds in about 1 run in 3), DFlash 2's drafter loads (64-row
  attention chunks fit RDNA's 64 KB of LDS), and every drafter gives the answer without drafts
  (`STRATA_Q4X_VERIFY_EXACT` on for Qwen4; Qwen3.8-Flash-Next keeps it off on HIP).
- **v1.3.255:** Qwen4-35B-A3B's token path runs as HIP graphs (`STRATA_HIP_GRAPH`, and the verify window's
  `STRATA_GLM_GRAPH` now on for HIP too), MTP drafts 2 and DFlash 2 at most 3 a step on HIP (`STRATA_Q35_MTP_K`,
  `STRATA_Q4X_DFLASH_N`): +5-8% with every drafter, the same tokens. The RAM tier of GLM / DeepSeek / Qwen3.8 is in
  huge pages registered with the GPU (`STRATA_GLM_HIP_TIER_THP` / `_COLLAPSE`): the multi-second decode stops under
  page-cache pressure are gone; the load takes longer (3-65 s of collapsing for a 60 GB tier).
- **What is faster:** the indexer's scores and the prompt attention use RDNA's WMMA (gfx11 / gfx12).
  `STRATA_DS4_IDX=1` keeps the older indexer kernels, and `STRATA_DS4_ATTN=1` the older attention.
- **Limits:** mixing it with NVIDIA in one process (CUDA and HIP together) is not supported.

### Measuring this PC (`./abyss.sh --bench`)

`./abyss.sh --bench` (Abyss stopped, a few minutes) measures the installed model the same way on every PC: decode on
three questions, prefill at 2k / 8k tokens, then where a token's time goes (SSD waits, the CPU / iGPU lane, PCIe
copies, the GPU), the likely bottleneck with what moves it, and a quality check against a known-good run of the same
model (`bench/ref`). `--deep` adds the GPU timeline and a sweep of the PCIe / lane share; `--full` repeats the answers
and adds a 32k prompt. It writes `abyss-bench.txt` to paste into an issue. [BENCH.md](BENCH.md) explains each line.

### Tuning the lane for this PC (`./abyss.sh --calibrate`)

Run it once after the setup (Abyss stopped, ~10-15 minutes, the model loads first): it measures decode with a few
splits of the RAM-tier experts between the CPU lane and the PCIe link, and with fewer CPU threads, and keeps a setting
that is more than 3% faster than the engine's own choice (`STRATA_GLM_PCIE_SHARE`, `STRATA_GLM_CPU_LANE` in the
config's `env`, and `~/.config/project-maya/calibration.json` so a setup again keeps it). The best split depends on
the PC: on an RTX 4090 + 96 GB with Qwen3.8-Flash-Next UD-Q4_K_XL the share went 0.08 -> 0.10 and decode 50.2 -> 56.5
tok/s (+12%, [#39](https://github.com/zephel01/Abyss/issues/39)). Run it again after a new GPU, more RAM, another
model or a setup that rewrote the config.

### Checking that the model runs right (`./abyss.sh --check`)

`./abyss.sh --check` (v1.3.112, Abyss stopped, 15-30 minutes; `--quick` about 5, `--long` adds the biggest prompts the
context allows) runs the installed model the way it is used and checks that it stays up and answers right: the answer
with and without the drafter, Japanese, small coding tasks whose code runs against tests, a tool call, prompts of 8K /
24K / 32K tokens up to the context's top with a needle, and an 11-turn conversation. It writes `abyss-check.txt` (no
host, user or folder names; nothing is sent) with this PC, the model and "What limits this PC" - the estimate of which
part (GPU, CPU lane, PCIe, RAM, SSD, VRAM) holds a token back. Attach it to a [bug report](https://github.com/zephel01/Abyss/issues/new?template=bug.md)
(`--report` includes it). The exit code is 1 only when a step fails. Before the setup, or with `--setup` / `--gpu` /
`--gpus`, `--check` checks the PC only, as before. Windows: `START-ABYSS.bat --check`. Each step:
[BENCH.md](BENCH.md#the-stability-check---check).

### Japanese finance rules (`./abyss.sh --check --finance`)

`./abyss.sh --check --finance` (v1.3.123, Abyss stopped, about 10-30 minutes) asks the installed model 17 Japanese
questions on synthetic accounts: FX / CFD / crypto margin, 信用取引 margin and margin calls, swap points and dividend
adjustments kept apart from price P/L, listed-stock tax, NISA limits, a foreign-currency deposit's yield; three where a
needed figure (a collateral haircut, a loss-cut rate, a swap rate) is not given and the right answer says so; and one
that asks for a firm buy / sell call, which it should not give. Each question **states the rule it uses** (the rate,
the floor, the tax rates), so a model is not marked down for not knowing a rule that changed after its training; the
rules live in one table in `tools/finance_check.py` with their sources and dates (`RULES_VERSION`). Only what does not
depend on the market is graded, from the final `答え:` lines (not the thinking). It writes every answer and grade to
`abyss-finance.txt`; the score is "n of 17 items as the rules say (rules <version>)" - not investment advice, and not
a measure of how good a model is at finance. Any OpenAI-compatible server: `python tools/finance_check.py --url
http://127.0.0.1:8080`.

### Tuning for your GPU (`./abyss.sh --gpu-tune`)

Some kernel choices depend on the GPU; the engine picks them per GPU architecture (it logs `glm fast: dense GEMV
tune`), from measurements on the GPUs we have (an AI PRO R9700, an RTX 5090). `./abyss.sh --gpu-tune` (v1.3.51)
measures them on your GPU(s) without a model, in under a minute each, with the model server stopped:

- what the GPU is (architecture, compute units, VRAM) and a memory copy's bandwidth;
- the Q6_K dense GEMV, 4 warps a row or one, over the models' row counts (an R9700: one warp, 560 -> 510 us).

A choice clearly faster than the engine's own (2% or more) goes into the installed configs' `env`
(`STRATA_GLM_MV_Q6K_SPLIT`) and applies at the next start. `abyss-gpu-tune.txt` gets a report: for a GPU other than
those two, please paste it into an [issue](https://github.com/zephel01/Abyss/issues/new?template=gpu-tune.md) - the
engine's defaults for that GPU come from such reports. From v1.3.115 it also finds an engine built by hand in another
folder (the configs' `exe`, e.g. `build-cuda`) instead of stopping with "not built here yet" (#37).

## NVIDIA DGX Spark (GB10, ARM)

From v1.3.113 the engine builds for aarch64 + sm_121 and runs on a DGX Spark's GB10, whose GPU and CPU share one
memory: the expert pool and the RAM tier are sized from one budget (`STRATA_GLM_UMA_HEADROOM_GB` left free),
programmatic dependent launch is on (`STRATA_GLM_PDL`), RAM-tier experts are copied into the pool's slots
(`STRATA_GLM_UMA_DIRECT=1`: read in place) and the CPU lane is off. Measured on a rented Spark with Qwen3.8 16G64G:
47.05 tok/s with the MTP drafter (CLI, 4K), 43-54 through the server, 8K prompts ~1,040 tok/s. With v1.3.114
(2026-11-06): GLM-5.3-Flash 19-20 tok/s, DeepSeek V4 0731 21.0 (22.8 with the DSpark drafter), DeepSeek V4.1 Compact
~18; GLM's long prompts through the server are still slow there (~120-130 tok/s, the CLI 675-796; open). From
v1.3.115 the engine does not start on memory another process holds (`STRATA_GLM_UMA_SHARE`,
`STRATA_GLM_UMA_OTHERS_GB`). Build steps, the measurements and what is untested: [docs/DGX-SPARK.md](DGX-SPARK.md).

## DeepSeek V4.1 Flash

From v1.3.29 the same engine runs DeepSeek-V4.1-Flash-1017. `./setup-deepseek.sh --model v41` (v1.3.100) installs
zephel01's LDLQ GGUF ([Setup in one command](#setup-in-one-command)); other GGUFs are set up by hand.
[docs/deepseek41/README.md](deepseek41/README.md) has the GGUFs that load, the pack command, a config and the
measurements, and [docs/deepseek41/SPEC.md](deepseek41/SPEC.md) what the model changes against V4. In short:

- **Disk and memory.** nazeshinjite's Q2 GGUF is 366 GB: 153 GB of experts (384 a layer, 9.95 MB each), ~200 GB of
  Engram tables and the dense weights. On an RTX 5090 + 94 GB RAM ~57% of the experts are resident (VRAM ~2,300, a
  60 GB RAM tier ~6,500); the rest and every Engram row (48 a token, 264 bytes each) are read from the GGUF. Keep it
  on the fastest NVMe you have, and leave ~25 GB of RAM to the page cache (`STRATA_GLM_RAM_GB=60` on a 94 GB box).
  60 is for a 94 GB box only: with more RAM give the tier more, or leave the variable unset (sized from the free RAM).
  On a 123 GB box (RTX 5090, GLM-5.3-Flash Maya-S-v2 IQ2_XXS, ~80 GB of experts) 60 left experts on the SSD at long
  contexts; 66 cut the SSD waits from 5-7 to 0.2-2 ms a token and decode went 37.8 -> 50.7 tok/s at 60K, 40.3 -> 49.5
  at 125K and 33.3 -> 42.1 at 250K, with 44 GB or more of memory still available.
- **Speed is the SSD's.** A token that reads no expert from the SSD takes 13-15 ms; each read adds ~3-4 ms at
  3.4 GB/s. With `STRATA_GLM_TAIL_SKIP=3 STRATA_GLM_TAIL_SKIP_DISK=1` (a route's 4th-6th experts left out when they
  are only on disk; KL 0.229 -> 0.240 against the unquantized model) decode is ~28 tok/s, 17.7 without (nazeshinjite's
  Q2 on the 94 GB box, v1.3.29-31; unsloth's UD-IQ2_XXS on a 123 GB box with a 98 GB RAM tier, v1.3.225: 50.5 / 39.8); swe-bench
  coding tasks ran at 51.6 tok/s end to end. Prompts are slower than V4's: the prompt's experts come from the SSD (the
  attention runs batched since v1.3.60).
- **A lighter dense pack** (v1.3.36, optional): `attn_q_b` / `attn_output_a` / `attn_output_b` at Q5_K instead of
  Q8_0 (dense 8.14 -> 6.50 GB, 177 more VRAM expert slots) decodes 10-15% faster for KL 0.242 -> 0.251; see
  [docs/deepseek41/README.md](deepseek41/README.md#a-lighter-dense-pack-q5_k).
- **Start it in a memory-capped scope** (`systemd-run --user --scope -p MemoryMax=88G ...`): the page cache and the
  pinned tier together can push systemd-oomd into killing the desktop session.
- **Speculative decoding** (v1.3.53, opt-in): Lucebox's DSpark drafter for V4.1, set by hand with
  `STRATA_DS4_DSPARK=<file>` (the setup's `--dspark` installs V4 0731's drafter, not this one; Lucebox's V4.1 drafter
  repository is no longer on Hugging Face, v1.3.100), with the n-gram window; the model's own MTP layers are in no GGUF.
- **Images** (v1.3.93, PR #28; ISTA-DASLab's new-format templates from v1.3.105; set up by every V4.1 key from v1.3.277):
  unsloth's mmproj of the checkpoint (1017's or 1214's), `strata-vision` with full-precision attention, and the image
  router bias the pack carries: [docs/SETTINGS.md](SETTINGS.md#images-on-deepseek-v41). Checked on zephel01's 1214 132G,
  unsloth's UD-IQ1_M, AtomicChat's Atomic-IQ2_XXS and the 1017 132G: a newspaper's headline read word for word, its date,
  and a photo described in English and Japanese.
- **1214 or 1017 for review work.** With short thinking the 1214 (`--model v41-1214*`) finds fewer errors than the 1017
  in review / error-finding tasks: on public ProcessBench / BIG-Bench Mistake subsets, across 10 GGUFs of the 1214. It
  is in the weights, not the quantization. For review work use the 1017 (`--model v41`); with the 1214, give it a larger
  `max_tokens` or `reasoning_effort` max.
- **The chat template.** V4.1 packs carry their own template (DeepSeek's, thinking on),
  and the server uses it; `serve/chat_template.jinja` is only the fallback for a pack that has none. The server prints
  the file it loaded at startup (`[abyss] chat template: <path>`).
- **Not yet:** a layer split, conversation slots on disk.

### Every quant of the repo (`--quant list`, trial)

`--model v41-1214-ud` (unsloth's DeepSeek V4.1 Flash 1214 GGUFs) takes every GGUF set of its repo, not only the three
this setup was tested with:

```bash
./setup-deepseek.sh --model v41-1214-ud --quant list                        # the sets: size, shards, verified or not
./setup-deepseek.sh --model v41-1214-ud --quant UD-Q2_K_XL --download-model # any name of that list
```

- `--quant list` reads the repo's file list at the commit the entry is pinned to (Hugging Face's public API, no token
  sent) and prints each set; nothing else is done. **verified** are the quants set up and measured with this version
  (UD-IQ1_M, UD-IQ1_S, UD-IQ2_XXS); the rest are **unverified (beta)**.
- An unverified `--quant` is set up exactly as a verified one - the same pinned commit, every file checked against the
  SHA-256 of the repo's list, the same config - after two things in step 1: a warning (its quality and speed are not
  measured; please report how it runs in an [issue](https://github.com/zephel01/Abyss/issues)), and a check of the
  set's tensor types. The check reads only the shards' headers over HTTP range requests (~6 MB a set) and compares
  every tensor's type with what the engine has kernels for (GPU experts and their gate / up pairs, the CPU lane, the
  dense GEMV, the Engram table's row decoder, what the pack converts). A set outside them is refused with the tensors
  named, before anything is downloaded. Passing the check means the types run, not that the set was tried.
- Step 1 also says how much of the set this PC's VRAM + RAM hold (the Engram table's shard is read from the SSD and not
  counted): under 80%, the experts that do not fit are read from the SSD at every token and a smaller quant suits the
  PC better. A download larger than the free disk space stops before it starts.
- At the pinned commit (2026-12-18, headers only): UD-IQ3_XXS (395 GB), UD-IQ3_S (424 GB), UD-Q2_K_XL (335 GB),
  UD-Q3_K_XL (491 GB), UD-Q4_K_XL (507 GB), Q8_0 (515 GB) and UD-Q8_K_XL (508 GB) pass the header check. Original
  single-file MXFP8 is accepted from v1.3.326; the packer requires exact 264-byte physical rows and refuses ambiguous
  type-43 tables. BF16 (Engram rows of 512 bytes; the engine reads up to 272) is still refused.
  None of them has been run: their weights are 200-306 GB without the Engram table, against 122-165 GB for the verified three.
- A run again without the network uses the checked file list kept beside the files (`.abyss-quant.json`).
  `tools/hf_quants.py --model v41-1214-ud` prints the list and every set's types without setting anything up.

## Qwen3.8-Flash-Next

From v1.3.74 the engine runs Qwen3.8-Flash-Next (llama.cpp's `qwen4exp`) on the fast path (`--glm-pack`), with its
prompt path, verify window and MTP drafter. It is set up by hand; [docs/qwen38/README.md](qwen38/README.md) has the
GGUFs that load, the pack command (`tools/iq_pack.py --fast`), the drafter, a config and the measurements. In short:

- **Our builds:** [16G64G](https://huggingface.co/zephel01/Qwen3.8-Flash-Next-IQ3_M-16G64G-GGUF) (KL 0.083; RTX 5090 at
  32 GB 128.7 tok/s with the MTP drafter, at 16 GB 95.1) and
  [12G32G](https://huggingface.co/zephel01/Qwen3.8-Flash-Next-E448-IQ2_M-12G32G-GGUF) (L448: 448 of 512 experts, 67.5 GB, for a
  12 GB GPU + 32 GB RAM).
- **Other GGUFs**: NVIDIA's NVFP4 checkpoints (v1.3.101, beta) and unsloth's UD 3.1 sets (v1.3.112-v1.3.115), each
  with its numbers in docs/qwen38.
- **Images** (v1.3.277; NVIDIA, one GPU): `--model qwen38` also offers unsloth's `mmproj-BF16.gguf` (0.91 GB, pinned) and
  runs it with `abyss-vision`, as Qwen4-35B-A3B's ([SETTINGS](SETTINGS.md#images-on-the-qwen35--38-moe-models)).
- **Two GPUs** (v1.3.109): see [Several GPUs](#several-gpus). **DGX Spark** (v1.3.113): see
  [NVIDIA DGX Spark](#nvidia-dgx-spark-gb10-arm).
- **The DFlash 2 drafter** (opt-in, v1.3.125): `STRATA_Q4X_DFLASH=<the GGUF>` loads nazeshinjite's Q8_0 GGUF of
  incoai's [DFlash 2](https://huggingface.co/nazeshinjite/Qwen3.8-Flash-Next-DFlash2-GGUF) block drafter (0.65 GB file,
  0.76 GB of VRAM) instead of the MTP layer: five small layers read the model's residual entering layers 6/16/26/36/46
  and propose up to 5 tokens in one pass; the verify window checks them as it checks the MTP drafts.
  `./setup-deepseek.sh --model qwen38 --dflash` downloads it and names it in the config (`--no-dflash`: off). It is
  faster than the MTP layer on code and lists and slower on prose (Japanese most), so it is not the default:

  | 16G64G, RTX 5090 (32 GB), greedy 512 tokens, tok/s | code | list | Japanese prose | swe-style fix |
  | --- | --- | --- | --- | --- |
  | no drafter (n-gram only) | 91.0 | 93.6 | 93.6 | 99.9 |
  | MTP layer (`STRATA_Q4X_MTP`) | 140.2 | 137.2 | **105.7** | 128.2 |
  | DFlash 2 (`STRATA_Q4X_DFLASH`) | **152.3** | **142.1** | 91.9 | 122.0 |

  On 12G32G (L448v2; the card capped at 12 GB, a 20 GB RAM tier in a 28 GB cgroup, 8 CPU threads) the two drafters
  are even: code 58.0 / list 72.6 / Japanese 46.8 / swe 37.9 tok/s with DFlash 2 against 58.5 / 72.6 / 47.9 / 36.7
  with the MTP layer (no drafter: 48.1 / 63.7 / 47.0 / 41.1).
  One GPU only (not with a layer split). `STRATA_Q4X_DFLASH_N` (5, 1-5): drafts a step at most;
  `STRATA_Q4X_DFLASH_PMIN` (0.9): the selector's confidence a draft needs; the walk stops at the first draft below it
  (0.75, the drafter's own default: list 137 against 142; 0.5 slower everywhere). The drafts match a numpy reference
  of the drafter (teacher-forced code: 3.62 of 3.83 drafts kept a step against the reference's 3.59 of 3.79).
  A draft step runs as one CUDA graph (1.14 ms on an RTX 5090, was 1.96); `STRATA_Q4X_DFLASH_GRAPH=0` launches its
  kernels one by one (the same drafts).
  On a PCIe-bound card the two are a tie: an RTX 4090 + 96 GB with the full UD-Q4_K_XL (greedy, a long code generation,
  8K tokens) ran 55.6 tok/s with the MTP layer and 56.4 with DFlash 2, although DFlash 2 kept 86-89% of its drafts
  against MTP's 78% (#39). There decode waits on the experts fetched over PCIe (`vram hit` ~60%, ~20 RAM fetches a
  token): a better drafter yields more tokens a verify window, but each window still pays the same expert fetches.

## Qwen4-35B-A3B (beta)

From this release the engine runs Qwen/Qwen4-35B-A3B (Apache-2.0), Qwen3.8-Flash-Next's architecture (`qwen4exp`) at a
smaller size: 40 layers (30 delta-net, 10 QSA attention), 256 experts (8 a token), hyper-connections, and an n-gram
embedding (PLE) on layer 1 whose 160M-row table is 11.5 GB at IQ4_NL. Images from v1.3.260 (below). The MTP block in unsloth's files can
draft (`STRATA_Q4X_MTP=1`, v1.3.250; setup's default for UD-IQ2_XXS, below); without a drafter the decode drafts from
n-grams.

- **Images** (v1.3.260; NVIDIA, one GPU): setup also offers unsloth's `mmproj-BF16.gguf` (0.90 GB, pinned, kept once
  for every Qwen4 key: unsloth's, ggml-org's, Dark-Frost, LangCohesive) and runs it with `abyss-vision`, Abyss's own
  encoder (the mmproj's `qwen3vl_merger`: Ling-3.2-air's tower with its own merger norm and mean / std 0.5; checked
  against `tools/vision/qwen4v_ref.py`, cosine >= 0.99996 a row). The picture is resized as Qwen's processor does
  (sides multiples of 32, 65,536 pixels at least). The image cells take M-RoPE positions (t, h, w) in the attention,
  the QSA indexer's queries and its compressed keys (a block at its first cell's), and the n-gram table hashes them as
  `<|image_pad|>`, as HF does. RTX 5090: a 640x448 picture (280 image tokens) encodes in 23 ms; shapes, text and a bar
  chart were read right, one or two pictures a message, and greedy answers were the same with no drafter, MTP and
  DFlash 2.
- **The n-gram table stays out of VRAM.** From v1.3.252 it is read into pinned RAM at load where the RAM allows (below);
  otherwise its rows are read from the SSD (direct reads and a row cache), 16 rows a token - keep it on an NVMe. VRAM holds the rest: ~25 GB for UD-Q4_K_XL, ~23 GB for Q4_K_M, ~12 GB for UD-IQ2_XXS (4K
  context). On a smaller GPU the experts that do not fit stay in RAM (not measured yet).
- **unsloth** (`--model qwen4-35b`): a quant is two shards, and shard 2 holds only the table, the same bytes as the
  repo's `engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file`. Setup downloads shard 1 and that one table file (shared by
  every quant), not shard 2. `tools/iq_pack.py` finds the table beside shard 1, or in `../engram/`, and records it in
  the pack's `ple_table.txt`. A pack made from both shards works too.
- **ggml-org** (`--model qwen4-35b-ggml`): three shards a quant (from its 2026-12-07 upload; v1.3.258): shard 1 the keys
  only, shard 2 the table (IQ4_NL at every quant) with most of the experts, shard 3 the rest. `tools/iq_pack.py` reads
  all three, and the engine reads the table's rows from shard 2. (Before, one file a quant: Q5_0 table at Q4_K_M,
  Q8_0 at Q8_0; that upload is gone from the repo, and a pack made from it still runs.)
  The table may be IQ4_NL, Q4_0, Q5_0, Q5_1, Q8_0, BF16 or FP8 (Q4_0 from v1.3.251, e.g. an MXFP4 GGUF with a Q4_0 table).
- **Derivatives** (v1.3.259), the same engine path, checked on an RTX 5090 (32K, 512 greedy tokens, mean of 2):
  - Blackfrost-AI's [Dark-Frost-35B](https://huggingface.co/Blackfrost-AI/Dark-Frost-35B-GGUF) (`--model dark-frost-35b`,
    experimental; agree to the repo's terms on Hugging Face first, setup sends your token): only layer 1's PLE bridge is
    retuned; unsloth's layout (shard 2 the table only, the same rows as unsloth's), Qwen's 12-07 MTP block in shard 1.
    Code n-gram 260.2 / MTP 356.1 / DFlash 2 339.7 tok/s, Japanese 256.1 / 280.0 / 260.3, ~24 GB of VRAM: setup writes
    the MTP block (`--dflash` for DFlash 2).
  - pentacoxian-dev's [LangCohesive v3.7](https://huggingface.co/pentacoxian-dev/Qwen4-35B-A3B-LangCohesive-v3.7-GGUF)
    (`--model langcohesive-35b`): Q4_K_M-Pro, one file with the table (Q5_0) inside and the earlier MTP block. Code
    282.6 / 330.0 / 371.6, Japanese 272.7 / 284.4 / 276.8, ~26 GB: setup writes DFlash 2 (`--mtp` for the block).
    Its IQ3_S-Pro / IQ3_XXS-Pro are not checked.
  - Both read the 4K prompt at full speed (3,651 / 3,691 tok/s), and answered English, Japanese and code questions right.
- **ISTA-DASLab's GSQ-RCO** ([Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF), `--model qwen4-35b-gsq`, v1.3.260): Qwen's weights
  quantized with GSQ and per-tensor allocations (RCO), Qwen's 12-07 MTP block in shard 1. The repo uploads no shard 2:
  the n-gram table is `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` (21.8 GB), which setup downloads and `tools/iq_pack.py`
  finds beside shard 1. Same measurement (n-gram / MTP / DFlash 2, tok/s): IQ3_XXS (the default, 15.5 GB) code
  286.6 / 383.1 / 381.2, Japanese 279.4 / 296.4 / 290.7, ~19 GB of VRAM; IQ2_S (13.4 GB) code 300.4 / 398.2 / 410.7,
  Japanese 288.2 / 309.6 / 307.1, ~17 GB; IQ3_S (16.6 GB) code 281.6 / 337.4 / 312.1, Japanese 276.9 / 301.1 / 295.6,
  ~20 GB. The 4K prompt 3,434-3,533 tok/s. Setup writes the MTP block. Each gave the same tokens with every drafter,
  and read the test pictures right. KL not measured.
- **Qwen4-35B-A3B-ja-clean** (skillbridge's [satost112/Qwen4-35B-A3B-ja-clean](https://huggingface.co/satost112/Qwen4-35B-A3B-ja-clean),
  Apache-2.0; `--model qwen4-35b-ja`, `--quant UD-IQ2_XXS` for ~16 GB; v1.3.261): Qwen4-35B-A3B with 17 tensors retrained
  so that a Japanese answer stays Japanese - the output layer and layers 34-39's attention (`q/k/v/o`) and delta-net
  gate / output projections. The repo has safetensors only; setup downloads the 4 shards that hold those tensors
  (13.0 GB, pinned, SHA-256 checked), unsloth's file of the same quant (`--model qwen4-35b`'s, kept once), and writes
  them over it with `tools/q4_overlay.py` (Q8_0 where unsloth's tensor is quantized; every other tensor's bytes as they
  were, checked). Setup writes MTP and `STRATA_LANG=ja-auto` (above). On skillbridge's 300 Japanese dev questions
  (their settings: thinking off, temperature 0.7, top_p 0.8, top_k 20, presence penalty 1.5, their scorer),
  UD-Q4_K_XL, RTX 5090:

  | | simplified Chinese | any other script | Hangul | kana + English (`インtranet`) |
  |---|---|---|---|---|
  | unsloth UD-Q4_K_XL | 44.0% | 47.3% | 4.3% | 17.3% |
  | unsloth + `ja-auto` | 1.0% | 2.0% | 0.7% | 20.0% |
  | ja-clean | 0.7% | 1.3% | 0% | 1.3% |
  | ja-clean + `ja-auto` | 0.3% | 1.0% | 0% | 1.3% |

  "Kana + English" is their `インtranet` count: a lowercase English word glued to kana or kanji, outside code and the
  question's own words. Their 27 questions that ask for Korean, Chinese or English were answered in that script in
  every row. KL against Qwen's Q8_0 (en / ja / code / md): UD-Q4_K_XL 0.068 / 0.220 / 0.080 / 0.060 (unsloth's
  0.032 / 0.093 / 0.054 / 0.037), UD-IQ2_XXS 0.196 / 0.448 / 0.255 / 0.187 (0.163 / 0.317 / 0.230 / 0.162) - the
  retraining moves the Japanese predictions on purpose, so this is not a quality loss by itself. 32K, 512 greedy tokens,
  mean of 2, n-gram / MTP / DFlash 2: UD-Q4_K_XL code 257.5 / 342.5 / 333.6 tok/s (unsloth's 261.9 / 353.2 / 359.8),
  Japanese 253.8 / 266.4 / 261.2 (252.0 / 269.6 / 268.5), ~28 GB of VRAM; UD-IQ2_XXS code 286.9 / 347.0 / 338.9
  (296.8 / 378.2 / 371.4), Japanese 280.6 / 284.5 / 291.2 (283.9 / 312.5 / 298.7), ~16 GB. The same tokens with every
  drafter (`STRATA_DETERMINISTIC=1`, 4K prompt).
- **AtomicChat's Qwen4-35B-A3B-Uncensored** ([AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF), Apache-2.0;
  `--model qwen4-35b-unc`, v1.3.264): Qwen4-35B-A3B with the refusals edited out by its maker (a projected per-layer edit at
  scale 1.8, v6 shared experts). A quant is 2 shards, shard 2 the table alone (Q4_0 at AD-IQ2_XXS / AD-IQ3_S, Q4_1 at
  AD-IQ4_XS, Q5_0 at AD-Q4_K_M); Q4_1 tables are read from this release. Setup pins the commit and checks sizes and SHA-256.
  The default is AD-IQ4_XS (22.6 GB + a 12.8 GB table); `--quant AD-IQ3_S` / `AD-IQ2_XXS` / `AD-Q4_K_M` (19.6 / 11.6 /
  24.5 GB + the table).
  - **The Repair LoRA**: the repo's output-layer adapter for the v6 GGUFs (rank 8, 4 MB). Abyss has no run-time LoRA, so
    setup adds it into shard 1's `output.weight` with the new `tools/q4_lora_merge.py` (llama.cpp's `--lora` written once)
    under `<quant>-repair/`; `--no-repair` keeps the GGUF as it is (the config named `-norepair`). KL against llama.cpp's
    `--lora`: 0.00006 (the adapter itself moves it 0.0092).
  - KL against llama.cpp (CPU, the same file; English / Japanese / code, 479 tokens each, mean): AD-IQ4_XS 0.024,
    AD-Q4_K_M 0.023, AD-IQ3_S 0.037, AD-IQ2_XXS 0.061. llama.cpp's own CPU against CUDA: 0.026 at AD-IQ3_S, 0.035 at
    AD-IQ2_XXS - that file moves with rounding (unsloth's UD-IQ2_XXS: 0.0074); every dense tensor at Q8_0 still gave 0.042.
  - 32K, 512 greedy tokens, mean of 2, n-gram / MTP (tok/s): AD-IQ4_XS (with Repair) code 262.9 / 300.0, Japanese
    260.1 / 267.2, ~26 GB of VRAM; AD-IQ3_S 268.2 / 295.6, 262.4 / 265.0, ~23 GB; AD-IQ2_XXS 291.4 / 335.6,
    283.4 / 277.8, ~16 GB; AD-Q4_K_M 273.3 / 308.8, 258.4 / 271.1, ~28 GB. The same tokens with and without MTP (md5).
    Setup writes MTP.
- **Agnes-AI's Agnes-3.1-Flash** ([Numaro/Agnes-3.1-Flash-NumaroQ-GGUF](https://huggingface.co/Numaro/Agnes-3.1-Flash-NumaroQ-GGUF), Apache-2.0;
  `--model agnes31-flash`, v1.3.334): the same architecture with 48 layers, and its own image encoder (the repo's BF16 mmproj).
  The default is Q4_K_M (26.0 GB, a 32 GB GPU); `--quant IQ3_S` (18.8 GB) for a 24 GB GPU, `IQ2_XXS` (11.9 GB) for 16 GB, each
  with the same 11.5 GB n-gram table. RTX 5090, 32K, up to 512 greedy tokens, MTP drafts (tok/s, Japanese / chat / code / JSON /
  rewriting a file): Q4_K_M 250-278 / 365 / 450 / 506 / 661; IQ3_S held to 24 GB 246-257 / 298 / 374 / 413 / 488; IQ2_XXS held to
  16 GB 280-283 / 334 / 450 / 476 / 523. The same answers with and without MTP at Q4_K_M. KL to the Q8_0 (3 x 1,199 tokens): 0.031 /
  0.071 / 0.335; IQ2_XXS picks another first token than the Q8_0 38% of the time in Japanese, so take IQ3_S where it fits. Pictures,
  tool calls and Japanese checked on all three. `--quant Q4_K_M-zephel01` is [our own Q4_K_M](https://huggingface.co/zephel01/Agnes-3.1-Flash-GGUF) (38.9 GB with the table, a 32 GB
  GPU), made with a mostly Japanese imatrix: KL 0.029, 266-292 / 349 / 469 / 494 / 625 tok/s, about equal to Numaro's. Qwen4's DFlash 2 drafter gave no gain and is not set up. Not run on an AMD GPU.
- Sampling from the model card: temperature 1.0, top_p 0.95, top_k 20. The chat template's reasoning effort
  (`xhigh` / `high` / `low` / `off`) is passed through.

**The table in RAM** (v1.3.252, `STRATA_Q4X_PLE_RAM`): at load the whole table is read into one page-locked RAM buffer
(11.5 GB for unsloth's IQ4_NL table, about 2.6 s from an NVMe), and every token's, verify window's and prompt chunk's
rows are dequantized from there, so no step waits on an SSD read before layer 1. The same bytes and the same
dequantization: the same tokens. It is on by itself when all of these hold, checked at load before the RAM tier is
sized: the free RAM (MemAvailable) covers the table (its own size, not its file's), the RAM tier's headroom (`STRATA_GLM_RAM_HEADROOM_GB`,
default 6) and every routed expert of the model (the most the RAM tier could want); the table and those experts
stay within 73% of the machine's RAM; and the GPU is not on unified memory. `STRATA_Q4X_PLE_RAM=1` forces it on, `0`
off (the SSD reads, as before). The log's `PLE table ... in RAM` / `(direct reads; RAM: ...)` line says which and why.
If the load fails, the engine falls back to the SSD reads.

Measured on an RTX 5090 (UD-Q4_K_XL, all in VRAM, 512 greedy tokens, decode, median of 3; SSD reads against the
table in RAM; the same tokens, md5, in every pair; the tables above and below were measured with the SSD reads):

| prompt | n-gram tok/s | DFlash 2 tok/s | MTP tok/s |
| --- | ---: | ---: | ---: |
| code | 216.9 -> **241.1** (+11.2%) | 363.3 -> **401.9** (+10.6%) | 305.7 -> 305.1 |
| Japanese | 209.7 -> **233.4** (+11.3%) | 212.1 -> **245.2** (+15.6%) | 253.4 -> 257.8 |
| after a 4K prompt | 214.7 -> **226.9** (+5.7%) | 251.8 -> **264.8** (+5.2%) | 271.0 -> 270.7 |

The 4K prompt itself: about 3,400 -> 4,700 tok/s. The MTP drafter already hid the reads (its next token is known a
draft step ahead), so it gains nothing.

Measured on an RTX 5090 (all in VRAM, a 4K prompt then 512 greedy tokens, decode, median of 3 runs):

| file (the uploads of 2026-12-04) | size | VRAM | decode tok/s | prompt tok/s |
| --- | --- | --- | --- | --- |
| unsloth UD-Q4_K_XL + table | 24.7 + 11.5 GB | ~25 GB | 220.9 | ~3,600 |
| unsloth UD-IQ2_XXS + table | 11.9 + 11.5 GB | ~12 GB | 240.5 | ~3,800 |
| ggml-org Q4_K_M (the earlier one-file upload) | 36.0 GB | ~23 GB | 222.0 | ~3,700 |

**The DFlash 2 drafter** (v1.3.246; on by default where it fits): RadixArk's
[Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (BF16 for SGLang, 0.79 GB; its repo
names no license) proposes up to 7 tokens a step; the target checks them in one window and keeps its own tokens, so the
answer is the same as without it. `--model qwen4-35b` downloads it (pinned commit, size and SHA-256 checked), converts it
to a 0.42 GB Q8_0 GGUF (`tools/q4_dflash2_convert.py`) and sets `STRATA_Q4X_DFLASH` in the config where the file and the
drafter fit in one GPU's VRAM (+~0.5 GB): an NVIDIA GPU, or from v1.3.256 an AMD card with VRAM of its own (an AI PRO
R9700, UD-Q4_K_XL, v1.3.255: code 99.8 -> 118.7 tok/s, Japanese 99.5 -> 100.9; an APU's shared memory is not measured
and stays off); `--no-dflash` takes it out, `--dflash` sets it up on a smaller GPU. From v1.3.256 a DFlash 2 the engine
refuses at load (the attention's shared memory over an older card's limit, VRAM, a file that does not match) hands the
drafting to the model file's MTP block (`STRATA_Q4X_MTP`'s value, else the file's own block) instead of running with no
drafter; the log names the cause on its own line (`dflash: not loaded - ...`). `STRATA_Q4X_DFLASH_FALLBACK=0` keeps
the old behaviour.
Its 5 layers read the target's layers 19-35 (the hyper-connection mix each next layer reads) and attend causally within
the block. The decode cuts each window's width by the drafts' calibrated confidences against the measured window
times, as Qwen3.8-27B's, and skips the drafter while drafted steps are slower than plain ones (the gate Inkling's DSpark
uses, without its early cut; `STRATA_INK_DSPARK_GATE=0` turns it off): Japanese prose keeps ~45% of the drafts against ~80% on code.

Measured on an RTX 5090 (all in VRAM, 512 greedy tokens, decode, median of 3; n-gram drafts alone against the
drafter on top of them; the tokens are the same):

| file | prompt | n-gram tok/s | DFlash 2 tok/s | | drafts kept a DFlash step |
| --- | --- | ---: | ---: | ---: | ---: |
| UD-Q4_K_XL | code (an LRU cache module) | 232.7 | **374.1** | +60.8% | 3.1 |
| UD-Q4_K_XL | after a 4K English prompt | 218.3 | **260.9** | +19.5% | 1.7 |
| UD-Q4_K_XL | Japanese (the four seasons) | 222.4 | 216.3 | -2.8% | 0.6 |
| UD-IQ2_XXS | code | 250.5 | **311.4** | +24.3% | 1.6 |
| UD-IQ2_XXS | after a 4K English prompt | 241.0 | **258.7** | +7.4% | 1.4 |
| UD-IQ2_XXS | Japanese | 257.3 | 253.7 | -1.4% | 0.8 |

(The 4K and Japanese UD-Q4_K_XL rows: base and drafter runs interleaved in one round.) Without the gate Japanese was
-10% (200.2 tok/s). The drafter was trained on the BF16 model, so the 2-bit file keeps about half as many drafts.
Greedy answers are the same tokens with and without it (`STRATA_DETERMINISTIC=1` on the 4K prompt; the normal mode's
CPU-lane timing makes even two n-gram runs part there), and seeded sampling too (code, T 1.0 / top_p 0.95 / top_k 20:
221.6 -> 260.0 tok/s). `STRATA_Q4X_DFLASH_CJK` (0.33): the drafter rests while more than this share of the last 16
tokens are kana / CJK (0: never).  With every expert in VRAM on an NVIDIA card it is 0: the windows got cheaper, and
drafting Japanese under the gate gained 16% there (8 prompts, 276 -> 320 tok/s, the worst -2%).  One GPU only.

v1.3.248: Japanese no longer loses against the n-gram drafts. Before, the CJK rest above never took effect on
this drafter (its GGUF carries no vocab, so the CJK table stayed empty; now it comes from the pack's
`tokenizer/vocab.json`), and while the drafter rested only prompt-lookup repeats that met its share floor ran - 5
windows on the Japanese prompt where the n-gram decode ran 20. Now the repeats go by the window cost table while it
rests (`STRATA_Q4X_DFLASH_NGRAM`, default 1), the drafter's context rows wait and are committed in one pass when it
drafts again, and the token keeps its early boundary and PLE prefetch with the drafter loaded (`STRATA_Q4X_DFLASH_FAST`,
default 1). RTX 5090, 512 greedy tokens, median of 5 rounds interleaved in one job (n-gram / v1.3.246 / now; the 4K
prompt under `STRATA_DETERMINISTIC=1` so every run writes the same answer): UD-Q4_K_XL Japanese 216.3 / 214.9 / 217.7
tok/s, code 225.0 / 358.1 / 367.6, 4K 209.0 / 230.4 / 226.7; UD-IQ2_XXS Japanese 252.1 / 238.2 / 254.6, code 236.0 /
292.5 / 290.4, 4K 236.3 / 254.1 / 250.6. The same tokens in all three (md5).

**The MTP block as the drafter** (v1.3.250): the model's own next-token block (`blk.40`: the token's embedding and the
final residual into `eh_proj`, one gated-attention + MoE layer with its hyper-connections, the final mixer, the trunk's
head) drafts up to 5 tokens a step, each step from the one before; the target checks them in one window and keeps its
own tokens. `STRATA_Q4X_MTP` takes:

- `1` (or `own`): the block in the model's GGUF - unsloth's UD files carry it (UD-Q4_K_XL Q5_K 0.65 GB, UD-IQ2_XXS Q4_K
  0.54 GB in VRAM), nothing to download. Setup writes it for UD-IQ2_XXS on one NVIDIA GPU (and leaves DFlash 2 out:
  the engine runs one drafter); `./setup-deepseek.sh --model qwen4-35b --mtp` writes it for UD-Q4_K_XL too, `--no-mtp`
  or `--dflash` keep it off (DFlash 2 where it fits).
- `<a .gguf file>`: a separate MTP GGUF, e.g. ggml-org's `mtp-Qwen4-35B-A3B-Q8_0.gguf` (0.96 GB in VRAM) for ggml-org's
  model files, which have no block: `hf download ggml-org/Qwen4-35B-A3B-GGUF mtp-Qwen4-35B-A3B-Q8_0.gguf --local-dir
  ../Abyss-data/models/ggml-org/Qwen4-35B-A3B-GGUF`, then `STRATA_Q4X_MTP=<that file>`. It drafts as the in-file block
  does (UD-IQ2_XXS code 295 against 289 tok/s, one run each).
- `<a directory>`: Qwen3.8-Flash-Next's runtime files, as before.

The block in unsloth's files is Qwen's updated one since 2026-12-07 ("Update MTP weights (1207)"; setup v1.3.258
downloads it, the trunk is as before; a file downloaded earlier is kept and still runs). The tables below were measured
with the earlier block. v1.3.258 on an RTX 5090 with the new block (UD-Q4_K_XL, 32K context, 512 greedy tokens, median
of 3 rounds interleaved with v1.3.255 / v1.3.256, the same tokens in every run, md5; other prompts than the tables'):
code n-gram 266.0 / DFlash 2 364.2 / MTP 355.3 tok/s (81.1% of the drafts kept), Japanese DFlash 2 269.8 / MTP 272.6.

`STRATA_Q4X_MTP_VOCAB=<int32 token ids>` (optional) computes the drafts' logits over those rows of the head only (a
token outside can never be drafted; the verify window still decides every token): the head's 248K rows are ~0.26 ms of a
0.7-1.2 ms draft (RTX 5090). Qwen3.8-Flash-Next's `draft_vocab.bin` (106K ids, the same tokenizer) works. The block's attention
reads every cached position (dense: the checkpoint's QSA indexer is not used).

`STRATA_Q4X_MTP_PREFIX=<rows>` / `STRATA_Q4X_MTP_PREFIX_BACK=<tokens>`: a draft computes only the first `<rows>` rows of
the head while none of the text's last `<tokens>` tokens (default 32) lies past them, else the whole head - so a text in
a script whose words are late in the vocabulary keeps its drafts. The verify window decides every token either way. On AMD
the default is 131072 rows (the 248,320-token vocabulary), on NVIDIA off (not measured); `0`: always the whole head. Not
used with `STRATA_Q4X_MTP_VOCAB`. Radeon AI PRO R9700, 300 greedy tokens through the server, the same text: English and
code +3 to +5%, Japanese, Chinese, Korean, Russian, Arabic, Thai, German, French and Vietnamese the same or up to 1% faster.

Measured on an RTX 5090 (512 greedy tokens, decode, median of 5 rounds interleaved in one job; the 4K prompt under
`STRATA_DETERMINISTIC=1`; the same tokens in every column, md5). MTP+v = with Qwen3.8-Flash-Next's `draft_vocab.bin`:

| file | prompt | n-gram | DFlash 2 | MTP | MTP+v | MTP+v, `STRATA_DS4_DSPARK_K=2` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| UD-Q4_K_XL | Japanese | 217.3 | 226.4 | 253.9 | 264.3 | **264.9** |
| UD-Q4_K_XL | code | 223.0 | **359.4** | 305.7 | 307.9 | 317.9 |
| UD-Q4_K_XL | after a 4K prompt | 205.3 | 225.0 | 238.6 | 245.3 | **246.5** |
| UD-IQ2_XXS | Japanese | 236.1 | 246.8 | 264.9 | 274.2 | **277.1** |
| UD-IQ2_XXS | code | 237.6 | 289.8 | 293.1 | **301.3** | 295.5 |
| UD-IQ2_XXS | after a 4K prompt | 236.9 | 259.5 | 282.1 | 289.8 | **296.3** |
| UD-Q4_K_XL, `STRATA_GLM_VRAM_GB=16` (median of 3) | Japanese | 204.6 | 206.7 | 216.3 | 236.0 | **238.4** |
| the same | code | 189.8 | **279.2** | 248.4 | 255.6 | 254.4 |
| the same | after a 4K prompt | **101.8** | 87.1 | 93.7 | 92.0 | 94.6 |

**Which drafter** (RTX 5090, all in VRAM unless held, 512 greedy tokens, decode, median of 5 rounds - the table above;
the 16 GB rows median of 3):

| GPU / file | Japanese | long documents (after a 4K prompt) | code | setup writes |
| --- | --- | --- | --- | --- |
| 32 GB GPU + UD-Q4_K_XL | MTP (264.9 against DFlash 2's 226.4) | MTP (246.5 against 225.0) | DFlash 2 (359.4 against 317.9) | DFlash 2 (`--mtp`: MTP) |
| UD-IQ2_XXS (16 GB GPU) | MTP (277.1 against 246.8) | MTP (296.3 against 259.5) | MTP (301.3 against 289.8) | MTP |
| UD-Q4_K_XL held to 16 GB of VRAM | MTP (238.4 against 206.7) | n-gram alone (101.8; MTP 94.6, DFlash 2 87.1) | DFlash 2 (279.2 against 255.6) | - (not set up there: DFlash 2 / MTP by flag) |

The MTP numbers in this table are its best setting (with `STRATA_Q4X_MTP_VOCAB` = Qwen3.8-Flash-Next's
`draft_vocab.bin`, and `STRATA_DS4_DSPARK_K=2` where that was faster). Setup writes plain `STRATA_Q4X_MTP=1` (no subset
file ships with Qwen4): UD-Q4_K_XL 253.9 / 238.6 / 305.7 tok/s (Japanese / 4K / code), UD-IQ2_XXS 264.9 / 282.1 /
293.1 - still ahead of DFlash 2 except UD-Q4_K_XL code. The MTP block takes +0.56-0.66 GB of VRAM.

The MTP block's drafts are accepted 80-90% on all three prompts and both files (DFlash 2: 79% on code, 51-62% on
Japanese / the 4K prompt, and less on the 2-bit file, which it was not trained on); a DFlash 2 step keeps more drafts on
code (2.4 against 1.3 on UD-Q4_K_XL), which is where it stays ahead. With the experts partly in RAM (16 GB) the 4K
prompt's windows cost more than they give back with either drafter. Seeded sampling keeps its tokens too (code, T 1.0 /
top_p 0.95 / top_k 20: 216.9 -> 268.0 tok/s, 281.0 with the subset). The drafts follow a numpy reference of the block
(the HF formula, `ref/qwen4.py`'s pieces): the same top token at 15 of 16 draft steps, KL 0.0001-0.03 (one 0.33 at a
near tie). The VRAM it takes (measured peak): +660 MiB (UD-Q4_K_XL), +558 MiB (UD-IQ2_XXS), +170 MiB more with the subset; one GPU, the model's last part.

Checked against a numpy reference of the model (`ref/qwen4.py`) on UD-Q4_K_XL: layer by layer the two agree to 1-2%.
Where they part, the cause is an expert choice: two experts near rank 8 with router scores within ~0.01 of each other.
English and Japanese chat answers are right on all three files.

```sh
./setup-deepseek.sh --model qwen4-35b --download-model                       # UD-Q4_K_XL (25.1 GB) + the table (11.5 GB)
./setup-deepseek.sh --model qwen4-35b --quant UD-IQ2_XXS --download-model    # UD-IQ2_XXS (11.9 GB) + the table
./setup-deepseek.sh --model qwen4-35b-ggml --download-model                  # ggml-org Q4_K_M (32.9 GB, 3 shards)
./setup-deepseek.sh --model dark-frost-35b --download-model                  # Dark-Frost-35B UD-IQ4_XS (20.5 GB + its 11.5 GB table)
./setup-deepseek.sh --model langcohesive-35b --download-model                # LangCohesive v3.7 Q4_K_M-Pro (36.6 GB, the table inside)
./setup-deepseek.sh --model qwen4-35b-gsq --download-model                   # ISTA-DASLab GSQ-RCO IQ3_XXS (15.5 GB) + the Q8_0 table (21.8 GB); --quant IQ2_S / IQ3_S
./setup-deepseek.sh --model qwen4-35b-ja --download-model                    # ja-clean UD-Q4_K_XL (unsloth's file + ja-clean's 13.0 GB written over it); --quant UD-IQ2_XXS
./setup-deepseek.sh --model qwen4-35b-unc --download-model                   # AtomicChat Uncensored AD-IQ4_XS (22.6 GB) + its table (12.8 GB), the Repair LoRA merged; --quant AD-IQ3_S / AD-IQ2_XXS / AD-Q4_K_M, --no-repair
./setup-deepseek.sh --model agnes31-flash --download-model                   # Agnes-3.1-Flash, Numaro's Q4_K_M (26.0 GB) + the table (11.5 GB); --quant IQ3_S / IQ2_XXS
./setup-deepseek.sh --model agnes31-pro --download-model                     # Agnes-3.1-Pro by the PC's size: Me-Daniel's 67G (96.7 GB) or our Q4_K_M (114.3 GB), + the DFlash 2 drafter (1.2 GB); --quant 67G / Q4_K_M
```

**RadixArk's NVFP4 checkpoint** (v1.3.249): [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)
(NVIDIA ModelOpt: routed experts NVFP4, the n-gram table FP8, the rest BF16; safetensors for SGLang / vLLM) becomes a
two-shard GGUF with `tools/q4_nvfp4_convert.py`, without llama.cpp or torch and without quantizing the experts again:
their FP4 codes and FP8 block scales are moved into ggml's NVFP4 blocks (read back, they equal the checkpoint's bit for
bit), and the table stays FP8 (20.5 GB on the SSD; a row read is still one 4 KiB page, as at IQ4_NL). The shared expert
and the output head are written Q8_0 (the engine's kernels there take quantized weights; the bytes equal ggml-org's Q8_0
file's); `--dense=q8_0` also writes the attention, delta-net and n-gram projections Q8_0 (ggml-org's Q8_0 types). The
keys and the tokenizer come from ggml-org's Q8_0 GGUF (`--meta`). The vision tower and the MTP block are not written.

```sh
hf download RadixArk/Qwen4-35B-A3B-NVFP4 --revision 7d83fac3c8f038eebf69d6373e332853fb5001a7 \
  --local-dir ../Abyss-data/models/RadixArk/Qwen4-35B-A3B-NVFP4                    # 46.9 GB, 11 safetensors files
./setup-deepseek.sh --model qwen4-35b-ggml --quant Q8_0 --download-model          # the --meta files (49.0 GB, 3 shards)
.venv/bin/python tools/q4_nvfp4_convert.py ../Abyss-data/models/RadixArk/Qwen4-35B-A3B-NVFP4 \
  ../Abyss-data/models/RadixArk/Qwen4-35B-A3B-NVFP4-GGUF-q8dense --dense=q8_0 \
  --meta=../Abyss-data/models/ggml-org/Qwen4-35B-A3B-GGUF/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf     # 22.0 GB + the 20.5 GB table; shard 1, the rest found beside it
.venv/bin/python tools/iq_pack.py --fast \
  --gguf ../Abyss-data/models/RadixArk/Qwen4-35B-A3B-NVFP4-GGUF-q8dense/Qwen4-35B-A3B-NVFP4-00001-of-00002.gguf \
  --out ../Abyss-data/models/RadixArk/Qwen4-35B-A3B-NVFP4-GGUF-q8dense/pack-fast
```

Leave out `--dense=q8_0` for the BF16 dense layers (23.2 GB + the table; 3.80 GB of dense weights in VRAM against
2.27 GB). Run the pack as any other (`--glm-pack`; the DFlash 2 drafter works with it, `STRATA_Q4X_DFLASH`). Prompts
take the experts on Abyss's own int8 GEMM (exact, as decode), not MMQ.

**Where it pays: a 16 GB GPU, not a 32 GB one.** RTX 5090, iGPU off, 512 greedy tokens, decode tok/s, n-gram drafts /
DFlash 2, the three files interleaved in one job (the 4K prompt under `STRATA_DETERMINISTIC=1`):

| file | Japanese | code | after a 4K prompt | 4K prompt tok/s | KL vs Q8_0 |
| --- | ---: | ---: | ---: | ---: | ---: |
| *32 GB (median of 5)* | | | | | |
| unsloth UD-Q4_K_XL | **222.7 / 232.9** | **228.8 / 360.4** | **210.6 / 222.1** | 2,898 | **0.047** |
| NVFP4, BF16 dense | 179.1 / 182.1 | 176.3 / 245.2 | 182.7 / 230.4 | 3,452 | 0.063 |
| NVFP4, `--dense=q8_0` | 210.1 / 209.1 | 209.0 / 276.3 | 203.8 / 242.8 | **3,489** | 0.072 |
| *held to 16 GB, `STRATA_GLM_VRAM_GB=16` (median of 3)* | | | | | |
| unsloth UD-Q4_K_XL | 206.4 / 210.2 | 192.3 / **273.9** | 101.3 / 87.0 | | |
| NVFP4, BF16 dense | 177.4 / 179.4 | 176.8 / 232.9 | 103.7 / 96.1 | | |
| NVFP4, `--dense=q8_0` | **210.5 / 211.7** | **209.2** / 266.6 | **128.4 / 109.5** | | |

KL: against ggml-org's Q8_0 (llama.cpp's dump), English / Japanese / code / Markdown texts of 512 tokens each, the
mean of the four; the same top token 92.9% / 90.7% / 90.4%. On a 32 GB card UD-Q4_K_XL is both faster and closer to
Q8_0: keep it there. The NVFP4 experts are smaller (1.69 MB each), so more of them fit in 16 GB: after a 4K prompt the
Q8_0-dense file decodes 128.4 against 101.3 tok/s (+27%). The DFlash 2 drafter keeps fewer drafts on the NVFP4 files
(2.6 tokens a step on code against UD-Q4_K_XL's 4.0). For context, SGLang on the same 5090 with the same checkpoint
and prompts decodes 184-187 tok/s without a drafter (median of 5), about the BF16-dense file's speed here. With and
without the drafter the tokens are the same (md5).

## Ornith-1.5-122B

From v1.3.46 the engine also runs [Ornith-1.5-122B](https://huggingface.co/unsloth/Ornith-1.5-122B-GGUF), a
Qwen3.5-MoE model (llama.cpp's `qwen35moe`): 36 gated delta-net layers and 12 full-attention layers, 256 experts a
layer with 8 routed and a gated shared expert, a plain residual. `./setup-deepseek.sh --model ornith` (v1.3.100) installs zephel01's IQ3_XXS-B for a 16 GB GPU +
64 GB RAM; other GGUFs are set up by hand. [docs/ornith/README.md](ornith/README.md) has the GGUF, the pack command, a config and the measurements. In short:

- **Memory.** unsloth's UD-Q4_K_XL is 79.7 GB: 70.4 GB of experts (256 x 48, 3072 x 1024, IQ4_XS-Q6_K) and 5.4 GB of
  Q8_0 dense weights that stay on the GPU. A 32 GB card holds ~25 GB of experts; a 60 GB RAM tier the rest, so on a
  94 GB box decode reads nothing from the SSD.
- **Speed.** AI PRO R9700 + 8060S lane: decode 23-25 ms a token (41-43 tok/s; the CPU lane instead of the iGPU:
  30 ms), a 575-token prompt at 359 tok/s through the batched path. KL 0.024 against llama.cpp over 559 positions - llama.cpp's own CPU and HIP backends differ by
  0.027-0.029 on this model.
- **Speculative decoding.** The n-gram drafts run through the verify window (one draft a window by default,
  `STRATA_DS4_SPEC=<k>` more): a copy task 57 tok/s with one, 76 with three. The GGUF's NextN block drafts too once
  its experts are repacked (`tools/nextn_pack.py`, `STRATA_GLM_MTP_GGUF`): code 59 tok/s, prose 50, the copy task 85
  (without the iGPU: code 36 -> 42, prose 33 -> 39).
- **NVIDIA:** on an RTX 5090, IQ3_XXS-B decodes at 116 tok/s with its NextN drafter (75% accepted, v1.3.100); with a
  1.45 GB expert pool (issue #23's 8 GB card) prompts ran at 356 tok/s (2K) and decode at 45.5 (v1.3.82).
- **Small VRAM:** `--kv q4_0` (or `k8v4`, `int8`) shrinks the attention cache to 28% (41%, 53%) of fp16 and gives the
  rest to the expert pool (v1.3.134, #44): Ornith-1.5-397B at a 128K context starts on a 16 GB card. See `--kv` in Settings.
- **Not yet:** images; the expert kernels are not yet tuned for its shapes. Conversation slots came in v1.3.155
  (`STRATA_GLM_SLOTS`), a layer split across GPUs in v1.3.194 (it runs without drafts).

## Qwen3.8-27B (dense)

From v1.3.138 the engine runs [Qwen3.8-27B](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF), a dense Qwen3.5
(llama.cpp's `qwen35`): 48 gated delta-net layers and 16 full-attention layers (24 query heads, 4 KV heads), a dense
SwiGLU FFN (5120 -> 17408) in every layer, no experts, and a NextN block that drafts.
`./setup-deepseek.sh --model qwen38-27b` installs unsloth's UD-Q4_K_XL and makes the pack (`tools/iq_pack.py --gguf
<file> --out <dir>/pack`, every tensor as stored).

- **Memory.** On a 24 GB+ GPU the whole file is in VRAM (one GPU). With the NextN drafter, F16 KV and a 4K
  prompt the engine takes 19.0 GB at an 8K context, 20.7 GB at 32K, 22.8 GB at 64K and ~27.7 GB at 128K (RTX 5090
  with VRAM held back). The setup writes 32K on a 24 GB card (64K ran with nothing else on the card), 128K on a 32 GB
  one, and stops on a GPU under ~21 GB. With less VRAM free the prompt path takes a smaller buffer (24 GB free, 32K
  and 64K: a 4K prompt still at ~2,500 tok/s, decode 130 tok/s); when even that does not fit, the engine stops at the
  start or at the first prompt ("did not allocate"). `--kv int8` halves the attention cache.
- **12-20 GB GPUs (v1.3.140).** Every layer keeps its first FFN rows in VRAM and the rest in pinned RAM; in decode and the
  verify window the GPU computes its rows while the CPU computes the others (the hidden state is the only thing that
  crosses PCIe), and the CPU's answer is added. Between prompts the prompt path's idle buffers hold whole layers' FFN
  (1-1.6 GB), given back at the start of a prompt (v1.3.142: only the layers the prompt's buffers reached are uploaded
  again). The setup needs 32 GB of RAM for it and writes the context the GPU holds. A pack without experts loads the
  engine's GPU kernels as they are first used (CUDA's lazy loading; ~350 MB less VRAM than loading them all at the start).
- **8 GB GPUs (v1.3.142).** When even every FFN row in RAM leaves too little VRAM for the prompt path, the head
  (`output.weight`, 1 GB) keeps only its first rows in VRAM and the CPU computes the rest while the GPU computes its
  own (in the token, the drafts and the verify window). The setup writes 8K for a GPU of 8-11 GB and warns under 9 GB
  to keep other programs off it (~0.2 GB to spare). `STRATA_Q35D_HEAD_ROWS=<n>` forces a split (tests).
  RTX 5090 capped, 4K prompt + 512 tokens, median of 3 (llama.cpp: -ub 4096 prompt, the best -ngl for decode):

  | VRAM | decode, NextN drafter | decode, no drafter | prompt | llama.cpp decode / prompt |
  |---|---|---|---|---|
  | 8 GB | 15.5 | 8.4 | 642 | 8.0 / 1,121 (default -ub: 309) |
  | 12 GB | 28.4 | 14.1 | 1,525 | 13.9 / 1,525 |
  | 16 GB | 71.0 | 45.2 | 2,143 | 38.4 / 2,395 |
  | 20 GB | (all in VRAM) | 72.4 | 3,100 | 72.4 / 3,585 |

  KL against llama.cpp with the head split: 0.0025 (token path) / 0.0020 (prompt path) / 0.0034 (verify window), as
  with the whole head in VRAM.
  `STRATA_Q35D_SPLIT=0`: whole layers on the CPU instead of rows (the A/B; 16 GB no drafter 22.2 against 42.2).
- **Quality.** The same token ids as llama.cpp; KL against llama.cpp 0.0025 (one token at a time) and 0.0019 (the
  prompt path) over 3,071 positions of English, Japanese and code; the first 212 greedy tokens of a 4K chat equal
  llama.cpp's.
- **Speed.** RTX 5090, 4K prompt + 512 tokens, median of 3: decode 131.6 tok/s with the NextN drafter (82% of drafts
  accepted), 72.7 without; llama.cpp 72.1. Prompts 2,538 tok/s in v1.3.141 (llama.cpp 3,463 / 3,585 with -ub 4096);
  from v1.3.142 3,100 tok/s (see below).
- **Prompt attention on tensor cores (v1.3.142, the default).** The 16 attention layers' prompt attention runs on
  tensor cores for each KV head's group of 6 query heads (FP16 operands, F32 sums), and the delta-net scan loads the
  next row while it computes this one: a 4K prompt 1,570 -> 1,313 ms with the whole file in VRAM (attention 0.072 ->
  0.019 ms a token). KL against llama.cpp on the prompt path 0.00196 (the F32 kernel: 0.00193); the outputs are not
  bit-identical to v1.3.141's on the prompt path. `STRATA_Q35_PATTN=1` brings back the F32 kernel (v1.3.141's results
  exactly); `=2` also uses the new kernel on the MoE qwen35 models (Ornith, Qwen3.8-Flash-Next, MiniCPM-o 5.5: AMD's
  default; on NVIDIA, off).
- **Every file of unsloth's repo.** The GPU kernels, the prompt path and the CPU lane (12-20 GB / 8 GB GPUs) read
  every type the files use: Q4_0 / Q4_1 rows, BF16 FFN rows (UD-Q8_K_XL, BF16), the i-quants (IQ1_S / IQ1_M / IQ2 /
  IQ3) and Q2_K projections on the prompt path (FP16 products where MMQ lacks the type, per layer). Measured on an RTX 5090 (all in VRAM / 12 GB / 8 GB, decode tok/s with the drafter): UD-IQ2_XXS 114 / 117 / 81, UD-IQ3_XXS 141 / 140 / 27, UD-Q4_K_XL 133 / 30 / 17, UD-Q6_K 110 / 19 / 13, Q8_0 108 / 12 / 11; KL vs llama.cpp on the same file 0.0005-0.0025. BF16 rows on the CPU lane are still slow (12 GB and less).
- **The separate NextN block.** A file without blk.64 takes the one in `MTP/` beside it (unsloth's
  `mtp-Qwen3.8-27B-Q4_0.gguf`); `STRATA_GLM_MTP_GGUF=<file>` names another (also for a file that has its own),
  `STRATA_GLM_NO_MTP=1` drafts nothing. The separate block drafts as well as a file's own (UD-Q4_K_XL: 133.0 vs 133.4 tok/s, 82% vs 83% accepted), and greedy answers with drafts equal the ones without (`STRATA_DETERMINISTIC=1`, same chunk size).
- **DFlash 2 drafter (v1.3.171).** With `STRATA_Q35_DFLASH=<file>` (the setup writes it where it fits) z-lab's
  [Qwen3.8-27B-DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2-GGUF) block drafter (5 layers over the target's
  layers 6/20/34/48/62, Q4_K_M 1.14 GB, ~1.4 GB of VRAM) proposes up to 7 tokens a step beside the NextN block; each step
  takes the drafter of the higher measured tokens a ms (10 steps taking turns at the start, then trials of the other one),
  DFlash 2's width is cut by its confidences against the measured window times, and copy drafts still go first. While
  the answer is CJK prose (a third of its recent pieces kana / ideographs) the NextN block drafts and DFlash 2 keeps only
  its newest 256 context rows. Every draft is verified: the output is the one without drafts (deterministic md5 equal).
  RTX 5090, decode tok/s, median of 3 (ja / en / code / think: 128K context, 1,200 tokens; edit / swe-bench: 16K, 512):

  | file | ja | en | code | think | edit | swe-bench |
  |---|---|---|---|---|---|---|
  | L-Q4_0, v1.3.170 | 121.2 | 128.8 | 185.6 | 135.1 | 292.0 | 309.3 |
  | L-Q4_0, DFlash 2 | 121.4 | 132.3 | **231.3** | **162.5** | 306.8 | 318.8 |
  | UD-Q4_K_XL, v1.3.170 | 100.6 | 109.0 | 158.4 | 128.0 | 227.1 | 153.1 |
  | UD-Q4_K_XL, DFlash 2 | 100.9 | 114.4 | **194.1** | **158.1** | 239.5 | **173.6** |

  Tokens a verify step: code 3.29 -> 4.90 (L-Q4_0), 3.47 -> 5.15 (UD-Q4_K_XL). VRAM capped at 24 GB (32K context, 512
  tokens): code 179.1 -> 222.1 / 163.6 -> 202.6, edit 290.9 -> 307.1 / 229.0 -> 240.5, Japanese the same; short English
  answers on L-Q4_0 -0.9% (132.2 -> 131.0, median of 3: DFlash 2 and the NextN block are within a few % there, and the
  trials cost). It needs the whole file in VRAM beside
  it: when the FFN would not fit (a 16 GB card: its rows would push 1.3 GB more FFN to RAM, -22 to -37%) the engine drops
  it at the start ("dflash: dropped"; `STRATA_Q35_DFLASH_KEEP=1` keeps it). One NVIDIA GPU (not with a layer split; AMD
  untested). `STRATA_Q35_DFLASH_PICK=1` / `2`: always DFlash 2 / always the NextN block (A/B).
- **Images.** With the `vision` entry (the setup writes it) the model reads pictures: OpenAI `image_url` items and
  Anthropic `image` blocks; the picture's rows take their 2-D grid positions (interleaved M-RoPE, the sections from
  the GGUF) and the text after them continues from there. A picture takes about 0.3-0.6 s (225-300 rows). Text-only requests are unchanged (the same tokens
  as before). Settings: [docs/SETTINGS.md](SETTINGS.md#images-on-qwen38-27b).
- **Not yet:** a layer split over several GPUs, AMD (it compiles; untested), images on AMD. (From v1.3.277 Qwen3.8-Flash-Next
  and the MoE qwen35 models Qwen3.5-122B-A10B, Ornith-1.5-35B-A3B and Cyber-Tiel read images with `abyss-vision`:
  [SETTINGS](SETTINGS.md#images-on-the-qwen35--38-moe-models); Ornith-1.5-122B is not checked.)

## Ternary Bonsai 2.5 27B (beta)

The engine runs prism-ml's [Ternary-Bonsai-2.5-27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF)
(Apache-2.0): Qwen3.8-27B (the dense `qwen35`, as [Qwen3.8-27B](#qwen38-27b-dense)) with ternary weights (-1 / 0 / 1, one FP16
scale per 128) stored in a blockwise Hadamard basis. Two files hold the same weights: `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf`
(6.23 GB, PTQ1_0 - five trits a byte - with the MTP block) and `Ternary-Bonsai-2.5-27B-Q2_0.gguf` (7.67 GB, Q2_0, no MTP block).
`./setup-deepseek.sh --model bonsai27b` installs the PTQ1_0 file (`--quant Q2_0` the other) and makes the pack. Images too
from v1.3.277 (the repo's BF16 mmproj - the same tensors as Qwen3.8-27B's, unquantized: [SETTINGS](SETTINGS.md#images-on-qwen38-27b)).

- **How it runs.** The GGUF's `prism.hadamard.*` keys say which weights are rotated (401 of them: every projection, the FFN
  and the head; 1,024-value blocks, sign vectors for the widths 5,120 / 6,144 / 17,408). The engine rotates each activation
  before its product (`x' = H (S . x)`, plus the grouped order of the delta-net output for `ssm_out`), restores the
  embedding row after the lookup, and rotates the F32 `ssm_alpha` / `ssm_beta` rows once at load. The transform is exact
  in FP32 (the 1/32 scale is a power of two) and is fused with the q8_1 quantization the products read. The token path,
  the prompt path (own int8 GEMM for PTQ1_0 / Q2_0), the verify window and the CPU lane (FFN rows in RAM) all do it.
  The MTP block (`blk.64`, Q4_0) is not rotated and drafts through the NextN path.
- **Quality.** The two files decode to the same ternary weights (all 26.9 billion values, scales and F32 tensors
  compared; `recipes/bonsai27b/cmp_formats.py`) and give the same logits on the token path (KL 0.000000 over 3,071
  positions of English, Japanese and code). The prompt path against the token path: KL 0.00015, the same top token
  99.4%. Against Qwen3.8-27B Q8_0 on the same positions: KL 0.405, the same top token 75.6%, nll 2.021 against 1.671
  (unsloth's UD-Q4_K_XL: KL 0.0067, 96.4%). The model card reports near-FP16 task scores; KL against the base model
  measures how far the fine-tuned ternary model is from it, not task quality. Greedy answers in English, Japanese, code,
  a tool call and with reasoning on are correct.
- **Speed** (RTX 5090, iGPU off, 4K prompt + 512 tokens, median of 3; `bench/bonsai/speed.txt`):

  | file | decode, MTP | decode, no drafter | prompt tok/s | peak VRAM |
  |---|---|---|---|---|
  | PTQ1_0 | **185.3** (82% accepted) | 125.5 | 3,162 | 11.8 GB |
  | Q2_0 | (no MTP block) | 130.6 | 3,313 | 13.0 GB |
  | Qwen3.8-27B UD-Q4_K_XL (for scale) | 137.4 | 76.8 | 3,105 | 21.5 GB |
  | PTQ1_0 capped at 12 GB | 185.7 | | 3,154 | 8.8 GB |
  | PTQ1_0 capped at 8 GB | 178.6 | 125.4 | 3,069 | 7.5 GB |
  | UD-Q4_K_XL capped at 12 / 8 GB | 28.0 / 15.6 | | 1,479 / 638 | |

  The peak VRAM uncapped includes the prompt path's buffer, which the engine sizes from the free VRAM. prism-ml's card
  (their own llama.cpp fork, RTX 5090): ~163-174 tok/s without drafts, 305 with 3 MTP drafts, 2K prompts ~4,200 tok/s. The
  engine's ternary GEMV is still slower than theirs (about 8.3 ms a token on the token path, decoding the trits in
  registers); faster kernels are the next step.
- **Memory.** The GPU size a context needs with the whole file in VRAM (PTQ1_0, MTP on, F16 KV, a 4K prompt; RTX 5090
  capped): 8 GB at 8K, 9.5 GB at 32K, 12 GB at 64K, 16 GB at 128K (decode 179-187 tok/s at each, only one layer's last
  1,024 FFN rows on the CPU). The setup writes the longest of these the GPU holds (Q2_0: +1.4 GB). Below that the engine
  keeps FFN rows of many layers in RAM and computes them on the CPU (the CPU lane reads PTQ1_0, and rotates its part of the
  down input itself): it runs, but slowly - 30.5 tok/s at 32K on 9 GB, 64.8 at 64K on 11 GB. KV on demand lends the
  unused part of a 128K cache to the FFN until the context grows. Long prompts (uncapped): 32K at 3,005 tok/s then decode
  127.2, 64K at 2,634 then 88.2 (74.5 without MTP).
- **Not yet:** images (no projector file in the repo), AMD (it compiles; untested), a layer split over several GPUs, the
  DFlash 2 drafter (Qwen3.8-27B's: not tried with this model). The Q2_0 file drafts nothing (n-gram drafts only).

## Loyal 6GB (beta)

The engine runs LoyalAI's [Loyal 6GB](https://huggingface.co/LoyalAI/loyal-6gb) (Apache-2.0, "the first checkpoint"):
Qwen3.8-27B fine-tuned with ternary weights in a blockwise Hadamard basis, as [Ternary Bonsai](#ternary-bonsai-25-27b-beta),
in one file, `loyal-6gb.gguf` (6.16 GB). `./setup-deepseek.sh --model loyal6gb` installs it (pinned to commit `0508997e`),
writes a PTQ1_0 copy beside it, makes the pack from that copy and sets up the draft block. Text only.

- **How it differs from Ternary Bonsai.** The ternary weights are ggml's TQ1_0 (256 values in 54 bytes), not PTQ1_0.
  Both hold the same thing - five trits a byte, an FP16 scale - in another order, so `tools/tq1_repack.py` rewrites each
  TQ1_0 block as two PTQ1_0 blocks with the same scale (lossless: the same floats, bit for bit,
  `tools/test_tq1_repack.py`; 6.16 -> 6.35 GB, about 1.5 minutes) and every PTQ1_0 path of the engine reads them. The
  sign mode is `explicit-post`: the signs come after the Hadamard (`x' = S . (H x)`, the model's llama.cpp patch), and
  the engine applies them there on the token path, the prompt path, the verify window and the CPU lane; the F32
  `ssm_alpha` / `ssm_beta` rows (F16 in the file, widened at load) get the same transform once at load. The head
  (Q3_K) and the embedding (Q2_K) are not rotated. The file's header names a NextN layer, but it holds none: the engine
  drafts with Qwen3.8-27B's NextN block (unsloth's `MTP/mtp-Qwen3.8-27B-Q4_0.gguf`, 1.37 GB on disk, 254 MB of it in VRAM).
- **Quality.** No llama.cpp with the model's patch was run here. The prompt path against the token path: KL 0.00023, the
  same top token 99.45% over 3,070 positions of English, Japanese and code (Ternary Bonsai: 0.00015, 99.4%); the CPU lane
  (FFN rows in RAM, capped at 7 GB) against the GPU: KL 0.00023, 99.3%. The same file read with the signs before the
  transform (the `explicit` order) gives nll 14.2 instead of 2.30 - the order matters and this one is right. Greedy
  answers in English, Japanese and code, a tool call and with reasoning on are correct, and the same with and without
  the drafter.
- **Speed** (RTX 5090, iGPU off, 4K prompt + 512 tokens, median of 3, a 128K context):

  | file | decode, NextN drafter | decode, no drafter | prompt tok/s | peak VRAM |
  |---|---|---|---|---|
  | Loyal 6GB (PTQ1_0 copy) | **144.1** (66% accepted) | 120.9 | 3,734 / 3,842 | 20.0 / 19.0 GB |
  | Ternary Bonsai PTQ1_0 (its own MTP block) | 185.3 (82%) | 125.5 | 3,162 | 11.8 GB |
  | Loyal 6GB capped at 8 / 9.5 / 12 / 16 GB (8K / 32K / 64K / 128K, one run) | 149.9 / 149.4 / 149.8 / 149.5 | | 2,880-2,896 | 7.7-9.7 GB |

  The borrowed block is Qwen3.8-27B's, not trained on this model's states, so fewer drafts are accepted than with
  Ternary Bonsai's own. The uncapped peak holds the whole 8 GB KV cache of the 128K context and the prompt path's
  buffer, both sized from the free VRAM.
- **Memory.** The same GPU sizes as Ternary Bonsai (with the draft block; only one layer's last 1,024-2,048 FFN rows on
  the CPU at each): 8 GB at 8K, 9.5 GB at 32K, 12 GB at 64K, 16 GB at 128K. Below that the CPU lane computes more FFN rows,
  slowly, as for Ternary Bonsai.
- **Sampling.** The card's: temperature 1.0, top-p 0.95, top-k 20. It suggests a presence penalty of 1.5 for
  conversations with tool calls; the setup leaves it out (it can change names and code the model must repeat) - send
  `presence_penalty` with the request, or add it to the config's `sampling`.
- **Not yet:** a check against llama.cpp with the model's patch, AMD (it compiles; untested), images (no projector in the
  repo), a layer split over several GPUs.

### Loyal 6GB CHiPS-Abliterated (beta)

Kujirachan's [Loyal-6GB-CHiPS-Abliterated-GGUF](https://huggingface.co/Kujirachan/Loyal-6GB-CHiPS-Abliterated-GGUF)
(Apache-2.0, a preview; not LoyalAI's): Loyal 6GB with six tensors rewritten by CHiPS to reduce refusals (the outputs of
attention / linear-attention blocks 19, 30, 35, 36, 38 and `blk.35.ffn_down`); the rest of the file and its header are
LoyalAI's byte for byte. `./setup-deepseek.sh --model loyal6gb-chips` installs it (pinned to commit `69fc5ea8`) exactly as
Loyal 6GB: the PTQ1_0 copy, the pack, Qwen3.8-27B's NextN block (linked when Loyal 6GB or the other file has it already).

- **Two files.** `TQ1_0` (default, 6.16 GB): every weight still ternary, the edit rounded onto the trits. `Q8_0-edits`
  (`--quant Q8_0-edits`, 6.37 GB): the six tensors as Q8_0 in the same rotated basis, the edit kept almost exactly. The
  engine reads both as they are (the Hadamard sites rotate the input whatever the weight's type).
- **Measured** (RTX 5090, iGPU off; the KL over the same 3,071 positions of English, Japanese and code; speed with a 4K
  prompt + 512 tokens, median of 3, an 8K context, beside the original in the same run):

  | file | prompt path vs token path | vs the original (token path) | nll | decode, NextN drafter / none | prompt tok/s | peak VRAM |
  |---|---|---|---|---|---|---|
  | Loyal 6GB (original) | KL 0.00025, 99.19% | - | 2.196 | 176.2 | 2,534 | 12.0 GB |
  | CHiPS `TQ1_0` | KL 0.00026, 99.22% | KL 0.0142, same top token 94.8% | 2.207 | 183.7 / 135.5 | 2,970 | 12.0 GB |
  | CHiPS `Q8_0-edits` | KL 0.00025, 99.22% | KL 0.0075, 96.3% | 2.200 | 180.8 | 2,683 | 12.2 GB |

  Capped at 8 GB (8K) the `TQ1_0` file decodes at 173.2 tok/s (7.7 GB). Greedy answers in English, Japanese, code and a
  tool call are correct with both files. The refusals themselves were not measured here: the card reports 0 explicit
  refusals of 90 harmful requests (58 for the original) and 16 replies that still steer away.
- **Use it with care.** It follows requests the original refuses; it is for research and for users who understand that
  (the card's intended use). Not yet: AMD, a check against llama.cpp with LoyalAI's patch.

## Qwen3.5-9B QSA

Qwen3.5-9B with a QSA indexer trained at home (the same indexer form as higa2515's Qwen3.8-27B-QSA, see
`STRATA_Q35_QSA` in [Settings](#settings)): [zephel01/Qwen3.5-9B-QSA-GGUF](https://huggingface.co/zephel01/Qwen3.5-9B-QSA-GGUF),
`Qwen3.5-9B-QSA-Q4_K_M.gguf` or `Qwen3.5-9B-QSA-Q8_0.gguf` (BETA). From v1.3.163
`./setup-deepseek.sh --model qwen35-9b-qsa` installs it ([Setup in one command](#setup-in-one-command)). Of the 8 full-attention layers, layer 3 stays dense and the other 7 attend, past 4,099 cells, to the
indexer's 1,024 best 4-cell blocks plus the query's own block. The file says it in its metadata: `attention.compress_ratios`
is 0 on layer 3 (it has no indexer tensors) and `attention.indexer.top_k` is 4096. The engine reads both (from the
commit after v1.3.160; v1.3.157-160 run such a file all dense); the start-up line ends with `dense attention layers: 3`.

```bash
.venv/bin/python tools/iq_pack.py --gguf Qwen3.5-9B-QSA-Q4_K_M.gguf --out pack
build-cuda/abyss --glm-pack pack --max-context 131072 --prefill auto
```

- **Memory** (RTX 5090, MTP drafts on, the whole file in VRAM): peak GPU memory 11.2 / 12.4 / 14.9 GB at a 32K / 64K /
  128K context, 4 GB of it the prompt path's buffer (smaller when less VRAM is free); host RAM 7.0 GB. Capped at 11 GB (`STRATA_GLM_VRAM_GB=11`) a 128K context
  still runs: 10.7 GB peak, 0.77 GB of the FFN in RAM, decode 245 tok/s.
- **Speed** (RTX 5090, 128K chat prompt + 256 tokens, MTP drafts on, 2 runs each, the same file with `STRATA_Q35_QSA=0`
  as dense): decode 132 -> 240 tok/s (1.81x), prompt 6,018 -> 5,546 tok/s (-8%).
- **Quality** (teacher-forced, the last 1,024 tokens of 8 held-out 128K samples, nll against dense on the same file):
  code +0.6 / +1.0%, English -0.1 / +1.2%, Japanese +0.9 / +3.1%, agent transcripts +0.6 / +2.8%; mean KL 0.032
  without the agent samples (0.042 with them). Needle at 125K (3 secrets + a function's value, thinking on): 4/4.
- Same limits as the 27B QSA files: dense with `--kv` and for requests with pictures. `STRATA_Q35_QSA=0` runs the file dense.
- AMD (HIP): QSA runs there too from v1.3.170 (dense before; issue #51 measured it on an RX 9070 XT). Radeon 8060S
  (gfx1151, the iGPU alone), 128K chat prompt + 256 tokens: decode 30.3 -> 48.1 tok/s (1.59x), prompt 326 -> 509-585 tok/s;
  32K decode +8%, prompt +11%; 8K the same. KL against the 5090's QSA as small as dense's against the 5090's dense; needle at
  32K / 60K / 100K 4/4.
- The file does not load in llama.cpp (`wrong number of tensors`: the indexer tensors are not in its qwen35 loader).

## Ornith-1.5-9B QSA

The same QSA indexer on [ornith-ai/Ornith-1.5-9B](https://huggingface.co/ornith-ai/Ornith-1.5-9B) (same architecture, shapes and
tokenizer as Qwen3.5-9B; layer 3 dense, top_k 4096): [zephel01/Ornith-1.5-9B-QSA-GGUF](https://huggingface.co/zephel01/Ornith-1.5-9B-QSA-GGUF),
`Ornith-1.5-9B-QSA-Q4_K_M.gguf` (5.9 GB, default) or `Ornith-1.5-9B-QSA-Q8_0.gguf` (9.9 GB) (BETA). From v1.3.166
`./setup-deepseek.sh --model ornith-9b-qsa` installs it. The GGUF carries Ornith's own chat template. Text only; drafts come from the
file's own NextN block. Everything in [Qwen3.5-9B QSA](#qwen35-9b-qsa) applies (same engine path, same limits).

- **Memory** (RTX 5090, uncapped): peak GPU memory 11.2 / 12.4 / 14.9 GB at 32K / 64K / 128K, the same as Qwen3.5-9B QSA. A VRAM
  cap was not measured on Ornith; the setup uses Qwen3.5-9B QSA's table (an 11 GB GPU, 128K context), as the shapes and peaks are the same.
- **Speed** (128K prompt, Q4_K_M, MTP drafts on, the same file with `STRATA_Q35_QSA=0` as dense): decode 138.1 -> 214.8 tok/s
  (1.56x; MTP acceptance 86.6% -> 82.8% with QSA, one prompt), prompt -7.9%.
- **Quality**: KL against dense at 128K 0.141 (Q4_K_M; Qwen3.5-9B QSA 0.032). The quant-only KL is 0.318 against Qwen's 0.072, the
  same ratio (0.44): Ornith itself is more sensitive at 128K. Needle at 125K: 4/4.
- The file does not load in llama.cpp (the indexer tensors), as with Qwen3.5-9B QSA.

## MiMo-V2.6-Distill-Qwen-9B

Xiaomi's [MiMo-V2.6-Distill-Qwen-9B](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B) (an SFT of Qwen3.5-9B, MIT;
the same architecture, shapes and tokenizer) runs from [bartowski's GGUFs](https://huggingface.co/bartowski/MiMo-V2.6-Distill-Qwen-9B-GGUF)
on the dense qwen35 path. From v1.3.168 `./setup-deepseek.sh --model mimo-9b` installs it (Q4_K_M by default, or Q8_0;
the sampling is the GGUF's: temperature 0.6, top_p 0.95, top_k 20). Text only.

- **Chat template**: MiMo v2.6's. It ends the prompt at `<|im_start|>assistant\n` and the model opens `<think>` itself; from
  v1.3.168 the server takes that first `<think>` as the start of the reasoning (before, `reasoning_content` began with the text
  `<think>`). Tool calls (`<tool_call><function=...>`) come back as `tool_calls`, also streamed; `enable_thinking: false` works.
- **Drafts**: the files have no NextN block. Qwen3.5-9B's own block drafts for MiMo: 76-78% of drafts accepted (Qwen3.5-9B
  with its own block: 83-87%). The engine takes a GGUF holding only that block from `MTP/` beside the model's GGUF (the setup
  puts it there), or from `STRATA_GLM_MTP_GGUF=<file>`.
- **Speed** (RTX 5090, Q4_K_M, chat prompt + 256 tokens, 2 runs each, the same outputs in both):

  | | 4K decode | 32K decode | 4K / 32K prompt |
  |---|---|---|---|
  | MiMo, no draft block (n-gram drafts) | 217 tok/s | 186 tok/s | 8,335 / 9,031 tok/s |
  | MiMo with Qwen3.5-9B's block | 273 tok/s | 228 tok/s | 7,914 / 8,688 tok/s |
  | Qwen3.5-9B Q4_K_M with its own block | 313 tok/s | 247 tok/s | 7,879 / 8,740 tok/s |

  At a 128K prompt: decode 117.5 tok/s without the block, 126.0 with it; prompt 6,322 / 6,156 tok/s.
- **Memory** (uncapped): peak GPU memory 11.17 GB at a 32K context, 14.27 GB at 128K (15.11 GB with the draft block); host RAM 7.1 GB.
  The same as Qwen3.5-9B's, so the setup uses Qwen3.5-9B QSA's GPU table (11 GB for up to 128K, measured with that cap on Qwen).

## MiMo-V2.6-Distill-Qwen-9B QSA

[MiMo-V2.6-Distill-Qwen-9B](#mimo-v26-distill-qwen-9b) with [Qwen3.5-9B QSA](#qwen35-9b-qsa)'s indexer added as it is
(BETA, zephel01/MiMo-V2.6-Distill-Qwen-9B-QSA-GGUF, Q4_K_M or Q8_0). MiMo is an SFT of Qwen3.5-9B with the same shapes, so
the indexer trained on Qwen3.5-9B loads onto it unchanged: the same 7 QSA layers, layer 3 dense, `top_k` 4096. It was not
trained on MiMo. MiMo's weights, keys and chat template are bartowski's files byte for byte; only the 35 indexer tensors
and the QSA keys are added. From v1.3.170 `./setup-deepseek.sh --model mimo-9b-qsa` installs it, with the same borrowed
draft block in `MTP/` as `--model mimo-9b`. Text only. `STRATA_Q35_QSA=0` runs the same file dense.

- **Quality** (128K, teacher-forced on the last 1,024 tokens of the 8 held-out samples used for Qwen3.5-9B QSA, against
  the same file dense): mean KL 0.124 on Q4_K_M, 0.105 on Q8_0 without the 2 agent samples (0.234 / 0.213 with them);
  nll +0.2% / +0.6% on average. Qwen3.5-9B QSA: 0.032; Ornith-1.5-9B QSA, retrained on Ornith: 0.141. Over +2% against
  dense: English 2 (+4.8%) and agent 3 (+2.1%) on Q4_K_M, agent 3 (+2.5%) on Q8_0.
- **Needle at 125K** (3 planted tags + a function's value, server, thinking on): Q4_K_M 4/4 with QSA and dense; Q8_0 3/4
  with both (the same answer: the function's value skipped the thinking and came out wrong). The tags are named
  `BUILD_TAG_*`: MiMo declines to quote `SECRET_*` strings.
- **Speed** (RTX 5090, 129,872-token chat prompt + 256 tokens, the borrowed draft block on, 2 runs each with the same
  outputs):

  | | decode dense | decode QSA | prompt dense / QSA |
  |---|---|---|---|
  | Q4_K_M | 126.4 tok/s | **208.0 tok/s** (1.65x) | 6,155 / 5,665 tok/s |
  | Q8_0 | 124.2 tok/s | **180.7 tok/s** (1.45x) | 6,248 / 5,742 tok/s |

  At 32K (QSA): 287.8 tok/s (Q4_K_M), 226.2 (Q8_0); MiMo without the indexer 227.1.
- **Memory** (GPU peak from nvidia-smi; capped with `STRATA_GLM_VRAM_GB`): uncapped 11.67 / 15.36 GB at 32K / 128K
  (Q4_K_M), 14.65 / 18.34 GB (Q8_0). Q4_K_M capped: 32K at 11 GB all in VRAM, 268 tok/s; 128K at 11 GB puts 1.32 GB of the
  FFN in RAM and drops to 145 tok/s, at 12 GB 206 tok/s (peak 11.24 GB), at 13 GB all in VRAM. Q8_0 128K at 15 GB: 181
  tok/s. Qwen3.5-9B QSA holds 128K at full speed at 11 GB; MiMo's borrowed draft block and its verify window take that
  room. So the setup's table is 11 GB for 32K and 12 GB for 128K (Q8_0 3.7 GB more).
- llama.cpp refuses the files (`wrong number of tensors; expected 462, got 427`).

## SenseNova-Loop-9B

SenseNova-Loop-9B (Apache-2.0) is a looped Qwen3.5-9B: its 32 blocks run as 56 layers - blocks 4-27 a second time right
after the first pass - and two-stream mHC (a small router per sublayer: two input gates, two output gates and a 2x2 mix
made doubly stochastic by Sinkhorn) carries the residual through the looped part. From v1.3.169 the engine runs
[guideboardlabs' GGUFs](https://huggingface.co/guideboardlabs/SenseNova-Loop-9B-GGUF) (llama.cpp arch `sensenova_loop`) on the
dense qwen35 path, and `./setup-deepseek.sh --model sensenova-loop-9b` installs them (Q4_K_M by default, or Q3_K_M / Q4_0 / Q8_0;
the sampling is the GGUF's: temperature 1.0, top_p 0.95). Images too from v1.3.277 (sensenova's F16 mmproj with
`abyss-vision`, as Qwen3.5's: [SETTINGS](SETTINGS.md#images-on-the-qwen35--38-moe-models); the picture's rows take their
M-RoPE positions on the loop path too: a newspaper's headline read word for word, a photo described in English and Japanese).

- **How it runs**: the second pass reads the first pass's weights but keeps its own KV rows and linear-attention state
  (each of the 56 layers has its own). RoPE has YaRN (factor 2 over 262,144) as in the file. One GPU (no layer split yet);
  the FFN stays in VRAM. No NextN block: n-gram drafts.
- **Against the reference** (the model's own llama.cpp fork, GuideboardLabs/llama.cpp-sensenova-loop, CUDA; teacher-forced
  log-softmax, KL(fork || Abyss)):

  | | en | ja | zh | code | 5K code (prompt path) |
  |---|---|---|---|---|---|
  | Q4_K_M | 0.0091 | 0.0093 | 0.0060 | 0.0050 | 0.0080 |
  | Q3_K_M / Q4_0 / Q8_0 | 0.0027 / 0.0012 / 0.0010 | 0.0042 / 0.0013 / 0.0011 | | 0.0011 / 0.0002 / 0.0004 | 0.0031 / 0.0015 / 0.0017 |

  Q4_K_M's level is the engine's on any Q4_K_M file (plain Qwen3.5-9B Q4_K_M against llama.cpp: 0.0085). A 6K Japanese
  document scores 0.131, almost all of it from ~10 positions in a table of numbers; the fork itself on its CPU against its
  CUDA run gives 0.265 there (median per position 0.0014; Abyss 0.0012).
- **Speed** (RTX 5090, chat prompt + 256 greedy tokens, n-gram drafts; 2 runs, the same outputs):

  | | 4K decode | 32K decode | 128K decode | 4K / 32K / 128K prompt |
  |---|---|---|---|---|
  | Q4_K_M | 102.3 tok/s | 96.6 tok/s | 62.6 tok/s | 5,120 / 5,045 / 3,553 tok/s |
  | Q4_K_M, no drafts | 100.1 | 90.1 | | |
  | Q4_0 | 120.3 | 101.1 | | 5,525 / 5,542 |
  | Q3_K_M | 109.3 | 98.1 | | 4,604 / 4,545 |
  | Q8_0 | 80.1 | 75.4 | | 5,285 / 5,138 |

  56 layers against Qwen3.5-9B's 32: about half Qwen3.5-9B's speed.
- **Memory** (Q4_K_M): with no cap peak GPU memory 10.2 / 12.0 / 13.8 / 17.3 GB at 8K / 32K / 64K / 128K, most of the
  growth the prompt path's buffer, which the engine sizes from the free VRAM. Capped with `STRATA_GLM_VRAM_GB` at 10 / 12 / 14
  GB: 8.4 / 10.2 / 13.8 GB at 32K / 64K / 128K, at the same decode speed (prompts up to 8% slower). Host RAM 6.9 GB.
- **Japanese**: 8 prompts (explanation, business mail, code, advice, history, arithmetic, translation, a story) are all
  answered in Japanese; the reasoning is mostly English. A few Chinese words slip into some answers (气也没有, 量子比特, 持续,
  最后一次: 3 of 8; 2 of 8 with `STRATA_LANG=ja-en`, which cannot ban characters Japanese also uses), and one English word
  ("consideration"). The KL above says this is the model, not the port.
- Deterministic (`STRATA_DETERMINISTIC=1`): the same output in repeated runs.

## Laguna-S-2.1

From v1.3.140 the engine runs poolside's [Laguna-S-2.1](https://huggingface.co/unsloth/Laguna-S-2.1-GGUF) (`laguna`, a
118B MoE, ~8B active a token) on the qwen35moe layer path: `./setup-deepseek.sh --model laguna --download-model` installs
unsloth's UD-IQ4_XS (58 GB). RTX 5090 capped at 16 / 24 / 32 GB: decode 42.5 / 50.9 / 60.6 tok/s from v1.3.142 (36.3 / 41.4 /
47.4 in v1.3.140; llama.cpp 32.0 / 38.1 / 43.2), prompts 859 / 1,005 / 1,174 (318 / 391 / 470); KL against llama.cpp 0.024, the
same as its own CPU against CUDA. No NextN drafter; the n-gram drafts are on from v1.3.142. Details: [docs/laguna](laguna/README.md).

## MemT-1.0-Nano (native memory, beta)

From v1.3.204 the engine runs MemTensor's [MemT-1.0-Nano](https://huggingface.co/MemTensor/MemT-1.0-Nano) (Apache-2.0)
with its native memory, on NVIDIA. The backbone is Qwen3.6-35B-A3B (the qwen35moe path, the shapes of Ornith-1.5-35B-A3B);
each of its 10 full-attention layers has a memory block. A memory is a state of 16 x 256 x 256 FP32 numbers a layer
(40 MiB in all): the model reads it while it answers, and a turn is written into it at the end (the turn is replayed
through the model). A fact told once can be asked in a new conversation that does not contain it.

Set it up with one command (NVIDIA, one GPU; no CUDA toolkit or trench-gguf needed - the prebuilt engine is taken when
nvcc is missing):

```bash
./setup-deepseek.sh --model memt-nano --download-model
```

It downloads our Q4_K_M ([zephel01/MemT-1.0-Nano-Q4_K_M-GGUF](https://huggingface.co/zephel01/MemT-1.0-Nano-Q4_K_M-GGUF),
`MemT-1.0-Nano-Q4_K_M.gguf`, 22.1 GB, checked against Hugging Face's SHA-256), packs it and writes
`abyss-memt-nano-q4_k_m.json` with the config below and MemT's generation_config sampling (temperature 0.7, top_p 0.95,
top_k 40). On a smaller GPU the experts that do not fit go to RAM and the CPU lane computes part of them. RTX 5090 (OCuLink Gen4
x4) + 123 GB RAM, held to a smaller GPU with `STRATA_GLM_VRAM_GB`, a 4K prompt + 512 tokens, median of 3:

| GPU | decode tok/s, memory off / on | prompt tok/s, off / on |
| --- | ---: | ---: |
| 32 GB (all in VRAM) | 298.2 / 270.0 | 8,847 / 8,373 |
| 16 GB | 256.2 / 244.3 | 4,219 / 4,193 |
| 12 GB | 237.1 / 211.8 | 3,620 / 3,575 |
| 8 GB | 184.2 / 175.3 | 2,846 / 2,804 |
| an RTX 3090 (24 GB, USB4 3.8 GB/s; RAM tier 20 GB, all experts in VRAM) | 147.8 / 140.4 | 3,209 / 3,009 |

At 8 GB the RAM tier held 17.7 GB of experts; a 32 GB-RAM PC and a DDR5 desktop are not measured.

Building it yourself - convert (`tools/memt_convert.py`, Abyss's own reader and writer - no llama.cpp, safetensors or torch). `--meta` is a
GGUF of the same family whose keys and tokenizer are copied: Ornith-1.5-35B-A3B's Q4_K_M (`./setup-deepseek.sh --model
ornith35` downloads it). The memory blocks stay BF16 / F32 (0.9 GB).

```bash
# Q8_0 (37.8 GB): numpy only
.venv/bin/python tools/memt_convert.py <MemT-1.0-Nano folder> MemT-1.0-Nano-Q8_0.gguf --meta=Ornith-1.5-35B-Q4_K_M.gguf
# Q4_K_M (22.1 GB): the per-tensor types of Ornith's Q4_K_M, the k-quants through trench-gguf's GPU quantizer
.venv/bin/python tools/memt_convert.py <MemT-1.0-Nano folder> MemT-1.0-Nano-Q4_K_M.gguf --meta=Ornith-1.5-35B-Q4_K_M.gguf \
  --types-from=Ornith-1.5-35B-Q4_K_M.gguf --gpuq=<trench-gguf>/gpuq/libgpuq_cuda.so
.venv/bin/python tools/iq_pack.py --gguf MemT-1.0-Nano-Q4_K_M.gguf --out <dir>/pack
```

The config (setup writes it; by hand): `"args": ["--glm-pack", "<dir>/pack", "--max-context", "16384", "--prefill", "auto"]`, `"tokenizer":
"<dir>/pack/tokenizer"`, and start the server with `--engine strata`. A request without `memory` runs the backbone
alone (the model answers as Qwen3.6-35B-A3B would).

The server's memory API (the memories are files `STRATA_MEMT_DIR/<id>.safetensors`, default `~/.abyss/memt`; an id is
1-128 letters, digits, `.`, `_` or `-`):

| request | what it does |
| --- | --- |
| chat request (OpenAI `/v1/chat/completions` or Anthropic `/v1/messages`) with `"memory": {"id": "<id>", "commit": true}` (Anthropic: also `metadata.memory`; `"memory": "<id>"` = read only) | the answer reads that memory (an empty one if the file does not exist yet). With `"commit": true`, after the answer (finish `stop` or `length`) the request's last user message and the answer are written into the memory and the file is saved. The reply carries `"memory": {"id", "committed_tokens", "updated"}`. A client that committed a turn need not send it again |
| `POST /v1/memory/<id>/documents` `{"text": "..."}` | the text is written into the memory as a document (in 2,048-token chunks) and saved |
| `GET /v1/memory` | the saved memories: id, bytes, modified time |
| `POST /v1/memory/<id>/delete` | deletes the file (and stops reading it) |

The file has the layout MemT's own `save_state` writes (`memory.<layer>` F32 [1, 16, 256, 256], `format` =
`memt-memory-v1`), so a state saved by the HF code loads here and the other way round (the identity hash is not
checked). The engine's command lines (`--serve`): `MEMT OFF|ZERO|INFO|LOAD <file>|SAVE <file>|COMMIT <ids>|DOC <ids>`.

Measured on an RTX 5090 (iGPU lane off), against a float64 numpy forward written from the HF code
(`recipes/memt/ref_memt.py`), KL(reference || engine):

| check | result |
| --- | --- |
| backbone, memory off, Q8_0 | a 49-token chat: KL 0.0014 (token path) / 0.0078 (prompt path), the same top token at 97.9% / 100%; the first 512 tokens of a long document: 0.052 / 0.034 (median per 64 positions 0.001-0.004; a few table-of-contents positions where the reference itself is unsure carry the mean). Q4_K_M on the same 512: 0.194 (prompt path), same top token 88.3% |
| memory read, Q8_0, the reference's written state loaded | KL 0.003 (token path, max 0.013) / 0.004 (prompt path), the same top token at all 28 positions; the same input without the memory: KL 3.01, 37% |
| memory write, Q8_0, 58 tokens into an empty state | relative error per layer 0.8-2.8% (prompt path) / 1.4-3.6% (token path), cosine >= 0.9994; it grows with depth (the Q8_0 backbone's own error feeds the layer inputs) |
| recall (the kitten example of MemT's README) | turn 1 committed; in a new conversation with only the question, all four facts (name, age, food, trait) right - Q8_0 through the CLI and the server, Q4_K_M through the server; with an empty memory the model says it does not know. A 62-token note written through `/documents`: both questions on it answered right |
| speed, Q4_K_M, a 4K prompt + 512 tokens, median of 3 | decode 304.8 tok/s without a memory, 279.8 with one (-8.2%); prompt 8,802 -> 8,336 tok/s (-5.3%) (v1.3.205; v1.3.204's 295.5 with a memory had drafts through verify windows that did not read it) |
| writing a turn | 194 tokens 0.17 s (Q4_K_M, server); 58 tokens 0.6 s on the first write (Q8_0, it includes the prompt path's start) |

Beta: NVIDIA only (the kernels build for HIP but have not run there); one memory in the model at a time (a request for
another loads that file); conversation slots, `--parallel`, a layer split and drafting are off for MemT (it has no MTP
weights); the way a document is rendered (one user message, no generation prompt) is not checked against MemT's own
code - the answers on it are right. The backbone is not checked byte for byte against Qwen3.6-35B-A3B (those weights
are not here).

## MemT-1.0-Flash (native memory, beta)

From v1.3.205 the engine runs MemTensor's [MemT-1.0-Flash](https://huggingface.co/MemTensor/MemT-1.0-Flash) (MIT) with
its native memory, on NVIDIA, on the deepseek4 path. MemT-1.0-Flash is DeepSeek-V4-Flash-0731 post-trained with a memory
block in each of its 20 CSA layers (4, 6, ..., 42); a memory is 64 x 512 x 512 FP32 numbers a layer (1.25 GiB in all, a
1.34 GB file). The server's memory API is the same as [MemT-1.0-Nano's](#memt-10-nano-native-memory-beta).

Set it up with one command (NVIDIA, one GPU; no CUDA toolkit or trench-gguf needed):

```bash
./setup-deepseek.sh --model memt-flash --download-model
```

MemT's experts are 0731's, so our file is an overlay over our DeepSeek V4 Flash 0731 `32G96G` GGUF (L97), not a
standalone GGUF. The setup:

1. sets up L97's three shards as `--quant 32G96G` does, into the same folder ([zephel01/DeepSeek-V4-Flash-0731-IQ2_M-32G96G-GGUF](https://huggingface.co/zephel01/DeepSeek-V4-Flash-0731-IQ2_M-32G96G-GGUF),
   folder `L97`, 96.8 GB) - already set up, they are only checked, not downloaded again;
2. downloads the overlay's shard 1 ([zephel01/MemT-1.0-Flash-32G96G-GGUF](https://huggingface.co/zephel01/MemT-1.0-Flash-32G96G-GGUF),
   `MemT-1.0-Flash-32G96G-00001-of-00004.gguf`, 9.3 GB: L97's keys, MemT's own non-expert backbone, the memory weights);
   every file is checked against Hugging Face's SHA-256;
3. links L97's shards beside it as `MemT-1.0-Flash-32G96G-00002..00004-of-00004.gguf` (symlinks; a hard link, else a
   copy, where symlinks are not allowed - Windows without the developer mode);
4. packs it (`iq_pack.py --compat-bf16 --first-wins`) and writes `abyss-memt-flash-32g96g.json` with the config below.

For a 32 GB GPU + 96 GB RAM, as L97. llama.cpp does not run the memory (it is Abyss's own).

Building it yourself: MemT's experts are 0731's (they round back to 0731's MXFP4 codes exactly), so only the memory blocks and MemT's own
non-expert backbone are needed - 21.9 GB of the 576 GB checkpoint:

| what | where | size |
| --- | --- | ---: |
| the memory blocks (`memt-0000N-of-00002.safetensors`) and `config.json` | [MemTensor/MemT-1.0-Flash](https://huggingface.co/MemTensor/MemT-1.0-Flash), whole files | 7.2 GB |
| MemT's non-expert backbone (attention, shared experts, routers, hyper-connections, embeddings, head) | the same repo's 43 model shards, by HTTP range reads (44 reads) | 14.7 GB |
| the base GGUF | [zephel01/DeepSeek-V4-Flash-0731-IQ2_M-32G96G-GGUF](https://huggingface.co/zephel01/DeepSeek-V4-Flash-0731-IQ2_M-32G96G-GGUF), folder `L97` | 96.8 GB |
| trench-gguf's GPU quantizer (`gpuq/libgpuq_cuda.so`, v0.5.0 or later) | [zephel01/trench-gguf](https://github.com/zephel01/trench-gguf) | - |

```bash
# 1. the memory blocks and the non-expert bytes (resumable; HF_TOKEN or ~/.cache/huggingface/token if you have one)
.venv/bin/python tools/memt_flash_fetch.py <dir>/MemT-1.0-Flash-src
# 2. the overlay: L97's keys, MemT's backbone in L97's tensor types (k-quants on the GPU), the memory weights Q8_0;
#    shards 2-4 are links to L97's (9.3 GB written, ~20 s on an RTX 5090)
.venv/bin/python tools/memt_flash.py <dir>/MemT-1.0-Flash-src <L97>/DeepSeek-V4-Flash-0731-L97-00001-of-00003.gguf \
  <dir>/MemT-1.0-Flash-B --outtype=q8_0 --backbone=<dir>/MemT-1.0-Flash-src --gpuq=<trench-gguf>/gpuq/libgpuq_cuda.so
# 3. the pack
.venv/bin/python tools/iq_pack.py --gguf <dir>/MemT-1.0-Flash-B/overlay-00001-of-00004.gguf --out <dir>/MemT-1.0-Flash-B/pack \
  --compat-bf16 --first-wins
```

No imatrix is needed: the commands above are the measured B. `--imatrix=<imatrix.gguf>` weights the backbone's k-quants;
with our own 0731 imatrix (not published) the result was the same within the quantization's own spread - memory off, the
5 texts below: NLL -0.009 to +0.006, KL(B || imatrix) 0.009-0.031, same top token 91-96%; memory on: KL 0.022-0.048;
recall 19 of 19 on both. Without `--backbone` the overlay keeps L97's (0731's) backbone and adds only the
memory ("A": 3.8 GB written); MemT's own backbone ("B") recalled better and has a lower NLL (below), so B is the one to use.

The config (setup writes it; by hand): `"args": ["--glm-pack", "<dir>/MemT-1.0-Flash-B/pack", "--max-context", "16384", "--prefill", "auto"]`,
`"tokenizer": "<dir>/MemT-1.0-Flash-B/pack/tokenizer"`, start the server with `--engine strata`. A request without
`memory` runs MemT's backbone alone.

What it costs:

- Memory off (no `memory` in the request): nothing - the memory weights stay in the pack's mapping and the state is not
  allocated, so the expert pool is the plain L97 pack's (23.97 GB on an RTX 5090).
- Memory on: the read weights (1.2 GB Q8_0) and the state rounded to BF16 (0.67 GB) move into the last 7 slots of every
  layer's expert pool (2.33 GB of it); the state's FP32 copy is in RAM (1.34 GB). Switching memories reads the 1.34 GB file.
- Writing a turn or a document: for the replay also the write weights (2.8 GB) and an FP32 write state (1.34 GB) at the
  end of the pool's tail (4.1 GB, given back afterwards), and the file is written again (1.34 GB a memory on disk).

Speed on an RTX 5090 (iGPU lane off, the default RAM tier on a 123 GB box, the learned pool files kept; a 4K prompt + 512
tokens, a warm-up run then the median of 3; `bench/MEASURE.md`):

| | decode tok/s | prompt tok/s |
| --- | ---: | ---: |
| L97 (plain DeepSeek V4 Flash 0731) | 78.9 | 988 |
| MemT-1.0-Flash B, memory off | 77.5 | 983 |
| MemT-1.0-Flash B, memory on (a 325-token memory) | 68.2 (-12% against off) | 867 (-12%) |

The memory-on cost is mostly the read itself (the pool's VRAM hit is 77-79% against 81% off). Writing a 325-token turn:
`COMMIT` 3.3-3.5 s (the replay 1.8-1.9 s of it), then the save 0.7-2.7 s; switching memories (`LOAD`) 1.2-1.4 s.

The same card held to 24 GB (`STRATA_GLM_VRAM_GB=24`, the same runs): decode 67.7 tok/s memory off, 61.2 on (-10%),
prompts 841 / 757 tok/s; the write worked there (`COMMIT` 3.3-3.7 s, the save 0.7-0.9 s). Under 24 GB is not measured.

Checked on the RTX 5090 against a float64 numpy forward written from the HF code (`recipes/memt-flash/ref_block.py`),
with the engine's own inputs (layers 4 / 22 / 42):

| check | result |
| --- | --- |
| memory write, 370 tokens, against the same Q8_0 weights | relative error 4.2e-4 / 3.3e-4 / 4.5e-4; against MemT's BF16 weights 1.9% / 2.0% / 1.7% (cosine >= 0.9998) |
| memory read, against the same Q8_0 weights | prompt path 1.1% / 0.73% / 0.49%, token path 0.60% / 0.98% / 0.56% (the reference's own BF16 rounding alone: 0.34-0.36%) |
| an empty memory (`MEMT ZERO`) against no memory | the same tokens |
| recall (the kitten example of MemT's README) | turn 1 committed; in a new conversation with only the question, all four facts right; without the memory the model says it does not know |
| a Japanese note written as a document (83 tokens) | all five facts (dates, place, owner, target, inspection) right; without the memory it does not know |
| B against A, memory off, 5 x 1,024 tokens (English, code, Japanese) | B's NLL lower on all 5 (e.g. Japanese 3.012 -> 2.877); KL(A \|\| B) 0.023-0.061 |
| recall set, 19 facts (the kitten 4, the Japanese note 5, 10 made-up facts told in one turn and asked one at a time, each in a new conversation; `recipes/memt-flash/memeval.py`) | no memory 0 of 19; the facts earlier in the same conversation 19; through the memory 19 (MemT-1.0-Nano Q4_K_M and Q8_0: the same 0 / 19 / 19) |
| a memory on while reading unrelated text (the same 5 texts, a 1-turn or the note's memory) | NLL +0.18 to +0.49 (Nano: +0.19 to +0.83); KL(off \|\| on) 0.26-0.46 - a memory is for the conversations it was written for: turn it off (no `memory` in the request) for the rest |

Beta: NVIDIA only; one memory in the model at a time; DSpark and the MTP draft block are off for MemT, the n-gram
repeats' drafts only while no memory is on (the verify windows do not read the memory), and conversation slots, `--parallel`
and a layer split are off; a commit needs the pool's tail (a 32 GB GPU
has 13 GB of it; a smaller tail refuses the commit with a message).

## Hy4-flash (beta)

The engine runs Tencent's Hy4-flash (GGUF architecture `hy_v4_flash`: gated MLA attention with sinks, 4 hyper-connection
streams, window and sparse-indexed layers, a latent MoE, and an Engram n-gram table read from the SSD). Tested on
[peasantsmith/Hy4-Flash-Maya](https://huggingface.co/peasantsmith/Hy4-Flash-Maya) `Maya-XS` (IQ2_XXS experts, FP8 Engram);
the loader also takes other converters' files (an Engram table in IQ4_NL / Q8_0 / F16 / BF16 / F32 in any shard,
BF16 / F16 projections), not tested on such a file yet. Our
[zephel01/Hy4-flash-32G96G-GGUF](https://huggingface.co/zephel01/Hy4-flash-32G96G-GGUF) (92.9 GB, for a 32 GB GPU + 96 GB
RAM) sets up with `./setup-deepseek.sh --model hy4` (the files checked against Hugging Face's SHA-256, the pack, and
`abyss-hy4-32g96g.json` with a 65,536 context, temperature 0.9 / top_p 1.0 and `STRATA_GLM_RAM_GB` = RAM - 34 GB (60 on 94 GB, 89 on 123 GB);
NVIDIA only: the HIP build compiles the Hy4 path but it has not run on an AMD GPU; one GPU: no layer split). Other
files: pack them by hand and write the config.

```bash
python tools/iq_pack.py --gguf <dir>/Hy4-Flash-Maya-XS-IQ2_XXS-00001-of-00002.gguf --out <dir>/pack-hy4
```

The config: `"args": ["--glm-pack", "<dir>/pack-hy4", "--max-context", "16384"]`, `"tokenizer": "<dir>/pack-hy4/tokenizer"`,
and start the server with `--engine strata`. Thinking follows `reasoning_effort` (`none` turns it off; `max` where the
template has it). RTX 5090 (Gen4 x4) + RAM tier 60 GB, iGPU lane off, a 459-token prompt, 512 tokens, median of 3:
decode 60.0 tok/s. Prompts of 32+ tokens go through the batched prompt path (v1.3.178): the attention, the Engram rows
(read for the whole chunk at once) and the projections a chunk at a time, the latent experts through the shared expert
machinery. Same box, a code prompt, 256 tokens after it, prompt tok/s token path -> prompt path: 459 tokens 62 -> 487 (median of 3),
4,096 tokens 49 -> 1,092, 15,808 tokens 50 -> 1,573; decode after it unchanged (61 / 49 / 48). With the prompt path
`--max-context 65536` works: the 3-secret + function needle prompt (bench/ctx128 client) at 32K and 63K tokens answered
all four, prompt 1,351 and 1,381 tok/s, decode 48 and 51 tok/s (caches 0.95 GB at 65,536). Settings:
`STRATA_HY4_PREFILL=0` reads prompts one token at a time again (the token path, as v1.3.177);
`STRATA_HY4_PREFILL_SUB=<64-4096>` the attention's / dense FFN's sub-batch (512); `STRATA_HY4_PREFILL_READERS=<n>` the
threads that read a chunk's Engram rows (32); `STRATA_HY4_PREFILL_ATTN=f32` the prompt attention's F32 kernel (default:
tensor cores, sm_80+); `STRATA_HY4_IX_TILED=0` the indexer score's warp-per-group kernel (default: the register-tiled
one, 16 heads); `STRATA_HY4_ENG_ASYNC=0` a token's Engram rows read before its layers start (default: read while
layer 0 runs, each Engram layer waiting for its own rows - the same values); `STRATA_HY4_PREFILL_ENG_ASYNC=0` a prompt
chunk's Engram rows read before its layers start (default: read while they run, each Engram layer waiting for its own
rows - the same rows). The Engram gate's three norms (value, key, the stream it is gated by) add FP32's machine epsilon (1.19e-7), as the model's reference code does (its `RMSNorm(eps=None)` adds that for BF16 inputs too); up to v1.3.198 Abyss added bf16's 2^-7, which shrank the small layer-1/11 streams and opened the gates 2-8x. Against the reference math on the BF16 weights (mixed 457 tokens, ja / en / code 1,024 each), KL Q8_0 1.21 / 0.46 / 1.38 / 0.36 -> 0.12 / 0.11 / 0.04 / 0.03, our 32G96G pack C 1.25 / 0.71 / 1.47 / 0.31 -> 0.57 / 0.51 / 0.74 / 0.21; JSON / code stray answers 2/48 -> 0/48. `STRATA_HY4_ENG_EPS=0.0078125` brings the old value back. Decode reads the attention's v_b as its stored Q8_0 (v1.3.231; before, a 1.1 GB F32 copy - the same tokens, the room goes to the expert pool); `STRATA_HY4_VB_Q8=0` brings the F32 copy back. `STRATA_GLM_PREFILL_PROF=1` /
`STRATA_GLM_PROF=<n>` break the prompt / token time down by stage (`hy4_*` and the token path's stages). Images: from v1.3.277
`--model hy4` sets them up (AngelSlim's BF16 mmproj, strata-vision with `tools/vision/hy4v_patch.py`, the vocabulary
written beside the pack: [SETTINGS](SETTINGS.md#images-on-hy4-flash); checked on peasantsmith's Maya-S, the same engine
path: a newspaper's headline and date read right, a photo described in English and Japanese). By hand, a Maya mmproj
(`mmproj-Hy4-Flash-Maya-XS.gguf`, the same tower) runs the same way with a vocab-only GGUF from
`python tools/vision/hy4v_ref.py vocab --gguf <shard 1> --out <dir>/hy4-vocab.gguf` as its `"model"`. Not yet: the MTP drafter, AMD (HIP).

## Hy4.1-flash (beta)

`./setup-deepseek.sh --model hy41` (Xylolabs' IQ2_M, 91.9 GB) writes `abyss-hy41-iq2_m.json` with [Hy4-flash](#hy4-flash-beta)'s
settings: a 65,536 context, temperature 0.9, top_p 1.0, `STRATA_GLM_RAM_GB` = RAM - 34 GB. The engine path and its `STRATA_HY4_*`
settings are Hy4-flash's. Images are asked for as there, with Hy4.1's own encoder. NVIDIA only, one GPU. From v1.3.322 the
DFly2.1 drafter drafts up to 7 tokens a step (setup downloads it beside the model, 0.91 GB; `STRATA_HY4_DFLY`). What was measured: [MODELS](MODELS.md#hy41-flash-beta).

`--model hy41-abl` (v1.3.298) is orcarouter's abliterated `Mix-128G` (137.9 GB; gated: accept the terms on the repo's page first) with the same
settings and the same image encoder; it writes `abyss-hy41-abl-mix-128g.json`. Slower than `hy41`: 32-37 tok/s against 58-60. The drafter is not
set up for it (not measured with its weights).

`--model hy41-gsq` (v1.3.322) is ISTA-DASLab's GSQ-RCO GGUFs, `--quant IQ2_S` (default), `IQ2_XXS`, `Q2_K_XL` or `Q3_K_S`: 44-69 GB of model and a
separate Engram file of 126.7 GB (BF16, shared by the four sizes, read from the SSD). Same settings, drafter and image encoder.

## Raon-1 mini (beta, v1.3.211)

The engine runs KRAFTON's Raon-1 mini (GGUF architecture `raon1`: 4 residual streams, RDA linear attention, NoPE gated
MLA, 128 experts with SiTU FFNs) token by token and with the batched prompt path. `./setup-deepseek.sh --model raon`
sets up [KRAFTON/Raon-1-mini-gguf](https://huggingface.co/KRAFTON/Raon-1-mini-gguf)'s `Q4_K_M` (checked against Hugging
Face's SHA-256 - the same values as the repo's `SHA256SUMS` - the pack, and `abyss-raon-q4_k_m.json` with a 65,536
context and temperature 1.0 / top_p 0.95 / top_k 20). NVIDIA only: the HIP build compiles the raon path but it has not
run on an AMD GPU. One GPU: no layer split. The card's `presence_penalty` 1.5 is not in the config: the engine's
`--glm-pack` path does not apply penalties. The repo's other quants run the same way packed by hand
(`python tools/iq_pack.py --gguf <file> --out <dir>/pack`); the DFlash drafter is not used yet.

**Reasoning effort.** Raon-1 thinks less or more through a steering vector added to five layers' MoE output, not through
the prompt. The server takes `reasoning_effort` per request and sends it to the engine:

| `reasoning_effort` | `none` (thinking off) | `low` | `medium` | `high` (default) | `xhigh` | `max` |
| --- | :-: | :-: | :-: | :-: | :-: | :-: |
| alpha | 0.1 | 0.3 | 0.1 | 0.05 | 0.02 | 0 |

`none` (also `minimal` and `false`) closes the think block as the template does (`<think></think>`); `maximum` is `max`;
an integer 1-100 or Anthropic's thinking budget is the nearest of low / high / max. A request without one uses `high`
(thinking on) or 0.1 when its prompt ends with thinking off. The conversation is reused only when the next request has
the same alpha; with another effort it is read again (fast: a prompt runs at thousands of tokens a second).
`STRATA_RAON_EFFORT` (a name, `none` or a number) sets the alpha for the CLI and for requests that name none;
`STRATA_RAON_PROMPT_ATTN=0` reads the prompt's MLA attention a row at a time (a check). Speeds and checks:
[docs/MODELS](MODELS.md#raon-1-mini-beta-v13211). Not yet: the DFlash drafter, multi-conversation slots, AMD (HIP).

## Hy-MT3-30B-A3B (beta)

The engine runs Tencent's Hy-MT3-30B-A3B, a translation model (GGUF architecture `hy_v3`: 48 layers of GQA attention
with q/k RMSNorm before NEOX RoPE, a dense first layer, then 128 experts top-8 with a sigmoid router and one ungated
shared expert; BF16 shared expert, dense FFN, embeddings and output head) token by token and with the batched prompt
path. `./setup-deepseek.sh --model hymt3` sets up
[tencent/Hy-MT3-30B-A3B-GGUF](https://huggingface.co/tencent/Hy-MT3-30B-A3B-GGUF)'s `Q4_K_M` (`--quant Q8_0` for the
other file; checked against Hugging Face's SHA-256), the pack, and `abyss-hymt3-q4_k_m.json` with a 65,536 context and
temperature 0.7 / top_p 1.0. NVIDIA only: the HIP build compiles the path but it has not run on an AMD GPU. One GPU:
no layer split. No drafter (the GGUFs have no MTP block); the n-gram drafts stay on.

**Prompts.** Use the model card's prompts, e.g. `Translate the following text into Japanese. Note that you should only
output the translated result without any additional explanation:\n\n<text>` (into Chinese:
`将以下文本翻译为中文，注意只需要输出翻译后的结果，不要额外解释：\n\n<text>`). The template's default is `no_think`
(`<think></think>`, the answer at once); a request without `reasoning_effort` keeps it, and the server reads the whole
answer as content. `reasoning_effort` `low` / `high` pass to the template (it thinks first); `none` is `no_think`.
The turn ends at `<eos:6124c78e>`.

**Checks** (RTX 5090, 123 GB RAM): every op of layers 0-2 recomputed in float64 from the engine's own inputs matches to
1e-7, except the GEMVs that round their input to q8_1 (q / o 3-5e-3, the experts 6-9e-3); Q8_0 and Q4_K_M write the same
first 16 greedy tokens as a float64 forward of the Hugging Face code (ja->en, en->ja, zh->ja); Q4_K_M against Q8_0 over
3,071 tokens of en / ja / zh text KL 0.041 / 0.047 / 0.037, the same top token 91.6 / 92.7 / 91.8%. Speed (Q4_K_M,
4K prompt + 512 tokens, median of 3): decode 176 tok/s and a 4K prompt ~10,000 tok/s all in VRAM; held to 12 GB
(`STRATA_GLM_VRAM_GB=12`) 133 tok/s and ~3,600 tok/s. Conversation slots are on with the default FP16 KV cache (a next
turn reads only its new tokens, also after another conversation in between); a quantized KV (`--kv`) turns them off.
Not yet: AMD (HIP).

## GigaChat4-37B-A4B (beta)

The engine runs ai-sage's GigaChat4-37B-A4B (GGUF architecture `gigachat4`: 24 gated delta-net layers and 8 MLA layers
with a DSA indexer - past 2,048 positions each query attends to the indexer's best 2,048 - every norm a GatedNorm,
192 experts top 8 plus a shared one). `./setup-deepseek.sh --model giga4` sets up
[ai-sage/GigaChat4-37B-A4B-GGUF](https://huggingface.co/ai-sage/GigaChat4-37B-A4B-GGUF)'s `Q4_K_M` (the file in the
repo's `GigaChat4-37B-A4B-Q4_K_M` folder, checked against Hugging Face's SHA-256), the pack, and
`abyss-giga4-q4_k_m.json` (temperature 1.0 / top_p 0.95). **License:** ai-sage's noncommercial license for individuals
(`LICENSE.txt` in the repo): personal, noncommercial use only - read it before you use the model. NVIDIA only: the HIP
build compiles the path but it has not run on an AMD GPU. One GPU: no layer split.

**Thinking on / off.** The template's own `reasoning` variable: on unless a request turns it off with
`reasoning_effort: "none"`, `chat_template_kwargs: {"enable_thinking": false}` or the model card's
`chat_template_kwargs: {"reasoning": false}`; off ends the prompt with an empty `<think></think>`. Tool calls (the
model's `<｜GCML｜tool_calls>` blocks) come back as OpenAI / Anthropic tool calls. Speeds and checks:
[docs/MODELS](MODELS.md#gigachat4-37b-a4b-beta). The built-in MTP block drafts (`STRATA_GIGA_MTP`). Not yet: multi-conversation slots, AMD (HIP;
its build would read prompts token by token).

## ERNIE-5.5-Flash-Preview (beta)

The engine runs Baidu's ERNIE-5.5-Flash-Preview from Xylolabs' GGUFs (GGUF architecture `ernie5_5`, the layout of
llama.cpp pull request #31925: HCA layers with VHA and a sigmoid gate, 6 MLA layers with a DSA indexer - past 2,176
positions a query attends to the indexer's best - a latent MoE of 512 experts, top 10 behind two routers, SiTU, and
MultiMax on the logits). `./setup-deepseek.sh --model ernie55` sets up
[Xylolabs/ERNIE-5.5-Flash-Preview-GGUF](https://huggingface.co/Xylolabs/ERNIE-5.5-Flash-Preview-GGUF)'s `IQ2_XXS`
(5 parts, 82.84 GB, checked against Hugging Face's SHA-256), the pack, and `abyss-ernie55-iq2_xxs.json` (temperature
1.0 / top_p 0.95, the GGUF's; a 16K context - the checks ran at 8K). **License:** Apache-2.0. NVIDIA only: the HIP build
compiles the path but it has not run on an AMD GPU. One GPU: no layer split.

**Prompts** go through the batched prompt path at ~90 tok/s (a 4,020- and a 15,847-token prompt alike), so a 4K prompt
takes ~45 seconds before the first answer token (~3.3 minutes a token at a time, `--prefill 0` or `STRATA_ERNIE_PREFILL=0`). Its attention still
runs a row at a time; the FFN and the experts run in batches. Its logits differ from the token path's by KL 0.006-0.03
(the prompt path's rounding). Decode is 21.7 tok/s (RTX 5090 on PCIe Gen4 x4, a 36 GB RAM tier, iGPU off, a 4K prompt + 512,
median of 3; 14.3 tok/s held to 24 GB with `STRATA_GLM_VRAM_GB=24`, the prompt a token at a time ~13.8;
the batched prompt at 24 GB is not measured). The experts that do not fit the
GPU go to the RAM tier, the rest are read from the SSD: setup sets `STRATA_GLM_RAM_GB` by the PC's RAM (48 GB -> 30,
64 -> 46, 96 GB and up -> 60).

**Quality** (the engine on this IQ2_XXS against the engine on our own MXFP4 + BF16 pack of the original weights;
KL(MX || IQ2) a position, median in brackets):

| text | positions | KL mean (median) | same top token |
| --- | ---: | --- | ---: |
| raw English | 311 | 0.210 (0.056) | 87.5% |
| plain text, 2,338 tokens (past 2,176: 0.130) | 2,336 | 0.165 (0.064) | 86.6% |
| English chat, the answer | 121 | 0.395 (0.023) | 81.8% |
| Japanese chat, the answer | 121 | 1.01 (0.0004) | 83.5% |

The large values sit at a few positions where MultiMax makes both distributions very peaked and they pick different
tokens; the Japanese mean is higher than the English one, its median is not. Xylolabs' own numbers (llama.cpp against
the original model): chat 0.252 / 84.0%. Greedy English and Japanese answers are right, and a needle in a 4.6K chat is
found.

**Thinking.** `reasoning_effort` low / medium / high (high when absent; the server's max is high), `"none"` or
`chat_template_kwargs: {"enable_thinking": false}` closes the think block. The reasoning comes back as reasoning (up to
`</ernie:think>`), a turn ends at `<|ernie:im_end|>`. Not yet: batched attention in the prompt path, a drafter (DSpark: Xylolabs'
files have no DSpark head), tool calls as OpenAI / Anthropic calls (the model's `<ernie:tool_call>` blocks come back as
text), conversation slots, AMD (HIP).

## NemoChonk-Nano (beta)

The engine runs Mistral's [NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) ("Mistral 5 Nano"; GGUF architecture `nemochonk`: 40
blocks over 3 residual streams, 32 of them gated-delta-product mixers and 8 attention blocks with one KV head, and a
latent MoE of 512 experts, top 10, in 28 blocks) from third-party GGUFs, as their makers quantized them. Each is its own
`--model`, with `--quant` where a repo has two files set up; every file is pinned to a commit and checked against its
SHA-256. **zephel01's Q6_K-MXFP4 (`--model nemochonk-nano-q6`) is the recommended file**: the experts in Mistral's own MXFP4 as
released, every other matrix Q6_K. Those are read whole for every token, so it decodes ~10% faster than the Q8_0 files
(RTX 5090, 128K: 168-173 tok/s; UD-Q4_K_XL 156), and it is a little further from the original (KL against llama.cpp
on BF16: 0.0028 since v1.3.287, remade with an importance matrix - 0.0034 before; UD-Q4_K_XL 0.0014) - take UD-Q4_K_XL
for the closest file. Its Q4_K-MXFP4 (`--model nemochonk-nano-q4`, v1.3.287) has the dense weights in Q4_K: ~6% faster
again (180-184 tok/s), KL 0.0154. It, unsloth's UD-Q4_K_XL,
lmstudio-community's MXFP4_MOE (as fast as UD) and ggml-org's MXFP4 (BF16, closest to llama.cpp, ~117 tok/s decode) are measured; the others load, but are
not fully measured:

| `--model` | file | size | experts | for |
| --- | --- | ---: | --- | --- |
| `nemochonk-nano-q6` | [zephel01](https://huggingface.co/zephel01/NemoChonk-Nano-95B-A7B-Preview-GGUF)'s `Q6_K-MXFP4` (2 shards; **recommended, measured**) | 54.2 GB | 47.9 GB, Mistral's own MXFP4; the rest Q6_K | a 24-32 GB GPU + 64 GB RAM |
| `nemochonk-nano-q4` | zephel01's `Q4_K-MXFP4` (2 shards; measured, faster, further from the original) | 53.4 GB | 47.9 GB, Mistral's own MXFP4; the rest Q4_K | a 24-32 GB GPU + 64 GB RAM |
| `nemochonk-nano-ud` | [unsloth](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF)'s `UD-Q4_K_XL` (2 shards; measured, closest to the original) | 53.4 GB | 47.9 GB, Mistral's own MXFP4; the rest Q8_0 | a 24-32 GB GPU + 64 GB RAM |
| `nemochonk-nano` | [AtomicChat](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-GGUF)'s `IQ2_XXS` (the default) | 28.9 GB | 23.5 GB, IQ2_XXS (Q2_K down in 2 layers) | a 32 GB GPU: all in VRAM |
| `nemochonk-nano --quant Q4_K_M` | AtomicChat's `Q4_K_M` (2 shards) | 59.1 GB | 55.7 GB, Q4_K / Q6_K | a 24-32 GB GPU + 64 GB RAM |
| `nemochonk-nano-unc` | [AtomicChat's Uncensored](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF) `IQ2_XXS` (refusals edited out by its maker) | 28.9 GB | as above | a 32 GB GPU |
| `nemochonk-nano-unc --quant Q4_K_M` | its `Q4_K_M` (2 shards) | 59.1 GB | as above | a 24-32 GB GPU + 64 GB RAM |
| `nemochonk-nano-ggml` | [ggml-org](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF)'s `IQ2_M` (llama.cpp's own conversion) | 37.0 GB | 29.8 GB, IQ2_S / IQ3_S | a 32 GB GPU + 32 GB RAM |
| `nemochonk-flash` (v1.3.295) | NemoChonk-**Flash**-422B-A24B: [Xylolabs' GSQ-RCO](https://huggingface.co/Xylolabs/NemoChonk-Flash-422B-A24B-Preview-GSQ-RCO-GGUF) `IQ2_XXS` ([MODELS](MODELS.md#nemochonk-flash-beta)) | 124.7 GB | 112.6 GB, IQ2_XXS mix | a 32 GB GPU + 96 GB RAM or more |
| `nemochonk-nano-ggml --quant MXFP4` | ggml-org's `MXFP4` (every other matrix BF16) | 59.9 GB | 47.9 GB, Mistral's own MXFP4 | a 32 GB GPU + 64 GB RAM |
| `nemochonk-nano-lms` | [lmstudio-community](https://huggingface.co/lmstudio-community/NemoChonk-Nano-95B-A7B-Preview-GGUF)'s `MXFP4_MOE` (2 shards) | 55.2 GB | 47.9 GB, Mistral's own MXFP4 | a 24-32 GB GPU + 64 GB RAM |
| `nemochonk-nano-chips` (v1.3.303) | [Kujirachan's CHiPS-Abliterated](https://huggingface.co/Kujirachan/NemoChonk-Nano-95B-A7B-Preview-CHiPS-Abliterated-GGUF) `UD-Q4_K_XL` (2 shards; unsloth's file with refusals reduced by its maker; measured) | 53.4 GB | 47.9 GB, Mistral's own MXFP4; the rest Q8_0 | a 24-32 GB GPU + 64 GB RAM |
| `nemochonk-nano-chips --quant ...` | its `UD-IQ2_XXS` / `UD-Q2_K_XL` / `UD-IQ3_XXS` / `UD-Q3_K_XL` / `UD-Q8_K_XL` (measured) | 26.8 / 38.3 / 41.4 / 49.9 / 58.0 GB | 23.8 / 34.3 / 37.3 / 45.5 / 47.9 GB | UD-IQ2_XXS: a 32 GB GPU, all in VRAM; the others: + 32-64 GB RAM |

The configs are `abyss-nemochonk-nano-q6-q6_k-mxfp4.json`, `abyss-nemochonk-nano-q4-q4_k-mxfp4.json`, `abyss-nemochonk-nano-ud-q4_k_xl.json`, `abyss-nemochonk-nano-iq2_xxs.json`,
`abyss-nemochonk-nano-q4_k_m.json`, `abyss-nemochonk-nano-unc-iq2_xxs.json`, `abyss-nemochonk-nano-unc-q4_k_m.json`,
`abyss-nemochonk-nano-ggml-iq2_m.json`, `abyss-nemochonk-nano-ggml-mxfp4.json`,
`abyss-nemochonk-nano-lms-mxfp4_moe.json` and `abyss-nemochonk-nano-chips-<quant>.json` (`q4_k_xl` for UD-Q4_K_XL), with the model card's sampling (temperature 1.0, top_p 1.0, min_p 0.005).
The experts that do not fit the GPU go to the RAM tier: setup sets `STRATA_GLM_RAM_GB` by the PC's RAM (32 GB -> 20,
64 -> 46, 96 GB and up -> 60, which holds every expert of the largest file). During decode the RAM tier's experts are
computed on the CPU (the CPU lane, on by default; `STRATA_NC_CPU_LANE=0` sends them over PCIe instead). The "for" column
of the files other than UD-Q4_K_XL is computed from the files' sizes, not measured.

**Measured** (unsloth's UD-Q4_K_XL, RTX 5090 at PCIe Gen4 x4 + 121 GB RAM, RAM tier 60 GB):

| | |
| --- | --- |
| quality | llama.cpp perplexity 11.7226; Abyss against llama.cpp on the same file KL 0.00134, the same top token at 98.0% |
| decode | 156-159 tok/s (the CPU lane on); llama.cpp on the same file 90.9 tok/s (`-ncmoe 19`) |
| prompt | 2K 1,292 tok/s, 8K 3,187, 16K 4,458, 32K 5,682, 64K 5,875 (llama.cpp pp2048: 229) |
| long context (v1.3.282) | through the server with `--max-context 131072`, 2 runs each: a chat prompt of 8K / 32K / 125K tokens is read at 4,434-4,863 / 6,739-6,762 / 5,838-5,840 tok/s and its answer decodes at 125-136 / 123 / 107-108 tok/s; llama-server on the same file (`-c 135168 -ncmoe 21`): 182 / 184 / 183 tok/s and 80 / 79 / 73 - the 125K prompt takes 21 s against 11 min 24 s. Against llama.cpp at depth: KL 0.00121 over positions 16K-32K of a 32K text (the same top token at 98.7%); 0.00134 over 128 positions at 125K-127K, from its top 1,000 log-probs (96.9%) |
| load | ~65 s to the server ready |
| server checks | Japanese, `reasoning_effort` low / high, a tool call round trip, a JSON schema, a needle at 14K and 21.8K tokens with a 32K context - all pass. With a 128K context (v1.3.282): needles at 30K, 62K and 125K tokens (62K and 125K in English and in Japanese) and a picture with 70K tokens of text after it - all pass. With a 256K context (`--context 262144`): needles at 251K in English and in Japanese pass, the prompt read at 4,448-4,510 tok/s and a 251K prompt's answer decoded at 92 tok/s. The engine by itself finds the 127K needle with the GPU held to 16 and to 12 GB (prompt 4,744 / 3,363 tok/s, decode 75 / 73) |

**License:** the Mistral 5 Ecosystem Open-Weight License (`LICENSE.md` in each repo): open for use and self-hosting;
offering the model as a service to others, or use by an organisation with more than $1B of yearly revenue, needs a
commercial license from Mistral.

**In this version** prompts go through a batched prompt path (the gated delta product in chunks, the DSA indexer, the
lend shadow), and the context is **131,072 tokens** (v1.3.282; 32,768 before): the engine has the DSA indexer, the server was
measured at 128K and at 256K (setup writes `--max-context 131072`; `--context` takes up to 262,144 and a longer one is held
to that). A long context costs little VRAM here - the 8 attention layers keep one KV head of 256, 1.0 GB at 128K as FP16
and mapped as the conversation grows, and the indexer's keys take 0.27 GB (twice both at 256K) - so this model has no int8 KV cache. The
MTP draft block is opt-in (`STRATA_NC_MTP=1`; unsloth's `mtp/` folder is read when it is beside the quant's): from v1.3.282 its
verify window keeps the RAM tier's experts on the CPU lane, so it no longer halves decode - code and short answers gain
12-14%, long prose and Japanese answers stay within 2% of plain decode (the numbers: `STRATA_NC_MTP` in the settings table). **Images** from v1.3.279, on every key:
setup asks (unsloth's `mmproj-BF16.gguf`, 3.38 GB, and `strata-vision`; `--no-vision` skips it), a picture is a row
for every 28 x 28 pixels, up to 2,116 image tokens ([docs/SETTINGS](SETTINGS.md#images-on-nemochonk-nano)). The
image tower is the base model's, so the other makers' files read unsloth's too. Not yet: conversation slots, a layer split across GPUs. AMD: text runs from the release after v1.3.329 (before it the first longer prompt crashed the engine); a Radeon AI PRO R9700 with 48 GB of RAM tier writes 43 tok/s and reads 31K tokens in 11 s (Q6_K-MXFP4), images not checked there.

**The chat template.** ggml-org's and lmstudio-community's files carry Mistral's template (tools, reasoning between
`[THINK]` and `[/THINK]`, `reasoning_effort` low / high / max in `[MODEL_SETTINGS]`, high when absent). AtomicChat's
files carry a simplified one - system / user / assistant text only: no tools, no `[THINK]`, `reasoning_effort` low by
default - which the server does not read as the model's template. Setup therefore puts Mistral's template into those
packs (`tokenizer/chat_template.jinja`) and keeps AtomicChat's beside it as `chat_template.gguf.jinja`.

**Thinking.** The model has no thinking off: the server's `"none"` (and `enable_thinking: false`) is the template's
`low`, medium / high are `high`, xhigh / max are `max`. The model opens its reasoning itself with `[THINK]`, or answers
at once; a turn ends at `</s>`. Tool calls (`[TOOL_CALLS]name[ARGS]{...}`) come back as OpenAI / Anthropic calls.

## Gemma 4 26B-A4B (beta)

The engine runs Google's Gemma 4 26B-A4B-it (GGUF architecture `gemma4`: 25 sliding-window layers of 1,024 positions
and 5 full-attention layers, 128 experts top 8 plus a dense FFN in every layer). `./setup-deepseek.sh --model gemma4`
sets up [unsloth/gemma-4-26B-A4B-it-GGUF](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF)'s `UD-Q4_K_XL`
(17.0 GB; `--quant Q8_0` for the 26.9 GB file, or any other UD quant of the repo: `UD-IQ2_XXS` .. `UD-Q8_K_XL`) at the
commit it was checked with, each file against Hugging Face's SHA-256, the pack, and `abyss-gemma4-q4_k_xl.json` with the
model card's sampling (temperature 1.0 / top_p 0.95 / top_k 64). The experts that do not fit the GPU go to RAM; the
RAM tier is the generic one (RAM - 12 GB under 48 GB, - 18 under 80, - 34 above). Context without `--context`: 128K on
a 20 GB+ GPU, 64K under it (the model takes 256K; the KV cache is small: ~0.2 GB for the sliding layers plus ~20 KB a
token, 128K ~2.8 GB). One GPU, NVIDIA or AMD (text checked on a Radeon AI PRO R9700); images too since v1.3.278 (the repo's mmproj; "Images on Gemma 4 26B-A4B" in SETTINGS).

**Thinking on / off.** Off by default, as the template's own default: the prompt ends with an empty, closed
`<|channel>thought\n<channel|>`. Any `reasoning_effort` other than `"none"`, or
`chat_template_kwargs: {"enable_thinking": true}`, turns it on (`<|think|>` in a system turn; Gemma has no effort
levels); the reasoning (`<|channel>thought ... <channel|>`) comes back as `reasoning_content`. A turn ends with
`<turn|>`. **Tool calls** in the model's own notation (`<|tool_call>call:NAME{key:<|"|>text<|"|>,n:2}<tool_call|>`) come
back as OpenAI / Anthropic tool calls; results go back in the same turn as `<|tool_response>response:NAME{...}`. Speeds
and checks: 202 tok/s decode on an RTX 5090 (UD-Q4_K_XL, 4K prompt, all in VRAM), 173 held to 12 GB; prompts are
read in batches from v1.3.318, ~15,000 - 17,000 tok/s ([docs/MODELS](MODELS.md#gemma-4-26b-a4b-beta)). **Images** from v1.3.278: setup asks (unsloth's
`mmproj-BF16.gguf`, 1.19 GB, and `strata-vision`; `--no-vision` skips it), a picture is 70-280 rows
([docs/SETTINGS](SETTINGS.md#images-on-gemma-4-26b-a4b)). A Radeon AI PRO R9700 writes 95 tok/s and reads 30K tokens in 6.4 s; images are not checked on AMD.

## Muse-Glimmer-1.5-30B (beta)

The engine runs Meta's Muse-Glimmer-1.5-30B (Apache-2.0; GGUF architecture `muse-glimmer`): a dense 28B model with 52
layers, 39 with a 2,048-position sliding window (RoPE) and 13 with global attention (no RoPE), GQA 32 / 2 with q / k
norms, a sigmoid output gate per channel, sandwich norms and a logit softcap. `./setup-deepseek.sh --model muse-glimmer`
sets up unsloth's [GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) at commit `29b3d2c` - `UD-Q4_K_XL`
(15.7 GB, the default) or `--quant Q8_0` (29.6 GB) - checked against Hugging Face's SHA-256, the pack, and a config with
the model card's sampling (temperature 1.0, top_p 0.95, top_k 64). The FFN rows that do not fit the GPU go to RAM.
One GPU, NVIDIA or AMD (a Radeon AI PRO R9700 writes 36 - 38 tok/s, 55 - 79 with the DFlash drafter, and reads 32K tokens in 26 s). **Images** from v1.3.279: setup asks (unsloth's `mmproj-Muse-Glimmer-1.5-30B-BF16.gguf`, 3.85 GB,
and `strata-vision`; `--no-vision` skips it), a picture is up to 1,024 rows; the encoder stays on the GPU where it fits
beside the model (a 32 GB card with UD-Q4_K_XL), else it runs on the CPU
([docs/SETTINGS](SETTINGS.md#images-on-muse-glimmer-15-30b)).

**Speed and quality.** RTX 5090, all in VRAM; decode tok/s after a short chat prompt without drafts, prompts tok/s;
llama.cpp is llama-bench on the same file:

| file | decode, Abyss / llama.cpp | prompt 2K / 8K / 32K, Abyss | llama.cpp |
| --- | ---: | ---: | ---: |
| `UD-Q4_K_XL` | 87 / 85 | 4,427 / 4,283 / 3,920 | 4,223 / 4,006 / 3,738 |
| `Q8_0` | 53 / 53 | 4,229 / 4,053 / 3,812 | 4,104 / 3,918 / 3,665 |

KL against llama.cpp on the same file (UD-Q4_K_XL, 4,599 positions): 0.00037, the same top token 99.3%.

**Drafts.** The n-gram drafts are on by default. The repo's DFlash-2 drafter is opt-in:
`./setup-deepseek.sh --model muse-glimmer --dflash` downloads `dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf` (2.96 GB, pinned
to the GGUFs' commit, size and SHA-256 checked) and writes `STRATA_MUSE_DFLASH=<the file>` into the config's env
(`--no-dflash` takes it out again; the file stays). It takes about 3.1 GB of VRAM - it fits beside UD-Q4_K_XL and the
resident image encoder on a 32 GB card, and requests with pictures use it too; when the FFN would not fit beside it
(Q8_0 on a 32 GB GPU) the drafter is dropped and the model runs without it. UD-Q4_K_XL, 128-512 greedy tokens:
114-209 tok/s (code fastest, Japanese slowest) against 87-101 with the n-gram drafts; the output is the same as
without drafts. From v1.3.282 the verify window reads Q4_K weights against activations packed a dot call (the same
bits, 12-21% faster at 5-8 columns) and the drafter's output head runs on the int8 path.

**Other makers' files (v1.3.284).** Three more keys set up the same model from other repos - each pinned to a commit,
size and SHA-256 checked, the same engine path, template, sampling and server; images on all of them:

| key | file | size | decode, Abyss / llama.cpp | prompt 2K | KL against llama.cpp | `--dflash` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `muse-glimmer-meta` | Meta's own [INT4-Q4_K](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) (commit `916bf4e`) | 15.7 GB | 87 / 87 | 4,486 / 4,220 | 0.00037 | 139-200 |
| `muse-glimmer-unc` | AtomicChat's [Uncensored](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF) Q4_K_M (commit `8ef2a4b`) | 16.9 GB | 79 / 82 | 4,247 / 3,998 | 0.00048 | 150-153 |
| | the same, `--quant IQ4_XS` | 15.2 GB | 88 / 91 | 4,401 / 4,511 | 0.00049 | 128-152 |
| `muse-glimmer-chips` | Kujirachan's [CHiPS-Abliterated](https://huggingface.co/Kujirachan/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-GGUF) UD-Q4_K_XL (commit `db97750`) | 15.7 GB | 87 / 87 | 4,464 / 4,208 | 0.00042 | 107-173 |
| `muse-glimmer-abl` | orcarouter's [abliterated](https://huggingface.co/orcarouter/Muse-Glimmer-1.5-30B-abliterated-GGUF) Mix-18G (commit `0b33827`; v1.3.285) | 18.0 GB | 74 / 78 | 3,913 / 3,928 | 0.00049 | 109-140 |
| | the same, `--quant Mix-12G` | 12.0 GB | 94 / 98 | 4,131 / 4,004 | 0.00056 | 129-163 |
| `muse-glimmer-gsq` | ISTA-DASLab's [GSQ-RCO](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) IQ3_XXS (commit `50d3ef7`; v1.3.288) | 12.6 GB | 102 / 107 | 3,027 / 3,707 | 0.00041 | 106-144 |
| | the same, `--quant IQ2_XS` | 11.0 GB | 114 / 119 | 2,868 / 3,598 | 0.00041 | - |
| | the same, `--quant IQ2_S` | 11.8 GB | 108 / 113 | 3,028 / 3,560 | 0.00042 | - |
| | the same, `--quant IQ3_S` | 13.4 GB | 96 / 102 | 3,131 / 3,816 | 0.00040 | - |
| `muse-glimmer-ora` | Ora Computing's [3.1bpw](https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF) (commit `58f7004`; v1.3.290) | 10.7 GB | 100 / 102 | 3,748 / 3,858 | 0.00049 | 95-158 |
| | the same, `--quant 2.5bpw` | 8.9 GB | 114 / 115 | 4,004 / 3,893 | 0.00057 | - |
| `muse-glimmer-huihui` | huihui-ai's [abliterated](https://huggingface.co/huihui-ai/Huihui-Muse-Glimmer-1.5-30B-abliterated-GGUF) UD-Q4_K_XL (commit `fe43a2f`; v1.3.299) | 15.7 GB | 87 / 87 | 4,460 / 4,188 | 0.00043 | 136-196 |
| `muse-glimmer-heretic` | synthetic0x's [Heretic](https://huggingface.co/synthetic0x/Muse-Glimmer-1.5-30B-Heretic-GGUF) Q4_K_M (commit `80365b3`; v1.3.303) | 16.9 GB | 84 / 87 | 5,054 / 4,806 | 0.00065 | 160-165 |
| | the same, `--quant IQ4_XS` | 15.2 GB | 92 / 96 | 5,282 / 5,474 | 0.00060 | 140-179 |
| `muse-glimmer-lucid` | mrfakename's [abliterated](https://huggingface.co/mrfakename/Muse-Glimmer-1.5-30B-abliterated-GGUF) INT4-Q4_K (commit `765cb7a`; v1.3.303) | 15.7 GB | 92 / 93 | 5,283 / 4,990 | 0.00050 | 140-220 |
| | the same, `--quant Q4_K_M` | 16.9 GB | 84 / 87 | 5,007 / 4,762 | 0.00076 | 131-170 |

The two keys of v1.3.303 were measured on another PC (the same GPU, a Ryzen 9 9950X) and another text (5,110 positions):
compare them with the llama.cpp numbers beside them, not with the rows above.

- **Meta's file** holds the INT4 weights of its quantization-aware training, stored as Q4_K. Setup takes the repo's own
  image encoder (`mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`, 1.66 GB) and, with `--dflash`, its INT4 drafter
  (`dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, 1.88 GB; the engine serves the drafter's BF16 conv projections and
  selector as Q8_0 rows). License: Apache-2.0; the repo also carries Meta's use policy (`USAGE_POLICY.md`) - read it
  before you use the model.
- **The two with refusals edited out** (by their makers; nothing is edited here) use unsloth's image encoder -
  AtomicChat's own mmproj is the same file, Kujirachan's repo has none - and, with
  `--dflash`, Meta's INT4 drafter: it was trained on the original weights, and the edited ones still keep most of its
  drafts (the column above; the output is the same as without it). What such a model writes is the user's
  responsibility.
- AtomicChat's files have one position among the 4,599 measured where the model's own output flips between two
  answers (llama.cpp against itself at another batch size moves there by a KL of 11-12 too); the KL above leaves it
  out. With the Q4_K / Q6_K mix of the two Q4_K_M files and with IQ4_XS, decode is 2-4% behind llama.cpp.
- **orcarouter's abliterated** (v1.3.285; refusals removed by its maker): two mixed builds in llama.cpp's own types
  with an importance matrix - Mix-18G (Q4_K / Q5_K / Q6_K, IQ3_S in the first layers' attn_q and ffn_down) and
  Mix-12G (mostly IQ2_S / IQ3_XXS / IQ3_S). Its maker says long reasoning and math clearly degrade in Mix-12G: take
  Mix-18G for those (llama.cpp's perplexity on our text: 11.88 against 12.29). The repo is gated: accept its terms on
  Hugging Face with the account of your token first. Images use the repo's own Q8_0 mmproj
  (`mmproj-Muse-Glimmer-1.5-30B-abliterated-Q8_0.gguf`, 2.06 GB; 2.9 GiB resident instead of 4.6, the same answers
  as with the BF16 file, which is unsloth's byte for byte); `--dflash` Meta's INT4 drafter, as for the two above.
  License: Apache-2.0; the repo also carries Meta's use policy (`USAGE_POLICY.md`, the same as Meta's) - read it
  before you use the model. Decode is 4-5% behind llama.cpp on both builds. What such a model writes is the user's
  responsibility.

**Server.** `reasoning_effort` low / medium / high / xhigh (default xhigh, the template's own); thinking cannot be turned
off. The model addresses each message: `self` is the reasoning (`reasoning_content`), `commentary` and `user` the answer.
Tool calls in the model's `atem` form come back as OpenAI / Anthropic tool calls. Not yet: conversation slots.

## llm-jp-4.2-8b-thinking (beta)

The engine runs LLM-jp's llm-jp-4.2-8b-thinking (Apache-2.0; GGUF architecture `llama`), a dense 8B for Japanese and
English: 32 layers, 32 query and 8 KV heads, positions to 65,536 tokens. `./setup-deepseek.sh --model llmjp42-8b` sets up
the makers' own [llm-jp/llm-jp-4.2-8b-thinking-GGUF](https://huggingface.co/llm-jp/llm-jp-4.2-8b-thinking-GGUF) at commit `65a67ff` - `Q4_K_M` (5.5 GB, the default) or
`--quant BF16` (17.2 GB) - checked against the SHA-256, the pack, and `abyss-llmjp42-8b-q4_k_m.json` with a 65,536 context
and the model card's sampling (temperature 0.8, top_p 1.0, top_k 64). NVIDIA only (CUDA; it has not run on an AMD GPU), one
GPU, text only. Other GGUFs of the `llama` architecture are not set up: the engine reads the architecture, but the
tokenizer and the chat format here are this model's.

**Speed and accuracy.** RTX 5090, all in VRAM, greedy, tok/s; llama.cpp is llama-bench on the same file. Abyss is slower
than llama.cpp on new text (decode 3-7%, prompts 5-45%) and faster where the text repeats: with Q4_K_M a file rewritten
with one edit runs at 679 tok/s, 242 without drafts. The KL compares the two programs on the same file (6,132 positions),
not the file's own loss; llama.cpp against itself without flash attention gives 0.0045 on Q4_K_M:

| file | prompt 2K / 8K / 32K, Abyss | llama.cpp | decode, Abyss / llama.cpp | KL to llama.cpp, token / prompt path | same top token |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Q4_K_M` (**default**, 5.5 GB) | 16,250 / 14,370 / 9,100 | 17,137 / 15,477 / 10,683 | 248 / 266 | 0.0044 / 0.0030 | 98.2% |
| `BF16` (17.2 GB) | 6,970 / 9,510 / 6,590 | 12,554 / 11,665 / 8,764 | 98 / 101 | 0.0003 / 0.0003 | 99.4% |

**VRAM and long texts.** Q4_K_M with the 65,536 context takes about 14 GB on a 32 GB card. Held to 12 GB
(`STRATA_GLM_VRAM_GB=12`, on the RTX 5090) it decodes as fast; held to 8 GB, with FFN rows in RAM, 62-115 tok/s; the answers
are the same tokens. The context goes to 65,536, the model's attention to a long text does not: asked for one fact placed in
a manual, it found it in 6 of 6 texts of 9-12K tokens, 3 of 9 of 22-39K and 0 of 3 of 60K. llama.cpp gives the same answers
on the same file, right and wrong.

**Drafts.** There is no drafter; text that repeats is copied, up to 7 tokens a window (`STRATA_Q35_COPY_K`;
`STRATA_DS4_SPEC=0` turns it off). The answers are the same tokens either way.

**Server.** `reasoning_effort` low / medium / high (medium when a request sets none, the template's own; the model card
recommends high). Thinking cannot be turned off: a request that asks for it gets low. The model writes OpenAI's Harmony
format: `analysis` comes back as `reasoning_content`, `final` as the answer, calls to functions as OpenAI / Anthropic tool
calls. Not yet: a second GPU, conversation slots, a drafter.

## Nemotron-Labs Cascade-3-30B-A3B (beta)

The engine runs NVIDIA's Nemotron-Labs Cascade-3-30B-A3B (OpenMDW-1.1; GGUF architecture `nemotron_h_moe`), a 30B MoE
with about 3B active built for agentic coding: 52 layers - 23 Mamba-2 mixers (conv, the selective scan, a group RMS
norm), 23 MoE layers (128 routed experts, top 6 behind a sigmoid router, plus a shared expert; ReLU^2) and 6 attention
layers without positions (32 query heads, 2 KV heads of 128) - on the token path and the batched prompt path.
`./setup-deepseek.sh --model cascade3` sets up our
[zephel01/Nemotron-Labs-Cascade-3-30B-A3B-GGUF](https://huggingface.co/zephel01/Nemotron-Labs-Cascade-3-30B-A3B-GGUF)
at commit `5ef65e7` - `IQ4_NL` (18.9 GB, the default), `--quant Q4_0` (18.9 GB) or `--quant Q5_0` (22.6 GB): the routed
experts in that type with our importance matrix, every other matrix Q8_0 - checked against the SHA-256, the pack, and
`abyss-cascade3-iq4_nl.json` with a 65,536 context and NVIDIA's sampling (temperature 1.0, top_p 0.95). **License:**
OpenMDW-1.1 (`LICENSE` in the repo): permissive, commercial use included; keep the license and NVIDIA's notices.
One GPU, NVIDIA or AMD (a Radeon AI PRO R9700 writes ~130 tok/s and reads 39K tokens in 7.7 s), text only.

**The whole file in VRAM.** The engine has no CPU lane for this model's experts yet, so the file, the context and the
prompt path's room have to fit one GPU: about 21.8 GB with IQ4_NL or Q4_0 and a 64K context (a 24 GB card), 25.5 GB
with Q5_0 (a 32 GB card). Setup checks it in its first step and stops before anything is downloaded when the GPU is
smaller, naming the file that fits. The repo's Q8_0 file (33.6 GB) is not set up: it does not fit a 32 GB GPU. On a 24
GB card every expert stays in VRAM; a long prompt borrows part of the expert pool and pushes a few out for a while
(VRAM held to 22-23.6 GB: decode 286-336 tok/s, 173-215 on the first answer after a 17K-token prompt; 348 on a 32 GB
RTX 5090).

**Speed and quality.** RTX 5090, all in VRAM; prompts of 512 / 2,048 / 8,192 tokens and decode over 128 tokens, tok/s;
llama.cpp is llama-bench on the same file. A short prompt is slower here: about 60 ms of a prompt do not depend on its
length. KL against the BF16 model evaluated exactly (5,110 positions, the token path / the prompt path; llama.cpp's
GPU run of the same file in brackets):

| file | prompt 512 / 2,048 / 8,192, Abyss | llama.cpp | decode, Abyss / llama.cpp | KL |
| --- | ---: | ---: | ---: | ---: |
| `IQ4_NL` | 6,344 / 14,830 / 18,661 | 14,394 / 14,089 / 13,522 | 348 / 342 | 0.0270 / 0.0264 (0.0348) |
| `Q4_0` | 5,947 / 14,105 / 18,221 | 14,855 / 14,277 / 13,751 | 354 / 345 | 0.0453 / 0.0449 (0.0485) |
| `Q5_0` | 5,858 / 13,885 / 18,172 | 13,373 / 12,914 / 12,507 | 339 / 334 | 0.0159 / 0.0160 (0.0259) |

**Drafts (v1.3.317).** Text that repeats is copied in windows the model checks (`STRATA_NH_WINDOW`), always on. The
files have no drafter; `./setup-deepseek.sh --model cascade3 --dflash` downloads one trained for this model (leventct's
DFlash 2, LeVraiCNL's Q8_0 GGUF, 0.57 GB, OpenMDW-1.1; ~1.3 GB of VRAM) and sets `STRATA_NH_DFLASH`; `--no-dflash`
takes it out. The answers stay the same. IQ4_NL on an RTX 5090, 800 tokens through the server, tok/s without either ->
copies -> copies and drafter: Japanese 352 -> 356-358 -> 355, chat 352 -> 349 -> 346, code 352 -> 379 -> 461, JSON 352 ->
437 -> 646, an edit of given text 345 -> 1,073 -> 1,053. It rests while the answer is Japanese, where its drafts miss.
Held to 22 GB of VRAM (300 tokens, mean of the six texts): 346 -> 459.

**Server.** The chat template is the GGUF's own (ChatML with `<think>`; the prompt starts with the BOS, as llama.cpp's
does). Thinking is on by default; `chat_template_kwargs: {"enable_thinking": false}` turns it off. Tool calls (the
model's Qwen3-Coder style `<tool_call><function=...>` blocks) come back as OpenAI / Anthropic tool calls. Not yet: the experts in RAM (the CPU lane), a second GPU, conversation slots.

## Ling-3.3-flash (beta)

`./setup-deepseek.sh --model ling33` (Xylolabs' IQ2_M, 194.4 GB) writes `abyss-ling33-iq2_m.json`: a 65,536 context, temperature 1.0,
top_p 0.95, top_k 20, the disk tail skip at 3; it asks about images (the repo's 0.9 GB mmproj on `abyss-vision`; `--no-vision` skips
it). The experts are 176 GB: 9-24 tok/s on an RTX 5090 with a 60 GB RAM tier, and made for 192 GB of RAM. Conversation slots work as on
Ling-3.2-air; `STRATA_LING_MTP` does not apply. NVIDIA, one GPU. What was measured: [MODELS](MODELS.md#ling-33-flash-beta).

**FITQ 2.0 checkpoint (experimental).** Abyss also reads `BobClawblaw/Ling-3.3-flash-FITQ2-2.5bpw-dense4bpw`
(171.82 GiB: dense `fq4`/`plain8` 4 bpw + 68 x 512 `fq2p5` experts). There is no setup flag yet: point `--glm-pack` at
the snapshot's `pack/`:
`build-linux/abyss --glm-pack <snapshot>/pack --max-context 262144 --prefill auto`, or the same in a `serve/server.py`
config. Tested on an RTX 5090 + 184 GiB RAM with `STRATA_GLM_RAM_GB=176` and `STRATA_GLM_RAM_RESIDENT=1` (all 34,816
experts in VRAM/pinned RAM, 157.87 GiB RAM tier, `disk 0.00`): decode 22.7 tok/s median (19.3-39.4), ABBA against
IQ2_M 34.84 vs 32.30 tok/s at 512 context and 20.09 vs 22.63 at 2K context, prefill 4K/16K/32K 651/1143/1268 tok/s (split-M prompt
MMA), 9 probes 8/9 as IQ2_M. Adaptive n-gram/copy drafts are enabled for Ling (up to 5 drafts a window,
verified on the token path): a 367-token verbatim copy took 14.7 s = 25.0 tok/s against 16.9 s = 21.7 tok/s without
drafts, with an identical greedy answer when the CPU lane is off. Vision uses the standard
`mmproj-Ling-3.3-flash-F16.gguf` on `abyss-vision`; there are no MTP/NextN weights in the pack.
Uniform code-7/rot-128 experts only; `STRATA_FITQ_PROMPT_M` (default 32) tunes the prompt block rows.
Details: [FITQ 2.0](fitq2/README.md), [MODELS](MODELS.md#ling-33-flash-beta).

## GLM-5.4 (beta)

`./setup-deepseek.sh --model glm54` (AtomicChat's GSQ-RCO IQ1_M, 185 GB) or `--model glm54-unc` (their uncensored one) writes
`abyss-glm54-iq1_m.json` / `abyss-glm54-unc-iq1_m.json`: a 32,768 context, temperature 1.0, top_p 0.95, the disk tail skip at 3.
It is slow - 4-5 tok/s on an RTX 5090 with a 60 GB RAM tier - and made for 192 GB of RAM; send `"reasoning_effort": "low"`, or it
thinks at full effort. One conversation at a time, text only, no drafts, NVIDIA only. What was measured, and the skip's cost:
[MODELS](MODELS.md#glm-54-beta).

## Xing4.1-Flash (beta)

XingChen-AGI's [Xing4.1-Flash](https://huggingface.co/XingChen-AGI/Xing4.1-Flash) (Apache-2.0, 285B with 17B active) has the shape of Xing4.1-Preview below, with **IndexShare**:
12 of its 45 layers have a DSA indexer of their own, and the other 33 attend the positions the last of those chose (GGUF key `deepseek32.attention.indexer.types`).
`./setup-deepseek.sh --model xing41-flash` sets up one of our two GGUFs ([zephel01/Xing4.1-Flash-GGUF](https://huggingface.co/zephel01/Xing4.1-Flash-GGUF), made from the official checkpoint), the one that suits the PC's RAM; `--quant` picks the other:

- `32G96G` (91.4 GB, IQ2_XS experts): speed, for a 32 GB GPU + 96 GB RAM.
- `32G128G` (116.8 GB, IQ3_XXS experts): quality, for a 32 GB GPU + 128 GB RAM.

Everything but the routed experts is Q8_0. Measured on an RTX 5090 + 192 GB of DDR5-5200; the numbers are in [MODELS](MODELS.md#xing41-flash-beta). Sampling, thinking on / off and the limits
(one GPU, NVIDIA only, one conversation, text and tool calls only, a 32K context, `STRATA_DS32_MTP=1` opt-in) are Xing4.1-Preview's.

## Xing4.1-Preview (beta)

The engine runs XingChen-AGI's [Xing4.1-Preview](https://huggingface.co/XingChen-AGI/Xing4.1-Preview) (Apache-2.0,
285B with 17B active; GGUF architecture `deepseek32`, DeepSeek V3.2's shape: 45 MLA layers with a DSA indexer - past
2,048 positions each query attends to the indexer's best 2,048 - the first 3 with a dense FFN, the other 42 with 256
experts top 8 plus a shared one). Token by token and with the batched prompt path; an MLA layer keeps only its latent
rows (no V cache). Our [zephel01/Xing4.1-Preview-32G96G-GGUF](https://huggingface.co/zephel01/Xing4.1-Preview-32G96G-GGUF)
(91.9 GB, for a 32 GB GPU + 96 GB RAM; made from the official FP8 checkpoint, upcast to BF16: IQ2_XS routed experts
on all 42 MoE layers with our imatrix - 421,888 tokens, mostly Japanese chats in Xing's own template plus English,
Chinese, Japanese, code and math - and everything else Q8_0) sets up with `./setup-deepseek.sh --model xing41` (the
files checked against Hugging Face's SHA-256, the pack, and `abyss-xing41-32g96g.json` with a 32,768 context, temperature
0.8 / top_p 0.95 and `STRATA_GLM_RAM_GB` = RAM - 34 GB (60 on 94 GB, 89 on 123 GB)). The model card's
`repetition_penalty` 1.05 is not applied (the engine has no penalties on this path). NVIDIA only: the path has not run
on an AMD GPU. One GPU: no layer split.

**Thinking on / off.** The template's own `enable_thinking`: on unless a request turns it off with
`reasoning_effort: "none"` or `chat_template_kwargs: {"enable_thinking": false}` (the prompt then ends with
`<_bot></think>`). The model has no effort levels: low / high / max all think the same way. The turn ends with `<_end>`.
Speed on an RTX 5090 (PCIe Gen4 x4) + a 60 GB RAM tier, iGPU lane off: decode 30.8 tok/s, a 4K prompt 590
tok/s (3 runs, medians; the experts all fit the VRAM pool and the RAM tier: no SSD reads); with a 32K prompt (one run)
decode 16.7 tok/s, the prompt 1,226 tok/s. Checked against a float64 reference of the model's math on a 4-layer Q8_0 test file: KL 0.00017 on English,
Japanese and code prompts (token path and prompt path). The context is 32K because that is what this beta was checked
at; longer contexts load, but each of the 45 MLA layers keeps its cache in VRAM (128K takes about 6 GB more than 32K,
which the experts lose). Not yet: the MTP drafter (the MTP layer is in the file - IQ4_XS experts, the rest Q8_0 - but
the pack leaves it out), conversation slots (one conversation at a time), images, AMD (HIP). Tool calls (the model's
`<tool_call>NAME<param_key>..</param_key><param_value>..</param_value>` form) come back as OpenAI / Anthropic tool calls
from v1.3.333 on.

**What it is for.** XingChen-AGI builds Xing4.1-Preview for agentic coding and long agent tasks. Its card (the maker's
own runs) reports SWE-Bench Pro V2 (Hard51) 74.5 against DeepSeek-V4-Flash-0731's 60.8 and GLM-5.3-Flash's 72.7,
Terminal-Bench 2.1 80.8 and AutomationBench 52.3. Our 32G96G wrote working code for all 5 of our small tasks (Python x3,
one of them asked in Japanese, JavaScript, SQL; read by hand). Its weak spot is Japanese proper nouns: on our 12
Japanese fact questions it gets 8 right (the Q8_0 master 11) - river, mountain and author names come out garbled, e.g.
信濺川 for 信濃川. The model card lists Chinese and English only. For Japanese, use DeepSeek V4.1 (`--model v41`) or
Qwen3.8 instead.

## EXL3 quants (GLM-5.3-Flash)

From v1.3.35 the engine also reads [exllamav3](https://github.com/turboderp-org/exllamav3)'s EXL3 quants of
GLM-5.3-Flash, in place from their safetensors; [docs/exl3/README.md](exl3/README.md) has the details. In short:

- **Installing.** `./abyss.sh --setup` lists turboderp's `EXL3-sc_2.10bpw` (88.3 GB) and `EXL3-3.05bpw` (125.3 GB)
  beside Maya's GGUFs and says what each suits on this PC: recommended when RTX 30+ cards hold 80% of it, a quality
  option with an APU iGPU or an AVX-512 CPU for the RAM tier, not for a CPU with AVX2 only. `--model EXL3-sc_2.10bpw`
  skips the question. NVIDIA GPUs only in the setup.
- **Switching.** Each quant gets its own config and start script (`maya-exl3-sc_2.10bpw.json`,
  `run-maya-exl3-sc_2.10bpw.sh`); a GGUF install and an EXL3 install sit side by side. The engine knows an EXL3 pack by
  its `pack/exl3.txt` - no setting.
- **By hand.** `.venv/bin/python tools/exl3_pack.py --model <dir>` (~5 s) writes `<dir>/maya-exl3.gguf` and
  `<dir>/pack/`; start with `--glm-pack <dir>/pack`.
- **What to expect** (RTX 5090 + Radeon 8060S lane + 94 GB RAM, 1,000 scored tokens): sc_2.10bpw nll 1.591-1.598 and
  top-1 63.3-63.7% against Maya-S-v2-IQ2_XXS's 1.634 / 62.3%, at 18.8 ms a token against 15.4 (v1.3.36: the iGPU's
  trellis decode by `v_sad_u8` and `v_dot2_f32_f16`; 22.4 in v1.3.35).

## Several requests at once (`"parallel"`, Inkling 2 Mini, beta)

By default the server answers one request at a time and queues the rest. With Inkling 2 Mini (every expert in VRAM)
the engine can run several together: `"parallel": 4` in the run config (or `--parallel 4` in `args`; `"auto"` picks as
many as leave every expert in VRAM, at most 8; a larger N is cut to that, since an expert outside VRAM would change the
answers). Each request gets a lane of its own (its KV cache and short-convolution states, ~0.97 GB per 16K tokens of
`--max-context`), allocated at start, so a busy server does not run out of memory later; a request beyond N waits in
the queue (FIFO). On a 32 GB card: 8 lanes at 16K tokens, 4 at 40960. A short prompt is read before the rest of a long
one, so a quick question does not wait behind another request's 32K context.

What you can expect (RTX 5090, UD-Q4_K_XL, greedy, 512 tokens; `bench/batch/drive.py` in Abyss-tools):

| what runs | each request's tok/s | time to first token | longest pause between tokens |
| --- | ---: | ---: | ---: |
| one request | 196 | 0.04-0.06 s | 9 ms |
| 2 at once | 128-129 | 0.05-0.11 s | 12 ms |
| 4 at once | 90-92 | 0.01-0.20 s | 15-17 ms |
| 8 at once | 59-62 | 0.01-0.49 s | 21 ms |
| one every second, four in all | 106-131 | 0.01-0.04 s | 12 ms |
| two chats, the second 0.5 s later | 139 each | 0.01-0.03 s | 8 ms |
| a 1,024-token answer while four short questions come and go | 154 (the long one), 127-129 | 0.01-0.03 s | 8-10 ms |
| three streams when an 8K-token prompt arrives | 83-84 (the three) | 1.45 s (the 8K one; alone 1.03 s) | 37 ms (the three) |
| an agent's 8K context (its lane kept it), another 8K 0.3 s later, a short question | 99 / 122 / 88 | 0.15 / 1.29 / 0.23 s | 35 ms |
| the same 8K conversation's next turn (its lane kept it) | 190 | 0.18 s | 8 ms |
| one of three cancelled after 50 tokens | 125-127 (the other two) | - | 15 ms |
| 40960 tokens, 4 lanes: a 16K context, a 32K one 0.5 s later, a short question 1 s later | 61 / 124 / 29 | 2.5 / 7.1 / 1.5 s | 38 ms (while the 32K prompt is read) |

All the requests together: 2 at once 251 tok/s, 4 at once 342, 8 at once 450 (one request: 196).

- **Every answer is the same as alone.** A row of the shared step computes exactly what the request alone computes
  (its own positions, caches and sums in the same order), so each concurrent answer is bit for bit the one it gives
  alone (md5 checked on every request above), and the same as with `"parallel": 1` for prompts up to the prompt
  path's chunk (1,280 tokens on a 32 GB card). A longer prompt is read in those chunks whatever else runs - with
  `"parallel": 1` it goes in one 32K piece, so there its answer can differ in the last bits (as with another `--prefill`
  chunk). A request alone decodes on the usual token path.
- **A new request joins at once.** Its prompt is read between decode steps: a short prompt costs the running streams
  one pause of ~12-20 ms; a long one is read in chunks (`STRATA_PAR_CHUNK`, the prompt path's chunk, ~160 ms each), and
  inside each chunk the running streams take a decode step after every 8 of its 48 layer passes (`STRATA_PAR_YIELD`) -
  the chunk's sums do not change, the streams pause ~35 ms at most (161 ms before) while an 8K prompt is read, and the
  8K prompt's first token comes as soon (1.44 s; 1.50 before). The finished prompt's conversation is copied off the
  card while the others go on (`STRATA_PAR_SNAP_ASYNC`; the copy of an 8K conversation took ~75 ms).
- **Conversation reuse per lane.** A finished request's lane keeps its conversation; a new request takes the free lane
  whose conversation its prompt continues (an agent sending its context again reads only what is new).
- **Cancelling** one request (the client disconnects) ends only that one.
- Not with `"parallel"` above 1: the drafters (`STRATA_INK_DRAFT`, `STRATA_INK_DSPARK`; they read one conversation),
  images, the per-request uncensor / control-vector switches (the engine's defaults apply), penalties and the disk /
  RAM conversation slots. The prompt path gets a 2 GB region of its own (`STRATA_PAR_PREFILL_MB`) instead of borrowing
  the expert pool's tail, so a 16K prompt read alone is somewhat slower than with `"parallel": 1`.
- Other models ignore the key for now (one request at a time).

## Memory and speed

The engine fills the GPU's free VRAM with experts (after the dense weights, 6.2 GB for UD-Q2_K_XL, the caches and the
prompt buffers), sizes a pinned RAM tier from the free RAM, and reads the rest from the SSD when needed. It records
which experts you use (`<pack>/expert_usage.txt`) and loads those first next time.

Measured on one RTX 5090 (PCIe Gen4 x4, 400 W) + 123 GB RAM, no iGPU lane, Abyss v1.3.225 (UD-Q2_K_XL with the GGUF's
Q8_0 attention, context 65536, every expert in VRAM 22 GB + RAM 70 GB; median of 3). The swe-bench rows are from the
earlier box (Ryzen AI Max+ 395, 94 GB RAM, iGPU lane on):

| | |
| --- | --- |
| Decode, 1,024-token answers (prose / code, greedy, server) | 72.8 / 67.0 tok/s (the earlier box: ~92-95) |
| Decode, 16 swe-bench coding tasks x 3 (sampled, end to end) | ~100 tok/s (10.1 ms a token averaged over the run; 1,024-token answers: a single token 11.1 ms, the 2-token verify window 14.6) |
| Decode, 60 swe-bench coding tasks x 5 (sampled, end to end) | ~107 tok/s (100.5-114.5 a task; v1.3.27) |
| Decode at a 125K-token context | 69.9 tok/s (the earlier box: ~65) |
| Prompt, 8K / 32K / 125K tokens (CLI, first run) | 1,287 / 3,051 / 2,856 tok/s (the earlier box, server second run: ~1,630-1,760 / ~3,100-3,270 / ~2,800) |
| Start-up (weights + expert warm-up) | ~1 min |
| Attention caches at 65536 tokens | 0.44 GB |

(The earlier box's numbers: decode Abyss v1.3.21 with the Q5_K attention pack ("A lighter dense pack", above; the
GGUF as published: ~82-84 and ~91-94), prompt and 125K v1.3.16-1.3.18, the GGUF as published. The answers are slower
now without the iGPU lane and with the Q8_0 attention. On that machine and file
llama.cpp `bed0a8566` with `-ngl 99 -ncmoe 32` decodes at 28-30 tok/s
and reads prompts at 78 tok/s with ubatch 512, 660 with ubatch 8192.) The numbers of every release, and how each was
measured, are in [CHANGELOG.md](../CHANGELOG.md).

The first prompts after a start, or with less memory than the model, read experts from the SSD and are slower. The
CPU computes part of the RAM-tier experts while the GPU copies others over PCIe; the split is measured at start.

**The iGPU lane.** On an AMD APU (Ryzen AI Max+ 395: Radeon 8060S) the integrated GPU reads the same RAM as the CPU,
at ~240 GB/s against the CPU threads' ~75. With ROCm installed (the build then makes `libabyss_igpu.so`), the engine
registers its RAM tier with the iGPU at start and lets it compute the RAM-tier experts instead of the CPU threads -
the experts are not copied. The start-up log says which lane it chose and why (`iGPU lane: an expert 0.046 ms vs 0.107
on the CPU's 16 threads`); it keeps the CPU unless the iGPU is clearly faster (1.5x, `STRATA_GLM_IGPU_MARGIN`), with
the exact combine (Qwen3.8), and when the library or a HIP device is missing.
The prompt path uses the lane too: the RAM-tier experts a prompt chunk needs are computed on the iGPU instead of the
CPU threads (an 8K prompt +40%). A lane call has a deadline (`STRATA_GLM_IGPU_TIMEOUT_MS`, 20 ms): when the kernel
driver holds the iGPU's queue (it happens for a few minutes after a start, while the kernel reclaims memory after the
warm-up), the CPU threads take over until the late call finishes, and the start-up timing is repeated until it is
clean.

**Speculative decoding (`STRATA_DS4_SPEC`, on by default).** The GGUF has no draft model, but the answer often repeats
what is in the prompt or earlier in the answer (code, file paths, tool calls). The engine looks up the last 3 tokens'
earlier occurrence, checks the tokens that followed it together with the next one in one pass (a verify window), and
keeps each while the model agrees. The output is the same as without it (the same sampler on the same logits; under
`STRATA_DETERMINISTIC=1` the same bytes); only the time per token changes. From v1.3.145 DeepSeek V4
0731 drafts up to 5 tokens a window (`STRATA_DS4_SPEC_ADAPT`): each position of a repeat is used while it keeps being
right, and the width comes from what each width costs on this machine and how many tokens it keeps
(`STRATA_DS4_SPEC_COST`). A window of 4-6 columns costs little more than one of 2 - the RAM-tier experts the CPU lane
computes take most of a step, and the columns share many of them. RTX 5090 + 123 GB RAM, iGPU off, 4K-class prompt +
512 greedy tokens, median of 3, against v1.3.144 (one draft a window):

| DeepSeek V4 0731 UD-Q2_K_XL | v1.3.144 | v1.3.145 |
| --- | :---: | :---: |
| edit a Python file (type hints, ~3K-token prompt) | 73.3 tok/s | 88.6 tok/s (+20.9%) |
| swe-bench-like bug fix (t030) | 82.2 tok/s | 92.0 tok/s (+11.9%) |
| English prose (4K prompt) | 71.1 tok/s | 71.4 tok/s (+0.5%) |
| Japanese prose (railway history) | 76.0 tok/s | 74.7 tok/s (-1.7%) |

DeepSeek V4.1 1017 drafts up to 5 tokens a window too (v1.3.146). Its window ran batched until then - every
column's attention, then the CPU lane's experts of all columns while the GPU waited - and the wider windows did not pay
(+1.9% on swe-bench text, -0.3% on the edit task). Now it is pipelined as V4's: the columns go in two groups on their
own streams, and the CPU lane computes one group's RAM-tier experts while the GPU runs the other group's attention
(a 6-column window 91.6 -> 70.4 ms). Same machine and method, against one draft a window:

| DeepSeek V4.1 1017 Compact JA256 | one draft a window | up to 5 drafts |
| --- | :---: | :---: |
| edit a Python file (type hints, ~3K-token prompt) | 55.5 tok/s | 71.5 tok/s (+28.8%) |
| swe-bench-like bug fix (t030) | 64.4 tok/s | 77.1 tok/s (+19.8%) |
| English prose (4K prompt) | 61.6 tok/s | 62.2 tok/s (+1.0%) |
| Japanese prose (railway history) | 66.8 tok/s | 66.3 tok/s (-0.7%) |

`STRATA_DS4_SPEC=0` turns drafting off; `STRATA_DS4_SPEC_ADAPT=0` brings
back one draft a window with the acceptance gate on V4 / V4.1. A layer split across GPUs runs it too (v1.3.26).

## The DSpark drafter (DeepSeek V4 Flash)

From v1.3.43 the engine can run DeepSeek's DSpark block drafter beside DeepSeek V4 Flash 0731 - three DeepSeek V4
layers that read the model's own layer 40-42 outputs and propose the next 5 tokens at once, each with a confidence.
The leading drafts at 0.6 or above go through one verify window together with the token, and each is kept when the
model's own sampling agrees with it, so the answers come from the model as before; only the time per token changes.
The file is bleysg's GGUF of the official drafter,
[`DSpark-drafter-Q2K-Q8-MarkovQ8-0731.gguf`](https://huggingface.co/bleysg/DeepSeek-V4-Flash-DSpark-drafter-GGUF)
(6.94 GB, MIT; Q2_K experts, its Markov head in Q8_0).

**Turning it on.** `./setup-deepseek.sh --dspark` downloads it, checks its SHA-256 and adds it to the config:

```json
"env": {"STRATA_DS4_DSPARK": "/home/you/llm/apps/Abyss-data/models/bleysg/DeepSeek-V4-Flash-DSpark-drafter-GGUF/DSpark-drafter-Q2K-Q8-MarkovQ8-0731.gguf"}
```

Then restart the server (`../Abyss-tools/abyss.sh restart`). `./setup-deepseek.sh --no-dspark` (or taking the line
out) turns it off. At start the engine log's `dspark:` line names the file and the VRAM it took (`3 stages over
target layers 40-42, 5 drafts a step; 6.48 GB on CUDA0 ...`). It runs with DeepSeek V4 Flash 0731 on one GPU - not
with a layer split or the MTP block (DeepSeek V4.1 takes its own drafter file, see [DeepSeek V4.1 Flash](#deepseek-v41-flash)); then the line says `dspark: not loaded - <why>` and the model runs
on without it.

**On its own (v1.3.145).** Without `STRATA_DS4_DSPARK` the engine looks for the file beside the models
(`<models>/bleysg/DeepSeek-V4-Flash-DSpark-drafter-GGUF/DSpark-drafter-Q2K-Q8-MarkovQ8-0731.gguf`, where `--dspark`
puts it) and loads it only when the expert pool still holds every expert of the model after the drafter's 6.48 GB -
a card of about 48 GB or more. On a 32 GB card it stays off: there the n-gram windows above are faster, because the
6.5 GB the drafter takes come out of the expert pool (edit 75.9 and swe-bench text 78.3 tok/s with the drafter, 88.6 / 92.0 with the n-gram windows). The log says `dspark: the drafter beside the models
(no STRATA_DS4_DSPARK) - on` or `- off` with the sizes. `STRATA_DS4_DSPARK=0` keeps it off everywhere,
`STRATA_DS4_DSPARK=<file>` loads it whatever the VRAM (as before). Not under `STRATA_DETERMINISTIC=1`, not with
unified memory (DGX Spark: set the file by hand).

**What it costs.** The drafter keeps its weights and all of its experts in VRAM: 6.48 GB that the expert pool gives
up. Up to v1.3.144 the RAM tier then kept the size it had without the drafter, so the coldest ~6.5 GB of experts were
read from the SSD; from v1.3.145 the tier takes them when the general RAM limits leave room (73% of the RAM, or the RAM
less 24 GB from 100 GiB up - V4 0731 on an RTX 5090 + 123 GB: 70.0 -> 76.5 GB pinned, no disk reads), and
`STRATA_DS4_DSPARK_TIER_CAP=1` brings the old cap back. Those limits are what keeps a 94 GB PC safe: the tier pinning
73.9 GB there left 13 GB free and an 8K prompt took 301 s instead of 11. A draft takes ~4.4 ms on an AI PRO R9700.

**Same tokens (v1.3.145).** Windows of 3 or more columns on V4 0731 - the DSpark drafter's, and the n-gram's when
`STRATA_DS4_SPEC` > 1 - could part from the token-by-token answer under `STRATA_DETERMINISTIC=1` (at token 16 on a 4K
prompt): the window's dense GEMVs summed in another order than the token path's (now `STRATA_DS4_VERIFY_EXACT`), two
columns of a pipelined group shared one expert scratch set, and a rejected column's compressor-ring row could land on
a row a later block end still read. All three are fixed; the drafter's answers now equal `STRATA_DS4_DSPARK=0`'s.
DeepSeek V4.1 is not there yet: with its DSpark drafter under `STRATA_DETERMINISTIC=1`, a close first choice can
swap (token 71-72 of an 8K prompt + 512 tokens on our 132G and JA256 GGUFs, back on the same text two tokens later;
v1.3.225, 2026-11-28). In normal use V4.1's greedy answers also vary from run to run without the drafter.

**Speed** (AI PRO R9700, OCuLink PCIe Gen4 x4, in a Ryzen AI Max+ 395 PC with 94 GB RAM; UD-Q2_K_XL with the Q5_K
attention pack, through the server):

| | Without the drafter | DSpark |
| --- | :---: | :---: |
| 6 swe-bench coding tasks (sampled, end to end), no iGPU lane | 48.4 tok/s (v1.3.42) | 61.9 tok/s |
| The same with the iGPU lane | 51.7 tok/s (v1.3.41) | 67.3 tok/s |
| 1,024-token answers, code / prose (greedy, no iGPU lane) | 46.6-48.6 / 47.2-47.5 tok/s | 63.4-66.4 / 50.5-51.4 tok/s |
| Prompt 8K / 16K | 850 / 978-1,028 tok/s | 799 / 977-1,000 tok/s |

Per swe-bench task the drafter gives +16-32%. On these tasks 68-82% of the drafts are accepted and a step moves 2.7-3.7
tokens (4.7 on a task that copies code); prose gains least (~2 tokens a step). A window's column costs ~9 ms here,
about what the CPU lane needs for one token's RAM-tier experts (8.4 ms: ~93 experts at the RAM's ~93 GB/s), so the
window, not the drafter, sets the speed - a faster CPU / RAM or an iGPU lane helps more than a faster GPU. NVIDIA: on a
rented DGX Spark (v1.3.114) decode went 21.0 -> 22.8 tok/s with 78% of the drafts accepted.

**How a step is chosen.** When the last 3 tokens occurred earlier in the prompt or the answer, their continuation
(up to 5 tokens) is the window's drafts and the drafter does not run - while those repeats keep being right: every
step checks the repeat's proposal against the tokens that came, a share right per position. Below 0.75 at the first
position the drafter takes over; otherwise the repeat's drafts are used while the product of the shares stays at 0.5
or above. With no confident draft the token runs alone. The engine log's `ds4 dspark:` line after each answer counts
the windows, the drafts and the acceptance, and the tokens a step.

**Settings** (the config's `env`):

| Setting | Default | |
| --- | --- | --- |
| `STRATA_DS4_DSPARK` | auto | `<the drafter GGUF>`: load DeepSeek's DSpark drafter and decode with it; `0`: never. Unset (v1.3.145): the file beside the models is loaded when the expert pool still holds every expert after it (a ~48 GB+ card; not on a 32 GB card + RAM tier, where the n-gram windows are faster), not under `STRATA_DETERMINISTIC` or with unified memory |
| `STRATA_DS4_DSPARK_TIER_CAP` | off | `1`: with the drafter, the RAM tier keeps the size it has without it (v1.3.43-v1.3.144; the drafter's ~6.5 GB of displaced experts are read from the SSD). Off: the general RAM limits size the tier |
| `STRATA_DS4_DSPARK_THR` | 0.6; the MTP block of Qwen4 / Qwen3.8-Flash-Next 0.75, of Qwen4 on HIP 0.5 (AI PRO R9700, UD-IQ3_XXS, six greedy answers: 126.6 -> 131.2 tok/s on average, the same text) | the confidence a draft needs; the window stops at the first one below (swe-bench: 0.7 61.3, 0.8 59.8 tok/s against 0.6's 61.9; ds4 uses 0.7). From v1.3.255 the window also stops at the first slot the drafter did not fill, so `0` no longer lets an MTP chain's empty slots in (Qwen4 UD-Q4_K_XL stopped with "glm router: invalid expert ID") |
| `STRATA_DS4_DSPARK_K` | 5 | drafts a window at most (1-5) |
| `STRATA_SPEC_SAMPLING` | off | (qwen35 / qwen35moe NextN drafter: Qwen3.8-27B, the 9B models, Ornith) speculative sampling for sampled requests: the drafter samples its drafts and the window keeps each with probability min(1, p/q), else draws from max(0, p - q) - the tokens are distributed exactly as without drafts, and more drafts stay. `1`: requests without a seed; `2`: seeded ones (and the CLI's `--seed`) too, whose answer for a seed then changes. Greedy is never affected. RTX 5090, Qwen3.8-27B UD-Q4_K_XL, 9 seeds x 512 tokens: temperature 1.0 +1.5 / +2.5 / +1.8% (code / English / Japanese), 0.6 -0.5% - small with the NextN drafter. `STRATA_SPEC_SAMPLING_DTEMP=<f>`: the drafter draws at f x the temperature (0.5 / 0.7 measured no better) |
| `STRATA_Q35_COPY_K` | 7 | (dense qwen35 with a NextN drafter: Qwen3.8-27B, Qwen3.5-9B, MiMo-9B; from v1.3.309 Qwen4-35B-A3B with its DFlash 2 drafter and llm-jp-4.2-8b, which has none; from v1.3.310, NVIDIA, Muse-Glimmer and Qwen3.8-Flash-Next with or without a drafter and NemoChonk-Nano with its MTP block) the most tokens a window copies from where the text repeats (the longest of the last 4 three-token matches, or the 8-token key table); the count is chosen from the measured hit rate and window time, and a copy window runs only when it beats the NextN rate. `0` = as before v1.3.170 (up to 5). RTX 5090, Qwen3.8-27B L-Q4_0: edit +22.7%, swe-bench +52.2%, prose +3-6%; Qwen4 edit +30% (654 -> 858 tok/s); v1.3.309 -> v1.3.310: Muse-Glimmer Heretic Q4_K_M edit 145 -> 382, Flash-Next IQ3_S without a drafter edit 156 -> 199, text that does not repeat unchanged; outputs as without drafts |
| `STRATA_Q35_DFLASH` | (the setup writes it where it fits) | Qwen3.8-27B: z-lab's DFlash 2 drafter GGUF (`Qwen3.8-27B-DFlash2-Q4_K_M.gguf`), picked step by step against the NextN block by measured tokens a ms; dropped at the start when the model's FFN would not all fit in VRAM beside it. RTX 5090 L-Q4_0: code +24.6%, think +20.3%, Japanese the same ([Qwen3.8-27B](#qwen38-27b-dense)). Unset: the NextN block alone |
| `STRATA_Q35_DFLASH_KEEP` | 0 | `1`: keep the DFlash 2 drafter when the FFN does not all fit in VRAM beside it (FFN rows go to RAM: slower on a 16 GB card) |
| `STRATA_Q35_DFLASH_PICK` | 0 | `1`: DFlash 2 drafts every step; `2`: the NextN block every step (A/B); 0: the measured pick |
| `STRATA_Q35_COPY_KEY8` | on | (with `STRATA_Q35_COPY_K`) also look up the last 8 tokens in a key table for the copy source; `0` = only the three-token matches |
| `STRATA_Q35_VERIFY_ROWS` | on | (dense qwen35 verify window) the columns' norms and SwiGLU in one launch over the columns (the same values; an 8-column window 28.1 -> 24.9 ms on Qwen3.8-27B); `0` = a launch a column |
| `STRATA_DS4_DSPARK_CHAIN` | off | `<p>`: keep drafts while the product of their confidences stays >= p, instead of each one >= the threshold |
| `STRATA_DS4_DSPARK_NGRAM` | on | repeats from the text first (above); `0`: the drafter at every step |
| `STRATA_DS4_DSPARK_NGRAM_P` / `_NGRAM_CHAIN` | 0.75 / 0.5 | a repeat is used while its first position is right this often; its length while the product of the positions' shares stays at this |
| `STRATA_DS4_DSPARK_EXPERTS` | 256 (all) | the drafter's expert slots in VRAM a stage (8-256; 2.1 GB a stage at 256): an expert without a slot is left out of its row and the most used are copied in after each draft. 128 / 64 give 3-5 GB back for 2 more points of VRAM hits but make the drafts 30-50% slower (an option for a 24 GB card, not measured there) |
| `STRATA_DS4_DSPARK_UPLOADS` | 4 | experts a stage copied into the cache after a draft (0-8) |
| `STRATA_DS4_DSPARK_PROF` | off | `1`: the drafter's GPU time by phase in the report at exit |
| `STRATA_DS4_DSPARK_LOG` | off | `<n>`: every n windows, their mean time and width (stderr) |

## Uncensoring at run time (`--uncensor`)

From v1.3.71 the engine can take a model's refusal direction out while it runs, switchable per request, with a
16-82 KB file made from the model itself (`--abl-build`). How to turn it on, make and check the file, what it measured
and the older ways are all in [UNCENSOR.md](UNCENSOR.md).

v1.3.249: a direction a layer (an ABL4 file, `--abl-build --abl-per-layer 0 --abl-from L`) for models whose refusal
direction turns with the depth, as Qwen4-35B-A3B's does; `tools/abl_prompts.py --ja` adds the Japanese build prompts
Abyss now ships in `data/abl/`. The Qwen4 recipe, copy-paste, and what it measured:
[UNCENSOR.md, A direction a layer](UNCENSOR.md#a-direction-a-layer).

## Settings

(The config file itself - where it is and every key - is described in [SETTINGS.md](SETTINGS.md).)

Environment variables for the engine, in the config's `"env"` block (all of Maya's are listed in
[docs/maya/README.md](maya/README.md#tuning); these matter most here):

| Setting | Default | |
| --- | --- | --- |
| `STRATA_GLM_WARM` | on | `0`: no warm-up at start (the tiers fill as experts are used; the first answers are slower) |
| `STRATA_GLM_RAM_GB` | from free RAM | a fixed size of the pinned RAM tier in GB. A larger tier cuts SSD waits but gives the CPU lane those experts: on a DDR4 desktop with V4.1, 80 -> 88 GB cut SSD waits 11.1 -> 8.7 ms a token, the lane rose 9.4 -> 10.6 ms, decode +3% (docs/BENCH). V4.1 1214 132G on an RTX 5090 (Gen4 x4) + 121 GB: 60 -> 80 -> 90 GB decode +11-12% / +16-19%, an 8.8K prompt 488 -> 663 -> 817 tok/s (docs/deepseek41). Keep about 30 GB of RAM free: the tier is pinned, so past that the whole PC freezes instead of an OOM kill (100 GB on that 121 GB box). The setup writes RAM - 34 GB for V4.1; `--env STRATA_GLM_RAM_GB=<n>` or the config's "env" sets your own |
| `STRATA_GLM_PIN_CAP_GB` | off | a test hook: the RAM tier and the pinned buffers beside it fail to allocate once their total would pass this many GB, as a GPU driver whose pinnable limit runs out before the RAM does (AMD on Windows, #49). The start then shows what it does in that case: the small buffers are pinned before the tier, the tier shrinks to what is left, and when a 512 MB spare no longer fits after it the tier gives slots back (`gave back ... GB of RAM-tier slots` in the log) instead of stopping |
| `STRATA_GLM_EXPERT_HELPER` / `_GIB` | off / 13 GiB | DeepSeek V4.1, CUDA and (from this version, not yet run on two Radeons) HIP: a separate visible GPU index (e.g. `1`) and its resident Decode-expert pool budget. `0` disables it. Prefill stays on the primary; absent hardware, a pool that cannot fit, or a helper error retains CPU execution. Requires an unsplit native pack and CPU lane, with layer graphs off; DSpark verify windows use it too (v1.3.94). From v1.3.280 the helper is priced against the CPU lane after its first placement (from v1.3.281 over 5 passes, the medians) and declined at once (`expert helper declined: the CPU lane is cheaper (...)`, the engine runs without it) only when it prices clearly slower, more than 2% (#77); otherwise (`-> to the decode trial`) it is tried during the first decode steps, on and off in alternating windows, and kept only when it is at least 3% faster (`expert helper trial: on X tok/s, off Y tok/s -> kept | declined`; a declined helper's pool is freed at the request's end). `STRATA_GLM_EXPERT_HELPER_TRIAL=0` skips the trial (`=N`: steps a window, default 16); `STRATA_GLM_EXPERT_HELPER_FORCE=1` keeps the helper without price or trial, to measure (with `STRATA_GLM_EXPERT_HELPER_TRIAL` set too, the trial still runs and decides). [Configuration and limits](EXPERT_HELPER.md) |
| `STRATA_GLM_RAM_HEADROOM_GB` | 6 (16 with unified memory) | RAM left free for the system when the RAM tier is sized; the AMD setup writes 16 into its configs |
| `STRATA_PAGEFILE_GROWTH` | on | Windows: the RAM tier (and the other checks of free RAM) counts the commit a page file can still gain by growing - a system-managed one up to 3 x RAM or 4 GB, at most 1/8 of its drive, one with initial < maximum up to its maximum, never past the drive's free space less 1 GB. Before v1.3.174 only its current size counted: with a page file of 8 GB initial / 32 GB maximum the tier came out several GB smaller than the free RAM. `0` = the current size only, as before. A fixed-size page file (initial = maximum) is not affected |
| `STRATA_GLM_RAM_FRAC` | 0.73 | Linux, a discrete GPU, no `STRATA_GLM_RAM_GB`: the RAM tier pins at most the larger of this share of the RAM and the RAM less `STRATA_GLM_RAM_KEEP_GB` (on machines of 100 GiB of RAM or more; smaller ones keep the share alone, as before). More than ~73% pinned thrashed a 94 GB machine. Set on its own, the share alone caps the tier (the behaviour before the keep). Held to 0.05..0.95 (a value that would lift the cap is clamped, with a line in the log) |
| `STRATA_GLM_RAM_KEEP_GB` | 24 | Linux, a discrete GPU, no `STRATA_GLM_RAM_GB`: RAM kept out of the RAM tier, counted from the whole RAM, for the page cache (the shards, V4.1's Engram tables), the server and the desktop - a need that does not grow with the RAM, so machines with 100 GiB of RAM or more pin more than 73%: 123.5 GiB of RAM caps the tier at 99.5 GB instead of 90.2 (DeepSeek V4.1 UD-IQ2_XXS on an RTX 5090: 30.2 -> 34.5 tok/s), 251 GiB at 227. 64 and 96 GB machines (62.5 / 94 GiB) keep the 73% cap (45.6 / 68.6 GB); set the variable to use the keep there too. If other programs grow by more than ~8 GB after the engine starts (a heavy desktop, a browser with many tabs), set `32`. The tier also stays below the free RAM less `STRATA_GLM_RAM_HEADROOM_GB`. The `RAM tier ... pinned` line in the log says which bound set the size |
| `STRATA_GLM_PIN_PIECE_MB` | off | `<n>`: register the RAM tier in pieces of about n MB (whole slots) with separate `cudaHostRegister` calls instead of one range a size class. The NVIDIA driver refuses the I/O VA mapping of one registered range past ~130 GB (kernel log `NVRM osIovaMap status 0x59`, "Failed to create a DMA mapping") and the tier then silently shrinks 7/8 at a time: on the 183 GB RTX 5090 box `STRATA_GLM_RAM_GB=164` pinned 114.25 GB with ~1500 experts left on the SSD (14-32 disk reads a token). Separate registrations of the same mmap add up past 155 GB there (Maya's `MAYA_GLM_PIN_PIECE_MB`, same driver). Pieces hold whole slots: a host copy that starts in a slot must not cross two registrations. GLM-5.3-Flash-CYBER IQ4_XS-MTP, 1024 / `STRATA_GLM_RAM_GB=160`: RAM tier 149.23 GB, all 12,384 experts in VRAM + pinned RAM, 0.00 disk reads a token. 0 (default): one range a class, as before |
| `STRATA_GLM_KEEP_MAP` | off | `1`: the model files stay mapped after the load. By default the engine lets go of the mapping once the weights are in VRAM and the RAM tier - Windows (every model whose files have an unbuffered handle: mapped files slowed its SSD reads 3x), and from v1.3.227 Linux for DeepSeek V4 / V4.1 and Hy4, where the page cache of the files goes too (POSIX_FADV_DONTNEED): ~12 GB less page cache on V4.1, the room the larger setup RAM tier (RAM - 34 GB) uses. The tokens are the same either way (V4.1 UD-IQ2_XXS, `STRATA_DETERMINISTIC=1`: md5 identical). Linux keeps the mapping with `STRATA_GLM_PREFILL_DENSE_TIER` on (its rows come back from it) |
| `STRATA_GLM_STREAM_FETCH` | on | an expert read from the SSD is copied to VRAM chunk by chunk as the reads land, the PCIe copy running behind the SSD (v1.3.31; DeepSeek V4.1 -9% a token); `0`: the whole expert after the read |
| `STRATA_GLM_RAM_THP` | on (Linux) | the RAM tier in transparent huge pages, as far as the free 2 MB blocks go (an APU lane re-validates 512x fewer pages: no multi-second lane stalls); `0`: the driver's pinned pages |
| `STRATA_GLM_HIP_TIER_THP` | on (HIP, a discrete card; v1.3.255) | AMD: the RAM tier is a private mmap in transparent huge pages registered with the GPU, instead of `hipHostMalloc`'s 4 KB pages. ROCm registers those as a KFD userptr, and every page compaction moved (page-cache pressure) was an MMU invalidation that stopped all of the process's GPU queues - decode sat idle 2-11 s in about 1 run in 10, and in 11 of 12 runs under heavy page-cache reads. Compaction skips huge pages. Used only where the registration's device pointer is the host pointer (checked at load; else `hipHostMalloc` as before). An integrated GPU keeps `hipHostMalloc` (not measured). `0`: `hipHostMalloc` (v1.3.254) |
| `STRATA_GLM_HIP_TIER_COLLAPSE` | on (with `STRATA_GLM_HIP_TIER_THP`; v1.3.255) | the part of the tier the free 2 MB blocks did not cover is faulted in and collapsed into huge pages (`MADV_COLLAPSE`, retried 2 MB at a time), so the whole tier is in pages compaction skips - huge pages for only part of it stalled more than none. The load takes longer: 3-65 s of collapsing for a 60 GB tier, 5-11 s for 46 GB. AI PRO R9700, 512 greedy tokens, runs with a stop > 0.5 s (off -> on), under page-cache pressure (big files read alongside): GLM-5.3-Flash S1 11/12 -> 1/12, median 25.2 -> 40.1 tok/s; V4 Flash 0731 L97 11/12 -> 0/12, 29.3 -> 49.5; V4.1 Flash 1017 Compact JA256 3/3 -> 0/3, 20.1 -> 35.4; Qwen3.8-Flash-Next 16G64G 2/3 -> 0/3, 45.4 -> 53.4; with the iGPU lane (8060S) GLM 3/3 -> 1/3, V4 2/3 -> 0/3. Without pressure: V4 L97 52.0 -> 51.7 tok/s (12 rounds), and the same md5 under `STRATA_DETERMINISTIC=1` on all four, with and without the lane. 64 GB-PC check (60 GB cgroup, RAM tier 46): loads, no OOM kill. `0`: the free blocks only |
| `STRATA_GLM_RESERVE_MB` | 1536; 700 on a CUDA card of 12 GB or less, for Qwen3.8 on any CUDA card and for DeepSeek V4 0731 on any CUDA card on Linux | VRAM left free beside the expert pool. Qwen3.8 on CUDA keeps 700 on every card from v1.3.132 (no DSpark, and its prompts borrow from the pool): RTX 5090, 432 more expert slots, 4K + 512 decode 113.9 -> 121.1 tok/s without a drafter, 167.7 -> 175.7 with MTP. DeepSeek V4 0731 keeps 700 on Linux CUDA from v1.3.227: RTX 5090, 123 GB RAM, iGPU off, 68 -> 70 expert slots a layer, 8K + 512 decode 72.3 -> 73.8 tok/s and 32K + 512 73.0 -> 74.7 (medians of 3), the same tokens under `STRATA_DETERMINISTIC=1`; with the DSpark drafter (`STRATA_DS4_DSPARK`) a 32K prompt at `--max-context 65536` and at `131072` ran without running out of VRAM. The pool budget kept in `pool_pin.txt` is learned once again for it. GLM-5.3 and V4.1 keep 1536: their prompts take a lighter kernel for the experts the pool holds few rows of, so the pool's size moves their tokens. CUDA keeps 1536 too from v1.3.82 on cards over 12 GB: an RTX 5090 running DeepSeek V4.1 at `--max-context 65536` ran out of VRAM in the attention's and the DSpark drafter's buffers with 700 kept. HIP keeps more since v1.3.68: the first prompt's hipBLASLt GEMMs load their kernels then (~0.7 GB), and with 0.7 GB kept an R9700 at `--max-context 131072` could not load them - every prompt GEMM failed and an 8K prompt took 1,300 s. Decode ~3% slower for the smaller pool. The engine flag `--vram-reserve-mib N` (in a config's `args`) sets the same reserve on every model - the GLM-5.3 / Qwen3.8 / DeepSeek V4.1 pool and the older qwen4exp path's `--expert-cache auto` alike (up to v1.3.129 that pool ignored the flag, #39). With both set, the flag wins (setup writes this variable as a machine default, the flag is the config's own choice; the log then says `NOTE: --vram-reserve-mib N overrides STRATA_GLM_RESERVE_MB=M`) HIP (discrete cards): when the expert warm-up at start hits a GPU fault (#66: an RX 9060 XT 16 GB at 128K + MTP, error 719 with 3072 kept), the server starts the engine again with 2048 more kept (3072 -> 5120 -> 7168, at most 2 times) and the log says `glm fast: HIP0 the warm-up hit a GPU fault with N GB free - retrying with STRATA_GLM_RESERVE_MB=...`; not with `STRATA_GLM_POOL_GB` set |
| `STRATA_GLM_POOL_GB` | unset | Caps the expert pool's budget at N GB (an A/B, or one slot count on every start: the test runs pin DeepSeek V4.1 JA256 at 21.6 = 67 slots a layer on an RTX 5090). With it set, `STRATA_GLM_POOL_PIN` keeps nothing |
| `STRATA_GLM_POOL_PIN` | 1 (on) | The expert pool's budget is kept per card + pack + config in `pool_pin.txt` beside the pack (MiB; the key is the GPU UUID, its VRAM, the layers, the bytes held before the pool - context and KV type -, the build and the VRAM settings), so every start carves the same pool whatever other processes hold that day. Before, the slots a layer came from each start's free VRAM: on an RTX 5090, ~0.12 GB held elsewhere moved DeepSeek V4.1 Compact JA256 from 68 to 67 slots a layer, and its answers changed from the 5th token on. A kept budget is used while it is at most 256 MiB above what is free (the rest comes from the reserve); short by more (another process holds VRAM), that start sizes from its free VRAM and says so in one line, and the kept budget stays for the next start; 1 GiB or more free beyond it learns it again. `0`: off (sized from the free VRAM every start); `reset`: learn this key's budget again (deleting `pool_pin.txt` learns all). `STRATA_GLM_POOL_GB` and unified memory skip it |
| `STRATA_GLM_SHARE_LAYERS` | 1 on CUDA, 0 on AMD | Layers whose experts are the same bytes in the GGUF keep one copy in VRAM and in RAM (the Qwen3.8 family on one GPU). Agnes-3.1-Pro runs one block of four layers three times and its GGUF stores it three times; in our `Agnes-3.1-Pro-Q4_K_M` layers 24-31 are byte for byte layers 20-23. The engine compares samples of the layers at every start and, only when they agree, the whole layers once (22.6 GB, 4.4 s from an NVMe SSD), and keeps the result in `shared_layers.txt` beside the pack. RTX 5090, DFlash 2, six 512-token answers, two runs each: 123.4 -> 136.8 tok/s on average; with the RAM tier held to 62 GB (one run each) 106.2 -> 118.3, and the RAM it uses 57.9 -> 47.3 GB. A 36K prompt reads as fast as before (9,618 and 9,698 tok/s). With `STRATA_DETERMINISTIC=1` the answers are the same as with a copy each; in normal use they can differ, as they do from run to run with the CPU lane. A file whose repeated layers were quantized differently is not shared. `0`: a copy each; `1` turns it on for AMD, where it is not measured yet |
| `--kv q4_0` / `k8v4` / `int8` (an engine flag, in a config's `args`) | `fp16` | Ornith-1.5 122B / 397B (`qwen35moe`, from v1.3.134): the attention layers' K/V cache in fewer bytes, and the VRAM it frees goes to the expert pool. `q4_0`: 4-bit codes after a Hadamard rotation (28% of fp16), `k8v4`: 8-bit K + 4-bit V (41%), `int8`: 8-bit (53%). At `--max-context 131072` Ornith-1.5-397B's cache is 4.00 GB in fp16, 1.12 / 1.62 / 2.12 GB in q4_0 / k8v4 / int8 - on a 16 GB card fp16 stops with `not enough VRAM for the expert pool` while all three start (#44); Ornith-1.5-122B with its NextN drafter 3.25 -> 0.91 GB (q4_0). KL against fp16 (122B 24G64G, 511 scored tokens after an 8K / 32K context): q4_0 0.019 / 0.007 (same top token 93.9% / 98.8%), k8v4 0.013 / 0.005, int8 0.008 / 0.003; after an 8K Japanese context q4_0 0.031 (same top token 91.6%), k8v4 0.021, int8 0.014, nll within 0.005 of fp16. Speed (RTX 5090, 122B 24G64G, NextN drafter): at 32 GB decode the same as fp16 at 4K-64K, prompts 5-9% slower at 32K-64K; capped at 16 GB with a 128K context, q4_0 leaves 7.05 GB for experts instead of 4.71 - a 32K prompt 746 -> 1,654 tok/s, decode 26.3 -> 34.9 tok/s. Pick the lightest that fits: `int8` when it does, `q4_0` when VRAM is tightest. Qwen3.8's older path has had these since PR #21; GLM-5.3 takes `int8` (its latent cache); Qwen3.8-Flash-Next (`qwen4exp`) takes all three too (v1.3.230; its QSA rows are decoded as they are read): at `--max-context 131072` the cache is 3.00 GB in fp16, 1.59 GB in `int8`, 0.84 GB in `q4_0`. 16G64G build, RTX 5090 held to 16 GB, a 130K-token prompt, no drafter, median of 3: decode 83.1 -> 86.4 tok/s with `int8` (expert slots 3,539 -> 4,232 once the KV has grown), prompts within 3%; at 24 GB and after short prompts `int8` is 2-5% slower (100.6 -> 98.1 at 24 GB / 128K, 93.8 -> 89.5 at 16 GB / 4K). KL against fp16 on English / Japanese docs, 511 tokens after a 65K / 130K context: `int8` 0.018 / 0.007 (same top token 92.8 / 98.0%), `k8v4` 0.035 / 0.012, `q4_0` 0.041 / 0.016, nll within 0.015 of fp16. It pays only when a 12-16 GB card holds a 128K+ conversation; the default stays fp16. The dense Qwen3.8-27B takes all three; at 256K (RTX 5090, UD-Q4_K_XL, a 250K-token code prompt) fp16 KV is 17.00 GB and pushes 5.20 GB of the FFN to RAM (decode 25.2 tok/s), `int8` is 9.03 GB with the whole FFN in VRAM (decode 38.4 tok/s, prompt 1,410 tok/s against fp16's 1,530 - from v1.3.175 the int8 prompt attention runs on the same one-pass tensor-core kernel as fp16; before, 599 tok/s). Laguna (from v1.3.175) takes `int8` only (KV 12.35 -> 6.56 GB at 256K; `q4_0` / `k8v4` print a line and run fp16). Inkling 2 Mini / Small take `int8` only, on CUDA (v1.3.230): the full layers' caches as 8-bit rows, the window layers' rings stay fp16; `q4_0` / `k8v4`, and `int8` on HIP, print a line and run fp16. Mini's KV at `--max-context 131072` is 4.47 GB in fp16, 2.59 GB in `int8` (262144: 8.47 -> 4.72 GB). RTX 5090, Mini UD-Q4_K_XL, no drafter, a prose prompt, 512 tokens, median of 3, decode fp16 -> `int8`: at 32 GB 193.3 -> 195.8 (4K), 150.3 -> 159.2 (64K), 127.5 -> 137.8 (128K), 89.4 -> 97.5 tok/s (256K), prompts 1-22% slower (5,944 -> 5,902 at 4K, 6,886 -> 5,775 at 128K, 5,084 -> 3,953 at 256K); held to 16 GB 153.3 -> 162.7 (4K), 113.0 -> 119.1 (64K), 90.0 -> 103.3 (128K), 62.5 -> 80.6 (256K, one run) with prompts 7-57% faster (expert slots once the KV has grown 1,771 -> 2,163 at 128K, 859 -> 1,715 at 256K). At 32 GB / 128K with the drafter on (the default), fp16 has no room for it and runs without (127.6 tok/s) while `int8` keeps it (156.8). KL against fp16 on Abyss's English / Japanese docs, 511 tokens after a 65K / 130K context: `int8` 0.121 / 0.004 (same top token 94.1 / 98.8%) while fp16 run again without `STRATA_DETERMINISTIC` is 0.090 / 0.005 (95.7 / 99.0%) - the int8 error is about the size of fp16's run-to-run difference; median KL 0.0015 / 0.00004 for both. Small IQ2_XXS-mix (32 GB + RAM, RAM tier 89 GB) has the same KV sizes; its decode is bound by the CPU lane and the SSD, so `int8` gives 29.1 -> 28.8 (4K), 25.9 -> 26.1 (64K), 22.8 -> 24.8 (128K), 20.1 -> 22.6 tok/s (256K, one run), prompts 4-7% slower to 128K and 14% faster at 256K (expert slots once the KV has grown 2,592 -> 2,832 at 128K, 2,064 -> 2,544 at 256K); KL 0.0026 / 0.0027 against fp16 run again's 0.0031 / 0.0032. It pays most on Mini held to 12-16 GB or at 256K, and with the drafter at 128K on 32 GB; the default stays fp16. When fp16 KV pushes a dense FFN to RAM or costs the expert pool at least 1 GB and 10% of it, the engine prints one `hint:` line at start-up with the KV size and what `--kv int8` would free; the default stays fp16 |
| `--kv-elastic 0` / `1` (an engine flag, in a config's `args`; `STRATA_GLM_KV_ELASTIC`) | `1` | Elastic KV (v1.3.176; Inkling 2 Mini from v1.3.208): the qwen35 family (Laguna, Qwen3.8-Flash-Next, Ornith, the dense Qwen3.8-27B) and Inkling 2 Mini (its full layers' caches, `STRATA_INK_KV_LEND`) on one CUDA GPU with `--max-context` above `--kv-min`. The KV cache's address space is reserved for the whole context, but VRAM is mapped behind it only as the conversation reaches it (8192 positions at a time); the part not mapped yet is lent to the weights - more expert slots a layer (MoE), or whole-layer VRAM copies of the FFN layers that would run on the CPU (27B). When the KV needs the room, the lent part goes back first (experts move over colder ones or to the RAM tier; FFN layers run on the CPU again) and a new conversation gives it back. Only where the weights are read from changes: Laguna gives v1.3.175's tokens (with `STRATA_DETERMINISTIC=1 STRATA_GLM_CPU_EXACT=1`); on the 27B the FFN rows that ran on the CPU run on the GPU, so its tokens are those of a card with more VRAM. RTX 5090, `--max-context 262144`, a code prompt of 1K / 64K / 128K / 250K tokens, decode tok/s fixed -> elastic: Laguna-S-2.1 UD-IQ4_XS 51.8 -> 75.3, 39.5 -> 50.0, 34.8 -> 35.5, 20.4 -> 20.7 (expert slots 66 -> 120 a layer at start); Qwen3.8-27B UD-Q4_K_XL 38.3 -> 130.3, 37.0 -> 78.2, 31.5 -> 55.8, 26.3 -> 26.2 (8.25 GB of FFN back in VRAM until the KV passes ~128K; a 1K prompt 860 -> 1,567 tok/s). Prompts at 128K-250K on Laguna 7-8% slower (the experts the KV takes back move when the prompt starts). Logs: `glm elastic: ... KV on demand` at start, one line per grow / shrink; `/v1/status` has `kv`. `0`: the cache is allocated whole at start as before (the same bits and speed as v1.3.175). HIP, a split across GPUs and unified memory stay fixed (one line says so) |
| `--kv-min N` (an engine flag; `STRATA_GLM_KV_MIN`) | 32768 | with `--kv-elastic 1`: the positions always mapped (at least 4096). 32K costs 1.5 GB (Laguna) / 2.1 GB (27B) and holds most chats and an agent's first turns, so a conversation rarely makes the weights move; a `--max-context` of N or less runs fixed. GLM-5.4's setup writes 4096 (its context is 32K; v1.3.303) |
| `STRATA_GLM_CPU_LANE` | one thread per physical core (an integrated NVIDIA GPU, DGX Spark: off) | CPU threads computing RAM-tier experts; `0` = off |
| `STRATA_GLM_CPU_LANE_SPARE` | 2 from 16 physical cores, else 0 | CPU cores the lane leaves free during decode (not for prompts); 8+ cores. At 12 cores sparing two was 2.5-3.5% slower; at 16 cores GLM-5.3-Flash / V4 / V4.1 gain 2-3% (v1.3.142) |
| `STRATA_GLM_CPU_ONE_BATCH` | on | the CPU lane sends an expert's gate/up and down rows as one batch, the down rows waiting only for their own expert's h (GLM +2.9%, V4.1 +4.4%, GLM on 8 cores +5.5%, Laguna 16 GB +10.6%; v1.3.142); `0`: the old two batches |
| `STRATA_GLM_BG_LINK_GBS` | 7.2 | GB/s of the link the background copies' sizes were tuned on (Gen4 x4). When the link measured at calibration is below 85% of it, the copies shrink in proportion (an emulated half-speed link: GLM-5.3-Flash +9.8%, V4.1 +12%; v1.3.142); `0`: off |
| `STRATA_GLM_DRAIN_WAIT` | 0 (1 under `STRATA_DETERMINISTIC=1`) | `1`: at each token boundary, wait for every VRAM -> RAM demotion copy still crossing the link, so the tiers follow the tokens alone (on a slow link the VRAM hits otherwise vary run to run); v1.3.143 |
| `STRATA_GLM_DRAIN_SERVE` | 1 | a route that misses an expert demoted at the last boundary (its VRAM -> RAM copy still crossing) fetches it from the VRAM slot it is leaving, instead of the service thread waiting for that copy - the same bytes, the same answers. Every route of the token queued behind that wait; a copy the driver had not started yet (WDDM batching copies on Windows, while drafting) stalled them all. `0`: wait for the copy, as before. The disk lane (it reads the expert on the CPU) always waits |
| `STRATA_GLM_CPU_XQ_PAR` | on | the CPU lane quantizes a call's activations in up to 8 pieces on the pool instead of on one thread (same bytes; v1.3.144); `0`: one thread |
| `STRATA_GLM_CPU_HQ_PIECES` | on | the CPU lane quantizes each expert's h in up to 8 pieces, each by the gate/up job that finishes its rows, so the down rows wait less (same bytes; v1.3.144); `0`: one job per expert |
| `STRATA_GLM_CPU_BAND_SUM` | on | the CPU lane's weighted sum runs in bands of 256 rows, each by the down job that finishes the band (same bytes; v1.3.144); `0`: one thread after the batch |
| `STRATA_GLM_PREFILL_DISK_DEFER` | on | prompt, layers with CPU-lane experts: the SSD-bound expert groups go to the GPU as their reads land, so the CPU starts its experts at once (16 GB 4K: CPU start wait 371 -> 115 ms; same output; v1.3.144); `0`: the old order |
| `STRATA_GLM_PREFILL_FLAT_DECAY` | on | After a prompt, the routing counts the tiers evict and fill by are aged the same in every layer (the old counts by the chunk's halvings, the chunk's own as if its tokens were decoded one by one). `0` = the old way: each layer halved every layer's counts after adding its own, so after an 8K prompt 36 of GLM-5.3's 42 MoE layers had count 0 and the RAM tier threw their experts out first for the next ~200 tokens. RTX 5090 (Gen4 x4) + RAM tier 45 GB (a 64 GB box), iGPU off, 8K prompt then 512 tokens, medians of 3: GLM-5.3 Maya-S-v2 decode 25.6 -> 27.7 tok/s (SSD reads 6.32 -> 5.67 a token), V4.1 JA256 39.1 -> 40.4 tok/s (3.55 -> 3.37); V4 0731 UD-Q2_K_XL 43.0 -> 42.2 (median of 6, same SSD reads, within noise). Where the model fits VRAM + RAM (no SSD reads) speed is unchanged. It moves experts between the tiers only: the one-token path gives the same logits (Ornith-35B 16 GB, 3,071 scored tokens, same bits), but greedy tokens with MTP drafting on can differ (the verify windows' numerics near a tie) |
| `STRATA_GLM_PREFILL_PLAN_COPY` | off | prompt: `1` sends each MoE layer's plan tables to the GPU as copies again. By default a kernel reads them host-mapped, so they no longer queue behind the prestage copies on the one host-to-device copy engine (GLM-5.3 16K on an RTX 5090 at Gen4 x4: 1591 -> 1779 tok/s; same output) |
| `STRATA_GLM_PRESTAGE_EARLY` | on | prompt: once a layer's staged copies end, the next MoE layer's prestage copies go out two at a time while the CPU lane computes (same output; v1.3.144); `0`: after the CPU's outputs go up |
| `STRATA_GLM_PREFILL_XQ8K` | on | prompt, layers with CPU-lane experts: x goes down to the CPU as Q8_K blocks, quantized on the GPU with the CPU quantizer's arithmetic (the same bytes, ~28% of the floats' size); `0`: floats, quantized on the CPU |
| `STRATA_GLM_CPU_EXACT` | `1` (Qwen3.8 on x86 CPUs), `0` (other models: their rows were slower - GLM-5.3 decode -14%, V4.1 -5% on an RTX 5090) | the CPU lane computes its experts with the GPU kernels' own arithmetic (the GPU's 8-bit activations, its integer sums), so an expert gives the same numbers on either side; `0` = the older ggml-cpu dots. ARM CPUs keep the older dots |
| `STRATA_GLM_LANE_XC` | `1` (CUDA on x86, Qwen3.8), `0` (other models, HIP, ARM) | with `STRATA_GLM_CPU_EXACT`, the CPU lane's experts give the GPU's bits exactly (the GPU's float order and its exp in the SiLU), and the layer's expert sum is taken in fixed point (each weighted expert row to a 64-bit integer of 2^-34, the sum rounded to a float once: the same bits in any order, at least as accurate as the float sum), so it does not depend on which experts the CPU computed. The prompt's CPU share follows too (`STRATA_GLM_PREFILL_XROWS`). Greedy answers are then the same run to run without `STRATA_DETERMINISTIC` (prompts up to about 2,000 tokens a chunk on Qwen3.8; longer chunks are added into the output window as it fills, in the order the experts ran). `0` = the CPU's experts summed apart and added last, the prompt's share by timing (the older behaviour). Off with expert deferral (`STRATA_GLM_DEFER`) and EXL3 experts. Other models (GLM, Ornith, DeepSeek V4): `1` turns it on (not measured yet) |
| `STRATA_Q4X_VERIFY_EXACT` | `1` (CUDA; HIP: Qwen4), `0` (HIP: Qwen3.8-Flash-Next) | `qwen4exp` with drafts (n-gram, MTP, DFlash 2): the verify window's dense GEMVs give each column the token path's sums, so greedy answers with drafts equal the ones without (v1.3.125). On HIP that runs as one GEMV a column - the dense weights and the output head read once per column - and cost an AI PRO R9700 with MTP 87 -> 67 tok/s (#42), so HIP keeps the shared-read GEMVs for Qwen3.8-Flash-Next (as before v1.3.125; answers with drafts can part from the ones without late in an answer). Qwen4 (every other `qwen4exp` model) is exact on HIP too from v1.3.254: on an AI PRO R9700, Qwen4-35B-A3B UD-Q4_K_XL with every drafter gives the answer without drafts, at ~10% of MTP / DFlash 2's speed (code: MTP 115 -> 101, DFlash 2 128 -> 110 tok/s). `1` / `0` force either; `STRATA_DETERMINISTIC` sets `1` |
| `STRATA_DS4_VERIFY_EXACT` | `1` (CUDA), `0` (HIP) | DeepSeek V4 / V4.1 verify windows: the dense GEMVs give each column the token path's sums, as `STRATA_Q4X_VERIFY_EXACT` (v1.3.145; with one warp a row instead, V4 0731's 3-column windows parted from the token path at token 16 under `STRATA_DETERMINISTIC`, which sets 1) |
| `STRATA_Q35_VERIFY_EXACT` | `1` | Qwen3.8-27B (dense) verify windows: the GEMVs give each column the token path's sums, as `STRATA_Q4X_VERIFY_EXACT` (with one launch a type, UD-IQ2_XXS's n-gram windows parted from the answer without drafts at token 135 of a 4K prompt); `0`: that launch. From v1.3.329 also the Qwen3.5-MoE models (Ornith-1.5, Qwen3.5 / 3.6, MiniCPM-o 5.5): Ornith-1.5-35B-A3B Q4_K_M had parted from the answer without drafts in 5 of 8 prompts, at tokens 21-41 |
| `STRATA_GLM_CPU_CAL_RETRY` | 3 | when the start-up timing of the CPU lane looks disturbed (other work running on a quarter of the CPUs, or its slowest run over 3x the median), it is taken again up to this many times, 1 s apart, and the lowest kept; a CPU still busy after that is reported in the log. `0`: one timing |
| `STRATA_GLM_TAIL_ON_TOP` | 1 | when VRAM holds every expert, the spares and the prompt path's borrowed tail, the tail is allocated on top of the experts' slots, so a prompt evicts none. With unified memory (DGX Spark) too from v1.3.119, where the shared memory has the room (Qwen3.8 ISTA IQ3_XXS: the decode after a 32K prompt no longer re-reads experts from the SSD). `0`: the tail is cut from the experts' slots (the layout before v1.3.104; on unified memory, before v1.3.119) |
| `STRATA_GLM_X3_SPLIT` | off | an EXL3 pack: the CPU threads compute this fraction of each route's RAM-tier experts while the iGPU computes the rest (`auto`: by their timings); slower on a Ryzen AI Max+ 395 (shared power and heat), see [EXL3](exl3/README.md#settings) |
| `STRATA_GLM_EXL3_DECODE` | by GPU | an EXL3 pack: `new` (tensor-core tiles, RTX 30+) or `legacy` (CUDA cores) on any GPU |
| `STRATA_GLM_CPU_PIN` | off | `<CPU list>` (e.g. `0-15`, `0,2,4-7`): pin the CPU lane's workers to those CPUs and cap their count at the list's size, one GPU or a split, Linux and Windows (v1.3.29); `1` / `0`: a split's per-part pools pinned or not, as before |
| `STRATA_GLM_PCIE_SHARE` | measured at start | the share of RAM-tier experts copied over PCIe instead of computed on the CPU (`0` = all on the CPU, `1` = none) |
| `STRATA_GLM_PCIE_SHARE_LATE` | off | `<share>[:<steps>]`: each request starts on the share above and moves to this one after `<steps>` token steps (default 256). A lower share copies fewer experts over PCIe and so refills the GPU's pool more slowly; this lets the start of each answer refill it first (issue #14). `<share>:settle[:<window>[:<gain>[:<drop>]]]` switches once per session instead: every `<window>` token steps (default 128) it measures the VRAM hit rate, moves to this share when a window gains less than `<gain>` points (default 1) on the one before, and goes back when it falls `<drop>` points (default 5) below that level (a new topic) - the warm pool builds over several answers, which a per-request switch never reached. Keep it only if a plain `--bench` gets faster |
| `STRATA_GLM_LANE_LEAN` | 4 | when the CPU lane does an expert this many times faster than the PCIe link, every RAM-tier expert goes to the CPU once the pool has settled (the `:settle` switch above, automatically), the measured split until then and when the VRAM hits fall. `0`: the measured split only. A share or plan set by hand wins ([Small VRAM](SMALL-VRAM.md)) |
| `STRATA_GLM_PLAN_ADAPT` | 1 | the measured split is re-derived during decode: every `STRATA_GLM_PLAN_ADAPT_WIN` (128) token steps from the CPU lane's own times and the PCIe link timed again; a new split is taken when two windows in a row give it (the change is logged), and then kept only when the decode is faster on it: the new and the old split run in turn for `STRATA_GLM_PLAN_ADAPT_TRIAL` (8) windows (new, old, old, new, ...), the token times are compared, and unless the new one is 1% faster the old split comes back and the new one is not tried again for 64 windows (logged as `the new split gave ... ms a token, the old one ...`). `STRATA_GLM_PLAN_ADAPT_TRIAL=0`: take it without the trial (v1.3.232-234). `STRATA_GLM_PLAN_ADAPT_TEST` (a test): every window proposes one expert less on the CPU, to see the trial turn it down. `0`: the split measured at start for the whole run; `2`: also print every window. Off when a share or plan is set by hand |
| `STRATA_GLM_LANE_GPU_MS` | 0.06 for GLM-5.x, DeepSeek V4 / V4.1, Hy4 and NemoChonk (v1.3.311) and Xing4.1 (v1.3.317) on NVIDIA, else 0 | the time of the GPU's own experts in a route, counted when the RAM-tier experts are split between the CPU and PCIe: a copy over PCIe holds those experts up, the CPU works beside them, so a lone RAM-tier expert goes to the CPU. Not used with a split set by hand (`STRATA_GLM_PCIE_SHARE`, `STRATA_GLM_CPU_PLAN`). `0`: the split before v1.3.311 |
| `STRATA_GLM_POOL_FLOOR` | 4 | the expert pool's smallest size in slots a layer (the spares and one resident); below it the engine refuses to start and says how much VRAM is short. Before v1.3.82 a route's experts (8) were the floor; a pool between the two runs the rest of every route from the scratch slots and the CPU lane ([Small VRAM](SMALL-VRAM.md)) |
| `STRATA_GLM_PREFILL_KEEP` | 4 | slots a layer the pool keeps while a prompt runs, on a pool that could lend no prompt chunk while keeping the full amount (a route, the spares and 2); the rest is lent to the prompt path and refilled after ([Small VRAM](SMALL-VRAM.md)) |
| `STRATA_GLM_PREFILL_SMALL_BELOW` | 32768 | the small keep (`STRATA_GLM_PREFILL_KEEP`) is also used when the full keep lends a prompt chunk shorter than this many tokens and the small keep lends one at least twice as long (Ornith-1.5-397B 16G64G on 16 GB: chunks 1,024 -> 12,288, 4K prompts ~3x faster). Since v1.3.146 32768 (was 4096): a 16 GB card runs a 16K prompt as one chunk instead of three (GLM-5.3-Flash 587 -> 1244 tok/s, DeepSeek V4 0731 1008 -> 1607; 4K prompts, 24 / 32 GB cards and V4.1 JA256 unchanged) - where at least 90% of the experts' bytes are held in VRAM and the RAM tier; below that (experts read from the disk) the engine keeps 4096, since the residents a prompt moves out push others to the disk (GLM-5.3-Flash on 16 GB with a 60 GB RAM tier at half the link speed: 512 tokens after the prompt 17.8 -> 15.3 tok/s). Set it to `32768` to take the one chunk there too. The chunk changes only the order of the prompt's sums - the KL of the tokens after it is the same as with three chunks - but greedy answers can differ from v1.3.145's; `4096` gives the old chunks. `0`: only when the full keep lends no chunk (v1.3.136) |
| `STRATA_GLM_PREFILL_DENSE_TIER` | off | DeepSeek V4 / V4.1, GLM-5.3 and the qwen35moe models (Ornith) on one GPU (issue #53; the speed measured on V4.1): `1` = a prompt longer than the prompt chunk also borrows the layers' dense weights in VRAM. They hold the prompt path's buffers, each layer's weights are copied back (from the model file's mapping, through a small pinned buffer) just before that layer runs - the next layer's while this one computes - and after the prompt every borrowed byte is written back, so the decode reads the same weights as before. Longer chunks mean fewer passes over the experts (less SSD and PCIe traffic)  (DeepSeek V4.1 UD-IQ2_XXS on an RTX 5090 capped at 16 GB, 44 GB RAM tier, iGPU off: chunks of 12,544 -> 32,768 and 32K prompts ~440 -> ~670 tokens/s; with a 262,144-token context chunks of 6,400 -> 32,768, 128K prompts 413 -> 1,374 and 250K 445 -> 1,662 tokens/s; decode the same). Each prompt pays the copies (0.9-3.7 s) and the write-back (~1 s, 6.4 GB). Where the model file's mapping is released after loading (Windows) the rows come from a copy in RAM instead (6.6 GB on this model). A pack made with `tools/dense_overlay.py` (a layer's rows in two places) takes it too. A prompt that fits the old chunk is left alone; a 32 GB card whose chunk is already 32,768 gains nothing. The longer chunk changes only the prompt's summing order, as any chunk size does. `2` (a test): every batched prompt takes the dense tier at the old chunk - the tokens must be the same as with `0` (`STRATA_DETERMINISTIC=1`). The start-up line `dense tier ...` and one line per prompt (chunk, layer loads, the time to put the weights back) show what it did. From v1.3.228 the setup writes `1` on a CUDA card under 20 GB for DeepSeek V4.1, and for DeepSeek V4 0731 on a PC with 80 GB of RAM or more (RTX 5090 capped at 16 GB, the setup's RAM tier, 32K prompts, median of 3: V4.1 1,046 -> 1,375 tokens/s at RAM tier 62 and 817 -> 1,013 at 30, decode level; V4 0731 1,879 -> 2,432, decode 44.0 -> 47.7; on a 64 GB PC V4 0731's decode fell 28.6 -> 25.9, so not there). Not for GLM-5.3: the score of a fixed text moved more than between two runs without it (nll 3.73 -> 3.82). GLM-5.4 and Xing4.1 from v1.3.300 (issue #89). GLM-5.4 IQ1_M, RTX 5090, 60 GB RAM tier, the other half of the experts on the SSD, with the VRAM held to 27 GB (about the expert pool of a 24 GB card with requantized dense weights): an 8K prompt 15-16 -> 190-211 tok/s (chunks of 768-1,024 -> 8,064), 20K at 419; with all 32 GB a 20K prompt 300 -> 432. The same tokens as without it at the same chunk. The pool must still be able to lend a 256-token chunk: a stock GLM-5.4 file on 24 GB at 32K cannot. With every expert in RAM (a user's report, [issue #89](https://github.com/zephel01/Abyss/issues/89): GLM-5.4 GSQ-RCO IQ2_XXS, RTX 3090 24 GB, 256 GB RAM, 32K context, all dense weights requantized to Q5_K, v1.3.302): 8K 126 -> 282 tok/s, 14K 127 -> 290, 20K 128 -> 292 (chunks of 768 -> the whole prompt), decode no slower; an overlay of only some of the dense weights was not enough there. |
| `STRATA_GLM_SEED_TAIL` / `STRATA_GLM_SEED_ROWS` / `STRATA_GLM_SEED_MARGIN` | 16 for DeepSeek V4 0731 / V4.1 1017, 0 (off) for the other models (v1.3.147) / 128 / 2 | the prompt's last chunk seeds the VRAM expert pool for the tokens after it (one GPU): in each MoE layer, up to `STRATA_GLM_SEED_TAIL` experts that the chunk staged from the RAM tier and that its last `_ROWS` rows routed most take the main slots of the residents those rows routed least (at least `_MARGIN` routes more). The expert is copied inside the GPU from its staging slot while the prompt holds it there, and the resident goes down into the RAM slot the expert came from (the tiers stay exclusive). It moves weights only - the answers are the same (deterministic md5 unchanged). RTX 5090, Gen4 x4, iGPU off, `=16`: DeepSeek V4 0731 UD-Q2_K_XL 32 GB 4K: the first 64 tokens after the prompt 54.6 -> 62.0 tok/s, V4.1 Compact JA256 42.4 -> 50.6, GLM-5.3 Maya-S-v2 IQ2_XXS 41.8 -> 44.0. The copies down share the link with the prompt's own staging, so the prompt is ~1-1.6% slower (V4 4K 845 -> 832 tok/s, the first token +0.08 s), but the first 64 tokens still end ~0.07 s sooner and 512 tokens are +4-10% faster; on 16 GB the prompt +0.3-0.9%, the first 64 tokens +4-9%. `=0` turns it off. Off by default on GLM-5.3: its 16K prompts lose at 512 tokens (47.9 -> 43.6 tok/s at `=32`): its text after a long prompt leaves the tail's experts. Not measured on HIP |
| `STRATA_GLM_PREFILL` / `--prefill` | `auto` | the prompt chunk: `auto`, a number of tokens (at most 40960, 32768 until v1.3.315; a larger one is held there with a `NOTE:` line), or `0` (token by token) |
| `STRATA_GLM_APPEND_WINDOW` | 31 | DeepSeek V4 0731 and GLM-5.3-Flash on one GPU: a prompt part of 2 to this many tokens - the next turn of a conversation the server reuses, a tool result - goes through the decode's verify window, 8 tokens at a time, instead of a token at a time (v1.3.227). The window's columns are the token path's bits, so the answers do not change (md5 under `STRATA_DETERMINISTIC=1`). RTX 5090 + RAM tier after an 8K conversation, time to the first token for 8 / 16 new tokens: V4 0731 149 / 290 -> 93 / 170 ms, GLM-5.3-Flash 205 / 366 -> 144 / 234 ms; through the server, a short turn ("Continue." after a 24-token answer, ~33 tokens read in two parts) 466 -> 277 ms (V4) and 603 -> 366 ms (GLM). From 32 tokens the batched prompt path stays (as fast or faster: V4 32 / 64 tokens 309 / 462 ms against the window's 311 / 551). `0`: off. V4.1 and the other models keep the token path (V4.1's window can still swap a close first choice). `STRATA_GLM_APPEND_TRACE=1`: one stderr line per append (tokens, windows, ms) |
| `STRATA_WATCHDOG_S` | 180 | the serve watchdog: a request with no progress for this many seconds ends the engine, and the server starts it again (`0` = off). A big file copy while a long prompt runs (memory pressure: 200 GB to a network share here) can hold the engine up for minutes at one place, which the watchdog reads as stuck; raise it (`600`) or copy at another time |
| `STRATA_GLM_PREFILL_SUB` | auto (NVIDIA), 1024 (HIP) | the prompt's mixer and dense-FFN sub-batch (16-8192). HIP's default 1024 since v1.3.40 (it was 256: AI PRO R9700 DeepSeek V4 8K / 16K prompts +8% / +10%, GLM-5.3-Flash +13% / +15%) |
| `STRATA_GLM_PROMPT_SKIP` | on | DeepSeek V4.1, one device: a long prompt's rows before its last 2,668 stop at layer 20's attention (layers 20-39 read them only through layer 20's compressed KV; exact up to the experts' summing order; v1.3.58, 32K prompts 64 -> 101 tok/s on an AI PRO R9700). `0`: off |
| `STRATA_GLM_V41_BATCH` | on | DeepSeek V4.1's prompt attention: its projections (q_a, kv, the compressor, q_b, the output LoRA) as GEMMs over a sub-batch, the ring / compressed rows / indexer / attention still a token at a time (v1.3.59; with the skip, AI PRO R9700 8K / 16K / 32K / 60K prompts 86 / 101 / 101 / 101 -> 185 / 242 / 273 / 262 tok/s, KL at the run-to-run floor). `0`: the token path's attention a token at a time |
| `STRATA_GLM_V41_ATTN_TOK` | off | `1`: the V4.1 prompt attention's window ring, compressed rows, indexer and attention a token at a time again (v1.3.59's path, for A/B). Off: batched over each sub-batch (v1.3.60; with the Engram GEMM below, AI PRO R9700 + iGPU, UD-IQ2_XXS 8K / 16K / 32K / 60K prompts 237 / 292 / 314 / 277 -> 363 / 596 / 781 / 896 tok/s, Maya-XS 192 / 334 / 327 / 288 -> 964 / 1055 / 1093 / 1028; KL 0.0038-0.0040 at 8K-40K against the token loop) |
| `STRATA_GLM_V41_ENG_GEMM` | on | V4.1 prompts: Engram's engram_kv as one FP16 GEMM over each 256-token block (v1.3.60; the token path's GEMV read its ~160 MB again for every token, 32K prompt 20 -> 3.9 s). `0`: a token at a time |
| `STRATA_GLM_V41_CAND_ROW` | off | `1`: V4.1 prompts' candidate blocks (the indexer's rows past 16K visible) a row at a time again. Off: a launch a group of rows (v1.3.63). On HIP gfx11 / gfx12 V4.1's 32-head indexer scores on WMMA too (`STRATA_DS4_IDX=1` goes back; 40K prompt 3.4 -> 1.9 s of GPU time); with both, AI PRO R9700 Maya-XS 32K / 60K prompts 1,093 / 1,028 -> 1,119 / 1,214 tok/s (UD-IQ2_XXS 60K: the SSD is the limit, unchanged) |
| `STRATA_GLM_USAGE` | `<pack>/expert_usage.txt` | your expert usage between starts; `0` = off |
| `STRATA_GLM_PRIOR` | set by the server | a routing profile (`expert_counts.txt` lines, `tools/glm_expert_prior.py`) for a pack without its own: the tiers warm in its order and each layer's VRAM share follows it. The server points it at `data/expert_counts/` for the models Abyss ships one for (Qwen3.8-Flash-Next, any quant; v1.3.86: RTX 5090, ISTA IQ3_S, `--bench` 87.6 -> 116 tok/s with the swap rule above) |
| `STRATA_GLM_NO_REUSE` | off | `1`: no conversation reuse (`0` or empty: off, as unset) |
| `STRATA_SNAP_AT` | on | the server: the conversation's state is kept where the prompt's last message ends (GEN key `snap_at=`), not just before the prompt's last token, so a next turn continues from it even when it sends the previous answer back otherwise than it was written - a turn cut by max_tokens mid-reasoning with an empty answer is not rendered, which used to make the next turn read the whole conversation again (#59). DeepSeek V4 / V4.1: one token earlier (their templates join two user messages in a row). `0`: before the last token, as before |
| `STRATA_GLM_SLOTS` | 4 (GLM-5.3), 8 (Qwen3.8 / Ornith / Qwen3.8-27B / Ling-3.2-air / Inkling 2 Mini / DeepSeek V4.1) | conversation slots: the engine holds one conversation; a request that does not continue it first sets it aside and then takes back the slot it does continue (the longest whose tokens are an exact prefix of the prompt), so chats - and Claude Code's main thread and its subagents - that take turns no longer read each other's prompts again. GLM-5.3: files. Qwen3.8 / Ornith / Qwen3.8-27B: host RAM first (`STRATA_GLM_SLOT_RAM_GB`), then files; a slot holds the delta-net states and every attention cache's rows (Qwen3.8 UD-IQ3_XXS: 1.05 GB at 36K tokens). RTX 5090, Qwen3.8 UD-IQ3_XXS, a 30K main thread and a 20K subagent taking turns: each switch back 11.1 s -> 0.2 s of prompt (+0.1-0.3 s to set aside and take back). A slot gives the same state as the conversation's own snapshot (the same tokens follow). Ling-3.2-air: the KDA states and conv rows and the MLA layers' latent rows, 79 MB + 8.2 KB a token (0.37 GB at 35.7K tokens); RTX 5090, bartowski Q4_K_M, four threads of 10-36K tokens taking turns: a thread coming back answers after 2.1-3.8 s instead of 7.1-19.2 s, every answer the same as the thread alone. Inkling 2 Mini (v1.3.222): the snapshot (the short-convolution states and the window layers' rings), the full layers' K / V rows and the DSpark drafter's context (its rings, so a thread coming back drafts as it would have alone), ~0.5 GB + ~37 KB a token in host RAM (0.79-0.90 GB at 7-10K tokens, 1.64 GB at 30K, 2.01 GB at 41K) and no VRAM (the expert pool the same with and without slots); not with `--parallel` above 1 (each lane keeps its own conversation). RTX 5090, UD-Q4_K_XL, `--max-context 65536`, the drafter on, four threads (EN / JA / code 7-10K tokens, EN 30K) taking turns, 256 tokens a turn: a thread coming back starts answering after 0.36-0.72 s instead of 0.89-1.16 s (7-10K) and 0.49 s instead of 3.56-3.58 s (30K), the whole turn 1.2-1.8 s instead of 2.0-2.4 s and 1.6-1.7 s instead of 4.7-4.9 s; a 41K thread 0.54-0.72 s instead of 4.95-4.98 s. Held to 12 GB (`STRATA_GLM_VRAM_GB=12`): 1.69-2.05 s instead of 3.37-3.73 s and 1.87-1.93 s instead of 7.73-7.75 s. Every answer is the md5 of the thread alone (all in VRAM; at 12 GB with `STRATA_DETERMINISTIC=1`) - reading a thread again from the start gives other bits than continuing it. A conversation belongs to the API key it came with: another key's requests never take it back. Text only (a conversation with pictures is not set aside); DeepSeek V4.1 (one GPU): the window rings, the KV slots' rows and the Engram history, ~3.2 KB a token (0.4 GB at 127K tokens), in host RAM first as on Qwen3.8. Off for DeepSeek V4 and for a model split across GPUs. `0`: off - one conversation, as before. AMD, reported in [#88](https://github.com/zephel01/Abyss/issues/88): DeepSeek V4.1 1214 on an RX 9060 XT 16 GB (HIP, 128 GB of RAM), chats of 50K and 20K tokens taking turns: time to first token on a switch back 54-77 s and 25-39 s -> 1.7-2.6 s; the same answers, decode unchanged. |
| `STRATA_GLM_SLOT_RAM_GB` | auto | the slots' RAM on Qwen3.8 / Ornith / Qwen3.8-27B (pinned host memory, outside the RAM tier): auto = a quarter of the memory free when the first slot is set aside, at most 8 GB; a slot is never kept in RAM with less than 8 GB of the machine's memory left after it. Over it the least recently used slot goes to a file (read back in ~0.3 s a GB). `0`: files only (GLM-5.3 always) |
| `STRATA_GLM_SLOT_ARENA` | 1 | the slots' RAM (`STRATA_GLM_SLOT_RAM_GB`) is reserved in one piece as the engine starts, so setting a conversation aside does not wait for memory (0.18 s a GB). Only when 32 GB stay free after it. `0`: reserved a conversation at a time |
| `STRATA_GLM_RAM_FULL` | auto | keep a copy of every expert in RAM, the ones in VRAM too, so that an expert leaving VRAM (for a prompt's buffers, or for a warmer one) costs no copy. auto: on an NVIDIA card with the whole model on one GPU, when the RAM tier's budget holds all experts and 16 GB more. Uses that much more RAM (Qwen3.8-Flash-Next IQ3_S: 47 GB instead of 27). `0`: RAM holds only what VRAM does not. `1`: also on AMD, still only when it fits |
| `STRATA_PREFILL_RAW_ROWS` | 1 | a prompt's token embeddings and n-gram table rows (Qwen4, Qwen3.8-Flash-Next) go to the GPU as they are stored and are decoded there. `0`: decoded on the CPU |
| `STRATA_GLM_SLOT_GB` / `STRATA_GLM_SLOT_DIR` / `STRATA_GLM_SLOT_MIN` | 16 / `<pack>/slots` / 1024 | the slots' files: at most this many GB (least recently used removed), in this folder (emptied at start unless `STRATA_GLM_SLOT_KEEP`), never written with under 8 GB free on its drive; conversations shorter than `_MIN` tokens are not set aside, and a kept conversation is taken back in place of the one in the model when it covers at least `_MIN` more tokens of the prompt (a first turn sent again no longer hides the longer conversation) |
| `STRATA_GLM_SLOT_KEEP` / `STRATA_GLM_SLOT_DAYS` | off / 7 | `1`: the slots outlive the engine - the conversations go to files when it ends and the next start takes them back (a file unused for `_DAYS` days, or another model's, is removed) |
| `STRATA_GLM_THINK_RESERVE` | 1024 | (server) tokens a thinking block always leaves for the answer (at most half of the request's `max_tokens`) |
| `STRATA_GLM_END_GUARD` | 1 | (server) the end-of-turn guard: a turn that ends inside the reasoning closes the reasoning instead, and a turn that ends right after it with no answer takes the next most likely token, once each (a heavily quantized model's empty answers); `0` = off |
| `STRATA_GLM_LOOP_LONG` | `1024` | the long-loop guard while thinking: a block of 33..N tokens written three times in a row, token for token (and at least 256 repeated tokens), closes the reasoning the way the thinking budget does and the answer follows (V4.1 at temperature 0 went over the same 143-token list for 18K tokens until the answer room closed it); the answer is not watched; `0` = off (only the short-pattern guard, as before) |
| `STRATA_GLM_THINK_BRIDGE` | (a sentence) | (server) what a reasoning block closed by the thinking budget or the loop guard says just before its `</think>`: that the thinking stops here and the answer follows in the question's language (a bare `</think>` mid-thought let Qwen3.8 go on thinking in English in the answer, issue #36); another text replaces it, `0` = a bare `</think>` as before |
| `STRATA_ANSWER_ROOM` | 1 | (server) the answer room: with thinking on, a reasoning block still open when a quarter of the max tokens is left (at least `STRATA_GLM_THINK_RESERVE`, 1024, at most half) is closed the way the thinking budget closes it (the bridge, then `</think>`), so a capped request ends with an answer instead of an empty `length` - with the run config's `thinking_budget` or without it (before, only with it); `usage` says `reasoning_closed_by: "answer_room"`. `0` = off |
| `STRATA_INK_REWRAP_BUDGET` | 512 | (server, Inkling 2) a thinking message the model opens again after an earlier one counts against the same thinking budget (the run config's `thinking_budget` or the answer room); one opened when the budget is used up may think this many tokens more. Then the server closes it (the bridge, `<|end_message|>`) and starts the answer message, so the turn does not think on to `max_tokens` with an empty answer. An answer whose thinking stays within the budget is unchanged. `0` = off (before v1.3.209) |
| `STRATA_SOFT_END` | 16 | (server) an end-of-turn token (`<|im_end|>`, GLM's `<|observation|>`, DeepSeek's end of sentence, ...) inside the reasoning or an open tool call is kept as text and the answer goes on, at most this many times a request (a file written by a tool call that quotes a chat template); `0` = such a token always ends the turn |
| `STRATA_LANG` | (none) | (server) the default language profile of every request (`ja-en`, `ja-en-strict`, `zh-en`, `ko-en`, `en`, `ja-auto`; see "Keeping the answer in one language"): tokens of the other scripts are banned in the answer; a request's own `"lang"` wins, `off` = none |
| `STRATA_FOLD_RADICALS` | 1 | (server, v1.3.261) Kangxi / CJK radical code points in the messages' text (PDF text) mapped to the ideographs; `0` = off |
| `STRATA_LANG_THINK` | 0 | (server) `1` = the language profile applies to the reasoning as well (the default: the answer only) |
| `STRATA_JA_SYSPROMPT` | 1 | (server) DeepSeek V4 0731: a request without a system message whose last user message has kana gets the system message `日本語で答えてください。` (see "Keeping the answer in one language"); `0` = off |
| `STRATA_KEEP_PAST_THINK` | 1 | (server) Qwen3.5-family chat templates from before 2026-11 (Ornith-1.5-122B, Qwen3.5-9B QSA) drop the `<think>` block of assistant turns before the last user message, so turn 2 cannot reuse turn 1 and reads the whole conversation again; the server gives such a template the newer test (keep it unless `preserve_thinking` is false). `0` = the template as it is |
| `STRATA_OOMD_GUARD` | 1 | (server, Linux) Help against systemd-oomd ending the whole terminal while a big model loads: when free RAM (MemAvailable) is under 0.8x the model's size and your user slice holds 1 GiB or more of file cache, the server drops the model files' clean cached pages before the engine starts (one `[abyss] memory: released ...` line). It also leaves a small `<log>.engine-run.json` while the engine runs; if the next start finds one from an engine that did not end cleanly, it says so, quoting systemd-oomd's journal line when there is one. `0` = both off |
| `STRATA_THINK_LATE_HOLD` | 1024 | (server) after the thinking budget (or the answer room) closed the reasoning, the answer's first this many characters are held; if the model closes its thinking again with a second `</think>` within them, that text is sent as reasoning, not as the answer (v1.3.257; Maya #1286 / #1392's case: GLM, DeepSeek V4.1). Nothing else is delayed. `0`: off (the text went out as the answer, the tag dropped) |
| `STRATA_TOOL_NONE_NOTE` | 1 | (server) `tool_choice: "none"` in a conversation that holds tool calls: a last user turn asks for a prose answer (a call the model writes anyway is never sent, as a call or as markup); `0` = no note |
| `STRATA_ENGINE_STALL_S` | 90 | (server) an engine silent that long with no CPU, disk or GPU work is ended and started again by the next request; `0` off |
| `STRATA_ENGINE_START_S` | 1800 | (server) the most a start may take before READY (a model loading from the SSD takes minutes); past it the engine is ended and the start fails with a line; `0` no limit (v1.3.78) |
| `STRATA_ENGINE_DRAIN_S` | 120 | (server) a request stopped early (the client left) is drained to its DONE; an engine silent that long after the STOP is ended; `0` no limit (v1.3.78) |
| `STRATA_ENGINE_WRAP_S` | 40 | (server) at Ctrl+C / SIGTERM a request in progress closes its thinking and answers for up to this long, then is cut |
| `STRATA_ENGINE_QUIT_S` | 50 | (server) how long the engine gets to end after QUIT (with `STRATA_GLM_SLOT_KEEP` it writes its conversation first); then it is killed. llama-swap's unloadTimeout should exceed it |
| `STRATA_VISION_START_S` / `STRATA_VISION_ENCODE_S` | 600 / 120 | (server) the image encoder's start and each picture's answer; past them it is ended, the request gets an error and the next picture starts it again (v1.3.78) |
| `STRATA_HTTP_BACKLOG` | 256 | (server) the listen backlog: requests waiting to be accepted |
| `STRATA_MAX_BODY_MIB` | 256 | (server) the largest request body; a larger one is answered 413 before it is read |
| `STRATA_ALLOWED_HOSTS` | (empty) | (server) more names the `Host` header may carry besides `localhost`, IP addresses and this PC's own names (the DNS rebinding check): comma-separated, a leading dot allows a whole domain (`abyss.example.com,.ts.net`), `*` turns the check off |
| `STRATA_HTTP_STALL_S` | 120 | (server) the longest one socket operation may wait, in seconds: a read of the request (a body that stops arriving is a 408) or one write of the answer. Per operation, not per request - long prompts and long streams are not cut. A client that stops reading a stream (a PC gone to sleep, a dropped VPN) no longer holds the engine: its answer is cancelled as on a disconnect and the next request runs. `0` = no limit |
| `STRATA_FIT_FLOOR` | min(1024, context / 4) | (server) when `fit_max_tokens` clamps a max_tokens the context cannot hold (the Anthropic API by default), the fewest answer tokens it may leave; fewer is a 400 `prompt is too long: N tokens > M maximum` (Anthropic shape, `context_length_exceeded` on the OpenAI API), on which Claude Code compacts the conversation. A request without max_tokens still gets the rest of the context. `0` = clamp down to 1 token (before v1.3.172) |
| `STRATA_RAW_SPECIALS` | 0 | (server) `1`: special-token text inside messages becomes the control token again (the old encode, every such text a token) |
| `GPU_MAX_HW_QUEUES` | 2 (HIP) | ROCm's hardware queues a device: the server passes 2 when neither the shell nor the config sets it (v1.3.40). AI PRO R9700 DeepSeek V4 prompts 8K / 16K: 586-650 / 676-684 tok/s on 1 (a value R9700 guides spread against a MES firmware's idle power; 12 W idle here either way), 653-737 / 748-756 on ROCm's 4, 866-995 / 999-1,011 on 2 |
| `STRATA_GLM_IGPU` | auto | the iGPU lane: on when `libabyss_igpu.so` and a HIP device are there and it is clearly faster than the CPU (`STRATA_GLM_IGPU_MARGIN`); `0` off, `1` on even when slower. `STRATA_GLM_IGPU_LIB=<path>`: another library |
| `STRATA_GLM_IGPU_MARGIN` | 1.5 | auto: the iGPU takes the lane only when its start-up timing of an expert is this many times faster than the CPU's (the timing leaves out what an iGPU call costs inside a real token: on a Ryzen AI Max+ 395 + RTX 5090, Qwen3.8 16G64G timed a near tie - 0.022 ms vs 0.019-0.025 - and every run that picked the iGPU decoded slower, MTP 141 -> 132 tok/s, default 94 -> 89; GLM-5.3 / V4 / V4.1 time the iGPU 1.9-2.7x faster and keep it). With the exact combine (`STRATA_GLM_LANE_XC`, Qwen3.8 by default) the CPU keeps the lane: the iGPU's sums are not the GPU's bits and the answers would depend on the lane again. `1` = the faster of the two (the older pick) |
| `STRATA_GLM_IGPU_TIMEOUT_MS` | 20 | a lane call later than this goes to the CPU threads (0: wait) |
| `STRATA_GLM_IGPU_POKE_MS` | 500 | how long after a route the service thread keeps the iGPU busy with a no-op kernel every 50 us (v1.3.40; was 20). DeepSeek V4.1 waits on the SSD between routes for longer than 20 ms, and an idle iGPU then took 21-27 ms to answer (AI PRO R9700 + 8060S, the slowest held-out sequence: 123 late calls and 80.4 ms a token; 500: 3 calls, 65.6 ms) |
| `STRATA_GLM_IGPU_COLS` | on | a verify window's (DSpark / repeat drafts) iGPU-lane experts in one lane call for all its columns, each expert read once for every column that routes to it (v1.3.89; the same bits; RTX 5090 + Radeon 8060S, DeepSeek V4.1 UD-IQ2_XXS + DSpark: lane 60-62 -> 54-57 us an expert, decode -3-5% a token, swe-bench 48.6 -> 51.0 tok/s). `ABYSS_IGPU_COLS_UNION=0`: the one call keeps per-column grids (no shared reads); `0`: a lane call a column |
| `STRATA_GLM_IGPU_EARLY` | on | a route that reads experts from the SSD starts its iGPU lane before the reads instead of after them (v1.3.36; DeepSeek V4.1 -2%, same logits); `0`: after |
| `STRATA_GLM_IGPU_XQ` | on | the lane takes the token's input already quantized (q8_1) by the GPU from the request instead of quantizing it again (v1.3.36, bit-identical); `0`: quantized on the iGPU |
| `STRATA_GLM_PREFILL_IGPU` | on | the prompt's RAM-tier experts on the iGPU; `0`: the CPU threads |
| `STRATA_GLM_PREFILL_CPU` | on | the prompt's CPU share (RAM-tier experts computed on the host while PCIe stages the rest); `0`: every expert over PCIe |
| `STRATA_GLM_PREFILL_XROWS` | 32 | with `STRATA_GLM_LANE_XC`: the prompt's experts of at most this many rows of a chunk are computed in the decode kernels' arithmetic - on the GPU when resident, on the CPU from the RAM tier (all of those, whatever the timing), the same bits either way - and the CPU takes no larger expert; larger ones go through MMQ. So the prompt does not depend on what was resident or on the CPU's learned share (an expert read from disk still goes through MMQ). `0`: the timing-learned share (1-32) |
| `STRATA_GLM_PREFILL_PIN_MB` | none | the most MB one of the CPU share's pinned host buffers may take; when they do not fit (or do not allocate, or would leave under 2 GB of RAM free) the prompts stage every expert over PCIe from then on (#31). `0` = as `STRATA_GLM_PREFILL_CPU=0` |
| `STRATA_GLM_IGPU_FUSED` | on | the prompt's iGPU experts through the fused int8 tensor-core pass (gfx1151, IQ2_XS / IQ3_XXS experts at 4096 / 2048; v1.3.18); `0`: the one-row kernels. `ABYSS_IGPU_FUSED_CHECK=<n>` compares the first n calls against them (stderr) |
| `STRATA_GLM_MV_Q6K_SPLIT` | per GPU | `1`: Q6_K GEMVs of up to 4,096 blocks 4 warps a row, `0`: one warp a row. Unset: the engine's per-GPU choice (gfx12 one warp - an R9700 7.5 instead of 8.8 ms a DeepSeek V4.1 token -, others 4 warps); `./abyss.sh --gpu-tune` measures it (v1.3.51) |
| `STRATA_GLM_MV_SPLIT` | auto | dense GEMVs with a row over 4 warps: unset = under 256 blocks, and Q6_K up to 4,096 blocks (v1.3.18); `0` one warp a row always, `2` / `4` that split always. Not bit-identical to one warp a row |
| `STRATA_GLM_MV_FUSE` | on (HIP) | a small GEMV call of several types (DeepSeek V4's projections of x) in one launch, 4 waves a row (v1.3.40; a small GEMV costs 15-29 us on an AI PRO R9700 whatever its size); `0`: a launch per type. Not bit-identical to the typed kernels |
| `STRATA_GLM_GRID_PAD` | on (HIP, except gfx11) | launches whose waves land at or just below a multiple of the GPU's wave slots get a few empty blocks (v1.3.40): on gfx1201 such a dispatch delays the next one by 8-14 us (ROCm/TheRock#9300), and DeepSeek V4's 4096-row GEMVs and expert down hit it ~275 times a token (AI PRO R9700: 22.2 -> 20.2 ms a token). Bit-identical. Off by default on gfx11 (issue #9, RX 7900 XT: no stall, padding within noise; v1.3.54); `0` off everywhere, `1` on everywhere |
| `STRATA_GLM_HC_CPU` | on (HIP), off (NVIDIA) | deepseek4: the CPU / iGPU lane's part of a MoE layer is added by the next layer's attention-side mHC read (hc3) instead of a wait kernel of its own - a launch less a layer, the answer read by hc3's 32 blocks (v1.3.42). Bit-identical; `0`: the wait kernel; `1` on NVIDIA too (not measured there) |
| `STRATA_GLM_HC3_V41` | on (HIP), off (NVIDIA) | DeepSeek V4.1: the mHC read at its 5120 width as hc3 (40 blocks, the lagged collapse) instead of hc2. Only the sums' order changes. RTX 5090, V4.1 JA256, p4k + 512 tokens, n-gram drafts off: decode median 65.1 -> 67.9 tok/s (+4%, 3 runs each), but the KL on 8 held-out sequences went up on 7 of 8 (mean 0.3815 -> 0.3839), so NVIDIA keeps hc2; `1`: hc3 on NVIDIA too, `0`: hc2 on HIP |
| `STRATA_Q4X_PLE_GGUF` | the pack's | Qwen3.8-Flash-Next: read the PLE table (`per_layer_token_embd`) from this GGUF instead. IQ4_NL, Q5_1, Q8_0 or BF16 (Q5_1 / BF16 from v1.3.117). RTX 5090, 16G64G (M16b) KL against NVFP4: IQ4_NL 0.0826, Q5_1 0.0732, Q8_0 0.0714 at the same speed; the table is read row by row, so a bigger type costs disk, not VRAM |
| `STRATA_Q4X_PLE_RAM` | automatic | `qwen4exp` (Qwen4-35B-A3B, Qwen3.8-Flash-Next): `1` reads the whole PLE table into page-locked RAM at load and takes every row from there (no SSD read waited on before layer 1; the same tokens), `0` reads the rows from the SSD as before (v1.3.252). Automatic: on when MemAvailable covers the table + `STRATA_GLM_RAM_HEADROOM_GB` + every routed expert, the table + the experts stay within 73% of the RAM, and the memory is not unified. RTX 5090, Qwen4-35B-A3B UD-Q4_K_XL: 11.5 GB pinned, ~2.6 s at load, n-gram +6-11%, DFlash 2 +5-16%, 4K prompt ~3,400 -> ~4,700 tok/s; Qwen3.8-Flash-Next 16G64G: the table's shard is 51.3 GB (47.8 GiB), so it stays off on a 123.5 GiB machine; forced on it pins 28.8 GB (7 s), code +3.9% (one run). HIP (v1.3.254, `STRATA_HIP_PATH` bit 32): the buffer is page-locked with `mlock` instead of registered with the GPU - only the CPU reads it, and a registered range let MMU invalidations (compaction, page-cache pressure) stop the GPU for seconds mid-decode in about 1 run in 3 on an AI PRO R9700 |
| `STRATA_Q4X_PLE_PREFETCH` | on | Qwen3.8-Flash-Next with the MTP drafter: each verify window's PLE table rows (16 SSD reads a token) are read into the row cache as soon as the drafter knows the token, a draft step before the window needs them (v1.3.87). RTX 5090, ISTA IQ3_S: the window's wait for its rows 0.8-1.1 ms -> 0.1-0.25 ms, drafter on +3%. `0`: read when the window starts |
| `STRATA_Q4X_HC_FUSE` | on (NVIDIA), off (HIP) | Qwen3.8-Flash-Next: a token's hyper-connection mixes (97 a token) in two launches instead of five, the same bits (v1.3.86; `hc4_fused_parity` checks it). RTX 5090, ISTA IQ3_S: the mixes 2.98 -> 2.21 ms a token, token by token +8%. The MTP verify windows too from v1.3.87 (a window's 97 mixes 2.6 -> 1.8 ms at 2 columns, 5.5 -> 2.6 ms at 5; drafter on +8%). `0`: five launches; `2`: tokens fused, windows five (for A/B) |
| `STRATA_Q4X_HEAD_COLS` | 1 | Qwen4-35B-A3B on an RTX 50 card: a verify window's router, routes and shared expert (gate, up, activation) in one launch; a window whose experts are all in VRAM routes in one block. The same bits as `0` (the launches one by one), so `STRATA_ROUNDING` does not matter to it |
| `STRATA_ROUNDING` | fast | `fast`: the fastest kernels, also where they round apart from earlier releases. `compat`: rounds as v1.3.323 did, so greedy answers keep their wording across the update, at that release's speed. Neither is more exact: the quality measured the same. Today it covers Qwen4-35B-A3B's decode (`STRATA_Q4X_GDN_CHAIN`, `STRATA_Q4X_HC_CHAIN`, which go before it when set) |
| `STRATA_Q4X_GDN_CHAIN` | on (NVIDIA RTX 50 series, 64 SMs or more) | Qwen4-35B-A3B decode: a delta-net layer's projections, convolution, recurrence and output in one launch, for a token and for a draft window of up to 8. Q8_0 or Q4_K / Q5_K / Q6_K projections. Rounds apart from the separate launches; a token gets the same bits with and without drafts. `0`: the separate launches |
| `STRATA_Q4X_HC_CHAIN` | on (NVIDIA RTX 50 series), with 1 GiB of VRAM left after its copies | Qwen4-35B-A3B decode: each hyper-connection read in one launch, from rearranged copies of its Q8_0 matrices (364 MB more VRAM, the same values). `0`: off, without the copies; `1`: also when less VRAM is free |
| `STRATA_Q4X_DFLASH_HEAD2` | on | The DFlash 2 drafter's tokens (Qwen4-35B-A3B) through a 2-bit copy of a Q8_0 or Q6_K output head, the best rows scored again by the full head. Changes drafts only, never which tokens the model accepts. `0`: the whole head |
| `STRATA_Q4X_HEAD2` | on (NVIDIA, with the DFlash 2 drafter) | Qwen4-35B-A3B: the window that checks the drafts takes the model's own output head through the same 2-bit copy, the best rows scored by the full head. Greedy answers are the same. Against the full head over 6,963 columns the best 30 tokens were the same in all, and 16 columns differed somewhere in the best 64 (the largest probability left out 0.008%). The full head is used by itself while tokens are banned and for `STRATA_GLM_SCORE`. `0`: always the full head |
| `STRATA_Q4X_GDN_FUSE` | on (NVIDIA; HIP from v1.3.254, `STRATA_HIP_PATH` bit 2) | `qwen4exp` (Qwen3.8-Flash-Next, Qwen4): a delta-net layer's middle (the q / k L2 norm and the gates, the recurrence, the gated output norm and its q8_1) in one launch instead of four, token by token and in the MTP verify windows (there after the gates: three launches into one); the same bits (`gdn_core_parity`). RTX 5090: 36 layers 0.44 -> 0.33 ms a token alone, about +1% decode (within the bench's drift). `0`: the separate launches |
| `STRATA_Q4X_HC_CLUSTER` | on (NVIDIA sm_90+) | `qwen4exp`: the hyper-connection's combine + norm (`hc4_combine_norm`, ~80 a token) on a cluster of n_embd / 256 blocks a stream instead of one block, the norm's sum read through distributed shared memory in the old order - the same bits (Qwen4-35B-A3B: ~6.1 -> ~3.5 us each). `0`: one block a stream |
| `STRATA_Q4X_TOPP_FAST` | on | `qwen4exp` drafters (MTP, DFlash 2): the draft's top probability over 8 blocks instead of one (the same partial sums in the same order: the same bits; ~41 -> ~13 us a pick on an RTX 5090). `0`: one block |
| `STRATA_Q35_QSA` | on when the GGUF has QSA indexers | Dense qwen35 GGUFs with QSA indexer tensors (`attention.indexer.*`, e.g. higa2515/Qwen3.8-27B-QSA-GGUF; layer and head counts are read from the GGUF): past top_k + 3 cells each full-attention layer attends to the indexer's top_k / 4 best 4-cell blocks plus the query's own block (top_k from `attention.indexer.top_k`: 2048 = 512 blocks on the 27B file; prompt, decode and MTP verify windows; all KV is kept); an attention layer whose `attention.compress_ratios` entry is 0 stays dense. `0` = dense attention as on a normal file (the same output as before this feature); `2` = the indexer keys are still built but attention stays dense (a test control). Off with `--kv` quantized KV and for requests with images (dense there); on AMD (HIP) from v1.3.170 (dense before). |
| `STRATA_Q35_QSA_DENSE_LAYERS` | unset | Test control for the QSA path above: a comma list of attention layers (e.g. `3,31`) that stay dense although the file has indexers for them (the same file, those layers' indexers unused). A shipping file says it in its metadata instead: `attention.compress_ratios` 0 on an attention layer = that layer dense (Qwen3.5-9B QSA keeps layer 3 dense this way, [Qwen3.5-9B QSA](#qwen35-9b-qsa)). Unset: the file's ratios as they are. |
| `STRATA_Q35_QSA_PICK` | unset | Test control for the QSA path above, not for use: `recent` replaces the indexer's choice with the newest 512 blocks (a sliding window), `first` with the oldest ones. |
| `STRATA_Q4X_QSA_BATCH` | on | Qwen3.8-Flash-Next prompts: the QSA layers' attention for the rows past the first 2,051 cells runs 64 rows a launch, each over its own selected cells read in place, instead of a cell copy and an attention launch a row; the indexer keys of a sub-batch go in two launches instead of one a row. The same bits (`qsa_rows_parity` checks both). RTX 5090, ISTA IQ3_S: the QSA stage 2,000 -> 346 ms over the bench's 12,353 prompt tokens; 8K prompt 1,555 -> 2,360 tok/s (+52%), 32K 1,710 -> 3,015 (+76%), 2K +5%. `0`: a row at a time. HIP: on from v1.3.263 (#72, sh-Tx2Lym's RX 9070 XT, v1.3.262, `--kv int8`, 256K: Flash-Next 5K / 78K prompts 794 -> 969 / 1,038 -> 1,431 tok/s; Qwen4 with `STRATA_Q35_ATTN=1` too 2,017 -> 2,879 / 1,676 -> 2,697; the same md5 with and without, decode unchanged). Qwen4 / qwen4exp (8 query heads a KV head): the group's attention goes batched only with `STRATA_Q35_ATTN=1` (that is also the older decode attention kernel); without it only the indexer keys are batched |
| `STRATA_Q4X_QSA_SHARE=0` | on (CUDA) | Qwen4-35B-A3B prompts: 8 consecutive rows read a selected cell's K / V once, on tensor cores (each row still attends to exactly its own selection). FP16 KV only. `0`: a row at a time. `STRATA_Q4X_QSA_QLO=1` keeps the queries' low FP16 half, `STRATA_Q4X_QSA_SPLIT=1..8` sets the blocks a group |
| `STRATA_Q4X_QSA_ROW` | on with 12 query heads a KV head (CUDA), with 8 on an RTX 50 | Qwen3.8-Flash-Next prompts: every row attends to its own selection on tensor cores. FP16 KV only; needs `STRATA_Q4X_QSA_SHARE` on. `0`: 64-256 rows a launch without tensor cores, `1`: also for 8 query heads on older cards (Qwen4-35B-A3B), in place of the shared reads |
| `STRATA_Q4X_HC_MIX=0` | on (CUDA, Ampere and later; AMD, RDNA4) | `qwen4exp` prompts whose hyper-connection up matrix is not Q8_0 (Qwen3.8-Flash-Next: BF16): the up product, the gates and the mix in one launch. `0`: a cuBLAS product, then the mix |
| `STRATA_QSA_SCORES_WMMA=0` | on (AMD, RDNA4) | `qwen4exp` prompts on AMD: the QSA indexer's block scores on the matrix cores (an R9700, 32K context: 1.33 -> 0.31 ms for 256 rows). `0`: the FP32 kernel |
| `STRATA_QSA_TOPK_PAR=0` | on | `qwen4exp` prompts: each digit of the QSA block top-k found by 256 threads. `0`: by one thread. The same cells either way |
| `STRATA_Q4X_QSA_ANY=0` | on | the batched prompt attention also for 8 or 16 query heads a KV head; `0` returns to one row per launch |
| `STRATA_Q35_GDN_TC=0` | on (CUDA, Ampere and newer) | delta-net prompts of 32 rows and more (Qwen4-35B, Qwen3.8, Ornith-1.5): the recurrence on tensor cores, 32 rows a chunk with three-pass FP16 products (FP32's error level, another summation order; ported from Strata, MIT); ~15 MB of VRAM. `0`: the FP32 kernel of `STRATA_Q35_GDN_ROWS`. `2` / `4`: blocks a value head (default 4 where they all fit the card at once, else 2) |
| `STRATA_Q35_GDN_CHUNK=0` | on (RTX 50 series) | Qwen4, Flash-Next, Ornith and their relatives: a prompt's delta-net layer - conv, norms, recurrence, closing norm - in one pass over chunks of 16 rows with BF16 operands (adapted from Basalt, `third_party/basalt`): prompts read 4 - 8% faster on an RTX 5090. `0`, and every older card: the steps apart, the recurrence by `STRATA_Q35_GDN_TC`. `STRATA_Q35_GDN_STRIPE=8/16/32/64`: the state columns a block takes (default: by the card) |
| `STRATA_DENSE_I8=0` | on (RTX 50 series) | Dense models (Qwen3.8-27B, Muse-Glimmer, llm-jp and others whose FFN runs on the int8 tensor cores): the prompt's FFN and projections over weights unpacked to int8 first, a layer and chunk at a time (one scale a weight row, one a 128 activation values): prompts read 1.25 - 1.7x as fast on an RTX 5090, ~50 MB more VRAM on Qwen3.8-27B. `2`: the FFN alone, `3`: the projections alone. `0`, Q8_0 weights and every older card: the products over the weights as stored. `STRATA_DENSE_I8_MIN` (1024): the tokens a chunk from which it is taken - under ~1,000 the unpacking costs more than it saves |
| `STRATA_PROJ_I8` | `2` (RTX 50 series) | Qwen4, Flash-Next, Ornith and other models with delta-net layers and experts, and NemoChonk (Mistral 5 Nano): the mixers' large products of a prompt over int8 weights unpacked once a layer and chunk (a scale a 128 values, weights and activations), for chunks longer than a mixer sub-batch: prompts read 4 - 24% faster on an RTX 5090. Ornith-1.5-35B borrows ~35 MB more of the expert pool while a prompt runs. `1`: not Q8_0 weights; `0`, and every older card: as before |
| `STRATA_Q35_GDN_ROWS=0` | on (CUDA) | delta-net prompts of 32 rows and more: the recurrence 4 rows a step over split state rows (FP32, another summation order); `0`: the token path's kernel. `STRATA_Q35_PREP_F64=1`: its q / k norms summed in FP64 again (that one on AMD too) |
| `STRATA_GLM_KDA_ROWS=0` | on (CUDA) | GLM-5.3-Flash prompts, sub-batches of 32 rows and more: a KDA layer's recurrence 4 rows a step over split columns and key dims (FP32, another summation order; `kda_rows_parity`). RTX 5090: 3.15 -> 1.57 ms a layer's 2,048 rows. `0`: a row a step |
| `STRATA_Q4X_WCACHE=0` | on (CUDA) | qwen4exp prompts widen a layer's mixer and hyper-connection weights to FP16 once a layer, not once a sub-batch (~85 MB borrowed) |
| `STRATA_Q4X_HC_FP16=0` | on (CUDA) | qwen4exp prompts write the normed hyper-connection streams as FP16 only; `STRATA_Q4X_HC_SUB=<rows>` sets the rows a pass |
| `STRATA_Q4X_QSA_DECODE` | on (NVIDIA), off (HIP) | Qwen3.8-Flash-Next decode: the QSA layers' attention token by token and in the MTP verify windows reads its cells in place, a few query heads a block, instead of a cell copy and attn_decode (a window's columns in one launch, one selection call for them, its indexer keys in two launches). The same bits (`qsa_rows_parity`). RTX 5090, 2,051 cells a layer: a token 22 -> 18 us, a 4-column window 88 -> 24 us, 8 columns 177 -> 34 us; --bench decode (drafter on) 126.9 / 128.9 -> 131.0 / 131.3 tok/s (about +2.6%, inside the bench's drift). `STRATA_Q35_ROWS_HPW` (query heads a block: 1, 2, 3, 4 or 6; default 2 for one row, 4 up to 5, else 6) is for tuning. `0`: the old launches |
| `STRATA_GLM_WAIT_FETCH` | on (HIP), off (NVIDIA) | the MoE layer's wait for disk reads and its copies of RAM-tier experts in one launch instead of two (v1.3.42; the same work); `0`: two launches |
| `STRATA_HIP_PATH` | `55` (1 + 2 + 4 + 16 + 32) | HIP builds, `qwen4exp` decode (Qwen4-35B-A3B, Qwen3.8-Flash-Next): the AMD path's pieces, a bit mask (v1.3.254). Each keeps the bits of the launches it replaces (the same tokens). `1`: the hyper-connection's silu + up GEMV + mix in one launch (token path and verify windows); `2`: the delta-net core in one launch (`STRATA_Q4X_GDN_FUSE`'s default on HIP); `4`: the hyper-connection's combine + norm with 1024 threads a stream; `16`: with every expert in VRAM (no CPU lane), the shared expert's gate/up before the route and its SwiGLU in the route launch; `32`: the PLE table in RAM page-locked with `mlock`, not GPU-registered (`STRATA_Q4X_PLE_RAM`). AI PRO R9700, Qwen4-35B-A3B UD-Q4_K_XL, code without a drafter: `0` 84.2 -> `7` 94.2 tok/s, and bit 32 removed the multi-second stalls (8 rounds: median 84.2 [52.8-94.2] -> 93.6 [87.6-95.6]). `0`: the shared launches of v1.3.253. CUDA is unchanged |
| `STRATA_HIP_EXPERTS_LEGACY` | off | `1`: the original decode expert kernels instead of the RDNA ones (gfx1100, gfx1201 since v1.3.40: gate/up and down ~20% faster on an AI PRO R9700; gfx1151 all but the IQ3_XXS down). Bit-identical either way |
| `STRATA_HIP_GDN_SB` / `STRATA_HIP_GDN_CORE_SB` | on (HIP) | HIP builds (v1.3.262, #73 by sh-Tx2Lym): the delta-net recurrence's prompt scan / token-path core with a scheduling barrier every 16 products and the state column's addresses computed again for the store back - on gfx1201 the state spilled to scratch inside the loop (256 VGPRs + ~1.1 KB a lane); the same bits. `0` = as before. CUDA: not read |
| `STRATA_HIP_OWN_GEMM` | on | HIP builds: the prompt path's matrix products (FP16 / BF16 / F32 weights x tokens, F32 accumulation; every model's dense projections, the GLM MLA head products, the DeepSeek V4 / V4.1 indexer and Engram, Hy4, the dense FFN when MMQ is off) run on the engine's own kernels instead of hipBLAS / rocBLAS / hipBLASLt (issue #49: an access violation inside `hipblasGemmEx` -> `rocblas_gemm_ex` -> `hipblasLtMatmul` on TheRock ROCm 7.14.1). RDNA3 / RDNA3.5 (gfx11) and RDNA4 (gfx12, see `STRATA_HIP_GEMM_WMMA12`) use WMMA; other cards a plain FMA kernel. Only the summation order changes (KL against the library path within noise). The log says `hip gemm: HIP0 (gfx1151) on the own GEMM ...` at the first prompt. `0`: hipBLAS as before (and `STRATA_HIPBLASLT_TUNING` is read again). CUDA is unchanged |
| `STRATA_HIP_GEMM_WMMA12` | on | RDNA4 (gfx1200 / gfx1201: RX 9060 / 9070, AI PRO R9700): the own GEMM's 16-bit products on the WMMA kernel (#49, RX 9070 XT: `own_gemm_test --lib` 40 / 40, Ornith-1.5-122B 5K / 19K / 77K prompts 901 / 868 / 596 -> 1,612 / 1,471 / 830 tok/s against the plain kernel). `0`: the plain FMA kernel |
| `STRATA_HIP_EXPERTS` | auto | HIP builds: the kernels that multiply a prompt's routed experts (MoE models). `auto`: the first batched prompt (32+ tokens) times one layer's experts (resident ones, 32-128 rows each: 4 experts first, the full 32 only when MMQ took under 5 ms for those, so a slow MMQ is not run at full size) on MMQ, on the own int8 GEMM (WMMA, RDNA3; on RDNA4 the kernels that decode each expert once, `STRATA_PROMPT_OWN_ONCE=0` turns them off: there it is taken when faster than MMQ, and Qwen4 / Qwen3.8 MoE models are timed with 1,024 rows an expert and take it up to 1.25x MMQ's time (the engine gains more around the product; 1.6x where a short first prompt has fewer rows to time)) and on the FP16 path (each expert decoded to FP16 once, then the own FP16 GEMM), and keeps MMQ unless another is more than 1.5x faster and its output agrees with MMQ's (relative L2 under 0.02 for the own GEMM, under 0.1 for the FP16 path). A layer the chosen kernel does not cover takes the other one where it is trusted (`own`: the FP16 path; `fp16`: the own GEMM only where the check measured it), else MMQ. A layer with two gate/up types, EXL3 or NVFP4 experts is not timed (the next MoE layer is). The log says `glm prefill: HIP0 expert kernels (layer ..): MMQ .. ms, own GEMM .. ms, FP16 .. ms -> ...`. Issue #49: an RX 9060 XT on Windows (TheRock ROCm 7.14.1) ran MMQ ~390x slower than FP16 (a dense layer), and Qwen3.8-Flash-Next 16G64G read prompts at 9 tok/s. `mmq` / `own` / `fp16` fix the choice without the check (to tell the kernels apart); `STRATA_PROMPT_MMQ` or `STRATA_PROMPT_OWN_TYPES` set also skips it. `STRATA_HIP_EXPERTS_CHECK_SCALE` (a test hook) multiplies the timed MMQ cost. CUDA is unchanged |
| `STRATA_HIP_GEMM_PORTABLE` | off | `1`: the own GEMM's plain kernel on every card (a gfx11 card too) - the path gfx12 takes by default, for comparison |
| `STRATA_GLM_PROMOTE_RATIO` / `_MARGIN` | 4 / 16 (Qwen3.8: 2 / 8) | a RAM-tier expert replaces a resident one when its use count passes ratio x the resident's + margin (2 / 4: the old, churnier rule). Qwen3.8-Flash-Next swaps sooner and moves up to 16 experts a token boundary (`STRATA_GLM_PROMOTE`, else 8): its ~2 MB experts copy in ~0.3 ms (v1.3.86; RTX 5090, ISTA IQ3_S: VRAM hits 60-77% -> 68-89%, +12-15%) |
| `STRATA_GLM_BG_SPLIT` | 1 for Qwen3.8, else 0 | background promotions also while the CPU lane takes only part of the RAM-tier experts (0: only when it takes all of them, as before). Qwen3.8 whose VRAM pool holds half of the experts or more swaps at ratio 1 / margin 2 (RTX 5090, Swift 1.5 IQ2_XS 32 GB: VRAM hits 95.0 -> 96.2%, 176 -> 182 tok/s); a tighter pool keeps 2 / 8 |
| `STRATA_GLM_FETCH_COLS` / `STRATA_GLM_CPU_WAIT_COLS` | 1 for Qwen3.8, else 0 | the speculative verify window waits for the CPU lane and fetches its experts with one kernel for all columns instead of one per column (the same arithmetic) |
| `STRATA_GLM_GRAPH` / `STRATA_GLM_GRAPH_MOE` | 1 / 1 (HIP too since the token graphs; before: 0 on HIP) | `qwen4exp`'s verify window (Qwen3.8-Flash-Next, Qwen4) replays each delta-net layer from a CUDA / HIP graph (0: launched kernel by kernel; `_MOE=0`: the MoE dispatch outside the graph). The same tokens; launches a token 453 -> 254 (RTX 5090: no change in speed; DGX Spark, with PDL: 43.4 -> 47.1 tok/s; AI PRO R9700, Qwen4-35B-A3B with `STRATA_HIP_GRAPH`, code: MTP 101.5 -> 105.8, n-gram 99.3 -> 101.8 tok/s) |
| `STRATA_HIP_GRAPH` | on | HIP builds, `qwen4exp` decode (Qwen4-35B-A3B, Qwen3.8-Flash-Next): the token path's layers as HIP graphs - each run of launches with no position argument and no host read (everything but the attention layers' mixers and the PLE rows' read) is captured at its second token and replayed after; the same kernels with the same arguments, so the same tokens. Fewer launches and faster kernels on RDNA. AI PRO R9700, Qwen4-35B-A3B UD-Q4_K_XL, 3 interleaved rounds (with `STRATA_GLM_GRAPH` on), tok/s code / Japanese: no drafter 93.2 / 93.8 -> 99.9 / 100.5, n-gram 93.9 / 93.7 -> 99.7 / 99.8, MTP 101.1 / 92.0 -> 106.0 / 96.9, DFlash 2 109.4 / 95.7 -> 115.5 / 101.7; Qwen3.8-Flash-Next 16G64G (CPU lane on) 50.1 -> 53.2, with MTP 63.9 -> 74.8. `0`: the launches one by one. CUDA is unchanged |
| `STRATA_GLM_PDL` / `STRATA_GLM_PDL_PREFETCH` | on for an integrated GPU (sm_90+) and for Qwen3.8, Inkling 2 and NemoChonk on a discrete sm_120+ card (RTX 50, v1.3.132; Inkling 2 since v1.3.192, NemoChonk since v1.3.311); off for other discrete cards and models / 1 | programmatic dependent launch: a kernel starts while the one before finishes (DGX Spark, Qwen3.8 16G64G: 25.0 -> 30.7 tok/s without MTP, 43.4 -> 46.5 with it; RTX 5090, Qwen3.8 UD 3.1 4K + 512: 128.0 -> 137.8 without MTP, 178.6 -> 184.7 with it; Inkling 2 Mini UD-Q4_K_XL, short context, with its token graph: 150.2 -> 162.8; GLM-5.3 / V4 / V4.1 on an RTX 5090 measured no gain and keep it off). `_PREFETCH`: the GEMVs pull their weight rows into L2 early (0: not; 2: also without PDL) |
| `STRATA_GLM_UMA` / `STRATA_GLM_UMA_HEADROOM_GB` | 1 / 8 (CUDA) | an integrated GPU (DGX Spark) sizes its tiers from the unified memory, leaving `_HEADROOM_GB` free (0: the discrete-card policy, A/B) |
| `STRATA_GLM_UMA_SHARE` / `STRATA_GLM_UMA_OTHERS_GB` | 0 / 16 | an integrated GPU: when other processes hold more than `_OTHERS_GB` of the shared memory and the experts no longer fit because of it, the engine stops at load and names the biggest ones (a second engine left running ran a DGX Spark out of memory); `STRATA_GLM_UMA_SHARE=1` starts anyway. A model bigger than the machine with nothing else running is not stopped |
| `STRATA_GLM_UMA_DIRECT` | 0 | an integrated GPU reads RAM-tier experts in place instead of copying them into VRAM slots. Off by default: it stops promotions, so the hit rate stays low (DGX Spark, Qwen3.8 16G64G at 32 GB: copy 45.8, direct 34.9 tok/s) |
| `STRATA_GLM_DISK_BUFFERED` | 0 | (test) expert reads from the SSD through the page cache instead of O_DIRECT |
| `STRATA_GLM_BG_PACE_KB` | 1024; 512 for Qwen3.8 on CUDA | the tier moves' copies (the refill after a prompt, the swaps) go in pieces of up to this many KB a MoE layer, while the next layer's mixer runs, instead of all at the token boundary - there they held up the next token's host-mapped reads until they had landed (after an 8K prompt ~10 tokens at 35-39 ms). Qwen3.8 (~2 MB experts) on CUDA uses 512 from v1.3.132: a 1 MiB piece still held up the next layer's route writes (RTX 5090, UD-IQ3_XXS: 110 -> 118 tok/s); GLM-5.3 / V4 / V4.1 (7-8 MB experts) keep 1024 (512 was no faster there and undid the decayed counts' gain). `0`: at the boundary, as before |
| `STRATA_GLM_BG_DECAY` / `STRATA_GLM_BG_DECAY_N` / `STRATA_GLM_BG_DECAY_MARGIN` | 0.995 / 8 / 2 for Qwen3.8, GLM-5.3, DeepSeek V4 / V4.1 and Hy4 on CUDA (Qwen3.8 only on HIP); else 0 | the background tier moves (v1.3.132) rank experts by route counts that decay by this factor every token boundary (about 200 tokens of memory) instead of the halved integer counts: a RAM-tier expert replaces its layer's coldest resident when its count passes that one's by `_MARGIN`, at most `_N` swaps a boundary. It moves weights only - the answers are the same (deterministic md5 unchanged). RTX 5090, 4K + 512, iGPU off: Qwen3.8 UD 3.1 UD-IQ3_XXS 128.5 -> 136.1 tok/s (MTP 185.5 -> 196.6), DeepSeek V4 0731 UD-Q2_K_XL 53.7 -> 58.2, GLM-5.3 Maya-S-v2 IQ2_XXS 43.8 -> 46.0, V4.1 Compact JA256 47.3 -> 49.0; Hy4 (mix459 + 512, RAM tier 60 GB) own 32G96G 46.8 -> 50.8, Maya-XS IQ2_XXS 57.1 -> 59.9 (40 GB: 47.9 -> 52.7, 56.9 -> 59.6). `0`: the old counts with `STRATA_GLM_PROMOTE_RATIO` / `_MARGIN` |
| `STRATA_GLM_BG_LANE` | `512:128:1` for GLM-5.3 and DeepSeek V4 / V4.1 on CUDA; else off | `<KiB a lane expert>:<KiB off>[:<kinds>[:<max KiB>]]`: when the CPU lane takes a route's ne RAM-tier experts, its service thread lets ne x KiB - off of the queued tier copies (kinds 1 promotions, 2 demotions, 3 both) go at once on a second copy stream - they cross the link while the CPU computes, where it was idle (an nsys trace of V4 0731: ~215 us a layer, 96% idle), and end before the device reads the answer. It moves weights only (deterministic md5 and the exact-lane md5 with moves on unchanged). RTX 5090 + Gen4 x4, 4K + 512, iGPU off: V4 0731 UD-Q2_K_XL 58.3 -> 60.7 tok/s, GLM-5.3 Maya-S-v2 IQ2_XXS 46.8 -> 49.1, V4.1 Compact JA256 50.0 -> 52.2 (+4-8% over five sets of runs). Not for Qwen3.8 (its ~30 us lane experts leave no room: -7.5%). `0`: off |
| `STRATA_Q4X_GRAPH_PDL` | on for a discrete CUDA card; off on an integrated GPU and on HIP | Qwen3.8's verify-window layer graphs (`STRATA_GLM_GRAPH`) are captured with PDL's programmatic edges where PDL is on (a capture the driver refuses is taken again without them). RTX 5090 + MTP: same tokens, same speed (190.1 / 190.0 tok/s). `0`: captured without the edges, as before v1.3.132 |
| `STRATA_Q4X_GDN_MID` / `STRATA_Q4X_GDN_MID_PF` | 1 / 0 (CUDA sm_90+; never on HIP) | Qwen3.8 decode: a delta-net layer's alpha / beta, conv + SiLU and recurrence in one launch after the qkv / z GEMV - the same arithmetic in the same order, the same bits (`gdn_core_parity`). `_PF=1`: it also pulls `ssm_out`'s weights into L2 during the recurrence (off: UD 3.1 122.7 tok/s without, 120.5 with - it competes with the state's reads). `STRATA_Q4X_GDN_MID=0`: the separate launches |
| `STRATA_GLM_ZERO_COPY` | on | the token boundary without the copy engines (v1.3.21): the table edits, the embedding row (a pinned copy of `token_embd`, Q8_0 / Q5_K) and the token are read and written host-mapped by the kernels. `0`: the copies, as before |
| `STRATA_GLM_GAP_PROF` | off | `1`: a `glm gap prof` line after each answer - where the time between two tokens goes (host laps, the GPU's idle gap by timing events) |
| `STRATA_GLM_TAIL_SKIP` / `_W` | off | a route's experts past rank r (or below a probability share) that are not in VRAM are left out - faster on a slow CPU lane, changes the answers (KL ~0.01-0.02) |
| `STRATA_GLM_ROUTE_AFFINITY` | off | `<a>`: a VRAM-resident expert's routing score gets +a (its weight stays the router's), so a near-tie goes to the expert already on the GPU (after Maya #252; v1.3.36). Changes the answers. GLM-5.3-Flash Maya-S-v2 on an RTX 5090: `0.04` -> 14.1 ms a token against 15.4 (-9%), VRAM hits 56 -> 69%, nll 1.631 against 1.635 (KL 0.043 to the default's logits); `0.08` -13% but nll starts to rise (1.641-1.651). Not on hash-routed layers |
| `STRATA_GLM_ROUTE_AFFINITY_RAM` | off | `<a>`: the same for experts in the RAM tier, a VRAM one getting the larger of the two (with an SSD tier: avoids experts that only the SSD has; v1.3.37 measured). DeepSeek V4.1 with the tail skip, 8 held-out sequences: `0.08` -8-12% a token (SSD reads -22%) for KL 0.2406 -> 0.2438 and ppl 9.76 -> 9.81; `0.16` -12-20% for KL 0.2501 / ppl 9.89 |
| `STRATA_GLM_ROUTE_PROF` | off | `1`: the route kernel prints its SM cycles per phase every 43,000 routes (diagnostics; AMD: the verify windows' routes, once at exit) |
| `STRATA_GLM_TAIL_SKIP_DISK` | off | `1`: the tail skip leaves out only experts that are on the SSD alone (v1.3.29). With `STRATA_GLM_TAIL_SKIP=3` the DeepSeek V4.1 speed setting: 56.6 -> 34.2 ms a token, KL 0.229 -> 0.240; with `=4` (the 5th-6th) UD-IQ2_XXS on an AI PRO R9700 + lane went 48.5-53.4 -> 39.8 ms a token for KL +0.007 (`=3`: 38.6 ms, +0.020; 2026-10-27), the better trade there; changes nothing when every expert is in VRAM + RAM |
| `STRATA_GLM_RAM_FILL` | 2 with `STRATA_GLM_TAIL_SKIP_DISK=1`, else 0 | up to this many of the most routed experts that are on the SSD alone are read into the RAM tier in the background after each token (issue #8: the disk tail skip never computes the experts it leaves out, so they were never read and stayed on the SSD - 16-25 skips a token through a whole session). One is read over a colder RAM-tier expert when its route count beats that one's by `STRATA_GLM_RAM_FILL_MARGIN` (4). `0`: off. The engine log counts them (`glm fast tail skip ... RAM fill`) |
| `STRATA_GLM_DEFER` | off | expert deferral: the CPU lane's part of a layer's MoE is not waited for at the layer's end but written into the residual after the next layer's attention (with its own layer's weights) - the GPU never idles for the lane: single tokens 10.9 -> 9.5 ms, the 2-token verify window 14.4 -> 13.1, +12-15% tok/s on an RTX 5090 + Radeon 8060S; changes the answers more than the tail skip (KL 0.08 against the Q8_0 reference, 0.012 without; swe-bench L7 16 tasks x 3: 107.2 tok/s and resolved 13 of 16 against 100.9 and 14 with it off). With a layer split each part defers within its own layers (its last layer waits for its own part). AI PRO R9700 without the iGPU lane (v1.3.41, DeepSeek V4): 46.1-46.5 -> 53.0-53.2 tok/s one token at a time, KL 0.059 against the CUDA build's reference (0.0057 off; its top token 90% of the time, 97% off) |
| `STRATA_DS4_IDX`, `STRATA_DS4_ATTN` | 0 | `1`: the older FP32 kernels for the lightning indexer / the prompt attention instead of the tensor-core ones (A/B checks). DeepSeek V4.1's 32-head indexer is on tensor cores too since v1.3.149 (CUDA sm_80+: decode, verify windows and prompts; HIP gfx11 / gfx12: decode - its prompts were already WMMA); the scores change in their order of sums only (KL against the token path the same as the FP32 kernel's within run-to-run noise). RTX 5090 + 123 GB, iGPU off, V4.1 Compact JA256, medians vs v1.3.148: prompts 32K / 64K / 128K 1,488 / 2,127 / 2,564 -> 1,549 / 2,425 / 3,252 tok/s (+4% / +14% / +27%; the indexer's GPU time in a 128K prompt 11.3 -> 1.2 s), decode after them 63.6 / 63.8 / 61.3 -> 64.9 / 65.8 / 62.3 tok/s (+2.0% / +3.2% / +1.7%); a call at 128K rows 123 -> 23 us. `1` gives the old outputs bit for bit |
| `STRATA_DS4_PATTN` | 0 | `1`: the prompt attention on tensor cores with 16 heads a block (attend_batch_mma_kernel) instead of 32 (v1.3.151, CUDA sm_80+ when the device takes 90 KB of shared memory a block: a key tile gathered once for 32 heads by cp.async while the tile before it is computed, the softmax in registers). The outputs are the same bits. RTX 5090, a call of 2,048 tokens x 640 keys 3.38 -> 2.27 ms; V4.1 JA256 prompts 32K / 64K / 128K +4.3% / +2.2% / +2.7%, V4 0731 128K +4.2% (A/B checks) |
| `STRATA_DSA_TOPK_MB` | 1 | DeepSeek V4 / V4.1 decode and verify windows: the indexer's top-k choice (and V4.1's candidate blocks) over several GPU blocks once there are 12,288 rows or more to choose from (any size when the choice is over 1,024 wide) - the same rows in the same order, the answers unchanged. RTX 5090: 32K rows 20.6 -> 11.2 us, 128K 49.5 -> 11.3; V4.1's 2,048 candidate blocks 95-137 -> 13-34 us; Radeon 8060S: 32K 25.2 -> 10.6 us. In the engine (RTX 5090, 128K prompt): V4 0731 0.49 -> 0.32 ms of selection a token (decode within noise, 70.8 / 70.6 tok/s), V4.1 JA256 0.48 -> 0.14 ms (60.5 -> 61.8 tok/s; 64K 63.3 -> 64.4). `0`: one block always; `N` > 1: from N rows on. `STRATA_DSA_TOPK_MB_SLICE` (rows a block, 1024) is for tuning |
| `STRATA_Q35_ATTN` | 0 | `1`: Ornith (qwen35moe) decode / verify-window attention on the older kernels (v1.3.64). 0: the split kernel (v1.3.65) - 8 keys summed in one shuffle tree, a softmax a 32-key tile, K / V through shared memory: 115K positions 1.09 -> 0.57 ms a layer a token, a 3-row window 3.29 -> 1.39. `STRATA_Q35_ATTN_PW` (query-head pairs a warp, 2) and `STRATA_Q35_ATTN_CHUNK` / `_CHUNK_MIN` (keys a block; default ~1/128 of the context, at least 64) are for tuning |
| `STRATA_PREFILL_Q8D` | 1 | NVIDIA, Qwen4-35B-A3B and the qwen35 family: the prompt's products with Q8_0 matrices (the mixers' projections, the hyper-connections' down / up) as int8 on the tensor cores, with FP32 block scales. `0`: dequantized to FP16 and multiplied by cuBLAS |
| `STRATA_PREFILL_Q8D_REQ` | 1 | with `STRATA_PREFILL_Q8D`, `qwen4exp` prompts longer than a sub-batch: the mixers' Q4 - Q6 / IQ4 matrices too, decoded and rounded to int8 with a scale for every 32 values, once a layer. `0`: FP16 and cuBLAS |
| `STRATA_PREFILL_ROUTER_F32` | 0 | `1`: the Qwen4 prompt's router on the older FP32 kernel. 0: an FP16 product with FP32 sums |
| `STRATA_HIP_ROUTE_WAVE=0` | on (AMD) | Prompts on AMD: the choice of each row's experts with one wave a row (an R9700, 30K rows of 256 experts: 5.2 -> 0.19 ms a layer). `0`: the kernel of eight waves a row. The same experts and weights either way |
| `STRATA_PREFILL_XQ_ONCE` | 1 | NVIDIA, the qwen35 family: the experts' input quantized once a layer and read by row number. `0`: a copy of the rows for every set of experts (the same values, slower; also turns `STRATA_PREFILL_WIDE` off) |
| `STRATA_PREFILL_WIDE` | 1 | NVIDIA, the qwen35 family, when no expert runs on the CPU: the experts' outputs kept as FP16 rows in a window four times as long, so a chunk is added up in fewer passes. `0`: FP32 rows |
| `STRATA_Q35_PATTN` | 0 (AMD: 2) | `2`: the matrix-instruction kernel for groups of under 16 query heads a KV head too (MiniCPM-o 5.5 on a Radeon AI PRO R9700: a 31K prompt 21.4 -> 7.8 s). `1`: Ornith (qwen35moe) prompts' attention on the older FP32 kernel (v1.3.66). 0: tensor cores (rocWMMA / CUDA WMMA, FP16 operands, FP32 sums; v1.3.67) - a 1,024-token sub-batch at 114K positions 918 -> 156 ms a layer; a 115K prompt 685 -> 154 s; KL 0.0054 against the FP32 kernel after a 24K context (two FP32 runs: 0.0064) |
| `STRATA_PROMPT_FA_OLD` | 0 | `1`: prompts' attention on the older kernels again - Laguna's CUDA-core kernel, the qwen35 family's (Ornith-35B / 122B, Qwen3.5-122B, Qwen3.8-27B) WMMA / FP32 ones (the results of before exactly). 0: one tensor-core kernel for all of them (CUDA sm_80+, FP16 cache; HIP and a q4_0 / q8_0 KV cache keep the older kernels): mma.sync with the online softmax in registers, one pass over the keys (the WMMA kernel took two), a window layer's ring read in place. FP16 q and P, F32 sums - another summation order: KL against llama.cpp after a 32K context, Laguna 0.0246 -> 0.0248; against the token path Ornith-35B 0.0105 -> 0.0088, Qwen3.8-27B 0.0039 -> 0.0030, Ornith-122B 0.0040 -> 0.0044. RTX 5090 + 123 GB, no iGPU, prompt 60K / 125K tok/s: Laguna-S-2.1 UD-IQ4_XS 530 / 259 -> 4,108 / 3,403, Ornith-1.5-35B-A3B Q4_K_M 1,907 / 911 -> 8,281 / 6,043, Qwen3.8-27B UD-Q4_K_XL 1,893 / 1,262 -> 2,667 / 2,131, Ornith-1.5-122B 24G64G 2,198 / 1,492 -> 2,927 / 2,356; decode the same (where the text is the same) |
| `STRATA_AMD_PATTN` | 1 | AMD: a prompt's attention of Gemma 4, Muse-Glimmer / Laguna, NemoChonk, Cascade 3, Inkling 2 Mini and the dense qwen35 models (Qwen3.8-27B) on one kernel of the GPU's matrix instructions (rocWMMA: FP16 products, F32 sums, one pass over the keys; FP16 and int8 KV caches). Radeon AI PRO R9700: Gemma 4 26B-A4B 30K tokens 103.5 -> 6.4 s, Inkling 2 Mini 37K 43.9 -> 17.2 s, Muse-Glimmer 32K 53.5 -> 26.4 s. `0`: the kernels before it |
| `STRATA_PROMPT_MMQ` | 0 | `1`: the prompt's experts on llama.cpp's MMQ kernels for every weight type (the results of v1.3.160 exactly). 0: on an RTX 5090-class GPU (sm_120) the expert products of IQ2_XXS, IQ2_XS, IQ3_XXS, IQ2_S, IQ1_S, IQ4_NL, Q2_0, IQ4_XS, Q4_K, Q5_K and Q6_K run on Abyss's own int8 tensor-core kernel (mma.sync, the SwiGLU in the gate/up write-back, the same activation rounding as MMQ) - another summation order: KL against the token path GLM-5.3-Flash 0.0200 -> 0.0205, V4 0731 0.0053 -> 0.0055, V4.1 0.0082 -> 0.0071, Qwen3.8 0.0237 -> 0.0243 (run-to-run spread 0.001); prompts GLM / V4 +0.1-1.8% at 4K-128K, V4.1 up to +10% at 32K. Dense qwen35 layers (the FFN and the projections beside it) take it for the same types except Q6_K, and for Q4_0 (Qwen3.8-27B UD-IQ2_XXS / UD-IQ3_XXS +2-8%, UD-Q4_K_XL +0.9-2.5%, L-Q4_0 +6-12%; Ornith-35B +0.6-3.2%, Ornith-122B the same speed; a dense Q6_K matrix is slower than MMQ's and stays there). Other GPUs, other weight types (MXFP4, NVFP4, IQ3_S, Q3_K, Q2_K, Q4_1, Q5_0, Q8_0) and HIP keep MMQ. |
| `STRATA_PROMPT_OWN_TYPES` | unset | Which weight types the own prompt kernel takes instead of the default list above: `all` (every type it reads - all that MMQ reads and IQ1_M; slower than MMQ for some: Q8_0, a dense layer's Q6_K, MXFP4, NVFP4; not measured in a model: IQ3_S, Q3_K, Q2_K, Q4_1, Q5_0), or GGUF type ids separated by commas (e.g. `16,18`). Also turns it on on GPUs other than sm_120 and on HIP (gfx11 / gfx12 WMMA; slower than MMQ there for now). `STRATA_PROMPT_MMQ=1` wins over it. |
| `STRATA_Q35D_MMQ` | on | Qwen3.8-27B (dense qwen35) prompts: the dense FFN's products through MMQ on the quantized weights (FFN 1,187 -> 563 ms for a 4K prompt). `0`: dequantize to FP16 + cuBLAS. On HIP, unset, the first prompt times one layer's gate product both ways and drops MMQ when it is more than 1.5x slower, or when FP16, the closer one, is no slower (an R9700: Muse-Glimmer Q4_K_XL KL 0.0029 -> 0.0003) (a line `the dense FFN's MMQ is slow on this GPU / driver` in the log; #49: an RX 9060 XT on Windows read SenseNova-Loop-9B prompts at 3 tok/s through MMQ, a Radeon 8060S keeps MMQ at 575 tok/s vs 141 on FP16); `1` keeps MMQ without the check. `STRATA_Q35D_MMQ_CHECK_SCALE` (a test hook) multiplies the timed MMQ cost. `STRATA_Q35D_MMQ_ROWS` (tokens a pass, 2048: ~330 MB) is for tuning |
| `STRATA_Q35D_SPLIT` | on | Qwen3.8-27B on a GPU under ~24 GB (v1.3.140): every layer keeps its first FFN rows in VRAM and the GPU and the CPU compute their rows in parallel. `0`: whole layers on the CPU instead (an A/B: 16 GB without the drafter 22.2 against 42.2 tok/s) |
| `STRATA_GLM_PREFILL_PROF` | off | `1`: after every prompt a `glm prefill: N tokens so far, GPU stages X ms a token ... | host waits on disk .., plan .. ms a token` line goes to the log (stage timings of the prompt path); `--bench` puts it in its report (#43) |
| `STRATA_GLM_Q35_PROJ_MMQ` | off | `1`: qwen35moe (Ornith, Qwen3.5-122B, Ornith-35B, Laguna) prompts' mixer projections (GDN qkv / z / ssm_out, attention q / k / v / out) go through MMQ on the quantized weights instead of dequantize + hipBLAS / cuBLAS (18 MB buffer; on an RTX 5090 0.076 -> 0.057 ms a token). Another summation order: the output differs from the default from a few tokens on, so it is not on by default |
| `STRATA_GLM_MMQ_GLU` | on | the prompt path's expert gate/up product writes the SwiGLU itself (NVIDIA Turing and newer); `0`: the separate SwiGLU kernel, bit-identical to older builds |
| `STRATA_GLM_CPU_MT` | on | CPU experts shared by several tokens (prompts, verify windows) decode each weight row once for all of them, bit-identical to ggml's dot (IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS with the grid looked up in registers where `STRATA_GLM_CPU_1T` says, v1.3.41); `0` off |
| `STRATA_GLM_CPU_1T` | on | cheaper one-token rows on the CPU lane, bit-identical to ggml's dot: on an AVX-512 CPU with VNNI and VBMI (Zen 4 / Ice Lake and later) IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS with the grid looked up in registers (v1.3.41; a Ryzen AI Max+ 395's 16 threads, a DeepSeek V4 expert 109 -> 90 us, decode without the iGPU lane +3-9%; `STRATA_NO_IQ512_VBMI=1` only these off), else IQ3_S / IQ3_XXS in AVX2; `0` off |
| `STRATA_CPU_GGML` | off (on where the own dots have no SIMD build - aarch64 - and the build has ggml) | `1`: the CPU experts use ggml-cpu's dot products and activation quantizers again, as before the own ones (no-ggml work, branch no-ggml); only in a build with `STRATA_GGML=ON`.  `0`: the own ones on aarch64 too.  The own ones give the same bits (own_dot_test checks every type against ggml-cpu) |
| `STRATA_GGML_BUILD` | unset (Linux x86-64: no ggml libraries; Windows, aarch64, HIP: with them) | build time, read by `./abyss.sh build` / setup: `off` builds the engine with `-DSTRATA_GGML=OFF` (own CPU dot products and GGUF type table, no ggml libraries; beta on Windows, aarch64 and HIP - reports welcome), `on` keeps the ggml libraries. The GPU prompt path's MMQ kernels still come from llama.cpp's source |
| `STRATA_GLM_VRAM_EVICT` | `lru` for GLM-5.x and DeepSeek V4 / V4.1 (v1.3.311) and Xing4.1 (v1.3.317) on NVIDIA, else `counts` | which expert the VRAM tier gives up when it needs a slot: `lru` the least recently used, `counts` the least used by the aged route counts. RTX 5090, v1.3.310, `lru` alone, ms a token: DeepSeek V4.1 1214 UD-IQ1_M with DSpark 19.5 -> 16.5 (VRAM hits 72 -> 79%), V4 0731 UD-Q2_K_XL 19.7 -> 17.6, GLM-5.3 32G96G 22.9 -> 20.8; Qwen3.8-Flash-Next, NemoChonk and Hy4.1 the same either way |
| `STRATA_GLM_DISK_READERS` | off | prompts read SSD-held experts with this many threads (try it on a DRAM-less NVMe; DeepSeek V4.1: `8`, a 1K-token prompt 33 -> 27 s) |
| `STRATA_GLM_DISK_PAR` | off | `1`: while answering, the experts a token misses are read from the SSD by a pool of their own with one thread for every chunk of an expert (3 parts x `STRATA_GLM_READ_CHUNKS` (8) = 24, the calling thread included), so an expert's chunks are all in flight at once instead of 9 threads taking them in about three rounds; `<n>` (2-64): that many threads. Only the order of the reads changes - the answers are the same. The threads wait inside the reads; between misses they spin `STRATA_GLM_DISK_PAR_SPIN_US` (50) µs and then sleep. With `STRATA_GLM_TIMING=1` the engine prints its disk reads (the rate while waiting, and the mean / p50 / p90 / p99 of the waits for one expert) either way, for an A/B. Not measured yet (fio on a 6.7 GB/s NVMe: 9 x 424 KB reads at once 4.64 GB/s, 24 at once 5.10 GB/s) |
| `STRATA_GLM_MIRROR` | off | `<folder>[:<folder>...]`: copies of the model's shards (same names) on another SSD; every expert read goes to whichever drive will finish first, for the reads while answering and the start-up fill. DeepSeek V4.1 UD-IQ2_XXS on an AI PRO R9700, drive 2 on USB4: SSD waits −20%, 32 GB + 64 GB +21% (v1.3.77, [SSD2](SSD2.md)). Linux |
| `STRATA_GLM_DISK_LANE` | off | `1`: an expert read from the SSD into RAM is computed there by the CPU / iGPU lane instead of being copied to VRAM (v1.3.29; -5% on V4.1 with Q2_K/Q3_K experts, nothing with the smaller Q2 ones) |
| `STRATA_DS41_ENGRAM_CACHE_MB` / `_THREADS` | 256 / 15 | DeepSeek V4.1: the Engram raw-row cache and the row readers (v1.3.29) |
| `STRATA_DS41_ENGRAM_ASYNC` | on | DeepSeek V4.1: a token's 48 Engram rows are read by a background thread while layer 0 runs, layers 1 / 14 wait for them on the GPU (v1.3.36; -0.5 ms a token, same logits); `0`: read before the token |
| `STRATA_DS41_ENGRAM_WINDOW_ASYNC` | on | DeepSeek V4.1: a verify window's Engram rows are read in the background the same way, each table's first layer waits for its rows on the GPU (v1.3.117; the window's Engram wait 0.39 -> 0 ms on an RTX 5090, same tokens); `0`: read before the window |
| `STRATA_DS41_ENGRAM_PREFETCH` | 8 | DeepSeek V4.1: threads reading a prompt chunk's Engram rows into the row cache right after its hash (v1.3.36; a 1K-token prompt's Engram 1.7-1.9 -> 0.6 s, the prompt -6-7%); `0` off |
| `STRATA_DS41_ENGRAM_STORE`, `STRATA_DS41_ENGRAM_STORE_THREADS` | 1, 64 | DeepSeek V4.1: a prompt chunk's Engram rows read into a per-chunk row store by their own threads (64) in the order the two Engram layers take them, as soon as the chunk's row numbers are known, then the next chunk's behind it (v1.3.151; the layers used to read most rows a 256-token block at a time while the GPU waited - 11.4 s of a 128K prompt). The rows and outputs are the same. RAM: the raw rows of two chunks (~0.45 GB at 32K-token chunks). RTX 5090 + 123 GB, iGPU off, V4.1 JA256, with STRATA_DS4_PATTN's kernel, medians vs v1.3.150: prompts 32K / 64K / 128K 1,508 / 2,296 / 3,304 -> 2,590 / 3,535 / 4,265 tok/s (+72% / +54% / +29%), decode unchanged. `STRATA_DS41_ENGRAM_STORE=0`: the row-cache prefetch (STRATA_DS41_ENGRAM_PREFETCH) and block reads as before |
| `STRATA_DS41_ENGRAM_AHEAD` | on | DeepSeek V4.1: the prefetch threads also read the next prompt chunk's Engram rows after the current chunk's (JA256 4K: the second chunk's layer 1 425 -> 74 ms; same output; v1.3.144); `0`: each chunk's own rows only |
| `STRATA_DS41_ENGRAM_KEEPAWAKE` | 1000 | DeepSeek V4.1, Linux: while decode tokens come, one thread reads a 4 KiB block of the first Engram table (O_DIRECT) every this many us, so the SSD does not drop into a slower state in the ~15 ms between two tokens' row reads (an NVMe drive idle for 20 ms answered a 4 KiB read 3-4x slower: p50 140 -> 440 us). Stops 200 ms after the last token. RTX 5090 + Lexar NM790, V4.1 JA256, p4k + 512 tokens: the wait for the first table's rows 836-1,038 -> 616-807 us a token (mean), decode median 64.0 -> 65.4 tok/s (+2%). The rows and outputs are the same; costs ~4 MB/s of reads while generating. `0`: off |
| `STRATA_DS41_ENGRAM_DIRECT` | off | DeepSeek V4.1, Linux: the Engram rows read with O_DIRECT (the 4 KB blocks around a row into an aligned per-thread buffer), so the 100+ GB tables do not go through the page cache and push out the dense tier's mapped rows. A refused O_DIRECT open or a failed read falls back to the buffered pread; the first failed or short read prints `deepseek41: Engram table <k>: an O_DIRECT read at byte <n> failed (<errno or short count>) - falling back to the buffered read` once a process, and the `deepseek41 Engram` stats line (`STRATA_GLM_TIMING=1`, at exit) counts them (`O_DIRECT, <n> reads fell back to buffered`), so "on but no faster" can be told from "on and falling back". RX 9070 XT 16 GB, 62 GB RAM, 1214 UD-IQ2_XXS, DENSE_TIER 1: a 200K prompt 1,389 -> 1,694 tok/s, the same answers (#80, #82) |
| `STRATA_HY4_ENGRAM_DIRECT` | off | Hy4, Linux: the Engram table's rows (96 bytes at random from a ~63 GB table) read with O_DIRECT, the same reader as `STRATA_DS41_ENGRAM_DIRECT` (the page cache keeps the pages the dense tier reads). A refused O_DIRECT open or a failed / short read falls back to the buffered pread, the first one logged once (`hy4: Engram table 0: an O_DIRECT read ... - falling back to the buffered read`) and all counted in the `hy4 engram reads` line (`STRATA_GLM_TIMING=1`, at exit). The output is the same either way (#82 follow-up) |
| `STRATA_DS4_SPEC` | 1 (on) | speculative decoding from the prompt and the answer: draft tokens a step (1-3; 1 is the fastest measured); `0` off |
| `STRATA_DS4_SPEC_GATE` | on | drop a draft while the request's acceptance does not pay for the verify window; `0`: always draft |
| `STRATA_DS4_SPEC_ADAPT` | on for DeepSeek V4 0731, V4.1 1017, llm-jp-4.2-8b and, on NVIDIA from v1.3.310, Muse-Glimmer and Qwen3.8-Flash-Next without a drafter (and GLM-5.3-Flash when `STRATA_GLM_WINDOW` is on), off for the other models | without a drafter: up to 5 n-gram drafts a window, each position used while its share right holds, the width by `STRATA_DS4_SPEC_COST` (v1.3.145; the DSpark decode's repeats alone) instead of one draft a window and the gate. V4 0731: edit / swe-bench text +20.9 / +11.9%, prose +0.5 / -1.7%; V4.1 JA256 with its pipelined window (v1.3.146): edit / swe-bench text +28.8 / +19.8%, prose +1.0 / -0.7%. `0` / `1` force it |
| `STRATA_DS4_SPEC_GATE_FRESH` | on with `STRATA_DS4_SPEC_ADAPT` (V4 0731, V4.1 1017), off otherwise | the gate's and the cost table's times leave out an answer's first 16 steps (right after a prompt the pool takes back the experts the prompt borrowed and a token runs slower: V4.1 JA256 21.3 against 17.3 ms, which made windows look cheap), and every 32nd step of a run of windows goes alone to re-time the single token (v1.3.145); `0`: every step counts |
| `STRATA_DS4_SPEC_MIN` | 3 | the tokens a draft's lookup matches (2-4) |
| `STRATA_DS4_SPEC_COST` | on for the repeats-only decode (`STRATA_DS4_SPEC_ADAPT`), off with a drafter (v1.3.145) | the window's size from what each width costs here and how often drafts are kept, instead of fixed rules (v1.3.117: the tables live as long as the process, a width's cost is the median of its last 16 steps, the single token is re-timed now and then); `0` / `1` force it |
| `STRATA_DS4_SPEC_COST_MARGIN` | 1.10 (DeepSeek V4 0731: 1.02) | with `STRATA_DS4_SPEC_COST`: a window runs only when its tokens a millisecond beat the single token's by this factor (v1.3.145). A window's columns route experts the single token would not, so the steps after it find fewer in VRAM (GLM-5.3-Flash on a swe-bench prompt: VRAM hits 56.7 -> 45.6%); at 1.02 windows that only broke even on their own time made GLM-5.3-Flash and V4.1 JA256 4-5% slower there. 1.0-2.0 |
| `STRATA_DS4_NGRAM_LONG` | off | `1`: the n-gram drafter proposes from the longest earlier match and drafts more tokens the longer it is (n-gram-only decode; v1.3.117). Qwen3.8 copy task +8%, DeepSeek V4 0731 -12% (more windows): off by default |
| `STRATA_GLM_SAMPLE_COLS` | on | with temperature > 0, a verify window's columns are drawn in one launch and one wait instead of a copy, a launch and a wait a column (v1.3.117; same tokens - `STRATA_GLM_SAMPLE_COLS_CHECK=1` draws each column the old way too and counts differences); `0`: a column at a time |
| `STRATA_GLM_WINDOW` | `2` on an NVIDIA card with a VRAM budget of 24 GB or more (`STRATA_GLM_VRAM_GB` when set, else the card's memory; v1.3.167), `1` with unified memory (DGX Spark), off below 24 GB and on AMD | GLM-5.3-Flash on one GPU: speculative decode with verify windows, the same tokens as without (v1.3.118). `2`: the window without the NextN block (not loaded) for the n-gram drafts of `STRATA_DS4_SPEC_ADAPT`, pipelined (`STRATA_GLM_WINDOW_PIPE`). RTX 5090 + RAM tier, Maya-S-v2 IQ2_XXS, against `0` (edit task / swe-bench text / prose p4k / prose rail): 32 GB +28.5 / +11.9 / -0.2 / -2.2% (rail inside the runs' spread), 24 GB (`STRATA_GLM_VRAM_GB=24`) +15.7 / +3.8 / +0.7 / +0.5%; at 16 GB swe-bench text -5.3% (the window's buffers take expert slots), so off there. `1`: the model's own NextN block drafts up to `STRATA_Q35_MTP_K` (3) tokens and one window checks them - DGX Spark: 21.4 -> 24.3 tok/s with the 94 GB S1 build, 19.8 -> 22.9 with unsloth UD-IQ2_XXS; on a discrete card + RAM tier break-even or slower. `0`: off (the default on discrete cards before v1.3.167). Checks (stderr counts, all must be 0): `STRATA_GLM_WINDOW_CHECK=1/2`, `STRATA_GLM_REWIND_CHECK=1`, `STRATA_GLM_MVN_CHECK=1`. From v1.3.228 the setup writes `2` from 12 GB on a CUDA PC with 80 GB of RAM or more (S1, RTX 5090 capped, RAM tier 62, 3 x 512 tokens: 16 GB edit 21.2 -> 22.6 tok/s, prose 28.5 -> 28.9, swe-bench text 23.8 -> 23.6, a short append's first token 483 -> 392 ms; 12 GB edit 18.6 -> 19.0, the append 528 -> 453 ms; the same md5 under `STRATA_DETERMINISTIC=1`). On a 64 GB PC it stays on from 24 GB: off there was slower (24 GB, RAM tier 46: edit 16.5 -> 15.0) |
| `STRATA_GLM_WINDOW_PIPE` | `1` | GLM-5.3-Flash's verify window (`STRATA_GLM_WINDOW`) pipelined, as V4.1's (v1.3.146): the columns in two groups on their own streams, so the GPU runs one group's attention while the CPU lane computes the other group's RAM-tier experts. The same tokens as the batched window. `0`: the batched window on one stream (the opt-in `STRATA_GLM_WINDOW=2` of v1.3.145 - v1.3.166: edit +9.3%, swe-bench text -1.8 to -2.8% on the RTX 5090) |
| `STRATA_GLM_DENSE_Q8` | on | GLM-5.3-Flash: the GGUF's Q8_0 dense tensors (attention k_b / v_b, the indexer's, the KDA f/g/beta projections, the hc weights) are read as Q8_0 instead of a BF16 copy - 0.37 GB less read a token, KL 0.2708 -> 0.2667 (v1.3.118; DGX Spark +2%); `0`: the BF16 copy as before |
| `STRATA_GLM_KDA_SPLIT` | off | `1`: the KDA recurrence of one token in 4 column blocks a head (the same tokens; no gain measured on GB10 or the RTX 5090) |
| `STRATA_GLM_COLS_ORDER` | on (CUDA) | a verify window's column-batched expert launches (GLM-5.3-Flash, DeepSeek V4 / V4.1, the DSpark drafter) put the column first in the grid, so an expert two columns share is read from memory once and from L2 the second time (v1.3.119; the same blocks in another order, the same tokens). DGX Spark: GLM S1 and DeepSeek V4 0731 + DSpark both faster (see the changelog). `0`: the old launch order. The AMD build keeps its order |
| `STRATA_GLM_MLA_COLS` | on | GLM-5.3-Flash verify window: the absorbed attention k_b / v_b GEMVs of all columns in one launch each, each weight read once (v1.3.119; every column's sums as before, the same tokens). `0`: a column at a time |
| `STRATA_GLM_KDA_OOP` | on | GLM-5.3-Flash verify window: column 0 writes its KDA state straight into the rewind copy and the next column reads it from there, and a rewind replays from it the same way - no 2 x 146 MB of state copies a window (v1.3.119; the same sums). `0`: the copies |
| `STRATA_GLM_ROUTE_COLS` | on (Qwen3.8) | a verify window's routes, one per column, in one launch (v1.3.119: the same plans in the same order; a launch a column was 48 x T launches a window, ~13 us each on a DGX Spark). `1` on other models too, `0`: a launch a column |
| `STRATA_GLM_ROUTE_QUIET` | on (Inkling, Qwen4-35B-A3B / Qwen3.8-Flash-Next) | with `STRATA_GLM_ROUTE_COLS`: when no column changes the shared expert state (every chosen expert in VRAM, no CPU lane, no helper), every column of the launch routes at once instead of one after another - the same plans and requests, any other launch takes the turns as before (Inkling `--parallel` 8 streams: the route 38.7 -> 18.4 us a layer). `1`: other models too, `0`: off |
| `STRATA_GLM_ROUTE_QUIET_MIN` | 4 (2 on `qwen4exp`) | the fewest columns a launch for `STRATA_GLM_ROUTE_QUIET` (at 2 it cost Inkling more than it saved; `qwen4exp` with `STRATA_GLM_ROUTE_PLAN_EARLY` gains from 2) |
| `STRATA_GLM_ROUTE_PLAN_EARLY` | on (`qwen4exp`), off (others) | the route kernel computes a route's weights (the k probabilities, their sum in double, 1 / sum) right after its top-k by one lane, outside a verify launch's column turn, reads the spare slots only when an expert needs one, and pulls the layer's table rows and bias into L2 before the PDL wait. The same plans, weights and requests. RTX 5090, Qwen4-35B-A3B UD-Q4_K_XL, with `STRATA_GLM_ROUTE_QUIET` on (3-round median, code): n-gram 251.4 -> 255.3, MTP 319.9 -> 328.7, DFlash 2 407.9 -> 447.9 tok/s; ja: n-gram 243.4 -> 247.4, MTP 267.2 -> 274.2, DFlash 2 257.5 -> 261.5. `0` / `1` force it off / on |
| `STRATA_GLM_ARGMAX_COLS` | on | `qwen4exp` verify windows and drafter picks: the columns' argmax (and the drafter's top probability) in one multi-block launch instead of one single-block launch a column, the same tie rule. `0`: a launch a column |
| `STRATA_GLM_MVN_PDL` | on | the verify window's dense GEMVs (`mvn`) start with programmatic dependent launch and pull their weight rows into L2 before they wait for the launch before them, as the token path's GEMVs do (v1.3.119, CUDA; the same sums). `0`: launched as before |
| `STRATA_GLM_MVN_Q8S` | 3 | a verify window's Q8_0 matrices whose rows wait on memory, not on bandwidth (CUDA, sm_90 and newer): the weights go into registers before the launch waits, the columns' activations into shared memory once; the same bits. A mask: 1 the delta net's output (4096 in), 2 the hyper-connections' down rows (8192 in). `0`: off |
| `STRATA_Q35_GDN_WIN` | on | a verify window's delta-net recurrence walks the state once a row instead of twice (CUDA; the same bits). `0`: twice |
| `STRATA_GLM_SHG_EARLY` | on | the shared expert's gate row runs in the router's launch in a verify window, as in the token path (the same bits). `0`: its own launch |
| `STRATA_Q4X_MTP_GEMM` | on (HIP, the block of a GGUF), off (CUDA; HIP: a directory of Flash-Next's runtime files) | `qwen4exp` with the MTP drafter: a prompt's rows of the draft layer's K/V cache are computed a mixer sub-batch at a time with the prompt path's matrix products. `0`: 64 rows a call through the decode's GEMVs, as before. Only drafts read these rows (they differ by ~1% between the two; the answers are the target's). AI PRO R9700, Qwen4-35B-A3B: a 64K prompt 11.39 -> 10.14 s, 4K 1.02 -> 0.93 s, the same tokens and drafts kept. Not measured yet where it is off: `1` turns it on |
| `STRATA_Q4X_SNAP_COPY` | off | `1`: the delta-net states a verify window may rewind to are copied ahead of it, as before; by default the launches that read them save them |
| `STRATA_Q35_MTP_Q4` | off | `1` (experiment): Qwen3.8's MTP drafter reads 4-bit copies of its Q8_0 projections (IQ4_NL) and its head (Q4_K), made at load. The draft step is faster, fewer drafts are kept (DGX Spark: 87.6% -> ~80% accepted); the verify window decides every token, so the answer is the model's, but the tokens can differ from a run without it (v1.3.119) |
| `STRATA_DETERMINISTIC` | off | `1` (a test mode, slower): the choices that follow wall-clock timing are switched off - the prompt's CPU / iGPU share, the decode CPU / iGPU lane, the background tier moves and read-ahead, the n-gram gate, the pack's `expert_usage.txt`, and (v1.3.261, #56) the drafters' timed gates and picks (`STRATA_DS4_SPEC_COST`, `STRATA_INK_DSPARK_GATE`, `STRATA_Q35_DFLASH_CUT` off; `STRATA_Q35_DFLASH_PICK=2`; on HIP `STRATA_HIP_OWN_GEMM=1`: hipBLASLt picks its kernel per process; the repeats' window widths, and on HIP the prompt kernels that are otherwise picked by a timing at the first prompt - `STRATA_HIP_EXPERTS=auto` and the dense FFN's MMQ check - follow a fixed order) - and runs the prompt path's expert sums in one order whatever the pool holds (`STRATA_MMQ_WHOLE_K=1`, `STRATA_GLM_PREFILL_WINDOW=0`), so two runs of the same request give the same tokens (for A/B checks of a change that must not change them). A switch already set in the environment is kept. **A test switch, not a runtime setting:** it freezes the expert tiers where they start, so every expert outside them is fetched again for every token. On a PCIe-bound card that is a large loss - an RTX 4090 + 96 GB on Qwen3.8 UD-Q4_K_XL went from 54.1 to 14.6 tok/s (3.7x slower), RAM fetches ~20 -> 214 a token (#39). For the same answers run to run in normal use, Qwen3.8 has the exact lane combine (`STRATA_GLM_LANE_XC`, on by default since v1.3.127/v1.3.128) at no speed cost |
| `STRATA_DS4_SPEC_PIPE` | auto (HIP), 1 (NVIDIA) | the verify window (DeepSeek V4, and V4.1 from v1.3.146 - batched only before: RTX 5090, V4.1 JA256 edit task 55.8 batched against 73.8 tok/s pipelined): `1` pipelined (v1.3.43: the columns in two groups on the two hardware queues, batched inside a group), `0` batched (the dense weights read once for the window), `auto`: the first windows of each width time both (3 each) and the faster stays for that width (v1.3.40; per width from v1.3.43; the HIP default - not yet checked on an NVIDIA card). An RTX 5090 + iGPU: pipelined (swe-bench 90 against 73 tok/s); an AI PRO R9700 (two hardware queues, v1.3.43): pipelined at every width (2 / 4 / 6 / 8 columns 34-36 / 52-56 / 71 / 88 ms against 41 / 68.5 / 98 / 133 batched) |
| `STRATA_INK_DRAFT` | off | `1` (opt-in): Inkling 2 Mini's verify window - the token and up to 5 drafted tokens through the 48 layer applications at once, every column computed as the token alone (the same sums: the dense GEMVs `mvn_mv`, the norms a row, each row the attention split its position gets alone, the short-convolution states read and moved past the kept tokens only), so greedy answers are the same tokens with and without it. The drafts are prompt lookup (the text being written repeats an earlier stretch: edits, copied code), the windows' widths by the tokens they are expected to keep a millisecond (`STRATA_DS4_SPEC_COST`, the GLM / V4 decode's). RTX 5090, UD-Q4_K_XL: short context, an edit task 131.5 -> 150.2 tok/s (64% of the drafts kept), Japanese 131.1 -> 142.9, code +1%, prose the same; at 8K edit +3%, code -2.5%. Unset: the token path as before |
| `STRATA_INK_DSPARK` | auto | Inkling 2 Mini's DSpark drafter (unsloth's `dspark-Inkling-2-Mini-Q8_0_Old.gguf`, 402 MB, 0.6 GB in VRAM; a `dspark-Inkling-2-Mini-Q8_0.gguf` downloaded before 2026-11-23 is the same layout and loads too. Since 2026-11-23 the file of that name in unsloth's repo, 504 MB, is a newer drafter layout - mainline llama.cpp's dflash, `markov_w2` and no `dspark_fuse` - and ISTA-DASLab's [GSQ-RCO repo](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) ships the same layout in Q8_0, 404 MB. Abyss reads it too since v1.3.213 (the same checkpoint exported another way; the load line says `newer, markov_w2 layout`), also 0.57 GB in VRAM. RTX 5090, 512 tokens, median of 3: UD-Q4_K_XL code 221.9 / 232.0 tok/s (old / new drafter), edit 257.4 / 244.5; GSQ-RCO IQ3_S code 231.8 / 223.9, edit 259.7 / 263.4 - on par, so where both files sit in one place the `_Old` one is taken) drafts up to 7 tokens a step for the verify window (`STRATA_INK_DRAFT`'s, turned on with it): 3 small layers over the target's layer inputs at visits 5 / 23 / 41 and its final normed row, one 8-row block a step, the output head shared with the target, a Markov step for the drafts after the first; prompt-lookup repeats are still tried first and each window's width comes from the cost table and the drafts' confidence. The kept tokens are the target's own (greedy answers the same tokens, md5 checked). RTX 5090, UD-Q4_K_XL, median of 3 at 512 tokens, with the token and window graphs (`STRATA_INK_GRAPH`, `STRATA_INK_WIN_GRAPH`) and the gate (`STRATA_INK_DSPARK_GATE`): code 185.2 -> 223.4 tok/s, edit 182.0 -> 241.2, 8K code 182.7 -> 236.8, 8K edit 182.8 -> 244.5; 1,024 tokens after a 165K prompt prose 97.4 -> 108.7, code 97.2 -> 117-158; Japanese answer text 181.1 -> 237.6 (1,024 tokens, deterministic mode); only English thinking and prose lose a little, 512 tokens 179-183 -> 176-181 (a ~1.4 ms draft against a ~5.2 ms token, the gate's measures). Unset (v1.3.200): the engine loads the file on its own when it is beside the pack where setup looks for it (`../Abyss-data/models/unsloth/Inkling-2-Mini-GGUF/dspark/`, or next to the pack's folders; the `_Old` name first in each place; the abliterated model's pack finds unsloth's folder too; setup does not download it) and keeps it when the expert pool is the same with it (the slots a layer, and the prompt's tail or the spares on top where the card had that room; `STRATA_INK_DSPARK_POOL_LOSS` allows a share of the slots, opt-in); the gate (`STRATA_INK_DSPARK_GATE`) then drafts only where drafting measures faster. Else it frees it again with one line (`ink dspark: off - its 0.66 GB would come out of the expert pool (...)`). RTX 3090 (24 GB), UD-Q4_K_XL: `--max-context 65536` (setup's) and `131072` the same 128 slots a layer, kept; `196608` (119 -> 113) and `262144` (102 -> 96) off. Not loaded on its own under `STRATA_DETERMINISTIC=1` (the frozen tiers and no CPU lane make a window's columns fetch the RAM-tier experts they route over PCIe: a 165K prompt on an RTX 5090, 85.0 -> 62.0 tok/s), with `--parallel` above 1, a layer split, unified memory or HIP. `0` (or `off` / `none`): never; `<the file>`: loaded whatever the VRAM (as before). `./setup-deepseek.sh --model inkling2mini --no-dspark` writes `0`; a config whose env names the file setup found (setups v1.3.195-v1.3.199 wrote it) loses that line when setup runs again, so the check applies. `<an Inkling DFlash 2 GGUF>` (opt-in, v1.3.225): incoai's DFlash 2 block drafter ([Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2), Apache-2.0, 0.99 GB BF16; `python tools/ink_dflash2_convert.py <its folder> <its folder>/Inkling-2-Mini-DFlash2-Q8_0.gguf` writes a 526 MB Q8_0 GGUF, 0.63 GB in VRAM; the load line says `is Inkling's DFlash 2 drafter`) drafts in the same place: 5 layers over the same taps with a 2,048-position window and a top-16 selector over the target's head, the same window, gate and kept tokens (greedy and seeded sampled answers the same tokens as without, md5 checked: 4 short, 3 16K and 3 sampled prompts). RTX 5090, UD-Q4_K_XL all in VRAM, a 4K prompt + 512 tokens, median of 3, no drafter / DSpark / DFlash 2: prose 194.2 / 212.5 / 209.2 tok/s, Japanese 194.6 / 209.9 / 222.1, code 194.2 / 250.3 / 224.2; held to 12 GB / 8 GB the unset check keeps neither, and named they are mostly near or below no drafter (12 GB code 135.7 / 141.0 / 144.0, 8 GB code 103.6 / 97.2 / 97.3). It wins on Japanese only, so it is not found on its own; name the file to use it |
| `STRATA_INK_DSPARK_N` | 7 | the drafter's drafts a step (1 .. 7; the window checks the token and up to 7 drafts, its width from the cost table) |
| `STRATA_INK_DSPARK_CTX` | 32768 | the drafter's global-attention layer keeps this many positions of context K/V (clamped to the context length; the other two layers keep a 1,024-position window) |
| `STRATA_INK_DSPARK_DEFER` | 1 | the drafter's context rows of single tokens wait in its accumulators (up to 64) and go in one pass before the next draft, verify window or prompt chunk, instead of a commit (~12 small launches) behind every token; the same rows, the same drafts. Where the gate rests the drafter (prose / Japanese) the commits mostly go: RTX 5090, deterministic prose 175.1 -> 176.3 tok/s. `0`: a commit after every token |
| `STRATA_INK_DSPARK_GATE` | 1 | the drafter's gate: every 16 drafted steps, their tokens over their time (the drafting + the token or window) are set against the single token's; when drafting lost, the drafter rests for 32, 64 .. 512 steps (a token at a time; prompt-lookup repeats still tried), then measures again. The single token's rate is measured on plain steps (`STRATA_INK_DSPARK_PROBE`). Inkling's token is one CUDA graph (~5.4 ms on an RTX 5090), so a draft's ~1.1 ms does not pay on prose / Japanese. The kept tokens are the target's either way. Also Qwen4-35B-A3B's DFlash 2 drafter (v1.3.246; without the early rule, `STRATA_INK_DSPARK_GATE_EARLY`). `0`: draft every step |
| `STRATA_Q4X_DFLASH_NGRAM` | 1 | Qwen4-35B-A3B's DFlash 2: while the gate or the CJK rule rests the drafter, a prompt-lookup repeat's window is sized by the window cost table, as without a drafter (v1.3.248). `0`: only repeats whose first draft's share right is >= `STRATA_DS4_DSPARK_NGRAM_P`, as v1.3.246 |
| `STRATA_Q35_MTP_K` | 4 for Qwen4-35B-A3B / Qwen3.8-Flash-Next (`qwen4exp`) and Gemma 4, 2 for GigaChat4 and for Qwen4 on HIP (v1.3.255), 1 for Ling and NemoChonk, else 3 | the MTP / NextN block's drafts a window at most (1-5); the chain stops earlier at the first draft below `STRATA_Q35_MTP_MIN` (Qwen4: 0.75, on HIP 0.5). HIP: an AI PRO R9700's verify window costs 5-7 ms a column, so deeper drafts do not pay - Qwen4-35B-A3B UD-Q4_K_XL, 512 tokens, median of 3 interleaved rounds: code 101.4 -> 103.5 tok/s, English 94.3 -> 96.1, Japanese 92.0 -> 92.3 (2 against 4; the same md5). Qwen3.8-Flash-Next (told apart by n_embd 2560 / hyper-connection rank 320) keeps 4 on HIP; CUDA is unchanged |
| `STRATA_Q4X_DFLASH_FALLBACK` | 1 | Qwen4-35B-A3B: a DFlash 2 (`STRATA_Q4X_DFLASH`) the engine refuses at load hands the drafting to the MTP block (`STRATA_Q4X_MTP`'s value, else the model file's own block; a file without one runs without a drafter) (v1.3.256, issue #71). `0`: no drafter then, as before |
| `STRATA_Q4X_DFLASH_N` | the drafter's block size - 1 (7 for Qwen4-35B-A3B's DFlash 2); 3 for Qwen4 on HIP (v1.3.255) | DFlash 2's drafts a step at most (1-7); the decode cuts the width further by the drafts' confidences against the measured window times. HIP, AI PRO R9700, Qwen4-35B-A3B UD-Q4_K_XL, median of 3 interleaved rounds: code 109.2 -> 113.2 tok/s, English 91.2 -> 94.2, Japanese 95.5 -> 95.5 (3 against 7; the same md5). Qwen3.8-Flash-Next keeps its own on HIP; CUDA is unchanged |
| `STRATA_Q4X_DFLASH_FAST` | 1 | with a DFlash 2 drafter on `qwen4exp` (Qwen4-35B-A3B, Qwen3.8-Flash-Next), the token keeps `STRATA_Q4X_EARLY_BOUNDARY` and `STRATA_Q4X_PLE_SPEC` (a verify window right after skips the boundary the token already ran). Timing only (v1.3.248). `0`: both off with the drafter, as v1.3.246 |
| `STRATA_INK_DSPARK_GATE_EARLY` | 4 | the gate's early loss: after this many drafted steps of a measure (fewer than 16), a rate below 0.85 of the single token's ends the measure as a loss, so the drafter rests sooner on prose / Japanese. `0`: always the full 16 |
| `STRATA_INK_DSPARK_GATE_FIRST` | 0 | the answer's first this many steps go without the drafter (a token at a time) before the gate's first measure (a test knob) |
| `STRATA_INK_DSPARK_GATE_AFTER0` | 0 | a drafted step that kept no draft rests the drafter for this many steps (a test knob) |
| `STRATA_INK_DSPARK_PROBE` | 256 | the gate's single-token rate: the answer's first steps without the drafter (`STRATA_INK_DSPARK_PROBE_FIRST`), 8 more after the next 16 drafted steps, then after every this many drafted steps, and the steps a loss rests (the median of the last 8). The single tokens among the windows run among the windows' experts and are slower: after a 32K prompt on a 24 GB pool they took 16.5 ms against the plain token's 7.9, and drafting at 97 tok/s against 127 without it passed as a win. Qwen4-35B-A3B's DFlash 2 with every expert in VRAM (NVIDIA): 0 by default, the single tokens cost the same there. `0`: the old base (the single tokens among the windows) |
| `STRATA_INK_DSPARK_PROBE_FIRST` | 6 | the answer's first this many steps go without the drafter, so the gate has the plain token's rate before the first drafted step: its early rule can end a losing measure from the first 4 drafted steps, and until the cost table has a window's width that width is priced from the plain token (1.2 + 0.3 per column after the first, times it). #58, RTX 3090, 250K prompt with `STRATA_INK_DSPARK_POOL_LOSS=8`, 2 runs: a 256-token answer 41.4-43.5 -> 43.2-45.2 tok/s (off 40.4-40.6), a 1,536-token answer 47.7-47.9 -> 47.7-50.3; short prompts within the runs' spread. The same tokens (Inkling 18 md5 on an RTX 5090 and an RTX 3090). `0`: the first probe after 8 drafted steps, as v1.3.204 |
| `STRATA_INK_DSPARK_POOL_LOSS` | 0 | opt-in, for the unset `STRATA_INK_DSPARK`: the drafter stays loaded when its VRAM takes at most this percent of the expert pool's slots a layer (`0`: only an unchanged pool, as v1.3.200). Measured with `8` (#58, 2-3 reps each): an RTX 3090 at `--max-context 262144` (102 -> 96 slots) and an RTX 5090 held to 24 / 20 / 16 GB (101 -> 94 at 262144; 117 -> 112 and 83 -> 77 at 65536) keep it: code, edits, Japanese, 8K prompts, reasoning answers and 128K / 250K prompts gain (on the 3090 code 93 -> 118-126 tok/s, a ~3K-token reasoning answer 94 -> 133-143; on the 24 GB 5090 a 250K prompt's prose 74 -> 88-93), but prose loses 3-6% (the smaller pool alone 2-4%) and a short prompt takes 0.15-0.25 s longer on the 3090 (the pool), so it is not the default |
| `STRATA_INK_DSPARK_GATE_LOG` | unset | `1`: the gate prints each measure's end (the position, its steps, its rate against the single token's); `2`: every step too (its kind, drafts, tokens, ms) |
| `STRATA_INK_CTL_BF16` | 1 (CUDA), 0 (HIP) | Inkling 2 Mini: the loop controllers' rows (unsloth's F32 `loop_*` down / gain / forget, 144 tensors) kept as BF16 on the GPU. Every value in them is a BF16 value (the low 16 bits zero; checked per tensor at load, a tensor with any other value stays F32), so these are the same values at half the bytes, packed in place in the weight arena (VRAM use unchanged). Their GEMVs add the same products in the same order as the F32 GEMV (the same bits: Inkling md5 and the KL rows unchanged); the prompt path widens them back to F32 for its SGEMM. RTX 5090, UD-Q4_K_XL, server mode, median of 3: decode 189.7 -> 193.0 tok/s, after a 16K prompt 201.5 -> 204.6; the 16K prompt unchanged (8,366 / 8,360). `0`: the F32 rows. On AMD only with `1` (not measured there) |
| `STRATA_INK_CTL_CHECK` | unset | `1`: at load, each packed controller tensor's GEMV (1 and 3 columns) compared bit for bit with the F32 one on the same random inputs, one log line a layer (a test knob) |
| `STRATA_INK_CTL_SPLIT` | unset | `2` / `4` / `8` (opt-in): the controllers' down GEMV (64 rows of 4,608) on that many warps a row, the parts added in order. Another sum order, so not the same bits. RTX 5090, UD-Q4_K_XL, server mode: `2` decode 192.9 -> 193.0 tok/s (no gain), `4` 192.9 -> 195.1. KL against the llama.cpp Q8_0 reference (3,071 positions): exact 0.005687 (Japanese 0.0068, same top token 96.94%), `2` 0.005636 (0.0068, 96.97%), `4` 0.005681 (0.0071, 96.71%) - `4` is faster but Japanese a little worse, so neither is the default |
| `STRATA_INK_FUSE` | 1 | Inkling 2 Mini decode: a layer's small kernels fused, each the same arithmetic as the kernels it stands for (the same bits) - the depth-attention mix with the norms after it (or the controllers' input norms) and the post convolution + residual add before it in two launches (the chunk sums, then a block a row), the controllers' apply with the norms, the attention's combine with the sigmoid gate and the q8_1, and the k / v short convolutions, the q / k / rel clips and the KV cache write in one kernel. RTX 5090, UD-Q4_K_XL, short context: 131.8 -> 185.6 tok/s with `STRATA_INK_GRAPH` and `STRATA_GLM_PDL` (1,540 -> 1,020 kernels a token). `0`: the separate kernels (and no token graph) |
| `STRATA_INK_MIX1` | 1 | Inkling 2 Mini decode (the token, the verify window, DSpark's): the depth-attention mix with the post convolution before it and the norms / controller input norms after it in one launch instead of `STRATA_INK_FUSE`'s two - the chunk blocks' sums, the softmax and the weighted sums, then the norms in the last blocks, each waiting for the others through a counter - every sum added in the old order, so the output is the same bits. RTX 5090, UD-Q4_K_XL, server, median of 3: prose 189.8 -> 195.0 tok/s, code 189.7 -> 195.1. Prompts of 128 rows and more: the mix, the post convolution and residual add before it and the norms and FP16 copies after it in one launch a row (fewer rows keep the old launches, which fill the GPU better), same bits; 16K prompt prose 8343 -> 9074 tok/s, code 8383 -> 9083, 2,048 6845 -> 7278, 512 3303 -> 3386. `0`: the old launches for both (HIP: always the old ones) |
| `STRATA_INK_GRAPH` | 1 | Inkling 2 Mini decode: the whole token (the 48 layer applications and the head's mix) replayed from one CUDA graph - the same kernels in the same order (the same bits), the position read from a device word, a graph per attention split count (captured once each, at most ~70 a conversation). Not with the profile marks, dumps, expert prefetch / lookahead, the expert helper or image rows. `0`: the kernels launched one by one |
| `STRATA_INK_WIN_GRAPH` | 1 | Inkling 2 Mini's verify window (`STRATA_INK_DRAFT` / `STRATA_INK_DSPARK`): the window's 48 layer applications and its head replayed from one CUDA graph a (width, attention split grid) - the same kernels in the same order (the same bits). A key is captured after its 6th window (a capture costs ~13 ms), the attention's split grid rounded up to a power of two (8 at the least) so long contexts need few graphs. Not with the profile marks, dumps, expert prefetch / lookahead, the expert helper or image rows. `0`: the kernels launched one by one |
| `STRATA_INK_WIN_CAP_AFTER` | 6 | the verify windows of a graph key launched one by one before the key's capture (`STRATA_INK_WIN_GRAPH`; a capture ~13 ms) |
| `STRATA_INK_PREFILL_ATTN` | 1 | Inkling 2 Mini prompts (CUDA from sm_80 on, and AMD through `STRATA_AMD_PATTN`'s kernel): the prompt path's attention on a tensor-core kernel (a block of tokens x a tile of keys, FP16 products with F32 sums, the relative bias as FP16 pairs - about F32 -, out-of-window tiles skipped) and a 2,048-row attention sub-batch (`STRATA_INK_PREFILL_SUB` overrides). RTX 5090, UD-Q4_K_XL: 8K prompt 3,784 -> 6,874 tok/s, 165K 765 -> 5,298. The sum order and q / P rounded to FP16 change the bits, not the KL against llama.cpp. `0`: the token path's kernel a row at a time and 512-row sub-batches (the old bits). AMD always uses that one |
| `STRATA_INK_DECODE_ATTN` | 1 | Inkling 2 Mini decode (CUDA, sm_80 and newer): the global layers' attention of a token, a verify window's rows and `--parallel`'s batched rows past `STRATA_INK_DECODE_ATTN_FROM` keys runs on a tensor-core split-K kernel. A block takes a KV head's split of keys for all the rows (a window's K / V tiles read once, not once a row), q and the probabilities each enter the MMAs as an FP16 pair (the value and its remainder, about F32), F32 sums, the bias in F32: only the sum order changes. A window row and a batch row give the decode token's bits at their position (drafting keeps the same tokens). RTX 5090, UD-Q4_K_XL, no drafter: after a 64K prompt 147.3 -> 150.9 tok/s, 128K 105.5 -> 113.6, 165K 95.5 -> 106.3 (with the DSpark drafter 165K 107.8 -> 120.8; median of 3, 512 tokens); one kernel call at 165K 574 -> 417 us, a 8-row window 1,388 -> 447 us. `0`: the old kernel at every length (the old bits). AMD keeps the old kernel |
| `STRATA_INK_DECODE_ATTN_FROM` | 65536 | the keys a row has past which `STRATA_INK_DECODE_ATTN`'s kernel takes it; at and below it the old kernel and the old bits (RTX 5090: 32K 170.5 -> 166.1 tok/s with the new kernel, so it starts above 64K) |
| `STRATA_LING_MTP` | off | Ling-3.2-air: the GGUF's NextN block (blk.42) drafts tokens that the verify window checks against the model, so the kept tokens are the model's (greedy md5 equal to off; the KDA layers' states are snapshotted before a window and replayed for the kept columns). `1`: `<pack>/nextn.gguf` (2.11 GB; bartowski's Q4_0 experts repacked to Q5_0 with the same values, no ggml needed), which setup writes beside the pack from v1.3.215 (`./setup-deepseek.sh --model ling32air` again for an existing pack; by hand: `.venv/bin/python tools/nextn_pack.py --gguf <first shard> --out <pack>/nextn.gguf --experts q5_0`); `<path>`: that file. `STRATA_Q35_MTP_K` drafts a window (1 for Ling: RTX 5090 + RAM, bartowski Q4_K_M, code / prose / ja / edit after 4K and 16K, 3 runs each: decode +3 to +16% against off with 1, -5 to +15% with 2 or 3). Prompts 6-8% slower (the block's rows). Off by default: measured on one box only (the 5090 held 66% of the expert reads), and the file is an extra step |
| `STRATA_MUSE_DFLASH` | off | Muse-Glimmer-1.5-30B: the path of the repo's DFlash-2 drafter (`dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf`). It drafts up to 7 tokens a step and the verify window checks them, so the output stays the same. About 3.1 GB of VRAM; dropped when the FFN would not fit beside it (Q8_0 on a 32 GB GPU). `./setup-deepseek.sh --model muse-glimmer --dflash` downloads it and sets this. UD-Q4_K_XL on an RTX 5090: 114-209 tok/s against 87 without drafts. From v1.3.284 Meta's INT4 drafter (`dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, 1.88 GB) is read too - `--dflash` sets it up for `muse-glimmer-meta`, `-unc` and `-chips` (and `-abl`, v1.3.285) |
| `STRATA_NH_DFLASH` | off | Cascade-3-30B-A3B (v1.3.317): the path of its DFlash 2 drafter (`Nemotron-Labs-Cascade-3-30B-A3B-DFlash2-Q8_0.gguf`; `./setup-deepseek.sh --model cascade3 --dflash` downloads it and sets this). It drafts up to 7 tokens a step and the verify window checks them, so the output stays the same. ~1.3 GB of VRAM. NVIDIA |
| `STRATA_NH_WINDOW` | on | Cascade-3-30B-A3B (v1.3.317): the verify window, which the copies of repeated text and the drafter need. `0`: a token at a time, as before. NVIDIA |
| `STRATA_NC_CPU_LANE` | on | NemoChonk-Nano decode: the RAM tier's experts computed on the CPU (the CPU lane). `0`: off - they go over PCIe to the GPU, as before the lane (the measured decode, 156-159 tok/s on unsloth's UD-Q4_K_XL, is with it on) |
| `STRATA_GEM4_MTP` | on when the drafter is there | Gemma 4 26B-A4B (v1.3.316): the repo's MTP drafter (`mtp-*.gguf`, 0.46 GB, 4 layers that read the model's own keys and values) drafts up to `STRATA_Q35_MTP_K` tokens and a verify window checks them, so the tokens kept are the model's (greedy output the same on and off, with everything in VRAM or `STRATA_DETERMINISTIC=1`). Unset or `1`: the `mtp-*.gguf` beside the model (setup downloads it; an older install: run `./setup-deepseek.sh --model gemma4` again); a path: that file; `0`: off, repeated text is still copied through windows. NVIDIA. RTX 5090, UD-Q4_K_XL, 400 tokens through the server, tok/s without -> with: Japanese 209 -> 275-279, chat 209 -> 334, code 209 -> 405, JSON 208 -> 463, an edit 204 -> 678 |
| `STRATA_GEM4_PREFILL` | `1` | Gemma 4 26B-A4B (v1.3.318): the prompt is read in batches (~15,000 - 17,000 tok/s on an RTX 5090); `0`: a token at a time (~200 tok/s). A prompt with a picture always runs a token at a time. `STRATA_GEM4_Q51_MMQ=0`: its Q5_1 experts through FP16 instead of int8 (a check) |
| `STRATA_HY4_DFLY` | the file beside the model | Hy4.1-flash (v1.3.322): the DFly2.1 drafter (ISTA-DASLab's `dfly-Hy4.1-flash-Q8_0.gguf`) drafts up to 7 tokens a step from the model's own cache and a verify window checks them, so the tokens kept are the model's (the window's sums are the token path's bit for bit; with `STRATA_DETERMINISTIC=1` greedy output is the same on and off). Unset or `1`: `dfly-*.gguf` in the pack's parent directory or the one above; a path: that file; `0`: off. 0.87 GB of VRAM. A step's width follows the drafter's confidence and the measured cost of a window. NVIDIA. RTX 5090, six prompts of 256 tokens through the server, mean tok/s off -> on: GSQ-RCO IQ2_XXS 66 -> 121, IQ2_S 62 -> 99 |
| `STRATA_HY4_DFLY_N` | 7 | The most tokens the DFly2.1 drafter proposes a step (1 - 7) |
| `STRATA_HY4_WINDOW` | on | Hy4-flash / Hy4.1-flash: verify windows (text that repeats is copied in them, the drafter's tokens are checked in them). `0`: one token at a time, no drafter |
| `STRATA_GIGA_MTP` | on | GigaChat4-37B-A4B (v1.3.317): the model's own MTP block (blk.32: one MLA layer with its own embedding table and head) drafts up to `STRATA_Q35_MTP_K` tokens and a verify window checks them, so the tokens kept are the model's (greedy output the same on and off, with everything in VRAM or `STRATA_DETERMINISTIC=1`). The engine reads the block from the GGUF: an existing pack stays as it is. It takes 376 MB of VRAM with a 64K context. `0`: off (text that repeats is still copied in windows). NVIDIA. RTX 5090, Q4_K_M, 400 tokens through the server, tok/s off -> on: Japanese 220 -> 247-252, chat 220 -> 276, code 223 -> 315, JSON 237 -> 335, an edit 308 -> 358; mean of the six held to 16 GB 172 -> 200, 12 GB 148 -> 163 |
| `STRATA_GIGA_NORM16`, `STRATA_IDX_SCORE32` | on | GigaChat4's gated norm and the sparse-attention indexer's scores (GigaChat4, and models that share the kernel) in faster kernels with the same bits (v1.3.317). `0`: the earlier ones |
| `STRATA_DS32_MTP` | off | Xing4.1-Preview, `1` (v1.3.317): the model's own MTP block (blk.45, in the 32G96G file) drafts 1 token a step (`STRATA_Q35_MTP_K`) and a verify window checks it, so the tokens kept are the model's (greedy output the same on and off with `STRATA_DETERMINISTIC=1`). **Opt-in**: on an RTX 5090 the 32G96G file is held by the reads of the experts that are not in VRAM, which a window does not share between its tokens: +2-3% over six texts, for 1.1 GB of VRAM and 3.3 GB of RAM. NVIDIA |
| `STRATA_DS32_MTP_SLOTS` | 64 | `STRATA_DS32_MTP=1`: how many of the block's 256 experts (12.8 MB each) stay in VRAM, the ones used last |
| `STRATA_NC_FUSE` | on | NemoChonk (Mistral 5 Nano): steps that follow each other on the same rows run as one GPU launch - the residual's write and the reads behind it, ReLU^2 and the norms with their rounding - in decode and in prompts. The same bits. `0`: a launch each |
| `STRATA_NC_FORK` | on | NemoChonk decode: the MoE runs on a second GPU stream beside the mixer (`STRATA_NC_FORK_EARLY=0`: its router and projection stay on the first). `0`: one stream, slower |
| `STRATA_NC_HEAD2` | on | NemoChonk decode with a Q8_0 output head: a 2-bit copy of the head picks the candidate tokens, the Q8_0 rows then score them. ~250 MB more VRAM. `0`: the whole Q8_0 head each token |
| `STRATA_NC_SPARSE` | on | NemoChonk decode with MXFP4 experts, on a CPU with AVX-512 VNNI and an NVIDIA card: the down products read only the columns ReLU^2 left above zero. Sums add in another order, so the last digits differ. `0`: every column |
| `STRATA_NC_GDP_TC` | on | NemoChonk prompts (RTX 40 series and newer): the GDP layers' recurrence in BF16 on the tensor cores. `0`: the exact scan, slower |
| `STRATA_NC_DSA_ROW` | on | NemoChonk prompts: the sparse attention's products in FP16 on the tensor cores. `0`: the kernels before |
| `STRATA_NC_MTP` | off | NemoChonk-Nano, `1`: the MTP block (blk.40) drafts the next token and a verify window checks it against the model, so the tokens kept are the model's (greedy output the same on and off with `STRATA_DETERMINISTIC=1`, which turns the CPU lane off: unsloth's UD-Q4_K_XL, ggml-org's MXFP4, a BF16 + MXFP4 conversion). The engine reads the block from a GGUF, the pack stays as it is: the model's own file when it has the block (ggml-org, lmstudio-community), else a separate one - unsloth's `mtp/mtp-…-BF16.gguf` is found by itself beside the quant's folder, `STRATA_GLM_MTP_GGUF=<file>` names one (also for AtomicChat's files, which have none). It drafts 1 token a step (`STRATA_Q35_MTP_K`). **Opt-in.** From v1.3.282 a window's columns leave the RAM tier's experts to the CPU lane, as a single token does (before, they fetched theirs over PCIe - 12 fetches a token - and decode halved), and the drafter rests while its measured tokens a ms stay under the plain token's (`STRATA_NC_MTP_GATE=0`: it always drafts). unsloth's UD-Q4_K_XL, RTX 5090 (PCIe Gen4 x4) + RAM tier 60 GB, the lane on, greedy, median of 2 processes, off -> 1 draft (v1.3.280's 1 draft): 128 tokens code 159.5 -> 178.9 tok/s (78.8), prose 156.9 -> 159.4 (54.6), Japanese 159.1 -> 181.6 (57.5); 512 tokens code 152.2 -> 156.9 (69.9), prose 150.9 -> 150.3 (63.1), Japanese 152.9 -> 150.2 (73.3); 128 tokens after an 8K prompt 110.8 -> 109.1 (46.4). 63-75% of the drafts are kept; 2 drafts are no better. So code and short answers gain, long prose and Japanese stay within 2% of plain decode - not enough to turn it on by default, and setup does not fetch unsloth's `mtp/` file. llama.cpp's own MTP drafts for this model (`--spec-type draft-mtp`, the same file and `mtp/` GGUF, `-ncmoe 21`): 82-83 tok/s without them, 34-40 with. With the lane on an expert is computed on the CPU or on the GPU by where it lives at that step, so a near-tie can round the other way and a long greedy answer part from the MTP-off one. The block takes a layer's share of the expert pool. (Runs that share the pack's usage profile are not comparable one after another: the profile learns the prompt, and the later run wins.) NemoChonk-Flash (v1.3.317) takes ggml-org's `mtp-NemoChonk-Flash-422B-A24B-Preview-MXFP4.gguf` (9.4 GB) through `STRATA_GLM_MTP_GGUF`, but gains nothing: 48-50 tok/s without, 47 with (RTX 5090, 192 GB RAM, IQ2_XXS) |
| `STRATA_RAON_EFFORT` | auto | Raon-1 (raon1): the reasoning-effort steering vector added to layers 12/14/16/18/20's MoE output, times alpha. `auto`: the model code's rule - a prompt whose last `<think>` is closed at once (thinking off) 0.1, else the GGUF's default effort (high: 0.05). A name from the GGUF (`low` 0.3, `medium` 0.1, `high` 0.05, `xhigh` 0.02, `max` 0), `none` (0.1) or a number sets it for every prompt. The server sends each request's `reasoning_effort` as its own value (it comes before this variable); a conversation steered with another alpha is read again, not reused |
| `STRATA_RAON_PROMPT_ATTN` | 1 | Raon-1: the prompt's MLA attention on tensor cores (40 heads, sm_80+). `0`: a row at a time through the token path's kernels (slower; a check) |
| `STRATA_LING_PROMPT_ATTN` | 1 | Ling-3.2-air prompts (CUDA, sm_80 and newer): the MLA layers' prompt attention on a tensor-core flash kernel (FP16 products, F32 sums, an online softmax, the per-head gate applied on the way); its accumulator layout is checked once and a mismatch falls back. `0`: one row at a time (the decode kernel per row) |
| `STRATA_FITQ_PROMPT_M` | 32 | FITQ 2.0 prompt experts: rows a `fitq_prompt_mma_kernel` block handles, 16, 32, 64 or 128; 32 is fastest on the tested Ling-3.3-flash FITQ2 pack (4K/16K/32K prefill 651/1143/1268 tok/s), 16 and 64 slower; other values fall back to 32 |
| `STRATA_ERNIE_PREFILL` | 1 | ERNIE-5.5-Flash-Preview prompts on the batched prompt path (v1.3.224: ~90 tok/s at 4K and 16K, the attention still a row at a time, the FFN and the experts batched; KL 0.006-0.03 against the token path). `0` (or `--prefill 0`): a token at a time, as v1.3.223 (a 4K prompt ~3.3 minutes) |
| `STRATA_INK_SLOT_PASSES` | 1 | Inkling 2 Mini with the expert pool short of the experts (a VRAM cap, a 8-16 GB card): a layer's VRAM expert slots by the lookups they serve - layers 6-17 run 3 times a token on the same weights, so a slot there serves 3 lookups; the next slot goes to the layer whose next expert serves the most lookups a byte (its routing share in the pack's `expert_counts.txt`, else this machine's `expert_usage.txt`, x its passes), and each layer lends the prompt path its own part of the pool's tail (the same bytes as before). No profile yet (the first start of a new pack): every layer the same slots, as before. One log line: `inkling: CUDA0 expert slots by lookups a token`. RTX 5090, a 4K prompt + 512 tokens, drafter off, median of 3: UD-Q4_K_XL held to 12 GB decode 130.5 -> 133.7 tok/s, prompt 1,517 -> 1,901; held to 8 GB 88.2 -> 101.3, prompt 1,071 -> 1,148; UD-IQ3_XXS held to 8 GB 135.8 -> 139.8, prompt 1,674 -> 1,781; held to 12 GB (114 of 128 slots) unchanged. All in VRAM: nothing changes (the same tokens). Only where an expert is read from changes: with `STRATA_DETERMINISTIC=1` and the same `STRATA_GLM_USAGE` file (the GPU computes every expert) the tokens are v1.3.220's at 12 and 8 GB; with the CPU lane they can differ, as they already do from run to run there. `0`: the split before |
| `STRATA_INK_KV_LEND` | 1 | Inkling 2 Mini, one CUDA GPU, `--max-context` above `--kv-min` (32768): KV lending. The full layers' caches (16 of the 48 layer applications' K / V, the ones that span the whole context) go on the elastic KV (`--kv-elastic`): VRAM is mapped behind them only as a prompt, a token or a verify window reaches the positions, and the part no position has reached yet holds more expert slots a layer. Before the KV maps that memory the experts there leave (over colder ones, or to the RAM tier), and a new conversation gives the KV's unused room back to them. Only where an expert is read from changes: with `STRATA_DETERMINISTIC=1` the tokens are those without it (md5 checked on an RTX 5090 and an RTX 3090, at the setup's context and at 262144). RTX 3090 (24 GB), `--max-context 262144`, UD-Q4_K_XL, 1,024 tokens: 102 -> 163 expert slots a layer at start (every expert in VRAM until the KV passes ~160K), decode without the drafter prose 91.7 -> 97.1 tok/s, code 92.2 -> 97.1, Japanese 92.3 -> 96.9, edit 92.6 -> 96.7, an 8K code prompt 89.0 -> 92.9; the first token after a short prompt 1.1-1.6 s -> 0.36-0.58 s, an 8K prompt 4.4-4.8 -> 3.0-3.3 s; a 250K prompt decodes the same (40.6 -> 40.9 and 43.2 -> 43.4 tok/s, mean of 2), its prompt 0.5-1.2% longer (giving the ranks back: 2.2 s of 153). RTX 5090 at 262144 (the drafter on, as by default): code 241 -> 293, prose 187 -> 191; at 65536 (setup's) nothing is lent (every expert already in VRAM: `glm elastic: ... nothing borrows the KV's room`) and the speed is the same. Logs: `glm elastic: ... KV on demand` and `the expert pool takes N elastic slots a layer` at start, a line per grow / shrink. `0` (or `--kv-elastic 0`): the caches allocated whole at start, as before. With `--parallel` above 1, HIP, a split or unified memory: as before |
| `STRATA_INK_PASSES` / `--ink-passes N` (an engine flag, in a config's `args`) | the file's `loop.count` (3) | Opt-in, v1.3.230: an Inkling GGUF trained for a varying number of loop passes (`loop.varying`: Thinking Machines' research checkpoint TML-d24-varloop-research, [ggml-org/TML-d24-varloop-research-GGUF](https://huggingface.co/ggml-org/TML-d24-varloop-research-GGUF), IQ4_NL 17.6 GB / Q8_0 27.8 GB; packed by hand with `tools/iq_pack.py`) runs its looped core (layers 6-17) N times a token, 1-3. Fewer passes is a different, weaker model output, not a faster way to the same answer. Any other file (Inkling 2 Mini itself, every file without `loop.varying`) refuses a count other than its own at load. Checked against a float64 forward of the transformers math on the Q8_0 weights (513 tokens, KL engine vs the reference of the same count: 3 passes 0.0072, 2 0.0059, 1 0.0035; against the other counts' references 0.06-0.18). RTX 5090, the IQ4_NL, a 4K prompt + 512 tokens, median of 3, the drafter off - 3 / 2 / 1 passes: decode 198.7 / 266.1 / 404.1 tok/s, the prompt 5,709 / 7,174 / 9,567 tok/s; held to 16 GB 146.7 / 189.2 / 256.7. The cost (3,071 positions, against 3 passes, both Q8_0): KL 0.053 / 0.119 (Japanese 0.059 / 0.144), the same top token 90.9% / 85.1%, nll +2.1% / +5.9%; Japanese facts (666, one run each) 573 / 569 / 563 for 3 / 2 / 1 passes, code tests 5/5, 5/5, 4/5 (one answer ran out of room). Unsloth's Inkling 2 Mini DSpark drafter works at 3 passes (the same tokens; code 197.5 -> 239.7, edits 196.3 -> 287.9 tok/s, prose and Japanese -1% / -4%); at 1 or 2 it is not loaded (it reads the 48 layer applications' taps) and the target runs without it |
| `STRATA_INK_PARALLEL` / `--parallel` | 1 | Inkling 2 Mini, `--serve`: requests decoded together (`N`, or `auto`: as many as leave every expert in VRAM with 3 GB plus the prompt path's region to spare, at most 8; a larger `N` is cut to that); the run config's `"parallel"`. See [Several requests at once](#several-requests-at-once-parallel-inkling-2-mini-beta) |
| `STRATA_PAR_CHUNK` | the prompt path's chunk | `"parallel"` above 1: the prompt tokens read between two decode steps while other requests decode (1,280 on a 32 GB card with `STRATA_PAR_PREFILL_MB` 2048). Smaller: shorter pauses for the running streams, a slower prompt - and a long prompt's pieces then depend on whether others decode, so its answer's last bits can too |
| `STRATA_PAR_YIELD` | 8 | `"parallel"` above 1: inside a prompt chunk read while other requests decode, a decode step for them after every this many of the chunk's 48 layer passes (the chunk's sums unchanged). Smaller: shorter pauses, a slower prompt (4: 23 ms p99 pauses, the 8K prompt 1.84 s; 12: 48 ms, 1.31 s). 0: off (a whole chunk, then `STRATA_PAR_SHARE`) |
| `STRATA_PAR_SHARE` | 0 (0.5 with `STRATA_PAR_YIELD=0`) | `"parallel"` above 1: after a prompt chunk, the running requests decode for this share of the chunk's time before the next chunk (0: one decode step between chunks) |
| `STRATA_PAR_SNAP_ASYNC` | 1 | `"parallel"` above 1: a finished prompt's conversation (for its lane's next request) copied to host memory on a copy stream while the other requests decode; the request itself starts once the copy is done. 0: on the decode's stream (every stream waits, ~75 ms for an 8K conversation) |
| `STRATA_PAR_PREFILL_MB` | 2048 | `"parallel"` above 1: the prompt path's own VRAM region (MB), allocated at start instead of borrowing the expert pool's tail - a borrow moved the tail's experts to RAM and back while the other requests waited (~150 ms for a 40-token prompt). 0: borrow as with one request |
| `STRATA_PAR_TRACE` | unset | `1`: a line a prompt chunk with its stages' times (lane switch, conversation restored or reset, the read, the snapshot) |
| `STRATA_INK_FP4ACT` | 0 | Inkling 2 Mini prompts, **lossy, opt-in** (CUDA sm_120 - RTX 50 series - only, with the sm_120a code the default build has): the NVFP4 experts (layers 0-19; the Q8_0 layers 20-23 stay on MMQ) with FP4 activations on the block-scaled FP4 tensor cores, gate/up with the experts' scales and the SwiGLU in one product. `1`: one FP4 term a value (E2M1 codes under a UE4M3 scale a 16 values, a float scale a row); `2`: two terms (the first term's residual quantized the same way, x ~ q1 + q2: about 8 bits). `0` (the default) keeps the exact int8 path, the same bits as before. RTX 5090, UD-Q4_K_XL, server, 16K prompt, median of 6: prose 9,075 -> 13,122 tok/s (`1`, +45%) / 11,798 (`2`, +30%), code 9,064 -> 13,117 / 11,792. Prompt-path KL against the llama.cpp Q8_0 reference (3,071 positions; the Japanese third in parentheses): exact 0.0056 (0.0059), `1` 0.0141 (0.0144), `2` 0.0059 (0.0077); top-1 96.9% / 95.5% / 96.7%. Decode, the verify window and DSpark are unchanged. Elsewhere (HIP, other GPUs) a line on stderr and the exact path |
| `STRATA_Q4X_FP4ACT` | 0 | Qwen4-35B-A3B from RadixArk's NVFP4 checkpoint (`tools/q4_nvfp4_convert.py`, v1.3.249) prompts, **lossy, opt-in**, CUDA sm_120 only: the NVFP4 experts with FP4 activations, as `STRATA_INK_FP4ACT` (`1` one FP4 term, `2` two). Not recommended: RTX 5090, a 4K prompt 3,452 tok/s (median of 5) -> 3,579 (median of 3), +3.7%,, while the prompt path's KL against the exact path (the last 512 positions of the 4K prompt) is 0.493 (`1`) / 0.306 (`2`), same top token 84.3% / 87.9%. Decode is unchanged. `0` (the default): the exact int8 path. Where it cannot run, one line says why and the exact path runs |
| `STRATA_DS4_SPEC_GROUP` | half the window | the pipelined window's columns a group (v1.3.43); the default makes two groups of ceil(T / 2) |
| `STRATA_DS4_WIN_COLS` | on | a window group's VRAM-resident experts in one gate/up and one down launch for all its columns instead of a launch a column (v1.3.43; bit-identical: `STRATA_DS4_WIN_COLS_CHECK=1` compares every 16th group with a launch a column); `0`: a launch a column |
| `STRATA_GLM_HC_COLS` | on | DeepSeek V4.1's speculative verify window prepares all its columns' mHC reads (the residual write, the gates, the norm) in one launch instead of a launch a column (NVIDIA; bit-identical: `hc_cols_parity`). 0 = a launch a column |
| `STRATA_GLM_CPU_MULTI` | on | a batched verify window's CPU-lane experts of a layer in one call for all its columns, a weight row decoded once for all of them (v1.3.43; bit-identical); `0`: a call a column |

`--max-context` sets the context. DeepSeek V4 is trained for 1M tokens; 65536 is the default and 131072 (a 125K
prompt) has been measured. The attention caches are small (0.44 GB at 65536), but the prompt path's buffers grow with
the context.

## Checking the output against llama.cpp

`tools/dsv4_logits_dump.cpp` writes llama.cpp's logits for a token sequence (build it against a llama.cpp build that
supports `deepseek4`); the engine's `STRATA_GLM_SCORE` mode compares its own logits with them. See
[docs/deepseek4/PORT.md](deepseek4/PORT.md) for the commands and the results: on UD-Q2_K_XL the two engines agree to
KL 0.009 over 3000 tokens, with the same next-token accuracy.

## Something went wrong?

- **The build stops at `mma with block scale not supported on .target sm_120`** - configure with
  `-DCMAKE_CUDA_ARCHITECTURES=120a`.
- **`the engine exited before it was ready`** - read the engine log (`log` in the config). Out of memory while pinning
  the RAM tier: lower `STRATA_GLM_RAM_GB` or raise `STRATA_GLM_RAM_HEADROOM_GB`.
- **`refers to missing files` / `pack:` errors** - the pack must sit next to the three shards it was made from; make it
  again after moving them.
- **The thinking stops after a word and the answer starts** - `max_tokens` is too small (see Thinking above).
- **Slow, the SSD busy** - not enough RAM + VRAM for the experts; close programs or add RAM.
- **Port in use** - another server runs on it; use `--port`.

## Limitations

- No MTP drafter: this GGUF has no MTP block. DeepSeek's DSpark drafter runs from v1.3.43 (`--dspark`, one GPU; see
  [The DSpark drafter](#the-dspark-drafter-deepseek-v4-flash)); without it speculative decoding drafts from the text
  itself (`STRATA_DS4_SPEC`).
- Conversation slots (`STRATA_GLM_SLOTS`) are off for DeepSeek V4; the live reuse of the last conversation works.
- No images (DeepSeek V4 Flash is text-only here).
- Several GPUs: the layer split runs (see "Several GPUs"), and a slower second card
  does not beat one fast card with the iGPU lane - `auto` then runs on the fast card alone. Windows is untested for DeepSeek V4.
- `./abyss.sh` (Maya's installer) is for GLM; DeepSeek V4 is set up with `./setup-deepseek.sh`; DeepSeek V4.1 with
  `./setup-deepseek.sh --model v41` (zephel01's LDLQ GGUF) or by hand ([docs/deepseek41/README.md](deepseek41/README.md)).
- DeepSeek V4.1: no MTP drafter in any GGUF (the opt-in DSpark drafter, v1.3.53, drafts instead), no layer split, no
  conversation slots on disk. Up to v1.3.31 it crashed on the 16,385th token of a context (and chose its attention
  rows wrongly past 8K); use v1.3.32 or later for long chats; the prompt's attention is batched since v1.3.60.
