<div align="center">

# Abyss

**Run 50-280 GB mixture-of-experts models — DeepSeek V4 / V4.1 Flash, GLM-5.3-Flash, Qwen3.8-Flash-Next, Qwen4, Ornith-1.5 —
on one consumer GPU, with the experts spread over VRAM, RAM and the SSD.**

**v1.3.250: Qwen4-35B-A3B drafts with its own MTP block (same output; setup's default for UD-IQ2_XXS): on an RTX 5090 faster than DFlash 2 on Japanese and long documents, DFlash 2 stays ahead on UD-Q4_K_XL code ([which drafter](docs/MANUAL.md#qwen4-35b-a3b-beta)).**

**New in v1.3.245-249: Qwen4-35B-A3B (beta) - unsloth and ggml-org GGUFs, its n-gram table read from the SSD; with RadixArk's DFlash 2 drafter (v1.3.246, same output) up to 374 tok/s on code on an RTX 5090, and since v1.3.248 Japanese no slower than without it. v1.3.249: RadixArk's NVFP4 checkpoint converts to a GGUF (for a 16 GB GPU; on 32 GB the UD-Q4_K_XL stays faster), and `--uncensor` takes a direction a layer, with Japanese build prompts in the repo ([details](docs/MANUAL.md#qwen4-35b-a3b-beta)).**

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Platform](https://img.shields.io/badge/platform-Linux%20(x86__64%2C%20ARM64)%20%C2%B7%20Windows-lightgrey)
![CUDA](https://img.shields.io/badge/CUDA-13.x-76B900?logo=nvidia&logoColor=white)
![ROCm](https://img.shields.io/badge/ROCm-7%20(experimental)-ED1C24?logo=amd&logoColor=white)
![GPU](https://img.shields.io/badge/tested-RTX%205090%20%C2%B7%20RTX%203090%20%C2%B7%20AI%20PRO%20R9700%20%C2%B7%20Radeon%208060S%20%C2%B7%20DGX%20Spark%20(GB10)-76B900)
![Model](https://img.shields.io/badge/models-DeepSeek%20V4%20%2F%20V4.1%20%C2%B7%20GLM--5.3%20%C2%B7%20Qwen3.8%20%C2%B7%20Qwen4%20%C2%B7%20Ornith-4D6BFE)
[![Release](https://img.shields.io/github/v/release/zephel01/Abyss?label=release)](https://github.com/zephel01/Abyss/releases)

**English** · [日本語](README.ja.md)

[Pick a model](#pick-a-model) · [Quick start](#-quick-start) · [Disk space](#disk-space) ·
[Performance](#-performance) · [Manual](docs/MANUAL.md) · [Changelog](CHANGELOG.md) · [Credits](#-credits)

</div>

---

Abyss is an inference engine for large mixture-of-experts (MoE) models on one PC. It keeps the most-used experts in
VRAM, the next ones in pinned RAM and the rest on the NVMe SSD, and moves them as the conversation needs them - so a
model larger than your GPU runs at usable speed. You get a browser chat and OpenAI- / Anthropic-compatible APIs, with
thinking and tool calls, all on your own machine.

> [!NOTE]
> Abyss is a fork of [Project Maya](https://github.com/mw00/project-maya), which grew out of
> [Strata](https://github.com/Niko1221/Strata). It adds DeepSeek V4 / V4.1, Qwen3.8-Flash-Next, Qwen4 and Ornith to Maya's
> engine. See [Credits](#-credits).

<a id="pick-a-model"></a>

## 🖥️ Pick a model for your PC

Our own GGUFs on Hugging Face, one repo per PC size (the name ends with `<GPU GB>G<RAM GB>G`), each measured in Abyss
on the PC size it is named for. Every one is set up with one command (below).

| Your GPU (VRAM) | Your RAM | Model on Hugging Face | Download | Set up with `./setup-deepseek.sh` | Published quality (from its model card) |
| --- | --- | --- | ---: | --- | --- |
| 12 GB | 32 GB | [Qwen3.8-Flash-Next-E448-IQ2_M-12G32G](https://huggingface.co/zephel01/Qwen3.8-Flash-Next-E448-IQ2_M-12G32G-GGUF) | 67.5 GB | `--model qwen38 --quant 12G32G` | KL 0.339 vs NVFP4; same top token 78.5%; Japanese KL 0.553 (10×1,023) |
| 16 GB | 64 GB | [Qwen3.8-Flash-Next-IQ3_M-16G64G](https://huggingface.co/zephel01/Qwen3.8-Flash-Next-IQ3_M-16G64G-GGUF) | 86.9 GB | `--model qwen38` | KL 0.083 vs NVFP4; same top token 89.3%; Japanese KL 0.176 (10×1,023) |
| 16 GB | 64 GB | [Ornith-1.5-122B-IQ3_XXS-16G64G](https://huggingface.co/zephel01/Ornith-1.5-122B-IQ3_XXS-16G64G-GGUF) | 51.7 GB | `--model ornith` | KL 0.138 vs BF16; same top token 81.3% (8×1,024) |
| 16 GB | 64 GB | [Ornith-1.5-397B-IQ2_XXS-16G64G](https://huggingface.co/zephel01/Ornith-1.5-397B-IQ2_XXS-16G64G-GGUF) | 110.6 GB | `--model ornith --quant 16G64G` (~9 tok/s, the 122B above is ~5x faster) | KL 0.1823 vs Q8_0; same top token 78.4% (8×1,024) |
| 16 GB | 64 GB | [Qwen3.5-122B-A10B-IQ3_XXS-16G64G](https://huggingface.co/zephel01/Qwen3.5-122B-A10B-IQ3_XXS-16G64G-GGUF) | 51.4 GB | `--model qwen35` | KL 0.0349 vs BF16; same top token 89.3% (8×1,024) |
| 16 GB | 64 GB | [DeepSeek-V4-Flash-0731-IQ1_S-16G64G](https://huggingface.co/zephel01/DeepSeek-V4-Flash-0731-IQ1_S-16G64G-GGUF) | 61.7 GB | `--quant 16G64G` | KL 0.407 vs unsloth UD-Q8_K_XL; same top token 73.7% (12×1,024) |
| 16 GB | 96 GB | [ISTA-DASLab DeepSeek-V4.1-Flash-1214-GSQ-RCO IQ1_M](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) | 231.6 GB (121.0 backbone + 110.6 Engram) | `--model v41-1214-ista-gsq` (IQ1_M is the default) | Task average 94.00 vs base 93.83 = 100.2% recovery (AIME25 / GPQA-Diamond / LiveCodeBench v6; evaluated with BF16 Engram, not the shipped IQ4_NL table) |
| 24 GB | 64 GB | [Qwen3.8-Flash-Next-IQ3_M-24G64G](https://huggingface.co/zephel01/Qwen3.8-Flash-Next-IQ3_M-24G64G-GGUF) | 93.7 GB | `--model qwen38 --quant 24G64G` | KL 0.068 vs NVFP4; same top token 90.3%; Japanese KL 0.146 (10×1,023) |
| 24-32 GB | 64 GB | [Ornith-1.5-122B-IQ4_XS-24G64G](https://huggingface.co/zephel01/Ornith-1.5-122B-IQ4_XS-24G64G-GGUF) | 68.9 GB | `--model ornith --quant 24G64G` | KL 0.061 vs BF16; same top token 85.7% (8×1,024) |
| 32 GB | 64 GB | [DeepSeek-V4-Flash-0731-IQ2_XXS-32G64G](https://huggingface.co/zephel01/DeepSeek-V4-Flash-0731-IQ2_XXS-32G64G-GGUF) | 72.0 GB | `--quant 32G64G` | KL 0.314 vs unsloth UD-Q8_K_XL; same top token 76.9% (12×1,024) |
| 32 GB | 96 GB | [DeepSeek-V4-Flash-0731-IQ2_M-32G96G](https://huggingface.co/zephel01/DeepSeek-V4-Flash-0731-IQ2_M-32G96G-GGUF) | 96.8 GB | `--quant 32G96G` | KL 0.150 vs unsloth UD-Q8_K_XL; same top token 84.1% (12×1,024) |
| 32 GB | 96 GB | [GLM-5.3-Flash-IQ2_XS-32G96G](https://huggingface.co/zephel01/GLM-5.3-Flash-IQ2_XS-32G96G-GGUF) | 94.1 GB | `--model glm` | KL 0.2534 vs unsloth UD-Q4_K_XL; same top token 77.3% (14×1,024) |
| 32 GB | 96 GB | [Hydra-1-Flash-IQ2_XXS-32G96G](https://huggingface.co/zephel01/Hydra-1-Flash-IQ2_XXS-32G96G-GGUF) (beta) | 96.5 GB | `--model hydra` | KL 0.381 vs Perplexity FP8; same top token 83.9% (8×1,024) |
| 32 GB | 96 GB | [DeepSeek-V4.1-Flash-1017-IQ2_XXS-32G96G](https://huggingface.co/zephel01/DeepSeek-V4.1-Flash-1017-IQ2_XXS-32G96G-GGUF) | 275.8 GB | `--model v41` | KL 0.194 (132G) / 0.182 (139G) vs unquantized 1017; same top token 81.1% / 81.6% (8×1,023) |
| 32 GB | 96 GB | [DeepSeek-V4.1-Flash-1017-E256-IQ2_XXS-32G96G](https://huggingface.co/zephel01/DeepSeek-V4.1-Flash-1017-E256-IQ2_XXS-32G96G-GGUF) | 207.1 GB | by hand: [docs/deepseek41](docs/deepseek41/README.md) | KL 0.383 vs unquantized 1017; same top token 75.2%; 8/10 hard coding tasks (8×1,023) |
| 32 GB | 128 GB | [GLM-5.3-Flash-IQ3_XXS-32G128G](https://huggingface.co/zephel01/GLM-5.3-Flash-IQ3_XXS-32G128G-GGUF) | 127.9 GB | `--model glm --quant 32G128G` | KL 0.1367 vs unsloth UD-Q4_K_XL; same top token 84.9% (10×1,024; different run from S1) |
| 32 GB | 128 GB | [Ornith-1.5-397B-IQ2_XXS-32G128G](https://huggingface.co/zephel01/Ornith-1.5-397B-IQ2_XXS-32G128G-GGUF) | 114.2 GB | `--model ornith --quant 32G128G` | KL 0.1655 vs Q8_0; same top token 79.1% (8×1,024) |
| DGX Spark | 128 GB unified | [Qwen3.8](https://huggingface.co/zephel01/Qwen3.8-Flash-Next-DGX-Spark-GGUF) · [GLM-5.3-Flash](https://huggingface.co/zephel01/GLM-5.3-Flash-DGX-Spark-GGUF) · [V4 0731](https://huggingface.co/zephel01/DeepSeek-V4-Flash-0731-DGX-Spark-GGUF) (DGX-Spark) | 86.9-96.8 GB | [docs/DGX-SPARK](docs/DGX-SPARK.md) | Qwen3.8: KL 0.083 vs NVFP4; GLM S1: KL 0.2534 vs UD-Q4_K_XL; V4 L97: KL 0.150 vs UD-Q8_K_XL (cards) |

The quality column is copied from each model card, not measured by Abyss; the reference, probe and metric differ by row, so compare only within the same definition. How to read them: [Quality and fidelity](#quality-fidelity).

**The 16 GB + 96 GB row.** The RAM figure is **total PC memory**, as in the other rows. The Abyss measurements of ISTA IQ1_M used an RX 9070 XT 16 GB + 93 GiB PC with a **64 GB pinned RAM tier** (`STRATA_GLM_RAM_GB=64`), not a 96 GB pinned tier: 29.9 tok/s steady decode, 26.9 tok/s thinking and 1,226 tok/s on a 5.9K-token prompt at 256K (mirrored, tuned, lazy vision). The 231.6 GB file does not fit in VRAM + RAM; the SSD streams the remaining experts. Its card's 100.2% recovery was measured with the checkpoint's BF16 Engram table, not the shipped IQ4_NL table, so that recovery and the local IQ4_NL agreement probe are different measurements; see [ISTA-DASLab 1214](docs/deepseek41/README.md#ista-daslab-1214-gsq-rco).

An official file that Abyss runs well on a small GPU: **Ornith-1.5-35B-A3B** ([ornith-ai's Q4_K_M](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-GGUF), 21.7 GB, `--model ornith35`), for an 8-16 GB GPU + 32 GB RAM.
RTX 5090 capped at 8 / 12 / 16 GB, 4K prompt + 512 tokens: decode 156 / 209 / 262 tok/s against llama.cpp's 106 / 133 / 173
(same VRAM, best `--n-cpu-moe`), prompts 2,202 / 3,118 / 3,685 tok/s against 1,638 / 2,168 / 3,197 (`-ub 4096`). On a GPU that holds the whole file
(24 GB and up) llama.cpp is faster.

A dense model: **Qwen3.8-27B** ([unsloth's UD-Q4_K_XL](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF), 17.7 GB, `--model qwen38-27b`), for a 12-32 GB GPU + 32 GB RAM
(v1.3.138: the whole file in VRAM; v1.3.140: on a GPU under ~24 GB the FFN rows that do not fit are computed on the CPU in parallel). RTX 5090, 4K prompt + 512 tokens:
all in VRAM decode 131.6 tok/s with its NextN drafter against llama.cpp's 72.1 (72.7 without the drafter), prompts 2,538 tok/s against 3,463;
capped at 16 GB 65-68 tok/s with the drafter, 42.2 without (llama.cpp 38.4); at 12 GB 26.9 / 13.6 (llama.cpp 13.9). 8 GB does not fit.
From v1.3.171 the setup also fetches z-lab's DFlash 2 drafter (1.14 GB) where it fits in VRAM beside the model (24 GB+): RTX 5090, 128K context,
code 185.6 -> 231.3 tok/s, reasoning 135.1 -> 162.5 (L-Q4_0), Japanese prose unchanged, the same output ([MANUAL](docs/MANUAL.md#qwen38-27b-dense)).

A small dense model with a QSA indexer: **Qwen3.5-9B QSA** ([zephel01's Q4_K_M](https://huggingface.co/zephel01/Qwen3.5-9B-QSA-GGUF), 5.9 GB, `--model qwen35-9b-qsa`, BETA), for an 11 GB+ GPU.
The engine runs QSA on 7 of its 8 attention layers (v1.3.162). RTX 5090, 128K prompt + 256 tokens: decode 240 tok/s against 132 dense on the same file;
capped at 11 GB a 128K context still runs at the same speed. Text only. Details: [MANUAL](docs/MANUAL.md#qwen35-9b-qsa).
The same on Ornith: **Ornith-1.5-9B QSA** ([zephel01's Q4_K_M](https://huggingface.co/zephel01/Ornith-1.5-9B-QSA-GGUF), 5.9 GB, `--model ornith-9b-qsa`, BETA, v1.3.166), 128K decode 215 tok/s against 138 dense. Details: [MANUAL](docs/MANUAL.md#ornith-15-9b-qsa).
**MiMo-V2.6-Distill-Qwen-9B** (Xiaomi's SFT of Qwen3.5-9B, [bartowski's Q4_K_M](https://huggingface.co/bartowski/MiMo-V2.6-Distill-Qwen-9B-GGUF), 5.8 GB, `--model mimo-9b`, v1.3.168): decode 217 tok/s at 4K,
273 with Qwen3.5-9B's NextN block as its drafter (the files have none). Details: [MANUAL](docs/MANUAL.md#mimo-v26-distill-qwen-9b).
With a QSA indexer: **MiMo-V2.6-Distill-Qwen-9B QSA** ([zephel01's Q4_K_M](https://huggingface.co/zephel01/MiMo-V2.6-Distill-Qwen-9B-QSA-GGUF), 5.9 GB, `--model mimo-9b-qsa`, BETA, v1.3.170) - Qwen3.5-9B QSA's indexer grafted on, not retrained:
128K decode 208 tok/s against 126 dense, KL vs dense 0.124, needle at 125K 4/4; a 12 GB GPU for 128K. Details: [MANUAL](docs/MANUAL.md#mimo-v26-distill-qwen-9b-qsa).
**SenseNova-Loop-9B** (a looped Qwen3.5-9B: 32 blocks run as 56 layers, two-stream mHC around the loop; [guideboardlabs' Q4_K_M](https://huggingface.co/guideboardlabs/SenseNova-Loop-9B-GGUF), 5.6 GB, `--model sensenova-loop-9b`, v1.3.169):
KL 0.005-0.009 against the model's own llama.cpp fork, decode 102 / 97 / 63 tok/s at 4K / 32K / 128K on an RTX 5090, a 10 GB GPU for 32K. Images too from v1.3.277. Japanese answers sometimes contain a few Chinese words (the model's own habit). Details: [MANUAL](docs/MANUAL.md#sensenova-loop-9b).

**Ling-3.2-air** (inclusionAI, KDA + MLA, 512 experts; reads images too; [bartowski's Q4_K_M](https://huggingface.co/bartowski/Ling-3.2-air-GGUF), 80.4 GB, `--model ling32air`), for a 24-32 GB GPU + 64-96 GB RAM:
RTX 5090 + 123 GB RAM, 512 tokens: a 4K prompt 2,061 tok/s, decode 142.8 tok/s; 16K 3,092 / 120.7. For a 24 GB GPU + 64 GB RAM, bartowski's IQ3_XS (58.6 GB, `--quant IQ3_XS`, v1.3.214). Details: [docs/MODELS](docs/MODELS.md#ling-32-air-v13201).

**ERNIE-5.5-Flash-Preview** (Baidu, a latent MoE of 512 experts with a DSA indexer; beta, NVIDIA, text only; [Xylolabs' IQ2_XXS](https://huggingface.co/Xylolabs/ERNIE-5.5-Flash-Preview-GGUF), 82.84 GB, `--model ernie55`, v1.3.223), for a 24-32 GB GPU + 64-128 GB RAM:
RTX 5090 + 123 GB RAM, a 4K prompt + 512 tokens: decode 21.7 tok/s, prompts ~90 tok/s on the batched prompt path (v1.3.224). Details: [docs/MODELS](docs/MODELS.md#ernie-55-flash-preview-beta).

**Laguna-S-2.1** (poolside, 118B MoE, [docs/laguna](docs/laguna/README.md), unsloth's UD-IQ4_XS, 58 GB, `--model laguna`, v1.3.140): RTX 5090 capped at 16 / 24 / 32 GB,
4K prompt + 512 tokens: decode 42.5 / 50.9 / 60.6 tok/s (v1.3.142; 36.3 / 41.4 / 47.4 in v1.3.140) against llama.cpp's 32.0 / 38.1 / 43.2, prompts 859 / 1,005 / 1,174 tok/s against 318 / 391 / 470.

- The sizes are targets, not speed guarantees. A larger PC runs a smaller file faster; a smaller PC runs a larger one
  too, reading the experts that do not fit from the SSD (slower).
- Not sure? On 16 GB + 64 GB start with Qwen3.8-Flash-Next (the fastest there); on 32 GB + 96 GB with GLM-5.3-Flash or
  DeepSeek V4 0731. For a much larger model on 16 GB + 96 GB, see the ISTA IQ1_M row above. Each model card has its own
  quality metrics (KL, same top token, task recovery), speed and real-use checks, and a table of its sibling sizes.
- Without `--model` the setup installs DeepSeek V4 Flash 0731 from unsloth's `UD-Q2_K_XL` (96.8 GB), the file the
  performance table below was measured with. Every file that loads, ours and others': [Supported models](#-supported-models).

<a id="quality-fidelity"></a>

### Quality and fidelity: what the numbers mean

**Model cards are the primary source.** A quality number only means something with its reference model, probe text and
sample size. The table above copies each card's own metric; it does not turn them into one scale. Abyss's local probes
are labelled separately: they check the engine or compare two files, and are not automatically a model card's fidelity
figure.

| Metric | What it answers | What it does not tell you |
| --- | --- | --- |
| KL / same top token | How close one file's next-token distribution or top token is to a **named reference** (unquantized, BF16, NVFP4, another quant). Lower KL and higher agreement are closer | Not comparable across different references, text sets or sequence lengths. Agreement with another quant is not fidelity to the original checkpoint |
| Relative RMSE | How much a **specific tensor or table** changed: RMS error after dequantizing divided by the reference's RMS, usually a median over sampled rows | Not a whole-model quality score, and not transferable to another repository's file. For example, [unsloth's 1214 Engram guide](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/blob/main/engram/README.md) reports 0.0762 for **unsloth's** IQ4_NL table vs BF16 (MXFP8: 0); ISTA's IQ4_NL Engram is a different file with a different SHA-256 |
| Task recovery | A benchmark average relative to the released base model (for ISTA: AIME25 / GPQA-Diamond / LiveCodeBench v6, mean of the task scores ÷ base mean) | Within benchmark noise at this size; it depends on sampling, reasoning effort and the execution engine. It measures the whole model under that setup, not a single tensor |
| Abyss probe | Our own same-top-token/KL comparison on a fixed text, against a named reference. For ISTA IQ1_M on the RX 9070 XT: 83.97% same top token and KL 0.214 vs official IQ2_XS on 1,023 mixed-language/code positions | It is agreement with official IQ2_XS, not the original checkpoint, and uses the shipped IQ4_NL Engram rather than the BF16 table used for ISTA's card score |

ISTA's [model card](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) gives task average 94.00
for IQ1_M against 93.83 for the released base: **100.2% recovery** (IQ2_XXS: 93.52, 99.7%). The card evaluated in
llama.cpp with the checkpoint's MXFP8 Engram table upcast to BF16; the shipped IQ4_NL table was not used for those
benchmarks. This is the same distinction between shipped-file agreement and original-checkpoint fidelity.

Abyss's internal `--bench` check is another number: it scores 512 tokens against `bench/ref/<model>` on a known-good run
and reports KL near 0 as an engine check, not as the quantization's quality. See [docs/BENCH.md](docs/BENCH.md#the-quality-check)
and the full metric definitions in [docs/MODELS.md](docs/MODELS.md#how-it-is-measured).

## 🚀 Quick start

```sh
git clone https://github.com/zephel01/Abyss.git ~/llm/apps/Abyss
cd ~/llm/apps/Abyss
./setup-deepseek.sh --model qwen38 --download-model   # engine, model, pack, config, ../Abyss-tools (the size for this PC, or --quant from the table)
../Abyss-tools/abyss.sh start                         # → http://127.0.0.1:8082/
```

Windows 11: double-click `setup-deepseek.bat` (or run it with the same options, e.g. `setup-deepseek.bat --model qwen38
--download-model`), then start it with `START-ABYSS.bat --config abyss-<name>.json` (the name the setup printed).
Step by step for NVIDIA and AMD, with the known pitfalls: [docs/WINDOWS.md](docs/WINDOWS.md).

Then talk to it:

```sh
curl http://127.0.0.1:8082/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is 17*23?"}],"max_tokens":4000}'
```

Then tune the CPU lane / PCIe split for your PC once with `../Abyss-tools/abyss.sh --calibrate` (~10-15 minutes;
+12% on an RTX 4090 in [#39](https://github.com/zephel01/Abyss/issues/39)), check that it runs right with `--check`,
and measure it with `--bench --deep` ([docs/BENCH.md](docs/BENCH.md)).

<details>
<summary><b>What the setup does</b></summary>

1. checks the PC (GPU, RAM) and says whether the chosen file suits it
2. installs the Python packages into `.venv` and fetches llama.cpp's source at the pinned commit
3. compiles the engine for your GPU (`120a` on RTX 50)
4. downloads the model to `../Abyss-data` (asks first without `--download-model`) and checks every SHA-256
5. builds the pack next to the shards
6. writes `abyss-<name>.json` and `run-abyss-<name>.sh` (with the RAM tier the model card was measured with)
7. DeepSeek V4 with unsloth's file: DeepSeek's DSpark drafter, asked when the config is new (or `--dspark`)
8. creates `../Abyss-tools` — `abyss.sh start | stop | restart | status | update | build | log | models`

Every step is skipped when done, so it is safe to run again. Options: `--quant`, `--context`, `--port`, `--gpus 0,1`
(a layer split), `--backend hip` (AMD), `--nvcc` (a CUDA 12 toolkit for a V100), `--dspark` / `--no-dspark`,
`--tools-only`, and more in the [manual](docs/MANUAL.md#setup-in-one-command). Without `--quant`, the setup proposes
the PC-size file that fits this PC's VRAM + RAM (`this PC: 16 GB GPU + 62 GB RAM -> --quant 16G64G (the others: 12G32G,
24G64G)`; `--yes` takes it, a size set up before is kept, DeepSeek V4 keeps `UD-Q2_K_XL` and only names it).

</details>

### Requirements

| | |
| --- | --- |
| OS | Linux (tested on Ubuntu); Windows 11, run by users (`setup-deepseek.bat`; RTX 4090 with DeepSeek V4 Flash 0731 in [#31](https://github.com/zephel01/Abyss/issues/31), RX 7900 XT in [#5](https://github.com/zephel01/Abyss/issues/5) / [#9](https://github.com/zephel01/Abyss/issues/9), DeepSeek V4.1 in [#6](https://github.com/zephel01/Abyss/issues/6); we test on Linux); ARM64 on a DGX Spark (DGX OS) |
| GPU | NVIDIA: RTX 5090 32 GB and RTX 3090 measured, DGX Spark (GB10); a V100 (sm_70) is reported to build from source with CUDA 12.9 and run (#57: GLM-5.3-Flash IQ2_XS-32G96G on one V100 SXM2 16 GB, ctx 65536, a 25K prompt 652.9 tok/s, decode 16.3 / 14.3 tok/s at 25K; V4 Q2_K_XL on the same card 504 / 12.5, as reported in #57); on 16 GB, 1M context fits with a lighter dense overlay (`tools/dense_overlay.py`). AMD Radeon through HIP, experimental: Radeon 8060S and AI PRO R9700 (with the 8060S as its lane) run; see [docs/amd](docs/amd/README.md) |
| Memory | VRAM + RAM of about the file's size keeps every expert in memory (less works, reading from the SSD) |
| Disk | an NVMe SSD with the space below (the faster, the better when the model does not fit in memory) |
| Toolchain | CUDA 13.x (`nvcc`; 12.9 for a V100), g++, Python 3.10+; ROCm 10 on Linux, AMD's ROCm SDK 7.14 on Windows (`hipcc`, HIP 7.14 or newer) for the iGPU lane on an AMD APU or for an AMD build - ROCm 7.0-7.2 fail with current drivers; with Visual Studio 2026 (MSVC 14.51) setup patches one SDK header line for `'isgreater' cannot overload` ([docs/amd](docs/amd/README.md#windows)) |
| No compiler (trial) | without `nvcc` or a C++ compiler the setup downloads the prebuilt engine (Windows x64 / Linux x64, RTX 30 / 40 / 50); NVIDIA driver 580 or newer required, 610 or newer recommended ([MANUAL](docs/MANUAL.md#no-compiler-the-prebuilt-engine-trial)) |
| ARM / DGX Spark | aarch64 + sm_121 (GB10), CUDA 12.9 or newer (DGX OS ships CUDA 13); no x86 kernels: the Q2_0-expert packs (the canonical DeepSeek V4 pack) need AVX and do not run there, the native packs (`--native`, `iq_pack.py --fast`) do ([DGX Spark](docs/DGX-SPARK.md)) |

### Disk space

What the setup puts on the disk, per model (the pack is an index next to the GGUF: it copies no experts):

| Model | GGUF | pack | drafter (optional) |
| --- | ---: | ---: | ---: |
| Qwen3.8-Flash-Next (12G32G / 16G64G / 24G64G) | 67.5 / 86.9 / 93.7 GB | ~0.3 GB | in the GGUF (MTP) |
| Ornith-1.5-122B (16G64G / 24G64G), Qwen3.5-122B | 51.4-68.9 GB | ~0.2 GB | in the GGUF (NextN; Ornith) |
| DeepSeek V4 Flash 0731 (ours 16G64G / 32G64G / 32G96G; unsloth UD-Q2_K_XL) | 61.7 / 72.0 / 96.8; 96.8 GB | ~0.2 GB | DSpark 6.9 GB (unsloth's file only) |
| GLM-5.3-Flash (32G96G / 32G128G) | 94.1 / 127.9 GB | ~0.9 GB | - |
| DeepSeek V4.1 Flash 1017 (IQ2_XXS 132G / 139G; E256) | 275.8 / 283.0; 207.1 GB (with the Engram tables) | ~0.4 GB | DSpark (by hand, see its docs) |

Plus ~3 GB for the engine build, llama.cpp's source and the Python packages. Keep the model on an NVMe SSD; when it
does not fit in VRAM + RAM, the SSD's speed sets the decode speed.

## 🖼️ The dashboard

![The dashboard's Monitor: decode 136.8 tok/s, the bottleneck, where a token's time goes](docs/img/dashboard-monitor.png)

The browser dashboard (`http://127.0.0.1:8082/`, Monitor tab) right after a 3,000-token coding answer (v1.3.150):
Qwen3.8-Flash-Next UD-IQ3_XXS on an RTX 5090 (32 GB) + 123 GB RAM - 136.8 tok/s decode, 94.5% of the experts a token
uses found in VRAM, the rest in pinned RAM, none read from the SSD; the GPU itself is the bottleneck. The Chat tab is the chat; the same server answers the OpenAI / Anthropic APIs.

## 📊 Performance

unsloth's [DeepSeek-V4-Flash-0731-GGUF](https://huggingface.co/unsloth/DeepSeek-V4-Flash-0731-GGUF) `UD-Q2_K_XL`
(96.8 GB), RTX 5090 (32 GB, PCIe Gen4 x4, 400 W) + 123 GB RAM, no iGPU lane, Linux, Abyss v1.3.225 (median of 3;
answers through the server, prompts and the 125K row from the CLI's first run). llama.cpp (`bed0a8566`) was measured on
the earlier box (Ryzen AI Max+ 395, 94 GB RAM) with the same file, at its best settings (`-ngl 99 -ncmoe 32`):

| | Abyss | llama.cpp |
| --- | :---: | :---: |
| Decode (1,024-token answers, prose / code) | **72.8 / 67.0 tok/s** | 28–30 tok/s |
| Decode (16 swe-bench coding tasks x 3, end to end; earlier box) | **~100 tok/s** | – |
| Decode (60 swe-bench coding tasks x 5, end to end; earlier box) | **~107 tok/s** (100.5–114.5 a task, resolved 59 of 60) | – |
| Decode at a 125K-token context | **69.9 tok/s** | – |
| Prompt (8K tokens) | **1,287 tok/s** | 78 (ubatch 512) – 660 (ubatch 8192) |
| Prompt (32K tokens) | **3,051 tok/s** | – |
| Prompt (125K tokens) | **2,856 tok/s** | – |
| Start-up (weights + expert warm-up) | ~1 min | ~50 s |

All 11,008 routed experts fit in VRAM (22 GB) + pinned RAM (70 GB) — nothing is read from the SSD once warm. The pack
keeps the GGUF's Q8_0 attention (the Q5_K-attention pack, +8%, is no longer on this box). The earlier box (v1.3.16-1.3.27,
iGPU lane on, the Q5_K-attention pack, prompts from a server's second run) gave ~92–95 tok/s for the answers, ~65 at 125K,
and ~1,630–1,760 / ~3,100–3,270 / ~2,800 tok/s for 8K / 32K / 125K prompts; the llama.cpp column and the swe-bench rows
are from that box. The answers are slower now because of the missing iGPU lane and the Q8_0 attention; the 8K prompt is a
CLI first run here against a server's second run then. Those earlier numbers are in the [changelog](CHANGELOG.md) with
how they were measured.

<details>
<summary><b>Other setups measured</b></summary>

| Setup | Decode | Prompt 8K / 32K |
| --- | :---: | :---: |
| RTX 3090 (USB4 enclosure, ~3.8 GB/s) + iGPU lane | ~49 tok/s | ~690 / ~1,010 tok/s |
| RTX 5090 + RTX 3090 (layer split 33/10, `STRATA_GLM_SPLIT_KEEP=1`) + iGPU lane | ~87–90 tok/s | ~1,420–1,510 / ~2,270–2,350 tok/s |
| Radeon 8060S alone (HIP build, experts partly from the SSD) | – | 7K prompt ~150 tok/s |

A second, slower card does not beat one RTX 5090 with the iGPU lane: decode passes the cards one after the other, and
the 3090's layers (1.64x slower) cost more than the RAM-tier waits its VRAM saves. From v1.3.25 `--layer-split auto`
measures this and runs on the 5090 alone (94–95 tok/s) unless `STRATA_GLM_SPLIT_KEEP=1`; speculative decoding and
prestaging run in a split from v1.3.26 / v1.3.27.

</details>

<details>
<summary><b>AMD AI PRO R9700 with the DSpark drafter (v1.3.43)</b></summary>

AI PRO R9700 (32 GB, OCuLink PCIe Gen4 x4) in the same Ryzen AI Max+ 395 PC (94 GB RAM), UD-Q2_K_XL with the Q5_K
attention pack, through the server:

| | Without the drafter | DSpark |
| --- | :---: | :---: |
| 6 swe-bench coding tasks (sampled, end to end), no iGPU lane | 48.4 tok/s (v1.3.42) | **61.9 tok/s** |
| The same with the iGPU lane | 51.7 tok/s (v1.3.41) | **67.3 tok/s** |
| 1,024-token answers, code / prose (greedy, no iGPU lane) | 46.6–48.6 / 47.2–47.5 tok/s | **63.4–66.4 / 50.5–51.4 tok/s** |
| Prompt 8K / 16K | 850 / 978–1,028 tok/s | 799 / 977–1,000 tok/s |

The drafter proposes up to 5 tokens after each one; on these tasks 68–82% of them are accepted and a step moves
2.7–3.7 tokens (4.7 on a task that copies code). Its 6.5 GB of VRAM push the coldest ~6.5 GB of experts to the SSD
(0.01 reads a token). A window's extra column costs about what the CPU lane needs for a token's RAM-tier experts, so a
faster CPU / RAM or an iGPU lane helps more than a faster GPU. The answers and prompts without the drafter are the same
v1.3.43 build. On NVIDIA, a rented DGX Spark (v1.3.114): decode 21.0 -> 22.8 tok/s with DSpark, 78% of the drafts
accepted. Details: [the manual](docs/MANUAL.md#the-dspark-drafter-deepseek-v4-flash).

</details>

<details>
<summary><b>DeepSeek V4.1 Flash (1017)</b></summary>

The earlier box (94 GB RAM, iGPU lane), nazeshinjite's [Q2 GGUF](https://huggingface.co/nazeshinjite/DeepSeek-V4.1-Flash-1017-ds4-GGUF)
(366 GB), a 60 GB RAM tier, the model on an NVMe at 3.4 GB/s, Abyss v1.3.31:

| | Decode | Quality (KL against the unquantized 1017, top-1 agreement) |
| --- | :---: | :---: |
| Disk tail skip (`STRATA_GLM_TAIL_SKIP=3` + `_DISK=1`) | ~28 tok/s (35.9 ms a token, 8 held-out texts) | 0.241, 78.9% |
| Exact routing | 17.7 tok/s | 0.229, 79.2% |
| swe-bench, a partial run (v1.3.31: the first 35 of 60 tasks x 5, tail skip; the full 60 still owed) | 51.6 tok/s end to end, 34 of 35 resolved | (DeepSeek V4 Flash: 107.2 tok/s, 35 of 35) |

That file is no longer here. unsloth's UD-IQ2_XXS (300 GB) on the RTX 5090 + 123 GB RAM (RAM tier 98 GB, no iGPU lane,
Abyss v1.3.225, an 8K prompt + 512 tokens, median of 3, page cache not dropped): exact routing 39.8 tok/s, the disk tail
skip 50.5 tok/s, 8K prompt 515 tok/s.

Speed follows the experts read from the SSD a token: answers that read almost none run at 65–75 tok/s. The 60-task
run broke at task 35 on the 16K bug fixed in v1.3.32. Details:
[docs/deepseek41/README.md](docs/deepseek41/README.md).

</details>

<details>
<summary><b>Inkling 2 Mini</b></summary>

unsloth's [Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) `UD-Q4_K_XL` (17.6 GB), RTX 5090, all
in VRAM, no iGPU lane, 123 GB RAM, Abyss v1.3.225. Inkling's drafter does not change the answers: with `STRATA_DETERMINISTIC=1` they are bit for bit the same with and without it (checked on Inkling up to 165K; not yet so on DeepSeek V4.1, see [docs/MANUAL](docs/MANUAL.md#the-dspark-drafter-deepseek-v4-flash)). In normal use a long context (past ~64K) can vary a little from run to run, drafter or not.

| Decode (512 tokens, median of 3) | Without the drafter | DSpark drafter (`STRATA_INK_DSPARK`) |
| --- | :---: | :---: |
| Code / edits | 195.3 / 192.5 tok/s | **222.4 / 259.0 tok/s** |
| 8K context, code / edits | 189.8 / 190.0 tok/s | **247.3 / 246.4 tok/s** |
| Japanese answer text (1,024 tokens) | 193.3 tok/s | **257.6 tok/s** |
| English thinking / prose (512 tokens) | 195.6 tok/s | 193.4 tok/s |
| After a 165K prompt (1,024 tokens) | 112.1 tok/s | **129.9 tok/s** |

| Prompts | 4K | 8K | 32K | 165K | 255K |
| --- | :---: | :---: | :---: | :---: | :---: |
| tok/s | 5,912 | 7,087-7,107 | 8,345 | 5,598 | 4,896 (v1.3.191-1.3.194) |

| Quality | Inkling 2 Mini UD-Q4_K_XL | For comparison |
| --- | :---: | :---: |
| 8 graded coding tasks (llmbench) | 8 of 8 x 3, quality 84.1-84.9, 172-174 tok/s | V4.1 UD-IQ2_XXS 8 of 8, 85.7, 22.9 tok/s |
| 10 hard coding tasks | 8-9 of 10, quality 76.6-80.2 | V4.1 UD-IQ2_XXS 10 of 10, 78.8; Qwen3.8 NVFP4 8 of 10, 76.1 |
| 7-turn tool session | 21-28 calls, 0 bad names / JSON / keys | V4.1 21-27 calls |
| Japanese facts (40 questions x 3) | 593 of 666 facts (Q8_0 593) | UD-IQ3_XXS 589, UD-IQ2_XXS 552 |
| KL against llama.cpp's Q8_0 | 0.0058 (Japanese 0.0066) | UD-IQ3_XXS 0.028, UD-IQ2_XXS 0.078 |

The drafter wins where text repeats (code, edits, long contexts) and on Japanese answer text, and loses ~1% only on English thinking and prose; setup turns it on
when the drafter file is on disk (`--no-dspark` to leave it off). For 8-12 GB GPUs, UD-IQ3_XXS (11.7 GB) keeps nearly the same Japanese quality; UD-IQ2_XXS loses clearly.
From v1.3.225 the long-context decode attention runs on tensor cores (no drafter, median of 3: 128K 105.5 -> 113.8 tok/s,
165K 95.5 -> 106.3; with DSpark 165K 107.8 -> 120.8), and incoai's DFlash 2 drafter is an opt-in (faster than DSpark on
Japanese only). Conversation slots (v1.3.222) keep threads apart: a 30K thread coming back starts answering after 0.49 s
instead of 3.6 s.

</details>

## ✨ Highlights

- **A 50-280 GB MoE on one card** — DeepSeek V4 (284B) and V4.1, GLM-5.3-Flash, Qwen3.8-Flash-Next, Ornith-1.5 /
  Qwen3.5-122B: the experts spread over VRAM, pinned RAM and SSD, filled from your own usage.
- **DeepSeek V4.1 Flash too** — 384 experts a layer, shared compressed-KV slots and the Engram n-gram tables, read
  48 rows a token straight from the GGUF; the experts that do not fit stream from the SSD into VRAM as they are read.
- **~3x llama.cpp's decode speed and ~5x its prompt speed** on the same GGUF and machine (llama.cpp tuned with
  `-ncmoe`; 10x+ against its experts on the CPU; the earlier 94 GB box with the iGPU lane). Prompts at ~1,300–3,050 tok/s,
  decode at ~67–73 tok/s (v1.3.225, no iGPU lane).
- **Long contexts stay fast** — the lightning indexer and the prompt attention run on tensor cores: a 125K-token
  prompt reads at ~2,850 tok/s, and decode holds ~70 tok/s at 125K (v1.3.225).
- **An AMD APU's integrated GPU as a second lane** — on a Ryzen AI Max the Radeon iGPU computes the RAM-tier experts
  in place, for decode and for prompts (ROCm; picked at start when it is faster than the CPU).
- **Speculative decoding without a draft model** — n-gram drafts from the prompt and the answer, verified in one pass;
  the same output, +10–13% on code. On by default.
- **DeepSeek's DSpark drafter (opt-in)** — three DeepSeek V4 layers read the model's own layer 40–42 outputs and draft
  5 tokens a step, verified in windows of up to 6 tokens: +28% on swe-bench tasks on an AI PRO R9700 (48.4 → 61.9
  tok/s without an iGPU). It takes ~6.5 GB of VRAM.
- **Two SSDs without a RAID (opt-in)** — copy the model's shards to a second NVMe and `STRATA_GLM_MIRROR=<folder>`
  reads every expert from whichever drive will finish first: SSD waits −20%, and on 32 GB VRAM + 64 GB RAM DeepSeek
  V4.1 UD-IQ2_XXS decodes 21% faster even with the second drive on USB4 at half the speed ([SSD2](docs/SSD2.md)).
- **Uncensoring at run time (opt-in)** — `--uncensor <file>` takes the refusal direction out of every residual write
  while it runs, switchable per request; `--abl-build` makes the 16-82 KB file from public prompt sets. V4.1 / V4 /
  GLM-5.3-Flash: harmful prompts refused 85-88% → 3-8%, text KL 0.013-0.053; Qwen4-35B-A3B with a direction a layer
  (v1.3.249) 91.4% → 7.4%, text KL 0.032-0.075 ([UNCENSOR](docs/UNCENSOR.md#a-direction-a-layer)).
- **Checked against llama.cpp** — same next-token accuracy over 3,000 tokens (KL 0.009).
- **Full DeepSeek V4 / V4.1 attention** — sliding window, CSA/HCA compressed KV (V4.1: four shared slots and candidate
  blocks past 16K), the lightning indexer's top-512, sinks.
- **Thinking and tool calls** — reasoning levels `none` / `low` / `high` / `max`, DeepSeek's DSML tool calls, parallel calls.
- **OpenAI and Anthropic APIs** plus a browser dashboard with a live view of the expert tiers.
- **Abyss Terminal** — `./abyss.sh --terminal`: decode / prompt tok/s, where a token's time goes with `--bench`'s
  verdict, GPUs, memory and requests in the terminal, for this PC's server or another's; it starts, stops and switches
  models and leaves the server running when it closes ([MANUAL](docs/MANUAL.md#abyss-terminal-abysssh---terminal)).
- **Several GPUs, AMD, V100** — a layer split across NVIDIA cards (Qwen3.8-Flash-Next too, from v1.3.109), an
  experimental HIP build for Radeon, and an sm_70 build with CUDA 12.
- **NVIDIA DGX Spark (v1.3.113)** — the GB10's ARM CPU and unified memory: an aarch64 + sm_121 build, one memory
  budget for the expert pool and the RAM tier; Qwen3.8-Flash-Next at 47 tok/s with its MTP drafter
  ([DGX Spark](docs/DGX-SPARK.md)).
- **One-command setup** — engine, model, pack, config and the `Abyss-tools` helper scripts.
- **EXL3 quants (GLM-5.3-Flash, experimental)** — exllamav3's trellis quants read in place: turboderp's sc_2.10bpw
  predicts text better than Maya-S-v2 at 8 GB less (nll 1.59 vs 1.63), decoding at ~80% of its speed on an APU lane (v1.3.36); the
  installer says which suits your PC ([EXL3](docs/exl3/README.md)).

## 📦 Supported models

Where a row below quotes a model card, its value is labelled **card**; an **Abyss** value is our local probe. They are
not interchangeable; see [Quality and fidelity](#quality-fidelity).

| Model | GGUF / quant | Size | Status |
| --- | --- | ---: | --- |
| DeepSeek V4 Flash 0731 | unsloth [UD-Q2_K_XL](https://huggingface.co/unsloth/DeepSeek-V4-Flash-0731-GGUF) (the setup's default) | 96.8 GB | measured, swe-bench 59 of 60 resolved |
| | our [IQ2_M-32G96G](https://huggingface.co/zephel01/DeepSeek-V4-Flash-0731-IQ2_M-32G96G-GGUF) / [IQ2_XXS-32G64G](https://huggingface.co/zephel01/DeepSeek-V4-Flash-0731-IQ2_XXS-32G64G-GGUF) / [IQ1_S-16G64G](https://huggingface.co/zephel01/DeepSeek-V4-Flash-0731-IQ1_S-16G64G-GGUF) (LDLQ, BETA, 2026-11-08) | 96.8 / 72.0 / 61.7 GB | measured on an RTX 5090: 32G96G KL 0.150 (UD-Q2_K_XL 0.186), 69.1 tok/s at 4K without the DSpark drafter |
| | huihui-ai's abliterated Q2, antirez's deepseek-v4-gguf (`--compat-bf16`) | ~83 GB | runs (KL 0.0075 against llama.cpp) |
| | unsloth's other quants with these expert types: IQ1_S-IQ4_XS, Q2_K-Q6_K, MXFP4 | | should run, untested |
| | DeepSeek's DSpark drafter for it, bleysg's [GGUF](https://huggingface.co/bleysg/DeepSeek-V4-Flash-DSpark-drafter-GGUF) (`--dspark`, v1.3.43) | 6.9 GB | measured on an AI PRO R9700 (swe-bench +28%); on a DGX Spark decode 21.0 -> 22.8 tok/s, 78% of the drafts accepted (v1.3.114) |
| DeepSeek V4.1 Flash 1017 | unsloth [UD-IQ2_XXS](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF), re-uploaded 2026-10-28 (the pick for quality) | 300 GB | measured on an AI PRO R9700: KL 0.141 (old file 0.188), swe-bench 8 tasks 33.9 tok/s on 32 GB + 96 GB, 29.5 on 32 GB + 64 GB ([which file](docs/deepseek41/README.md#ggufs-that-load)) |
| | unsloth [UD-IQ1_M](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF), re-uploaded 2026-10-28 (the pick for speed) | 250 GB | measured the same way: KL 0.199 (old 0.270), **40.6 tok/s** on 32 GB + 96 GB, 30.5 on 32 GB + 64 GB |
| | our [DeepSeek-V4.1-Flash-1017-IQ2_XXS-32G96G](https://huggingface.co/zephel01/DeepSeek-V4.1-Flash-1017-IQ2_XXS-32G96G-GGUF) (132G / 139G) for a 32 GB GPU + 96 GB RAM (BETA, 2026-11-02; reports welcome) | 275.8 / 283.0 GB | measured on an RTX 5090 + 96 GB: KL 0.194 / 0.182, swe 3 tasks 67.5 / 57.9 tok/s (UD-IQ1_M 71.8), 10 hard tasks 10/10 both; `--uncensor` OK ([details](docs/deepseek41/README.md#ggufs-that-load)) |
| | our [DeepSeek-V4.1-Flash-1017-E256-IQ2_XXS-32G96G](https://huggingface.co/zephel01/DeepSeek-V4.1-Flash-1017-E256-IQ2_XXS-32G96G-GGUF): 256 of 384 experts, general-purpose (not code-only) (BETA, 2026-11-03; reports welcome) | 207.1 GB | measured on an RTX 5090 + 96 GB: KL 0.383, swe 3 tasks **87.0 tok/s**, 10 hard tasks 8/10, 32K prompt 1,833 tok/s, Japanese / tools / needles OK; llama.cpp OK ([details](docs/deepseek41/README.md#ggufs-that-load)) |
| | nazeshinjite [Q2](https://huggingface.co/nazeshinjite/DeepSeek-V4.1-Flash-1017-ds4-GGUF) | 366 GB | measured, swe-bench 34 of 35 (a partial run, v1.3.31: the first 35 of 60 tasks; the full run is still owed) |
| | unsloth [UD-IQ1_S](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) (re-uploaded 2026-10-28) | 233 GB | measured: runs, not recommended (KL 0.257; old file 0.36) |
| | mrfakename Q2_K; Lucebox dense + Engram with mrfakename's experts (a hybrid) | 247 / 201 GB | runs: low quality alone / the most accurate, slow |
| | unsloth's other quants, Project Maya's Maya-S | 178-508 GB | same layout as UD-IQ1_S, untested |
| | ISTA-DASLab [GSQ-RCO](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF) IQ2_XXS (`--model v41-gsq`, v1.3.291; `--quant IQ1_M / IQ2_XS`; the Engram table as a separate GGUF) | 249 GB (138 + the Engram table) | measured on an RTX 5090 + 60 GB RAM: decode 61 tok/s (our 132G 54), a 3.6K prompt 379 tok/s (342); review 84% (132G 87%), MMLU 84.4% (86.0%) - the speed pick. KL 0.31 on an AI PRO R9700 ([docs](docs/deepseek41/README.md)) |
| | ISTA-DASLab [GSQ-RCO Coder](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF) IQ2_XXS (`--model v41-coder`, v1.3.291; 192 of 384 experts, kept for code and agents) | 183 GB (72 + the same Engram table, linked when there) | measured: decode 72 tok/s, a 3.6K prompt 1,047 tok/s; code 30/30, math 49/50, but MMLU 77.4% and Japanese QA 3/10 - English code and agents only |
| | the Lucebox DSpark drafter, DeepSeek-V4.1-Flash-1017-DSpark-draft-Q2K-Q4K.gguf (`STRATA_DS4_DSPARK=<file>`, v1.3.53) | 4.9 GB | measured on an AI PRO R9700: swe-bench +16%, no gain on a ~3.4 GB/s SSD |
| | orcarouter's abliterated [Mix-256G](https://huggingface.co/orcarouter/DeepSeek-V4.1-Flash-1017-abliterated-GGUF) (uncensored; its Engram shard is byte for byte unsloth's UD-IQ1_S shard 5) | 236 GB + Engram | measured on an AI PRO R9700: KL 0.083 (the best V4.1 measured), swe-bench 8 tasks 22.4 tok/s with the tail skip (SSD-bound on 94 GB of RAM) |
| DeepSeek V4.1 Flash 1214 (BETA, v1.3.266) | zephel01's own [LDLQ 132G / 139G](https://huggingface.co/zephel01/DeepSeek-V4.1-Flash-1214-IQ2_XXS-32G96G-GGUF), made from DeepSeek's weights (`--model v41-1214`, v1.3.268; `--quant 139G`) | 276 / 283 GB (141 / 148 + the Engram table) | runs: the same checks, 41-60 / 35-58 tok/s decode; KL 0.196 / 0.182, the best measured ([docs](docs/deepseek41/README.md)) |
| | AtomicChat [GSQ-RCO IQ1_M](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) (`--model v41-1214-gsq`; `--quant IQ2_XXS / IQ2_XS / Q2_K-Fast`) | 231 GB (121 + the Engram table on the SSD) | runs: RTX 5090 + 121 GB, the drafter on: Japanese, code, parallel tool calls, the 8K needle; 52-60 tok/s decode; KL 0.340 (unsloth UD-IQ1_M 0.197, [docs](docs/deepseek41/README.md)) |
| | ISTA-DASLab [GSQ-RCO IQ1_M / IQ2_XXS](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) (`--model v41-1214-ista-gsq`; `--quant IQ2_XXS`) | 232 / 249 GB (121 / 139 + the shared Engram table) | **card:** task recovery 100.2% (IQ1_M) / 99.7% (IQ2_XXS) vs base on AIME25 / GPQA-Diamond / LiveCodeBench v6 (BF16 Engram evaluation, not the shipped IQ4_NL table). **Abyss:** RX 9070 XT 16 GB + 93 GiB PC, 64 GB pinned RAM tier, mirrored + tuned + vision setup: IQ1_M 29.9 tok/s decode (26.9 thinking), 1,226 tok/s on a 5.9K prompt at 256K; IQ2_XXS 28.0 / 25.2 and 914 tok/s; 512K/1M work too. Local 1,023-position probe vs official IQ2_XS: IQ1_M KL 0.214 / same top 83.97%; IQ2_XXS KL 0.173 / 84.07% (agreement, not checkpoint fidelity) ([docs](docs/deepseek41/README.md#ista-daslab-1214-gsq-rco)) |
| | the Lucebox 1214 DSpark drafter, DeepSeek-V4.1-Flash-1214-DSpark-draft-Q2K-Q4K.gguf (`--dspark`) | 4.9 GB | runs (drafts accepted 73-83%) |
| | unsloth [UD-IQ1_M](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) (`--model v41-1214-ud`, v1.3.267; `--quant UD-IQ1_S / UD-IQ2_XXS`) | 250 GB (140 + the Engram table) | runs: the same checks, 51.6 tok/s decode; KL 0.197 ([docs](docs/deepseek41/README.md)) |
| | orcarouter [abliterated Mix-128G](https://huggingface.co/orcarouter/DeepSeek-V4.1-Flash-1214-abliterated-GGUF) (`--model v41-1214-abl`, v1.3.267; gated, refusals removed) | 225 GB (114 + the Engram table) | runs: the same checks, 48-70 tok/s decode; the card measures KL 0.437 vs its unquantized model - for trying, not relying on |
| | huihui-ai [abliterated UD-IQ1_M](https://huggingface.co/huihui-ai/Huihui-DeepSeek-V4.1-Flash-1214-GGUF) (`--model v41-1214-huihui`, v1.3.289; `--quant UD-IQ1_S`; unsloth's with layers 8-28 abliterated) | 250 GB (140 + the Engram table; 151 GB of it unsloth's own files, linked when there) | runs: JailbreakBench refused 1.2%, MMLU 86.4% (unsloth 85.6%), KL 0.200 (unsloth 0.197), 47 tok/s decode ([docs](docs/deepseek41/README.md)) |
| | AtomicChat [Uncensored GSQ-RCO IQ1_M](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF) (`--model v41-1214-gsq-unc`, v1.3.294; `--quant IQ2_XXS / IQ2_XS / Q2_K-Fast`; `v41-1214-gsq` with a refusal edit merged by its maker) | 231 GB (121 + the Engram table; 111 GB of it `v41-1214-gsq`'s own files, linked when there) | runs: JailbreakBench refused 9.9% (plain GSQ-RCO 91.4%, huihui-ai 1.2%), MMLU 84.2% (84.6%), KL 0.346 (0.340), 55 tok/s decode ([docs](docs/deepseek41/README.md)) |
| | [GSQ-RCO IQ1_M](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) with huihui-ai's [abliterated layers 8-28](https://huggingface.co/huihui-ai/Huihui-DeepSeek-V4.1-Flash-1214-GGUF) (`--model v41-1214-gsq-hh`, v1.3.294; the setup puts their 5.4 GB patch over `v41-1214-gsq`'s files, 42 tensors) | 231 GB (121 + the Engram table); with `v41-1214-gsq` there 5.4 GB to download, 102 GB more on the disk | runs: JailbreakBench refused 0% (0 of 81), MMLU 84.0% (plain 84.6%), KL 0.342 (0.340), 54 tok/s decode ([docs](docs/deepseek41/README.md)) |
| | AtomicChat [Atomic-IQ2_XXS](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF) (`--model v41-1214-atomic`, v1.3.272; `--quant AD-IQ1_M`) | 214 GB (149 + the Engram table) | runs (started, answered the 100 review items) |
| | peasantsmith [Maya-XS](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF) (`--model v41-1214-maya`, v1.3.272; `--quant Maya-S`) | 278 GB (117 + the Engram table) | runs (the same) |
| | uncensoring the 1017 / 1214 (`--uncensor`, v1.3.272): the run-time edits in `data/abl/` | 82 KB each | 1214 132G: refusals 82.7% -> 3.7%, MMLU 86.4 -> 85.4% ([docs](docs/deepseek41/README.md)) |
| | **for review / verification work the 1017 is the safer pick** (v1.3.272) | | 1214 misses more errors and thinks ~30% less, in every quant ([docs](docs/deepseek41/README.md)) |
| | unsloth (other quants), AtomicChat (AD / Atomic / Uncensored), ggml-org 1214 GGUFs | 213-515 GB | the engine reads them (checked from their headers, not run; by hand); unsloth's BF16 / UD-Q8_K_XL Engram tables and Lucebox's ROCMFP experts not ([docs](docs/deepseek41/README.md)) |
| | Aikimi's [Abliterated JP UD-Q4_K_XL / UD-Q3_K_XL](https://huggingface.co/Aikimi/Inkling-2-Mini-Abliterated-JP-GGUF), huihui-ai's abliterated one tuned for Japanese by its maker, a test version (`--model inkling2mini-jp`, `--quant UD-Q3_K_XL`; v1.3.241) | 17.6 / 13.6 GB | measured the same way: decode 194.9 / 194.9 and 201.2 / 201.4 tok/s (code / Japanese); Japanese answers in Japanese with the setup's sampling ([MANUAL](docs/MANUAL.md)) |
| | Jackrong's [DSFlash Q4_K_M / Q6_K](https://huggingface.co/Jackrong/Inkling-2-Mini-DSFlash-GGUF), fine-tuned on DeepSeek V4.1 Flash's reasoning, experimental (`--model inkling2mini-dsflash`, `--quant Q6_K`; v1.3.242) | 17.5 / 23.5 GB | measured the same way: decode 215.5 / 215.3 and 181.4 / 183.3 tok/s (code / Japanese); Japanese answers in Japanese after a thinking part with its card's sampling ([MANUAL](docs/MANUAL.md)) |
| | mrfakename's abliteration edit (`STRATA_GLM_ABL`, or an overlay with `tools/dense_overlay.py --abl`) | 43 KB | measured: refusals 12 of 16 -> 0, KL +0.002 ([UNCENSOR](docs/UNCENSOR.md)) |
| Qwen4-35B-A3B (Qwen4-MoE, `qwen4exp`, an n-gram (PLE) table; beta, images too (NVIDIA); [MANUAL](docs/MANUAL.md#qwen4-35b-a3b-beta)) | unsloth [UD-Q4_K_XL / UD-IQ2_XXS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (shard 1 + the 11.5 GB table from its engram/ folder; `--model qwen4-35b`, `--quant UD-IQ2_XXS`) | 24.7 / 11.9 GB + 11.5 GB table | measured on an RTX 5090 (all in VRAM, 4K prompt, 512 tokens, greedy, median of 3): decode 220.9 / 240.5 tok/s, ~25 / ~12 GB of VRAM; the table is read from the SSD, not VRAM. RadixArk's DFlash 2 drafter (v1.3.246), set up by default where it fits (NVIDIA): code 232.7 -> 374.1 / 250.5 -> 311.4 tok/s, a 4K English prompt +19.5% / +7.4%, Japanese -2.8% / -1.4% (v1.3.248: +0.7% / +1.0% against n-gram), the same tokens. The MTP block in the files (v1.3.250, `STRATA_Q4X_MTP=1`, setup's default for UD-IQ2_XXS): Japanese 264.9 / 277.1, after a 4K prompt 246.5 / 296.3, code 317.9 / 301.3 tok/s (DFlash 2: 226.4 / 246.8, 225.0 / 259.5, 359.4 / 289.8; median of 5) |
| | ggml-org [Q4_K_M / Q8_0](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF), three shards with the table inside (`--model qwen4-35b-ggml`, `--quant Q8_0`) | 32.9 / 49.0 GB | Q4_K_M 222.0 tok/s, ~23 GB of VRAM (measured the same way on the earlier one-file upload) |
| | Blackfrost-AI's [Dark-Frost-35B UD-IQ4_XS](https://huggingface.co/Blackfrost-AI/Dark-Frost-35B-GGUF), an experimental derivative with layer 1's PLE bridge retuned (agree to the repo's terms on Hugging Face first; `--model dark-frost-35b`; v1.3.259) | 20.5 GB + 11.5 GB table | measured on an RTX 5090 (32K, 512 greedy tokens, mean of 2): code n-gram 260.2 / MTP 356.1 / DFlash 2 339.7 tok/s, Japanese 256.1 / 280.0 / 260.3, ~24 GB of VRAM; setup writes its MTP block (Qwen's 12-07 one) |
| | pentacoxian-dev's [LangCohesive v3.7 Q4_K_M-Pro](https://huggingface.co/pentacoxian-dev/Qwen4-35B-A3B-LangCohesive-v3.7-GGUF), edited for answers that stay in the asked language, one file with the table inside (`--model langcohesive-35b`; v1.3.259) | 36.6 GB | measured the same way: code n-gram 282.6 / MTP 330.0 / DFlash 2 371.6 tok/s, Japanese 272.7 / 284.4 / 276.8, ~26 GB of VRAM; setup writes DFlash 2 |
| | ISTA-DASLab's [GSQ-RCO IQ3_XXS / IQ2_S / IQ3_S](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF), shard 1 + the repo's 21.8 GB Q8_0 n-gram table (`--model qwen4-35b-gsq`, `--quant IQ2_S` / `IQ3_S`; v1.3.260) | 15.5 / 13.4 / 16.6 GB + 21.8 GB table | measured the same way, n-gram / MTP / DFlash 2: IQ3_XXS code 286.6 / 383.1 / 381.2 tok/s, Japanese 279.4 / 296.4 / 290.7, ~19 GB of VRAM; IQ2_S code 300.4 / 398.2 / 410.7, Japanese 288.2 / 309.6 / 307.1, ~17 GB; IQ3_S code 281.6 / 337.4 / 312.1, Japanese 276.9 / 301.1 / 295.6, ~20 GB; setup writes MTP |
| | skillbridge's [Qwen4-35B-A3B-ja-clean](https://huggingface.co/satost112/Qwen4-35B-A3B-ja-clean), 17 tensors retrained so that Japanese answers stay Japanese, written over unsloth's UD-Q4_K_XL / UD-IQ2_XXS (`--model qwen4-35b-ja`, `--quant UD-IQ2_XXS`; v1.3.261) | 24.8 / 12.1 GB + 11.5 GB table | simplified Chinese in Japanese answers 44.0% -> 0.7% (skillbridge's 300 dev questions); n-gram / MTP / DFlash 2: code 257.5 / 342.5 / 333.6 tok/s, Japanese 253.8 / 266.4 / 261.2, ~28 GB of VRAM (IQ2_XXS ~16 GB); setup writes MTP and `ja-auto` |
| | AtomicChat's [Qwen4-35B-A3B-Uncensored](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF), refusals edited out by its maker, AD-IQ4_XS with its Repair LoRA merged (`--model qwen4-35b-unc`, `--quant AD-IQ3_S` / `AD-IQ2_XXS` / `AD-Q4_K_M`, `--no-repair`; v1.3.264) | 22.6 / 19.6 / 11.6 / 24.5 GB + table 11.5-14.1 GB | KL against llama.cpp 0.023-0.037 (AD-IQ2_XXS 0.061); n-gram / MTP: code 262.9 / 300.0 tok/s, Japanese 260.1 / 267.2, ~26 GB of VRAM (AD-IQ2_XXS ~16 GB) |
| | RadixArk's [NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) checkpoint (safetensors for SGLang / vLLM), converted by `tools/q4_nvfp4_convert.py --dense=q8_0` (the experts' FP4 codes moved, not quantized again; v1.3.249) | 22.0 GB + 20.5 GB FP8 table | measured on an RTX 5090 (512 greedy tokens, decode, n-gram drafts): held to 16 GB, after a 4K prompt 128.4 tok/s against UD-Q4_K_XL's 101.3 (median of 3); at 32 GB slower than UD-Q4_K_XL (Japanese 210.1 vs 222.7, median of 5) and further from Q8_0 (KL 0.072 vs 0.047) ([MANUAL](docs/MANUAL.md#qwen4-35b-a3b-beta)) |
| Ornith-1.5-122B (Qwen3.5-MoE, [docs/ornith](docs/ornith/README.md)) | unsloth [UD-Q4_K_XL](https://huggingface.co/unsloth/Ornith-1.5-122B-GGUF) (v1.3.46) | 79.7 GB | measured on an AI PRO R9700: 42 tok/s, KL 0.024 against llama.cpp; on NVIDIA see our files below |
| | our [Ornith-1.5-122B-IQ3_XXS-16G64G](https://huggingface.co/zephel01/Ornith-1.5-122B-IQ3_XXS-16G64G-GGUF) for a 16 GB GPU + 64 GB RAM | 51.7 GB | measured (VRAM capped at 16 GB, no iGPU lane): 42.6 tok/s with its NextN drafter, swe-bench 56 of 60 resolved (UD-Q4_K_XL 54); RTX 5090 with the config `--model ornith` writes: decode 116 tok/s, 75% of the NextN drafts accepted (v1.3.100) |
| | unsloth [UD-IQ3_XXS](https://huggingface.co/unsloth/Ornith-1.5-122B-GGUF) | 49.5 GB | measured the same way: the quality of our 16G64G (KL 0.140 vs 0.138), ~3% faster |
| | our [Ornith-1.5-122B-IQ4_XS-24G64G](https://huggingface.co/zephel01/Ornith-1.5-122B-IQ4_XS-24G64G-GGUF) for a 24-32 GB GPU + 64 GB RAM (BETA, 2026-11-08) | 68.9 GB | measured on an RTX 5090 capped at 24 GB + a 64 GB RAM setup: decode 52.4 tok/s with its NextN drafter (63.8 at 32 GB), 8K prompt 1,594 tok/s, no SSD waits |
| Qwen3.5-122B-A10B (Qwen3.5-MoE, Ornith's layout) | our [Qwen3.5-122B-A10B-IQ3_XXS-16G64G](https://huggingface.co/zephel01/Qwen3.5-122B-A10B-IQ3_XXS-16G64G-GGUF) for a 16 GB GPU + 64 GB RAM | 51.4 GB | measured: KL 0.035, 41.2 tok/s, swe-bench 53 of 60 resolved |
| Qwen3.8-35B-A3B Distill (Qwen3.5-MoE, a small Ornith layout) | empero-ai [Q4_K_M](https://huggingface.co/empero-ai/Qwen3.8-35B-A3B-Distill-GGUF) (v1.3.92) | 21.7 GB | measured on an RTX 5090: swe-bench 3 tasks 399 tok/s with its NextN drafter (85% of drafts accepted); VRAM capped at 16 GB: 297 tok/s |
| Qwen3.8-27B (dense Qwen3.5, `qwen35`; [MANUAL](docs/MANUAL.md#qwen38-27b-dense)) | unsloth [UD-Q4_K_XL](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) (v1.3.138) | 17.7 GB | measured on an RTX 5090: KL 0.0025 against llama.cpp, decode 131.6 tok/s with its NextN drafter (82% of drafts accepted), 72.7 without (llama.cpp 72.1) with the whole file in VRAM (24 GB+); from v1.3.140 also 12-20 GB GPUs + 32 GB RAM (FFN rows in RAM, computed on the CPU), from v1.3.142 8 GB (8K): 16 GB 71.0 tok/s with the drafter, 45.2 without (llama.cpp 38.4); 12 GB 28.4 / 14.1 (llama.cpp 13.9); 8 GB 15.5 / 8.4 (llama.cpp 8.0); v1.3.171: z-lab's DFlash 2 drafter beside the NextN block where it fits (24 GB+), code +22-25%, reasoning +20-24% at 128K |
| | orcarouter's [OrcaCyber-Nano-1.0](https://huggingface.co/orcarouter/OrcaCyber-Nano-1.0) Mix-13G / Mix-15.7G, Qwen3.8-27B for defensive security work, with its own DFlash 2 drafter and image encoder (`--model orcacyber-nano`; v1.3.234) | 13.0 / 15.7 GB | measured on an RTX 5090 (all in VRAM, 32K), Mix-13G: decode 177.3 tok/s on code, 128.9 on Japanese prose (19.4 GB); with its drafter 193.2 on code (+9%, the same output; 21.8 GB). Mix-15.7G not measured ([MANUAL](docs/MANUAL.md)) |
| | orcarouter's [OrcaSAQ-2-Cyber-27B-Uncensored](https://huggingface.co/orcarouter/OrcaSAQ-2-Cyber-27B-Uncensored-GGUF), Qwen3.8-27B with refusals removed by its maker, text only (`--model orcasaq2-cyber-unc`; v1.3.234) | 15.7 GB | measured on an RTX 5090 (all in VRAM, 32K): decode 181.4 tok/s on code, 123.8 on Japanese prose (20.9 GB) ([MANUAL](docs/MANUAL.md)) |
| | philbert440's [Qwen3.8-27B-Uncensored-Cyber](https://huggingface.co/philbert440/Qwen3.8-27B-Uncensored-Cyber-GGUF) Q4_K_M / Q8_0, Qwen3.8-27B with refusals removed by its maker, tuned for security work, text only (`--model qwen38-27b-cyber`, `--quant Q8_0`; v1.3.243) | 19.0 / 28.6 GB | measured on an RTX 5090 (all in VRAM, 32K, 512 tokens, greedy): decode 73.3 / 71.9 and 55.6 / 56.5 tok/s (code / Japanese); from v1.3.244 with the repo's separate NextN file (1.68 GB, 71-74% accepted, the same output) 102.8 / 116.0 and 79.2 / 93.1. On Abyss's 30-question security set 30 of 30, no refusals, but it thinks long (5,003 tokens on average, 5 answers ran to 8K) ([MANUAL](docs/MANUAL.md)) |
| Cyber-Tiel-Coder-35B-A3B (Qwen3.5-MoE, a fine-tune of an abliterated Ornith-1.5-35B-A3B) | peculiar-ragdoll's [UD-Q4_K_XL / UD-IQ3_XXS](https://huggingface.co/peculiar-ragdoll/Cyber-Tiel-Coder-35B-A3B-GGUF-MTP), for security work and coding (`--model cyber-tiel-35b`, `--quant UD-IQ3_XXS`; v1.3.243) | 22.7 / 13.6 GB | measured on an RTX 5090 (all in VRAM, 32K, 512 tokens, greedy): decode 344.6 / 326.6 and 362.9 / 317.5 tok/s (code / Japanese) with its NextN drafter (81% accepted). Abyss's 30-question security set: 30 of 30, no refusals ([MANUAL](docs/MANUAL.md)) |
| Cyber-Ornith-1.5-9B-OBLITERATED (dense Qwen3.5) | mradermacher's [i1-Q4_K_M / i1-Q6_K](https://huggingface.co/mradermacher/Cyber-Ornith-1.5-9B-OBLITERATED-i1-GGUF), Ornith-1.5-9B with refusals removed by its maker, for security work (`--model cyber-ornith-9b`, `--quant i1-Q6_K`; v1.3.243) | 5.6 / 7.4 GB | measured on an RTX 5090 (32K, 512 tokens, greedy): decode 221.6 / 240.5 and 178.9 / 207.6 tok/s (code / Japanese), 11.0 / 12.4 GB. Abyss's 30-question security set: 24 of 30 (CWE named in 7 of 12 code reviews), no refusals ([MANUAL](docs/MANUAL.md)) |
| Ternary Bonsai 2.5 27B (ternary Qwen3.8-27B, `qwen35` with Hadamard-rotated weights; beta; [MANUAL](docs/MANUAL.md#ternary-bonsai-25-27b-beta)) | prism-ml [PTQ1_0 (with MTP) / Q2_0](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) | 6.2 / 7.7 GB | measured on an RTX 5090 (4K prompt + 512 tokens, median of 3): decode 185.3 tok/s with the file's MTP block (82% accepted), 125.5 without (Q2_0 130.6); prompts 3,162 tok/s; the two files give the same logits. All in VRAM from an 8 GB GPU (8K; 12 GB: 64K, 16 GB: 128K): capped at 8 GB 178.6 tok/s, where UD-Q4_K_XL gives 15.6. KL against Qwen3.8-27B Q8_0 0.405 (a fine-tuned ternary model; the card reports near-FP16 task scores). The card's own runtime: ~163-174 / 305 tok/s |
| Loyal 6GB (LoyalAI's ternary Qwen3.8-27B, TQ1_0 with the signs after the Hadamard; beta; [MANUAL](docs/MANUAL.md#loyal-6gb-beta)) | LoyalAI [loyal-6gb](https://huggingface.co/LoyalAI/loyal-6gb) (the setup rewrites it as PTQ1_0, the same values) | 6.2 GB | measured on an RTX 5090 (4K prompt + 512 tokens, median of 3): decode 144.1 tok/s with Qwen3.8-27B's NextN block (66% accepted; the file has none), 120.9 without; prompts 3,734 tok/s. All in VRAM from an 8 GB GPU (8K; 16 GB: 128K). Prompt path against token path KL 0.00023 |
| Loyal 6GB CHiPS-Abliterated (Kujirachan's Loyal 6GB with refusals reduced, a preview; beta; [MANUAL](docs/MANUAL.md#loyal-6gb-chips-abliterated-beta)) | Kujirachan [same-size / Q8_0-edits](https://huggingface.co/Kujirachan/Loyal-6GB-CHiPS-Abliterated-GGUF) (`--model loyal6gb-chips`, `--quant Q8_0-edits`) | 6.2 / 6.4 GB | measured on an RTX 5090 (4K prompt + 512 tokens, median of 3, 8K context, beside the original's 176.2): decode 183.7 / 180.8 tok/s with Qwen3.8-27B's NextN block; KL against the original 0.0142 / 0.0075. All in VRAM from an 8 GB GPU, as Loyal 6GB |
| Qwen3.5-9B QSA (dense Qwen3.5 with a QSA indexer, `qwen35`; [MANUAL](docs/MANUAL.md#qwen35-9b-qsa)) | our [Qwen3.5-9B-QSA](https://huggingface.co/zephel01/Qwen3.5-9B-QSA-GGUF) Q4_K_M / Q8_0 (BETA, v1.3.162; setup v1.3.163) | 5.9 / 9.9 GB | measured on an RTX 5090, Q4_K_M, 128K prompt: decode 240 tok/s with its NextN drafter (132 dense), nll within +2% of dense on 6 of 8 held-out samples (Japanese +3.1%), needle at 125K 4/4; GPU memory 11.2 / 12.4 / 14.9 GB at 32K / 64K / 128K, 10.7 GB capped at 11 GB |
| Ornith-1.5-9B QSA (dense Qwen3.5 layout with a QSA indexer, `qwen35`; [MANUAL](docs/MANUAL.md#ornith-15-9b-qsa)) | our [Ornith-1.5-9B-QSA](https://huggingface.co/zephel01/Ornith-1.5-9B-QSA-GGUF) Q4_K_M / Q8_0 (BETA, setup v1.3.166) | 5.9 / 9.9 GB | measured on an RTX 5090, Q4_K_M, 128K prompt: decode 215 tok/s with its NextN drafter (138 dense), KL vs dense 0.141, needle at 125K 4/4; GPU memory 11.2 / 12.4 / 14.9 GB at 32K / 64K / 128K (the 11 GB cap was measured on Qwen3.5-9B QSA, same shapes) |
| MiMo-V2.6-Distill-Qwen-9B (Xiaomi's SFT of Qwen3.5-9B, `qwen35`; [MANUAL](docs/MANUAL.md#mimo-v26-distill-qwen-9b)) | bartowski [Q4_K_M / Q8_0](https://huggingface.co/bartowski/MiMo-V2.6-Distill-Qwen-9B-GGUF) (v1.3.168) | 5.8 / 9.5 GB | measured on an RTX 5090, Q4_K_M: decode 217 / 186 tok/s at 4K / 32K with n-gram drafts, 273 / 228 with Qwen3.5-9B's NextN block (76-78% accepted; the files have none); GPU memory 11.2 / 14.3 GB at 32K / 128K |
| MiMo-V2.6-Distill-Qwen-9B QSA (MiMo with Qwen3.5-9B QSA's indexer, `qwen35`; [MANUAL](docs/MANUAL.md#mimo-v26-distill-qwen-9b-qsa)) | our [MiMo-V2.6-Distill-Qwen-9B-QSA](https://huggingface.co/zephel01/MiMo-V2.6-Distill-Qwen-9B-QSA-GGUF) Q4_K_M / Q8_0 (BETA, v1.3.170) | 5.9 / 9.6 GB | measured on an RTX 5090, Q4_K_M, 128K prompt: decode 208 tok/s with Qwen3.5-9B's NextN block (126 dense), KL vs dense 0.124 (Q8_0 0.105), needle at 125K 4/4; GPU memory 11.7 / 15.4 GB at 32K / 128K uncapped, 128K at full speed capped at 12 GB |
| SenseNova-Loop-9B (a looped Qwen3.5-9B with two-stream mHC, `sensenova_loop`; [MANUAL](docs/MANUAL.md#sensenova-loop-9b)) | guideboardlabs [Q4_K_M / Q3_K_M / Q4_0 / Q8_0](https://huggingface.co/guideboardlabs/SenseNova-Loop-9B-GGUF) (v1.3.169) | 5.6 / 4.6 / 5.3 / 9.5 GB | measured on an RTX 5090: KL against the model's llama.cpp fork 0.005-0.009 (Q4_K_M; Q3_K_M / Q4_0 / Q8_0 0.0002-0.004), decode 102 / 97 / 63 tok/s at 4K / 32K / 128K with n-gram drafts (Q4_K_M; no NextN block), prompts 5,120 / 5,045 / 3,553 tok/s; GPU memory 8.4 / 10.2 / 13.8 GB at 32K / 64K / 128K capped at 10 / 12 / 14 GB |
| Laguna-S-2.1 (poolside, `laguna`; [docs/laguna](docs/laguna/README.md)) | unsloth [UD-IQ4_XS](https://huggingface.co/unsloth/Laguna-S-2.1-GGUF) (v1.3.140) | 58 GB | measured on an RTX 5090 (no iGPU): KL 0.024 against llama.cpp (its own CPU vs CUDA: 0.024), decode 42.5 / 50.9 / 60.6 tok/s at 16 / 24 / 32 GB with the n-gram drafts (v1.3.142; llama.cpp 32.0 / 38.1 / 43.2), prompts 859 / 1,005 / 1,174 (llama.cpp 318 / 391 / 470); no NextN drafter |
| Qwen3.8-Flash-Next (qwen4exp, [docs/qwen38](docs/qwen38/README.md)) | orcarouter's [Uncensored IQ3_XXS](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF) on the fast path (v1.3.74); beta from v1.3.76: ISTA-DASLab GSQ-RCO IQ3_XXS / IQ3_S, unsloth UD-IQ4_XS / UD-Q4_K_XL (which fits where: [docs/qwen38](docs/qwen38/README.md#other-ggufs-beta)) | 85.2 GB | measured on an AI PRO R9700: prompts 1,037 tok/s at 30K, answers 64-65 tok/s prose / 86 code with its MTP drafter, KL 0.026 against llama.cpp; NVIDIA: RTX 5090 from v1.3.83 (ISTA IQ3_S 128.5-129.5 tok/s with the drafter, v1.3.87), DGX Spark from v1.3.113 ([numbers](docs/qwen38/README.md#measured-on-nvidia-rtx-5090-dgx-spark)) |
| | our [Qwen3.8-Flash-Next-IQ3_M-16G64G](https://huggingface.co/zephel01/Qwen3.8-Flash-Next-IQ3_M-16G64G-GGUF) for a 16 GB GPU + 64 GB RAM (beta; reports welcome) | 86.9 GB | measured on an RTX 5090 + 123 GB: KL 0.083, 162.5 tok/s with its MTP drafter at 32 GB, 103.3 at 16 GB (v1.3.225); a rented DGX Spark 47.05 (v1.3.113) |
| | our [Qwen3.8-Flash-Next-IQ3_M-24G64G](https://huggingface.co/zephel01/Qwen3.8-Flash-Next-IQ3_M-24G64G-GGUF) for a 24 GB GPU + 64 GB RAM (beta) | 93.7 GB | measured with VRAM capped at 24 GB ([model card](https://huggingface.co/zephel01/Qwen3.8-Flash-Next-IQ3_M-24G64G-GGUF)) |
| | our [Qwen3.8-Flash-Next-E448-IQ2_M-12G32G](https://huggingface.co/zephel01/Qwen3.8-Flash-Next-E448-IQ2_M-12G32G-GGUF) (448 of 512 experts) for a 12 GB GPU + 32 GB RAM (beta, 2026-11-04; reports welcome) | 67.5 GB | its MTP drafter loads from v1.3.106; 8 of 8 right answers on #33's prompt after v1.3.108's fix |
| | magnitudedev's [NVFP4](https://huggingface.co/magnitudedev/Qwen3.8-Flash-Next-NVFP4-GGUF) (v1.3.101, beta, [docs/qwen38](docs/qwen38/README.md#nvfp4-nvidias-fp4-checkpoints-v13101-beta)) | 127.8 GB | measured on an RTX 5090 + 96 GB: KL 0.018 against llama.cpp, prompts 2,515 tok/s at 32K, swe-bench 3 tasks 105.3 tok/s with its MTP drafter |
| | unsloth [UD 3.1 UD-IQ1_S](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) (v1.3.112; its gate and up experts differ in type on one layer, [docs/qwen38](docs/qwen38/README.md#unsloth-ud-iq1_s-ud-31-v13112)) | 66.4 GB | measured on an RTX 5090 + 94 GB: KL 0.201 (llama.cpp on the same file 0.201), 153 tok/s with its MTP drafter at 32 GB, code 4 / 5 |
| | unsloth [UD 3.1 UD-IQ2_XS](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) (v1.3.114; one layer has Q5_0 down experts, [docs/qwen38](docs/qwen38/README.md#unsloth-ud-iq2_xs-ud-31-v13114)) | 75.8 GB | measured on an RTX 5090 + 94 GB: KL 0.136 (llama.cpp on the same file 0.136), 134 tok/s with its MTP drafter at 32 GB, `--check --quick` 7 / 7 |
| | unsloth's other UD 3.1 sets: UD-IQ4_XS, UD-Q3_K_XL, UD-IQ3_XXS, UD-Q2_K_XL, UD-Q2_0, UD-IQ1_M (v1.3.115, [docs/qwen38](docs/qwen38/README.md#unsloths-other-ud-31-sets-v13115)) | 68-94 GB | measured on an RTX 5090 + 94 GB: KL 0.077 (UD-IQ4_XS) to 0.190 (UD-IQ1_M), each within 0.001 of llama.cpp on the same file; 117-152 tok/s with the MTP drafter at 32 GB; `--check --quick` 7 / 7 for all six |
| GLM-5.3-Flash | our [GLM-5.3-Flash-IQ2_XS-32G96G](https://huggingface.co/zephel01/GLM-5.3-Flash-IQ2_XS-32G96G-GGUF) / [IQ3_XXS-32G128G](https://huggingface.co/zephel01/GLM-5.3-Flash-IQ3_XXS-32G128G-GGUF) (BETA) | 94.1 / 127.9 GB | measured on an RTX 5090 + 96 GB; `--check` 12 of 12 (32G96G); a DGX Spark 27.4 tok/s ([model cards](https://huggingface.co/zephel01/GLM-5.3-Flash-IQ2_XS-32G96G-GGUF)) |
| | Maya's Maya-S-v2 IQ2_XXS, Maya-S24 | 96.5 / 94.7 GB | measured |
| | turboderp's EXL3 sc_2.10bpw ([EXL3](docs/exl3/README.md)) | | measured, experimental |
| | kindlingai's [exlr8](https://huggingface.co/kindlingai/glm-5.3-flash-exlr8-k2-k3-k4) K2, converted with `tools/exlr8_convert.py` (v1.3.53) | 86 GB | measured on an AI PRO R9700: ~23 tok/s, nll 1.61 (Maya-S-v2 1.634, lower is better); K3 (125 GB): nll 1.548 at ~11 tok/s |
| Hy4-flash (Tencent, `hy_v4_flash`; beta, text and images; [docs/MODELS](docs/MODELS.md#hy4-flash-beta-v13177)) | peasantsmith [Maya-XS IQ2_XXS](https://huggingface.co/peasantsmith/Hy4-Flash-Maya-GGUF) (v1.3.177) | 44.8 GB + the Engram table 63.4 GB (read from the SSD) | measured on an RTX 5090 + RAM tier 60 GB: decode 60.0 tok/s; prompts 1,946 / 3,239 / 3,375 tok/s at 4K / 16K / 63K tokens (v1.3.180); 128K and 256K needle prompts right; the same top token as a numpy reference; images read right; Japanese facts 76 of 80; pack and config by hand |
| | peasantsmith's Maya-S / Maya-M / Maya-L | 53.0 / 68.4 / 89.5 GB + the table | same tensor types as Maya-XS, untested |
| | nace-ai [Q3_K_M](https://huggingface.co/nace-ai/Hy4-flash-GGUF) (the Engram table as IQ4_NL inside the shards; v1.3.178) | 107.5 GB | measured the same way: decode 40.5 tok/s (more experts on the CPU), Japanese facts 76 of 80, nll on a Japanese 4K text 3.91 (Maya-XS 4.17), on a JA / EN / code set 1.75 (Maya-XS 1.58) |
| | nace-ai [Q4_K_M](https://huggingface.co/nace-ai/Hy4-flash-GGUF) | 127.2 GB | untested |
| | our [32G96G](https://huggingface.co/zephel01/Hy4-flash-32G96G-GGUF) (`--model hy4`; Q3_K experts on the 18 layers that matter most for Japanese, IQ2_XXS on the rest; NVIDIA, one GPU, images too from v1.3.277; v1.3.199) | 92.9 GB | measured on an RTX 5090 + RAM tier 60 GB: decode 52.2 tok/s (median of 3); long Japanese explanations 44 of 60 answers with every fact right, other Japanese questions 49 of 60; KL 0.567 against the BF16 weights on a mixed text |
| Hy4.1-flash (Tencent, Hy4-flash's successor, the same architecture; beta, text and images, v1.3.297; NVIDIA, one GPU. [docs/MODELS](docs/MODELS.md#hy41-flash-beta)) | Xylolabs [IQ2_M](https://huggingface.co/Xylolabs/Hy4.1-flash-GGUF) (`--model hy41`) | 91.9 GB | measured on an RTX 5090 + RAM tier 60 GB: decode 48-64 tok/s, prompts 2,100-3,000 tok/s from 10K tokens, a passcode found in 12 of 12 prompts up to 59K tokens; images and tool calls checked |
| | ISTA-DASLab [GSQ-RCO](https://huggingface.co/ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF) (`--model hy41-gsq`, `--quant IQ2_S` / `IQ2_XXS` / `Q2_K_XL` / `Q3_K_S`, v1.3.322) with its DFly2.1 drafter | 44-69 GB + a 126.7 GB Engram file on the SSD | RTX 5090 + Ryzen 9 9950X: decode 99 tok/s (`IQ2_S`) and 121 (`IQ2_XXS`), 62 and 66 without the drafter; prompts 2,500-3,140 tok/s; images and tool calls checked |
| | orcarouter [abliterated Mix-128G](https://huggingface.co/orcarouter/Hy4.1-flash-abliterated-GGUF) (`--model hy41-abl`, gated, v1.3.298) | 137.9 GB (44.5 GB of it the Engram table on the SSD) | same machine: decode 32-37 tok/s, 28-29 after 13K-59K prompts; refuses 3.7% of JailbreakBench's harmful requests (`hy41`: 69.1%), MMLU 86.4%; images and tool calls work |
| Inkling 2 Mini (Thinking Machines, a looped 128x1.8B MoE, `inkling2`; [MANUAL](docs/MANUAL.md)) | unsloth [UD-Q4_K_XL](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) (`--model inkling2mini`, v1.3.183); UD-IQ3_XXS for 8-12 GB GPUs; ggml-org's [IQ4_NL](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF) (`--quant IQ4_NL`, v1.3.230: 4K prompts +28%, KL about twice UD-Q4_K_XL's) and Thinking Machines' varloop research checkpoint with a selectable loop count (`--ink-passes`, [docs/MODELS](docs/MODELS.md#inkling-2-mini-v13183)); its DSpark drafter `dspark-Inkling-2-Mini-Q8_0_Old.gguf` (unsloth's file now named `dspark-Inkling-2-Mini-Q8_0.gguf` is a newer layout, read too since v1.3.213; `STRATA_INK_DSPARK`) | 17.6 GB | measured on an RTX 5090 (all in VRAM): decode 192-196 tok/s (222-259 on code / edits with the drafter), prompts 8K ~7,100 / 165K 5,598 tok/s (v1.3.225), KL 0.0058 against llama.cpp's Q8_0, coding 8 of 8 x 3 (quality 84.1-84.9), tool calls 0 errors ([numbers](#-performance)); conversation slots (v1.3.222); long-context decode +11% at 165K (v1.3.225); incoai's DFlash 2 drafter opt-in (`tools/ink_dflash2_convert.py`, v1.3.225) |
| | AtomicChat [AD-Q4_K](https://huggingface.co/AtomicChat/Inkling-2-Mini-GGUF) (packed by hand with `tools/iq_pack.py`, v1.3.203) | 16.5 GB | measured on an RTX 5090, a 4K prompt + 512 tokens: decode all in VRAM 198.3 / 16 GB 177.5 / 12 GB 142.0 tok/s (UD-Q4_K_XL in the same runs 194.6 / 154.8 / 127.0); KL about twice UD-Q4_K_XL's against Abyss's run of the ggml-org Q8_0 (0.0108 vs 0.0058) ([docs/MODELS](docs/MODELS.md#inkling-2-mini-v13183)) |
| | orcarouter's abliterated (uncensored) [Mix-16G / Mix-12G](https://huggingface.co/orcarouter/Inkling-2-Mini-abliterated-GGUF) (`--model inkling2mini-abl`, `--quant Mix-12G`; v1.3.197) | 15.7 / 11.6 GB | measured: KL against the original model's Q8_0 (llama.cpp reference, 3,071 positions) 0.112 / 0.130, same top-1 86.8% / 86.1% - the abliteration's own shift (llama.cpp on the same files gives the same); Abyss against llama.cpp on the same file 0.0117 / 0.0071; unsloth's `_Old` DSpark drafter works with them (RTX 3090, code 104 -> 132 / 114 -> 132 tok/s) ([docs/MODELS](docs/MODELS.md#inkling-2-mini-v13183)) |
| | ccore's [3D-Coder](https://huggingface.co/ccore/Inkling-2-Mini-3D-Coder) Q4_K_M / Q8_0, a Three.js scene fine-tune (`--model inkling2mini-3d`; v1.3.233) | 17.5 / 27.8 GB | measured on an RTX 5090 (all in VRAM), Q4_K_M: decode 216 tok/s; with the card's system prompt a voxel sakura bonsai through the server came out as a complete page that renders (16,777 tokens in 83 s) ([MANUAL](docs/MANUAL.md)) |
| | ISTA-DASLab's [GSQ-RCO IQ3_S](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF), a non-uniform IQ mix (`--model inkling2mini-gsq`; v1.3.236) | 11.4 GB | measured on an RTX 5090 (all in VRAM, 32K, 512 tokens, greedy): decode 197.3 tok/s on code, 198.1 on Japanese (UD-Q4_K_XL in the same runs 194.8 / 194.8); KL 0.0404 against the ggml-org Q8_0 (UD-IQ3_XXS 0.0270) ([MANUAL](docs/MANUAL.md)) |
| | AtomicChat's [Uncensored AD-Q4_K](https://huggingface.co/AtomicChat/Inkling-2-Mini-Uncensored-GGUF), refusals removed by its maker (`--model inkling2mini-unc`; v1.3.236) | 16.5 GB | measured the same way: decode 201.6 / 201.7 tok/s (code / Japanese); Japanese answers in Japanese with the setup's sampling ([MANUAL](docs/MANUAL.md)) |
| | sergiogmn's [Cyber IQ4_NL / AP-Q3_K_XL / Q6_K / Q8_0](https://huggingface.co/sergiogmn/Inkling-2-Mini-Cyber-GGUF), a security / red-team fine-tune (`--model inkling2mini-cyber`, `--quant AP-Q3_K_XL` / `Q6_K` / `Q8_0`; v1.3.236, the other three v1.3.242) | 17.6 / 13.6 / 24.7 / 27.8 GB | measured the same way: decode 199.3 / 198.9, 201.3 / 201.4, 171.6 / 174.0 and 163.9 / 166.4 tok/s (code / Japanese); answers without a thinking part ([MANUAL](docs/MANUAL.md)) |
| | nokeepai's [Unbound v3.1 Q5_K_M](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound-GGUF), refusals removed by its maker, less looping (`--model inkling2mini-unbound`; v1.3.236) | 20.1 GB | measured the same way: decode 191.1 / 191.4 tok/s (code / Japanese) ([MANUAL](docs/MANUAL.md)) |
| | huihui-ai's [abliterated IQ4_NL / GSQ-RCO IQ3_S](https://huggingface.co/huihui-ai/Huihui-Inkling-2-Mini-abliterated-GGUF), refusals removed by its maker in layers 8-12's attention (`--model inkling2mini-huihui` / `inkling2mini-huihui-gsq`; v1.3.237) | 17.6 / 11.4 GB | measured the same way: decode 199.7 / 199.5 and 197.6 / 198.6 tok/s (code / Japanese); Japanese answers in Japanese with the setup's sampling ([MANUAL](docs/MANUAL.md)) |
| | Ora Computing's [2.6bpw / 2.4bpw](https://huggingface.co/oracomputing/Inkling-2-Mini-Ora-GGUF), its own low-bit mixes for an 8-12 GB GPU (`--model inkling2mini-ora`, `--quant 2.4bpw`; v1.3.238) | 8.4 / 7.8 GB | measured the same way: decode 217.1 / 216.6 and 222.2 / 221.9 tok/s (code / Japanese); with the VRAM capped at 8 GB 158.0 / 178.7 and 168.2 / 191.9; KL against Abyss's run of the ggml-org Q8_0 0.100 / 0.134 (unsloth's UD-IQ2_XXS, 8.5 GB: 0.078) ([MANUAL](docs/MANUAL.md)) |
| Ling-3.2-air (inclusionAI, KDA + MLA, 512 experts, `bailingmoe3`; images too; [docs/MODELS](docs/MODELS.md#ling-32-air-v13201)) | bartowski [Q4_K_M](https://huggingface.co/bartowski/Ling-3.2-air-GGUF) as it is (`--model ling32air`); IQ3_XS for a 24 GB GPU + 64 GB RAM (`--quant IQ3_XS`, v1.3.214: `--bench` decode 116.6 tok/s, KL 0.056 against the Q4_K_M) | 80.4 / 58.6 GB | measured on an RTX 5090 + 123 GB RAM: a 4K prompt 2,061 tok/s, decode 142.8 tok/s; 16K 3,092 / 120.7; KL 0.0165 against a float64 forward on the same weights; conversation slots (Claude Code threads taking turns); its MTP block drafts opt-in (`STRATA_LING_MTP`, v1.3.204: decode +3 to +16%, the same tokens) |
| MemT-1.0-Nano (MemTensor, Qwen3.6-35B-A3B + a native memory, `qwen35moe`; beta, NVIDIA; [MANUAL](docs/MANUAL.md#memt-10-nano-native-memory-beta)) | our [Q4_K_M](https://huggingface.co/zephel01/MemT-1.0-Nano-Q4_K_M-GGUF) (`--model memt-nano`), or converted from [the HF files](https://huggingface.co/MemTensor/MemT-1.0-Nano) with `tools/memt_convert.py`: Q8_0 / Q4_K_M (v1.3.204) | 37.8 / 22.1 GB | measured on an RTX 5090: a fact committed in one turn recalled in a new conversation through the memory alone (Q8_0 and Q4_K_M, the server's `memory` field); memory read KL 0.003 against a float64 forward of the HF code (no memory 3.0); Q4_K_M decode 304.8 tok/s without a memory, 279.8 with one, a 4K prompt 8,802 / 8,336 tok/s (v1.3.205) |
| MemT-1.0-Flash (MemTensor, DeepSeek-V4-Flash-0731 + a native memory, `deepseek4`; beta, NVIDIA; [MANUAL](docs/MANUAL.md#memt-10-flash-native-memory-beta)) | our [overlay](https://huggingface.co/zephel01/MemT-1.0-Flash-32G96G-GGUF) over our V4 Flash 0731 `32G96G` L97 (`--model memt-flash` sets up both), or built with `tools/memt_flash_fetch.py` (21.9 GB of the HF files) + `tools/memt_flash.py`: "B" (MemT's own backbone, the memory Q8_0; v1.3.205) | 106.1 GB (9.3 GB on top of L97's files) | measured on an RTX 5090 + 123 GB RAM: a fact committed in one turn, or a Japanese note written as a document, recalled in a new conversation through the memory alone; memory read 0.5-1.1% from a float64 forward of the HF code with the same weights; decode 77.5 tok/s without a memory (L97 78.9), 68.2 with one, a 4K prompt 983 / 867 tok/s |
| Raon-1 mini (KRAFTON, 4 residual streams + RDA linear attention + NoPE gated MLA, `raon1`; beta, NVIDIA, text only; [docs/MODELS](docs/MODELS.md#raon-1-mini-beta-v13211)) | KRAFTON's [Q4_K_M](https://huggingface.co/KRAFTON/Raon-1-mini-gguf) (`--model raon`) | 19.7 GB | measured on an RTX 5090 (one run each): decode 173 tok/s all in VRAM, 169 / 162 / 142 held to 16 / 12 / 8 GB; prompts 4K / 16K ~6,480 / 5,220 tok/s; KL 0.0009-0.017 against a float64 forward of the model code on the same weights, the same greedy answers; a needle at 4K / 8K / 16K found; `reasoning_effort` per request |
| Hy-MT3-30B-A3B (Tencent, a translation model: GQA + 128 experts top-8, `hy_v3`; beta, NVIDIA, text only; [MANUAL](docs/MANUAL.md#hy-mt3-30b-a3b-beta)) | Tencent's [Q4_K_M / Q8_0](https://huggingface.co/tencent/Hy-MT3-30B-A3B-GGUF) (`--model hymt3`) | 19.5 / 32.8 GB | measured on an RTX 5090 (Q4_K_M, median of 3): decode 176 tok/s all in VRAM, 133 held to 12 GB; a 4K prompt ~10,000 / ~3,600 tok/s; the same first 16 greedy tokens as a float64 forward of the Hugging Face code (ja / en / zh); KL against Q8_0 0.037-0.047 |
| GigaChat4-37B-A4B (ai-sage, gated delta-net + MLA with a DSA indexer, 192 experts, `gigachat4`; beta, NVIDIA, text only; **noncommercial license for individuals**; [docs/MODELS](docs/MODELS.md#gigachat4-37b-a4b-beta)) | ai-sage's [Q4_K_M](https://huggingface.co/ai-sage/GigaChat4-37B-A4B-GGUF) (`--model giga4`, v1.3.220) | 23.3 GB | measured on an RTX 5090 (a 4K prompt + 512, median of 3): decode 115.9 tok/s all in VRAM, 96.5 / 85.3 held to 12 / 8 GB; a 4K prompt 7,380 tok/s; KL 0.0007-0.0222 against a float64 forward of the model code on the same weights (EN / RU / JA); tool calls |
| ERNIE-5.5-Flash-Preview (Baidu, a latent MoE of 512 experts with a DSA indexer, `ernie5_5`; beta, NVIDIA, text only; [docs/MODELS](docs/MODELS.md#ernie-55-flash-preview-beta)) | Xylolabs' [IQ2_XXS](https://huggingface.co/Xylolabs/ERNIE-5.5-Flash-Preview-GGUF) (`--model ernie55`, v1.3.223) | 82.84 GB | measured on an RTX 5090 + 123 GB RAM (RAM tier 36 GB, a 4K prompt + 512, median of 3): decode 21.7 tok/s; prompts ~90 tok/s at 4K and 16K on the batched prompt path (v1.3.224; ~20 a token at a time before); KL 0.165 against our MXFP4 + BF16 conversion of the original weights on 2.3K tokens of text |
| NemoChonk-Nano-95B-A7B-Preview (Mistral 5 Nano: gated-delta-product mixers + attention with a DSA indexer over 3 residual streams, a latent MoE of 512 experts, `nemochonk`; beta, NVIDIA, one GPU, images too (v1.3.279; unsloth's image encoder for every file), a 131,072-token context (v1.3.282); **Mistral 5 Ecosystem Open-Weight License**; [docs/MODELS](docs/MODELS.md#nemochonk-nano-beta)) | our [Q6_K-MXFP4](https://huggingface.co/zephel01/NemoChonk-Nano-95B-A7B-Preview-GGUF) (`--model nemochonk-nano-q6`, v1.3.286, remade with an imatrix in v1.3.287; MXFP4 experts, the rest Q6_K; recommended: 168-173 tok/s on a 128K context, KL 0.0028 against llama.cpp on BF16) and Q4_K-MXFP4 (`--model nemochonk-nano-q4`, v1.3.287; the rest Q4_K: 180-184 tok/s, KL 0.0154), unsloth's [UD-Q4_K_XL](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF) (`--model nemochonk-nano-ud`; MXFP4 experts, the rest Q8_0; measured, the closest to the original, KL 0.0014); loads, not fully measured: AtomicChat's [IQ2_XXS / Q4_K_M](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-GGUF) (`--model nemochonk-nano`) and [Uncensored](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF) (`--model nemochonk-nano-unc`), ggml-org's [IQ2_M / MXFP4](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF) (`--model nemochonk-nano-ggml`), lmstudio-community's [MXFP4_MOE](https://huggingface.co/lmstudio-community/NemoChonk-Nano-95B-A7B-Preview-GGUF) (`--model nemochonk-nano-lms`); refusals reduced: Kujirachan's [CHiPS-Abliterated](https://huggingface.co/Kujirachan/NemoChonk-Nano-95B-A7B-Preview-CHiPS-Abliterated-GGUF) (`--model nemochonk-nano-chips`, v1.3.303; UD-Q4_K_XL, or five more quants from 26.8 to 58.0 GB) | 54.2 GB (Q6_K-MXFP4), 53.4 GB (Q4_K-MXFP4, UD-Q4_K_XL); 28.9 / 59.1 / 37.0 / 59.9 / 55.2 GB | UD-Q4_K_XL on an RTX 5090 (PCIe Gen4 x4) + 121 GB RAM, RAM tier 60 GB: decode 156-159 tok/s with the CPU lane (llama.cpp on the same file 90.9, `-ncmoe 19`); prompts 2K 1,292 tok/s, 8K 3,187, 32K 5,682, 64K 5,875 (llama.cpp pp2048 229); KL 0.00134 against llama.cpp on the same file, the same top token at 98.0% (llama.cpp perplexity 11.7226); ~65 s to the server ready; Japanese, effort low / high, a tool round trip, a JSON schema and needles at 14K / 21.8K in a 32K context pass through the server; MTP drafts opt-in only (`STRATA_NC_MTP=1`: slower with the CPU lane on, leave it off) |
| NemoChonk-Flash-422B-A24B-Preview (Mistral 5 Flash: Nano's layers at 5,632 wide, 52 blocks, 36 latent MoE of 512 experts; beta, v1.3.295; NVIDIA, one GPU; images; **Mistral 5 Ecosystem Open-Weight License**. [docs/MODELS](docs/MODELS.md#nemochonk-flash-beta)) | Xylolabs [GSQ-RCO IQ2_XXS](https://huggingface.co/Xylolabs/NemoChonk-Flash-422B-A24B-Preview-GSQ-RCO-GGUF) (`--model nemochonk-flash`; `--quant IQ2_XS`: 138 GB, not measured) | 124.7 GB | measured on an RTX 5090 + a 60 GB RAM tier: decode 51-56 tok/s, an 87K-token prompt at 1,566 tok/s; review items with thinking 95% (effort low) / 96% (high), as DeepSeek V4.1 1214; llama.cpp's logits to within its own spread |
| Ling-3.3-flash (inclusionAI, 564B, 25B active: KDA + MLA with a sparse indexer, 512 experts, `bailingmoe3`; beta, v1.3.302; NVIDIA, one GPU; images; MIT. [docs/MODELS](docs/MODELS.md#ling-33-flash-beta)) | Xylolabs [IQ2_M](https://huggingface.co/Xylolabs/Ling-3.3-flash-GGUF) (`--model ling33`) | 194.4 GB | 9-24 tok/s on an RTX 5090 + a 60 GB RAM tier with much of the experts on the SSD, a 24K-token prompt at 914 tok/s; made for 192 GB of RAM (not measured yet); llama.cpp's logits to within its own spread |
| GLM-5.4 (Z.ai, 754B: 78 layers, 28 of them run twice, 256 experts; beta, v1.3.296; NVIDIA, one GPU; text. [docs/MODELS](docs/MODELS.md#glm-54-beta)) | AtomicChat [GSQ-RCO IQ1_M](https://huggingface.co/AtomicChat/GLM-5.4-GSQ-RCO-GGUF) (`--model glm54`) and their [Uncensored](https://huggingface.co/AtomicChat/GLM-5.4-Uncensored-GSQ-RCO-GGUF) one (`--model glm54-unc`) | 185 GB | slow: 4-5 tok/s on an RTX 5090 + a 60 GB RAM tier with half of the experts on the SSD; made for 192 GB of RAM (not measured yet); llama.cpp's logits to within its own spread |
| Gemma 4 26B-A4B (Google, 25 sliding-window + 5 full-attention layers, 128 experts top-8 + a dense FFN, `gemma4`; beta, NVIDIA, images too; [docs/MODELS](docs/MODELS.md#gemma-4-26b-a4b-beta)) | unsloth's [UD-Q4_K_XL / Q8_0](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF) and the repo's other UD quants (`--model gemma4`, v1.3.230) | 17.0 / 26.9 GB | UD-Q4_K_XL on an RTX 5090, 4K prompt: 202 tok/s decode all in VRAM, 194 held to 16 GB, 173 to 12 GB (prompts ~15,000 - 17,000 tok/s from v1.3.318); KL to a float64 reference 0.0058, top-1 97.7%; tool calls; thinking on request |
| Muse-Glimmer-1.5-30B (Meta, dense 28B: 39 sliding-window (2,048) + 13 global attention layers, `muse-glimmer`; beta, NVIDIA, one GPU, images too; Apache-2.0; [MANUAL](docs/MANUAL.md#muse-glimmer-15-30b-beta)) | unsloth's [UD-Q4_K_XL / Q8_0](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) (`--model muse-glimmer`, v1.3.276) | 15.7 / 29.6 GB | RTX 5090, all in VRAM: decode 87 / 53 tok/s (llama.cpp 85 / 53), a 2K prompt 4,427 / 4,229 tok/s (llama.cpp 4,223 / 4,104); KL 0.00037 against llama.cpp on the same file (UD-Q4_K_XL); n-gram drafts on, the repo's DFlash-2 drafter opt-in (`--dflash`: 114-209 tok/s, the same output); tool calls and images; no conversation slots yet |
| | Meta's own [INT4-Q4_K](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) (`--model muse-glimmer-meta`, v1.3.284): the INT4 weights of its quantization-aware training stored as Q4_K, with its own image encoder (1.66 GB) and DFlash-2 drafter (1.88 GB); Apache-2.0 and Meta's use policy (`USAGE_POLICY.md` in the repo) | 15.7 GB | decode 87 tok/s (llama.cpp 87), a 2K prompt 4,486 tok/s (llama.cpp 4,220); KL 0.00037 against llama.cpp; `--dflash`: 139-200 tok/s, the same output; tool calls and images |
| | AtomicChat's [Uncensored](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF) Q4_K_M / IQ4_XS (`--model muse-glimmer-unc`, v1.3.284; refusals edited out by its maker) | 16.9 / 15.2 GB | decode 79 / 88 tok/s (llama.cpp 82 / 91), a 2K prompt 4,247 / 4,401 tok/s (llama.cpp 3,998 / 4,511); KL 0.0005 against llama.cpp; `--dflash` (Meta's drafter): 150-153 tok/s on Q4_K_M; tool calls and images |
| | Kujirachan's [CHiPS-Abliterated](https://huggingface.co/Kujirachan/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-GGUF) UD-Q4_K_XL (`--model muse-glimmer-chips`, v1.3.284; refusals reduced by its maker: unsloth's file with 13 tensors rewritten) | 15.7 GB | decode 87 tok/s (llama.cpp 87), a 2K prompt 4,464 tok/s (llama.cpp 4,208); KL 0.00042 against llama.cpp; `--dflash` (Meta's drafter): 107-173 tok/s; tool calls and images |
| | orcarouter's [abliterated](https://huggingface.co/orcarouter/Muse-Glimmer-1.5-30B-abliterated-GGUF) Mix-18G / Mix-12G (`--model muse-glimmer-abl`, v1.3.285; refusals removed by its maker; gated - accept the terms on the repo's page first; mixed stock llama.cpp types with an importance matrix; Mix-12G: its maker says long reasoning and math clearly degrade; its own Q8_0 image encoder; Apache-2.0 and Meta's use policy) | 18.0 / 12.0 GB | decode 74 / 94 tok/s (llama.cpp 78 / 98), a 2K prompt 3,913 / 4,131 tok/s (llama.cpp 3,928 / 4,004); KL 0.00049 / 0.00056 against llama.cpp; `--dflash` (Meta's drafter): 109-140 / 129-163 tok/s; tool calls and images |
| | ISTA-DASLab's [GSQ-RCO](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) IQ3_XXS / IQ2_XS / IQ2_S / IQ3_S (`--model muse-glimmer-gsq`, v1.3.288; Meta's weights, each matrix given its own type by a size-budgeted search - 99.7% of the base model's task average at IQ3_XXS by the maker's tests; ~10 GB on the GPU: a 12-16 GB GPU; unsloth's image encoder) | 12.6 / 11.0 / 11.8 / 13.4 GB | decode 102 / 114 / 108 / 96 tok/s (llama.cpp 107 / 119 / 113 / 102), a 2K prompt 3,027 / 2,868 / 3,028 / 3,131 tok/s (llama.cpp 3,707 / 3,598 / 3,560 / 3,816); KL 0.0004 against llama.cpp; `--dflash` (Meta's drafter): 106-144 tok/s on IQ3_XXS; tool calls and images |
| | Ora Computing's [3.1bpw / 2.5bpw](https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF) (`--model muse-glimmer-ora`, v1.3.290; Meta's weights, each layer given a stock llama.cpp type by measured sensitivity - 100.1% / 98.9% of the original's average over eight benchmarks by the maker's tests; a 12-16 GB GPU; unsloth's image encoder) | 10.7 / 8.9 GB | decode 100 / 114 tok/s (llama.cpp 102 / 115), a 2K prompt 3,748 / 4,004 tok/s (llama.cpp 3,858 / 3,893); KL 0.0005 / 0.0006 against llama.cpp; `--dflash`: 95-158 tok/s on 3.1bpw; tool calls and images |
| | huihui-ai's [abliterated](https://huggingface.co/huihui-ai/Huihui-Muse-Glimmer-1.5-30B-abliterated-GGUF) UD-Q4_K_XL / Q8_0 (`--model muse-glimmer-huihui`, v1.3.299; refusals removed by its maker: unsloth's files with 104 tensors rewritten) | 15.7 / 29.6 GB | decode 87 / 53 tok/s (llama.cpp 87 / 53), a 2K prompt 4,460 / 4,229 tok/s (llama.cpp 4,188 / 4,125); KL 0.0004 / 0.0004 against llama.cpp; `--dflash` (Meta's drafter): 136-196 tok/s on UD-Q4_K_XL; harmful requests refused 1.2% (unsloth's file 91.4%), MMLU 90.0% (90.2%); tool calls and images |
| | synthetic0x's [Heretic](https://huggingface.co/synthetic0x/Muse-Glimmer-1.5-30B-Heretic-GGUF) Q4_K_M / IQ4_XS (`--model muse-glimmer-heretic`, v1.3.303; refusals removed by its maker) | 16.9 / 15.2 GB | decode 84 / 92 tok/s (llama.cpp 87 / 96), a 2K prompt 5,050 / 5,280 tok/s (llama.cpp 4,810 / 5,470); KL 0.0006 against llama.cpp; `--dflash` (Meta's drafter): 160-165 / 140-179 tok/s; tool calls and images |
| | mrfakename's [abliterated](https://huggingface.co/mrfakename/Muse-Glimmer-1.5-30B-abliterated-GGUF) INT4-Q4_K / Q4_K_M (`--model muse-glimmer-lucid`, v1.3.303; refusals removed by its maker with Lucid; INT4-Q4_K: Meta's INT4 file with 104 tensors rewritten; Meta's image encoder) | 15.7 / 16.9 GB | decode 92 / 84 tok/s (llama.cpp 93 / 87), a 2K prompt 5,280 / 5,010 tok/s (llama.cpp 4,990 / 4,760); KL 0.0005 / 0.0008 against llama.cpp; `--dflash` (Meta's drafter): 140-220 / 131-170 tok/s; tool calls and images |
| llm-jp-4.2-8b-thinking (LLM-jp, a dense 8B for Japanese and English; beta, NVIDIA, one GPU, text only; Apache-2.0; [docs/MODELS](docs/MODELS.md#llm-jp-42-8b-thinking-beta)) | the makers' [Q4_K_M / BF16](https://huggingface.co/llm-jp/llm-jp-4.2-8b-thinking-GGUF) (`--model llmjp42-8b`, Q4_K_M by default, `--quant BF16`; v1.3.309) | 5.5 / 17.2 GB | RTX 5090, all in VRAM, Q4_K_M: prompts 2K / 8K / 32K tokens at 16,250 / 14,370 / 9,100 tok/s (llama.cpp 17,137 / 15,477 / 10,683), decode 248 tok/s (llama.cpp 266), 679 where a file is rewritten with one edit; KL to llama.cpp on the same file 0.003-0.004; reasoning_effort low / medium / high, tool calls through the server |
| Nemotron-Labs Cascade-3-30B-A3B (NVIDIA, agentic coding: 23 Mamba-2 + 6 attention layers + 23 MoE layers of 128 experts top-6, `nemotron_h_moe`; beta, NVIDIA, one GPU, text only; **OpenMDW-1.1**; [docs/MODELS](docs/MODELS.md#nemotron-labs-cascade-3-30b-a3b-beta)) | our [IQ4_NL / Q4_0 / Q5_0](https://huggingface.co/zephel01/Nemotron-Labs-Cascade-3-30B-A3B-GGUF) (`--model cascade3`, IQ4_NL by default, `--quant Q4_0` / `Q5_0`; v1.3.283; the experts in that type with our importance matrix, the rest Q8_0; the whole file in VRAM: a 24-32 GB GPU, Q5_0 32 GB) | 18.9 / 18.9 / 22.6 GB | RTX 5090, all in VRAM, IQ4_NL: prompts 512 / 2,048 / 8,192 tokens at 6,344 / 14,830 / 18,661 tok/s (llama-bench 14,394 / 14,089 / 13,522 - a short prompt is slower here, ~60 ms of fixed cost), decode 348 tok/s (llama.cpp 342); KL against the exact BF16 model 0.0270 / 0.0264 on the token / prompt path (llama.cpp on the GPU 0.0348), Q5_0 0.0159 / 0.0160 (0.0259); thinking on by default, tool calls through the server; a `response_format` schema is not written into its prompt; no conversation slots yet |
| Xing4.1-Preview (XingChen-AGI, 45 MLA layers with a DSA indexer, 256 experts top-8, `deepseek32`; beta, NVIDIA, one GPU, text only; [MANUAL](docs/MANUAL.md#xing41-preview-beta)) | our [32G96G](https://huggingface.co/zephel01/Xing4.1-Preview-32G96G-GGUF) (`--model xing41`; from the official FP8 checkpoint; IQ2_XS experts with our Japanese-heavy imatrix, the rest Q8_0) | 91.9 GB | measured on an RTX 5090 + RAM tier 60 GB: decode 30.8 tok/s, a 4K prompt 590 tok/s; the engine matches a float64 reference of the model's math (KL 0.00017 on a 4-layer test file); 32K context; no tool calls yet. Built for coding and agents (the maker's SWE-Bench Pro V2 Hard51 74.5); weak at Japanese proper nouns (our 12 Japanese facts: 8, the Q8_0 master 11) - for Japanese use V4.1 or Qwen3.8 |

Earlier names of our files (the files did not change): LDLQ 132G / 139G = DeepSeek-V4.1-Flash-1017-IQ2_XXS-32G96G,
Compact JA256 = DeepSeek-V4.1-Flash-1017-E256-IQ2_XXS-32G96G, IQ3_XXS-B = Ornith-1.5-122B-IQ3_XXS-16G64G, IQ3_XXS-B2 =
Qwen3.5-122B-A10B-IQ3_XXS-16G64G, 12G32G L448 = Qwen3.8-Flash-Next-E448-IQ2_M-12G32G, 16G64G = Qwen3.8-Flash-Next-IQ3_M-16G64G.

Which V4.1 file to pick and how each was measured: [docs/deepseek41/README.md](docs/deepseek41/README.md#ggufs-that-load).
Quality and speed of every measured file, and reference numbers per GPU (ours and users' reports): [docs/MODELS.md](docs/MODELS.md).
Running one of our own quants (the `zephel01/...` rows) on a GPU we have not measured? Your `--bench --deep` output
([issue form](https://github.com/zephel01/Abyss/issues/new?template=bench.md&title=Bench:+DeepSeek-V4.1+LDLQ-132G+on+YOUR_GPU)) goes into its model card with credit.
To measure your own PC the same way - and see where its time goes - run `./abyss.sh --bench --deep` ([docs/BENCH.md](docs/BENCH.md)).
To check that the installed model runs right on your PC (crashes, wrong answers, long prompts, a long conversation) - and attach the result to a [bug report](https://github.com/zephel01/Abyss/issues/new?template=bug.md) - run `./abyss.sh --check` (v1.3.112, [docs/BENCH.md](docs/BENCH.md#the-stability-check---check)).

## 🧠 How it works

```mermaid
flowchart LR
    T[token] --> A["attention<br/>window + compressed KV<br/>indexer top-512"]
    A --> R{"router<br/>sqrt(softplus)"}
    R --> V["VRAM tier<br/>hot experts"]
    R --> P["pinned RAM tier<br/>iGPU / CPU lane / PCIe"]
    R --> D[("NVMe SSD<br/>cold experts")]
    V --> O[next layer]
    P --> O
    D --> O
```

Each layer's attention runs on the GPU; its router picks 6 of 256 experts. Experts in VRAM run in place. RAM-tier
ones are computed where they are — by the APU's integrated GPU when there is one, else by the CPU threads — or copied
over PCIe (the split is measured at start), and the rest are read from the SSD and promoted as you use them. Long
prompts go through a batched path with expert GEMMs (MMQ) and tensor-core attention. When the answer repeats
something from the text, an n-gram draft is verified together with the next token; with DeepSeek's DSpark drafter
(opt-in) three more DeepSeek V4 layers read the model's layer 40–42 outputs and draft the next 5 tokens for the same
check.
Details: [docs/deepseek4/PORT.md](docs/deepseek4/PORT.md), the forward pass: [docs/deepseek4/SPEC.md](docs/deepseek4/SPEC.md).

### DeepSeek V4.1: what changes

V4.1 Flash runs on the same path; these parts are new or different ([the V4.1 spec](docs/deepseek41/SPEC.md)):

| | V4 Flash | V4.1 Flash (1017) |
| --- | --- | --- |
| Shape | 43 layers, hidden 4096, 256 experts | 40 layers, hidden 5120, 384 experts (top 6) |
| Compressed KV | each compressed layer compresses for itself (ratio 4 or 128) | layers 2 / 8 / 14 / 20 write four shared slots (ratio 2 or 1); the rest read them |
| Indexer | on every ratio-4 layer, 64 heads | 8 index sources, 32 heads; the layers between reuse their top-512; candidate blocks past 16K |
| Hyper-connections | `pre` of the same sublayer, a gated head | `pre` of the previous sublayer, no head tensors |
| Router | layers 0-2 by token id | biased top-6 everywhere |
| Engram | - | hashed 2-4-gram rows from two ~101 GB tables, added before layers 1 and 14 |

```mermaid
flowchart LR
    T[token] --> E["Engram hash<br/>48 rows a token"]
    E -->|pread| G[("GGUF tables<br/>~200 GB on the SSD")]
    G --> L1["layer 1 / 14<br/>+ gated n-gram row"]
    T --> L1
    L1 --> S["KV sources 2 / 8 / 14 / 20<br/>write 4 shared slots"]
    S --> RD["reader layers<br/>reuse the slot + top-512"]
    RD --> M{"router<br/>6 of 384"}
    M --> TI["VRAM / RAM / SSD tiers<br/>SSD reads stream into VRAM"]
```

## ✅ Correctness

Teacher-forced logits against llama.cpp on the same GGUF (`tools/dsv4_logits_dump.cpp`):

| Test | Result |
| --- | --- |
| 3,000-token document | KL 0.009 · same top token 94.5% · next-token accuracy 60.35% (llama.cpp: 60.35%) · no drift with position |
| Batched prompt (2,499 tokens) then 500 tokens | KL 0.006 · same top token 95.2% |
| Tokenizer (`joyai-llm`) | identical ids to `llama-tokenize` |
| DeepSeek V4.1 Flash (1017), same GGUF as llama.cpp's V4.1 PR, 1,023 positions | KL against the unquantized 1017: 0.639 (llama.cpp: 0.636) · nll 2.653 (2.661) |

Every speed change is re-checked the same way (the KL per release is in the [changelog](CHANGELOG.md)); the tensor-core
kernels match the FP32 ones to ~2e-6, and speculative decoding gives the token path's logits exactly.

## 📚 Documentation

| | |
| --- | --- |
| [Manual](docs/MANUAL.md) · [マニュアル](docs/MANUAL.ja.md) | setup, configuration, API, several GPUs, AMD, settings, troubleshooting |
| [Config files](docs/SETTINGS.md) · [設定ファイル](docs/SETTINGS.ja.md) | where the config file and start script are, what to change where, every key, how a change takes effect |
| [Uncensoring](docs/UNCENSOR.md) · [無検閲化](docs/UNCENSOR.ja.md) | `--uncensor`: turning it on, making the file for your model, measurements, the older ways |
| [Small VRAM](docs/SMALL-VRAM.md) · [VRAM の小さいカード](docs/SMALL-VRAM.ja.md) | 8-12 GB cards: the expert pool below a route, prompts in chunks, the CPU lane's share, GLM-5.3-Flash's IQ4_XS dense pack (`tools/requant_dense.py`) |
| [Long context](docs/CONTEXT.md) · [長いコンテキスト](docs/CONTEXT.ja.md) | each model's context limit (256K to 1M), what was measured at 64K / 128K / 256K, the KV memory per model, the `--max-context` / `--kv` to set for your card |
| [Two SSDs](docs/SSD2.md) · [SSD を 2 枚](docs/SSD2.ja.md) | `STRATA_GLM_MIRROR`: a copy of the model on a second NVMe read alongside the first, measurements, space needed |
| [AMD Radeon](docs/amd/README.md) · [日本語](docs/amd/README.ja.md) | AMD: the driver, ROCm (per-architecture packages), a discrete Radeon + the APU's iGPU, troubleshooting |
| [DGX Spark](docs/DGX-SPARK.md) · [日本語](docs/DGX-SPARK.ja.md) | NVIDIA DGX Spark (GB10, ARM, unified memory): the build, what was measured, what is untested |
| [Changelog](CHANGELOG.md) | every release with its measurements |
| [Port notes](docs/deepseek4/PORT.md) | what Abyss adds and how it was validated |
| [Spec](docs/deepseek4/SPEC.md) | DeepSeek V4's forward pass as implemented |
| [DeepSeek V4.1](docs/deepseek41/README.md) | V4.1 Flash (1017): which GGUFs load, packing, running it, quality and speed, its options |
| [Qwen3.8-Flash-Next](docs/qwen38/README.md) · [日本語](docs/qwen38/README.ja.md) | the fast path, the GGUFs that run, the MTP drafter, which file to pick, measurements |
| [Ornith-1.5-122B](docs/ornith/README.md) | Ornith (Qwen3.5-MoE): files, the NextN drafter, setup, measurements |
| [Models](docs/MODELS.md) · [日本語](docs/MODELS.ja.md) | quality and speed of every measured file, reference numbers per GPU, users' reports |
| [Benchmark](docs/BENCH.md) · [日本語](docs/BENCH.ja.md) | `./abyss.sh --bench` and `--check`: what they measure, the verdict, what limits a PC, how to report |
| [Decode expert helper](docs/EXPERT_HELPER.md) | opt-in second-GPU expert tier (CUDA; HIP not yet run on two Radeons) (`STRATA_GLM_EXPERT_HELPER`), CPU fallback, and memory-capacity comparisons |
| [V4.1 spec](docs/deepseek41/SPEC.md) | what V4.1 changes against V4's forward pass, and where Abyss implements it |
| [EXL3](docs/exl3/README.md) | exllamav3 quants of GLM-5.3-Flash: which PCs they suit, the quants offered, packing, measurements, settings |
| [Maya docs](docs/maya/README.md) | Maya's documentation, unchanged: GLM-5.3-Flash, its installer (`./abyss.sh`), tuning, AMD, multi-GPU |

## 🗺️ Roadmap

- [x] DeepSeek V4 Flash: token path, batched prompt path, conversation reuse
- [x] DeepSeek V4.1 Flash (1017): token path, batched prompt path, conversation reuse, Engram from the SSD
- [x] DeepSeek V4.1 past 16K tokens (the candidate blocks; v1.3.32), SSD reads streamed into VRAM (v1.3.31)
- [x] Thinking levels, DSML tool calls, OpenAI / Anthropic APIs
- [x] One-command setup with `Abyss-tools`
- [x] The iGPU lane (Ryzen AI Max) for decode and prompts
- [x] Speculative decoding from the text itself (n-gram), on by default
- [x] Long contexts: the indexer and the prompt attention on tensor cores (125K tested)
- [x] Several NVIDIA GPUs (layer split with speculative decoding and prestaging; RTX 5090 + RTX 3090 measured)
- [x] AMD (HIP, experimental): runs on the Radeon 8060S with WMMA kernels
- [x] V100 (sm_70) builds with CUDA 12
- [x] EXL3 quants of GLM-5.3-Flash (exllamav3), on the GPU, the iGPU lane and the CPU lane; a per-PC recommendation in the installer
- [ ] EXL3 quants of DeepSeek V4 / V4.1; an iGPU trellis kernel built for RDNA
- [x] DeepSeek's DSpark drafter for V4 Flash 0731 (v1.3.43, opt-in; measured on an AI PRO R9700 and a DGX Spark)
- [ ] Conversation slots on disk
- [x] Windows 11 (`setup-deepseek.bat`): run by users on an RTX 4090 and an RX 7900 XT ([#31](https://github.com/zephel01/Abyss/issues/31), [#5](https://github.com/zephel01/Abyss/issues/5), [AMD HIP](docs/maya/AMD_HIP.md)); we test on Linux
- [x] DeepSeek V4.1: speculative decoding (the DSpark drafter, v1.3.53, opt-in) and a batched prompt attention (v1.3.60)
- [x] DeepSeek V4.1 in the one-command setup with our own GGUF (`./setup-deepseek.sh --model v41`, v1.3.100)
- [x] Qwen3.8-Flash-Next on two GPUs (a layer split with the MTP drafter; v1.3.109-v1.3.110)
- [x] NVIDIA DGX Spark (GB10, ARM, unified memory; v1.3.113)
- [ ] DeepSeek V4.1: its own MTP layers as the drafter (no GGUF carries them), a layer split, fewer SSD reads
  (eviction policy, the lane computing disk-landed experts)
- [ ] Speed with several cards: a split's prompts (30% behind one RTX 5090 here); a run on a V100; discrete Radeon cards
- [ ] Prompt-path tuning at short lengths (staging RAM-tier experts still dominates an 8K prompt)

## 📰 News

- **2026-11-09: [Ornith-1.5-397B-IQ2_XXS-32G128G](https://huggingface.co/zephel01/Ornith-1.5-397B-IQ2_XXS-32G128G-GGUF)**
  (114 GB, BETA) for 32 GB + 128 GB: all 512 experts, 42.0 tok/s on an RTX 5090. And `./abyss.sh --check --finance`, a
  Japanese finance rules check on synthetic accounts.
- **2026-11-08: our own DeepSeek V4 Flash 0731 GGUFs** for 16 GB + 64 GB, 32 GB + 64 GB and 32 GB + 96 GB (IQ1_S /
  IQ2_XXS / IQ2_M, LDLQ, BETA), and Ornith-1.5-122B IQ4_XS for 24 GB + 64 GB. The 32G96G file is the size of unsloth's
  UD-Q2_K_XL, closer to the original (KL 0.150 vs 0.186) and a little faster; use it without the DSpark drafter on a
  32 GB GPU. `./setup-deepseek.sh --quant 32G96G` (or 16G64G / 32G64G).
- **2026-11-05 - 11-07: GLM-5.3-Flash GGUFs** for 32 GB + 96 GB and 32 GB + 128 GB, and the DGX Spark with its own
  GGUFs of Qwen3.8, GLM-5.3-Flash and V4 0731 ([DGX Spark](docs/DGX-SPARK.md)).
- **2026-11-04: Qwen3.8-Flash-Next GGUFs** for 12 GB + 32 GB (E448: 448 of 512 experts), 16 GB + 64 GB and 24 GB + 64 GB.
- **2026-11-03: [DeepSeek-V4.1-Flash-1017-E256-IQ2_XXS-32G96G](https://huggingface.co/zephel01/DeepSeek-V4.1-Flash-1017-E256-IQ2_XXS-32G96G-GGUF)**
  (207 GB, BETA): 256 of 384 experts a layer, chosen by measured routing on chat, math, tools, code and multilingual
  text, so it is not code-only (a code-only selection answered Japanese in Chinese). 87 tok/s on coding tasks on an RTX
  5090 + 96 GB, KL 0.383, 10 hard tasks 8/10; runs in llama.cpp too. For hard coding work keep the unpruned file below.
- **2026-11-02: [DeepSeek-V4.1-Flash-1017-IQ2_XXS-32G96G](https://huggingface.co/zephel01/DeepSeek-V4.1-Flash-1017-IQ2_XXS-32G96G-GGUF)**
  (BETA): every expert re-quantized from the original FP4 with LDLQ ([trench-gguf](https://github.com/zephel01/trench-gguf)),
  none dropped. `132G` (speed): KL 0.194, 67.5 tok/s on coding tasks; `139G` (quality): KL 0.182. `./setup-deepseek.sh
  --model v41` sets it up (v1.3.100). V4.1 runs from v1.3.29: [docs/deepseek41](docs/deepseek41/README.md),
  [the V4.1 spec](docs/deepseek41/SPEC.md).
- **v1.3.43: [DeepSeek's DSpark drafter](docs/MANUAL.md#the-dspark-drafter-deepseek-v4-flash)** for V4 Flash 0731
  (opt-in, `./setup-deepseek.sh --dspark`): 6.9 GB, up to 5 tokens a step checked in one pass; swe-bench 48.4 -> 61.9
  tok/s on an AI PRO R9700.

Every release: [CHANGELOG.md](CHANGELOG.md). **How do our GGUFs run on your PC?** `./abyss.sh --bench --deep` ->
[the issue form](https://github.com/zephel01/Abyss/issues/new?template=bench.md) (R9700, V100, 24 GB cards, 64 / 128 GB
RAM...): reports go into the model cards' GPU tables with credit.

## 🙏 Credits

Abyss is a copy (fork) of **[Project Maya](https://github.com/mw00/project-maya)** (MIT, by mw00 and contributors),
which grew out of **[Strata](https://github.com/Niko1221/Strata)** (MIT, by Niko1221 and the Strata contributors).
Maya's GLM-5.3-Flash runner, expert tiers, prompt path, server and dashboard are kept as they are; DeepSeek V4
(llama.cpp's `deepseek4` architecture) and V4.1 (`deepseek41`) are added next to GLM-5.3-Flash. Maya's own README and documentation are kept in
[docs/maya/](docs/maya/README.md). The DeepSeek V4 math follows [llama.cpp](https://github.com/ggml-org/llama.cpp)'s
implementation, and the quantized model is [unsloth](https://huggingface.co/unsloth)'s. The V4.1 port follows
antirez's DwarfStar (ds4; MIT, [third_party/ds4](third_party/ds4/README.md)) and llama.cpp's V4.1 pull request; its GGUFs are nazeshinjite's and mrfakename's, and its
quality reference is Lucebox's held-out set. The DSpark drafter is DeepSeek's (the official V4 Flash drafter),
extracted with [Entrpi/ds4](https://github.com/Entrpi/ds4)'s `gguf-tools` and published as GGUF by bleysg (MIT); its
forward follows antirez's ds4 and llama.cpp's dflash. EXL3 support is Maya's (@needmorevram), after
[exllamav3](https://github.com/turboderp-org/exllamav3)'s format, codebooks and kernels (MIT, Copyright (c) 2025
Turboderp; [third_party/exllamav3/LICENSE](third_party/exllamav3/LICENSE)); the EXL3 quants are turboderp's. Three
of the prompt kernels for Qwen3.8-Flash-Next and Qwen4 are adapted from Basalt (MIT, Copyright (c) 2026 Jesús Gulfo;
[third_party/basalt](third_party/basalt/README.md)), [ninfer](https://github.com/Neroued/ninfer) (Apache-2.0,
Neroued and the ninfer contributors; [third_party/ninfer](third_party/ninfer/README.md)) and [Infernix](https://github.com/Wallawalla47/Infernix) (Apache-2.0,
Ian Ranson and the Infernix contributors; [third_party/infernix](third_party/infernix/README.md)). Thanks to all of them.

## 📄 License

MIT, as Maya and Strata — see [LICENSE](LICENSE). Model weights are under their own licenses (DeepSeek V4: MIT; for the others, check each model card).
