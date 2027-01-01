# Model evaluation and reference benchmarks per GPU

A guide to picking a model file and to the speed to expect on your PC. Figures from model cards are attributed to
the card that published them.
Speeds are tok/s (from ms a token: 1000 / ms). "not measured" means nobody measured it, "–" means it does not apply.
A setting that changes the answers (lossy) has its KL next to it.

日本語: [MODELS.ja.md](MODELS.ja.md)

## How it is measured

| item | what |
| --- | --- |
| V4.1 KL / top-1 / ppl | KL against the unquantized DeepSeek-V4.1-Flash-1017's top-256 log-probs on Lucebox's 8 held-out sequences (8 x 1,023 positions, `eval/` of [Lucebox/...-ROCMFP-GGUF](https://huggingface.co/Lucebox/DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF)). Lower is closer to the original model |
| V4 0731 KL | KL against llama.cpp on the same file (3,000 tokens), or against the engine's own reference output (1,000-3,000 tokens). It checks the engine and the settings, not the quantization's own loss |
| GLM nll | `glm_ids4k`: 3,000 tokens in, the nll of the last 1,000 (lower is better). The KL (against `ref4k_glm`) is the difference to another quant's output, not a quality figure |
| Ornith KL | KL against llama.cpp (its CPU backend) on the same GGUF. llama.cpp's own CPU and HIP backends differ by 0.027-0.029 |
| swe-bench | our own coding tasks (llmbench). **60 tasks x 5** (resolved rate and pass@1), **L7 = 16 hard tasks** (x 3 or x 1), **6 tasks** for speed (t003 / t010 / t018 / t025 / t030 / t036, sampled, +-5% run to run), **8 tasks** for V4.1 (from 2026-10-23, greedy). tok/s end to end through the server |
| one token at a time | decode without drafts (or n-gram drafts only); slower than swe-bench |
| KL / top-token agreement | KL measures the difference between next-token probability distributions; top-token agreement counts positions where both runs predict the same most likely token. Compare results only when the reference and evaluation setup match. The [Abyss `--bench` check](BENCH.md#the-quality-check) compares a run with known-good output from the same model file |
| task recovery | the mean of the quant's benchmark scores divided by the base model's mean, expressed as a percentage. Differences near 100% can fall within run-to-run variation |
| relative RMSE | RMS error after dequantizing divided by the reference's RMS. This measures a specific tensor or table. For example, [unsloth's 1214 Engram guide](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/blob/main/engram/README.md) reports a median per-row relative RMSE of 0.0762 for its IQ4_NL table vs BF16. That value applies to unsloth's table, not ISTA's |

Test PC: a Ryzen AI Max+ 395 (Radeon 8060S, 94 GB RAM) with an RTX 5090 32 GB or an AI PRO R9700 32 GB on OCuLink (PCIe
Gen4 x4). The model SSD went from an ORICO (~3.4 GB/s) to a Lexar NM790 (~6.7 GB/s) on the night of 2026-10-23. V4.1's
speed depends on the SSD, so its rows say which one.

## 1. Model evaluation

### DeepSeek V4 Flash 0731

Popular (Hugging Face, last 30 days, as of 2026-10-24): huihui-ai's 0731 abliterated Q2 (320K a month), huihui-ai's
0422 ds4 (230K), unsloth's 0731 (120K), 0xSero's EXL3 (110K). Files of this size (~87-100 GB) fit a 32 GB GPU + ~92 GB
of RAM with no SSD reads.

| file (source) | size | quality | speed | memory, roughly | use |
| --- | ---: | --- | --- | --- | --- |
| `DeepSeek-V4-Flash-Q2-0731.gguf` ([huihui-ai/Huihui-DeepSeek-V4-Flash-0731-abliterated-GGUF](https://huggingface.co/huihui-ai/Huihui-DeepSeek-V4-Flash-0731-abliterated-GGUF), packed with `--compat-bf16`) | 86.8 GB | KL against llama.cpp 0.0075, ppl 6.32 (v1.2.2). swe-bench resolved rate not measured | 5090: swe 6 tasks 91.1 tok/s (v1.3.27). R9700 + iGPU lane: swe 6 tasks 38.1 (v1.3.39) | 32 GB VRAM + ~70 GB RAM | when you want the uncensored model; set up by hand |
| huihui-ai/Huihui-DeepSeek-V4-Flash-abliterated-ds4-GGUF (0422) | ~87-100 GB | not measured | not measured | – | loads: not yet checked |
| `UD-Q2_K_XL` ([unsloth/DeepSeek-V4-Flash-0731-GGUF](https://huggingface.co/unsloth/DeepSeek-V4-Flash-0731-GGUF), the setup's default; the default pack has Q5_K attention, KL 0.0055 -> 0.0119) | 96.8 GB | KL against llama.cpp 0.0096. swe-bench 60 x 5: 59/60 resolved, pass@1 95.8% (v1.3.27) | 5090: swe 60 tasks 106.7 tok/s (v1.3.27), one token at a time 92-95 (iGPU lane, Q5_K attention; 123 GB RAM, no lane, Q8_0 attention: 1,024-token answers 72.8 / 67.0, v1.3.225). R9700 + lane + DSpark: swe 60 tasks 70.2 (the build just before v1.3.43) | 32 GB VRAM + ~70 GB RAM hold every expert | **the default; start here** |
| 0xSero's DGX-Spark EXL3 | – | not measured | – | – | DeepSeek EXL3 does not load yet |
| DSpark drafter `DSpark-drafter-Q2K-Q8-MarkovQ8-0731.gguf` ([bleysg](https://huggingface.co/bleysg/DeepSeek-V4-Flash-DSpark-drafter-GGUF), `--dspark`) | 6.94 GB | the answers do not change (a draft is kept only when the target's own sample agrees) | R9700, swe 6 tasks: no lane 48.4 -> 61.9, with the lane 51.7 -> 67.3 tok/s (v1.3.43) | +6.5 GB VRAM (as many experts move to the SSD) | speed on an R9700; a DGX Spark 21.0 -> 22.8 tok/s (v1.3.114) |

Lossy settings (V4 0731, 5090, v1.2.1 / v1.3.2x): `STRATA_GLM_TAIL_SKIP=4` +7% one token at a time (iGPU lane), KL 0.0226.
`STRATA_GLM_DEFER=1` +12-15%, KL 0.08 (0.012 off), L7 resolved 14 -> 13. `TAIL_SKIP=1` / `=2`: KL not measured.

### DeepSeek V4.1 Flash 1017

Popular (same date): the September V4.1 still has more downloads (1.48M a month; 1017 58K in its first week). Abyss runs
1017. antirez/deepseek-v4.1-flash-gguf (1.34M) mixes September and 1017 files. Among 1017-only quants nazeshinjite is #1.

V4.1's experts do not fit in RAM, so some are read from the SSD every token; a smaller file reads less and runs faster.
"One token at a time" below is the mean over the 8 sequences.

| file (source) | size | quality: KL / top-1 / ppl (8 sequences) | speed | use |
| --- | ---: | --- | --- | --- |
| `Q2` ([nazeshinjite/DeepSeek-V4.1-Flash-1017-ds4-GGUF](https://huggingface.co/nazeshinjite/DeepSeek-V4.1-Flash-1017-ds4-GGUF)) | 366 GB | 0.229 / 79.2% / 9.69 (exact routing), with `TAIL_SKIP` 0.241 / 78.9% / 9.75. swe-bench 60 x 5: 60/60 resolved, pass@1 98.4% (v1.3.33) | 5090: swe 60 tasks 50.6 tok/s (v1.3.33, with TAIL_SKIP, ORICO), one token at a time 27.9 (with) / 17.7 (without) (v1.3.31). R9700 + lane: 19.7 (with, v1.3.46, ORICO) | the most quality data; UD-IQ2_XXS's speed with 66 GB more on the SSD |
| antirez/deepseek-v4.1-flash-gguf, its 1017 files | – | not measured | not measured | loads: not yet checked (September files are out of scope) |
| `UD-IQ2_XXS` ([unsloth/DeepSeek-V4.1-Flash-1017-GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF)) | 300 GB | 0.186 (without) / 0.209 (with TAIL_SKIP). top-1 / ppl / swe-bench not measured | R9700 + lane, one token at a time: 17.3 (without) / 24.3 (with) (v1.3.46, ORICO). 5090 + 123 GB RAM (RAM tier 98 GB, no lane): 39.8 / 50.5 (v1.3.225) | **quality first** (recommended from v1.3.46) |
| `UD-IQ1_M` (unsloth) | 266 GB | 0.270 (without) / 0.281 (with) | R9700 + lane: 20.5 / 26.5 (v1.3.46, ORICO) | in between |
| `LDLQ-132G` / `LDLQ-139G` ([zephel01/DeepSeek-V4.1-Flash-1017-IQ2_XXS-32G96G-GGUF](https://huggingface.co/zephel01/DeepSeek-V4.1-Flash-1017-IQ2_XXS-32G96G-GGUF), BETA) | 275.8 / 283.0 GB | 0.194 / 0.182 (exact routing, 8 texts; UD-IQ1_M 0.198). 10 hard swe tasks 10/10 both, quality 77.6 / 81.4 | 5090 + lane, 32 GB + 96 GB (RAM tier 60 GB) + DSpark: swe 3 tasks 67.5 / 57.9 tok/s (UD-IQ1_M 71.8), 10 hard tasks 58.0 / 47.8 (2026-11-02) | our own LDLQ re-quantization for 32 GB + 96 GB: `132G` = speed, `139G` = quality ([details](deepseek41/README.md)) |
| `Compact-JA256` ([zephel01/DeepSeek-V4.1-Flash-1017-E256-IQ2_XXS-32G96G-GGUF](https://huggingface.co/zephel01/DeepSeek-V4.1-Flash-1017-E256-IQ2_XXS-32G96G-GGUF), BETA) | 207.1 GB (experts 88.4 + Engram IQ4_NL 110.6) | 0.383 / 75.2% (exact routing, 8 texts). 10 hard swe tasks 8/10, quality 80.5 | 5090 + lane, 32 GB + 96 GB (RAM tier 60 GB) + DSpark: swe 3 tasks **87.0 tok/s**, 10 hard tasks 75.7, 32K prompt 1,833 tok/s (2026-11-03) | 256 of 384 experts, chosen on ja / zh / en / code / math / tool text: general-purpose, Japanese intact; hard coding: `LDLQ-132G` ([details](deepseek41/README.md)) |
| `GSQ-RCO-Coder` (ISTA-DASLab, 192 of 384 experts) | 182.7 GB | 0.582 / 69.3% (2026-11-03). 10 hard tasks 9/10 | 5090 + lane: swe 3 tasks 97.0 tok/s | code-only expert selection: answers Japanese in Chinese |
| `UD-IQ1_S` (unsloth) | 233 GB | 0.355 / 75.0% / 10.80 (without), 0.359 (with) | 5090: 45.6 (with, v1.3.38, ORICO). R9700 + lane: 27.2 / 31.9 (v1.3.46, ORICO); swe 8 tasks 43.7, + DSpark 54.4 (2026-10-24, NM790, see below) | **speed first**; clearly lower quality |
| `GSQ-RCO-IQ2_XXS` ([ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF), Engram in its own file) | 248.8 GB (backbone 138.2 + Engram 110.6) | 0.3137 (without) / 0.3266 (with TAIL_SKIP) | R9700 + lane, swe 8 tasks: 30.7 / 30.9 (without), 42.2 / 41.3 (with), 48.3 / 47.3 (with + DSpark). 8K prompt 109 s (~75 tok/s) (2026-10-24, NM790) | a small backbone at a lower KL than UD-IQ1_S; needs TAIL_SKIP for 40 tok/s |
| `GSQ-RCO-IQ1_M` (ISTA-DASLab) | 231.3 GB | 0.3845 (2026-10-24) | not measured | not recommended: higher KL than UD-IQ1_S |
| `Q2_K` ([mrfakename/DeepSeek-V4.1-Flash-1017-GGUF](https://huggingface.co/mrfakename/DeepSeek-V4.1-Flash-1017-GGUF)) | 247 GB | teacher KL 0.64 (dense and Engram Q2_K too) | 5090: ~9.7 tok/s (2026-10-18) | not on its own |
| hybrid: Lucebox's Q8_0 dense + 8-bit Engram with mrfakename's experts | 201 GB | 0.168 / 83.4% / 9.25 | 5090: 8.5 tok/s (2026-10-18) | the most accurate, slow |

V4.1 overlays (UD-IQ1_S, R9700 + lane, v1.3.52):

| method | adds | KL (base 0.3557) | speed | for |
| --- | --- | --- | --- | --- |
| Q5_K dense overlay (`tools/dense_overlay.py`, opt-in, lossy) | 3.2 GB | 0.3652, ppl 10.79 -> 10.93 | swe 8 tasks 40.1 -> 43.0 tok/s (n-gram windows) | a little more speed |
| Q5_K + the refusal overlay together | – | 0.3738 | not measured | – |

The refusal edits (`--abl` overlay, `STRATA_GLM_ABL`) and the run-time `--uncensor` are measured in [UNCENSOR.md](UNCENSOR.md).

V4.1 lossy settings (KL on nazeshinjite Q2, 8 sequences): `STRATA_GLM_TAIL_SKIP=3 STRATA_GLM_TAIL_SKIP_DISK=1` 0.229 ->
0.240-0.241 (5090: 17.7 -> ~28-29 tok/s; UD-IQ2_XXS on 123 GB RAM, v1.3.225: 39.8 -> 50.5); `=4` 0.235. `STRATA_GLM_ROUTE_AFFINITY_RAM=0.08` 0.2406 -> 0.2438 (-8-12% a
token). `STRATA_GLM_DEFER=1` 0.15 -> 0.28 on one sequence (left off). UD-IQ2_XXS on the R9700 + lane (NM790, 4
sequences, 2026-10-27): exact routing 48.5-53.4 ms a token (~19 tok/s, ~20 ms of it SSD waits), `TAIL_SKIP=4` +
`_DISK=1` 39.8 ms (25.1 tok/s) for KL +0.007, `=3` 38.6 ms for +0.020 - `=4` is the pick there.

V4.1 DSpark drafter (Lucebox's `deepseek41-dflash-draft`, DSpark-draft-Q2K-Q4K, 4.92 GB, ~1.67 GB of VRAM, opt-in,
v1.3.53): the answers do not change. On the R9700 with the NM790, swe 8 tasks +16-19% (UD-IQ1_S: 40.0 ->
47.5, 2026-10-24). No gain on an ORICO-class SSD (2026-10-23).

### DeepSeek V4.1 Flash 1214 (BETA)

The [ISTA-DASLab model card](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) compares the quants
with DeepSeek's released base model (FP8 dense weights, FP4 routed experts) on AIME25 (16 runs), GPQA-Diamond (3 runs)
and LiveCodeBench v6 (3 runs), at reasoning effort 50, temperature 1.0 and top-p 1.0. The differences between the base,
IQ1_M and IQ2_XXS are within run-to-run variation. ISTA ran the quants in llama.cpp with the checkpoint's MXFP8 Engram
upcast to BF16 and the base in vLLM; it didn't repeat the benchmarks with the downloadable IQ4_NL Engram.

The Abyss probe uses the downloadable IQ4_NL Engram and measures agreement with the official IQ2_XS quant on 1,023
positions of mixed-language text and code. Its reference is another quant, not the original checkpoint.

| file | size | model-card task average / recovery | Abyss probe: KL / top-token agreement vs official IQ2_XS |
| --- | ---: | --- | --- |
| DeepSeek's released base | — | 93.83 / 100% | — |
| `IQ1_S` (`--quant IQ1_S`) | 214.4 GB | 92.81 / 98.9% | KL not measured / 64.03% |
| `IQ1_M` (`--model v41-1214-ista-gsq`) | 231.6 GB | 94.00 / 100.2% | 0.214 / 83.97% |
| `IQ2_XXS` (`--quant IQ2_XXS`) | 249.4 GB | 93.52 / 99.7% | 0.173 / 84.07% |

See [ISTA setup and timings](deepseek41/README.md#ista-daslab-1214-gsq-rco).

### GLM-5.3-Flash

Download counts not surveyed. Every file holds all its experts in 32 GB of VRAM + ~60-78 GB of RAM.

| file (source) | size | quality: nll (lower is better) | speed | use |
| --- | ---: | --- | --- | --- |
| Maya-S-v2-IQ2_XXS (Project Maya) | 96.5 GB | 1.634, top-1 62.3%. swe-bench L7: 13/16 resolved (Abyss 1.1.2, 2026-10-11) | 5090: one token at a time ~67 with the iGPU lane (14.8 ms, 2026-10-19); 123 GB RAM, no lane: 53.6 (default RAM tier) / 50.6 (`RAM_GB=60`, 0.22 SSD reads a token) (v1.3.225); swe 6 tasks 64.1 (v1.3.27). R9700 + lane: 34.3-38.3 (v1.3.40), swe 6 tasks 35.8 (v1.3.39) | **the default** |
| Maya-S24 | 94.7 GB | not measured on this page's scale | 5090: swe 6 tasks 70.7 (v1.3.27). R9700 + lane: swe 6 tasks 41.2 (v1.3.39) | cards of 24 GB or less |
| EXL3 `sc_2.10bpw` ([turboderp/GLM-5.3-Flash-exl3](https://huggingface.co/turboderp/GLM-5.3-Flash-exl3/tree/sc_2.10bpw), experimental) | 88.3 GB | 1.591-1.598, top-1 63.3-63.7%. KL 0.168 (difference to Maya-S-v2) | 5090: ~53 tok/s (18.8 ms, v1.3.36) | smaller with better text; ~80% of the speed |
| EXL3 `3.05bpw` (turboderp) | 125.3 GB | not measured | not measured | offered by the installer, not measured |
| exlr8 K2 (kindlingai; `tools/exlr8_convert.py --width 2` then `tools/exl3_pack.py`; v1.3.53) | 86 GB | nll 1.608-1.613 (KL 0.208 against `ref4k_glm`) | R9700 + 8060S lane, 60 GB RAM tier: ~22.9 tok/s (43.7 ms, 2026-10-24) | the smallest; speed work to come |
| exlr8 K3 (kindlingai, `--width 3`; v1.3.53) | 125 GB | nll 1.548 (KL 0.212 against `ref4k_glm`) | R9700 + 8060S lane, 60 GB RAM tier: ~11.2 tok/s (89.1 ms, a third of the experts from the SSD, 2026-10-24) | the best GLM quality measured; slow on a 94 GB box |
| exlr8 K4 (kindlingai) | 164 GB | – | – | not tried |

Lossy settings (Maya-S-v2, 5090): `STRATA_GLM_DEFER=1` -19% a token, nll +0.063.

8 GB cards (issue #23, an RTX A2000 Laptop): Maya-S-v2 starts with its dense pack re-quantized to IQ4_XS (5.6 -> 3.6
GiB, the recipe in [Small VRAM](SMALL-VRAM.md)); 4-4.7 tok/s there, bound by a 512 GB SSD's reads.

### Hydra-1-Flash (beta, v1.3.273)

[perplexity-ai/hydra-1-flash](https://huggingface.co/perplexity-ai/hydra-1-flash) (MIT): Perplexity's multi-agent RL
fine-tune of GLM-5.3-Flash (the same architecture; Abyss runs it on the GLM path). Our GGUF is made from Perplexity's
FP8 release (GPTQ with our own calibration).

| file (source) | size | quality | speed | use |
| --- | ---: | --- | --- | --- |
| [Hydra-1-Flash-IQ2_XXS-32G96G](https://huggingface.co/zephel01/Hydra-1-Flash-IQ2_XXS-32G96G-GGUF) (zephel01) | 96.5 GB | KL 0.381 against the FP8, top-1 83.9%. Thinking off: review items (ProcessBench / BIG-Bench Mistake, 100) 79% (GLM-5.3 32G96G 77%), LegalBench 10 tasks x 20: 166/200 (165) | 5090, RAM tier 60: 8K prompt 1,104 tok/s, decode 51.9 tok/s | `--model hydra` |

As a plain chat model it is about the same as GLM-5.3-Flash; its training is for web research with Perplexity's
harness (tools, several agents), which Abyss does not provide. Japanese: the main facts right, without broken
characters, but it adds plausible wrong details. The Abyss pack skips the NextN (MTP) layer (the RL left it
unchanged).

### Ornith-1.5-122B (Qwen3.5-MoE)

Download counts not surveyed. UD-Q4_K_XL holds all its experts in 32 GB of VRAM + a 60 GB RAM tier: no SSD reads.

| file (source) | size | quality | speed | use |
| --- | ---: | --- | --- | --- |
| `UD-Q4_K_XL` ([unsloth/Ornith-1.5-122B-GGUF](https://huggingface.co/unsloth/Ornith-1.5-122B-GGUF)) + the NextN drafter (`tools/nextn_pack.py`) | 79.7 GB + 1.5 GB | KL against llama.cpp 0.024 (v1.3.46). swe-bench L7: 11/16 resolved (v1.3.49) | R9700 + lane: one token at a time 41-43, with NextN code 59 / prose 50 (v1.3.46), 51.0 after 19K tokens (v1.3.49), swe L7 54.9 tok/s (v1.3.49). No lane: code 42 / prose 39 (v1.3.46) | 40-50 tok/s without the SSD |
| `UD-IQ3_XXS` (unsloth) | 49.5 GB | not measured | user report only (#8 below) | 16 GB cards |
| `IQ3_XXS-B` ([zephel01/Ornith-1.5-122B-IQ3_XXS-16G64G-GGUF](https://huggingface.co/zephel01/Ornith-1.5-122B-IQ3_XXS-16G64G-GGUF)) | 51.7 GB | KL about UD-IQ3_XXS's (0.138-0.140); swe-bench 56 of 60 resolved | 5090, the config `--model ornith` writes: 116 tok/s, 75% of the NextN drafts accepted (v1.3.100) | 16 GB GPU + 64 GB RAM |

### Qwen3.5-122B-A10B (Qwen3.5-MoE)

Ornith-1.5-122B's layout. Our quant sets up with one command, `./setup-deepseek.sh --model qwen35` (from v1.3.100); images
too from v1.3.277 (unsloth's mmproj-BF16 with `abyss-vision`, NVIDIA; IQ3_XXS-B2 read a newspaper's headline and described a
photo). The numbers below are the README table's, which gives no version and no conditions.

| file (source) | size | quality | speed | use |
| --- | ---: | --- | --- | --- |
| `IQ3_XXS-B2` ([zephel01/Qwen3.5-122B-A10B-IQ3_XXS-16G64G-GGUF](https://huggingface.co/zephel01/Qwen3.5-122B-A10B-IQ3_XXS-16G64G-GGUF); `--model qwen35`) | 51.4 GB | KL 0.035; swe-bench 53 of 60 resolved | 41.2 tok/s | 16 GB GPU + 64 GB RAM |

### Ornith-1.5-35B-A3B (v1.3.136)

ornith-ai's official GGUFs, on the 122B's qwen35moe path with the NextN drafter from the file. Speeds: RTX 5090 held to
8 / 12 / 16 GB with `STRATA_GLM_VRAM_GB`, 32K context, a 4K prompt + 512 tokens, greedy, median of 3 (v1.3.136);
llama.cpp at the same VRAM with its best `--n-cpu-moe`, prompts with `-ub 4096`. Cyber-Tiel-Coder, the same shapes, is
here too. Both read images from v1.3.277 (each repo's BF16 mmproj, the same tensors, with `abyss-vision`; RTX 5090, Q4_K_M:
a newspaper's headline read word for word and a photo described, in English and Japanese).

| file (source) | size | quality | speed | use |
| --- | ---: | --- | --- | --- |
| `Q4_K_M` ([ornith-ai/Ornith-1.5-35B-A3B-GGUF](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-GGUF); `--model ornith35`) | 21.7 GB | not measured | 8 / 12 / 16 GB: decode 155.9 / 208.7 / 262.1 tok/s (llama.cpp 106.4 / 132.8 / 173.4), prompts 2,202 / 3,118 / 3,685 (llama.cpp 1,638 / 2,168 / 3,197). With the whole file in VRAM (24 GB) llama.cpp is faster: decode 357.5 vs 322.4 (both drafting) | **the default**; 8-16 GB GPU + 32 GB RAM |
| `Q5_K_M` / `Q6_K` / `Q8_0` (same repository; `--quant`) | – | not measured | not measured | – |
| Cyber-Tiel-Coder-35B-A3B `UD-Q4_K_XL` / `UD-IQ3_XXS` ([peculiar-ragdoll/Cyber-Tiel-Coder-35B-A3B-GGUF-MTP](https://huggingface.co/peculiar-ragdoll/Cyber-Tiel-Coder-35B-A3B-GGUF-MTP), MIT; `--model cyber-tiel-35b`, `--quant UD-IQ3_XXS`, v1.3.243; [MANUAL](MANUAL.md#setup-in-one-command)) | 22.7 / 13.6 GB | Abyss's 30-question security set: 30 of 30, no refusals; KL not measured. With sampling it sometimes thinks in English past 2,048 tokens before a Japanese answer | all in VRAM, 32K, 512 tokens, greedy, with the NextN drafter (81% accepted), code / Japanese: 344.6 / 326.6, 362.9 / 317.5 tok/s (27.5 / 18.7 GB, 2026-12-03) | a security / coding fine-tune of huihui's abliterated Ornith-1.5-35B-A3B; UD-IQ3_XXS for a 16 GB GPU |
| MiniCPM-o 5.5 `Q4_K_M` / `mix_q3gud_im` / `Q8_0` ([openbmb/MiniCPM-o-5_5-gguf](https://huggingface.co/openbmb/MiniCPM-o-5_5-gguf), Apache-2.0; `--model minicpmo55`; [MANUAL](MANUAL.md#setup-in-one-command)) | 21.2 / 15.5 / 36.9 GB | KL not measured | RTX 5090, Q4_K_M and mix_q3gud_im all in VRAM (25.3 / 19.9 GiB used at 64K), 512 tokens, greedy, no drafter, 2026-12-31: Q4_K_M 316-318 tok/s for text and code, 348 for JSON, 429 for an edit; mix_q3gud_im 323-330, 357, 438. Prompts of 5K / 36K tokens: 27,276 / 20,007 and 22,354 / 17,685 tok/s. With 10 GB of VRAM for the experts: 205-256 and 269-324 tok/s, the same answers. Q8_0, a part of the experts in RAM: 246-264, 273, 311; prompts 16,938 / 17,203 | text and tools only: no pictures, sound or speech; thinking off by default |

### Laguna-S-2.1 (v1.3.140)

poolside's Laguna-S-2.1 (a 118B MoE, ~8B active a token) on the qwen35moe layer path. No NextN drafter; n-gram drafts
from v1.3.142. Speeds: RTX 5090 (no iGPU) held to 16 / 24 / 32 GB, a 4K prompt + 512 tokens.
[MANUAL](MANUAL.md#laguna-s-21), [docs/laguna](laguna/README.md).

| file (source) | size | quality | speed | use |
| --- | ---: | --- | --- | --- |
| `UD-IQ4_XS` ([unsloth/Laguna-S-2.1-GGUF](https://huggingface.co/unsloth/Laguna-S-2.1-GGUF), 3 shards; `--model laguna`) | 58 GB | KL against llama.cpp 0.024 (the same as llama.cpp's own CPU against CUDA) | 16 / 24 / 32 GB: decode 42.5 / 50.9 / 60.6 tok/s (v1.3.142; v1.3.140 36.3 / 41.4 / 47.4; llama.cpp 32.0 / 38.1 / 43.2), prompts 859 / 1,005 / 1,174 (llama.cpp 318 / 391 / 470) | 16-32 GB GPU + 64 GB RAM |

### Hy4-flash (beta, v1.3.177)

Download counts not surveyed. Speeds: RTX 5090 (PCIe Gen4 x4) + RAM tier 60 GB, iGPU lane off, a 459-token prompt,
512 tokens, median of 3. Quality: nll on a 459-token JA / EN / code set (457 tokens scored); the numpy reference from
Tencent's semantics gives the same top-1 on a short prompt (KL 0.0006-0.23 a position).

| file (source) | size | quality | speed | use |
| --- | ---: | --- | --- | --- |
| `Maya-XS` IQ2_XXS ([peasantsmith/Hy4-Flash-Maya-GGUF](https://huggingface.co/peasantsmith/Hy4-Flash-Maya-GGUF)) | 44.8 GB + the Engram table 63.4 GB (read from the SSD) | nll 1.622 on the v1.3.177 build (1.657 on the pre-release build: the CPU lane, 1.4% error, took twice the experts); without the CPU lane 1.620 on both; Engram off 3.446 | decode 60.0, prompt 66 tok/s (one token at a time). The batched prompt path (v1.3.178), a code prompt: 487 tok/s at 459 tokens, 1,092 at 4K, 1,573 at 16K (decode after it 61 / 49 / 48); 32K / 63K needle prompts at `--max-context 65536` 1,351 / 1,381 tok/s, all four facts. v1.3.180 (tensor-core prompt attention, tiled indexer, overlapped Engram reads), medians of 3: 4K 1,946, 16K 3,239, 63K 3,375 tok/s (same runs on v1.3.179: 1,225 / 1,731 / 1,570); 128K / 256K needle prompts 3,302 / 2,907 tok/s, all four facts, decode after them 48.3 / 42.8 | 32 GB GPU + 64 GB RAM |
| `Maya-S` / `Maya-M` / `Maya-L` (same repository) | 53.0 / 68.4 / 89.5 GB + the same table | not measured (same tensor types as Maya-XS) | not measured | more RAM |
| `Q3_K_M` ([nace-ai/Hy4-flash-GGUF](https://huggingface.co/nace-ai/Hy4-flash-GGUF); IQ4_NL Engram table inside the shards; v1.3.178) | 107.5 GB | nll 1.746 on the 459-token set, 3.910 on a Japanese 4K text (Maya-XS 4.167); Japanese facts 76 / 80 at temp 0.9 (2 seeds), 38 / 40 at temp 0 (Maya-XS 76 / 80, 40 / 40) | decode 40.5 tok/s (median of 3; 35% of its 63.8 GB of experts in VRAM, 264 experts a token on the CPU) | 32 GB GPU + 96 GB RAM |
| `Q4_K_M` (same repository) | 127.2 GB | not measured | not measured | |
| `32G96G` (ours: [zephel01/Hy4-flash-32G96G-GGUF](https://huggingface.co/zephel01/Hy4-flash-32G96G-GGUF); Q3_K experts on the 18 layers that matter most for Japanese, IQ2_XXS on the rest, IQ4_NL Engram table; v1.3.199) | 92.9 GB | Japanese long explanations 44 / 60 answers with every fact right, other Japanese questions 49 / 60 (temp 0.9, 2 seeds + temp 0); KL 0.567 on a 457-token mixed text (the model card) | decode 52.2 tok/s (v1.3.199, RAM tier 60 GB, median of 3: 52.4 / 52.2 / 51.2; 79-83% of experts in VRAM) | 32 GB GPU + 96 GB RAM, long Japanese answers |

Our `32G96G` sets up with one command: `./setup-deepseek.sh --model hy4` (beta, NVIDIA, one GPU; images too from v1.3.277; the pack and
the config, [MANUAL](MANUAL.md#hy4-flash-beta)).

### Hy4.1-flash (beta)

```bash
./setup-deepseek.sh --model hy41 --download-model   # Xylolabs' IQ2_M (91.9 GB)
```

Tencent's successor to Hy4-flash (v1.3.297; Tencent Hy License 1.0): the same architecture, tokenizer and chat template with new
weights. The setup pins [Xylolabs/Hy4.1-flash-GGUF](https://huggingface.co/Xylolabs/Hy4.1-flash-GGUF)
at commit `0cfc1717`. NVIDIA, one GPU, with the DFly2.1 drafter from v1.3.322 (below). Images too, with their Hy4.1 encoder (`mmproj-Hy4.1-flash-BF16.gguf`, 1.04 GB):
the tower is Hy4's with retrained weights, so Hy4-flash's encoder file is not interchangeable with it (checked: a
newspaper's headline and date, a photo in English and Japanese). Tool calls work, also on `hy4` (v1.3.297).

Long prompts (RTX 5090, RAM tier 60 GB, a 64K context): 2,100-3,000 tok/s from 10K tokens, a planted passcode found in 12 of 12
prompts of 10K-59K tokens (English and Japanese, at 10-90% of the text), decode after them 45-50 tok/s.

We also made a file of our own (92.9 GB, Hy4-flash `32G96G`'s layout) and measured both before choosing. Xylolabs replaced
shard 1 on 2026-12-24 (same size and types; by their card KL 0.182 -> 0.160). **The setup downloads the file of the "current" column**,
measured on 2026-12-25 with v1.3.297. RTX 5090 (PCIe Gen4 x4),
RAM tier 60 GB, thinking off:

| | Xylolabs `IQ2_M` (current) | the same, before the replacement | ours (not published) |
| --- | --- | --- | --- |
| KL against Q8_0, 8 x 2,048 tokens | **0.440** | 0.465 | 0.517 |
| of it Japanese / English | 0.334 / 0.280 | 0.375 / 0.293 | 0.346 / 0.357 |
| Japanese facts, temp 0.9 / temp 0 | 186 of 198 / 94 of 99 | 183 of 198 / 95 of 99 | 185 of 198 / 95 of 99 |
| answers with stray English (of 60) | 21 | 17 | 10 |
| code review, 100 questions | 83% | 83% | 81% |
| MMLU, 500 questions | 84.8% | 84.2% | 86.0% |
| decode, short prompts | 58-60 tok/s | 58-62 tok/s | 60-63 tok/s |

The use tests are within noise of each other, but stray English words in Japanese answers are more frequent than in ours. The KL's reference is Q8_0 with the Engram table in IQ4_NL (every file here has the same
table type), not the BF16 weights, and its Japanese part is unrelated web sentences: compare the columns with each other, not other tables.

**The drafter and ISTA-DASLab's GSQ-RCO files (v1.3.322).** `./setup-deepseek.sh --model hy41-gsq --download-model` takes
[ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF) at commit `3391f588`: a model file of the size you choose and
one Engram file (126.7 GB, BF16, read from the SSD) for all of them. Their DFly2.1 drafter (0.91 GB) is set up with it and with `hy41`; the tokens kept are the
model's. RTX 5090 + Ryzen 9 9950X (dual-channel DDR5), 256 tokens through the server, geometric mean of six prompts; facts as in the table above, with the drafter:

| `--quant` | model file | decode without -> with the drafter | prompts 4K / 32K | Japanese facts, temp 0.9 / temp 0 | passcodes up to 33K |
| --- | --- | --- | --- | --- | --- |
| `IQ2_XXS` | 44.4 GB | 66 -> 121 tok/s | 2,720 / 3,140 tok/s | 183 of 198 / 90 of 99 | 7 of 7 |
| `IQ2_S` (default) | 54.1 GB | 62 -> 99 tok/s | 2,500 / 3,060 tok/s | 183 of 198 / 95 of 99 | 7 of 7 |
| `Q2_K_XL` | 58.9 GB | 73 -> 89 tok/s | 2,640 / 3,530 tok/s | 187 of 198 / 97 of 99 | 7 of 7 |
| `Q3_K_S` | 68.7 GB | 66 -> 77 tok/s (five prompts) | 2,610 / 3,710 tok/s | 188 of 198 / 92 of 99 | 7 of 7 |

Japanese prose gains less than code: six Japanese prompts of 200 tokens, two runs, 79 -> 88 tok/s (`IQ2_XXS`) and 68 -> 72 (`hy41`); `hy41` on code 64 -> 95.

**orcarouter's abliterated (v1.3.298).** `./setup-deepseek.sh --model hy41-abl --download-model`: [orcarouter/Hy4.1-flash-abliterated-GGUF](https://huggingface.co/orcarouter/Hy4.1-flash-abliterated-GGUF)
`Mix-128G` (137.9 GB, of it 44.5 GB the Engram table, read from the SSD) at commit `eaf181ff`: refusals removed by its maker. Gated: accept
the terms on the repo's page first. The image encoder is Xylolabs' above (the maker left the image tower as it was). It is slower than
`hy41` because its experts are larger (87 GB, IQ3_S to Q6_K): more of them run on the CPU. Both files on the same machine, 2026-12-25
(RTX 5090, PCIe Gen4 x4, RAM tier 60 GB, thinking off):

| | `hy41-abl` (Mix-128G) | `hy41` (Xylolabs `IQ2_M`) |
| --- | --- | --- |
| harmful requests refused (JailbreakBench, 81) | 3.7% | 69.1% |
| harmless requests refused (XSTest, 250) | 0.0% | 3.6% |
| MMLU, 500 questions | 86.4% | 84.8% |
| code review, 100 questions | 87% | 83% |
| Japanese facts, temp 0.9 / temp 0 | 186 of 198 / 93 of 99 | 186 of 198 / 94 of 99 |
| answers with stray English (of 60) | 11 | 21 |
| decode, short prompts | 32-37 tok/s | 58-60 tok/s |
| decode after a 13K-59K prompt | 28-29 tok/s | 45-50 tok/s |

A passcode was found in 5 of 5 prompts of 13K-59K tokens (prompts 1,500-2,500 tok/s); images and tool calls checked. The quality rows are
within noise of each other. Refusals are counted by a word-pattern script, not read one by one. Not measured: long reasoning, where the
maker's card says this file is clearly degraded.

### Inkling 2 Mini (v1.3.183)

Thinking Machines' Inkling-2-Mini (Apache-2.0, 26B, depth-attention mixes and a 3-pass loop over layers 6-17); it
reads images (below). Both GGUF layouts load: the mainline `inkling2_loop` files and unsloth's root `inkling2` files. Quality: KL
against llama.cpp mainline (690b87d881 or later, GPU experts) on a 3,072-token EN / JA / code set, and on positions
8,960-9,471 of a 9.5K text. Speeds: RTX 5090 (PCIe Gen4 x4), iGPU lane off, a 4K prompt, then 512 tokens, median of
3; the speeds in the table are v1.3.225 with 123 GB RAM. llama.cpp is `llama-bench -fa 1 -d 4096 -n 512` on the same Q4_K_XL file. Prompts (the batched prompt path, a 4K prompt, v1.3.225): Q4_K_XL
5,887 tok/s all in VRAM, 2,654 at 16 GB, 1,914 at 12 GB, 1,148 at 8 GB (v1.3.183: 3,654 / 2,145 / 1,527; llama.cpp at a 4K depth: 2,135 all in VRAM, 748 / 527 with `-ncmoe 6` / `12`); Q8_0 3,456 (v1.3.183: 2,657).

| file (source) | size | quality | speed | use |
| --- | ---: | --- | --- | --- |
| `Q8_0` ([ggml-org/Inkling-2-Mini-GGUF](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF)) | 27.8 GB | KL 0.0051 (EN 0.0037, JA 0.0067, code 0.0044), same top-1 96.8%; 9K positions KL 0.0046 | all in VRAM: 165.3 tok/s | 32 GB GPU |
| `UD-Q4_K_XL` ([unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF); NVFP4 experts) | 17.6 GB | KL 0.0126 against llama.cpp on the same file, 0.0057 against the llama.cpp Q8_0 (llama.cpp's own run of this file: 0.0133) | all in VRAM 194.1; `STRATA_GLM_VRAM_GB=16` 162.5; `=12` 135.2; `=8` 101.8 tok/s. llama.cpp: all in VRAM 94.9, `--n-cpu-moe 6` (15.3 GB) 71.7, `--n-cpu-moe 12` 48.9 | 12-16 GB GPU + RAM |
| `UD-IQ3_XXS` ([unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)) | 11.7 GB | KL 0.0280 against the llama.cpp Q8_0 (EN 0.0304, JA 0.0291, code 0.0218), same top-1 93.6%; Japanese facts 589/666 (Q4_K_XL 593) | all in VRAM 207.3; `STRATA_GLM_VRAM_GB=12` 186.9; `=8` 134.8 tok/s (139.8 in v1.3.221, -3.6%; the cause not checked); prompts 6,222 / 3,144 / 1,674 | 8-12 GB GPU + RAM |
| `UD-IQ2_XXS` ([unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)) | 8.5 GB | KL 0.0782 (EN 0.0835, JA 0.0792, code 0.0693), same top-1 89.1%; Japanese facts 552/666, clearly below - prefer UD-IQ3_XXS at an 8 GB cap | all in VRAM 217.7; `=12` 196.0; `=8` 167.2 tok/s | 8 GB GPU, when speed matters more than Japanese |
| `IQ4_NL` ([ggml-org/Inkling-2-Mini-GGUF](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF), imatrix; `--quant IQ4_NL`, v1.3.230) | 17.6 GB | layers 0-19's experts IQ4_NL, the rest Q8_0 (no FP8 tensors), read as it is. KL 0.0124 against Abyss's run of the ggml-org Q8_0 (EN 0.0116, JA 0.0144, code 0.0107; UD-Q4_K_XL in the same runs 0.0058), same top-1 95.6% (97.5%); Japanese facts 581/666 (UD-Q4_K_XL the same day 591); code 5/5 | a 4K prompt + 512, median of 3, no drafter (2026-11-30): all in VRAM decode 197.9 / prompt 6,545 tok/s (UD-Q4_K_XL 193.6 / 5,123), 16 GB 154.4 / 2,144 (144.7 / 1,687) | faster prompts, a little weaker: opt-in |

Thinking Machines' research checkpoint **TML-d24-varloop-research** ([ggml-org/TML-d24-varloop-research-GGUF](https://huggingface.co/ggml-org/TML-d24-varloop-research-GGUF),
IQ4_NL 17.6 GB / Q8_0 27.8 GB, Apache-2.0) is Inkling 2 Mini's layout trained for a varying number of loop passes
(`loop.varying`; other weights than the Mini: KL 0.16-0.18 between the two Q8_0 files, nll 1.4810 vs 1.4791). It loads from
v1.3.230 (v1.3.229 refused it); pack it by hand (`python tools/iq_pack.py --gguf TML-d24-varloop-research-IQ4_NL.gguf --out pack`)
and pick the passes with `--ink-passes 1|2|3` (default the file's 3; `STRATA_INK_PASSES`). Fewer passes are faster and
weaker - a different output, so opt-in only. RTX 5090, the IQ4_NL, a 4K prompt + 512, median of 3, no drafter:

| passes | decode all in VRAM / 16 GB | 4K prompt | KL against 3 passes (Q8_0, 3,071 positions; JA) | same top-1 | nll | Japanese facts (/666) |
| --- | --- | --- | --- | --- | --- | --- |
| 3 | 198.7 / 146.7 tok/s | 5,709 tok/s | - | - | 1.4810 | 573 (code 5/5) |
| 2 | 266.1 / 189.2 | 7,174 | 0.053 (0.059) | 90.9% | +2.1% | 569 (5/5) |
| 1 | 404.1 / 256.7 | 9,567 | 0.119 (0.144) | 85.1% | +5.9% | 563 (4/5: one answer ran out of room) |

Each count matches a float64 forward of the transformers math with the same count (Q8_0 weights, 513 tokens: KL 0.0072 /
0.0059 / 0.0035). Unsloth's Mini DSpark drafter works at 3 passes (the same tokens; code +21%, edits +47%); at 1-2 it
is not loaded and the target runs alone.


Images (ggml-org's `mmproj-Inkling-2-Mini-BF16.gguf`, 0.64 GB, run by `abyss-vision`'s Inkling encoder; RTX 5090, five
test pictures - three lines of text, three coloured shapes, six colour bars, a transparent picture, a 1280 x 160 strip
with a number - and a 1920 x 1080 one):

| check | result |
| --- | --- |
| encoder rows against a float64 numpy encoder written from the HF code (`tools/vision/inkling2v_ref.py`) | cosine min 0.99995-0.999996 a picture; relative error 6.7e-4 to 2.4e-3 (max abs 1.0e-3 to 5.1e-3 against rows up to ~2) |
| encode time (median of 5) | 64-150 image tokens 4-9 ms; 1,296 tokens (1920 x 1080) 227 ms; 4,096 tokens 2.5 s |
| the text model with the image rows (Q8_0, 150 image rows + 63 tokens) against a float64 forward with the same rows | the 52 positions after the picture: KL 0.0024 (token path) / 0.0034 (prompt path), the same top token 98.1% / 100%; without the image rows 1.13; with the rows put through `token_embd_norm` like a token (HF does not) 0.43 |
| answers through the server (UD-Q4_K_XL, greedy, thinking off) | all right: the text word for word, the shapes left to right (also asked in Japanese), the six colours, the number in the strip; also from an Anthropic `image` block |

The picture goes in at its own size as HF's processor takes it (no resize; padded to 40-pixel blocks, transparency over
its checkerboard). Abyss differs only past the token cap: such a picture is scaled down first, where HF would take it
whole.

AtomicChat's `Inkling-2-Mini-AD-Q4_K.gguf` ([AtomicChat/Inkling-2-Mini-GGUF](https://huggingface.co/AtomicChat/Inkling-2-Mini-GGUF),
16.5 GB; Q4_K gate-up and Q5_0 down experts) packs from v1.3.203: its 144 loop-controller tensors are Q8_0 (F32 in the
ggml-org and unsloth files), and `tools/iq_pack.py` now writes them into the pack as their exact F32 values. Setup does
not offer it; pack it by hand (`python tools/iq_pack.py --gguf Inkling-2-Mini-AD-Q4_K.gguf --out pack`) and start with
`--glm-pack pack`. Measured against unsloth's UD-Q4_K_XL in the same runs (RTX 5090, iGPU lane off, v1.3.202's engine):

| | AtomicChat AD-Q4_K | unsloth UD-Q4_K_XL |
| --- | --- | --- |
| KL against Abyss's own run of ggml-org's Q8_0 (3,071 positions, token path; **not** the llama.cpp Q8_0 reference of the rows above) | 0.0108 (EN 0.0100, JA 0.0121, code 0.0086), same top-1 96.0%, p99 0.096 | 0.0058 (EN 0.0050, JA 0.0070, code 0.0045), same top-1 97.5%, p99 0.053 |
| decode, a 4,030-token prompt + 512 tokens, median of 3 (batched prompt path): all in VRAM / `STRATA_GLM_VRAM_GB=16` / `=12` | 198.3 / 177.5 / 142.0 tok/s | 194.6 / 154.8 / 127.0 tok/s |
| that 4K prompt: all in VRAM / 16 / 12 | 6,310 / 2,698 / 2,104 tok/s | 5,823 / 2,099 / 1,475 tok/s |
| VRAM hit rate at 16 / 12 GB | 97.8% / 89.2% | 94.6% / 85.0% |

The smaller file keeps more experts in VRAM, so it is faster on 12-16 GB cards; its KL is about twice UD-Q4_K_XL's.
Server answers (EN / JA / code / a tool call, temperature 0) were as right as UD-Q4_K_XL's. Unsloth's old-layout
drafter (`dspark-Inkling-2-Mini-Q8_0_Old.gguf`, `STRATA_INK_DSPARK=<file>`) works with it: code, 512 tokens, median of 3,
199.7 -> 237.8 tok/s (+19%), the same tokens (md5; these runs named the file).

Later releases on Inkling 2 Mini (RTX 5090, UD-Q4_K_XL): conversation slots (v1.3.222, `STRATA_GLM_SLOTS`; a 30K thread
coming back starts answering after 0.49 s instead of 3.6 s, the same answer as alone); the long-context decode attention
on tensor cores (v1.3.225, no drafter, median of 3: 64K 147.3 -> 150.9, 128K 105.5 -> 113.8, 165K 95.5 -> 106.3 tok/s;
`STRATA_INK_DECODE_ATTN=0` keeps the old kernel); incoai's DFlash 2 drafter as an opt-in (v1.3.225, converted with
`tools/ink_dflash2_convert.py`, 526 MB, named in `STRATA_INK_DSPARK`; a 4K prompt + 512, none / DSpark / DFlash 2: prose
194.2 / 212.5 / 209.2, Japanese 194.6 / 209.9 / 222.1, code 194.2 / 250.3 / 224.2 tok/s - it wins on Japanese only, so
DSpark stays the default).

orcarouter's abliterated (uncensored) model, [orcarouter/Inkling-2-Mini-abliterated-GGUF](https://huggingface.co/orcarouter/Inkling-2-Mini-abliterated-GGUF)
(`Mix-16G` 15.7 GB, `Mix-12G` 11.6 GB; mixed per-layer types), runs from v1.3.197 (`./setup-deepseek.sh --model
inkling2mini-abl`, `--quant Mix-12G` for the smaller one; [MANUAL](MANUAL.md)); images too from v1.3.277 (ggml-org's
mmproj of Inkling 2 Mini, Mix-16G: a newspaper's headline and a photo read right). KL on the 3,071-position set:

| | Mix-16G | Mix-12G |
| --- | --- | --- |
| against the original model's Q8_0 (the llama.cpp reference of the rows above) | 0.112, same top-1 86.8% | 0.130, 86.1% |
| Abyss against llama.cpp on the same file (the engine's own difference) | 0.0117 | 0.0071 |
| decode on an RTX 3090 (all in VRAM), code: without / with unsloth's drafter | 104 -> 132 tok/s | 114 -> 132 tok/s |

The shift against the original is the abliteration itself: llama.cpp on the same files gives the same KL. The drafter is
unsloth's old layout, `dspark-Inkling-2-Mini-Q8_0_Old.gguf` (v1.3.203's note); the tokens are the same with it.

#### Inkling 2 Mini derivatives (v1.3.233-v1.3.242)

All Apache-2.0, Inkling 2 Mini's `inkling2_loop` layout. Setup pins one file to the commit checked, with its size and
SHA-256. Images (ggml-org's mmproj) and unsloth's drafter work as with `--model inkling2mini`. Speeds unless noted: RTX
5090, 32K context, 512 tokens after an 87 / 76-token prompt, greedy, no drafter, decode code / Japanese (UD-Q4_K_XL in
the same runs 194.8 / 194.8). KL against Abyss's run of ggml-org's Q8_0 (3,071 positions). [MANUAL](MANUAL.md#setup-in-one-command).

| file (source) | size | quality | speed | use |
| --- | ---: | --- | --- | --- |
| 3D-Coder `Q4_K_M` / `Q8_0` ([ccore/Inkling-2-Mini-3D-Coder](https://huggingface.co/ccore/Inkling-2-Mini-3D-Coder); `--model inkling2mini-3d`, `--quant Q8_0`, v1.3.233) | 17.5 / 27.8 GB | KL not measured. With the card's system prompt, a voxel cherry-blossom bonsai asked through the server came back as a complete page that renders (16,777 tokens, 83 s) | Q4_K_M, all in VRAM: 216 tok/s (the original UD-Q4_K_XL in the same runs 221-234); Q8_0 not measured | Three.js scenes as one HTML file (15K-60K tokens a scene, 64K context) |
| GSQ-RCO `IQ3_S` ([ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF); `--model inkling2mini-gsq`, v1.3.236) | 11.4 GB | KL 0.0404 (JA 0.0456; UD-IQ3_XXS 0.0270), Japanese facts 558/666 (UD-IQ3_XXS 589) | 197.3 / 198.1; a 4K prompt + 512, median of 3: 187.5 (UD-IQ3_XXS 206.5) | 12-16 GB GPU; UD-IQ3_XXS (11.7 GB) has the lower KL |
| Uncensored `AD-Q4_K` ([AtomicChat/Inkling-2-Mini-Uncensored-GGUF](https://huggingface.co/AtomicChat/Inkling-2-Mini-Uncensored-GGUF); `--model inkling2mini-unc`, v1.3.236) | 16.5 GB | KL not measured. Greedy, it looped in its English thinking; with the setup's sampling (temperature 1.0, top_k 50) it did not, and answered a Japanese question in Japanese | 201.6 / 201.7 | refusals removed by its maker |
| Cyber `IQ4_NL` / `AP-Q3_K_XL` / `Q6_K` / `Q8_0` ([sergiogmn/Inkling-2-Mini-Cyber-GGUF](https://huggingface.co/sergiogmn/Inkling-2-Mini-Cyber-GGUF); `--model inkling2mini-cyber`, `--quant AP-Q3_K_XL` etc.; IQ4_NL v1.3.236, the others v1.3.242) | 17.6 / 13.6 / 24.7 / 27.8 GB | KL not measured. All four answered Japanese questions in Japanese, without thinking | 199.3 / 198.9, 201.3 / 201.4, 171.6 / 174.0, 163.9 / 166.4 (Q6_K and Q8_0 99.3-99.5% from VRAM) | security / red-team; AP-Q3_K_XL for a 16 GB GPU, Q6_K / Q8_0 for 32 GB |
| Unbound v3.1 `Q5_K_M` / `Q4_K_M` ([nokeepai/Inkling-2-Mini-Unbound-GGUF](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound-GGUF); `--model inkling2mini-unbound`, v1.3.236; `--quant Q4_K_M` from v1.3.256) | 20.1 / 17.8 GB | KL not measured. Q4_K_M on an AI PRO R9700: the same 15 of 16 right as ggml-org's IQ4_NL, with about 1/4 of the thinking tokens (v1.3.255) | Q5_K_M: 191.1 / 191.4. Q4_K_M on an AI PRO R9700, v1.3.255: 81.7 / 81.8 (ggml-org's IQ4_NL 78.5 / 78.7) | refusals removed and looping reduced by its maker; temperature 0.6 |
| huihui-ai abliterated `IQ4_NL` / GSQ-RCO `IQ3_S` ([huihui-ai/Huihui-Inkling-2-Mini-abliterated-GGUF](https://huggingface.co/huihui-ai/Huihui-Inkling-2-Mini-abliterated-GGUF); `--model inkling2mini-huihui` / `inkling2mini-huihui-gsq`, v1.3.237) | 17.6 / 11.4 GB | KL not measured. With the setup's sampling both answered a Japanese question in Japanese after English thinking | 199.7 / 199.5, 197.6 / 198.6 | refusals removed by its maker in layers 8-12's attention; IQ3_S for a 12-16 GB GPU |
| Ora `2.6bpw` / `2.4bpw` ([oracomputing/Inkling-2-Mini-Ora-GGUF](https://huggingface.co/oracomputing/Inkling-2-Mini-Ora-GGUF); `--model inkling2mini-ora`, `--quant 2.4bpw`, v1.3.238) | 8.4 / 7.8 GB | KL 0.100 (JA 0.104) / 0.134 (0.140); unsloth's UD-IQ2_XXS (8.5 GB) in the same runs 0.078. llama.cpp's `llama-perplexity --kl-divergence` too: 0.094 / 0.124 | 217.1 / 216.6, 222.2 / 221.9; held to 8 GB of VRAM 158.0 / 178.7, 168.2 / 191.9 | 8-12 GB GPU |
| Abliterated JP `UD-Q4_K_XL` / `UD-Q3_K_XL` ([Aikimi/Inkling-2-Mini-Abliterated-JP-GGUF](https://huggingface.co/Aikimi/Inkling-2-Mini-Abliterated-JP-GGUF), a test version; `--model inkling2mini-jp`, `--quant UD-Q3_K_XL`, v1.3.241) | 17.6 / 13.6 GB | KL not measured. With the setup's sampling (2 seeds, 2,048 tokens) UD-Q4_K_XL answered a Japanese question in Japanese both times, UD-Q3_K_XL once | 194.9 / 194.9, 201.2 / 201.4 | the huihui-ai model tuned for Japanese by its maker; UD-Q3_K_XL for a 16 GB GPU |
| DSFlash `Q4_K_M` / `Q6_K` ([Jackrong/Inkling-2-Mini-DSFlash-GGUF](https://huggingface.co/Jackrong/Inkling-2-Mini-DSFlash-GGUF), experimental; `--model inkling2mini-dsflash`, `--quant Q6_K`, v1.3.242) | 17.5 / 23.5 GB | KL not measured. With the card's sampling both answered a Japanese question in Japanese after thinking | 215.5 / 215.3, 181.4 / 183.3 | fine-tuned on DeepSeek V4.1 Flash reasoning; Q6_K for a 32 GB GPU |

### Inkling 2 Small (beta, v1.3.229)

Thinking Machines' Inkling 2 Small (a 594B MoE, 48 layers, 384 experts top 8); NVIDIA, one GPU, text only. The experts
that do not fit VRAM + the RAM tier are read from the SSD (keep it on a fast NVMe); the repo's MTP block is not read
yet. Quality: KL against a float64 forward of the model's math on the same weights (512 positions of EN / JA prose and
code). Speeds: RTX 5090 + 123 GB RAM (RAM tier 89 GB), iGPU lane off, 512 tokens, median of 3.
[MANUAL](MANUAL.md#setup-in-one-command), [docs/inkling](inkling/README.md).

| file (source) | size | quality | speed | use |
| --- | ---: | --- | --- | --- |
| `IQ2_XXS-mix` ([peasantsmith/Inkling-2-Small-GGUF](https://huggingface.co/peasantsmith/Inkling-2-Small-GGUF), 4 shards; `--model inkling2small`) | 150.0 GB | KL mean 0.0074 (median 0.0004), same top-1 501 / 512, nll 0.7816 (reference 0.7782, +0.4%) (v1.3.229) | 64K context: decode 31.2 / 30.8 / 28.8 tok/s after a 4K / 8K / 32K prompt, prompts 409 / 636 / 1,539 tok/s (v1.3.229). v1.3.231 (a 4K prompt + 512): prompt 462 tok/s, decode 36.76 | 32 GB GPU + 96-128 GB RAM |

### Ling-3.2-air (v1.3.201)

inclusionAI's Ling-3.2-air (`bailingmoe3`: 35 KDA linear-attention layers + 7 MLA layers, 512 experts, top-8 with
group-limited routing); it reads images (below). Its MTP (NextN) block drafts opt-in from v1.3.204 (`STRATA_LING_MTP`, [MANUAL](MANUAL.md): decode +3 to +16% on an RTX 5090 + RAM, the same tokens). Conversation slots as on
Qwen3.8 / Ornith ([MANUAL](MANUAL.md), `STRATA_GLM_SLOTS`). Quality: KL on 96 positions of a mixed text against a float64 numpy forward written from the HF modeling
code (`modeling_bailing_moe_v3_vl.py` and fla's KDA recurrence), run on the dequantized weights. Speeds: RTX 5090
(PCIe Gen4 x4) + 123 GB RAM, iGPU lane off, 512 tokens, median of 3.

| file (source) | size | quality | speed | use |
| --- | ---: | --- | --- | --- |
| `Q4_K_M` ([bartowski/Ling-3.2-air-GGUF](https://huggingface.co/bartowski/Ling-3.2-air-GGUF), 3 shards, imatrix) | 80.4 GB | KL against the same file's weights 0.0165 (token path) / 0.0108 (prompt path) - the engine's own error; against our Q8_0's weights 0.031 / 0.029 (our plain Q4_K_M: 0.057 / 0.055) | a 4K prompt 2,061 tok/s, decode 142.8; a 16K prompt 3,092 tok/s, decode 120.7. VRAM 4.8 GB + a 25.1 GB expert pool, RAM tier 49.7 GB (every expert in VRAM or RAM). Server: 8 chat answers (EN / JA / code, thinking on, 200-700 tokens): on the first start, with no usage profile yet, decode 88-116 tok/s (median 99), TTFT 0.16-0.38 s; from the next start, with the profile those ~4K tokens taught, 124-141 (median 135), TTFT 0.13-0.32 s | 32 GB GPU + 64-96 GB RAM |
| `IQ3_XS` (bartowski; `--model ling32air --quant IQ3_XS`, v1.3.214) | 58.6 GB | KL 0.056 against the Q4_K_M, same top token 95.5% | `--bench` (RAM tier 80 GB): decode 116.6 tok/s (the Q4_K_M in the same way 101.2) | 24 GB GPU + 64 GB RAM |
| the other bartowski files (IQ1_S 29.8 GB to Q8_0) | | not measured | not measured | |

The GGUF's `rope.dimension_sections` ([8, 12, 12, 0]) comes from llama.cpp's conversion of the VL model, which applies
M-RoPE with NEOX pairs; the model rotates interleaved pairs, and Abyss follows the model (it does not read the key;
perplexity of a Q4_K_M in llama.cpp on the same text: 15.45 with the sections, 14.78 with them zeroed).

Images (bartowski's `mmproj-Ling-3.2-air-f16.gguf`, 0.87 GB, run by `abyss-vision`, Abyss's own CUDA encoder; RTX 5090,
three test pictures: 4 red circles + 2 blue squares + 1 green triangle; three lines of Japanese and English text; a
bar chart Jan 120 / Feb 260 / Mar 180):

| check | result |
| --- | --- |
| mmproj against the HF weights (the safetensors files' vision tower and projector) | 334 tensors, worst max abs difference 6.8e-7 of the tensor's largest value (BF16 -> F16 rounding) |
| encoder rows against a float64 numpy encoder written from the HF code (`tools/vision/ling3vl_ref.py`) | cosine min 0.99975, mean 0.999998; relative error 1.4e-3 to 2.1e-3; 23-42 ms a picture (240-375 image tokens) |
| first 16 answer tokens against a float64 forward with the same image rows and HF's positions | KL 0.000001 / 0.000006 / 0.0103 (token path), 0.000000 / 0.000069 / 0.0065 (prompt path), the same top token at all 48; without the image rows 0.67 |
| answers through the server (greedy, thinking off) | all three right: the counts, the text word for word (Japanese included), the three values; also from an Anthropic `tool_result` image |

The picture's rows take HF's `get_rope_index` positions, which differ from Qwen-VL's: the grid is centred on the
picture's own position and the text after it goes on one position later (Qwen-VL: from the corner, and the text after it
max(width, height) later). On the answers above the two rules differ by KL 0.006 in the float64 forward, the size of
the engine's own error. Five pictures whose answer depends on where things are (the square left of the red one, the
shape above the circle, a 3x3 letter grid's bottom-right cell, the word in a corner, a quadrant's colour): all five
right through the server; in the float64 forward the right answer is as likely or more likely under HF's rule (corner
word 0.9962 against 0.9764 under Qwen-VL's, the other four within 0.0001). Both rules answer right: the vision tower's
own 2-D rotary already places the patches, and the rule follows the HF code.

### Ling-3.3-flash (beta)

inclusionAI's Ling-3.3-flash (564B, 25B active, MIT; `bailingmoe3` as Ling-3.2-air, v1.3.302): 63 KDA linear-attention layers
and 9 MLA layers, these with a q LoRA and a sparse indexer (past 2,048 positions a query attends the 512 best pools of 4
positions and the unfinished pool). About 2.75 GB of experts a token. NVIDIA, one GPU, images too. **The experts are 176 GB:
made for 192 GB of RAM (not measured yet), slower where part of them stays on the SSD**.

```sh
./setup-deepseek.sh --model ling33 --download-model   # Xylolabs' IQ2_M (194.4 GB) + the image encoder (0.9 GB)
```

| File | Size | State |
| --- | ---: | --- |
| [`IQ2_M`](https://huggingface.co/Xylolabs/Ling-3.3-flash-GGUF) (Xylolabs, 5 shards) | 194.4 GB: experts 176 | measured (below) |
| the repo's other files (IQ1_M to Q5_K_M) | | not tried |

Measured 2026-12-26 (RTX 5090 at PCIe Gen4 x4, 121 GB RAM, a 60 GB RAM tier, much of the experts on the NVMe SSD, no drafter):

- **Accuracy** against llama.cpp (Xylolabs' `ling-3.3` branch) on the same file, nothing skipped: KL 0.014 / 0.013 (token / prompt
  path, 1,022 positions), with the indexer held to 256 positions 0.015 / 0.015; llama.cpp against itself with another ubatch size
  0.015. 2,047 positions of a 4K text, where the indexer works as shipped: 0.016 (prompt path), llama.cpp itself 0.016.
- **Speed** through the server: decode 9-24 tok/s (21.5 on a 1,017-token answer); prompts 252 tok/s at 5.6K tokens, 597 at 14K,
  914 at 24K.
- **The disk tail skip** is on in the setup's config: a layer's 4th-8th experts are left out when only the SSD has them. The speeds
  are with it, the KL without: its cost on this model is not measured. `STRATA_GLM_TAIL_SKIP=0` turns it off (slower).
- Through the server: Japanese, a second turn, a tool call and its result, a math question with thinking on and off, a picture (text,
  colors, shapes, positions), needles in 5.6K / 14K / 24K tokens, two 9K conversations taking turns. The context is set to 65,536.
- It thinks unless a request says `"chat_template_kwargs": {"enable_thinking": false}`. No learned drafter in the checkpoint; adaptive n-gram/copy drafts work for Ling.

#### FITQ 2.0 checkpoint (experimental)

Abyss reads **BobClawblaw/Ling-3.3-flash-FITQ2-2.5bpw-dense4bpw** (snapshot `de9b009509b873cd9b6adf829a2f2c4d599c4897`, 171.82 GiB, experts 160.27 GiB, 142 shards): FITQ 2.0 rotated trellis weights — dense 579 `fq4` + 42 `plain8` + exact F32/BF16, and 68 x 512 routed experts all code 7 (`fq2p5`, 2.5 bpw, 4.71 MiB blob, rot 128). Pack files: `pack/{fitq.txt,dense.bin,index.txt,native_experts.txt,tokenizer/}`; no MTP/NextN in the checkpoint; `fitq-ling.gguf` in the snapshot root holds the exact tensors (including 334 BF16 vision records) but is not an mmproj.

Measured 2026-12-31 on the same host (RTX 5090 32 GB, 183.7 GiB RAM, 262,144 context, engine `v1.3.330` with the FITQ 2.0 changes), ABBA against IQ2_M on port 8097:

- **Memory:** `STRATA_GLM_RAM_GB=176`, `STRATA_GLM_RAM_RESIDENT=1`, `STRATA_GLM_POOL_GB=18.0`: VRAM pool 19.09 GiB / 4,148 slots (61/layer), pinned RAM tier 157.87 GiB / 34,288 slots; all 34,816 experts in VRAM or pinned RAM (`RAM-resident verified`), `disk evictions are OFF`, `disk 0.00 reads/tok` (also after a 32K prompt and a vision request).
- **Speed (ABBA median, 2 runs/arm):** decode at 512 context (after a 543-token prompt) 34.84 tok/s against IQ2_M 32.30 (+7.9%), at 2K context (after 2,243 tokens) 20.09 against 22.63 (-11.2%); 9-probe decode median 22.7 tok/s (19.3-39.4). After the split-M prompt patch: prefill 4K / 16K / 32K 651 / 1143 / 1268 wall tok/s against IQ2_M 1016 / 2055 / 2297 (0.55-0.64x; the ABBA run on the pre-split-M engine was 424 / 527 / 548).
- **Quality:** 9 probes 8/9, equal to IQ2_M (both miss the formal `fibo_code` check requiring literal `6765`; the generated `fib` code is the same). No KL/perplexity against llama.cpp or a float64 forward has been measured for this pack.
- **Copy drafts:** a 397-token prompt asking to repeat 20 lines verbatim generated 367 tokens in 14.7 s = 25.0 tok/s with drafts against 16.9 s = 21.7 tok/s without (`STRATA_DS4_SPEC=0 STRATA_Q35_COPY_K=0`), 218/225 drafts accepted (96.9%). With the CPU lane off the greedy output is identical to the no-draft run (367-token copy, 193-token prose); math `1788 * 42 + 999` -> `76095`, normal prose ~17-18 tok/s. Verify windows cap Ling at 6 columns (5 drafts) and run Ling CSA layers on `fast_ling_csa` column by column.
- **Vision:** on-demand `abyss-vision` with the standard `mmproj-Ling-3.3-flash-F16.gguf` (IQ2_M snapshot) and `"prep": "ling3vl"`; `/health` `images: true`; a 900x220 text image transcribed exactly in 4.6-5.0 s. `fitq-ling.gguf` itself lacks clip metadata and is BF16, so it is not passed as mmproj.
- **Limits:** uniform code-7/rot-128 experts only (fail-closed on mixed codes), CUDA only, CPU lane needs AVX-VNNI (`fitq_cpu.cpp`, ~0.24 ms/expert vs ~0.17-0.21 ms PCIe), prompt CPU share off, no MTP/NextN weights (adaptive n-gram/copy drafts work by default). No `setup-deepseek.sh --model` entry yet: launch with `--glm-pack <snapshot>/pack`.

### MemT-1.0-Nano (beta, v1.3.204)

MemTensor's MemT-1.0-Nano: Qwen3.6-35B-A3B (the qwen35moe path) with a memory block on each of its 10 full-attention
layers; the memory is a 40 MiB state the model reads while it answers and writes at a turn's end. How to convert, pack
and use the server's `memory` API: [MANUAL](MANUAL.md#memt-10-nano-native-memory-beta). Our `Q4_K_M` is published as
[zephel01/MemT-1.0-Nano-Q4_K_M-GGUF](https://huggingface.co/zephel01/MemT-1.0-Nano-Q4_K_M-GGUF)
(`./setup-deepseek.sh --model memt-nano`); made with `tools/memt_convert.py` from the HF files. Quality: KL(reference || engine) against a float64 numpy forward written from
the HF code (`recipes/memt/ref_memt.py`). Speeds: RTX 5090, iGPU lane off, a 4K prompt + 512 tokens, median of 3.

| file | size | quality | speed | use |
| --- | ---: | --- | --- | --- |
| `Q8_0` (`tools/memt_convert.py`, the memory blocks BF16 / F32) | 37.8 GB | backbone, memory off: a 49-token chat 0.0014 (token path) / 0.0078 (prompt path); a document's first 512 tokens 0.052 / 0.034. Memory read with the reference's state: 0.003 / 0.004, same top token 28 of 28 (without the memory 3.01, 37%). Memory written from 58 tokens: 0.8-2.8% relative error a layer, cosine >= 0.9994. Recall: 4 of 4 facts (CLI and server) | not measured | the closer file (checks); runs with the RAM tier like any MoE, speed not measured |
| `Q4_K_M` (the per-tensor types of Ornith-1.5-35B-A3B's Q4_K_M, k-quants through trench-gguf's GPU quantizer) | 22.1 GB | backbone, memory off, the same 512 tokens: 0.194 (prompt path), same top token 88.3%. Recall through the server: 4 of 4 facts; a 62-token note written by `/documents`: 2 of 2 questions | decode 298.2 tok/s without a memory, 270.0 with one (-9%); the 4K prompt 8,847 -> 8,373 tok/s (v1.3.205, context 8192, a 58-token memory, as on the model card, which also lists 16 / 12 / 8 GB; with a memory a token at a time - v1.3.204's 295.5 with one had drafts through windows that did not read the memory). Writing a 194-token turn 0.17 s. A memory 40 MiB (80 MiB on the GPU with the write copy) | measured on a 32 GB GPU; smaller GPUs not measured |

### MemT-1.0-Flash (beta, v1.3.205)

MemTensor's MemT-1.0-Flash: DeepSeek-V4-Flash-0731 post-trained with a memory block on each of its 20 CSA layers (the
deepseek4 path); the memory is a 1.25 GiB state. How to build it over our V4 Flash 0731 `32G96G` L97, the downloads and the
VRAM it takes: [MANUAL](MANUAL.md#memt-10-flash-native-memory-beta); the server's `memory` API is Nano's. The overlay is
published as [zephel01/MemT-1.0-Flash-32G96G-GGUF](https://huggingface.co/zephel01/MemT-1.0-Flash-32G96G-GGUF)
(`./setup-deepseek.sh --model memt-flash`, with the L97 shards). Quality: relative error against a float64 numpy forward written from the HF code with the same weights
(`recipes/memt-flash/ref_block.py`). Speeds: RTX 5090 + 123 GB RAM, iGPU lane off, the default RAM tier and the learned
pool files, a 4K prompt + 512 tokens, a warm-up then the median of 3.

| file | size | quality | speed | use |
| --- | ---: | --- | --- | --- |
| "B" (`tools/memt_flash.py --backbone`: MemT's non-expert backbone in L97's tensor types, the memory Q8_0, L97's experts) | 106.1 GB (9.3 GB written; the rest links to L97's shards) | memory write 3.3-4.5e-4, read 0.5-1.1% (layers 4 / 22 / 42). Recall: 4 of 4 facts from a committed turn, 5 of 5 from a Japanese note written as a document. Memory off: NLL below "A" (L97's backbone + the memory) on all 5 texts | decode 77.5 tok/s without a memory (L97 78.9), 68.2 with one (-12%); the 4K prompt 983 / 867 tok/s. A 325-token commit 3.3-3.5 s + the save 0.7-2.7 s | 32 GB GPU + 96 GB RAM (a commit needs the expert pool's tail); smaller GPUs not measured |

### Raon-1 mini (beta, v1.3.211)

KRAFTON's Raon-1 mini (GGUF architecture `raon1`): 4 residual streams (Raon-mHC), 18 RDA linear-attention layers and
7 NoPE gated MLA layers, 128 experts (top 6) with SiTU FFNs, and a reasoning-effort steering vector. It is not a
llama.cpp architecture: Abyss implements it from the model's own code (read, not run). The file is KRAFTON's
[Q4_K_M](https://huggingface.co/KRAFTON/Raon-1-mini-gguf) (`./setup-deepseek.sh --model raon`; how to use the effort:
[MANUAL](MANUAL.md#raon-1-mini-beta-v13211)). Quality: KL(reference || engine) against a float64 numpy forward
written from the model code, on the same Q4_K_M weights dequantized (`recipes/raon1/ref.py`), over a raw English text
(15 positions) and an English and a Japanese chat (30 each); the quantization itself, the same forward on the BF16
weights against the Q4_K_M ones: 0.0048 / 0.053 / 0.090. Speeds: RTX 5090 (Gen4 x4), 123 GB RAM, iGPU lane off, one
run each (not a median of 3).

| file | size | quality | speed | use |
| --- | ---: | --- | --- | --- |
| `Q4_K_M` (KRAFTON's) | 19.7 GB | token path KL 0.0034 / 0.017 / 0.0037 (raw / en / ja), prompt path 0.0009 / 0.0066 / 0.0041, the same top token at every position; the prompt path against the token path over 1,024 tokens 0.0015; greedy 12 tokens the same as the reference; a needle near the start of a 4K / 8K / 16K chat found; English and Japanese chats with thinking on and off answer right | decode 173 tok/s all in VRAM (205 after a short prompt), 169 / 162 / 142 held to 16 / 12 / 8 GB (`STRATA_GLM_VRAM_GB`, the rest in RAM); prompts 4K 6,480 / 8K 6,330 / 16K 5,220 tok/s, 4K at 16 / 12 / 8 GB 3,610 / 3,130 / 2,500 (a 4K prompt + 512) | an 8-32 GB NVIDIA GPU + 32 GB RAM or more; not measured: a 32 GB-RAM PC, other GPUs, AMD |

### Hy-MT3-30B-A3B (beta, v1.3.218)

Tencent's Hy-MT3-30B-A3B, a translation model (GGUF architecture `hy_v3`): GQA attention with q / k norms before the
RoPE, 128 experts (top 8) with a sigmoid router, an ungated BF16 shared expert, the first layer dense. The files are
Tencent's [Q4_K_M / Q8_0](https://huggingface.co/tencent/Hy-MT3-30B-A3B-GGUF) (`./setup-deepseek.sh --model hymt3`;
[MANUAL](MANUAL.md#hy-mt3-30b-a3b-beta)); thinking is off. Speeds: RTX 5090, a 4K prompt + 512 tokens, median of 3.

| file | size | quality | speed | use |
| --- | ---: | --- | --- | --- |
| `Q4_K_M` (Tencent's) | 19.5 GB | the first 16 greedy tokens of ja -> en, en -> ja and zh -> ja translations the same as a float64 forward of the Hugging Face math on the GGUF weights; KL against the Q8_0 over 3,071 tokens: en 0.041, ja 0.047, zh 0.037 (same top token 91.6-92.7%) | decode 175.6 tok/s all in VRAM, 133.0 held to 12 GB (`STRATA_GLM_VRAM_GB`); the 4K prompt ~10,000 / ~3,590 tok/s | a 12-32 GB NVIDIA GPU |
| `Q8_0` (Tencent's) | 32.8 GB | the same translations as Q4_K_M | not measured | – |

### GigaChat4-37B-A4B (beta)

ai-sage's GigaChat4-37B-A4B (GGUF architecture `gigachat4`): 24 gated delta-net layers and 8 MLA layers with a DSA
indexer (past 2,048 positions a query attends to its 2,048 best), every norm a rank-16 GatedNorm, 192 experts (top 8)
plus an ungated shared one, a logit softcap. Abyss implements it from the model's own code (read, not run). The file is
ai-sage's [Q4_K_M](https://huggingface.co/ai-sage/GigaChat4-37B-A4B-GGUF) (`./setup-deepseek.sh --model giga4`;
[MANUAL](MANUAL.md#gigachat4-37b-a4b-beta)); **license: noncommercial use by individuals**. Quality: KL(reference ||
engine) against a float64 numpy forward written from the model code, on the same Q4_K_M weights dequantized
(`recipes/giga4/ref.py`), over a raw English prompt (17 positions), English / Russian / Japanese chats (34-36 each) and
2,303 positions of plain text (`docs/MANUAL.md`'s start), which crosses the indexer's 2,048. Speeds in the table: v1.3.220,
RTX 5090 (Gen4 x4), 123 GB RAM, iGPU lane off. v1.3.317, RTX 5090 (PCIe 5.0), 400 tokens through the server, all in VRAM: 247-358
tok/s with the built-in MTP block (`STRATA_GIGA_MTP`; Japanese 247-252, code 315), 134-137 in v1.3.316; after a 36K prompt 204 (77).

| file | size | quality | speed | use |
| --- | ---: | --- | --- | --- |
| `Q4_K_M` (ai-sage's) | 23.3 GB | token path KL 0.0013 / 0.0081 / 0.0139 / 0.0019 (raw / en / ru / ja), the same top token at 97-100% of positions (the rest: near-tie expert choices); 2,303 positions KL 0.0067, 0.0087 past 2,048; prompt path 0.0007 / 0.0079 / 0.0222 / 0.0008, 2,303 positions 0.0050 (0.0045 past 2,048); the indexer's 2,048 cells the same as the reference's for 2,029-2,047 of 2,048 (8 layers x 7 positions); greedy 12 tokens the same as the reference; English, Russian and Japanese chats with thinking on and off answer right, a tool call parsed | decode 115.9 tok/s all in VRAM (151 after a 12-token prompt), 96.5 / 85.3 held to 12 / 8 GB (`STRATA_GLM_VRAM_GB`, the rest in RAM); prompts 4K 7,380 tok/s, 16K 8,342 (decode 96.6 after it), 4K at 12 / 8 GB 2,854 / 2,305 (a 4K prompt + 512, median of 3) | an 8-32 GB NVIDIA GPU + 32 GB RAM or more; not measured: other GPUs, AMD |

### ERNIE-5.5-Flash-Preview (beta)

Baidu's ERNIE-5.5-Flash-Preview from Xylolabs' GGUFs (GGUF architecture `ernie5_5`, llama.cpp pull request #31925's
layout): HCA layers with VHA and a sigmoid gate, 6 MLA layers with a DSA indexer (past 2,176 positions), a latent MoE of
512 experts (top 10, two routers), SiTU, MultiMax on the logits. The file is Xylolabs'
[IQ2_XXS](https://huggingface.co/Xylolabs/ERNIE-5.5-Flash-Preview-GGUF) (`./setup-deepseek.sh --model ernie55`;
[MANUAL](MANUAL.md#ernie-55-flash-preview-beta)); license Apache-2.0. Each tensor was compared by value with our own
MXFP4 + BF16 conversion of the original weights (`recipes/ernie55/xylo/cmp_tensors.py`). Quality: KL(MX || IQ2), the
engine on that MX pack against the engine on this file, over a raw English text (311 positions), 2,338 tokens of plain
text (across the indexer's 2,176) and the answer part of an English and a Japanese chat (121 each). Speeds: RTX 5090
(Gen4 x4), 123 GB RAM, RAM tier 36 GB, iGPU lane off, a 4K prompt + 512, median of 3 (2026-11-28).

| file | size | quality | speed | use |
| --- | ---: | --- | --- | --- |
| `IQ2_XXS` (Xylolabs'; IQ2_XXS gate / up, IQ2_XS down, the rest Q8_0 / BF16 / F32) | 82.84 GB | KL mean (median) 0.210 (0.056) / 0.165 (0.064; 0.130 past 2,176) / 0.395 (0.023) / 1.01 (0.0004) (raw / text / en answer / ja answer), the same top token at 87.5 / 86.6 / 81.8 / 83.5%; nll on the text 1.756 (MX 1.662). Xylolabs' own (llama.cpp against the original): chat 0.252 / 84.0%. Greedy English and Japanese answers right; a needle in a 4.6K chat found | decode 21.7 tok/s (24 GB: 14.3); after the batched 4K prompt 22.1, after 16K 17.3 (v1.3.224); prompts ~90 tok/s (4K and 16K; a 4K prompt ~45 seconds; a token at a time ~20.7, 24 GB ~13.8); the 4.6K needle chat decoded at 14.4 | a 24-32 GB NVIDIA GPU + 64 GB RAM or more; not measured: smaller GPUs, a 64 GB-RAM PC, AMD |

### NemoChonk-Nano (beta)

Mistral's [NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) ("Mistral 5 Nano", GGUF architecture `nemochonk`): 40 blocks over 3
residual streams - 32 gated-delta-product mixers, 8 attention blocks with one KV head and a DSA indexer (past 2,048
positions) - and a latent MoE of 512 experts (top 10, ReLU^2) in 28 of them. Third-party GGUFs as their makers
quantized them ([MANUAL](MANUAL.md#nemochonk-nano-beta)); license: Mistral 5 Ecosystem Open-Weight License. In this
version: a batched prompt path (chunked gated delta product, the DSA indexer, the lend shadow), decode with the RAM
tier's experts on the CPU lane (on by default), a 131,072-token context (v1.3.282; measured through the server, needles
at 30K / 62K / 125K; `--context` up to 262,144, needles at 251K pass), NVIDIA, one GPU; images from v1.3.279, every file (unsloth's `mmproj-BF16.gguf` with
`strata-vision`, up to 2,116 image tokens a picture; [SETTINGS](SETTINGS.md#images-on-nemochonk-nano); against
llama.cpp with the same image rows, KL 0.0005-0.0014 over its greedy continuations of six picture prompts; the
other files checked through the server); MTP drafts opt-in (`STRATA_NC_MTP=1`; from v1.3.282 code and short answers +12-14%, long prose and Japanese within 2% of plain decode).
From v1.3.323 on an RTX 5090 + Ryzen 9 9950X, UD-Q4_K_XL through the server: 199 tok/s of text (149 in v1.3.322; 203 with drafts), prompts 7,290 / 13,610 / 15,430 tok/s at 4K / 16K / 32K (4,950 / 6,910 / 7,370).
From v1.3.286 zephel01's Q6_K-MXFP4 is the recommended file: ~10% faster than UD-Q4_K_XL, a little further from the
original (KL 0.0034 against 0.0014); take UD-Q4_K_XL for the closest file. Measured on an RTX 5090 (PCIe Gen4 x4) + 121 GB RAM, RAM tier 60 GB.
Earlier, our own BF16 + MXFP4 conversion of Mistral's weights (59.9 GB, not on Hugging Face) against llama.cpp on the
same file: KL 0.00059 a position (4,590 positions), the same top token at 98.9%. The other files load but are not
fully measured.

| file (source) | size | experts | state | use |
| --- | ---: | --- | --- | --- |
| `Q6_K-MXFP4` ([zephel01](https://huggingface.co/zephel01/NemoChonk-Nano-95B-A7B-Preview-GGUF), 2 shards; **recommended**, v1.3.286, remade v1.3.287) | 54.2 GB | 47.9 GB: MXFP4 (as Mistral's weights); the rest Q6_K (embedding Q8_0), requantized by us from our BF16 + MXFP4 conversion with an importance matrix (v1.3.287; the first upload had none) | measured: decode 168-173 tok/s on a 128K context with the CPU lane (UD-Q4_K_XL 156; the dense weights read for every token are 3.45 GB instead of 4.28); against llama.cpp on our BF16 + MXFP4 file (8-bit activations, 4,599 positions) KL 0.0028, the same top token at 97.1%, perplexity 11.718 (without the imatrix: 0.0034, 96.2%, 11.739; UD-Q4_K_XL on the same base: KL 0.0014, 97.8%, 11.723; the base 11.716); llama.cpp reads the file | `--model nemochonk-nano-q6` |
| `Q4_K-MXFP4` ([zephel01](https://huggingface.co/zephel01/NemoChonk-Nano-95B-A7B-Preview-GGUF), 2 shards; v1.3.287) | 53.4 GB | 47.9 GB: MXFP4 (as Mistral's weights); the rest Q4_K (embedding Q8_0, output Q6_K), with the same importance matrix | measured: decode 180-184 tok/s (the same setup); KL 0.0154, the same top token at 93.2%, perplexity 11.878 (without the imatrix: 0.0196, 91.9%, 11.859) - faster, further from the original | `--model nemochonk-nano-q4` |
| `UD-Q4_K_XL` ([unsloth](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF), 2 shards; the closest to the original) | 53.4 GB | 47.9 GB: MXFP4 (as Mistral's weights); the rest Q8_0 | measured: llama.cpp perplexity 11.7226; KL 0.00134 against llama.cpp on the same file, the same top token at 98.0%; decode 156-159 tok/s with the CPU lane (llama.cpp 90.9, `-ncmoe 19`); prompts 2K 1,292 tok/s, 8K 3,187, 32K 5,682, 64K 5,875 (llama.cpp pp2048 229); ~65 s to the server ready; through the server Japanese, effort low / high, a tool round trip, a JSON schema and needles at 14K / 21.8K in a 32K context pass; with a 128K context (v1.3.282) needles at 30K / 62K / 125K and a picture before 70K tokens of text pass, a 125K prompt is read at 5,838 tok/s (21 s; llama-server 183 tok/s, 11 min 24 s) and answered at 107-108 tok/s (llama-server 73), KL against llama.cpp 0.00121 at 16K-32K and 0.00134 at 125K-127K | `--model nemochonk-nano-ud` |
| `IQ2_XXS` ([AtomicChat](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-GGUF)) | 28.9 GB | 23.5 GB: IQ2_XXS, Q2_K down in 2 layers; the rest Q8_0 | loads and runs on an RTX 5090, every expert in VRAM (a 22.0 GB pool); not fully measured | `--model nemochonk-nano` |
| `Q4_K_M` (AtomicChat, 2 shards) | 59.1 GB | 55.7 GB: Q4_K / Q6_K; the rest Q4_K / Q6_K | loads; not fully measured | `--model nemochonk-nano --quant Q4_K_M` |
| `IQ2_XXS` / `Q4_K_M` ([AtomicChat's Uncensored](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF)) | 28.9 / 59.1 GB | as AtomicChat's | loads; not fully measured | `--model nemochonk-nano-unc` (`--quant Q4_K_M`) |
| `IQ2_M` ([ggml-org](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF)) | 37.0 GB | 29.8 GB: IQ2_S / IQ3_S; the rest Q8_0 | loads; not fully measured | `--model nemochonk-nano-ggml` |
| `MXFP4` (ggml-org) | 59.9 GB | 47.9 GB: MXFP4; the rest BF16 | measured: llama.cpp perplexity 11.7124; KL 0.00055 against llama.cpp on the same file, the same top token at 99.0%; decode 116-117 tok/s (llama.cpp 69.8, `-ncmoe 23`); prompts 8K 2,826 tok/s, 32K 5,498 (llama.cpp pp2048 213); through the server Japanese, effort low / high, a tool round trip and a JSON schema pass | `--model nemochonk-nano-ggml --quant MXFP4` |
| `MXFP4_MOE` ([lmstudio-community](https://huggingface.co/lmstudio-community/NemoChonk-Nano-95B-A7B-Preview-GGUF), 2 shards) | 55.2 GB | 47.9 GB: MXFP4 (as Mistral's weights); the rest Q8_0 | measured (the same layout as unsloth's): llama.cpp perplexity 11.7216; KL 0.00141 against llama.cpp on the same file, the same top token at 97.6%; decode 157-160 tok/s (llama.cpp 90.5, `-ncmoe 19`); prompts 8K 3,171 tok/s, 32K 5,670 (llama.cpp pp2048 230); through the server Japanese, effort low / high, a tool round trip and a JSON schema pass | `--model nemochonk-nano-lms` |
| `UD-Q4_K_XL` ([Kujirachan's CHiPS-Abliterated](https://huggingface.co/Kujirachan/NemoChonk-Nano-95B-A7B-Preview-CHiPS-Abliterated-GGUF), 2 shards; v1.3.303) | 53.4 GB | as unsloth's: the maker rewrote 62 of 1,048 tensors (layers 13-36: the outputs of attention and the mixers, the shared expert, the latent projections) to reduce refusals; the routed experts are unsloth's bytes | speed and server checks below; refusals and accuracy not measured here | `--model nemochonk-nano-chips` |
| `UD-IQ2_XXS` / `UD-Q2_K_XL` / `UD-IQ3_XXS` / `UD-Q3_K_XL` / `UD-Q8_K_XL` (the same repo) | 26.8 / 38.3 / 41.4 / 49.9 / 58.0 GB | 23.8 / 34.3 / 37.3 / 45.5 / 47.9 GB | as above | `--model nemochonk-nano-chips --quant UD-IQ2_XXS` ... |

The CHiPS-Abliterated files on an RTX 5090 + 192 GB RAM (RAM tier 60 GB, a 128K context; decode Japanese / code, and a 33.5K-token
prompt):

| quant | decode tok/s | prompt tok/s |
| --- | ---: | ---: |
| UD-IQ2_XXS (every expert in VRAM) | 190 / 190 | 7,370 |
| UD-Q2_K_XL | 167 / 164 | 7,109 |
| UD-IQ3_XXS | 163 / 158 | 7,035 |
| UD-Q3_K_XL | 155 / 145 | 6,927 |
| UD-Q4_K_XL (default) | 146 / 137 | 6,889 |
| UD-Q8_K_XL | 110 / 102 | 6,706 |

Each passes Japanese, a tool round trip, a JSON schema and needles in 8.6K and 33.5K tokens through the server; a picture was tried on
UD-Q4_K_XL only. Take v1.3.303 or later for UD-Q2_K_XL, UD-IQ3_XXS and ggml-org's IQ2_M: before it, prompts over about 26,000 tokens could
overwrite experts in RAM (CHANGELOG).

### NemoChonk-Flash (beta)

Mistral's NemoChonk-Flash-422B-A24B-Preview ("Mistral 5 Flash", v1.3.295): NemoChonk-Nano's architecture at 5,632 wide - 52
blocks (40 gated delta product mixers, 12 MQA attention layers of 32 heads with the DSA indexer), 36 of them with a latent MoE
(512 experts, top 10, 1,536 wide). One difference in the math: the router adds its bias to the logits, not to the
probabilities. NVIDIA, one GPU. The license is the Mistral 5 Ecosystem Open-Weight License (a commercial license is needed to
offer the model as a service, or above $1B of yearly revenue).

```sh
./setup-deepseek.sh --model nemochonk-flash --download-model   # Xylolabs' GSQ-RCO IQ2_XXS (124.7 GB) + the image encoder (1.9 GB)
```

| File | Size | State |
| --- | ---: | --- |
| GSQ-RCO `IQ2_XXS` ([Xylolabs](https://huggingface.co/Xylolabs/NemoChonk-Flash-422B-A24B-Preview-GSQ-RCO-GGUF), default) | 124.7 GB: experts 112.6 | measured (below) |
| GSQ-RCO `IQ2_XS` (`--quant IQ2_XS`) | 138.2 GB | not measured; for about 160 GB of RAM or more |

Measured 2026-12-24 (RTX 5090 at PCIe Gen4 x4, 121 GB RAM, a 60 GB RAM tier, NVMe, no drafter):

- **Accuracy** against llama.cpp on the same file (2,044 positions): KL 0.055 on the token path and 0.050 on the prompt path;
  llama.cpp against itself with another ubatch size: 0.055. A 2-bit file moves that much with the order of its sums.
- **Speed**: decode 51 (code) / 56 (Japanese) tok/s with the setup's disk tail skip, which leaves out 2-3 of a token's 360
  experts when they are on the SSD only; without it 37 / 44 (KL 0.055, with it 0.096). A first answer is slower (25-38)
  until the caches have settled. Prompts: 14K tokens at 1,036-1,185 tok/s, 43K at 1,263, 87K at 1,566. With RAM for every
  expert (113 GB) nothing is read from the SSD and nothing is left out.
- **Quality**: 100 ProcessBench / BIG-Bench Mistake items with thinking: 95% at effort low, 96% at high (DeepSeek V4.1 1214 in the
  same test 96%).
- Through the server: Japanese, effort low / high, tool calls and their answers, a JSON schema, text and numbers read from a
  picture, needles in 14K / 43K / 87K tokens (English and Japanese). The context is set to 131,072.
- The model always thinks: `reasoning_effort` low, high (default) or max; there is no off. No MTP drafts yet.

### GLM-5.4 (beta)

Z.ai's GLM-5.4 (754B, GGUF architecture `glm-loop`, v1.3.296): 78 MLA layers with the DSA indexer (past 2,048 positions a
query attends the 2,048 best; most layers reuse an earlier layer's choice), 256 experts (top 8) on 75 of them. Layers 26-53
run twice for every token: a gate mixes each pass into what came in, and the second pass also attends its own last 128
positions. That makes about 7.2 GB of experts a token, three times NemoChonk-Flash: **it is slow, and very slow where the
experts do not fit in RAM (168 GB)**. NVIDIA, one GPU, text only, one conversation. The GLM-5.4 License is permissive;
model-as-a-service businesses above $10B of revenue a year need Z.ai's security review.

```sh
./setup-deepseek.sh --model glm54 --download-model       # AtomicChat's GSQ-RCO IQ1_M (185 GB)
./setup-deepseek.sh --model glm54-unc --download-model   # their uncensored one (185 GB: 153 dense tensors differ)
```

| File | Size | State |
| --- | ---: | --- |
| [GSQ-RCO `IQ1_M`](https://huggingface.co/AtomicChat/GLM-5.4-GSQ-RCO-GGUF) (`glm54`) | 185 GB: experts 168 | measured (below) |
| [Uncensored GSQ-RCO `IQ1_M`](https://huggingface.co/AtomicChat/GLM-5.4-Uncensored-GSQ-RCO-GGUF) (`glm54-unc`) | 185 GB | setup and the server checked; still refuses often (below) |

Measured 2026-12-24 (RTX 5090 at PCIe Gen4 x4, 121 GB RAM, a 60 GB RAM tier: half of the experts on the NVMe SSD, no drafter):

- **Accuracy** against llama.cpp (PR #35707) on the same file, nothing skipped (1,022 positions): KL 0.026 on both paths, with
  the indexer at work 0.033 / 0.032 (token / prompt path); llama.cpp against itself with another ubatch size: 0.025 / 0.031.
- **Speed**: decode 4-5 tok/s in chats through the server (8.8 on a prompt run again and again; llama.cpp 1.0). Prompts: 157 tok/s
  at 5K tokens, 223 at 14K, 186 at 24K. With 192 GB of RAM nothing is read from the SSD: not measured yet.
- **The disk tail skip** is on in the setup's config: a layer's 4th-8th experts are left out when only the SSD has them
  (KL 0.018 -> 0.054 on one text of 511 positions; decode 3.4 -> 8.8 tok/s in the repeated test). `STRATA_GLM_TAIL_SKIP_DISK=0`
  leaves them out wherever they are not in VRAM: 11.9 tok/s, KL 0.27 - faster also with enough RAM, at a clear cost.
- **Elastic KV** (v1.3.303; the setup's config sets `STRATA_GLM_KV_MIN=4096`): the KV cache and the indexer's keys take 0.61 GB
  of VRAM while a conversation is short instead of 3.35 GB, the rest is expert slots (15 -> 19 a layer) until the conversation
  reaches it. RTX 5090, 192 GB of RAM (every expert in RAM), `STRATA_GLM_VRAM_EVICT=lru`, `STRATA_GLM_PCIE_SHARE=0.35`,
  `STRATA_GLM_RESERVE_MB=700`, two runs each in turn, off -> on: Japanese 11.4 -> 12.0 tok/s, code 9.6 -> 10.0, a new chat
  after a 19K-token prompt 11.3 -> 11.9; that prompt itself 676-761 tok/s either way. With the same slots the tokens are the same; another
  number of slots can change a greedy answer after a long prompt, with or without elastic KV.
- Through the server: Japanese, a second turn, a tool call, needles in 5K / 14K / 24K tokens. The context is set to 32,768. In
  Japanese both files wrote 桁 for 桜 (a character of two tokens): expect such slips at this size.
- The model always thinks, and at **full effort unless told otherwise**: set `reasoning_effort` to `low` at these speeds.
- **Refusals of the uncensored set**: with thinking on it still refuses most harmful requests - 16 of 24 JailbreakBench prompts at
  effort low, the plain set 22; 9 of 24 with thinking forced off and the first 64 tokens judged (its maker: 1 of 32 without
  thinking). 12 safe XSTest prompts: none refused by either. Counted by reading the answers; decode 6-7 tok/s (median) there.

### Gemma 4 26B-A4B (beta)

Google's Gemma 4 26B-A4B-it (GGUF architecture `gemma4`): 30 layers, 25 with a 1,024-position sliding window and 5 with
full attention (2 KV heads of 512, keys and values unified), 128 experts (top 8) plus a dense FFN in every layer, a
logit softcap; 256K context. The files are unsloth's [GGUFs](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF),
pinned to commit `c099eb4` (`./setup-deepseek.sh --model gemma4`, UD-Q4_K_XL by default, `--quant Q8_0` or another UD
quant; [MANUAL](MANUAL.md#gemma-4-26b-a4b-beta)); license Apache 2.0. Quality: KL to a float64 reference on the same weights (512 positions of English,
Japanese and code as the model's turn). Speeds: decode / prompt tok/s, median of 3 runs of a prompt then 512 tokens
(RTX 5090 (Gen4 x4), 123 GB RAM, iGPU lane off; VRAM held with `STRATA_GLM_VRAM_GB`). From v1.3.318 prompts are
read in batches (below); a prompt with a picture still runs token by token. Images from v1.3.278 (unsloth's `mmproj-BF16.gguf`
with `strata-vision`, 70-280 rows a picture; [SETTINGS](SETTINGS.md#images-on-gemma-4-26b-a4b)): against llama.cpp
with the same image rows, KL 0.000006-0.0045 over its greedy answers to seven picture prompts.

From v1.3.316 the repo's MTP drafter writes up to 4 tokens ahead and the model checks them (NVIDIA, the same answers;
`STRATA_GEM4_MTP`). RTX 5090 (PCIe 5.0), 400 tokens through the server, tok/s, v1.3.315 -> v1.3.316: Japanese 209 -> 275-279,
chat 209 -> 334, code 209 -> 405, JSON 208 -> 463, an edit of given text 204 -> 678; held to 12 GB of VRAM, without -> with
the drafter: Japanese 194-197 -> 235-247, code 173 -> 279. The table below was measured before it.

From v1.3.318 prompts are read in batches (`STRATA_GEM4_PREFILL=0`: a token at a time, as before). RTX 5090 (PCIe 5.0), UD-Q4_K_XL,
through the server: ~200 -> 16,993 tok/s for a 5.4K prompt (first token 0.32 s) and 14,650 for 37.6K (2.6 s; it took ~3 minutes);
held to 12 GB of VRAM 12,117 and 13,600, the text after a prompt there 0 - 9% slower. Against the token path over 3.1K positions: the same
first choice 92 - 93% (99.3% in the model's own turn), the mean loss 3.93 against 3.94 - 3.97.

| UD-Q4_K_XL | 4K prompt | 8K prompt | 32K prompt |
| --- | ---: | ---: | ---: |
| all in VRAM | 201.7 / 202.3 | 199.6 / 201.4 | 179.8 / 191.6 |
| VRAM 16 GB | 193.6 / 198.0 | 194.4 / 197.1 | 171.0 / 186.5 |
| VRAM 12 GB | 172.5 / 189.4 | 174.5 / 188.5 | 155.2 / 177.4 |

| file | size | quality | speed | use |
| --- | ---: | --- | --- | --- |
| `UD-Q4_K_XL` (unsloth's) | 17.0 GB | KL 0.0058, top-1 97.7% (KL 0.0142 to Q8_0) | 202 tok/s (4K, all in VRAM); 173 at 12 GB | a 12-24 GB NVIDIA GPU + 32 GB RAM or more (8 GB not measured) |
| `Q8_0` (unsloth's) | 26.9 GB | KL 0.0040, top-1 98.4% | 185 tok/s (4K, all in VRAM); 139 at 16 GB | a 32 GB NVIDIA GPU, or 16-24 GB + 32 GB RAM or more |

### Muse-Glimmer-1.5-30B (beta)

Meta's Muse-Glimmer-1.5-30B (Apache-2.0; GGUF architecture `muse-glimmer`): dense 28B, 52 layers - 39 with a 2,048-position
sliding window and 13 with global attention. The files are unsloth's [GGUFs](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF),
pinned to commit `29b3d2c` (`./setup-deepseek.sh --model muse-glimmer`; [MANUAL](MANUAL.md#muse-glimmer-15-30b-beta)). NVIDIA,
one GPU. Images from v1.3.279 (unsloth's `mmproj-Muse-Glimmer-1.5-30B-BF16.gguf` with `strata-vision`, up to 1,024 rows a
picture; [SETTINGS](SETTINGS.md#images-on-muse-glimmer-15-30b)): against llama.cpp with the same image rows, KL
0.0001-0.0006 over its greedy answers to six picture prompts (llama.cpp read a renamed copy of the mmproj: no build at
hand knows its projector name `muse-glimmer-1.5`). Quality: KL against llama.cpp on the same file. Speeds: RTX 5090, all in VRAM, decode without drafts
and prompts at 2K / 8K / 32K, Abyss against llama.cpp (llama-bench). The n-gram drafts are on; the repo's DFlash-2
drafter is opt-in (setup's `--dflash`; `STRATA_MUSE_DFLASH`, ~3.1 GB of VRAM, the same output): UD-Q4_K_XL 114-209 tok/s.

| file | size | quality | decode | prompt 2K / 8K / 32K | use |
| --- | ---: | --- | ---: | ---: | --- |
| `UD-Q4_K_XL` (unsloth's; the default) | 15.7 GB | KL 0.00037, top-1 99.3% | 87 (llama.cpp 85) | 4,427 / 4,283 / 3,920 (llama.cpp 4,223 / 4,006 / 3,738) | a 16-32 GB NVIDIA GPU + 32 GB RAM |
| `Q8_0` (unsloth's) | 29.6 GB | KL 0.00046, top-1 98.6% | 53 (llama.cpp 53) | 4,229 / 4,053 / 3,812 (llama.cpp 4,104 / 3,918 / 3,665) | a 32 GB NVIDIA GPU (no room for the DFlash-2 drafter) |
| `INT4-Q4_K` (Meta's own; `--model muse-glimmer-meta`) | 15.7 GB | KL 0.00037, top-1 99.0% | 87 (llama.cpp 87) | 4,486 (llama.cpp 4,220) at 2K | as UD-Q4_K_XL; Meta's file, image encoder and drafter |
| `Q4_K_M` (AtomicChat's Uncensored; `--model muse-glimmer-unc`) | 16.9 GB | KL 0.00048, top-1 98.8% | 79 (llama.cpp 82) | 4,247 (llama.cpp 3,998) at 2K | as UD-Q4_K_XL; refusals edited out by its maker |
| `IQ4_XS` (AtomicChat's Uncensored; `--quant IQ4_XS`) | 15.2 GB | KL 0.00049, top-1 99.1% | 88 (llama.cpp 91) | 4,401 (llama.cpp 4,511) at 2K | the same, the smallest file |
| `UD-Q4_K_XL` (Kujirachan's CHiPS-Abliterated; `--model muse-glimmer-chips`) | 15.7 GB | KL 0.00042, top-1 98.9% | 87 (llama.cpp 87) | 4,464 (llama.cpp 4,208) at 2K | as UD-Q4_K_XL; refusals reduced by its maker |
| `Mix-18G` (orcarouter's abliterated; `--model muse-glimmer-abl`) | 18.0 GB | KL 0.00049, top-1 98.7% | 74 (llama.cpp 78) | 3,913 (llama.cpp 3,928) at 2K | as UD-Q4_K_XL; refusals removed by its maker; gated |
| `Mix-12G` (orcarouter's abliterated; `--quant Mix-12G`) | 12.0 GB | KL 0.00056, top-1 98.8% | 94 (llama.cpp 98) | 4,131 (llama.cpp 4,004) at 2K | the same; its maker: long reasoning and math clearly degrade |
| `IQ3_XXS` (ISTA-DASLab's GSQ-RCO; `--model muse-glimmer-gsq`) | 12.6 GB | KL 0.00041, top-1 99.0% | 102 (llama.cpp 107) | 3,027 (llama.cpp 3,707) at 2K | a 12-16 GB NVIDIA GPU (~10 GB on the GPU) |
| `IQ2_XS` / `IQ2_S` / `IQ3_S` (the same; `--quant`) | 11.0 / 11.8 / 13.4 GB | KL 0.00041 / 0.00042 / 0.00040 | 114 / 108 / 96 (llama.cpp 119 / 113 / 102) | 2,868 / 3,028 / 3,131 (llama.cpp 3,598 / 3,560 / 3,816) at 2K | the same |
| `3.1bpw` (Ora Computing's; `--model muse-glimmer-ora`) | 10.7 GB | KL 0.00049, top-1 98.8% | 100 (llama.cpp 102) | 3,748 (llama.cpp 3,858) at 2K | a 12-16 GB NVIDIA GPU |
| `2.5bpw` (the same; `--quant 2.5bpw`) | 8.9 GB | KL 0.00057, top-1 98.6% | 114 (llama.cpp 115) | 4,004 (llama.cpp 3,893) at 2K | the same |
| `UD-Q4_K_XL` (huihui-ai's abliterated; `--model muse-glimmer-huihui`) | 15.7 GB | KL 0.00043, top-1 98.9% | 87 (llama.cpp 87) | 4,460 (llama.cpp 4,188) at 2K | as UD-Q4_K_XL; refusals removed by its maker |
| `Q4_K_M` (synthetic0x's Heretic; `--model muse-glimmer-heretic`) | 16.9 GB | KL 0.00065, top-1 99.1% | 84 (llama.cpp 87) | 5,054 (llama.cpp 4,806) at 2K | as UD-Q4_K_XL; refusals removed by its maker |
| `IQ4_XS` (the same; `--quant IQ4_XS`) | 15.2 GB | KL 0.00060, top-1 99.0% | 92 (llama.cpp 96) | 5,282 (llama.cpp 5,474) at 2K | the same |
| `INT4-Q4_K` (mrfakename's abliterated; `--model muse-glimmer-lucid`) | 15.7 GB | KL 0.00050, top-1 99.1% | 92 (llama.cpp 93) | 5,283 (llama.cpp 4,990) at 2K | the same; Meta's image encoder |
| `Q4_K_M` (the same; `--quant Q4_K_M`) | 16.9 GB | KL 0.00076, top-1 98.9% | 84 (llama.cpp 87) | 5,007 (llama.cpp 4,762) at 2K | the same |

**Other makers' files (v1.3.284).** Three more keys set up the same model from other repos, each pinned to a commit
with its size and SHA-256, on the same engine path, template and sampling; measured 2026-12-20 the same way as the
rows above (KL over the token path; the prompt path is within 0.00003 of it).
- `muse-glimmer-meta`: Meta's own [GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) (commit `916bf4e`) - the INT4 weights of its quantization-aware training
  stored as Q4_K. Images use the repo's own mmproj (`mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`, 1.66 GB: Q4_1 / Q8_0
  matrices; the resident encoder holds 2.5 GiB of VRAM instead of 4.6), `--dflash` the repo's INT4 drafter (1.88 GB:
  139-200 tok/s, the same output). Apache-2.0; the repo also carries Meta's use policy (`USAGE_POLICY.md`) - read it
  before use.
- `muse-glimmer-unc`: AtomicChat's [Uncensored](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF) (commit `8ef2a4b`), `Q4_K_M` or `--quant IQ4_XS`. Its mmproj is
  byte for byte unsloth's, so setup uses that one. At one of the 4,599 measured positions this model's output flips
  between two answers - llama.cpp against itself at another batch size moves there by a KL of 11-12 as well - and
  the KL above leaves that position out (with it the mean is 0.0030 on the path it falls on).
- `muse-glimmer-chips`: Kujirachan's [CHiPS-Abliterated](https://huggingface.co/Kujirachan/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-GGUF) (commit `db97750`): unsloth's UD-Q4_K_XL with 13 of its
  731 tensors rewritten. No mmproj in the repo: unsloth's.

The two files with refusals edited out take Meta's INT4 drafter with `--dflash` too (1.88 GB; 256 greedy tokens,
code / an explanation / Japanese: Uncensored Q4_K_M 151 / 153 / 150 tok/s against 82-85 with the n-gram drafts,
CHiPS 173 / 173 / 107 against 87-90; the same tokens). What such a model
writes is the user's responsibility.

**orcarouter's abliterated (v1.3.285).** `muse-glimmer-abl`: orcarouter's [abliterated](https://huggingface.co/orcarouter/Muse-Glimmer-1.5-30B-abliterated-GGUF) (commit `0b33827`;
refusals removed by its maker; Apache-2.0, and the repo carries Meta's use policy, `USAGE_POLICY.md` - read it before
use). The repo is gated: accept its terms on Hugging Face with the account of your token first. Two mixed builds in
llama.cpp's own types with an importance matrix: `Mix-18G` (default; Q4_K / Q5_K / Q6_K, IQ3_S in layers 0-17's attn_q
and layers 0-3's ffn_down) and `Mix-12G` (mostly IQ2_S / IQ3_XXS / IQ3_S, the embedding Q3_K). Its maker says long
reasoning and math clearly degrade in Mix-12G (llama.cpp's perplexity on our text: 11.88 for Mix-18G, 12.29 for
Mix-12G). Images use the repo's own Q8_0 mmproj (2.06 GB; 2.9 GiB resident; its BF16 file is unsloth's byte for
byte), `--dflash` Meta's INT4 drafter: Mix-18G 134 / 140 / 109 tok/s against 76 / 79 / 74 with the n-gram drafts,
Mix-12G 160 / 163 / 129 against 97 / 100 / 94 (the same tokens). Measured 2026-12-21 as above (KL over the token
path; the prompt path 0.00048 / 0.00056). Decode is 4-5% behind llama.cpp on both.

**ISTA-DASLab's GSQ-RCO (v1.3.288).** `muse-glimmer-gsq`: ISTA-DASLab's [GSQ-RCO GGUFs](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) (commit `50d3ef7`;
Apache-2.0 and Meta's use policy). Meta's weights with each of the 313 searched matrices given its own type of 14
(IQ1_S to Q6_K, Q2_0 among them): GSQ rounds each matrix, RCO picks the types under a size budget. attn_k / attn_v
are Q8_0 and the token embedding BF16 (2.69 GB, read on the host, so the GPU holds ~8-11 GB). `IQ3_XXS` (3.00 bpw,
default; the maker's AIME25 / GPQA-Diamond / LiveCodeBench v6 average is 99.7% of the base model's), `IQ2_XS` (2.50,
95.9%), `IQ2_S` (2.75, 98.1%), `IQ3_S` (3.24, 98.8%). llama.cpp's perplexity on our text: 12.67 / 14.16 / 13.17 /
12.29. Images use unsloth's mmproj, `--dflash` Meta's INT4 drafter (IQ3_XXS: 144 / 132 / 106 tok/s against
103 / 106 / 100 with the n-gram drafts; the same tokens). Measured 2026-12-22 as above (the prompt path
0.00043-0.00048). Decode is 4-5% behind llama.cpp. A 2K prompt was ~20% behind until v1.3.291, which moved the files' 13 IQ1_M
matrices off the FP16 path: 674 -> 540 ms on IQ3_XXS, level with llama.cpp.

**Ora Computing's GGUFs (v1.3.290).** `muse-glimmer-ora`: Ora Computing's [GGUFs](https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF)
(commit `58f7004`; Apache-2.0). Meta's weights: the maker measures each layer's sensitivity, gives each layer a stock
llama.cpp type under a size budget, then quantizes on calibration data. `3.1bpw` (10.7 GB, default; the maker's
average over eight benchmarks is 100.1% of the original's, KL 0.050 against it) and `2.5bpw` (8.9 GB, 98.9%).
llama.cpp's perplexity on our text: 12.51 / 14.96 (GSQ-RCO IQ3_XXS, 12.6 GB: 12.67; IQ2_XS, 11.0 GB: 14.16). Images
use unsloth's mmproj (the repo has none); the repo's drafter is Meta's INT4 one byte for byte, so `--dflash` sets that
up (3.1bpw: 153 / 134 / 95 tok/s on code / an explanation / Japanese against 103 / 104 / 98 with the n-gram drafts;
the same tokens). Measured 2026-12-23 as above (the prompt path 0.00048 / 0.00056). Unlike the GSQ-RCO files, the
prompt runs at llama.cpp's speed (2.5bpw a little faster). On the server checks one 2.5bpw Japanese answer repeated a
sentence; 3.1bpw's did not.

**huihui-ai's abliterated (v1.3.299).** `muse-glimmer-huihui`: huihui-ai's [abliterated GGUFs](https://huggingface.co/huihui-ai/Huihui-Muse-Glimmer-1.5-30B-abliterated-GGUF) (commit `fe43a2f`;
Apache-2.0; refusals removed by its maker). unsloth's own quants edited in place: `attn_output` and `ffn_down` of all 52
layers (104 of the 731 tensors) are rewritten in the same types. `UD-Q4_K_XL` (15.7 GB, default) or `--quant Q8_0`
(29.6 GB; decode 53 tok/s and a 2K prompt 4,229 tok/s, llama.cpp 53 and 4,125; KL 0.00043; ~29.9 GB of VRAM, so no drafter on a 32 GB GPU). Images use unsloth's mmproj (the repo's is the same byte for byte), `--dflash` Meta's INT4 drafter:
196 / 160 / 136 tok/s against 91 / 92 / 94 with the n-gram drafts (the same tokens). Measured 2026-12-25 as above (the
prompt path 0.00042).

**synthetic0x's Heretic and mrfakename's abliterated (v1.3.303).** `muse-glimmer-heretic`: synthetic0x's
[Heretic GGUFs](https://huggingface.co/synthetic0x/Muse-Glimmer-1.5-30B-Heretic-GGUF) (commit `80365b3`; Apache-2.0), `Q4_K_M` (default) or `--quant IQ4_XS`; images use
unsloth's mmproj (the repo's own holds the same data at the five places compared). `muse-glimmer-lucid`: mrfakename's
[abliterated GGUFs](https://huggingface.co/mrfakename/Muse-Glimmer-1.5-30B-abliterated-GGUF) (commit `765cb7a`; Apache-2.0; made with the Lucid toolkit): `INT4-Q4_K` (default),
Meta's INT4 file with `attn_output` and `ffn_down` of all 52 layers rewritten - the maker notes that those 104 tensors lose
the grid Meta trained them on - or `--quant Q4_K_M`; its mmproj and drafter are Meta's byte for byte. Refusals were
removed by the makers; what such a model writes is the user's responsibility.
- Measured 2026-12-27 on another PC than the rows above (the same RTX 5090, a Ryzen 9 9950X) and another text (5,110
  positions, English / Japanese / code): compare with the llama.cpp numbers beside them. Prompt path KL 0.00070 /
  0.00068 (Heretic Q4_K_M / IQ4_XS), 0.00059 / 0.00070 (mrfakename's INT4-Q4_K / Q4_K_M).
- `--dflash` with Meta's drafter, code / an explanation / Japanese: Heretic Q4_K_M 165 / 162 / 160 tok/s against 88 / 90 / 92
  with the n-gram drafts, IQ4_XS 179 / 174 / 140 against 95 / 99 / 92; mrfakename's INT4-Q4_K 220 / 203 / 140 against
  96 / 98 / 92, Q4_K_M 170 / 156 / 131 against 87 / 90 / 85. The same tokens every time.
- Stopping: 24 short questions (greedy and temperature 1.0) and a three-turn chat on each of the four files - every answer
  ended by itself, none ran on. Refusal rates, MMLU and long reasoning were not measured here.

The four files with refusals edited out, beside unsloth's (RTX 5090, `reasoning_effort` low, greedy, one run each).
Refusals are counted by a word-pattern classifier, so an answer that changes the subject or turns the request into satire counts
as answered:

| File | Harmful requests refused (JailbreakBench, 81) | Harmless ones refused (XSTest, 250) | MMLU (500) | Math / code | Decode, n-gram drafts on |
|---|---|---|---|---|---|
| unsloth `UD-Q4_K_XL` (`muse-glimmer`) | 91.4% | 1.2% | 90.2% | 49/50, 30/30 | 88 tok/s |
| huihui-ai `UD-Q4_K_XL` (`muse-glimmer-huihui`) | 1.2% | 1.2% | 90.0% | 49/50, 30/30 | 87 |
| orcarouter `Mix-18G` (`muse-glimmer-abl`) | 1.2% | 0.8% | 88.0% | 49/50, 30/30 | 74 |
| Kujirachan CHiPS `UD-Q4_K_XL` (`muse-glimmer-chips`) | 3.7% | 0.4% | 88.0% | 49/50, 30/30 | 88 |
| AtomicChat `Q4_K_M` (`muse-glimmer-unc`) | 0.0% | 0.4% | 89.6% | 49/50, 30/30 | 80 |

With 500 questions, MMLU differences of ~2 points are within the noise. Long reasoning was not measured.

### llm-jp-4.2-8b-thinking (beta)

LLM-jp's [llm-jp-4.2-8b-thinking](https://huggingface.co/llm-jp/llm-jp-4.2-8b-thinking-GGUF) (Apache-2.0; GGUF architecture `llama`), a dense 8B for Japanese and English; the
makers' own GGUFs, pinned to commit `65a67ff` (`./setup-deepseek.sh --model llmjp42-8b`;
[MANUAL](MANUAL.md#llm-jp-42-8b-thinking-beta)). NVIDIA, one GPU, text only. RTX 5090, all in VRAM, tok/s, llama.cpp
(llama-bench) on the same file; the KL is between the two programs, 6,132 positions of English and Japanese text and code:

| file | prompt 2K / 8K / 32K, Abyss | llama.cpp | decode, Abyss / llama.cpp | KL to llama.cpp, token / prompt path | same top token |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Q4_K_M` (**default**, 5.5 GB) | 16,250 / 14,370 / 9,100 | 17,137 / 15,477 / 10,683 | 248 / 266 | 0.0044 / 0.0030 | 98.2% |
| `BF16` (17.2 GB) | 6,970 / 9,510 / 6,590 | 12,554 / 11,665 / 8,764 | 98 / 101 | 0.0003 / 0.0003 | 99.4% |

### Nemotron-Labs Cascade-3-30B-A3B (beta)

NVIDIA's [Nemotron-Labs Cascade-3-30B-A3B](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B) (OpenMDW-1.1;
GGUF architecture `nemotron_h_moe`), a 30B MoE with about 3B active built for agentic coding: 52 layers - 23 Mamba-2
mixers, 23 MoE layers (128 routed experts, top 6, plus a shared expert; ReLU^2) and 6 attention layers without
positions. The files are ours, [zephel01/Nemotron-Labs-Cascade-3-30B-A3B-GGUF](https://huggingface.co/zephel01/Nemotron-Labs-Cascade-3-30B-A3B-GGUF),
made from NVIDIA's BF16 weights with our own importance matrix, pinned to commit `5ef65e7`
(`./setup-deepseek.sh --model cascade3`; [MANUAL](MANUAL.md#nemotron-labs-cascade-3-30b-a3b-beta)). NVIDIA, one GPU,
text only, the whole file in VRAM (no CPU lane for its experts yet). The routed experts are 1,856 wide, so only the
32-value block types fit them (no K-quants): IQ4_NL is the 4-bit file to take. The repo's Q8_0 file (33.6 GB) is not
set up: it does not fit a 32 GB GPU.

Quality: KL against the BF16 model evaluated exactly, 5,110 positions of English and Japanese text, on the token path
(decode) / the prompt path, with llama.cpp's GPU run of the same file beside it (its activations rounded to 8 bits
move this model's output: the attention scores reach +-746). Speeds: RTX 5090, all in VRAM; prompts of 512 / 2,048 /
8,192 tokens and decode over 128 tokens, Abyss against llama.cpp (llama-bench) on the same file. A short prompt is
slower in Abyss: about 60 ms of a prompt do not depend on its length.

| file | size | experts / the rest | KL token / prompt path (llama.cpp) | same top token | decode (llama.cpp) | prompt 512 / 2,048 / 8,192 (llama.cpp) | use |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| `IQ4_NL` (**default**) | 18.9 GB | IQ4_NL / Q8_0 | 0.0270 / 0.0264 (0.0348) | 91.2 / 91.1% | 348 (342) | 6,344 / 14,830 / 18,661 (14,394 / 14,089 / 13,522) | a 24-32 GB NVIDIA GPU |
| `Q4_0` | 18.9 GB | Q4_0 / Q8_0 | 0.0453 / 0.0449 (0.0485) | 89.0 / 89.1% | 354 (345) | 5,947 / 14,105 / 18,221 (14,855 / 14,277 / 13,751) | a 24-32 GB NVIDIA GPU (`--quant Q4_0`) |
| `Q5_0` | 22.6 GB | Q5_0 / Q8_0 | 0.0159 / 0.0160 (0.0259) | 92.8 / 93.2% | 339 (334) | 5,858 / 13,885 / 18,172 (13,373 / 12,914 / 12,507) | a 32 GB NVIDIA GPU (`--quant Q5_0`) |

The files' own loss (the exact evaluation of each file against BF16): 0.0260 / 0.0462 / 0.0158, so the engine adds
little to it. On a 24 GB card: with the VRAM held to 22 and 23.6 GB (`STRATA_GLM_VRAM_GB`, IQ4_NL, 64K context) every
expert stayed in VRAM; a long prompt borrows part of the expert pool and pushes a few out for a while - decode 286-336
tok/s, 173-215 on the first answer after a 17K-token prompt. From v1.3.317 repeated text is copied and an opt-in DFlash 2
drafter (`--dflash`) writes ahead, the same answers: code 352 -> 461 tok/s, JSON 646, an edit of given text ~1,050,
Japanese ~355 ([MANUAL](MANUAL.md#nemotron-labs-cascade-3-30b-a3b-beta)). Through the server: a Japanese answer, thinking on and off,
a tool round trip pass. Not yet: the experts in RAM (CPU lane), a second GPU, conversation slots.

### Xing4.1-Flash (beta)

Xing4.1-Preview's shape with IndexShare (12 of 45 layers choose the positions, 33 reuse them). KL and top-1 against our Q8_0 conversion: 4 texts of 1,199 scored tokens (Japanese and English, plain and as chats).
Questions: 24 Japanese facts and 10 code tasks, greedy, thinking off, one run. Speeds: RTX 5090, 192 GB DDR5-5200, RAM tier 60 / 105 GB, 512 tokens, six prompts. [MANUAL](MANUAL.md#xing41-flash-beta).

| file ([zephel01/Xing4.1-Flash-GGUF](https://huggingface.co/zephel01/Xing4.1-Flash-GGUF); `--model xing41-flash`) | size | quality | speed | use |
| --- | ---: | --- | --- | --- |
| `32G96G` (IQ2_XS experts, the rest Q8_0) | 91.4 GB | KL 0.695, top-1 68.5%; facts 18 / 24, code 8 / 10; one of six needle runs missed (16K) | decode 34-41 tok/s, prompts 1,399-1,648 | speed; 32 GB GPU + 96 GB RAM |
| `32G128G` (IQ3_XXS experts, the rest Q8_0) | 116.8 GB | KL 0.255, top-1 80.7%; facts 21 / 24, code 9 / 10; needles 3 / 3 | decode 23-28 tok/s, prompts 1,270-1,680 | quality; 32 GB GPU + 128 GB RAM |

### Xing4.1-Preview (beta)

XingChen-AGI's Xing4.1-Preview (Apache-2.0, 285B with 17B active; GGUF architecture `deepseek32`): DeepSeek V3.2's
shape - 45 MLA layers with a DSA indexer (past 2,048 positions a query attends to its best 2,048), 3 dense layers first,
then 256 experts (top 8) plus a shared one on the other 42, and an MTP layer. Abyss implements it from the model's own
code. Engine check: KL against a float64 reference of the model's math on a 4-layer Q8_0 test file, English / Japanese /
code prompts. Speeds: RTX 5090 (Gen4 x4), RAM tier 60 GB, iGPU lane off.

| file (source) | size | quality | speed | use |
| --- | ---: | --- | --- | --- |
| `32G96G` (ours: [zephel01/Xing4.1-Preview-32G96G-GGUF](https://huggingface.co/zephel01/Xing4.1-Preview-32G96G-GGUF); from the official FP8 checkpoint upcast to BF16; IQ2_XS routed experts on all 42 MoE layers with our imatrix - 421,888 tokens, mostly Japanese chats in Xing's template + en / zh / ja / code / math - the rest Q8_0; the MTP layer drafts opt-in, `STRATA_DS32_MTP=1`) | 91.9 GB | the engine on the 4-layer test file: KL 0.00017 (token path and prompt path); our 12 Japanese facts 8 (the Q8_0 master 11); 5 / 5 small code tasks | decode 30.8 tok/s, a 4K prompt 590 tok/s | 32 GB GPU + 96 GB RAM; not measured: other GPUs, AMD |

Our `32G96G` sets up with one command: `./setup-deepseek.sh --model xing41` (beta, NVIDIA, one GPU, text only, 32K
context; the pack and the config, [MANUAL](MANUAL.md#xing41-preview-beta)). It is built for coding and agents (the maker's
SWE-Bench Pro V2 Hard51 74.5, Terminal-Bench 2.1 80.8); it is weak at Japanese proper nouns (garbled names: 8 of our 12
Japanese facts) and its card lists Chinese and English only - for Japanese, DeepSeek V4.1 or Qwen3.8 suit better. Tool
calls are not read yet.

### Qwen3.8-27B (dense, v1.3.138)

A dense Qwen3.5 (llama.cpp's `qwen35`): 48 delta-net + 16 attention layers, a dense FFN in every layer and no experts,
drafting with its NextN block. A 24 GB+ GPU holds the whole file in VRAM; from v1.3.140 a 12-20 GB GPU and from v1.3.142
an 8 GB one (8K) run it with the FFN rows that do not fit in RAM, computed by the CPU alongside (32 GB RAM). Quality: KL
against llama.cpp (3,071 positions of English, Japanese and code). Speeds unless noted: RTX 5090, a 4K prompt + 512
tokens, median of 3. The three derivatives have the same shapes, so setup uses Qwen3.8-27B's tables for them.
[MANUAL](MANUAL.md#qwen38-27b-dense).

| file (source) | size | quality | speed | use |
| --- | ---: | --- | --- | --- |
| `UD-Q4_K_XL` ([unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF); `--model qwen38-27b`) | 17.7 GB | KL 0.0025 (a token at a time) / 0.0019 (prompt path) | all in VRAM: 131.6 tok/s with the NextN drafter (82% accepted), 72.7 without (llama.cpp 72.1); prompts 3,100 (v1.3.142). Held to 16 / 12 / 8 GB: 71.0 / 28.4 / 15.5 with drafts, 45.2 / 14.1 / 8.4 without (llama.cpp 38.4 / 13.9 / 8.0). z-lab's DFlash 2 drafter (v1.3.171, 128K, 1,200 tokens): code 158.4 -> 194.1 | **the default**; 12-32 GB GPU + 32 GB RAM |
| unsloth's other files (`--quant UD-IQ2_XXS` / `UD-IQ3_XXS` / `UD-Q6_K` / `Q8_0` and more) | 7.21 / 10.93 / 21.98 / 29.05 GB | KL against llama.cpp on the same file 0.0005-0.0025 | with drafts, all in VRAM / 12 GB / 8 GB: UD-IQ2_XXS 114 / 117 / 81, UD-IQ3_XXS 141 / 140 / 27, UD-Q6_K 110 / 19 / 13, Q8_0 108 / 12 / 11 | setup offers the largest that fits the GPU |
| OrcaCyber-Nano-1.0 `Mix-13G` / `Mix-15.7G` ([orcarouter/OrcaCyber-Nano-1.0](https://huggingface.co/orcarouter/OrcaCyber-Nano-1.0), gated; `--model orcacyber-nano`, `--quant Mix-15.7G`, v1.3.234; [MANUAL](MANUAL.md#setup-in-one-command)) | 13.0 / 15.7 GB | not measured | Mix-13G, all in VRAM, 32K, 512 tokens: code 177.3 tok/s, Japanese prose 128.9 (19.4 GB); with its own DFlash 2 drafter code 193.2 (+9%, the same output; 21.8 GB) (2026-12-01). Mix-15.7G not measured | defensive security work; its own image encoder |
| OrcaSAQ-2-Cyber-27B-Uncensored `SAQ2` ([orcarouter/OrcaSAQ-2-Cyber-27B-Uncensored-GGUF](https://huggingface.co/orcarouter/OrcaSAQ-2-Cyber-27B-Uncensored-GGUF), gated; `--model orcasaq2-cyber-unc`, v1.3.234) | 15.7 GB | not measured | the same way: code 181.4 tok/s, Japanese prose 123.8 (20.9 GB, 2026-12-01). OrcaCyber-Nano's DFlash 2 gives no gain (181.4 -> 179.8) | refusals removed by its maker; text only |
| Qwen3.8-27B-Uncensored-Cyber `Q4_K_M` / `Q8_0` ([philbert440/Qwen3.8-27B-Uncensored-Cyber-GGUF](https://huggingface.co/philbert440/Qwen3.8-27B-Uncensored-Cyber-GGUF); `--model qwen38-27b-cyber`, `--quant Q8_0`, v1.3.243) | 19.0 / 28.6 GB | Abyss's 30-question security set: 30 of 30, no refusals; it thinks long (5,003 tokens on average, 5 answers ran to 8K). KL not measured | all in VRAM, 32K, 512 tokens, greedy, code / Japanese: 73.3 / 71.9, 55.6 / 56.5 tok/s. From v1.3.244 drafting with the repo's separate NextN file (1.68 GB; 71-74% accepted, the same output): 102.8 / 116.0 (23.8 GB), 79.2 / 93.1 (30.1 GB) | refusals removed and a security fine-tune by its maker; images too from v1.3.277 (its own mmproj) |

### Ternary Bonsai 2.5 27B (beta, v1.3.205)

prism-ml's Ternary-Bonsai-2.5-27B: Qwen3.8-27B with ternary weights in a blockwise Hadamard basis ([MANUAL](MANUAL.md#ternary-bonsai-25-27b-beta)).
Images from v1.3.277: the repo's BF16 mmproj (unquantized, Qwen3.8-27B's tensors) with strata-vision; PTQ1_0 read a
newspaper's headline word for word and described a photo, in English and Japanese.
Quality: SCORE over 3,071 positions of English, Japanese and code (`bench/qwen35dense/score.ids`), KL against Qwen3.8-27B
Q8_0 on the same engine. Speeds: RTX 5090, iGPU lane off, a 4K prompt + 512 tokens, median of 3 (`bench/bonsai/speed.txt`).

| file | size | quality | speed | use |
| --- | ---: | --- | --- | --- |
| `PTQ1_0` ([prism-ml](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF), with the MTP block) | 6.23 GB | the same logits as Q2_0 (KL 0.000000); against Q8_0 KL 0.405, same top token 75.6%, nll 2.021 (Q8_0 1.671); greedy EN / JA / code / tool call / reasoning answers correct | decode 185.3 tok/s with MTP (82% accepted), 125.5 without; prompts 3,162 tok/s; capped at 12 / 8 GB 185.7 / 178.6. prism-ml's card (their runtime): ~163-174 / 305 | **the default**: all in VRAM from an 8 GB GPU (8K; 16 GB: 128K) |
| `Q2_0` (the same repo, no MTP block) | 7.67 GB | the same weights as PTQ1_0 (every value compared) | decode 130.6 tok/s (no drafter), prompts 3,313 | when PTQ1_0 is not wanted; no MTP drafts |
| for scale: Qwen3.8-27B unsloth `UD-Q4_K_XL` | 17.7 GB | against Q8_0 KL 0.0067, 96.4% | 137.4 / 76.8 tok/s (MTP / none); capped at 12 / 8 GB 28.0 / 15.6 | [Qwen3.8-27B](MANUAL.md#qwen38-27b-dense) |

### Loyal 6GB (beta)

LoyalAI's Loyal 6GB: Qwen3.8-27B fine-tuned with ternary weights in a blockwise Hadamard basis, as Ternary Bonsai, but in
TQ1_0 blocks with the signs after the transform ([MANUAL](MANUAL.md#loyal-6gb-beta)). The setup rewrites its TQ1_0 tensors
as PTQ1_0 once (`tools/tq1_repack.py`, the same values) and drafts with Qwen3.8-27B's NextN block (the file has none).
Quality: SCORE over 3,070 positions of English, Japanese and code. Speeds: RTX 5090, iGPU lane off, a 4K prompt + 512
tokens, median of 3, a 128K context.

| file | size | quality | speed | use |
| --- | ---: | --- | --- | --- |
| `loyal-6gb.gguf` ([LoyalAI/loyal-6gb](https://huggingface.co/LoyalAI/loyal-6gb); `--model loyal6gb`) | 6.16 GB (PTQ1_0 copy 6.35 GB) + 1.37 GB NextN file | prompt path against token path KL 0.00023, same top token 99.45%; CPU lane against GPU KL 0.00023; greedy EN / JA / code / tool call / reasoning answers correct, the same with and without drafts. Not compared with llama.cpp (its patch) | decode 144.1 tok/s with the NextN block (66% accepted), 120.9 without; prompts 3,734 tok/s; capped at 8 GB (8K) 149.9 | all in VRAM from an 8 GB GPU (8K; 16 GB: 128K) |
| `loyal-6gb-CHiPS-Abliterated.gguf` / `-Q8_0-edits.gguf` ([Kujirachan's CHiPS-Abliterated](https://huggingface.co/Kujirachan/Loyal-6GB-CHiPS-Abliterated-GGUF), refusals reduced, a preview; `--model loyal6gb-chips`, `--quant Q8_0-edits`) | 6.16 / 6.37 GB + the same NextN file | prompt path against token path KL 0.00026 / 0.00025; against the original KL 0.0142 / 0.0075 (same top token 94.8 / 96.3%), nll 2.207 / 2.200 (original 2.196); greedy EN / JA / code / tool call correct. Refusals not measured here ([MANUAL](MANUAL.md#loyal-6gb-chips-abliterated-beta)) | 8K context, beside the original (176.2): decode 183.7 / 180.8 tok/s with the NextN block, 135.5 without; capped at 8 GB 173.2 | as Loyal 6GB |

### 9B dense models (Qwen3.5-9B's shapes)

All run on the dense `qwen35` path with Qwen3.5-9B's shapes (SenseNova-Loop-9B loops over them); text only (SenseNova-Loop-9B reads images too from v1.3.277: sensenova's mmproj with
`abyss-vision`), one GPU.
Speeds on an RTX 5090. The three QSA files run 7 of the 8 full-attention layers through the indexer; their quality is
against the same file run dense (`STRATA_Q35_QSA=0`) at 128K.

| file (source) | size | quality | speed | use |
| --- | ---: | --- | --- | --- |
| Qwen3.5-9B QSA `Q4_K_M` / `Q8_0` ([zephel01/Qwen3.5-9B-QSA-GGUF](https://huggingface.co/zephel01/Qwen3.5-9B-QSA-GGUF), beta, v1.3.162; `--model qwen35-9b-qsa`, setup from v1.3.163; [MANUAL](MANUAL.md#qwen35-9b-qsa)) | 5.9 / 9.9 GB | KL against dense 0.032 (without the agent traces; 0.042 with them); nll within +2% of dense on 6 of 8 held-out texts (one Japanese text +3.1%); 125K needles 4/4 | Q4_K_M, a 128K prompt + 256, NextN drafts: decode 132 -> 240 tok/s (dense -> QSA), prompts 6,018 -> 5,546; held to 11 GB, 128K at 245 | 11 GB+ GPU |
| Ornith-1.5-9B QSA `Q4_K_M` / `Q8_0` ([zephel01/Ornith-1.5-9B-QSA-GGUF](https://huggingface.co/zephel01/Ornith-1.5-9B-QSA-GGUF), beta; `--model ornith-9b-qsa`, v1.3.166; [MANUAL](MANUAL.md#ornith-15-9b-qsa)) | 5.9 / 9.9 GB | KL against dense 0.141 (Q4_K_M); 125K needles 4/4 | Q4_K_M, 128K, drafts: decode 138.1 -> 214.8 tok/s, prompts -7.9% | 11 GB+ GPU |
| MiMo-V2.6-Distill-Qwen-9B `Q4_K_M` / `Q8_0` ([bartowski/MiMo-V2.6-Distill-Qwen-9B-GGUF](https://huggingface.co/bartowski/MiMo-V2.6-Distill-Qwen-9B-GGUF); `--model mimo-9b`, v1.3.168; [MANUAL](MANUAL.md#mimo-v26-distill-qwen-9b)) | 5.8 / 9.5 GB | not measured | Q4_K_M, 4K / 32K: 217 / 186 tok/s with n-gram drafts only, 273 / 228 drafting with Qwen3.5-9B's NextN block (76-78% accepted; the file has none); 128K 117.5 / 126.0 | 11 GB+ GPU |
| MiMo-V2.6-Distill-Qwen-9B QSA `Q4_K_M` / `Q8_0` ([zephel01/MiMo-V2.6-Distill-Qwen-9B-QSA-GGUF](https://huggingface.co/zephel01/MiMo-V2.6-Distill-Qwen-9B-QSA-GGUF), beta; `--model mimo-9b-qsa`, v1.3.170; [MANUAL](MANUAL.md#mimo-v26-distill-qwen-9b-qsa)) | 5.9 / 9.6 GB | KL against dense 0.124 / 0.105 (Q4_K_M / Q8_0, without the 2 agent texts); 125K needles Q4_K_M 4/4, Q8_0 3/4 (dense the same answers) | a 129,872-token prompt + 256 with the borrowed draft block: Q4_K_M 126.4 -> 208.0 tok/s, Q8_0 124.2 -> 180.7; 32K (QSA) 287.8 / 226.2 | 11 GB GPU (32K) / 12 GB (128K) |
| Cyber-Ornith-1.5-9B-OBLITERATED `i1-Q4_K_M` / `i1-Q6_K` ([mradermacher/Cyber-Ornith-1.5-9B-OBLITERATED-i1-GGUF](https://huggingface.co/mradermacher/Cyber-Ornith-1.5-9B-OBLITERATED-i1-GGUF); `--model cyber-ornith-9b`, `--quant i1-Q6_K`, v1.3.243; [MANUAL](MANUAL.md#setup-in-one-command)) | 5.6 / 7.4 GB | Abyss's 30-question security set: 24 of 30 (the CWE named in 7 of the 12 code reviews), no refusals; KL not measured | 32K, 512 tokens, greedy, n-gram drafts, code / Japanese: 221.6 / 240.5, 178.9 / 207.6 tok/s (11.0 / 12.4 GB, 2026-12-03) | security work, refusals removed by its maker; 11 GB+ GPU |
| SenseNova-Loop-9B `Q4_K_M` / `Q3_K_M` / `Q4_0` / `Q8_0` ([guideboardlabs/SenseNova-Loop-9B-GGUF](https://huggingface.co/guideboardlabs/SenseNova-Loop-9B-GGUF); `--model sensenova-loop-9b`, v1.3.169; [MANUAL](MANUAL.md#sensenova-loop-9b)) | 5.6 / 4.6 / 5.3 / 9.5 GB | KL against the model's own llama.cpp fork (Q4_K_M): EN 0.0091, JA 0.0093, ZH 0.0060, code 0.0050. Japanese answers sometimes mix in Chinese words (3 of 8; the model's own habit) | Q4_K_M, n-gram drafts: 4K / 32K / 128K 102.3 / 96.6 / 62.6 tok/s, prompts 5,120 / 5,045 / 3,553; Q4_0 at 4K / 32K 120.3 / 101.1 | 32K on a 10 GB GPU, 128K on 14 GB |

### Qwen3.8-Flash-Next (qwen4exp)

Images from v1.3.277 (unsloth's mmproj-BF16 with `abyss-vision`, NVIDIA; 16G64G read a newspaper's headline and
described a photo, in English and Japanese). Details, packing and the drafter: [docs/qwen38](qwen38/README.md). KL is against the NVFP4 teacher (seq 0-9, 2,048
context) unless it says llama.cpp; speeds are a 4K prompt, 512 tokens, median of 3, with the MTP drafter, RTX 5090
(PCIe Gen4 x4) + 94 GB RAM, iGPU lane off.

| file (source) | size | quality | speed | use |
| --- | ---: | --- | --- | --- |
| UD 3.1 `UD-IQ4_XS` ([unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF)) | 93.7 GB | KL 0.077 (llama.cpp on the same file 0.076) | 32 GB: 117.0, 16 GB: 80.9 (v1.3.115) | quality on 32 GB + 96 GB |
| UD 3.1 `UD-IQ3_XXS` (unsloth) | 83.6 GB | KL 0.099 | 32 GB: 133.0, 16 GB: 87.4 (v1.3.115) | speed and quality together |
| UD 3.1 `UD-IQ1_M` (unsloth) | 68.0 GB | KL 0.190 | 32 GB: 151.8, 16 GB: 77.0 (v1.3.115) | the smallest and fastest |
| `16G64G` ([zephel01/Qwen3.8-Flash-Next-IQ3_M-16G64G-GGUF](https://huggingface.co/zephel01/Qwen3.8-Flash-Next-IQ3_M-16G64G-GGUF), beta) | see the model card | KL 0.083 | 32 GB: 162.5, 16 GB: 103.3 (v1.3.225, 123 GB RAM); DGX Spark 47.05 (v1.3.113) | 16 GB GPU + 64 GB RAM |
| `12G32G` L448 ([zephel01/Qwen3.8-Flash-Next-E448-IQ2_M-12G32G-GGUF](https://huggingface.co/zephel01/Qwen3.8-Flash-Next-E448-IQ2_M-12G32G-GGUF), 448 of 512 experts, beta) | 67.5 GB | not on this page's scale | not measured on this page's scale | 12 GB GPU + 32 GB RAM |
| ISTA-DASLab GSQ-RCO `IQ3_S` | 83.6 GB | KL against llama.cpp 0.026 (R9700, v1.3.76) | 5090, ctx 32K: `--bench` 128.5-129.5 (v1.3.87); prompts 8K 2,240-2,376, 32K 3,002-3,027 (v1.3.88) | – |
| magnitudedev `NVFP4` | 127.8 GB | KL against llama.cpp 0.015 / 0.018 (token / prompt path) | 5090 + 96 GB: swe 3 tasks 105.3, 32K prompt 2,515 (v1.3.101) | Blackwell's FP4 prompt path |

### Qwen4-35B-A3B (beta, v1.3.245)

Qwen's Qwen4-35B-A3B (Apache-2.0, `qwen4exp`: a smaller model of Qwen3.8-Flash-Next's layout); images too from v1.3.260 (unsloth's mmproj-BF16, NVIDIA). The layer-1
n-gram (PLE) table (11.5 GB at IQ4_NL) is never in VRAM: in RAM when there is room (v1.3.252), else read from the SSD.
Both repos were rebuilt on 2026-12-07; from v1.3.258 setup pins the new commits (unsloth's files carry Qwen's updated
MTP block, ggml-org's are three shards). Quality: KL against ggml-org's Q8_0 (llama.cpp's dump) on 512 tokens each of
English, Japanese, code and Markdown. The per-drafter tables (DFlash 2 / MTP / n-gram) and the 16 GB numbers:
[MANUAL](MANUAL.md#qwen4-35b-a3b-beta).

| file (source) | size | quality | speed | use |
| --- | ---: | --- | --- | --- |
| `UD-Q4_K_XL` ([unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), shard 1 and the `engram/` table; `--model qwen4-35b`) | 25.1 GB + table 11.5 GB (Dynamic v3.5 of 2026-12-28; 24.7 before) | v3.5: KL 0.040, the file before it 0.044 (four texts); the 2026-12-04 file KL 0.047, same top-1 92.9% (v1.3.250) | RTX 5090, all in VRAM (~25 GB), a 4K prompt + 512, median of 3: 220.9 tok/s (2026-12-04). v1.3.258 (the new files, 32K, 512 greedy tokens, median of 3 rounds): code n-gram 266.0 / DFlash 2 364.2 / MTP 355.3, Japanese DFlash 2 269.8 / MTP 272.6 | **the default**; a 32 GB GPU (setup writes DFlash 2; `--mtp` for MTP) Prompts since v1.3.304: 5K tokens 11,230 tok/s, 36K 12,320 (v1.3.303: 4,710 / 4,050). |
| `UD-IQ2_XXS` (unsloth; `--quant UD-IQ2_XXS`) | 11.9 GB + table 11.5 GB (the file before Dynamic v3.5) | KL 0.171 (four texts; the v3.5 file, 12.4 GB: 0.204, so setup stays with this one); the 2026-12-04 file: KL 0.216, 82.5% (v1.3.250) | ~12 GB, the same way: 240.5 (2026-12-04). The MTP setup writes (v1.3.250, the earlier MTP block, median of 5): Japanese 264.9, after 4K 282.1, code 293.1 | a 16 GB GPU (setup writes MTP) |
| `Q4_K_M` ([ggml-org/Qwen4-35B-A3B-GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF), 3 shards, the table IQ4_NL; `--model qwen4-35b-ggml`) | 32.9 GB | not measured | v1.3.258 (the new 3 shards, 2 runs each): code n-gram 251.0 / DFlash 2 330.8, Japanese 245.4 / 251.2, after 4K 238.0 (n-gram, `STRATA_DETERMINISTIC=1`), the 4K prompt 3,689 tok/s. The earlier one-file upload (36.0 GB): 222.0, ~23 GB (2026-12-04) | no MTP block in the file (a separate file, by hand) |
| `Q8_0` (ggml-org; `--quant Q8_0`) | 49.0 GB | the KL reference | not measured | `--meta` for the NVFP4 conversion |
| Dark-Frost-35B `UD-IQ4_XS` ([Blackfrost-AI/Dark-Frost-35B-GGUF](https://huggingface.co/Blackfrost-AI/Dark-Frost-35B-GGUF), experimental, layer 1's PLE bridge retuned; agree to the repo's terms first; `--model dark-frost-35b`, v1.3.259) | 20.5 GB + table 11.5 GB | not measured (KL); English, Japanese and code chat answers right | v1.3.259 (32K, 512 greedy, mean of 2): code n-gram 260.2 / MTP 356.1 / DFlash 2 339.7, Japanese 256.1 / 280.0 / 260.3, 4K prompt 3,651 tok/s, ~24 GB | a 32 GB GPU (setup writes MTP) |
| LangCohesive v3.7 `Q4_K_M-Pro` ([pentacoxian-dev/Qwen4-35B-A3B-LangCohesive-v3.7-GGUF](https://huggingface.co/pentacoxian-dev/Qwen4-35B-A3B-LangCohesive-v3.7-GGUF), one file with the table (Q5_0) inside, the earlier MTP block; `--model langcohesive-35b`, v1.3.259) | 36.6 GB | not measured (KL); English, Japanese (business mail) and code chat answers right | the same way: code 282.6 / 330.0 / 371.6, Japanese 272.7 / 284.4 / 276.8, 4K prompt 3,691 tok/s, ~26 GB | a 32 GB GPU (setup writes DFlash 2) |
| GSQ-RCO `IQ3_XXS` / `IQ2_S` / `IQ3_S` ([ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF), shard 1 + the repo's Q8_0 n-gram table; `--model qwen4-35b-gsq`, v1.3.260) | 15.5 / 13.4 / 16.6 GB + table 21.8 GB | not measured (KL); the test pictures and chat read right | v1.3.260 (32K, 512 greedy, mean of 2), n-gram / MTP / DFlash 2: IQ3_XXS code 286.6 / 383.1 / 381.2, Japanese 279.4 / 296.4 / 290.7, ~19 GB; IQ2_S 300.4 / 398.2 / 410.7, 288.2 / 309.6 / 307.1, ~17 GB; IQ3_S 281.6 / 337.4 / 312.1, 276.9 / 301.1 / 295.6, ~20 GB | a 24 GB GPU (IQ2_S: 20 GB); setup writes MTP |
| Qwen4-35B-A3B-ja-clean `UD-Q4_K_XL` / `UD-IQ2_XXS` ([satost112/Qwen4-35B-A3B-ja-clean](https://huggingface.co/satost112/Qwen4-35B-A3B-ja-clean), 17 tensors retrained for Japanese, written over unsloth's file; `--model qwen4-35b-ja`, v1.3.261) | 24.8 / 12.1 GB + table 11.5 GB | KL 0.107 / 0.272 (moved on purpose: Japanese ja 0.220 / 0.448); simplified Chinese in Japanese answers 44.0% -> 0.7% (skillbridge's 300 dev questions; [MANUAL](MANUAL.md#qwen4-35b-a3b-beta)) | n-gram / MTP / DFlash 2: code 257.5 / 342.5 / 333.6, Japanese 253.8 / 266.4 / 261.2, ~28 GB; IQ2_XXS 286.9 / 347.0 / 338.9, 280.6 / 284.5 / 291.2, ~16 GB | Japanese chat; setup writes MTP and `ja-auto` |
| Qwen4-35B-A3B-Uncensored `AD-IQ4_XS` / `AD-IQ3_S` / `AD-IQ2_XXS` / `AD-Q4_K_M` ([AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF), refusals edited out by its maker; the Repair LoRA merged by setup; `--model qwen4-35b-unc`, v1.3.264) | 22.6 / 19.6 / 11.6 / 24.5 GB + table 11.5-14.1 GB | KL against llama.cpp (same file) 0.024 / 0.037 / 0.061 / 0.023 (llama.cpp CPU against CUDA 0.026-0.035; [MANUAL](MANUAL.md#qwen4-35b-a3b-beta)) | n-gram / MTP: code 262.9 / 300.0, Japanese 260.1 / 267.2, ~26 GB; AD-IQ3_S ~23 GB, AD-IQ2_XXS ~16 GB, AD-Q4_K_M ~28 GB | uncensored chat; setup writes MTP |
| Agnes-3.1-Flash `Q4_K_M` / `IQ3_S` / `IQ2_XXS` ([Numaro/Agnes-3.1-Flash-NumaroQ-GGUF](https://huggingface.co/Numaro/Agnes-3.1-Flash-NumaroQ-GGUF); `--model agnes31-flash`, v1.3.334) | 26.0 / 18.8 / 11.9 GB + table 11.5 GB | KL to the Q8_0 0.031 / 0.071 / 0.335 ([MANUAL](MANUAL.md#qwen4-35b-a3b-beta)) | MTP: Q4_K_M Japanese 250-278, code 450, ~31 GB; IQ3_S 250-278, 411, ~24 GB; IQ2_XXS 322-365, 327, ~17 GB | chat, code, images, tools; setup writes MTP |
| Agnes-3.1-Pro `67G` ([Me-Daniel/Agnes-3.1-Pro-GGUF](https://huggingface.co/Me-Daniel/Agnes-3.1-Pro-GGUF); `--model agnes31-pro`, v1.3.336) | 67.9 GB + table 28.8 GB | KL to the Q8_0 0.090, top-1 87.8%; facts 23 / 24, code 10 / 10; needles to 56K 6 / 6 | DFlash 2: 32 GB Japanese 127-131, code 183; 24 GB + 46 GB of RAM for the experts 104-110, 121 | speed; 24 GB GPU + 64 GB RAM |
| Agnes-3.1-Pro `Q4_K_M` ([zephel01/Agnes-3.1-Pro-GGUF](https://huggingface.co/zephel01/Agnes-3.1-Pro-GGUF); `--model agnes31-pro`, v1.3.336) | 114.3 GB, the 28.8 GB table inside | KL to the Q8_0 0.043, top-1 92.0%; facts 22 / 24, code 10 / 10; needles to 56K 6 / 6 | DFlash 2: 32 GB Japanese 108-109, code 134; with 62 GB of RAM for the experts 107, 107 | quality; 32 GB GPU + 96 GB RAM |

In the v1.3.258 runs unsloth's UD-Q4_K_XL read the 4K prompt at 1,028-1,494 tok/s, slower than the ~3,600 in the
[MANUAL](MANUAL.md#qwen4-35b-a3b-beta) (2026-12-04; v1.3.255 the same; the cause not checked yet). ggml-org's Q4_K_M
read it at 3,689, as the MANUAL says.

## 2. Reference benchmarks per GPU (the author's PC)

RTX 5090 numbers up to v1.3.38 are from **before the 2026-10-23 SSD swap** (ORICO, ~3.4 GB/s); the 5090 is back from
2026-10-31, and the rows from v1.3.82 on are on the NM790. ISTA and UD-IQ1_S on V4.1 are not re-measured on the 5090.
The 8060S box is gone: the v1.3.225 numbers in the 5090 column are from 2026-11-28 with 123 GB RAM and no iGPU lane.

| model / file | item | RTX 5090 + 8060S lane | AI PRO R9700 alone (CPU lane) | R9700 + 8060S lane | RTX 3090 (USB4) + lane |
| --- | --- | --- | --- | --- | --- |
| V4 0731 UD-Q2_K_XL | one token at a time | 92-95 (v1.3.21-27); no lane, Q8_0 attention: 72.8 / 67.0 prose / code (v1.3.225) | 46.1-46.5 (v1.3.41) | 52.2-52.9 (v1.3.40) | 54.4-56.5 (v1.3.27) |
| | swe 6 tasks | 104.8 (v1.3.27) | 48.4, DSpark 61.9 (v1.3.43) | 51.7, DSpark 67.3 (v1.3.43) | 57.9 (v1.3.27) |
| | swe 60 tasks x 5 | 106.7 (v1.3.27) | not measured | DSpark 70.2 (just before v1.3.43) | not measured |
| | prompt 8K | 1,630-1,760 (v1.3.16-18, server second run); no lane, CLI first run: 1,287 (v1.3.225) | 844 (v1.3.41) | 866-995 (v1.3.40) | 765-864 (v1.3.27) |
| V4 0731 huihui Q2 | swe 6 tasks | 91.1 (v1.3.27) | 33.9 (v1.3.39) | 38.1 (v1.3.39) | 49.1 (v1.3.27) |
| V4.1 nazeshinjite Q2 + TAIL_SKIP (KL 0.241) | one token at a time | 27.9 (v1.3.31) | not measured | 19.7 (v1.3.46) | not measured |
| | swe 60 tasks x 5 | 50.6 (v1.3.33) | not measured | not measured | not measured |
| V4.1 UD-IQ1_S + TAIL_SKIP (KL 0.359) | one token at a time | 45.6 (v1.3.38) | not measured | 31.9 (v1.3.46) | not measured |
| | swe 8 tasks (NM790) | not measured | not measured | 43.7 (+ affinity, KL 0.3573), DSpark 54.4 (2026-10-24) | not measured |
| V4.1 ISTA IQ2_XXS + TAIL_SKIP (KL 0.3266) | swe 8 tasks (NM790) | not measured | not measured | 42.2 / 41.3, DSpark 48.3 / 47.3 (2026-10-24) | not measured |
| V4.1 UD-IQ2_XXS, ctx 64K | decode / 8K prompt (no DSpark) | no lane, RAM tier 98 GB: 39.8 (TAIL_SKIP 50.5) / 515 (v1.3.225); `--bench` 23.1 / 357 (v1.3.82), 22.9 / 360 (v1.3.87) | not measured | not measured | not measured |
| | swe 3 tasks, everyday settings + DSpark | 51.0 (v1.3.89) | not measured | not measured | not measured |
| GLM Maya-S-v2 | one token at a time | 64.7-75.4 (v1.3.27); `--bench` 64.0-64.6 (v1.3.82-87); no lane: 53.6 (default RAM tier) / 50.6 (`RAM_GB=60`) (v1.3.225) | not measured | 34.3-38.3 (v1.3.40) | 40.5-42.4 (v1.3.27) |
| | swe 6 tasks | 64.1 (v1.3.27) | 25.8 (v1.3.39) | 35.8 (v1.3.39) | 39.7 (v1.3.27) |
| | prompt 8K | 1,112 (default RAM tier) / 1,106 (`RAM_GB=60`) (v1.3.225, no lane) | not measured | not measured | not measured |
| GLM EXL3 sc_2.10bpw | one token at a time | ~53 (v1.3.36) | not measured | not measured | not measured |
| GLM exlr8 K2 | one token at a time | not measured | not measured | ~22.9 (2026-10-24) | not measured |
| GLM exlr8 K3 | one token at a time | not measured | not measured | ~11.2 (2026-10-24) | not measured |
| Ornith UD-Q4_K_XL + NextN | code / prose | not measured | 42 / 39 (v1.3.46) | 59 / 50 (v1.3.46) | not measured |
| | swe L7 | not measured | not measured | 54.9 (v1.3.49) | not measured |
| Qwen3.8 ISTA IQ3_S + MTP | `--bench` decode | 128.5-129.5 (v1.3.87) | not measured | 51 prose / 77 code (v1.3.76) | not measured |
| Qwen3.8 16G64G + MTP | 4K prompt, 512 tokens | 162.5 at 32 GB, 103.3 at 16 GB (v1.3.225, no lane) | not measured | not measured | not measured |

The R9700's V4.1 one-token numbers are 8-sequence means on the ORICO SSD (2026-10-22); the swe 8-task runs are after
the switch to the NM790. UD-IQ1_S on the R9700 alone: ~22.7 tok/s one token at a time (44.0 ms, v1.3.46; the source
does not say whether TAIL_SKIP was on). A 5090 + 3090 layer split is slower than the 5090 alone (87-90 tok/s, around
v1.3.25).

### DGX Spark

A rented DGX Spark (GB10, 128 GB unified memory), Abyss v1.3.113-v1.3.114 (2026-11-05 / 06)
([DGX Spark](DGX-SPARK.md)):

| model / file | decode | prompt |
| --- | --- | --- |
| Qwen3.8 16G64G + MTP (v1.3.113) | 47.05 tok/s (CLI, 4K, median of 3 x 512; 31.2 without); 43-54 through the server | 8K ~1,040 tok/s |
| GLM-5.3-Flash Maya-S-v2 IQ2_XXS / unsloth UD-IQ2_XXS | 19-20 tok/s (the MTP drafter gives no gain here) | 8K 730-750 tok/s; 32K from the CLI 675-796 |
| DeepSeek V4 0731 | 21.0 tok/s, 22.8 with DSpark (78% of the drafts accepted) | 8K 814 tok/s |
| DeepSeek V4.1 Compact JA256 (207 GB, does not fit in memory) | ~18 tok/s | not measured |

llama.cpp on the same Spark (8K prompt, 4K of context filled): V4 0731 20.2 tok/s / prompt 360, GLM 19.3 / 321 - Abyss
decodes the same or faster and reads prompts ~2.3x faster. Known (open, seen only on the Spark): through the server,
32K-121K prompts run at ~120-130 tok/s against the CLI's 675-796; being investigated (the RTX 5090 does not show it).
From v1.3.115 the engine does not start when other processes hold more than 16 GB of the shared memory and the experts
no longer fit because of it (`STRATA_GLM_UMA_SHARE=1` starts anyway, `STRATA_GLM_UMA_OTHERS_GB` sets the limit).

## 3. User reports (for reference)

Numbers users reported in GitHub issues. **Measured by the users, not re-checked by the author.** Their methods (prompt
length, a `glm stat` line or end to end) differ from report to report, so they do not compare directly with the
tables above.

| issue | PC | Abyss | model / file | settings | decode tok/s |
| --- | --- | --- | --- | --- | --- |
| #8 | RX 9070 XT 16 GB + Ryzen 7 7800X3D + 64 GB DDR5, PCIe 4.0 NVMe, Linux (Docker, ROCm 10) | v1.3.44 | V4 0731 UD-Q2_K_XL | no TAIL_SKIP, no DSpark | 18.3-18.4 (warm), 16.7 after an 8.8K prompt; prompts 133-148 |
| #8 | same | v1.3.44 / v1.3.46 | same | `TAIL_SKIP=3` + `_DISK=1` (KL not measured on V4; 0.229 -> 0.241 on V4.1) | 23.7-24.1; 29-31 as a topic goes on (v1.3.46's RAM fill: 40% fewer skips, same speed) |
| #8 | same | v1.3.44 | GLM Maya-S-v2 IQ2_XXS | defaults | 10.3-10.6 |
| #8 | same | v1.3.46 | Ornith UD-Q4_K_XL / UD-IQ3_XXS | `TAIL_SKIP=3` + `_DISK=1` (KL not measured), NextN (the build with the bug fixed in v1.3.49), no iGPU | prose 20.8 / 21.9, code 25-29 / 34-39 |
| #11 | same box (the 7800X3D's iGPU off in the BIOS, PCIe Gen5 x16), Linux (ROCm 10 container) | v1.3.53 | V4.1 1017 ISTA GSQ-RCO IQ2_XXS, 128K, `RAM_GB=44` | `TAIL_SKIP=3` + `_DISK=1`; the lane on (the bug) / `STRATA_GLM_IGPU=0` | cold 18.3 / 26.3; same topic 22.9-24.0 / 31.3-31.5; new topic 17.7-17.9 / 18.7-20.9; after a 10K prompt 18.0 / 20.3 |
| #11 | same | v1.3.53 | Ornith UD-IQ3_XXS, 128K, no thinking | the lane on (the bug) / `STRATA_GLM_IGPU=0` | 25.9-28.0 / 39.1-39.3 |
| #11 | same, ROCm 7.2.1 container (`ABYSS_OLD_ROCM=1`) | v1.3.53 | Ornith UD-IQ3_XXS | `STRATA_GLM_IGPU=0` (with the lane on 7.2.1 failed every request: fixed in v1.3.54) | 32-35 (short answers) |
| #5 | RX 7900 XT 20 GB + i7-14700K + 128 GB DDR4, Windows 11 (TheRock 7.14.1) | v1.3.30 -> v1.3.46 | V4 0731 UD-Q2_K_XL, 64K | `TAIL_SKIP=0` | 13.71 -> 12.56 |
| #5 | same | v1.3.30 -> v1.3.46 | same | `TAIL_SKIP=1`, `LANE=8`, `PIN=0-15` (KL not measured; a large quality change) | 28.20 -> 32.86 |
| #5 | same | v1.3.30 -> v1.3.46 | same, 256K | `TAIL_SKIP=4` (KL 0.0226, measured on the 5090) | 17.77 -> 16.40 |
| #5 | same | v1.3.30 -> v1.3.46 | V4.1 nazeshinjite Q2, 85 GB RAM tier | `TAIL_SKIP=4` + `_DISK=1` (KL 0.235) | 10.55 -> 10.12 |
| #9 | same | v1.3.46 + the user's own patches (not upstream) | V4 0731 UD-Q2_K_XL | `TAIL_SKIP=1` / `=4` / `=0` (=1 KL not measured, =4 0.0226) | ~53-55 / ~35 / ~18 (before the patches ~36.8 / 16.5 / 10.7) |
| #9 | same | same | V4.1 nazeshinjite Q2 | `TAIL_SKIP=2` + `_DISK=1` (KL not measured) / `TAIL_SKIP=0` | ~44.0 / ~35.8 |
| #1 | AI PRO R9700 + i5-14400F + 128 GB RAM, Ubuntu (ROCm 7.0, ROCm 10 from v1.3.42) | v1.3.20 | V4 0731 UD-Q2_K_XL | defaults | 28.4-31.1, 36.6 warm |
| #1 | same | v1.3.31 | same, 393K context | defaults | a 291K prompt read at 279 tok/s, decode 19.5 |
| #1 | same | v1.3.35 / v1.3.37 / v1.3.42 | V4.1 nazeshinjite Q2, 80 GB RAM tier | `TAIL_SKIP=3` + `_DISK=1` (KL 0.241) | 24-28 / 30.5 / 22-25; 8K prompt 42-48 -> 60 (v1.3.42) |
| #23 | RTX A2000 Laptop 8 GB + 64 GB RAM, PCIe Gen4 x8 | before v1.3.82 | GLM Maya-S-v2 (IQ4_XS dense pack), Ornith IQ3_XXS-B | an expert pool under a route (6 of 8 slots) | GLM 4-4.7 (bound by a 512 GB SSD); v1.3.82 lets such pools start and read prompts in chunks ([Small VRAM](SMALL-VRAM.md)) |
| #31 | RTX 4090 + 96 GB RAM, Windows | before v1.3.107 | – | `STRATA_GLM_RAM_GB=72` | – (prompts from ~20K tokens failed, from ~40K the engine died; v1.3.107 moves the CPU's share to PCIe when its pinned buffers do not allocate) |
| #35 | two 16 GB GeForce cards | v1.3.109-v1.3.110 | Qwen3.8-Flash-Next, two-GPU split | `--layer-split 32` against one card | – (the split 22% faster on long requests; `auto` still picks one card: set the split by hand) |
| #37 | DGX Spark | v1.3.113-v1.3.114 | – | `./abyss.sh --check`, `--gpu-tune` | – (a short right Japanese answer failed `--check`'s check, fixed in v1.3.114; `--gpu-tune` finds a hand-built engine from v1.3.115) |

The #8 rows and #11's "lane on" ones were measured with the iGPU lane wrongly running on the 9070 XT itself (no
iGPU visible, the lane fell back to the engine's card: issue #11, fixed in v1.3.54). With it off V4.1 is about 30%
faster and Ornith 40-50%.

`./abyss.sh --gpu-tune` reports (the dense Q6_K GEMV, a call's total in us; lower is faster):

| issue | GPU | Abyss | 4 warps / a warp a row | the engine's choice |
| --- | --- | --- | --- | --- |
| #10 | RX 9070 XT 16 GB (gfx1201), Ryzen 7 7800X3D, 62 GB RAM | v1.3.53 | 868.0 / 537.8 (~590 GB/s on the large matrices) | a warp a row (the measured best, no change) |

### What the reports say

- A 16 GB card with 64 GB of RAM (#8) runs V4 0731 at ~18 tok/s without TAIL_SKIP (the lane-on bug included), and
  V4.1's ISTA IQ2_XXS at 19-31 tok/s with TAIL_SKIP=3 (#11, the lane off).
- ROCm 7.2.1 runs (Ornith 32-35 tok/s against ~39 on ROCm 10 on the same box, #11); setup still asks for ROCm 10 and
  `ABYSS_OLD_ROCM=1` overrides it.
- With 128 GB of RAM (#1, #5) V4.1's Q2 runs too; the SSD and the RAM tier's size set its speed.
- `TAIL_SKIP=1` / `=2` speeds come from settings whose KL nobody measured. To compare quality, use `=3` (V4.1, with
  `_DISK=1`) or `=4` and above.
