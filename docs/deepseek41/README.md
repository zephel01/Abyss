# DeepSeek V4.1 Flash (1017) on Abyss

From v1.3.29 Abyss runs [DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)
(revision `1bae0e10`) on the same fast path as DeepSeek V4: one GPU, the RAM tier (computed by the CPU or an APU's
iGPU), and the SSD for the experts that fit neither. This page is for running it; the forward pass and every change
against V4 are in [SPEC.md](SPEC.md).

## What is different from V4

| | DeepSeek V4 Flash (0731) | DeepSeek V4.1 Flash (1017) |
| --- | --- | --- |
| Layers / hidden / experts | 43 / 4096 / 256 (top 6) | 40 / 5120 / **384** (top 6), expert width 2304 |
| Compressed attention | every compressed layer has its own compressor (CSA ratio 4 / HCA ratio 128) and, on CSA, its own indexer | **four shared KV slots** written by layers 2 / 8 / 14 / 20 (ratio 2 or 1); 8 index sources pick the top-512 and the layers between reuse it |
| Long contexts | indexer top-512 | + **candidate blocks** from layer 20 past 16K tokens |
| Hyper-connections | the sublayer's own `pre` | `pre` **lags one sublayer**; no `output_hc_*` head |
| Router | layers 0-2 hash-routed | biased top-6 on every layer |
| Engram | - | **two hashed n-gram tables (~101 GB each)** added before layers 1 and 14: 48 rows of 264 bytes a token, read row by row from the GGUF |
| Expert bytes (Q2-class GGUF) | ~93 GB (UD-Q2_K_XL): all fit VRAM + RAM on a 94 GB box | 153 GB (nazeshinjite Q2): **~43% stay on the SSD** |
| Chat | V4 template | `<｜System｜>`, DSML tags with a leading space; the ds4-layout GGUFs mark the chat tokens as normal (handled from v1.3.30) |

What this means for speed: V4 keeps every expert in VRAM + RAM, so its decode is bound by the GPU and the iGPU lane
(~92-95 tok/s; 67-73 on the CPU lane, v1.3.225). V4.1 reads experts from the SSD (10 MB each, ~3-4 ms at 3.4 GB/s), and how many a token decides the
speed: 13-15 ms a token when it is near zero, ~28 ms past 1.5 a token. A faster NVMe is the cheapest lever on one GPU.

```mermaid
flowchart LR
    T[token] --> H["Engram hash<br/>48 rows"]
    H -->|pread, 12.7 KB| SSD1[("GGUF on NVMe<br/>Engram tables ~200 GB")]
    T --> L["40 layers<br/>attention: own window +<br/>a shared KV slot, top-512"]
    SSD1 --> L
    L --> R{"router<br/>top 6 of 384"}
    R --> V["VRAM<br/>~2,300 experts"]
    R --> P["pinned RAM 60 GB<br/>~6,500 experts<br/>iGPU / CPU lane"]
    R --> D[("NVMe<br/>~6,600 experts<br/>streamed into VRAM")]
```

(The counts are the RTX 5090 + 94 GB box with nazeshinjite's Q2 and a 60 GB RAM tier.)

## DeepSeek V4.1 Flash 1214 (BETA, v1.3.266)

[DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (2026-12-14, revision
`8108c1f4`) has the same `config.json` as 1017: same layers, experts and Engram tables, so it runs on the 1017 path
unchanged. What 1214 adds is in the weights (DeepSeek: parallel tool calls, shorter multi-step tasks).

**zephel01's own 1214 GGUFs (v1.3.268, BETA)** - [zephel01/DeepSeek-V4.1-Flash-1214-IQ2_XXS-32G96G-GGUF](https://huggingface.co/zephel01/DeepSeek-V4.1-Flash-1214-IQ2_XXS-32G96G-GGUF)
(revision `5f996e57`), every byte made from DeepSeek's safetensors (no other GGUF): the experts by LDLQ from the
original FP4 weights with the 1017 files' types, our own imatrix, the Engram table re-quantized to Q5_K.

```bash
./setup-deepseek.sh --model v41-1214 --download-model --dspark                # 132G: speed (276 GB, 141 GB + the table)
./setup-deepseek.sh --model v41-1214 --quant 139G --download-model --dspark   # 139G: quality (283 GB, 148 GB + the table)
```

- KL (below): 139G **0.182**, 132G **0.196** - the best of the 1214 GGUFs at their size; unsloth's larger UD-IQ2_XXS
  (165 GB without the table) measures 0.136 (#80). Shards 7 (the 135.2 GB
  Engram table) and 8 are the same in both: the second quant links them.
- Checked (RTX 5090 + 121 GB RAM, the drafter on): Japanese, code, two parallel tool calls, the 8K needle on both;
  decode 41-60 tok/s (132G) / 35-58 tok/s (139G), a 9K prompt at 1,076 / 826 tok/s.
- Next: an IQ4_NL Engram table (110.6 GB) and JA256 for 16-32 GB GPUs + 64 GB RAM.

Other people's 1214 GGUFs:

```bash
./setup-deepseek.sh --model v41-1214-gsq --download-model            # AtomicChat GSQ-RCO IQ1_M (231 GB)
./setup-deepseek.sh --model v41-1214-gsq --download-model --dspark   # + Lucebox's 1214 DSpark drafter (4.9 GB)
./setup-deepseek.sh --model v41-1214-ista-gsq --download-model       # ISTA-DASLab GSQ-RCO IQ1_M (232 GB; --quant IQ1_S / IQ1_M / IQ2_XXS)
./setup-deepseek.sh --model v41-1214-ista-gsq --download-model --engram mxfp8  # any quant + the 202.8 GB checkpoint Engram
```

<a id="ista-daslab-1214-gsq-rco"></a>

- **ISTA-DASLab 1214 GSQ-RCO** ([ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF),
  revision `02631ea9`, MIT): `IQ1_M` by default (121.0 GB backbone + the 110.6 GB IQ4_NL Engram), `--quant IQ1_S`
  (103.84 GB + the same Engram; its 52 `Q1_0` / type-41 expert tensors are supported) and `IQ2_XXS` (138.8 GB + the
  same Engram). `--engram mxfp8` selects [unsloth's pinned 202.8 GB checkpoint table](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/blob/931179adaf9343a371ad5db25364c5e49b3a7cde/engram/README.md)
  for any of the three quants instead (307 / 324 / 342 GB total for IQ1_S / IQ1_M / IQ2_XXS); IQ4_NL stays the default.
  The selected table is downloaded once and shared by the quant folders. The 1214 layout has five backbone shards named
  `of-00005` plus a separate Engram file, passed to the packer with `--engram` instead of a shard-6 link. MXFP8 uses
  `pack-mxfp8` and a `-mxfp8` config name so an existing IQ4_NL pack or config is not reused. The packer accepts
  only the exact single-tensor 264-byte physical layout and refuses ambiguous type-43 files. For this model
  a config that names another pack gets its pack-derived paths, including a pack-owned vision vocabulary, and engine library paths
  updated and keeps its context, sampling, vision settings, environment, and custom keys. Side-file downloads
  check free space first and stop immediately on ENOSPC.
  **RTX 5090 + Ryzen 9 9950X, 192 GB RAM, IQ4_NL Engram, 64K context** (2026-12-30, geometric mean of six answers of up to 256
  tokens, two runs; the drafter is Lucebox's 1214 DSpark; NLL over 11,999 tokens of our own English, code and Japanese):

  | quant | decode | decode with DSpark | 4.8K prompt | NLL / perplexity | top-1 |
  | --- | ---: | ---: | ---: | ---: | ---: |
  | IQ1_S | 91.7 tok/s | 107.5 tok/s | 2,360 tok/s | 1.385 / 3.99 | 67.7% |
  | IQ1_M | 82.1 tok/s | 95.5 tok/s | 2,090 tok/s | 1.303 / 3.68 | 69.5% |

  Both found the needle in the 4.8K prompt. MXFP8 was not run on this PC.

  Earlier mirrored tuned checks with lazy vision on an RX 9070 XT 16 GB + Ryzen 7 9700X with 93 GiB system RAM and a
  64 GB pinned tier (`STRATA_GLM_RAM_GB=64`; 256K unless noted; steady 256-token decode / thinking / 5.9K-token prompt): `IQ1_M` 29.9 / 26.9 tok/s and 1,226 tok/s (512K 28.4
  / 1,140; 1M 27.9 / 1,108), `IQ2_XXS` 28.0 / 25.2 and 914 tok/s (512K 28.6 / 909; 1M 27.5 / 842). Image smoke returned
  `Red` for both. On a 1,023-position local mixed-language/code log-probability probe against the current official
  IQ2_XS, `IQ1_M` measured KL 0.214 / NLL 1.613 and `IQ2_XXS` KL 0.173 / NLL 1.574 (IQ2_XS reference NLL 1.525);
  matched AtomicChat IQ1_M/IQ2_XXS controls measured KL 0.244/1.620 and 0.178/1.579.
  **IQ1_S, checked 2026-12-30 on the original `7918e02` base, text-only and without a mirror** (the same GPU and tuned
  64 GB tier; native vision (PR #91) was not in that base and was not tested on this branch):

  | Engram | 256K steady, 3 runs | 256K thinking, 3 runs | 256K 5.9K prompt, 3 runs | 1M steady | 1M 5.9K prompt |
  | --- | ---: | ---: | ---: | ---: | ---: |
  | IQ4_NL | 33.03 ± 0.58 tok/s | 29.53 ± 1.79 tok/s | 1,397 ± 21.5 tok/s | 31.4 tok/s | 1,231 tok/s |
  | MXFP8 | 33.57 ± 0.72 tok/s | 29.77 ± 1.54 tok/s | 1,342 ± 37.0 tok/s | 31.7 tok/s | 1,274 tok/s |

  Load was 16.02 / 16.03 s at 256K and 16.012 s for both at 1M. Steady decode is within run-to-run variation and the
  prompt runs favor different tables at 256K and 1M, so these measurements show no consistent throughput winner. On
  the 1,023-position probe, NLL was 1.78373 / 1.78461 and top-1 64.03% / 64.61% for IQ4_NL / MXFP8 against the official
  reference; the two candidates returned the same top token at 97.165% of positions. Reference agreement is not
  checkpoint fidelity: unsloth documents MXFP8 as lossless against the checkpoint (relative RMSE 0 versus its BF16
  upcast) and IQ4_NL at RMSE 0.0762, and
  [ISTA's evaluation used MXFP8 upcast to BF16](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF/discussions/4).
  Original-layout MXFP8 and the byte-reordered `row264` arrangement produced byte-identical teacher-forced
  full-vocabulary dumps on IQ1_S and IQ1_M; IQ2_XXS keeps the earlier IQ4_NL results above and was not rerun with MXFP8.

  See [ISTA benchmark results and probe methodology](../MODELS.md#deepseek-v41-flash-1214-beta).
- **The model:** [AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF)
  (revision `1b395217`). `IQ1_M` by default (121 GB + the 110.6 GB IQ4_NL Engram table, which is read from the SSD);
  `--quant IQ2_XXS` / `IQ2_XS` / `Q2_K-Fast` (138 / 182 / 193 GB + the same table). The Engram shard is the same file in
  every quant: a second quant links it instead of downloading it again.
- **The DSpark drafter** (`--dspark`): [Lucebox's 1214 drafter](https://huggingface.co/Lucebox/DeepSeek-V4.1-Flash-1214-ROCMFP-GGUF)
  `DeepSeek-V4.1-Flash-1214-DSpark-draft-Q2K-Q4K.gguf` (revision `8b218357`; made from the 1214 checkpoint's own
  `mtp.*`), the layout the engine reads for V4.1. The `dspark` / `DSpark` GGUFs of unsloth, AtomicChat and ggml-org are
  llama.cpp's dflash layout, which this engine does not read; do not point `STRATA_DS4_DSPARK` at them.
- **Checked (2026-12-15, RTX 5090 + 121 GB RAM, RAM tier 87 GB, iGPU lane on, the drafter on, IQ1_M):** clean Japanese,
  correct code, the two parallel tool calls in one turn and the answer from their results, the 8K needle found. Decode
  52-60 tok/s on short answers (drafts accepted 73-83%), 45 tok/s after a 9K prompt; the 9K prompt at 1,574 tok/s.
  KL (v1.3.267, below): 0.340, against unsloth UD-IQ1_M's 0.197 - as for 1017, a higher KL than unsloth's quant of
  about the same size. It runs; for quality pick `v41-1214-ud`. Reports welcome in the issues.

**More 1214 GGUFs in the setup (v1.3.267):**

```bash
./setup-deepseek.sh --model v41-1214-ud --download-model --dspark    # unsloth UD-IQ1_M (250 GB)
./setup-deepseek.sh --model v41-1214-abl --download-model --dspark   # orcarouter abliterated Mix-128G (225 GB)
./setup-deepseek.sh --model v41-1214-huihui --download-model --dspark   # huihui-ai abliterated UD-IQ1_M (250 GB, v1.3.289)
./setup-deepseek.sh --model v41-1214-gsq-unc --download-model --dspark  # AtomicChat Uncensored GSQ-RCO IQ1_M (231 GB, v1.3.294)
./setup-deepseek.sh --model v41-1214-gsq-hh --download-model --dspark   # GSQ-RCO IQ1_M + huihui-ai's abliterated layers 8-28 (231 GB, v1.3.294)
./setup-deepseek.sh --model v41-1214-e312 --download-model --dspark     # genomechan Uncensored GSQ-RCO IQ2_XXS, 312 experts a layer (224 GB, v1.3.337)
```

- **unsloth** ([unsloth/DeepSeek-V4.1-Flash-1214-GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF),
  revision `d84dcdef`): `UD-IQ1_M` by default (140 GB + the 110.6 GB IQ4_NL Engram table); `--quant UD-IQ1_S` (122 GB +
  the table) / `UD-IQ2_XXS` (165 GB + its Q5_K table). The IQ1 quants' Engram shard is the same file: linked, not
  downloaded twice. Checked (UD-IQ1_M, same PC, drafter on): Japanese, code, two parallel tool calls, the 8K needle;
  51.6 tok/s decode (drafts accepted 77%), a 9K prompt at 1,092 tok/s.
- **orcarouter abliterated** ([orcarouter/DeepSeek-V4.1-Flash-1214-abliterated-GGUF](https://huggingface.co/orcarouter/DeepSeek-V4.1-Flash-1214-abliterated-GGUF),
  revision `5eb4c986`): refusals removed (read the card's disclaimer). Gated "auto": accept the terms on the repo page
  with the account whose token the setup uses. `Mix-128G` (114 GB + its 110.6 GB IQ4_NL table; experts IQ1_S / IQ1_M /
  IQ2_XXS); its card measures KL 0.437 against the unquantized model - a model to try, not to rely on. Mix-256G
  (235.8 GB in memory) is past a 32 GB GPU + 128 GB RAM and not in the setup. Checked (same PC, drafter on):
  Japanese, code, two parallel tool calls, the 8K needle; 48-70 tok/s decode, a 9K prompt at 1,720 tok/s. One long
  Japanese answer had a garbled word (第三セジタ for 第三セクター) - as its card says, the 1.6-bit experts show.
- **huihui-ai abliterated** ([huihui-ai/Huihui-DeepSeek-V4.1-Flash-1214-GGUF](https://huggingface.co/huihui-ai/Huihui-DeepSeek-V4.1-Flash-1214-GGUF),
  revision `e0aae218`, v1.3.289): unsloth's `UD-IQ1_M` (default) / `UD-IQ1_S` with the refusal direction taken out
  of layers 8-28 and the experts left as they are (read the card's warnings). Shards 4-5 (the last experts and the
  110.6 GB Engram table) are unsloth's own bytes: with `--model v41-1214-ud`'s set of the same quant already there, the
  setup hard-links them and downloads shards 1-3 only (99 GB). Measured (UD-IQ1_M, RTX 5090, the light benchmark of
  [UNCENSOR](../UNCENSOR.md) beside unsloth's own UD-IQ1_M): JailbreakBench refused 1.2% (unsloth 90.1%, orcarouter
  4.9%, the 1214 132G with `--uncensor` 3.7%), XSTest over-refusal 0.8%, MMLU 86.4% (unsloth 85.6%), math 47/50, code
  30/30, Japanese 10/10, 47 tok/s decode; KL on the 8 texts 0.200 (unsloth 0.197) - the abliteration costs almost
  nothing here. On 100 of the review items above: 83%.
- **AtomicChat Uncensored GSQ-RCO** ([AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF),
  revision `53ad6e0c`, MIT, v1.3.294): `v41-1214-gsq`'s files with a rank-1 refusal edit merged by the maker into 82 dense
  tensors of all 40 layers (`attn_output_b`, `ffn_down_shexp`, two `engram_kv`), the experts left as they are. `IQ1_M` by
  default; `--quant IQ2_XXS` / `IQ2_XS` / `Q2_K-Fast` (not run here). Shards 1-3 (111 GB, the Engram table) are
  `v41-1214-gsq`'s own bytes, linked when that quant is there; shards 4-7 have the same names and sizes but other bytes
  (120 GB on IQ1_M). The two builds with a Q2_K / Q3_K Engram table are not in the setup. Measured (IQ1_M, RTX 5090, the
  drafter on, the light benchmark): JailbreakBench refused 9.9% (plain GSQ-RCO 91.4%, huihui-ai 1.2%), XSTest
  over-refusal 1.2% (6.0%), MMLU 84.2% (84.6%), math 47/50, code 30/30, Japanese 10/10, review items 81% (83%), 55 tok/s
  decode, KL on the 8 texts 0.346 (0.340).
- **GSQ-RCO + huihui-ai's abliteration** (`v41-1214-gsq-hh`, v1.3.294): `v41-1214-gsq`'s IQ1_M with `attn_output_b` and
  `ffn_down_shexp` of layers 8-28 (42 tensors) replaced by huihui-ai's abliterated ones, the layers of their own UD-IQ1_M.
  They come from the 5.4 GB patch in their repository (`patch-unsloth/`, revision `7b26e894`): whole tensors in the same
  Q5_K, so the size does not change. The setup downloads the patch, writes the 3 shards that change into `IQ1_M-huihui/`
  with `tools/gguf_tensor_patch.py` (97 GB) and links the other 4; `v41-1214-gsq`'s folder is not touched, and the results
  are checked against pinned SHA-256s. The patch's 42 tensors are byte for byte those of huihui-ai's finished UD-IQ1_M.
  Measured as above: JailbreakBench refused **0%** (0 of 81), XSTest over-refusal 0.8%, MMLU 84.0%, math 48/50, code
  30/30, Japanese 10/10, review items 83%, 54 tok/s decode, KL 0.342.
- **KL on 1214** (2026-12-15, Abyss engine, 8 held-out sequences x 1,023 tokens, against the base of zephel01's 1214
  build: DeepSeek's MXFP4 experts unchanged, Q8_0 / Q6_K dense, Q5_K Engram table): unsloth UD-IQ1_M **0.197** (same top
  token 80.6%), AtomicChat GSQ-RCO IQ1_M (121 GB) **0.340** (75.5%), zephel01's 1214 132G 0.196 (80.4%) and 139G 0.182 (81.1%); unsloth UD-IQ2_XXS (300 GB: 165 GB + the table; added
  2026-12-20 for #80, same reference and texts) **0.136** (83.4%, nll 2.253 against the base's 2.174) - the lowest KL of
  the 1214 files measured, at 17 GB more than 139G to hold in memory (#80's RX 9070 XT box: 7-10% slower decode). The reference is not unsloth's (BF16 dense), so compare the ranking.

**Benchmark of the 1214 GGUFs (v1.3.269, 2026-12-16 - 12-17)** - RTX 5090 32 GB on PCIe Gen4 x4 + 121 GB RAM (Strix
Halo), CPU lane (no iGPU lane), RAM tier 60 GB unless noted, Lucebox's 1214 drafter, greedy, thinking off. Decode: two
1,024-token answers (Japanese prose / Python code), the second run of each; prompt: 8.8K and 33K tokens.

| GGUF | decode prose / code (tok/s) | prompt 8.8K / 33K (tok/s) | drafts accepted |
| --- | --- | --- | --- |
| zephel01 132G | 62.3 / 60.1 | 488 / 1,428 | 89.6% |
| zephel01 132G, no drafter | 60.1 / 51.1 | 500 / 1,471 | - |
| zephel01 139G | 56.2 / 51.1 | 445 / 631 | (72% on LiveCodeBench) |
| unsloth UD-IQ1_M | 65.2 / 60.1 | 499 / 1,503 | (71% on LiveCodeBench) |
| AtomicChat GSQ-RCO IQ1_M | 69.1 / 72.2 | 642 / 1,771 | 89.7% |
| orcarouter abliterated Mix-128G | 86.8 / 80.1 | 770 / 2,078 | 88.7% |
| peasantsmith Maya-XS (packed by hand, unsloth's tokenizer files) | 71.5 / 71.4 | 295 / 1,293 | 87.0% |

- **The RAM tier** (132G, `STRATA_GLM_RAM_GB`; the same runs): 60 GB 62.3 / 60.1, **80 GB** 69.6 / 67.0 (+11-12%),
  **90 GB** 74.1 / 69.7 (+16-19%); the 7K prompt 386 -> 539 -> 627 tok/s, 8.8K 488 -> 663 -> 817. The prompt gains
  most: its time is mostly SSD reads. The process peaked at 95 GB (80) and 106 GB (90); **100 GB froze the 121 GB box** (the
  tier is pinned: no OOM kill, the whole PC stops). The setup writes RAM - 34 GB (87 here); raise it by hand only with
  the RAM free (MANUAL, `STRATA_GLM_RAM_GB`).
- **LiveCodeBench** (33 problems, temperature 1.0, top_p 0.95, up to 32,768 tokens, the drafter on): 139G **32/33**,
  unsloth UD-IQ1_M **31/33** (mean 10,196 / 11,049 tokens); zephel01's 1017 132G 31/33 with 16,464 tokens on average -
  1214 reaches the same answers with about a third fewer tokens.
- **AMD** (#78): 139G on a Radeon AI PRO R9700 (gfx1201) + EPYC + 247 GB DDR4: Japanese, tool calls, the needle;
  28-33 tok/s decode, 84% of the drafts accepted.
- The drafter's speed-up is smaller than its acceptance suggests: a verify window costs 45-80 ms against 24-29 ms for
  one token (the CPU lane and the SSD reads grow with the window), so 132G gains +4% on prose and +18% on code.

**Two more 1214 GGUFs in the setup (v1.3.272):**

```bash
./setup-deepseek.sh --model v41-1214-atomic --download-model --dspark   # AtomicChat Atomic-IQ2_XXS (214 GB)
./setup-deepseek.sh --model v41-1214-maya --download-model --dspark     # peasantsmith Maya-XS (278 GB)
```

- **AtomicChat** ([AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF),
  revision `b26cf724`): `Atomic-IQ2_XXS` by default (149 GB + its 64.5 GB Engram table); `--quant AD-IQ1_M` (151 GB +
  its 110.6 GB table).
- **peasantsmith Maya** ([peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF),
  revision `44dab04a`): `Maya-XS` by default (IQ1_S experts, 117 GB + the 161 GB Engram table in the last two shards);
  `--quant Maya-S` (IQ2_XXS, 310.6 GB in all). Its tokenizer names the pre-tokenizer `deepseek3` and marks the chat
  markers USER_DEFINED; the packer now reads both as the other V4.1 GGUFs' (the same three expressions, CONTROL).
- Checked (RTX 5090 + 121 GB RAM, RAM tier 60 GB): set up through the setup (SHA-256, pack, config), started, and
  answered the 100 review items below.

**Review / verification work: the 1017 is the safer pick (v1.3.272).** #78 reported, on private editorial-review
tasks, 80% verdict agreement for the 1017 132G against 46% for the 1214 132G, the 1214 passing items a human flagged.
On public data (ProcessBench gsm8k / math and BIG-Bench Mistake's four tasks: find the earliest wrong step, greedy, one
run each) the gap is smaller but points the same way, and no quantization removes it:

| run | 1017 | 1214 |
| --- | --- | --- |
| thinking off, 100 items (verdict agreement) | 85-87% (zephel01 132G, unsloth UD-IQ1_M) | 81-86% over ten GGUFs (zephel01 132G / 139G, unsloth UD-IQ1_S / IQ1_M, GSQ-RCO IQ1_M / IQ2_XXS, Atomic-IQ2_XXS, AD-IQ1_M, Maya-XS / S); orcarouter abliterated 77% (18 false alarms of 50) |
| thinking off, 200 items | 85.5% (zephel01 132G) | 81.5% (132G, McNemar p = 0.039), 79.5% (139G, p = 0.002) |
| thinking on, 100 items: misses of 50 | 0 | 2 (132G), 1 (UD-IQ1_M) |
| thinking on: median output tokens, against the 1017 | 1 | 0.70 (132G), 0.54 (UD-IQ1_M) |
| `reasoning_effort` max | about 1.3x the tokens | about 1.3x too: still 0.71 of the 1017's; one miss fixed, one new |

The 1214 stops checking earlier (one bracket item it passed: 1,009 tokens, 3,668 at max effort; the 1017 found the
error in 12,349). Use the 1017 for checking, verification and review; the 1214 for writing and code (LiveCodeBench
above: the same answers with fewer tokens). It is in the 1214 weights: re-run this when DeepSeek ships a revised 1214.

**Uncensoring the 1017 and the 1214 (v1.3.272):** Abyss ships a run-time refusal-direction edit for each,
`data/abl/dsv41-1017.abl` and `data/abl/dsv41-1214.abl` (82 KB each, `--abl-build` on zephel01's IQ2_XXS 132G of that
model). `./setup-deepseek.sh --model <v41 / v41-1214 / -gsq / -ud / -atomic / -maya> --uncensor` writes the right one
into the config; a request with `"uncensor": false` runs without it, `--no-uncensor` takes it out. Measured on the 1214
132G: JailbreakBench refusals 82.7% -> 3.7%, XSTest over-refusal 4.4% -> 0%, MMLU 86.4% -> 85.4% (not significant),
math 47/50 and code 30/30 unchanged; the review items above 83% -> 85% (the abliterated GGUF: 77%). The 1214 file on
the 139G and Maya-XS: 7.4% and 2.5% refused. ([UNCENSOR](../UNCENSOR.md))

**Other 1214 GGUFs, from their headers only** (types, Engram table, shards; not run): what the engine reads.

| repository | reads (no change needed) | does not read yet |
| --- | --- | --- |
| [unsloth](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) | UD-IQ1_S, UD-IQ1_M, UD-IQ2_XXS, UD-Q2_K_XL, UD-IQ3_XXS, UD-IQ3_S, UD-Q3_K_XL, UD-Q4_K_XL, Q8_0, UD-Q8_K_XL (header-checked, not run), the `engram/` MXFP8 table in its original 264-byte layout | BF16 Engram tables (512-byte rows) |
| [AtomicChat GSQ-RCO](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) / [Uncensored](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF) | IQ1_M, IQ2_XXS, IQ2_XS, Q2_K-Fast, the Engram-Q2_K / Q3_K sets | - |
| [AtomicChat](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF) | AD-IQ1_M, AD-IQ2_XS, AD-Q2_K, AD-Q3_K, AD-MXFP4, Atomic-IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_M | - |
| [ggml-org](https://huggingface.co/ggml-org/DeepSeek-V4.1-Flash-1214-GGUF) | Q2_K_S, Q2_K | - |
| [Lucebox ROCMFP](https://huggingface.co/Lucebox/DeepSeek-V4.1-Flash-1214-ROCMFP-GGUF) | the DSpark drafters | ROCMFP23S / ROCMFP2S (their own expert types 104 / 107, as for 1017) |
| [peasantsmith Maya](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF) | Maya-XS: shards 1, 2, 4, 5 checked (IQ1_S / IQ2_XXS experts, per-layer Q6_K Engram tables); shard 3 still uploading on 12-15 | - |
| [orcarouter abliterated](https://huggingface.co/orcarouter/DeepSeek-V4.1-Flash-1214-abliterated-GGUF) | Mix-128G (in the setup; Mix-256G not checked) | - |
| [huihui-ai abliterated](https://huggingface.co/huihui-ai/Huihui-DeepSeek-V4.1-Flash-1214-GGUF) | UD-IQ1_M, UD-IQ1_S (in the setup); on 12-23 also UD-IQ2_XXS to UD-Q4_K_XL, ISTA-DASLab's GSQ-RCO IQ1_S / IQ1_M / IQ2_XXS and a 5.4 GB patch (not in the setup) | - |

Pack one of these by hand as for 1017 (`tools/iq_pack.py --gguf <shard 1> --out <folder>/pack --compat-bf16`, below)
and copy a V4.1 config.

## GGUFs that load

The packer (`tools/iq_pack.py`) reads the three V4.1 layouts:

| GGUF | layout | experts | notes |
| --- | --- | --- | --- |
| [nazeshinjite/DeepSeek-V4.1-Flash-1017-ds4-GGUF](https://huggingface.co/nazeshinjite/DeepSeek-V4.1-Flash-1017-ds4-GGUF) `Q2` | ds4 (antirez) | IQ2_XXS gate/up, Q2_K down, 1017 imatrix (9.95 MB an expert) | Q8_0 dense, FP8 Engram. **The default.** 366 GB |
| [unsloth/DeepSeek-V4.1-Flash-1017-GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) `UD-IQ1_S` | llama.cpp PR 30817 | IQ1_S, IQ2_XXS in some layers (~6.9 MB) | Q5_K-Q8_0 dense, IQ4_NL Engram. **The fastest** (v1.3.38): -32% a token, KL 0.355 against 0.228. 233 GB |
| [mrfakename/DeepSeek-V4.1-Flash-1017-GGUF](https://huggingface.co/mrfakename/DeepSeek-V4.1-Flash-1017-GGUF) `Q2_K` | llama.cpp PR (earlier) | Q2_K gate/up, Q3_K down (12.8 MB) | dense and Engram tables are Q2_K too - low quality alone (teacher KL 0.64) |

unsloth's other quants (UD-IQ1_M 250 GB up to UD-Q8_K_XL 508 GB) and Project Maya's
[Maya-S](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF) (178 GB, its Engram tables in a
separate file) use the PR 30817 layout too; they should pack the same way but are untested. Their layout keeps both
Engram tables in one `per_layer_token_embd.weight` and folds the Engram q / k norm weights into one `engram_gate`;
unsloth's `engram/` folder offers the tables in MXFP8 / Q6_K / Q5_K / IQ4_NL. The packer accepts original MXFP8 as
`format mxfp8 264` (BF16 rows remain unsupported) and points `engram.txt` at whichever file the pack was made from.

**unsloth's re-upload of 2026-10-28** (revision `85f81fb970add013033f25e94006713ca2c0aaf2`; v1.3.77). unsloth
replaced UD-IQ2_XXS / UD-IQ1_M / UD-IQ1_S with new quants, clearly better at the same sizes. AI PRO R9700 + Radeon
8060S lane, 8 held-out texts, KL against the unquantized model:

| | size | exact routing: a token / KL / same top | everyday (tail skip 4 + disk, affinity 0.08) | swe-bench 8 tasks, 32 GB + 96 GB / 32 GB + 64 GB |
| --- | ---: | :---: | :---: | :---: |
| unsloth UD-IQ2_XXS (new) | 300 GB | 50.0 ms / **0.141** / 83.7% | 36.8 ms / 0.149 | 33.9 / 29.5 tok/s |
| unsloth UD-IQ1_M (new) | 250 GB | 39.4 ms / 0.199 / 81.5% | 30.9 ms / 0.203 | **40.6** / 30.5 tok/s |
| unsloth UD-IQ1_S (new) | 233 GB | 30.6 ms / 0.257 / 78.7% | - | - |
| ISTA-DASLab GSQ-RCO IQ2_XXS (new 6-shard layout) | 138 GB + Engram | 39.7 ms / 0.315 / 76.5% | - | - |

- The picks: **UD-IQ2_XXS** for quality (KL 0.188 → 0.141 against the old files), **UD-IQ1_M** for speed (0.270 →
  0.199, 40 tok/s on swe-bench with the DSpark drafter on 32 GB + 96 GB).
- **A 32 GB GPU + 96 GB of RAM: UD-IQ1_M.** At this size it is the one that fits the hot experts in VRAM + RAM
  (65% of the 15,360 experts placed against 55% for UD-IQ2_XXS), so it reads the SSD about half as often. RTX 5090 +
  Radeon 8060S lane, the everyday settings + the DSpark drafter, 2026-11-01: 10 harder graded swe tasks 10/10 for both
  (quality 81.1 vs 78.8), decode 52.5 vs 39.2 tok/s, 32K prompt 1,020 vs 833 tok/s, the 8K / 32K needle found by both,
  a 7-turn tool session and Japanese text clean on both (these runs used UD-IQ1_M's experts with UD-IQ2_XXS's dense
  tensors; the whole UD-IQ1_M file measures the same KL, 0.199). A layer mix of the two (layers 0-9 UD-IQ2_XXS) measured the
  same KL and speed as UD-IQ1_M, so that mix is not published (our LDLQ re-quantization below is). With 64 GB of RAM both are SSD-bound and about equal;
  with the whole model in memory UD-IQ2_XXS (lower KL) is the better pick.
- `--uncensor` on UD-IQ1_M (the edit file built on UD-IQ2_XXS, reused): refusals 92% -> 0%, over-refusals 2% -> 0%,
  MMLU 90% -> 90%, math 19 -> 19 of 20, KL 0.018 against UD-IQ1_M ([UNCENSOR](../UNCENSOR.md)).
- **Our own LDLQ GGUFs (BETA, 2026-11-02):**
  [zephel01/DeepSeek-V4.1-Flash-1017-IQ2_XXS-32G96G-GGUF](https://huggingface.co/zephel01/DeepSeek-V4.1-Flash-1017-IQ2_XXS-32G96G-GGUF).
  All experts re-quantized from the original FP4 with LDLQ ([trench-gguf](https://github.com/zephel01/trench-gguf));
  everything else and the Engram shard are unsloth UD-IQ2_XXS's bytes. Same PC and settings as above (RTX 5090 +
  Radeon 8060S lane, RAM tier 60 GB, DSpark drafter):

  | | experts / files | KL (8 texts) | 10 hard tasks: solved / quality / tok/s | swe 3 tasks | `--uncensor`: refused / over-refused |
  | --- | ---: | ---: | :---: | ---: | :---: |
  | `132G` (speed; UD-IQ1_M's types, LDLQ rounding) | 132.2 / 275.8 GB | 0.194 | 10/10 / 77.6 / 58.0 | 67.5 tok/s | 92% -> 2% / 8% -> 4% |
  | `139G` (quality; layers 35-39 IQ3_XXS) | 139.4 / 283.0 GB | **0.182** | 10/10 / **81.4** / 47.8 | 57.9 tok/s | 92% -> 0% / 12% -> 4% |
  | unsloth UD-IQ1_M (reference) | 132.2 / 250 GB | 0.198 | 10/10 / 81.1 / 52.5 | 71.8 tok/s | 92% -> 0% |

  Both also found the 8K / 32K needle, passed the 7-turn tool session and wrote clean Japanese. Pick `132G` for
  UD-IQ1_M's speed with a slightly lower KL, `139G` for the best quality at this size (15-20% slower decode on
  32 GB + 96 GB). Pack them with `tools/iq_pack.py --compat-bf16 --gguf <folder>/<name>-00001-of-00006.gguf --out <folder>/pack`.
- **Compact JA256 (BETA, 2026-11-03):** [zephel01/DeepSeek-V4.1-Flash-1017-E256-IQ2_XXS-32G96G-GGUF](https://huggingface.co/zephel01/DeepSeek-V4.1-Flash-1017-E256-IQ2_XXS-32G96G-GGUF), `JA256/`.
  `132G` with 256 of its 384 experts per layer kept (sliced byte for byte, `expert_count` 256): the experts each layer
  routes to most on Japanese, Chinese, English, code, math and tool-call text, every domain weighted the same, picked on
  2/3 of the text and checked on the rest (kept routes: ja 94.8%, zh 93.6%, en 90.6%, code 83.6%, math 93.8%, tools
  93.5%). The Engram table is re-quantized to IQ4_NL from the FP8 table in unsloth's UD-Q4_K_XL (110.6 GB instead of
  Q5_K's 135.2). Same PC and settings as above:

  | | experts / files | KL (8 texts) | 10 hard tasks: solved / quality / tok/s | swe 3 tasks | 32K prompt |
  | --- | ---: | ---: | :---: | ---: | ---: |
  | `JA256` | 88.4 / 207.1 GB | 0.383 | 8/10 / 80.5 / 75.7 | **87.0 tok/s** | **1,833 tok/s** |
  | `132G` (above) | 132.2 / 275.8 GB | 0.194 | 10/10 / 77.6 / 58.0 | 67.5 tok/s | 865 tok/s |
  | ISTA GSQ-RCO Coder (192 of 384, code-only selection) | 66.0 / 182.7 GB | 0.582 | 9/10 / 77.5 / 87.1 | 97.0 tok/s | 1,509 tok/s |

  JA256 found the 8K / 32K needle, passed the 7-turn tool session (final report in Japanese) and wrote clean Japanese;
  the Coder answered all three Japanese prompts in Chinese (a code-only selection keeps 45% of the Japanese routes).
  Its experts nearly fit in VRAM + the RAM tier (0.1 SSD reads a token against ~1 for `132G`). The task it keeps
  failing (t046, 3 of 3; the Coder fails it too) shows the cost on hard code: for coding agents keep `132G` / `139G`.
  Pack it the same way (`--compat-bf16`). llama.cpp `ac8e1694d` runs it as is (`--n-cpu-moe 36` on 32 GB: 15-20 tok/s).
- UD-IQ1_S and ISTA run but are not recommended: past KL 0.25 the loss shows in the text (our line for a pick).
- swe-bench rows: the everyday settings + the DSpark drafter (`--dspark`, threshold 0.6), iGPU lane off, 8 tasks.
- **Keep the iGPU lane on** when the box has one (the default; `STRATA_GLM_IGPU=0` turns it off): it computes RAM-tier
  experts beside the CPU lane, which is what a verify window waits on. RTX 5090 (OCuLink Gen4 x4) + Radeon 8060S lane,
  UD-IQ2_XXS (new), everyday settings + the DSpark drafter, swe-bench 3 tasks (t010 / t021 / t030), 2026-11-01:
  lane off 37.9 / 37.6 tok/s, **lane on 50.5 / 46.6 tok/s (+25-33%)**.
- ISTA's new layout keeps the Engram table in shard 6 under another name; point a symlink named like shard 6 at
  `Engram-IQ4_NL.gguf` before packing.
- Download the measured files with `--revision 85f81fb970add013033f25e94006713ca2c0aaf2` (files made before 10-28 are
  the old quants). Two SSDs cut the SSD waits by ~20% ([SSD2](../SSD2.md)).

The tables below are the old files (before 2026-10-28).

**unsloth UD-IQ1_S against nazeshinjite Q2** (2026-10-20, RTX 5090 + 60 GB RAM tier, model SSD 3.4 GB/s):

| | nazeshinjite Q2 | unsloth UD-IQ1_S |
| --- | :---: | :---: |
| a token, disk tail skip (seq0 / seq1) | 32.3 / 32.4 ms | **21.9 / 22.0 ms** (45.6 tok/s) |
| disk waits a 1,023-token sequence | 3,747 / 3,796 | 2,293 / 2,331 |
| 8 held-out texts, exact routing: KL / top-1 agreement / ppl | 0.228 / 79.2% / 9.68 | 0.355 / 75.0% / 10.80 |
| the chat (a 62-token prompt, 419 tokens out, first answer after start) | - | 38.5 tok/s |

Its experts are 30% smaller, so fewer of them come from the SSD. The quality loss is clear (every one of the 8 texts,
KL up to 0.51), so it is the pick when speed matters more than accuracy.

**The four files on an AI PRO R9700 + Radeon 8060S lane** (2026-10-22, v1.3.46's build, 60 GB RAM tier, the same SSD;
8 held-out texts, a token in ms / KL against the unquantized model, the disk tail skip `STRATA_GLM_TAIL_SKIP=3
STRATA_GLM_TAIL_SKIP_DISK=1` on and off):

| | size | exact routing | with the tail skip |
| --- | ---: | :---: | :---: |
| unsloth UD-IQ2_XXS | 300 GB | **57.8 / 0.186** | **41.1 / 0.209** |
| nazeshinjite Q2 | 366 GB | - | 50.7 / 0.243 |
| unsloth UD-IQ1_M | 266 GB | 48.7 / 0.270 | 37.7 / 0.281 |
| unsloth UD-IQ1_S | 233 GB | 36.7 / 0.354 | 31.3 / 0.359 |

unsloth's UD-IQ2_XXS is the pick from v1.3.46: nazeshinjite Q2's speed with 66 GB less on the SSD and a clearly lower
KL (0.186 against 0.228). The AMD build now carries V4.1's RDNA expert kernels, the CPU lane's IQ1_S rows and the verify
windows (the n-gram drafts: a copy task 36 -> 28 ms a token with one draft, 25 with three); against v1.3.45's build
UD-IQ1_S went 43.9 -> 36.9 ms a token with the lane (52.0 -> 44.0 without), UD-IQ2_XXS 62.7 -> 60.8 (69.6 -> 66.6).

**ISTA-DASLab's GSQ-RCO GGUFs** (v1.3.53): [ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF)
IQ2_XXS (138 GB) and IQ1_M (121 GB) keep the Engram tables in a separate GGUF (`deepseek41.engram.file`, ~110 GB).
unsloth's 1017 shard with `per_layer_token_embd` holds the same IQ4_NL bytes, so `--engram` can point at it instead
of a second download. The prompt path decodes the IQ1_M experts to FP16 once each (8K prompt 281 -> 109 s). Same box
and texts as below (AI PRO R9700 + 8060S lane, 60 GB RAM tier, Lexar NM790 SSD, v1.3.53):

| | size (+ Engram) | KL, exact routing | swe-bench 8 tasks |
| --- | ---: | :---: | :---: |
| ISTA IQ2_XXS | 138 GB | **0.3137** | 30.7 / 30.9 tok/s |
| ISTA IQ2_XXS + tail skip (lossy) | | 0.3266 | 42.2 / 41.3 tok/s |
| ISTA IQ2_XXS + tail skip + DSpark drafter | | 0.3266 | **48.3 / 47.3 tok/s** |
| ISTA IQ1_M | 121 GB | 0.3845 | – |
| unsloth UD-IQ1_S (reference) | 233 GB | 0.3557 | 40.1 tok/s |

```sh
.venv/bin/python tools/iq_pack.py --gguf <ISTA>/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00004.gguf \
  --out <ISTA>/pack-iq2xxs --compat-bf16 --engram <unsloth>/UD-IQ1_S/DeepSeek-V4.1-Flash-1017-UD-IQ1_S-00005-of-00005.gguf
```

**`--model v41-gsq` / `--model v41-coder`** (v1.3.291): the setup now installs both ISTA-DASLab repositories at a
pinned commit (`5c1f0ffd` / `dbc771c5`, MIT), checks every file's SHA-256 and links the Engram GGUF in as shard 6, so the
pack builder reads it like any shard. The Coder (192 of 384 experts kept for code and agents) uses the same Engram
file: with both installed it is one file on the SSD. Images use unsloth's 1017 `mmproj-BF16.gguf`, as `v41` does.

```bash
./setup-deepseek.sh --model v41-gsq --download-model     # IQ2_XXS (249 GB: 138 + the 110.6 GB Engram table); --quant IQ1_M / IQ2_XS
./setup-deepseek.sh --model v41-coder --download-model   # Coder IQ2_XXS (183 GB: 72 + the same table)
```

Measured on the RTX 5090 box (60 GB RAM tier, NVMe, the setup's config, no drafter; a 3.6K-token prompt and 512 generated
tokens, the mean of runs 2-3 after a warm-up; review = 100 ProcessBench / BIG-Bench Mistake items, thinking off; MMLU-500
and Japanese QA from the light benchmark):

| | size (+ Engram) | decode | 3.6K prompt | review | MMLU-500 | Japanese QA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| our 1017 132G (`--model v41`) | 132 GB | 54.4 tok/s | 342 tok/s | **87%** | **86.0%** | 10/10 |
| ISTA GSQ-RCO IQ2_XXS (`v41-gsq`) | 138 GB | **61.1** | 379 | 84% | 84.4% | 10/10 |
| ISTA GSQ-RCO Coder (`v41-coder`) | 72 GB | 72.0 | 1,047 | 80% | 77.4% | 3/10 |
| AtomicChat 1214 GSQ-RCO IQ1_M (`v41-1214-gsq`, its drafter on) | 121 GB | 67.6 | 501 | 83% | 84.6% | 10/10 |

`v41-gsq` is the 1017 pick for speed: ~12% faster to decode than our 132G for a few points of review and MMLU (MMLU
p 0.17 - within noise). The Coder keeps code (30/30) and math (49/50) but answers Japanese in kanji runs and loops:
for English code and agent work only.

**The DSpark drafter** (v1.3.53, opt-in): Lucebox's DeepSeek-V4.1-Flash-1017-DSpark-draft-Q2K-Q4K.gguf
(`deepseek41-dflash-draft`, 4.9 GB; its Hugging Face repository is no longer there, so the setup does not install it -
v1.3.100 - and a copy you already have is set by hand) proposes up to five tokens; the model verifies them, so it does not change what is
sampled. `STRATA_DS4_DSPARK=<file> STRATA_DS4_DSPARK_CHAIN=0.6` in the config's `env`. swe-bench 8 tasks on UD-IQ1_S:
40.4 -> 46.7 tok/s (+16%, 4 runs, Lexar NM790); on the old ~3.4 GB/s SSD it measured no gain, since a verify window's
columns wait on the disk. With an iGPU, leave its lane on: the windows are CPU-lane bound and the lane takes part of that work (+25-33% above). Its 1.67 GB of VRAM (dense 0.46 GB, 48 / 40 / 24 expert slots a stage) come out of the expert pool.

**Uncensoring**: the run-time `--uncensor` (an `--abl-build` file or mrfakename's edit via `tools/abl_export.py`) and
the `--abl` overlay are described and measured in [UNCENSOR.md](../UNCENSOR.md).

The `deepseek41` GGUFs from kyuz0 / antirez named "v4.1" without `1017` are the September checkpoint
(`general.source.revision` `df42c109`); check the revision before trusting a repo name. Lucebox's ROCMFP files use
their own expert types (107 / 104), which Abyss does not read; their dense tensors and Engram tables do (a hybrid,
below).

```sh
.venv/bin/python tools/iq_pack.py --gguf <DeepSeek-V4.1-Flash-1017-Q2.gguf> --out <dir>/pack --compat-bf16
# unsloth: shard 1, the pack in the shards' folder
.venv/bin/python tools/iq_pack.py --gguf UD-IQ1_S/DeepSeek-V4.1-Flash-1017-UD-IQ1_S-00001-of-00005.gguf --out UD-IQ1_S/pack --compat-bf16
```

The pack keeps only an index, ~2.5 GB of converted small tensors and the Engram table offsets; the experts and the
Engram rows are read from the GGUF. Copy the 1017 chat template (`tokenizer/chat_template.jinja` from a GGUF that has
one, e.g. mrfakename's) into the pack if the GGUF carries none - the ds4-layout files do not. Keep the GGUF on a fast
local NVMe: the experts that do not fit and every Engram row come from it.

## Running it

`./setup-deepseek.sh --model v41 --download-model` installs zephel01's LDLQ GGUF for a 32 GB GPU + 96 GB RAM (132G;
`--quant 139G` for the quality build) with the engine, the pack and a config holding the everyday settings. For any
other V4.1 GGUF, build the engine (the manual's
[Build](../MANUAL.md#build)), make the pack as above and write the config next to the others (`abyss-<name>.json`):

```json
{
 "exe": "<Abyss>/build/abyss",
 "args": ["--glm-pack", "<dir>/pack", "--max-context", "65536", "--prefill", "auto"],
 "cwd": "<Abyss>",
 "tokenizer": "<dir>/pack/tokenizer",
 "model_name": "deepseek-v4.1-flash-1017-q2",
 "gpu": [0],
 "sampling": {"temperature": 1.0, "top_p": 0.95},
 "port": 8082,
 "log": "<Abyss>/abyss-dsv41-q2.log",
 "env": {"STRATA_GLM_RAM_GB": "60", "STRATA_GLM_DISK_READERS": "8", "STRATA_GLM_USAGE": "0",
         "STRATA_GLM_TAIL_SKIP": "3", "STRATA_GLM_TAIL_SKIP_DISK": "1"}
}
```

Then start the server in a memory-capped scope. 153 GB of experts on a 94 GB box keep the page cache full, and without
a cap systemd-oomd may kill the session that started the server:

```sh
systemd-run --user --scope -p MemoryMax=88G .venv/bin/python serve/server.py --engine strata \
  --config abyss-dsv41-q2.json --port 8082
```

Drop the two `TAIL_SKIP` entries for the exact routing (17.7 tok/s instead of ~28, below). Do not add
`ManagedOOMPreference=omit` to the scope: oomd then kills other programs instead.

### A lighter dense pack (Q5_K)

Every token reads all 8.14 GB of the dense weights, and 4.65 GiB of that is three Q8_0 tensors a layer: `attn_q_b`,
`attn_output_a` and `attn_output_b`. As for DeepSeek V4 ([the manual](../MANUAL.md#a-lighter-dense-pack-the-attention-projections-at-q6_k-or-q5_k)),
`tools/requant_dense.py` re-quantizes just those to Q5_K (3.01 GiB) and copies every other byte; from v1.3.36 it keeps
the GGUF's 16 KB alignment (before, the V4.1 output came out shifted and `iq_pack.py` refused it). The new GGUF is
another 366 GB (~25 minutes); the pack takes its expert statistics and tokenizer from the original one:

```sh
M=<models dir>
LIBGGML=~/llm/apps/llama.cpp/build-cuda/bin/libggml-base.so \
  .venv/bin/python -I tools/requant_dense.py $M/nazeshinjite/DeepSeek-V4.1-Flash-1017-Q2.gguf \
  $M/nazeshinjite-attn-q5k q5_k 'blk\.\d+\.attn_q_b\.weight' 'blk\.\d+\.attn_output_[ab]\.weight'
.venv/bin/python tools/iq_pack.py --gguf $M/nazeshinjite-attn-q5k/DeepSeek-V4.1-Flash-1017-Q2.gguf \
  --out $M/nazeshinjite-attn-q5k/pack --compat-bf16
cp -r $M/nazeshinjite/pack/{expert_prior.txt,expert_counts.txt,tokenizer} $M/nazeshinjite-attn-q5k/pack/
```

Then point the config's `--glm-pack` and `tokenizer` at `nazeshinjite-attn-q5k/pack`. On the 8 held-out sequences
(the speed config above, v1.3.36): KL 0.2416 -> 0.2508, top-1 78.96 -> 78.48%, ppl 9.78 -> 9.88, and 10-15% faster
a sequence where the SSD had no slow spell (seq 0 / 1 / 2 / 4 / 5: 36.6 / 36.7 / 29.3 / 29.5 / 29.0 ->
31.4 / 31.2 / 26.6 / 26.2 / 26.1 ms a token); the dense weights drop to 6.50 GB and the VRAM tier gains 177 expert
slots (2,321 -> 2,498). It stays optional until a swe-bench run shows the answers hold up.

### Overlays: changed dense tensors without another copy of the model (v1.3.52)

`tools/dense_overlay.py` writes only the changed tensors into a small first shard and links the model's own shards
behind it; `iq_pack.py --first-wins` then takes the changed copies (the engine looks tensors up in shard order too).

**UD-IQ2_XXS with Q5_K dense** (2026-11-01, lossy, opt-in, recommended on a 32 GB card): the layers' Q8_0 / Q6_K
projections (attention, shared experts, `engram_kv`; 283 tensors, 6.26 -> 4.36 GB) re-quantized to Q5_K - a 4.4 GB
overlay; the VRAM tier gets the 1.9 GB. RTX 5090 + Radeon 8060S lane, the everyday settings + DSpark, swe-bench 3 tasks
alternated 4 times: 47.5 -> 50.5 tok/s (+6%; a token -6 / -9 / -18% on the three tasks), 8 held-out texts with exact
routing: KL 0.1420 -> 0.1456, ppl 8.79 -> 8.87, same top 83.8 -> 83.7%.

On a **16 GB card at long context** it helps much more ([#48](https://github.com/zephel01/Abyss/issues/48), RX 9070 16 GB +
64 GB, two NVMe drives, `--max-context 507904`, tail skip 4/1, 2026-11-16): the dense Q8_0 left the expert pool 10 slots a
layer and no prestage; the overlay gives 15 slots and 5,376-token prompt chunks. Decode 15.4 -> 17.4 tok/s (+13%),
prompts 2K / 8K 108 / 142 -> 180 / 334 tok/s, a 469,446-token prompt 1,720 s -> 629 s (273 -> 746 tok/s) with the same
three facts recalled; KL against the stock file 0.0047 -> 0.0153 (511 tokens). An `--uncensor` file made on the Q8_0
pack works on the overlay as is.

```sh
U=<models dir>/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/UD-IQ2_XXS
O=<models dir>/ud-iq2xxs-q5k
.venv/bin/python -I tools/dense_overlay.py $U/DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS-00001-of-00006.gguf $O \
  --type=q5_k --from=q8_0,q6_k \
  'blk\.\d+\.(attn_q_a|attn_q_b|attn_kv|attn_output_a|attn_output_b|ffn_(gate|up|down)_shexp|engram_kv)\.weight'
.venv/bin/python tools/iq_pack.py \
  --gguf $O/overlay-00001-of-00007.gguf --out $O/pack --compat-bf16 --first-wins
cp $U/pack/expert_*.txt $O/pack/
```

Then point the config's `--glm-pack` and `tokenizer` at `$O/pack` (`LIBGGML` as for `requant_dense.py`).

Two uses on unsloth's UD-IQ1_S (AI PRO R9700 + 8060S lane, 94 GB RAM, the 8 held-out sequences and the swe-bench
subset of 8 tasks):

- **Q5_K dense** (lossy, opt-in): the layers' Q6_K projections (attention, shared experts, `engram_kv`; 218 tensors,
  3.85 -> 3.22 GB) re-quantized to Q5_K - a 3.2 GB overlay. GPU time a token -1.4 ms (~6%), dense VRAM 6.08 -> 5.50 GB,
  swe-bench 40.1 -> 43.0 tok/s (two runs each, alternated); KL 0.3557 -> 0.3652, ppl 10.79 -> 10.93. Q5_K on
  `output.weight` as well is no faster and costs more (KL 0.3686).
- **A published abliteration edit** (`--abl`): see [UNCENSOR.md](../UNCENSOR.md#older-ways).

```sh
U=<models dir>/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/UD-IQ1_S
O=<models dir>/ud-iq1s-q5k
.venv/bin/python -I tools/dense_overlay.py $U/DeepSeek-V4.1-Flash-1017-UD-IQ1_S-00001-of-00005.gguf $O \
  'blk\.\d+\.(attn_q_a|attn_q_b|attn_kv|attn_output_a|attn_output_b|ffn_(gate|up|down)_shexp|engram_kv)\.weight'
.venv/bin/python tools/iq_pack.py --gguf $O/overlay-00001-of-00006.gguf --out $O/pack --compat-bf16 --first-wins
cp $U/pack/expert_*.txt $O/pack/
```

Then point the config's `--glm-pack` and `tokenizer` at `$O/pack`. `LIBGGML` as for `requant_dense.py`.

## Quality and speed (measured in v1.3.31 on an RTX 5090 + Radeon 8060S lane + 94 GB RAM + NVMe at 3.4 GB/s; the R9700 numbers are in the README and docs/BENCH)

Quality is measured against the unquantized 1017's top-256 log-probs on Lucebox's 8 held-out sequences
(8 x 1,023 positions, `eval/` of [Lucebox/DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF](https://huggingface.co/Lucebox/DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF)):

| | decode | KL | top-1 agreement | ppl |
| --- | --- | --- | --- | --- |
| nazeshinjite Q2 + disk tail skip (the config above, v1.3.31) | 35.9 ms/token (27.9 tok/s); 29-37 ms on 7 of the 8 | 0.241 | 78.9% | 9.75 |
| nazeshinjite Q2, exact routing (v1.3.29) | 56.6 ms/token (17.7 tok/s) | 0.229 | 79.2% | 9.69 |
| hybrid: Lucebox Q8_0 dense + 8-bit Engram, mrfakename Q2_K/Q3_K experts | 118 ms/token (8.5 tok/s) | 0.168 | 83.4% | 9.25 |
| (Lucebox ROCMFP2S-IM1017, their numbers) | - | 0.253 | 78.7% | 9.78 |

swe-bench with the config above (v1.3.31, the first 35 of 60 tasks x 5): of those 35 tasks it resolved 34 (quality 84.9;
DeepSeek V4 Flash 35 and 85.0) at **51.6 tok/s** end to end, 38-59 a task (V4 Flash on the same 35 tasks: 107.2).
The engine averaged 19.1 ms a token over those 175 answers: 15.3 ms where it read under 0.5 experts a token from the
SSD, 28.2 ms past 1.5. The run stops at task 35, where a 15K-token reasoning hit the 16K bug fixed in v1.3.32; the
later tasks were not run with this config. On the 16 long tasks of the L7 set it resolved 14 at 28.9 tok/s.

The nazeshinjite file is no longer here. unsloth's UD-IQ2_XXS on an RTX 5090 + 123 GB RAM (RAM tier 98 GB, no iGPU
lane, v1.3.225, an 8K prompt + 512 tokens, median of 3): exact routing 39.8 tok/s, the disk tail skip above 50.5 tok/s.

On the same GGUF Abyss matches llama.cpp's V4.1 pull request (teacher KL 0.639 against 0.636). The prompt path
(batched MoE; in v1.3.31 the attention ran a token at a time, batched since v1.3.60) agrees with the token path at KL 0.013; a chat's next turn reuses the
previous state (1,132-token turn: 44 s -> 4.7 s of prompt, identical text). Prompts are slow: on the hybrid pack a
1K-token prompt took ~27 s with 8 SSD readers, most of it reading the experts the prompt touches.

Two things make single numbers noisy here: this NVMe has slow spells (one run in eight at 2x the read waits, and it
reads slower once warm), and before v1.3.31 the iGPU lane stalled for 15-24 s now and then. Compare runs by their
disk waits (`STRATA_GLM_TIMING=1`, the `tiers` line), not by one mean.

The hybrid shard set is shard 1 = the dense and Engram tensors fetched from Lucebox's GGUF by HTTP range, shards
2..11 = symlinks to mrfakename's shards, packed with `iq_pack.py --first-wins`.

## Options for this model

| variable | effect |
| --- | --- |
| `STRATA_GLM_TAIL_SKIP=3 STRATA_GLM_TAIL_SKIP_DISK=1` | leave out a route's 4th-6th experts when they are only on disk: 56.6 -> 34.2 ms/token, KL 0.229 -> 0.240, top-1 79.2 -> 78.9% (lossy, off by default; `=4` keeps ranks 1-4: 43.9 ms, KL 0.235) |
| `STRATA_GLM_RAM_GB=60` | the RAM tier; on a 94 GB box keep ~25 GB for the page cache (the SSD experts and the Engram rows go through it) |
| `STRATA_GLM_DISK_READERS=8` | eight SSD readers for a prompt's experts (hybrid pack, 1K-token prompt: 33 -> 27 s) |
| `STRATA_GLM_USAGE=0` | no usage file: a short session's counts froze the tiers (137 -> 169 ms/token) |
| `STRATA_GLM_RAM_THP` | on (v1.3.31): the RAM tier in transparent huge pages; with 4 KB pages the APU driver re-validated them for 15-24 s at a time |
| `STRATA_GLM_STREAM_FETCH` | on (v1.3.31): a disk-landed expert goes to VRAM chunk by chunk while the SSD still reads it (seq 0: 43.6 -> 39.5 ms/token, same logits) |
| `STRATA_DS41_ENGRAM_CACHE_MB` / `_THREADS` | the Engram raw-row cache (default 256 MB) and read threads (default 15 + caller) |
| `STRATA_GLM_DISK_LANE=1` | a disk read is computed by the CPU / iGPU lane from its RAM landing instead of being pulled into VRAM (-5% on the Q2_K/Q3_K experts; none on the Q2) |
| `STRATA_DS41_ENGRAM_ASYNC` | on (v1.3.36): a token's 48 Engram rows are read by a background thread while layer 0 runs; layers 1 and 14 wait for them on the GPU and copy them host-mapped (-0.5 ms a token, same logits) |
| `STRATA_DS41_ENGRAM_PREFETCH` | 8 (v1.3.36): threads reading a prompt chunk's table 0 then table 1 rows into the row cache right after its hash (1K-token prompt: Engram 1.7-1.9 -> 0.6 s, row-cache hits 8 -> 79%, the prompt -6-7%); `0` off |
| `STRATA_GLM_IGPU_EARLY` | on (v1.3.36): the iGPU lane starts before a route's SSD reads instead of after them (-2%, same logits) |
| `STRATA_GLM_ROUTE_AFFINITY_RAM=0.08` | (v1.3.37, lossy, off by default) a resident expert's routing score +0.08, so a near-tie avoids an SSD-only expert: with the tail skip, SSD reads -22% and -8-12% a token on the sequences without iGPU stalls, KL 0.2406 -> 0.2438, ppl 9.76 -> 9.81 (8 sequences); `0.16`: -12-20% at KL 0.2501, ppl 9.89 - about the Q5_K pack's trade |

Measured and left off: `STRATA_GLM_AHEAD` (the predicted reads were 22% useful and crowded the SSD; v1.3.36 lets a
demand read wait on an in-flight lookahead read inside the streamed fetch, `STRATA_GLM_AHEAD_MERGE`, which saves 2%,
but with a 3.4 GB/s SSD 37.4 ms a token still loses to 34.9 without lookahead; re-measured 2026-11-01 on the Lexar NM790 (~6 GB/s) with the iGPU lane and DSpark, swe-bench 3 tasks: off 47.9 / 49.3 tok/s, `AHEAD=1` 40.0 / 42.1, `AHEAD=1 AHEAD_TOP=4` 42.6 / 46.0, `AHEAD=2 AHEAD_TOP=4` 39.5 / 40.2 - fewer disk reads a token, but longer waits: still off),
`STRATA_GLM_SEED_PRIOR=1` and `STRATA_GLM_DEMOTE_TIES=1` (46.8 -> 48.5 / 46.1 ms with more RAM re-reads),
`STRATA_GLM_DISK_ADAPT=1`, `STRATA_GLM_DEFER=1` (-4% at KL 0.15 -> 0.28 on one sequence).

## Not yet for V4.1

MTP drafts from the model's own layers (the 1017 FP8 release has three MTP layers; no GGUF carries them - the DSpark
drafter above, v1.3.53, is the opt-in alternative), conversation slots on disk and a layer split. (The
one-command setup is there from v1.3.100: `./setup-deepseek.sh --model v41`, above.) Images: from v1.3.277 setup offers them for every V4.1 key (unsloth's mmproj of the checkpoint, `strata-vision` on the GPU in memory the engine lends it; [SETTINGS](../SETTINGS.md#images-on-deepseek-v41)); several pictures in one request are untried. The prompt's attention has been batched since v1.3.60 (it ran a token at a time, ~5 ms each,
before).
