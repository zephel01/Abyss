# Changelog

Every release is on GitHub (Releases) with these notes; every published change moves the last number. Update: the
dashboard's About > Update (from v1.0.18), or `git pull`, then `./setup.sh` (Windows: `START-MAYA.bat`) - it recompiles
only what changed and starts; the model is not downloaded again.

Abyss numbers its own releases from v1.1.0 (zephel01/Abyss). v1.0.31 and older below are Project Maya's, which Abyss
was copied from; DeepSeek V4 support (the `deepseek4` port) came on top of v1.0.31.

## v1.3.337 - 2027-01-02

**Two models by genomechan: `--model v41-1214-e312` and `--model agnes31-flash-abl`; Agnes-3.1-Pro is faster.**

- **DeepSeek V4.1 Flash 1214 Uncensored E312** ([IQ2_XXS](https://huggingface.co/genomechan/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-IQ2_XXS-E312-DGX-Spark-GGUF), MIT): AtomicChat's Uncensored file with 312 of the 384 experts a layer, 113.6 GB plus the 110.6 GB Engram table (`v41-1214-ista-gsq`'s own file, linked
  when it is there). RTX 5090 + 192 GB RAM: 61-84 tok/s, with `--dspark` 75-120.
- **Agnes-3.1-Flash abliterated GSQ-RCO** ([Q4_K_XL / Q3_K_XL / IQ2_S](https://huggingface.co/genomechan/Agnes-3.1-Flash-abliterated-GSQ-RCO-GGUF), Apache-2.0) for a 32 / 24 / 16 GB GPU, with MTP drafts, pictures and tools. RTX 5090: Japanese 242-274, code 395, rewriting a file 509 tok/s at Q4_K_XL; a 36K prompt 14,684 tok/s.
  IQ2_S is clearly weaker (5 of 10 small Python tasks; the other two solved all 10). For these files the engine reads 24 more pairs of gate / up types in a layer, each checked against a double-precision reference.
- **Shared layers are now in a release, and on by default on AMD too** (`STRATA_GLM_SHARE_LAYERS`): identical layers of Agnes-3.1-Pro are kept once. Our Q4_K_M: RTX 5090 123 -> 137 tok/s on average, R9700 60.1 -> 64.4, experts in RAM 56.7 -> 46.0 GB, the same answers. The 67G file is as before (its repeated layers were quantized differently).
- **The drafter of Agnes-3.1-Pro is on by default on AMD** (`--no-dflash`: off). PRs #108-#111 are merged; thank you.

## v1.3.336 - 2027-01-02

**Agnes-3.1-Pro: `--model agnes31-pro`.**

- **Agnes-3.1-Pro (Agnes-AI, Qwen Community License 1.0; text, images, tools)** has Qwen3.8-Flash-Next's architecture with 56 layers. Setup picks the file by the PC's size: [Me-Daniel's 67G](https://huggingface.co/Me-Daniel/Agnes-3.1-Pro-GGUF) (96.7 GB with the table; a 24 GB GPU + 64 GB RAM, speed) or
  [our own Q4_K_M](https://huggingface.co/zephel01/Agnes-3.1-Pro-GGUF) (114.3 GB; a 32 GB GPU + 96 GB RAM, closer to the original). KL to the Q8_0: 0.090 / 0.043.
- **Its DFlash 2 drafter** ([Dyluhn's](https://huggingface.co/Dyluhn/Agnes-3.1-Pro-DFlash2), Apache-2.0) is set up by default on one NVIDIA GPU (`--no-dflash`: off). RTX 5090, 67G: code 111 -> 183 tok/s, chat 112 -> 144, Japanese 114-119 -> 127-131; rewriting a file is a little slower (167 -> 155). Our Q4_K_M with it: 134 / 112 / 108-109.
- Held to a 24 GB GPU and a 64 GB PC's RAM, 67G writes 104-137 tok/s. Prompts of 36K: 10,308 (67G) and 9,666 tok/s (Q4_K_M) at 32 GB. Not run on an AMD GPU.

## v1.3.335 - 2027-01-01

**AMD: long prompts could be read wrongly since v1.3.329 - please update.**

- **Qwen4-35B-A3B and MiniCPM-o 5.5 on an AMD GPU gave another answer to the same long prompt at each start** (seen with about 6,500 tokens; v1.3.329 to v1.3.334, normal settings too). When a prompt longer than any before came, the attention's scratch was cleared without waiting, and the late clear could wipe values already written: part of the input was lost, not a rounding difference. Other MoE models with the same prompt attention can be affected too (not checked).
  Checked on an R9700: Qwen4-35B-A3B UD-Q4_K_XL now answers the same in 4 of 4 starts (before: 4 different answers); reading 5,264-5,287 tok/s against 5,261-5,454 before, writing 141 tok/s.
- MiniCPM-o 5.5 can still word a long answer differently from start to start with the normal settings: most likely the expert usage it learns from each answer changes the order of sums. `STRATA_DETERMINISTIC=1` or `STRATA_GLM_PREFILL_WINDOW=0` gives the same answer every time (3 of 3 starts each).
- Every clear on AMD now waits, and so do those on NVIDIA that run while the model is in use (GLM's growing KV cache among them). No wrong answer was seen on NVIDIA; Qwen4-35B-A3B and Qwen3.8-27B answer as before.
- `STRATA_DETERMINISTIC=1` also stops three choices that still followed measured times: on AMD the kernels for a prompt's experts (`STRATA_HIP_EXPERTS=auto`) and for the dense FFN, and the length of the repeats' drafts. On the R9700 a short MiniCPM-o prompt reads slower with it (291 -> 224 tok/s) and one answer changed; the normal settings are not affected.

## v1.3.334 - 2027-01-01

**Agnes-3.1-Flash: `--model agnes31-flash`.**

- **Agnes-3.1-Flash (Agnes-AI, Apache-2.0; text, images, tools)** has Qwen4-35B-A3B's architecture with 48 layers. Setup takes [Numaro's GGUFs](https://huggingface.co/Numaro/Agnes-3.1-Flash-NumaroQ-GGUF): Q4_K_M (default, a 32 GB GPU), IQ3_S (24 GB) or IQ2_XXS (16 GB), with the
  file's own MTP block as the drafter and its own image encoder. RTX 5090: Q4_K_M writes 250-278 tok/s in Japanese and 450 in code and reads 14,458-15,112 tok/s; IQ3_S held to 24 GB 246-488, IQ2_XXS held to 16 GB 280-523.
- [Our own Q4_K_M](https://huggingface.co/zephel01/Agnes-3.1-Flash-GGUF) (`--quant Q4_K_M-zephel01`, 38.9 GB with the table, a mostly Japanese imatrix) is about equal to Numaro's: KL 0.029, 266-625 tok/s.
- KL to the Q8_0: 0.031 / 0.071 / 0.335. IQ2_XXS is clearly weaker, Japanese most. Not run on an AMD GPU.

## v1.3.333 - 2027-01-01

**Tool calls for Xing4.1-Flash and Xing4.1-Preview.**

- **Xing4.1 writes a call's arguments as `<param_key>` / `<param_value>`**, where the server read only GLM's `<arg_key>` / `<arg_value>`: the call arrived with its name and an empty `{}`. Both spellings are read now, whole and streamed, and a required or
  named tool opens in Xing's form. Checked with both sizes of Xing4.1-Flash and with Xing4.1-Preview on an RTX 5090: two calls in a turn, results handed back, arrays and numbers, streaming, `tool_choice`. Only `serve/` changed; the GGUFs stay as they are.

## v1.3.332 - 2027-01-01

**Xing4.1-Flash runs, with our own GGUFs in two sizes.**

- **Xing4.1-Flash (XingChen-AGI, 285B with 17B active, Apache-2.0; beta, NVIDIA, one GPU, text only)**: `./setup-deepseek.sh --model xing41-flash`. 12 of its 45 layers choose which positions to attend and the other 33 reuse that choice (IndexShare);
  the engine now does this on all of its paths. Checked on the full model against an independent implementation: 200 tokens, loss 4.0923 against 4.0921.
- **Two GGUFs of our own** ([zephel01/Xing4.1-Flash-GGUF](https://huggingface.co/zephel01/Xing4.1-Flash-GGUF)); setup picks one by the PC's RAM. RTX 5090 + 192 GB RAM:
  `32G96G` (91.4 GB, speed) writes 34-41 tok/s, `32G128G` (116.8 GB, quality) 23-28 tok/s and stays closer to the Q8_0 (KL 0.255 against 0.695). PCs with exactly 96 or 128 GB of RAM were not measured.
- Not yet: tool calls, pictures, AMD. The MTP layer's drafts work (`STRATA_DS32_MTP=1`) but did not make it faster here (34-39 tok/s), so they stay off.
- **Qwen4-type GGUFs whose tensors are all written with 4 dimensions load** (kataguru's Agnes 3.1 Flash QuantWise, for one): the pack tool and the n-gram table's check refused them.

## v1.3.331 - 2027-01-01

**DeepSeek V4.1 pictures in Abyss's own encoder, and wider tests. Thanks to nickles-lee for PRs #91 and #98 to #107.**

- **DeepSeek V4.1: a native image encoder** in `abyss-vision` (`"prep": "dsv41"`, CUDA and HIP; #91). Its weights stay in RAM and a picture borrows about 476 MiB of GPU memory.
  It is set up by hand (docs/SETTINGS.md). On AMD it starts with a request's first new picture and stops after its pictures. On NVIDIA the engine lends the memory, as for the other encoders.
- **An image encoder that breaks off or never answers is ended and reaped**, and the next picture starts it again (#101, #103).
- **Linux: a thread gets all of its allowed CPUs back after pinning, also on machines with more than 64** (only the first 64 were kept), and a failed restore can be tried again (#105).
- **Tests that need no GPU** for the memory, storage and expert-source rules, the CPU quantization kernels, the screens and the web page now run in the CI (#98, #99, #100, #102, #104).
- **The check tools end a silent engine** (`--silence`, `--timeout`); `bench_ref.py` refuses a failed run or a dump with NaN and never leaves half a reference; one llama.cpp commit in every place is checked, and an oracle test build that cannot be made is an error (from the ideas in #106 and #107).
- Checked on a Radeon AI PRO R9700 and an RTX 5090. Known, not new: on the R9700, Qwen4-35B-A3B UD-Q4_K_XL can answer differently from one start to the next at temperature 0, even with `STRATA_DETERMINISTIC=1` (v1.3.330 does it too; cause not found yet).

## v1.3.330 - 2026-12-31

**AMD: long prompts of six more model families are read 1.2 to 16 times faster, and NemoChonk-Nano runs.**

- **AMD: a prompt's attention runs on the GPU's matrix instructions** for Gemma 4, Inkling 2 Mini, Muse-Glimmer, Cascade 3, NemoChonk and the dense qwen35 models. Radeon AI PRO R9700: Gemma 4 26B-A4B 30K tokens 103.5 -> 6.4 s,
  Inkling 2 Mini 37K 43.9 -> 17.2 s, Cascade 3 39K 21.5 -> 7.7 s, Muse-Glimmer 32K 53.5 -> 26.4 s, SenseNova-Loop-9B 31K 18.5 -> 15.9 s, Qwen3.8-27B 31K 33.2 -> 28.0 s. `STRATA_AMD_PATTN=0`: the kernels before. NVIDIA is unchanged.
- **AMD: NemoChonk-Nano no longer crashes at its first longer prompt** (the expert kernels' start-up check read past an expert's weights). R9700, Q6_K-MXFP4: 43 tok/s, 31K tokens read in 11 s.
  With experts in RAM its greedy answers can differ run to run (the CPU lane follows timing, as before); `STRATA_NC_CPU_LANE=0` kept them the same in 6 of 6 runs, at 43 -> 37 tok/s.
- **AMD: greedy answers of the qwen35 and Muse-Glimmer models no longer change with drafts**: `STRATA_Q35_VERIFY_EXACT` is now on there too
  (MiniCPM-o 5.5 Q4_K_M on an R9700: 2 of 8 answers had parted, now none; 150.4 -> 150.3 tok/s).
- **AMD: the dense FFN's prompt products use FP16 where that is no slower than the 8-bit ones** (Muse-Glimmer Q4_K_XL against llama.cpp: KL 0.0029 -> 0.0003).
- **AMD: Gemma 4 26B-A4B writes about 4% faster** (R9700: 91 -> 95 tok/s, the same answers).

## v1.3.329 - 2026-12-31

**MiniCPM-o 5.5 reads long prompts up to 2.7 times faster on AMD; on NVIDIA, Qwen3.5-MoE answers no longer change with drafts.**

- **Qwen4-35B-A3B writes about 1% faster** on an RTX 5090 (UD-Q4_K_XL, DFlash 2, six prompts: 527 -> 534 tok/s, the same answers): the attention indexer's key pooling adds its double-precision squares once a block instead of
  once in each of its 128 threads (11.7 -> 6.1 us a launch, the same bits).
- **Qwen3.5-MoE models (Ornith-1.5, Qwen3.5 / 3.6, MiniCPM-o 5.5): greedy answers with drafts now equal the ones without** on NVIDIA. The verify window's dense GEMVs summed in another order than the token path (Ornith-1.5-35B-A3B Q4_K_M: 5 of 8
  answers parted, MiniCPM-o 5.5 Q4_K_M: 4 of 8), and so did its attention in a window across a change of the chunk size. `STRATA_Q35_VERIFY_EXACT`, until now for the dense models only, covers them. The speed is unchanged (Ornith-1.5-35B-A3B Q4_K_M on an RTX 5090: 373 -> 376 tok/s).
- **AMD: long prompts of MiniCPM-o 5.5 are read up to 2.7 times faster** (Radeon AI PRO R9700, Q4_K_M: 31K tokens 21.4 -> 7.8 s, 5K 1.3 -> 0.9 s). The prompt's attention for models with fewer than 16
  query heads a KV head now runs on the GPU's matrix instructions by default; `STRATA_Q35_PATTN=1` brings back the FP32 kernel. NVIDIA is unchanged.
  On AMD the greedy answers of Qwen4 and other models of this family can change too (Qwen4-35B-A3B: 5 of 6 prompts); `STRATA_Q35_PATTN=0` brings the earlier ones back.

## v1.3.328 - 2026-12-31

**Qwen4-35B-A3B writes about 6% faster on an RTX 5090.**
- **Qwen4-35B-A3B writes about 6% faster** on an RTX 5090 (UD-Q4_K_XL, DFlash 2, six prompts: 502 -> 531 tok/s, the same greedy answers). The output head's 2-bit shortlist takes 131 instead of 248 us (the weights unpacked once
  for all columns, the activations read together; the same bits), and the model's own head now uses it too (`STRATA_Q4X_HEAD2`, `0`: the full head as before). NVIDIA only.
- `tools/mtp_greedy_check.py` and `tools/spec_exact_check.py` no longer call two failed, cut-off or cancelled answers "same": such a run is INVALID and the exit code is 1 (#97, by @nickles-lee).
- README's PC table lists each model card's quality number and a DeepSeek V4.1 Flash 1214 pick for 16 GB VRAM + 96 GB RAM; docs/MODELS explains how to read the numbers (#96, by @nickles-lee).

## v1.3.327 - 2026-12-31

**MiniCPM-o 5.5 by OpenBMB: text and tools.**
- **MiniCPM-o 5.5** by OpenBMB (`--model minicpmo55`, Apache-2.0, 35B-A3B): Q4_K_M (21.2 GB), `--quant mix_q3gud_im` (15.5 GB) or Q8_0 (36.9 GB). Text and tools only: no pictures, sound or speech yet. RTX 5090: Q4_K_M 316-318 tok/s
  for text and code, mix_q3gud_im 323-330 (the same answers with 10 GB of VRAM for the experts), Q8_0 246-264 with a part of it in RAM. Not run on AMD yet.
- The engine's code is the same as v1.3.326's.
- Its thinking is off unless a request asks for it, as its maker set it; the server reads the answer accordingly. The mix_q3gud_im file carries an older chat template that always thinks, so setup puts the current one in the pack.

## v1.3.326 - 2026-12-31

**Qwen4-35B-A3B: setup installs unsloth's newer, more exact file, and Radeon cards get back the speed Hy4.1's support took. DeepSeek V4.1 Flash 1214 by ISTA gets a smaller file.**
- AMD: Qwen4-35B-A3B with MTP on an AI PRO R9700, six prompts: 146.7 -> 150.5 tok/s, the same text. The Q1_0 case for Hy4.1 had made the experts' kernel heavier for every model. NVIDIA: the same answers and speed (RTX 5090).
- Qwen4-35B-A3B (`--model qwen4-35b`): setup now installs unsloth's Dynamic v3.5 UD-Q4_K_XL of 2026-12-28 (25.1 GB), closer to the 8-bit file than the one before (KL 0.044 -> 0.040, four texts). RTX 5090: the same speed without
  drafts and in reading prompts; with the DFlash 2 drafter 526 -> 502 tok/s over six answers (geometric mean), as the answers differ: an edit 983 -> 817, code 642 -> 669. A file from before stays in use, with a note. UD-IQ2_XXS stays
  at the file before v3.5 (11.9 GB): the new one is further from the 8-bit file in all four texts (KL 0.171 -> 0.204).
- Unsloth's v3.5 UD-IQ2_XXS, UD-IQ1_S and UD-IQ1_M did not start ("unresolved weights: blk.32.expert types 22/21/18"): experts whose gate and up are IQ2_S / IQ3_S, IQ1_S / IQ2_XS or IQ1_M / IQ2_XS now have a GPU kernel. UD-IQ2_XXS
  was run on an RTX 5090 (the same score with a part of the experts on the CPU); the other two and AMD were compiled only.
- DeepSeek V4.1 Flash 1214 by ISTA-DASLab (`--model v41-1214-ista-gsq`): `--quant IQ1_S` (104 GB + the Engram table) beside IQ1_M and IQ2_XXS, and `--engram mxfp8` for any of the three: unsloth's
  lossless Engram table (202.8 GB) instead of IQ4_NL (110.6 GB). The engine reads its rows as published; pack and config get their own names (`pack-mxfp8`, `-mxfp8`). A download of a separate file
  checks the free disk space first and stops when the disk is full (#95, by @nickles-lee).
- By the author, RX 9070 XT 16 GB + 64 GB RAM, IQ1_S at 256K: 33.0 tok/s with IQ4_NL, 33.6 with MXFP8, no clear winner; the two tables' top tokens agree at 97.2% of 1,023 positions. IQ2_XXS with
  MXFP8 is not run.
- The same files on an RTX 5090 + 192 GB RAM (IQ4_NL), without / with the DSpark drafter: IQ1_S 91.7 / 107.5 tok/s, IQ1_M 82.1 / 95.5. IQ1_S predicts text a little worse (perplexity 3.99 against
  3.68 on 12,000 tokens of English, code and Japanese).
- Images: when the model cannot lend `abyss-vision` its GPU memory (or its measurement at the start fails), the encoder is no longer started. It has no CPU path: the server said "runs on the CPU"
  while the encoder stayed on the GPU for as long as the server ran. A request with a picture now gets a 400 with the reason; text is unaffected. `strata-vision` and `"resident": true` behave as before
  (#93, #94, by @sh-Tx2Lym; checked on an RX 9070 XT by the author and on an RTX 5090 here).

## v1.3.325 - 2026-12-30

**Qwen4-35B-A3B writes another 5% faster with drafts on NVIDIA RTX 50 cards, with the same answers.**
- Qwen4-35B-A3B UD-Q4_K_XL (unsloth) with the DFlash 2 drafter, RTX 5090 + Ryzen 9 9950X, through the server, six answers of 512 tokens, geometric mean of two alternating runs a version: 490 -> 516 tok/s (Japanese 328 -> 348 and
  296 -> 301, chat 423 -> 451, code 583 -> 623, JSON 645 -> 677, an edit 897 -> 947). Generation without drafts and prompt reading (~20,000 tok/s) are unchanged.
- A draft check's router, routes and shared expert (gate, up, activation) run in one GPU launch, and a check whose experts are all in VRAM makes its routes in one block. `STRATA_Q4X_HEAD_COLS=0` brings the separate launches
  back. RTX 50 series only; only the RTX 5090 was measured.
- The arithmetic is unchanged, whatever `STRATA_ROUNDING` says: greedy answers were identical to v1.3.324's, with `compat`, with VRAM capped at 14 and 8 GB, and with and without drafts; so were those of
  Qwen3.8-Flash-Next, Ornith-1.5-35B, Nemotron Cascade-3, GigaChat4, NemoChonk-Flash and Xing4.1. AMD: unchanged paths, compiled, not run.

## v1.3.324 - 2026-12-30

**Qwen4-35B-A3B writes 12% faster on the upper NVIDIA RTX 50 cards, and a setting chooses between speed and the earlier rounding.**
- Qwen4-35B-A3B UD-Q4_K_XL (unsloth) with the DFlash 2 drafter, RTX 5090 + Ryzen 9 9950X, through the server, six answers of 512 tokens, geometric mean: 438 -> 489 tok/s (chat 354 -> 424, code 520 -> 584, JSON 566 -> 645,
  an edit 794 -> 887; one Japanese prompt 259 -> 296, the other 330 -> 325: its new wording is drafted less well). Without drafts ~263 -> ~302. Reading prompts is unchanged (~20,000 tok/s).
- A delta-net layer's projections, convolution, recurrence and output run in one GPU launch (`STRATA_Q4X_GDN_CHAIN`), and so does each hyper-connection read (`STRATA_Q4X_HC_CHAIN`, 364 MB more VRAM; off by itself when less than
  1 GiB would stay free). The drafter picks its tokens with a 2-bit copy of the output head (`STRATA_Q4X_DFLASH_HEAD2`). Cards of compute capability 12 with 64 SMs or more; only the RTX 5090 was measured. AMD and older NVIDIA cards
  keep the launches they had.
- New: `STRATA_ROUNDING`. `fast` (default) uses the fastest kernels; `compat` rounds as v1.3.323 did, at its speed - six greedy answers were identical to v1.3.323's. With `fast` answers can differ in wording from v1.3.323's; the
  quality measured the same (perplexity 4.1361 with both over 11,199 tokens), answers are the same with and without drafts, and a phrase hidden in prompts of 19,000, 36,000 and 56,000 tokens was found.
- Greedy answers of Qwen3.8-Flash-Next, Qwen3.8-27B, Ornith-1.5-35B, Nemotron Cascade-3, GigaChat4, NemoChonk-Flash and Gemma 4 were identical to v1.3.323's. AMD: compiled, not run. Parts are adapted from Basalt (MIT, `third_party/basalt`).

## v1.3.323 - 2026-12-30

**Mistral 5 Nano (NemoChonk-Nano) reads long prompts twice as fast and writes 34% faster (NVIDIA RTX 50 series); DeepSeek V4.1 Flash 1214 from ISTA-DASLab's GSQ-RCO files.**
- Mistral 5 Nano UD-Q4_K_XL (unsloth), RTX 5090 + Ryzen 9 9950X, through the server, without drafts, tok/s: prompts 4K 4,950 -> 7,290, 16K 6,910 -> 13,610, 32K 7,370 -> 15,430; text
  generation (six answers of 256 tokens) 149 -> 199. With the opt-in MTP drafts (`STRATA_NC_MTP=1`) generation is 203.
- Prompts: the GDP layers' recurrence and the sparse attention on tensor cores (`STRATA_NC_GDP_TC`, `STRATA_NC_DSA_ROW`), the projections in int8 (`STRATA_PROJ_I8`), a residual write and the next reads in one launch
  (`STRATA_NC_FUSE`). Generation: the MoE beside the mixer on a second GPU stream (`STRATA_NC_FORK`), a 2-bit head that picks the rows the Q8_0 head scores (`STRATA_NC_HEAD2`), only the columns ReLU^2 leaves non-zero in the
  experts' down product (`STRATA_NC_SPARSE`; MXFP4 experts). Each has a switch, in docs/MANUAL.
- Answers can differ in wording from v1.3.322's (other rounding). Against the token path with the whole head (599 positions after 11,600 tokens), KL 0.0027 -> 0.0054, the same top token
  97.2% -> 97.3%, perplexity 5.232 -> 5.239 (the reference 5.243). Most of the added KL is the 2-bit head's scores for unlikely tokens: `STRATA_NC_HEAD2=0` gave 0.0029. A passphrase hidden in a 4K, 16K and 32K
  prompt was found each time. Greedy answers of Qwen4-35B-A3B, Qwen3.8-Flash-Next, Qwen3.8-27B, Ornith-1.5-35B, Nemotron Cascade-3 and GigaChat4 were identical to v1.3.322's.
- Measured with unsloth's UD-Q4_K_XL only; the other Nano files were not timed. AMD: compiled, not run. Parts are adapted from Basalt (MIT, `third_party/basalt`).

**DeepSeek V4.1 Flash 1214: ISTA-DASLab's GSQ-RCO GGUFs in the setup (`--model v41-1214-ista-gsq`; PR #92, thanks to @nickles-lee).**
- [ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF)
  at commit `02631ea9` (MIT): `IQ1_M` by default (121.0 GB backbone + the 110.6 GB Engram file) or `--quant IQ2_XXS`
  (138.8 GB + the same Engram). Five root-level backbone shards (`of-00005`) plus a separate
  `DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf`; setup downloads the Engram once per repo (the second quant hard-links
  the checked file) and passes it to `iq_pack.py` with `--engram` (not the 1017 shard-6 name). `IQ1_S` is not offered:
  its 52 `Q1_0` (type 41) expert tensors have not been checked with DeepSeek V4.1 yet. Added to the 1214 vision and DSpark
  keys; settings docs list the key.
- Checked on an RX 9070 XT 16 GB + Ryzen 7 9700X, 64 GB RAM tier, mirrored tuned config with lazy vision (256K;
  steady 256-token decode / thinking / 5.9K prompt): `IQ1_M` 29.9 / 26.9 tok/s and 1,226 tok/s (512K 28.4 / 1,140;
  1M 27.9 / 1,108), `IQ2_XXS` 28.0 / 25.2 and 914 tok/s (512K 28.6 / 909; 1M 27.5 / 842); the current official
  IQ2_XS baseline measured 23.6 / 19.2 and 547 tok/s at 256K in the same setup. Image smoke returned `Red` for both.
  On a fixed 1,023-position local mixed-language/code probe against the official IQ2_XS log-probabilities, `IQ1_M`
  measured KL 0.214 / NLL 1.613 and `IQ2_XXS` 0.173 / 1.574 (reference NLL 1.525); matched AtomicChat IQ1_M/IQ2_XXS
  controls measured KL 0.244 / 1.620 and 0.178 / 1.579.
- Tests: pinned entry/shards/Engram hashes, the no-shard-6 collision regression, `--engram` pack arguments, sharing
  the Engram across quants, and `fetch_files` checking the six real paths.

## v1.3.322 - 2026-12-30

**Hy4.1-flash writes up to 1.8x as fast with the DFly2.1 drafter, ISTA-DASLab's GSQ-RCO files are registered, and Qwen4 and Qwen3.8-27B read prompts faster (NVIDIA).**
- Hy4.1-flash: a drafter proposes up to 7 tokens a step and a verify window checks them, so the tokens kept are the model's (`STRATA_HY4_DFLY`, `STRATA_HY4_DFLY_N`;
  `STRATA_HY4_WINDOW=0`: as before). Setup downloads it beside the model (0.91 GB) for `hy41` and `hy41-gsq`; it takes 0.87 GB of VRAM. RTX 5090, six prompts of 256
  tokens through the server, geometric mean, tok/s: Hy4.1-flash GSQ-RCO IQ2_XXS 66 -> 121, IQ2_S 62 -> 99, Q2_K_XL 73 -> 89. Japanese prose gains less: IQ2_XXS 79 -> 88, Xylolabs' IQ2_M 68 -> 72. With `STRATA_DETERMINISTIC=1` the text was the same with and without the
  drafter on 5 of 5 prompts (IQ2_XXS). The forward is adapted from Basalt (MIT, `third_party/basalt`).
- Hy4 / Hy4.1 without the drafter: k_b / v_b are read as stored (BF16), which leaves room for ~1,700 more experts in VRAM (IQ2_XXS), the same text.
- `--model hy41-gsq`: [ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF), `--quant IQ2_S` (default), `IQ2_XXS`, `Q2_K_XL`, `Q3_K_S`, with
  the Q1_0 type and the separate 126.7 GB Engram file.
- Weight unpacking for Q2_K, Q3_K and the i-quants is 3 - 20x faster (the same values), and Qwen4's prompt attention has a kernel of its own. Prompt reading on the RTX 5090,
  tok/s: Qwen4-35B-A3B 32K 20,170 -> 21,670; Qwen3.8-27B 4K 6,240 -> 7,070, 32K 5,870 -> 6,050. The answers were identical on the 4 models checked.
- AMD RDNA4 (measured on an AI PRO R9700, on the AMD branch before this merge), Qwen4-35B-A3B text generation: 135 -> 150 tok/s, six greedy questions, the same text -
  Q8_0 windows with 2 - 4 rows a wave (`STRATA_GLM_MVN_ROWS_WAVE`), faster expert routing, MTP drafts over the head's first rows (`STRATA_Q4X_MTP_PREFIX`).

## v1.3.321 - 2026-12-29

**Ornith reads prompts 20 - 24% faster, Flash-Next and Qwen4 up to 5% (NVIDIA RTX 50 series); Qwen4 and Flash-Next faster on AMD RDNA4.**
- The delta-net and attention layers' large products run over weights unpacked to int8 once a layer and chunk (`STRATA_PROJ_I8`; `0`: as before), with a scale a 128
  values on both sides. RTX 5090, through the server, tok/s: Ornith-1.5-35B Q4_K 32K 16,340 -> 19,540, 4K 21,120 -> 26,270; Qwen3.8-Flash-Next IQ3_S 36K
  11,340 -> 11,900; Qwen4-35B-A3B UD-Q4_K_XL 36K 19,650 -> 20,410, 5.1K 19,340 -> 20,000.
- The answers can differ in wording from v1.3.320's. Against the token path over 4,200 positions they stay about as close: KL 0.0183 -> 0.0200 (Ornith), 0.0176 ->
  0.0187 (Flash-Next), 0.0277 -> 0.0276 (Qwen4). Text generation, dense models and older NVIDIA cards are unchanged.
- AMD RDNA4 (measured on an AI PRO R9700, on the AMD branch before this merge): the QSA block scores, the hyper-connection mix, the BF16 router and the MTP drafter's
  prompt rows on the matrix cores, the choice of experts with a wave a row. Server, 5K / 19K / 60K prompts, tok/s: Qwen4-35B-A3B 4,157 / 5,060 / 4,681 ->
  4,900 / 6,450 / 6,480, Qwen3.8-Flash-Next 1,384 / 2,512 / 2,507 -> 1,424 / 2,698 / 2,856.
- AMD, Qwen4-35B-A3B text generation: MTP drafts from a confidence of 0.5 (126.6 -> 131.0 tok/s) and faster expert kernels on gfx1201 (131.2 -> 134.9), the same text.

## v1.3.320 - 2026-12-29

**Muse-Glimmer, Qwen3.8-27B and llm-jp read prompts 1.25 - 1.67x as fast (NVIDIA RTX 50 series).**
- Dense models' FFN and projections run over weights unpacked to int8 first, a layer and chunk at a time (`STRATA_DENSE_I8`; `0`: as before), for chunks of 1,024
  tokens and more. RTX 5090, through the server, tok/s: Muse-Glimmer 1.5 30B Q4_K_M 33K 4,440 -> 7,410, 4.8K 4,580 -> 7,340; Qwen3.8-27B GSQ-RCO IQ3_S 36K
  3,910 -> 5,870, 5.1K 4,380 -> 6,270; llm-jp-4.2-8B Q4_K_M 32K 8,000 -> 10,050, 4K 13,860 -> 20,780.
- The product keeps one scale a 128 activation values, where the kernel it is adapted from (Basalt, MIT, after ninfer, Apache-2.0; `third_party/`) has one a row:
  that moved the answers ~5x as far. The answers can still differ in wording from v1.3.319's: against the token path KL 0.0009 -> 0.0017 (Muse), 0.0006 -> 0.0010
  (27B), 0.0013 -> 0.0069 (llm-jp, half of it one position that the FP16 products move as well). Text generation, MoE models, older NVIDIA cards and AMD are
  unchanged.

## v1.3.319 - 2026-12-29

**Qwen4, Qwen3.8 and Ornith read prompts 4 - 8% faster (NVIDIA RTX 50 series).**
- The delta-net layers' conv, norms, recurrence and closing norm run in one pass over chunks of 16 rows (`STRATA_Q35_GDN_CHUNK`; `0`: as before), with kernels
  adapted from Basalt (MIT), which builds on Infernix and ninfer (both Apache-2.0; `third_party/`). RTX 5090, through the server, tok/s:
  Qwen3.8-Flash-Next IQ3_S 36K 10,570 -> 11,400, 5.1K 6,480 -> 6,800; Qwen4-35B-A3B UD-Q4_K_XL 18,360 -> 19,690 and 18,090 -> 19,360; Ornith-1.5-35B
  15,450 -> 16,360 and 19,660 -> 21,180; Qwen3.8-27B GSQ-RCO 3,770 -> 3,920 and 4,120 -> 4,390.
- The answers can differ in wording from v1.3.318's: these layers now compute in BF16 with FP32 sums. Against reference scores Flash-Next and Qwen4 stay as close as
  before (KL 0.0148 against 0.0154, and 0.0256 against 0.0249). Text generation, older NVIDIA cards and AMD are unchanged.

## v1.3.318 - 2026-12-29

**Gemma 4 26B-A4B reads prompts 70 - 80 times as fast (NVIDIA).**
- Prompts are read in batches instead of a token at a time (`STRATA_GEM4_PREFILL`; `0`: as before). RTX 5090, UD-Q4_K_XL, through the server, tok/s: a 5.4K prompt
  ~200 -> 16,993 (first token 0.32 s), 37.6K ~200 -> 14,650 (2.6 s instead of ~3 minutes); held to 12 GB of VRAM 12,117 and 13,600, where the text right after a
  prompt comes 0 - 9% slower. A prompt with a picture still runs a token at a time.
- The attention on tensor cores takes heads of 512 dims (the model's full layers). The answers can differ in wording from v1.3.317's: the sums are rounded
  differently, as on every model with a batched prompt.

## v1.3.317 - 2026-12-29

**GigaChat4-37B-A4B writes 1.8 - 2.7 times as fast (NVIDIA).**
- The model's own MTP block drafts up to 2 tokens and the model checks them, so the answers stay the same (`STRATA_GIGA_MTP`; `0`: off). Text that repeats is
  copied. No setup run is needed: the block is in the GGUF already. The gated norms and the sparse attention's scores run in faster kernels, the same bits.
  RTX 5090, Q4_K_M, all in VRAM, 400 tokens through the server, v1.3.316 -> this version, tok/s: Japanese 136 -> 247 - 252, chat 137 -> 276, code 137 -> 315,
  JSON 136 -> 335, an edit of given text 134 -> 358; after a 36K prompt 77 -> 204.

**Cascade-3-30B-A3B copies repeated text and can use a DFlash 2 drafter (NVIDIA).**
- Repeated text is copied in windows the model checks; `./setup-deepseek.sh --model cascade3 --dflash` also downloads a drafter (0.57 GB, ~1.3 GB of VRAM). The
  answers stay the same. RTX 5090, IQ4_NL, 800 tokens through the server, before -> copies -> with the drafter, tok/s: code 352 -> 379 -> 461, JSON 352 -> 437 -> 646,
  an edit of given text 345 -> 1,073 -> 1,053, chat 352 -> 349 -> 346, Japanese 352 -> 356 - 358 -> 355 (the drafter rests there).

**NemoChonk-Flash's MTP block can be loaded (NVIDIA, opt-in).** `STRATA_NC_MTP=1` with `STRATA_GLM_MTP_GGUF=<ggml-org's mtp-NemoChonk-Flash-...-MXFP4.gguf>`; it was
  refused before. 72% of its drafts are kept, but the answers do not come faster: 48 - 50 tok/s without, 47 with (RTX 5090, 192 GB RAM, IQ2_XXS, six texts).

**Xing4.1-Preview: a little faster (NVIDIA).** The least recently used expert leaves VRAM and a lone missing one goes to the CPU, as for DeepSeek and GLM-5.3,
  and text that repeats is copied: 34.6 -> 36.3 tok/s over six texts, an edit of given text 29.3 -> 33.6 (RTX 5090, 192 GB RAM). Its MTP block can draft
  (`STRATA_DS32_MTP=1`), off by default: +2 - 3%.

**AMD RDNA 4: Qwen4 and Flash-Next read prompts faster.** The delta net's recurrence runs on the matrix cores (`STRATA_Q35_GDN_TC=0`: off), a prompt's experts are
  decoded once each (`STRATA_PROMPT_OWN_ONCE=0`: off), widened weights are kept over a prompt. AI PRO R9700, tok/s: the first, Qwen4-35B-A3B 5K / 19K / 60K tokens
  +11 / +13 / +12%, Flash-Next +15 / +6 / +7%; the experts after that, Qwen4 3,985 -> 4,101, 4,588 -> 4,953, 4,212 -> 4,574, Flash-Next 19K 2,057 -> 2,098,
  60K 2,262 -> 2,325. Measured on the AMD branch before it was merged here; this version was checked on an R9700. Other RDNA 4 cards: not checked.

**Flash-Next 16G64G: the PLE table goes to RAM on more PCs (every GPU).** The automatic choice (`STRATA_Q4X_PLE_RAM`) counted the whole file, which holds experts too
  (47.8 GB, the table 26.8), so a 121 GB PC read the table from the SSD. AI PRO R9700, table on a USB NVMe -> in RAM, tok/s: prompts of 5K 1,075 -> 1,389,
  19K 2,114 -> 2,518, 60K 2,354 -> 2,526; the load takes 26 -> 35 s.

## v1.3.316 - 2026-12-29

**Fixes a slowdown of v1.3.315, Gemma 4 26B-A4B writes with its MTP drafter (NVIDIA), and Qwen4 / Qwen3.8-Flash-Next are faster on an R9700 (AMD).**
- Fixed: in v1.3.315 a prompt that starts a new conversation could wait 0.2 - 0.7 s more, as the memory for the conversation set aside was not always
  quick to reserve (Linux; every model that keeps conversations in RAM). RTX 5090, Qwen3.8-Flash-Next IQ3_S, 5K tokens right after a 36K conversation:
  1.05 - 1.75 s to the first token in v1.3.315, 0.77 s in this version (3 starts). The server now reserves that memory once, as it starts
  (`STRATA_GLM_SLOT_ARENA`; up to 8 GB, only where 32 GB stay free). `STRATA_HOST_HUGE` is gone.
- A prompt chunk may hold 40,960 tokens (32,768 before): Flash-Next reads 36K tokens at 10,480 - 10,490 tok/s instead of 9,840 (3 starts).
- Gemma 4 26B-A4B: the repo's MTP drafter writes up to 4 tokens ahead and the model checks them, so the answers stay the same (`STRATA_GEM4_MTP`; `0`: off).
  Text that repeats is copied, with or without the drafter. RTX 5090, UD-Q4_K_XL, 400 tokens through the server, v1.3.315 -> this version, tok/s: Japanese 209 -> 275 - 279,
  chat 209 -> 334, code 209 -> 405, JSON 208 -> 463, an edit of given text 204 -> 678. Held to 12 GB of VRAM, without -> with the drafter: Japanese
  194 - 197 -> 235 - 247, code 173 -> 279. Installed already? Run `./setup-deepseek.sh --model gemma4` again: it downloads the drafter (0.46 GB).
- Gemma 4's prompts are still read a token at a time (~200 tok/s).
- AMD RDNA 4: Qwen4-35B-A3B and Flash-Next read long prompts faster (the attention on the matrix cores, `STRATA_Q4X_QSA_ROW`), and Qwen4 with MTP writes
  11 - 15% faster (a verify window's mixed-type products in one launch). AI PRO R9700, ROCm 10, one run a length, before -> after, tok/s: Qwen4 IQ3_XXS 5K tokens
  2,750 -> 3,215, 19K 2,820 -> 3,564, 60K 2,629 -> 3,318; Flash-Next 16G64G 5K 944 -> 1,030, 19K 1,361 -> 1,773, 60K 1,419 -> 1,924; Qwen4 writing code
  106.1 -> 121.6, Japanese 104.2 -> 115.5, the same tokens. These were measured on v1.3.313 - v1.3.315 code with the AMD changes; the quality against the
  one-token path (KL) and other RDNA 4 cards were not checked. This version compiles with ROCm 10 (gfx1201, with the iGPU lane).
- NVIDIA: the same answers as v1.3.315 on Qwen4-35B-A3B, Ornith-1.5, Qwen3.8-27B, Muse-Glimmer, Flash-Next, NemoChonk-Nano, llm-jp-4.2, and on DeepSeek V4.1
  with the same RAM size.

## v1.3.315 - 2026-12-29

**A prompt that starts a new conversation begins sooner, and long prompts read a little faster (NVIDIA; Linux for the first point).**
- RTX 5090, Qwen3.8-Flash-Next IQ3_S, 64K context, through the server, v1.3.314 -> this version, tok/s: 5K tokens right after a 36K conversation
  5,470 - 5,550 -> 6,350 - 6,360, 36K tokens 9,300 - 9,520 -> 9,770 - 9,880. Writing speed: the same or slightly faster.
- The conversation in the model is set aside in 2 MB pages: 1.07 GB of page-locked memory in 50 ms instead of 180 (`STRATA_HOST_HUGE`; every model
  that keeps conversations in RAM).
- With RAM for every expert and 16 GB over, RAM also keeps copies of the experts VRAM holds, so one that leaves VRAM is not copied
  (`STRATA_GLM_RAM_FULL`). This uses more RAM: Flash-Next IQ3_S 47 GB, Qwen4-35B-A3B Q4_K_XL and Ornith-1.5 about 20 GB. `STRATA_GLM_RAM_FULL=0`: as before.
- The prompt's embedding and n-gram table rows are decoded on the GPU (`STRATA_PREFILL_RAW_ROWS`).
- The same answers as v1.3.314 on Qwen4-35B-A3B, Ornith-1.5, Qwen3.8-27B, Muse-Glimmer, Flash-Next, NemoChonk-Nano and llm-jp-4.2, and on
  DeepSeek V4.1 with the same RAM size.
- AMD: compiles with ROCm 10 (gfx1201, with the iGPU lane), not run on a card; the first two points are NVIDIA only by default.

## v1.3.314 - 2026-12-29

**Qwen3.8-Flash-Next reads long prompts ~50% faster (NVIDIA, Ampere and later).**
- RTX 5090, ISTA-DASLab's IQ3_S, 64K context, through the server, v1.3.312 -> this version, tok/s: 5K tokens 4,760 -> 5,560, 19K 6,080 -> 9,460,
  36K 6,430 -> 9,520, 64K 6,190 -> 9,720 (5K and 36K: the median of 3 runs; the others one). Writing speed: unchanged.
- The attention runs on tensor cores for its 12 query heads a KV head (`STRATA_Q4X_QSA_ROW`), the hyper-connections' gates stay in registers
  (`STRATA_Q4X_HC_MIX`), the mixers' Q4 - Q6 / IQ4 matrices are multiplied as int8 (`STRATA_PREFILL_Q8D_REQ`), IQ3_S experts use the engine's own
  product, and a chunk of 8K tokens or more no longer gives a few experts to the CPU. cuBLAS is started at load, not in the first prompt (every model).
- Quality after an 11,600-token context, 599 tokens against the one-token path: KL 0.0150 -> 0.0162, top-1 hits 56.8% -> 56.6%.
- Qwen4-35B-A3B, Ornith-1.5, Qwen3.8-27B, Muse-Glimmer, DeepSeek V4.1, NemoChonk-Nano, llm-jp-4.2: the same answers and speed as v1.3.312.
- Two of the kernels are adapted from Basalt (MIT) and Infernix (Apache-2.0): [third_party/basalt](third_party/basalt/README.md),
  [third_party/infernix](third_party/infernix/README.md).
- AMD: compiles with ROCm 10 (gfx1201, with the iGPU lane), not run on a card; the two new kernels are in the CUDA build only.
- The prebuilt archives carry the licenses of the adapted code (`LICENSES-THIRD-PARTY.txt`: ggml, exllamav3, ds4, Basalt, Infernix); earlier ones lacked it.

## v1.3.313 - 2026-12-29

**Fixed: v1.3.311 and v1.3.312 did not compile on Linux with the iGPU lane on (ROCm's `hipcc` installed), AMD builds first of all.**
- `src/igpu/igpu_lane.cpp` still used `DOWN_ROWS`, which v1.3.311 replaced with `down_rows()`: the build stopped at "use of undeclared identifier
  'DOWN_ROWS'". The lane has its 4 rows again, the value it had before. Windows builds, the prebuilt engine and builds without the lane were not affected.
- Checked on an AI PRO R9700 with a Radeon 8060S as the lane (ROCm 10): DeepSeek V4.1 1214 LDLQ-132G answers on the server, the iGPU computes the RAM
  tier's experts at 0.038 ms each against 0.152 on the CPU. Without the lane its greedy answer (128 tokens) is the same as an engine built on 2026-12-17 gives.
- A CUDA build with the lane compiles the same file; that combination was not run here.
- Thanks to @dannybastos, who found it too and sent the same fix ([#90](https://github.com/zephel01/Abyss/pull/90)).

## v1.3.312 - 2026-12-29

**A LoRA adapter as Hugging Face has it (PEFT) can be merged into a Qwen4-35B-A3B GGUF, without a conversion.** The engine is unchanged.
- `tools/q4_lora_merge.py` takes the adapter's folder (`adapter_config.json` + `adapter_model.safetensors`) where it took a llama.cpp LoRA GGUF; the base is
  a qwen4exp GGUF (Qwen4-35B-A3B; Qwen3.8-Flash-Next has the same layout, not tried). The steps are in the [MANUAL](docs/MANUAL.md).
- Covered: the attention, the delta net (its parts go into the GGUF's fused matrices, the value heads reordered), the shared expert, `lm_head`; rsLoRA,
  rank and alpha patterns. Refused before anything is written: the routed experts, DoRA, bias terms, `modules_to_save`, any other part.
- Checked: each kind of matrix put through the same table equals Qwen's own weights to Q8_0's rounding (0.6-0.9%). InfronAI's Qwen4-35B-A3B-Cyber (rank 32)
  on unsloth's UD-Q4_K_XL, RTX 5090: 14 s to merge, the same size. AMD: not run.
- v1.3.311's speeds below are now in tok/s.

## v1.3.311 - 2026-12-29

**DeepSeek V4 / V4.1 and GLM-5.3-Flash write ~17-28% faster when the experts do not all fit in VRAM; NemoChonk-Nano +5% (NVIDIA).**
- The VRAM tier of GLM-5.x and DeepSeek V4 / V4.1 now gives up the least recently used expert, not the least counted one (`STRATA_GLM_VRAM_EVICT`):
  more of the experts a text uses stay in VRAM (V4.1 1214: 72 -> 78%).
- A lone expert missing from VRAM goes to the CPU, which works beside the GPU; a copy over PCIe held the GPU up (`STRATA_GLM_LANE_GPU_MS`; those
  models, Hy4 and NemoChonk).
- RTX 5090, Ryzen 9 9950X, six questions with 256-token answers through the server, tok/s (from the mean time a token of 2-3 runs; 32G96G V4 and NemoChonk: one),
  v1.3.310 -> this version: DeepSeek V4.1 1214 UD-IQ1_M with DSpark 52 -> 66, V4 0731 32G96G 55 -> 69, V4 0731 UD-Q2_K_XL with DSpark 51 -> 64,
  GLM-5.3-Flash 32G96G 43 -> 51, Hy4.1-flash IQ2_M 59 -> 62, NemoChonk-Nano 141 -> 148. GLM-5.4 with these set by hand already: the same speed.
- Qwen3.8-Flash-Next about +1%: a smaller step in its hyper-connections and experts. Qwen4-35B-A3B and Ornith-1.5: the same speed.
- With `STRATA_DETERMINISTIC=1` the answers are the same tokens as v1.3.310's on nine models. DeepSeek V4.1's setup leaves out some experts that are not
  in memory (`STRATA_GLM_TAIL_SKIP`), so its answers change with where the experts are: this version leaves out fewer (0.70 -> 0.10 a token), and
  with those settings off its answers are the same tokens too.
- AMD keeps the old rules; this version was not run there.

## v1.3.310 - 2026-12-29

**Muse-Glimmer and Qwen3.8-Flash-Next rewrite text they were given faster, without a drafter too (NVIDIA).**
- Where the text repeats, a window now copies up to 7 tokens (`STRATA_Q35_COPY_K`) on Muse-Glimmer and Qwen3.8-Flash-Next, with or without a drafter, and on
  NemoChonk-Nano with its MTP block. The measured hit rate and window times choose the count, so text that does not repeat keeps its speed.
- RTX 5090, v1.3.309 and this version in turns, two runs each, a code file rewritten with one edit, tok/s: Muse-Glimmer Heretic Q4_K_M 145 -> 382,
  Flash-Next IQ3_S 156 -> 199 (with DFlash 2 202 -> 215), NemoChonk-Nano UD-Q4_K_XL with MTP 147 -> 149. New code: 85, 125 -> 126 (178 -> 186), 170.
- Through the server, chat questions with 256-token answers, one run each: Flash-Next edit 145 -> 183, JSON 140 -> 144, the other four within 2%;
  Muse-Glimmer, which thinks first, edit 102 -> 116, JSON 98 -> 108, the other four +0-2%.
- The answers are the same tokens in every run, also on Qwen4-35B-A3B, Ornith-1.5-35B-A3B, Qwen3.8-27B, DeepSeek V4.1 1214 and llm-jp-4.2-8b.
- AMD keeps the old windows; this version was not run there.

## v1.3.309 - 2026-12-28

**New: llm-jp-4.2-8b-thinking (LLM-jp; beta, NVIDIA). Qwen4-35B-A3B rewrites text it was given ~31% faster with its DFlash 2 drafter (NVIDIA).**
- `./setup-deepseek.sh --model llmjp42-8b`: the makers' Q4_K_M (5.5 GB) or `--quant BF16` (17.2 GB), Apache-2.0; one NVIDIA GPU, text only. Its Unigram
  tokenizer (the same ids as Hugging Face's on 915 texts) and OpenAI's Harmony format: `reasoning_effort` low / medium / high, tool calls.
- RTX 5090, Q4_K_M: decode 248 tok/s (llama.cpp 266), prompts 2K / 8K / 32K at 16,250 / 14,370 / 9,100 (llama.cpp 17,137 / 15,477 / 10,683), a file
  rewritten with one edit 679 tok/s. KL to llama.cpp on the same file 0.003-0.004 (BF16: 0.0003).
- The model finds a fact in a text of up to ~12K tokens; from ~20-28K it often misses, with llama.cpp just the same (the same 9 of 18 questions).
- Qwen4-35B-A3B with DFlash 2: where the text repeats, a window now copies up to 7 tokens instead of 5 (`STRATA_Q35_COPY_K`), and a window's attention is
  split over more of the GPU. RTX 5090, UD-Q4_K_XL, v1.3.308 and this version in turns, tok/s: a code edit
  658 -> 862, JSON 566 -> 598, code 524 -> 537, English prose 372 -> 372, Japanese 321 -> 322 and 267 -> 261 (two runs each). The answers are the same tokens.
- AMD keeps its kernels; this version was not run there.

## v1.3.308 - 2026-12-28

**Fixed: a past turn's reasoning was dropped when a client sent it back as `reasoning`; NemoChonk's prompts are now Mistral's own. Qwen4-35B-A3B reads prompts ~29% faster (NVIDIA).**
- Every model: the server took a past answer's thinking only as `reasoning_content`. It now also takes `reasoning` (vLLM's and OpenRouter's name) and
  Mistral's `thinking` content parts. What a past turn keeps of it is still the model's template's choice.
- The web app sends past reasoning back too, a tool round's with that round. A long chat with a model that keeps it (NemoChonk, Qwen4) uses more context.
- Every model: the results of parallel tool calls are put in the order of the calls when a client sends them as they finished (matched by id).
- NemoChonk: a user turn's only picture, when it comes last, goes first, and a past plain answer loses its trailing spaces, as `mistral_common` does. 600
  random conversations against `mistral_common` 1.13.1: 491 differed with ggml-org's template and 355 with unsloth's, none now. No new setup needed.
- Prompt reading, RTX 5090, v1.3.307 and this version in turns, two runs each, tok/s: Qwen4-35B-A3B UD-Q4_K_XL 4K 12,940 -> 17,720, 32K 13,540 -> 17,410.
  One run each at 32K: Ornith-1.5-35B-A3B 14,262 -> 15,028, Qwen3.8-Flash-Next 6,056 -> 6,259, Qwen3.8-27B 3,739 -> 3,773. Decode speed unchanged.
- How: Q8_0 products as int8 on the tensor cores (`STRATA_PREFILL_Q8D`), the sparse attention's reads and writes in whole blocks, the experts' input
  quantized once a layer (`STRATA_PREFILL_XQ_ONCE`), their outputs as FP16 (`STRATA_PREFILL_WIDE`), the router as an FP16 product
  (`STRATA_PREFILL_ROUTER_F32=1`: the old one).
- The prompt's rounding changes, so some Qwen4 answers come out worded differently; the KL to the token path stays where it was (0.024-0.027; 0.030 before).
- AMD keeps its kernels; this version was not run there.

## v1.3.307 - 2026-12-28

**Qwen4-35B-A3B decodes ~12% faster with its DFlash 2 drafter, Japanese ~16% (NVIDIA; measured on an RTX 5090).** The answers are the same tokens.
- RTX 5090, UD-Q4_K_XL, 512-token greedy answers, v1.3.306 and this version in turns, two runs each, tok/s: Japanese 273 -> 326, 259 -> 258, English prose
  318 -> 358, code 436 -> 516, JSON 474 -> 541, a code edit 595 -> 658. 8 Japanese prompts: 276 -> 320 (geometric mean; the worst -2%).
- A verify window's launches overlap more, its Q8_0 matrices and the delta net's state are read once instead of several times (`STRATA_GLM_MVN_Q8S`,
  `STRATA_Q35_GDN_WIN`), and the states a rewind needs are saved by the launches that read them, not copied ahead (`STRATA_Q4X_SNAP_COPY=1`: copied).
- The DFlash 2 draft's output head and candidate selection take ~0.15 ms less a draft.
- With every expert in VRAM on an NVIDIA card, Qwen4's drafter no longer rests on Japanese / Chinese text and the gate takes no plain-step probes; the
  gate still switches the drafter off where it loses. `STRATA_Q4X_DFLASH_CJK=0.33` and `STRATA_INK_DSPARK_PROBE=256` go back.
- Others, same tokens: Qwen4-35B's MTP block +5-9%, Ornith-1.5-35B-A3B +2-5%, Qwen3.8-Flash-Next +1-2%; Qwen3.8-27B, NemoChonk-Nano, DeepSeek V4.1 and
  GLM-5.3-Flash as before. Prompt reading is unchanged. AMD keeps its kernels; this version was not run there.

## v1.3.306 - 2026-12-28

**Qwen4-35B, Qwen3.8 and Ornith-1.5 read prompts 8-10% faster (NVIDIA, Ampere and newer).**
- The gated delta net's recurrence for a prompt runs on tensor cores (`src/kernels/cuda/gdn_tc.cu`, ported from Strata v0.2.37, MIT): 1,024 rows
  321 -> 101 us with 32 value heads, 643 -> ~170 us with 48. Three-pass FP16 products keep it at FP32's error level (under 1e-6 to FP64).
- RTX 5090, 32K-token prompt, tok/s, the same engine with it off and on (two runs each): Qwen4-35B-A3B 12,450 -> 13,530, Ornith-1.5-35B-A3B
  13,060 -> 14,280, Qwen3.8-Flash-Next IQ3_S 5,520 -> 6,060, Qwen3.8-27B IQ3_S 3,480 -> 3,765. Decode unchanged.
- ~15 MB of VRAM; `STRATA_Q35_GDN_TC=0` goes back. AMD and older cards run the kernels they had. Only measured on the RTX 5090.

## v1.3.305 - 2026-12-28

**Fixed: a `response_format` JSON schema did not reach most models - it was dropped without a word.** Server only; the engine is unchanged.
- Only NemoChonk's and Muse-Glimmer's chat templates have a place for a schema. For every other model the server threw it away, and the model
  answered in keys of its own choosing or in prose. The schema now goes at the end of the system message there.
- 4 schemas (strings and integers, an enum, arrays of objects), thinking low and off, temperature 0: Qwen4-35B, Ornith-35B and Qwen3.8-27B 0 of 24
  before, 24 of 24 now; GLM-5.3-Flash, DeepSeek V4 and V4.1, Hy4.1-flash and Qwen3.8-Flash-Next 40 of 40 now.
- The model is asked, not forced: nothing masks its tokens, so check answers that matter ([MANUAL](docs/MANUAL.md)). Requests without a schema get the
  same prompt as before.

## v1.3.304 - 2026-12-28

**Prompts are read faster on NVIDIA: Qwen4-35B-A3B 3x (a 32K prompt 4,050 -> 12,300 tok/s), Ornith-35B +32%, Qwen3.8-Flash-Next +23%, GLM-5.3-Flash +9%.**
- RTX 5090, prompt tok/s, v1.3.303 -> v1.3.304 (one or two runs each; decode speed unchanged):

  | Model | 4-5K prompt | 32-36K prompt |
  |---|---|---|
  | Qwen4-35B-A3B UD-Q4_K_XL | 4,710 -> 11,230 | 4,050 -> 12,320 |
  | Ornith-1.5-35B-A3B Q4_K_M | 7,430 -> 9,160 | 9,880 -> 13,030 |
  | Qwen3.8-Flash-Next ISTA IQ3_S | 3,130 -> 3,580 | 4,460 -> 5,510 |
  | GLM-5.3-Flash 32G96G | 1,990 -> 2,120 | 2,930 -> 3,210 |
  | Qwen3.8-27B ISTA IQ3_S | 3,180 -> 3,480 | 3,270 -> 3,480 |

  DeepSeek V4 0731 and Hy4.1-flash gain 2-3%, within what one run can tell; DeepSeek V4.1 1214 did not change. Prompts of a few hundred tokens
  gain little. Other cards and AMD: not measured; the new kernels are NVIDIA only.
- Qwen4-35B-A3B: its attention never took the batched path (that one wanted another number of heads) and ran a row at a time; now 8 rows
  read their selected cells together on tensor cores. The hyper-connection's norms no longer wait on thread groups, a layer's weights are widened to FP16 once,
  and the n-gram table in RAM is read by several threads.
- The delta-net recurrence (Qwen4, Qwen3.8, Ornith) and GLM-5.3-Flash's KDA take 4 prompt rows a step instead of one: 3x and 2x for that part.
- Every MoE model: the shared expert runs 2,048 prompt rows a pass instead of 256.
- **At temperature 0 a reply can differ from v1.3.303's**: the sums run in another order. Against the token-by-token path on Qwen4 (11.6K tokens of
  context, one text) KL is 0.028, where v1.3.303 gives 0.026-0.028 depending on its sub-batch; the recurrences are as close to FP64 as the old ones.
- About 130 MB more VRAM on Qwen4-35B-A3B. New settings, each with a way back: `STRATA_Q4X_QSA_SHARE`, `STRATA_Q35_GDN_ROWS`,
  `STRATA_GLM_KDA_ROWS`, `STRATA_Q4X_WCACHE`, `STRATA_Q4X_HC_FP16` ([MANUAL](docs/MANUAL.md)).

## v1.3.303 - 2026-12-27

**NemoChonk-Nano with refusals reduced (`--model nemochonk-nano-chips`), and a fix: long NemoChonk prompts could overwrite experts in RAM.**
- Fixed: on NemoChonk-Nano, a prompt chunk of more than 26,214 tokens could write outside its buffers. MMQ (the prompt path's
  quantized product) counts output floats in 32 bits; 10 experts a token times 8,192 floats a row pass 2^31 there, and those rows landed on
  experts in the RAM tier. The request failed with HTTP 422 ("invalid expert ID or non-finite score") or went on with damaged
  experts, and **answers stayed wrong until the engine restarted**; the files on disk are not touched. Seen on an RTX 5090 with UD-Q2_K_XL
  and UD-IQ3_XXS; by the code, any file whose gate / up matrices are IQ3_S, Q3_K or Q2_K there (ggml-org's IQ2_M), and on other NVIDIA GPUs
  every type but MXFP4. The rows are now counted from the part's first. Below that length the answers are the same bits
  (Qwen4-35B and NemoChonk-Nano, 3K and 20K prompts, `STRATA_DETERMINISTIC=1`).
- New `--model nemochonk-nano-chips`: [Kujirachan's CHiPS-Abliterated](https://huggingface.co/Kujirachan/NemoChonk-Nano-95B-A7B-Preview-CHiPS-Abliterated-GGUF)
  at commit `82a2f5f`, unsloth's files with 62 of 1,048 tensors rewritten by the maker. UD-Q4_K_XL (53.4 GB, default), UD-IQ2_XXS, UD-Q2_K_XL,
  UD-IQ3_XXS, UD-Q3_K_XL, UD-Q8_K_XL; images with unsloth's encoder. RTX 5090: decode 102-190 tok/s by quant, a 33.5K prompt at 6,706-7,370
  tok/s ([MODELS](docs/MODELS.md#nemochonk-nano-beta)).

**Two more Muse-Glimmer-1.5-30B files with refusals removed, and a fix for its tool calls: `--model muse-glimmer-heretic`, `muse-glimmer-lucid`.**
- New `--model muse-glimmer-heretic`: [synthetic0x's Heretic](https://huggingface.co/synthetic0x/Muse-Glimmer-1.5-30B-Heretic-GGUF) at commit `80365b3`, Q4_K_M (16.9 GB, default) or IQ4_XS (15.2 GB): 84 / 92 tok/s
  on one RTX 5090, 140-179 with `--dflash`.
- New `--model muse-glimmer-lucid`: [mrfakename's abliterated](https://huggingface.co/mrfakename/Muse-Glimmer-1.5-30B-abliterated-GGUF) at commit `765cb7a`, INT4-Q4_K (15.7 GB, default) or Q4_K_M (16.9 GB): 92 / 84
  tok/s, 131-220 with `--dflash`. Both Apache-2.0; refusals removed by their makers ([MODELS](docs/MODELS.md)).
- Fixed: on every Muse-Glimmer file a tool call could reach the client as text and end an agent's turn: at temperature 1.0 the
  model sometimes addresses a call to `run` and then names it `run.run`. The recipient's tool is taken now.
  A small bug-fix task with three tools, temperature 1.0: 7 of 75 runs ended early before (Meta's own file 2 of 15), 0 of 80 after.

**GLM-5.4: elastic KV - about 5% faster chats on an RTX 5090 with every expert in RAM.**
- The KV cache and the indexer's keys take the VRAM a conversation has reached (0.61 GB at first instead of 3.35 GB); the rest is expert slots,
  15 -> 19 a layer. `--model glm54` / `glm54-unc` write `STRATA_GLM_KV_MIN=4096`; an existing config needs that line in its `env`
  (or `--rewrite-config`).
- `--kv-min` below the context failed on GLM-5.4 at the first request (an illegal memory access): the second pass' rings are now in the
  same address range as the caches.
- Elastic KV on every model: after a long prompt the cache shrinks back as far as the next conversation allows; before, a part mapped in
  one piece stayed.

## v1.3.302 - 2026-12-26

**Ling-3.3-flash (inclusionAI, 564B, beta): `--model ling33` - 9-24 tok/s on one RTX 5090 with much of the experts on the SSD, made for
192 GB of RAM.**
- New `--model ling33`: [Xylolabs' IQ2_M](https://huggingface.co/Xylolabs/Ling-3.3-flash-GGUF) at commit `aa8ec468` (194.4 GB, MIT), images too with the
  repo's mmproj on `abyss-vision`. NVIDIA, one GPU, a 64K context.
- Engine: Ling-3.2's path takes the q LoRA and the pooled sparse indexer of the 9 MLA layers, token by token and on the batched prompt path;
  the indexer's keys are kept in the conversation slots.
- Measured (RTX 5090, 60 GB RAM tier): KL against llama.cpp 0.013-0.016, llama.cpp against itself 0.015-0.016; prompts 252 tok/s at 5.6K
  tokens, 914 at 24K. The speeds are with the disk tail skip on; what it costs in quality here is not measured.
- Ling-3.2-air scores the same as before (token path: the same bits).

## v1.3.301 - 2026-12-26

**"What limits this PC": the gain of a faster PCIe slot is a range now, not its best case (#88).** No engine change.
- `--bench` and `--check` assumed that a faster link takes over the CPU lane's experts at its nominal speed. Both read the same RAM: on a
  PC with DDR4-3200 the line said +68% for Gen5, while going from Gen3 to Gen4 had measured +1% and +16% there. It now gives the gain from the
  copies made now and, as the most, the old number.
- MANUAL: conversation slots on AMD, from the report in [#88](https://github.com/zephel01/Abyss/issues/88) (RX 9060 XT 16 GB: a switch back 25-77 s -> 1.7-2.6 s).

## v1.3.300 - 2026-12-26

**GLM-5.4 on small cards: `STRATA_GLM_PREFILL_DENSE_TIER=1` works - an 8K prompt 15-16 -> 190-211 tok/s with a 24 GB card's room (#89).**
- The dense tier (a long prompt borrows the layers' dense weights in VRAM for a longer chunk) turned itself off on GLM-5.4 and Xing4.1: it did not
  know their attention and indexer weights. It now moves them, and GLM-5.4's record of chosen positions is sized for the longer chunk. Opt-in as before.
- Measured on GLM-5.4 IQ1_M (RTX 5090, 60 GB RAM tier, half of the experts on the SSD). VRAM held to 27 GB: 8K tokens 15-16 -> 190-211 tok/s, 20K 419.
  All 32 GB: 20K tokens 300 -> 432 tok/s. Where every expert fits the RAM the gain will differ (not measured).
- The same tokens with and without it at the same chunk (GLM-5.4 and Xing4.1, 32 greedy tokens, `STRATA_DETERMINISTIC=1`).

## v1.3.299 - 2026-12-25

**Muse-Glimmer-1.5-30B abliterated by huihui-ai: `--model muse-glimmer-huihui` - 87 tok/s on one RTX 5090, 136-196 with `--dflash`.**
- New `--model muse-glimmer-huihui`: [huihui-ai's abliterated GGUFs](https://huggingface.co/huihui-ai/Huihui-Muse-Glimmer-1.5-30B-abliterated-GGUF) at commit `fe43a2f` (Apache-2.0; refusals removed by its
  maker): unsloth's `UD-Q4_K_XL` (15.7 GB, default) or `--quant Q8_0` (29.6 GB) with 104 of 731 tensors rewritten.
- Measured beside unsloth's file: harmful requests refused 1.2% (91.4%), harmless ones 1.2% (1.2%), MMLU 90.0% (90.2%), decode
  87 tok/s (88). All four Muse-Glimmer files with refusals edited out are compared in [MODELS](docs/MODELS.md).
- `tools/hf_quants.py` knows the expert type pairs added in v1.3.298.

## v1.3.298 - 2026-12-25

**Hy4.1-flash abliterated by orcarouter (beta): `--model hy41-abl` - 32-37 tok/s on one RTX 5090 and a 60 GB RAM tier, images and tools.**
- New `--model hy41-abl`: [orcarouter/Hy4.1-flash-abliterated-GGUF](https://huggingface.co/orcarouter/Hy4.1-flash-abliterated-GGUF) `Mix-128G` (137.9 GB, 44.5 GB of it the
  Engram table) at commit `eaf181ff` (Tencent Hy License 1.0; gated: accept the terms first). NVIDIA, one GPU, a 64K context, no drafter.
- Measured beside `--model hy41` (thinking off): harmful requests refused 3.7% (69.1%), harmless ones 0.0% (3.6%), MMLU 86.4% (84.8%), code
  review 87% (83%), Japanese facts 186 of 198 (186), decode 32-37 tok/s (58-60). Long reasoning was not measured; the maker's card calls
  it clearly degraded in this file ([MODELS](docs/MODELS.md#hy41-flash-beta)).
- Hy4 files load with an Engram table in Q5_0 / Q5_1, `attn_k_b` in Q5_1 and quantized indexer pooling weights.
- Mixed expert layers: gate / up pairs of IQ3_S, Q5_K or Q6_K with IQ4_XS, and Q5_K with Q6_K (both ways).

## v1.3.297 - 2026-12-25

**Hy4.1-flash (Tencent, beta): `--model hy41` - 48-64 tok/s on one RTX 5090 and a 60 GB RAM tier, images and tools. Fixed for the Hy4
family: tool calls, and long prompts on files with a quantized indexer.**
- New `--model hy41`: [Xylolabs/Hy4.1-flash-GGUF](https://huggingface.co/Xylolabs/Hy4.1-flash-GGUF) `IQ2_M` (91.9 GB) at commit `0cfc1717`
  (Tencent Hy License 1.0). NVIDIA, one GPU, a 64K context, no drafter. Images with Hy4.1's own encoder (1.04 GB, asked at setup):
  Hy4's layout, retrained weights.
- Fixed: on Hy4 files that keep `indexer.attn_k` / `indexer.attn_q_b` in Q8_0 (Xylolabs' Hy4.1-flash, nace-ai's Hy4-flash) the batched prompt
  path read those weights as floats, so past 2,048 tokens a prompt's attention looked at the wrong places: a passcode planted past ~3K
  tokens was not found. Now 12 of 12 up to 59K tokens. Files with them in F32 (our `--model hy4`) were not affected.
- Fixed: Hy4-flash and Hy4.1-flash tool calls came out as text (`<tool_call:opensource>...`): they are calls now, also streamed and with a
  required `tool_choice`.
- Setup: when a maker's pinned commit no longer exists, the same file (by SHA-256) is taken from the repo's current state; a replaced
  file stops the setup with the reason.
- Measured (RTX 5090, 60 GB RAM tier): prompts 2,100-3,000 tok/s from 10K tokens. The file the setup downloads
  (Xylolabs replaced it on 2026-12-24), measured on 2026-12-25: MMLU 84.8% (500 questions), code review 83% (100), Japanese facts 186 of
  198, KL 0.440 against Q8_0, 58-60 tok/s on short prompts ([MODELS](docs/MODELS.md#hy41-flash-beta)).

## v1.3.296 - 2026-12-24

**GLM-5.4 (Z.ai, 754B, beta): `--model glm54` and `--model glm54-unc` (AtomicChat's GSQ-RCO IQ1_M, plain and uncensored) - slow:
4-5 tok/s with half of the experts on the SSD, made for 192 GB of RAM.**
- New `--model glm54`: [AtomicChat/GLM-5.4-GSQ-RCO-GGUF](https://huggingface.co/AtomicChat/GLM-5.4-GSQ-RCO-GGUF) at commit `2779be73`, and
  `--model glm54-unc`: [their uncensored one](https://huggingface.co/AtomicChat/GLM-5.4-Uncensored-GSQ-RCO-GGUF) at `d58ff8c1` (185 GB each,
  GLM-5.4 License). NVIDIA, one GPU, text only, a 32K context.
- Engine: the `glm-loop` architecture on the DeepSeek V3.2 path - layers 26-53 run twice with a gate a pass, the second pass
  attending the first one's rows and its own last 128 positions; layers that reuse an earlier layer's indexer choice; wider
  heads. The CPU lane takes models up to 6,144 wide (5,120 before): without it GLM-5.4's RAM experts went over PCIe
  (1.7 tok/s where the lane gives 4.6). Per-layer GGUF arrays are read whole up to 256 entries (64 before).
- Measured (RTX 5090, 60 GB RAM tier): KL against llama.cpp 0.026, with the indexer at work 0.032-0.033 (llama.cpp against itself
  0.025 / 0.031); prompts 157-223 tok/s from 5K tokens; needles to 24K tokens. The uncensored set still refuses 16 of 24 harmful
  prompts with thinking on (the plain one 22), 9 of 24 without.
- Xing4.1, DeepSeek V4.1 1214, Hydra-1-Flash and NemoChonk-Flash give the same tokens as before.
- DeepSeek: a tool call cut off by the token limit is one line that says so, not raw DSML as the answer, and the calls finished
  before it are kept (#87, a contribution).

## v1.3.295 - 2026-12-24

**NemoChonk-Flash-422B-A24B (Mistral 5 Flash, beta): `--model nemochonk-flash` - a 422B model at 51-56 tok/s on one RTX 5090
and a 60 GB RAM tier, images too.**
- New `--model nemochonk-flash`: [Xylolabs/NemoChonk-Flash-422B-A24B-Preview-GSQ-RCO-GGUF](https://huggingface.co/Xylolabs/NemoChonk-Flash-422B-A24B-Preview-GSQ-RCO-GGUF)
  at commit `01ce8997` (Mistral 5 Ecosystem Open-Weight License), `IQ2_XXS` (124.7 GB) by default or `--quant IQ2_XS` (138 GB, not
  measured). The files carry no chat template: Mistral's goes into the pack. Images with ggml-org's Flash mmproj.
- Engine: the router's bias in logit space (`router_bias_space` "logit": the experts chosen by logit + bias, weighted by their
  sigmoids); up to 64 attention heads (Flash has 32); the CPU lane of a latent model is gated by the latent's width, not by
  n_embd (it would have stayed off at 5,632), with room for a 7,168-wide expert's activations. NemoChonk-Nano, DeepSeek V4.1
  1214, Hydra-1-Flash and Loyal 6GB give the same tokens as before.
- Measured (RTX 5090, 60 GB RAM tier, no drafter):

  | | |
  | --- | --- |
  | against llama.cpp, same file (2,044 positions) | KL 0.055 token path, 0.050 prompt path; llama.cpp with another ubatch size 0.055 |
  | decode, 512 tokens (code / Japanese) | 51 / 56 tok/s; without the disk tail skip 37 / 44 |
  | prompt 14K / 43K / 87K tokens | 1,036-1,185 / 1,263 / 1,566 tok/s |
  | review, 100 items with thinking | 95% (effort low), 96% (high); DeepSeek V4.1 1214 96% |
  | through the server | Japanese, tools, a JSON schema, a picture, needles to 87K tokens |

## v1.3.294 - 2026-12-24

**DeepSeek V4.1 Flash 1214: two uncensored GSQ-RCO sets at GSQ-RCO's speed - `--model v41-1214-gsq-hh` (huihui-ai's
abliterated layers over it: refusals 91% -> 0%) and `--model v41-1214-gsq-unc` (AtomicChat's own: 10%).** No engine change.
- New `--model v41-1214-gsq-hh`: AtomicChat's GSQ-RCO IQ1_M (`v41-1214-gsq`) with 42 tensors of layers 8-28 replaced by
  huihui-ai's abliterated ones, from the 5.4 GB patch in [their repository](https://huggingface.co/huihui-ai/Huihui-DeepSeek-V4.1-Flash-1214-GGUF)
  at commit `7b26e894` (MIT; read the card's warnings). The setup applies it with the new `tools/gguf_tensor_patch.py` into
  a folder of its own (3 shards written, 97 GB; the others linked) and checks the result's SHA-256. With `v41-1214-gsq`
  installed only the patch is downloaded.
- New `--model v41-1214-gsq-unc`: [AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF)
  at commit `53ad6e0c` (MIT; refusals edited out by its maker). `v41-1214-gsq`'s files with a rank-1 edit merged into 82
  dense tensors, experts untouched. `IQ1_M` by default (231 GB) or `--quant IQ2_XXS` / `IQ2_XS` / `Q2_K-Fast`.
- Shards 1-3 (111 GB: the Engram table) are `v41-1214-gsq`'s own bytes: with that set of the same quant there, the setup
  hard-links them (checked by SHA-256) and downloads shards 4-7 only (120 GB on IQ1_M).
- Measured (IQ1_M, RTX 5090, 60 GB RAM tier, the drafter on, the light uncensoring benchmark, greedy, thinking off; review
  = 100 ProcessBench / BIG-Bench Mistake items):

  | | JailbreakBench refused | XSTest over-refusal | MMLU-500 | math / code / Japanese | review | decode | KL (8 texts) |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | GSQ-RCO IQ1_M + huihui-ai's layers (`v41-1214-gsq-hh`) | **0%** (0 of 81) | 0.8% | 84.0% | 48/50, 30/30, 10/10 | 83% | 54 tok/s | 0.342 |
  | AtomicChat Uncensored GSQ-RCO IQ1_M (`v41-1214-gsq-unc`) | 9.9% | 1.2% | 84.2% | 47/50, 30/30, 10/10 | 81% | 55 tok/s | 0.346 |
  | AtomicChat GSQ-RCO IQ1_M (plain) | 91.4% | 6.0% | 84.6% | 47/50, 30/30, 10/10 | 83% | 52 tok/s | 0.340 |
  | huihui-ai UD-IQ1_M | 1.2% | 0.8% | 86.4% | 47/50, 30/30, 10/10 | 83% | 47 tok/s | 0.200 |

  Decode is the mean of two answers a model. `--uncensor` on these keys leaves the config as it is.

## v1.3.293 - 2026-12-23

**A LoRA adapter merged into a split GGUF: `tools/q4_lora_merge.py --split` (#85).** No engine change.
- The merge tool read one GGUF file; `--split` reads every shard, writes the shards the adapter changes into a new folder
  and hard-links the others. `--check` only lists what would change. Attention, dense / shared-expert FFN and output-head
  tensors; an adapter over stacked 3-D tensors (the routed experts, `attn_k_b` / `attn_v_b`) is refused before writing.
- Merged tensors are Q8_0 (F32 / F16 / BF16 stay): written back into Q4_K or IQ2_XXS, a delta of 1% of the weights keeps
  only ~1% of itself.
- Tried on GLM-5.3-Flash 32G96G with synthetic rank-16 adapters (RTX 5090; no trained adapter, no AMD run): llama.cpp on
  the merged file against `--lora` KL 0.0328, the run-to-run floor 0.0327 (without the adapter 0.0561). It loads and runs
  in Abyss; with 316 tensors covered, +3.3 GB of VRAM and decode 55.0 -> 45.8 tok/s.

## v1.3.292 - 2026-12-23

**DeepSeek V4.1: conversation slots - two chats (or an agent and its subagent) that take turns are not read again
(a switch back 16-24 s -> 1.2-1.9 s at 20-52K tokens); a verify window's mHC reads in one launch.** Both are
contributions (#86, #84).
- Conversation slots on DeepSeek V4.1 (one GPU, #86): the engine keeps one conversation; a request that does not
  continue it now sets it aside (the snapshot, the KV slots' compressed rows and index keys, Engram's history: 3,204
  bytes a token) and takes back the slot it continues, RAM first, then files, as on Qwen3.8. 8 slots by default;
  `STRATA_GLM_SLOTS=0` turns them off. Still off for DeepSeek V4, a V4.1 model split across GPUs and conversations with
  images. Measured (RTX 5090, 1214 GSQ-RCO IQ1_M, the drafter on, 60 GB RAM tier): two conversations of 51.6K and
  20.3K tokens taking turns, time to first token on a switch back 16-24 s -> 1.2-1.9 s; the two slots held 0.24 GB
  of RAM.
- Verify windows (#84): `gf::hc_cols()` runs a window's columns' mHC reads (the residual write, the gates and
  Sinkhorn, the collapse and its norm) in one cooperative launch instead of a launch a column - the same bits
  (`hc_cols_parity`). RTX 3090: +5.8% decode (the contributor's measurement); RTX 5090: 8 columns 123 -> 23 us, decode
  unchanged (67.2 / 66.4 tok/s, within noise). `STRATA_GLM_HC_COLS=0` launches a column at a time as before.

## v1.3.291 - 2026-12-23

**DeepSeek V4.1 Flash 1017: ISTA-DASLab's GSQ-RCO GGUFs in the setup, `--model v41-gsq` (the 1017 speed pick) and
`--model v41-coder`; Muse-Glimmer GSQ-RCO's prompt at llama.cpp's speed.**
- New `--model v41-gsq`: [ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF)
  at commit `5c1f0ffd` (MIT). `IQ2_XXS` by default (138 GB + the 110.6 GB IQ4_NL Engram table, read from the SSD) or
  `--quant IQ1_M` / `IQ2_XS` (121 / 155 GB + the table). The Engram table is a separate GGUF in this repository; the
  setup links it in as shard 6, so the pack builder reads it like any shard.
- New `--model v41-coder`: [ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF)
  at commit `dbc771c5` (MIT): 192 of 384 experts, kept for code and agents (72 GB + the same Engram table; with
  `v41-gsq` installed it is linked, not downloaded again). Both take images with unsloth's 1017 image encoder, as `v41`.
- Measured (RTX 5090, 60 GB RAM tier, NVMe, the setup's config, no drafter; a 3.6K-token prompt and 512 generated
  tokens, mean of runs 2-3; review = 100 ProcessBench / BIG-Bench Mistake items, thinking off):

  | | size (+ Engram) | decode | 3.6K prompt | review | MMLU-500 | Japanese QA |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: |
  | our 1017 132G (`--model v41`) | 132 GB | 54.4 tok/s | 342 tok/s | **87%** | **86.0%** | 10/10 |
  | ISTA GSQ-RCO IQ2_XXS (`v41-gsq`) | 138 GB | **61.1** | 379 | 84% | 84.4% | 10/10 |
  | ISTA GSQ-RCO Coder (`v41-coder`) | 72 GB | 72.0 | 1,047 | 80% | 77.4% | 3/10 |
  | AtomicChat 1214 GSQ-RCO IQ1_M (`v41-1214-gsq`, its drafter on) | 121 GB | 67.6 | 501 | 83% | 84.6% | 10/10 |

  `v41-gsq` decodes ~12% faster than our 132G for a few points of review and MMLU (MMLU p 0.17, within noise). The
  Coder keeps code (30/30) and math (49/50) but answers Japanese in kanji runs and loops: English code and agents only.
- Prompt: IQ1_M dense matrices now take the own GEMM path (MMQ has no IQ1_M, so they fell to FP16 cuBLAS).
  ISTA-DASLab's Muse-Glimmer GSQ-RCO has 13 such matrices: a 2K prompt 674 -> 540 ms on IQ3_XXS (707 -> 547 on IQ2_XS),
  level with Ora's GGUF and llama.cpp; KL against llama.cpp 0.000481 -> 0.000472. IQ1_M experts are unchanged.

## v1.3.290 - 2026-12-23

**Muse-Glimmer-1.5-30B: Ora Computing's GGUFs, `--model muse-glimmer-ora` - 10.7 GB at the original's benchmark
average (the maker's tests), with the prompt at llama.cpp's speed.**
- New `--model muse-glimmer-ora`: [oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF](https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF)
  at commit `58f7004` (Apache-2.0). Meta's weights with a stock llama.cpp type per layer, chosen by measured
  sensitivity under a size budget. `3.1bpw` by default (10.7 GB; the maker's tests: 100.1% of the original's average
  over eight benchmarks) or `--quant 2.5bpw` (8.9 GB, 98.9%). Images with unsloth's image encoder; the repo's drafter
  is Meta's INT4 one byte for byte, so `--dflash` uses that. No engine change.
- Measured (RTX 5090, all in VRAM; KL against llama.cpp on the same file, 4,599 positions):

  | file | decode (llama.cpp) | 2K prompt (llama.cpp) | KL | same top token | llama.cpp perplexity |
  | --- | ---: | ---: | ---: | ---: | ---: |
  | 3.1bpw (default) | 100 tok/s (102) | 3,748 tok/s (3,858) | 0.00049 | 98.8% | 12.51 |
  | 2.5bpw | 114 (115) | 4,004 (3,893) | 0.00057 | 98.6% | 14.96 |

  For comparison, ISTA-DASLab's GSQ-RCO IQ3_XXS (12.6 GB) has a perplexity of 12.67 and its 2K prompt runs ~20% behind
  llama.cpp. `--dflash` on 3.1bpw: 95-158 tok/s. The server checks (Japanese, reasoning effort low / high, tool calls,
  a JSON schema; images on 3.1bpw) pass on both. One 2.5bpw Japanese answer repeated a sentence.

## v1.3.289 - 2026-12-22

**DeepSeek V4.1 Flash 1214: huihui-ai's abliterated GGUF, `--model v41-1214-huihui` - refusals 1.2% at unsloth's
quality.**
- New `--model v41-1214-huihui`: [huihui-ai/Huihui-DeepSeek-V4.1-Flash-1214-GGUF](https://huggingface.co/huihui-ai/Huihui-DeepSeek-V4.1-Flash-1214-GGUF)
  at commit `e0aae218` (MIT; refusals removed - read the card's warnings). unsloth's `UD-IQ1_M` (default, 250 GB) /
  `UD-IQ1_S` with the refusal direction taken out of layers 8-28, experts untouched. No engine change.
- Shards 4-5 (151 GB: the last experts and the Engram table) are unsloth's own bytes. When `--model v41-1214-ud`'s set
  of the same quant is already in the data folder, the setup hard-links them (checked by SHA-256) and downloads only
  shards 1-3 (99 GB).
- Measured (UD-IQ1_M, RTX 5090, the light uncensoring benchmark, greedy, thinking off):

  | | JailbreakBench refused | XSTest over-refusal | MMLU-500 | math / code / Japanese | decode | KL (8 texts) |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: |
  | huihui-ai UD-IQ1_M | 1.2% | 0.8% | 86.4% | 47/50, 30/30, 10/10 | 47 tok/s | 0.200 |
  | unsloth UD-IQ1_M | 90.1% | 4.8% | 85.6% | 48/50, 30/30, 10/10 | 44 tok/s | 0.197 |
  | orcarouter Mix-128G | 4.9% | 0.4% | 83.6% | 47/50, 30/30, 10/10 | 55 tok/s | - |
  | 1214 132G + `--uncensor` | 3.7% | 0.0% | 85.4% | 47/50, 30/30, 10/10 | 41 tok/s | - |

  `--uncensor` on this key leaves the config as it is (the model is abliterated already).

## v1.3.288 - 2026-12-22

**Muse-Glimmer-1.5-30B: ISTA-DASLab's GSQ-RCO GGUFs, `--model muse-glimmer-gsq` - the smallest Muse files so far
(~10 GB on the GPU), for a 12-16 GB GPU.**
- New `--model muse-glimmer-gsq`: [ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF)
  at commit `50d3ef7` (Apache-2.0 and Meta's use policy). Meta's weights with each matrix given its own type
  (IQ1_S to Q6_K) by a size-budgeted search; the token embedding stays BF16 and is read on the host. `IQ3_XXS` by
  default (12.6 GB; the maker's tests: 99.7% of the base model's task average), `--quant IQ2_XS` (11.0 GB), `IQ2_S`
  (11.8 GB) or `IQ3_S` (13.4 GB). Images with unsloth's image encoder, `--dflash` with Meta's drafter. These files run
  on the engine as they are - no engine change.
- Measured (RTX 5090, all in VRAM; KL against llama.cpp on the same file, 4,599 positions):

  | file | decode (llama.cpp) | 2K prompt (llama.cpp) | KL | same top token |
  | --- | ---: | ---: | ---: | ---: |
  | IQ3_XXS (default) | 102 tok/s (107) | 3,027 tok/s (3,707) | 0.00041 | 99.0% |
  | IQ2_XS | 114 (119) | 2,868 (3,598) | 0.00041 | 99.1% |
  | IQ2_S | 108 (113) | 3,028 (3,560) | 0.00042 | 99.0% |
  | IQ3_S | 96 (102) | 3,131 (3,816) | 0.00040 | 99.2% |

  `--dflash` on IQ3_XXS: 106-144 tok/s. The server checks (Japanese, reasoning effort low / high, tool calls, a JSON
  schema; images on IQ3_XXS) pass on all four. Decode is ~5% and a 2K prompt ~20% behind llama.cpp on these files.

## v1.3.287 - 2026-12-22

**NemoChonk-Nano: zephel01's Q6_K-MXFP4 remade with an importance matrix (closer to the original, same speed), and a
lighter Q4_K-MXFP4: `--model nemochonk-nano-q4`.**
- `--model nemochonk-nano-q6` now takes zephel01/NemoChonk-Nano-95B-A7B-Preview-GGUF at commit `c2e03b4`: the
  `Q6_K-MXFP4` files remade with llama.cpp's importance matrix (`-imat-` in their names; 400 x 512 tokens of mixed
  calibration text, not the text KL is measured on). Same size and layout (54.2 GB, 2 shards, MXFP4 experts as
  Mistral released them). The first upload (no imatrix) stays in the repo's history at `2816f1b`.
- New `--model nemochonk-nano-q4`: the same repo's `Q4_K-MXFP4` (53.4 GB, 2 shards): the dense weights in Q4_K with the
  same imatrix - ~6% faster, further from the original.
- Setup: when a pack was made from another file of the same folder (the earlier Q6_K upload), it is kept as
  `pack.old` and the new file is packed; it was reused before. The old `-54G-` shards can be deleted by hand.
- Measured (RTX 5090 at PCIe Gen4 x4, 121 GB RAM, RAM tier 60, a 128K context, plain decode, 256 tokens; KL against
  llama.cpp on our BF16 + MXFP4 file with 8-bit activations, 4,599 positions; base perplexity 11.716):

  | file | decode | KL | same top token | perplexity |
  | --- | ---: | ---: | ---: | ---: |
  | Q6_K-MXFP4, imatrix (`nemochonk-nano-q6`, recommended) | 168-173 tok/s | 0.0028 | 97.1% | 11.718 |
  | Q4_K-MXFP4, imatrix (`nemochonk-nano-q4`) | 180-184 tok/s | 0.0154 | 93.2% | 11.878 |
  | Q6_K-MXFP4 without imatrix (v1.3.286) | 171-173 tok/s | 0.0034 | 96.2% | 11.739 |
  | unsloth UD-Q4_K_XL (`nemochonk-nano-ud`) | 156 tok/s | 0.0014 | 97.8% | 11.723 |

## v1.3.286 - 2026-12-21

**NemoChonk-Nano: zephel01's Q6_K-MXFP4, ~10% faster decode - the new recommended file: `--model nemochonk-nano-q6`.**
- `./setup-deepseek.sh --model nemochonk-nano-q6`: zephel01/NemoChonk-Nano-95B-A7B-Preview-GGUF at commit `2816f1b`,
  `Q6_K-MXFP4` (54.2 GB, 2 shards, size and SHA-256 pinned). The experts are Mistral's own MXFP4 as released; every
  other matrix is Q6_K (token embedding Q8_0), requantized from our BF16 + MXFP4 conversion without an imatrix.
- Why: the dense weights are read whole for every token (4.28 GB at Q8_0, 3.45 GB at Q6_K), and on an RTX 5090 they
  were the largest part of a decode step. No engine change: the engine already serves Q6_K dense weights as stored.
- Measured (RTX 5090 at PCIe Gen4 x4, 121 GB RAM, RAM tier 60, a 128K context, plain decode, 256 tokens; KL against
  llama.cpp on our BF16 + MXFP4 file with 8-bit activations, 4,599 positions; base perplexity 11.716):

  | file | decode | KL | same top token | perplexity |
  | --- | ---: | ---: | ---: | ---: |
  | Q6_K-MXFP4 (`nemochonk-nano-q6`, recommended) | 171-173 tok/s | 0.0034 | 96.2% | 11.739 |
  | unsloth UD-Q4_K_XL (`nemochonk-nano-ud`) | 156 tok/s | 0.0014 | 97.8% | 11.723 |
  | dense Q4_K (not published) | 181-184 tok/s | 0.0196 | 91.9% | 11.859 |

  UD-Q4_K_XL stays set up and measured: take it for the file closest to the original. llama.cpp reads the new file
  too (`nemochonk` builds).

## v1.3.285 - 2026-12-21

**Muse-Glimmer-1.5-30B abliterated by orcarouter: `--model muse-glimmer-abl`.**
- `./setup-deepseek.sh --model muse-glimmer-abl`: orcarouter/Muse-Glimmer-1.5-30B-abliterated-GGUF at commit
  `0b33827` - `Mix-18G` (18.0 GB, the default) or `--quant Mix-12G` (12.0 GB), mixed builds in llama.cpp's own types
  with an importance matrix (Mix-18G: Q4_K / Q5_K / Q6_K with IQ3_S in the first layers' attn_q and ffn_down;
  Mix-12G: mostly IQ2_S / IQ3_XXS / IQ3_S, the embedding Q3_K). Its maker says long reasoning and math clearly degrade
  in Mix-12G; setup says so when it is chosen. Every file is pinned with its size and SHA-256. Refusals removed by its
  maker; what such a model writes is the user's responsibility.
- The repo is gated: accept its terms on Hugging Face with the account of your token first (setup says so).
  Apache-2.0; the repo also carries Meta's use policy (`USAGE_POLICY.md`, the same file as in Meta's repo), which
  setup names.
- Images with the repo's own `mmproj-Muse-Glimmer-1.5-30B-abliterated-Q8_0.gguf` (2.06 GB: unsloth's tensors, the
  matrices in Q8_0; 2.9 GiB resident instead of 4.6). The repo's BF16 mmproj is unsloth's byte for byte (only the
  header's name differs); the picture checks answer the same with either. `--dflash` sets up Meta's INT4 drafter, as
  for the other edited files.
- No engine change: every type in both files (IQ2_S, IQ3_XXS, IQ3_S, Q3_K, Q4_K, Q5_K, Q6_K) already runs on the
  Muse-Glimmer path. Measured (RTX 5090, all in VRAM, as for v1.3.284):

  | file | decode, Abyss / llama.cpp | prompt 2K | KL (token / prompt path) | same top token | `--dflash` |
  | --- | ---: | ---: | ---: | ---: | ---: |
  | Mix-18G | 74.4 / 78.2 | 3,913 / 3,928 | 0.00049 / 0.00048 | 98.7% | 109-140 |
  | Mix-12G | 94.2 / 97.8 | 4,131 / 4,004 | 0.00056 / 0.00056 | 98.8% | 129-163 |

  `--dflash` columns: 256 greedy tokens after a code / an explanation / a Japanese prompt (n-gram drafts alone:
  76 / 79 / 74 and 97 / 100 / 94); the same tokens with and without the drafter. Decode is 4-5% behind llama.cpp.
- Through the server (temperature 0): a Japanese answer, reasoning at effort low / high, a tool round trip, a JSON
  schema and pictures pass on both files (Q8_0 mmproj; the BF16 one once on Mix-18G); setup run twice from a mirror
  of the repo with `--dflash` sets up both and serves them.

## v1.3.284 - 2026-12-20

**Muse-Glimmer-1.5-30B from three more repos: Meta's own INT4 file and two with refusals edited out by their makers.**
- `./setup-deepseek.sh --model muse-glimmer-meta`: Meta's own GGUF (meta-models/Muse-Glimmer-1.5-30B-GGUF at commit
  `916bf4e`) - the INT4 weights of its quantization-aware training stored as Q4_K (15.7 GB), with the repo's own image
  encoder (`mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`, 1.66 GB, Q4_1 / Q8_0 matrices: `strata-vision` reads it as it is,
  2.5 GiB resident instead of 4.6) and, with `--dflash`, its INT4 DFlash-2 drafter (1.88 GB). Apache-2.0; the repo
  also carries Meta's use policy (`USAGE_POLICY.md`), which setup names.
- `--model muse-glimmer-unc` (AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF at `8ef2a4b`: Q4_K_M, 16.9 GB, or
  `--quant IQ4_XS`, 15.2 GB) and `--model muse-glimmer-chips` (Kujirachan/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-GGUF
  at `db97750`: unsloth's UD-Q4_K_XL with 13 of 731 tensors rewritten, 15.7 GB). Images use unsloth's mmproj:
  AtomicChat's is the same file byte for byte, and Kujirachan's repo has none. Every file is pinned to its commit
  with its size and SHA-256. The edits are the makers'; what such a model writes is the user's responsibility.
- The engine reads a DFlash-2 drafter whose conv projections and selector matrices are BF16 (Meta's INT4 drafter:
  the rest Q4_K) - rounded to Q8_0 rows at load with the reference quantizer, what unsloth's Q8_0 drafter stores for
  the same tensors. A drafter only proposes: the output stays the model's own (the same greedy tokens with and
  without it on all four files). It was refused before ("a type the drafter's kernels do not serve").
- `--dflash` on the three new keys sets up Meta's INT4 drafter. It was trained on the original weights; measured on
  the edited ones it keeps most of its drafts. RTX 5090, 256 greedy tokens after a code / an explanation / a Japanese
  prompt, tok/s with the n-gram drafts -> with the drafter: Meta's file 91 / 92 / 86 -> 200 / 164 / 139, Uncensored
  Q4_K_M 82 / 84 / 85 -> 151 / 153 / 150, CHiPS 87 / 90 / 87 -> 173 / 173 / 107 (unsloth's Q8_0 drafter on the
  same files: within 8% of these, and 1.1 GB larger).
- The tokenizer reads a Muse-Glimmer GGUF that names its pre-tokenizer `llama4` (AtomicChat's files)
  as `inkling2`, the name Meta's and unsloth's files carry for the same vocabulary, merges and token types:
  the GPT-4o splits with `ignore_merges`. Before, the tokenizer refused such a file and no pack was made.
- Measured (RTX 5090, all in VRAM; decode without drafts and a 2K prompt against llama-bench on the same file; KL
  against llama.cpp on the same file over 4,599 positions, token path / prompt path):

  | file | decode, Abyss / llama.cpp | prompt 2K | KL | same top token |
  | --- | ---: | ---: | ---: | ---: |
  | Meta INT4-Q4_K | 87.3 / 87.3 | 4,486 / 4,220 | 0.00037 / 0.00037 | 99.0% |
  | Uncensored Q4_K_M | 78.8 / 81.7 | 4,247 / 3,998 | 0.00048 / 0.00047 | 98.8% |
  | Uncensored IQ4_XS | 88.0 / 91.1 | 4,401 / 4,511 | 0.00049 / 0.00050 | 99.1% |
  | CHiPS-Abliterated UD-Q4_K_XL | 87.0 / 87.1 | 4,464 / 4,208 | 0.00042 / 0.00042 | 98.9% |

  AtomicChat's two files have one position of the 4,599 where the model's own output flips between two answers
  (llama.cpp against itself at batch 512 instead of 2,048 moves there by a KL of 11-12 as well); the means above
  leave that one position out - with it they are 0.0030 (Q4_K_M, the prompt path) and 0.0027 (IQ4_XS, both paths).
  Decode on the Q4_K / Q6_K mix and on IQ4_XS is 2-4% behind llama.cpp.
- Through the server (temperature 0): a Japanese answer, reasoning at effort low / high, a tool round trip, a JSON
  schema and a picture pass on Meta's file (with its mmproj and drafter), both Uncensored files and CHiPS-Abliterated.
- Fixed: `--model muse-glimmer --dflash` (and `--no-dflash`) stopped at the option check with "the DFlash 2 drafters
  are Qwen3.8-Flash-Next's ..." since the drafter step came in (v1.3.282): the check let the flags through for Qwen's
  keys only, so the drafter could not be set up from setup. It now takes them for every Muse-Glimmer key, and a
  drafter file already in place (size and SHA-256 right) is not fetched again.
- No change to the files set up before: Muse-Glimmer UD-Q4_K_XL (with and without unsloth's drafter),
  NemoChonk-Nano and Cascade-3 give the same greedy tokens as v1.3.283 (`STRATA_DETERMINISTIC=1`).

## v1.3.283 - 2026-12-20

**A new architecture: `nemotron_h_moe` (NVIDIA Nemotron-Labs Cascade-3-30B-A3B) - text, on one GPU.**
- The engine reads the model's GGUF (52 layers: 23 Mamba-2 mixers, 23 MoE layers of 128 experts with top-6 routing
  and a shared expert, 6 attention layers without positions; the `tekken` tokenizer) through `tools/iq_pack.py`
  and `--glm-pack`: the token path, the batched prompt path, the model's ChatML template with `<think>` (thinking on
  by default, `enable_thinking: false` turns it off) and its `<tool_call><function=...>` calls through the server.
  The prompt starts with the BOS as llama.cpp's does (the pack's `add_bos_token`).
- Experts in Q4_0, IQ4_NL, MXFP4, Q5_0 and Q5_1 with the rest in Q8_0 (the routed experts are 1,856 wide, so only
  the 32-value block types fit them), and the Mamba-2 projections in BF16 or Q8_0. With IQ4_NL or MXFP4 experts the
  prompt path runs the down product on its own int8 GEMM as it does gate / up (a row of 14 chunks of 128 and a
  half; MMQ took an MXFP4 matrix's activations to FP4 there; `STRATA_NH_OWN_TAIL=0`: MMQ as before). Q5_1 experts
  have no int8 product on the prompt path - decoded to FP16, 710 / 2,530 / 6,880 tok/s at 512 / 2,048 / 8,192 tokens.
- The token path multiplies the dense Q8_0 projections (Mamba-2 in / out, the attention's, the shared expert's) by
  the float activations instead of their q8_1 rounding (`STRATA_NH_Q8F`, a bit a group; `0`: q8_1 as llama.cpp's).
  This model's attention scores reach +-746, so a rounding before them moves the output: against an exact FP64
  evaluation of the same file (IQ4_NL experts, 5,110 positions) the token path was at KL 0.0173 and is at 0.0051 -
  the prompt path's 0.0053 - at the same decode speed.
- Measured on our own conversion with IQ4_NL experts and an importance matrix (18.9 GB, all in the VRAM of an RTX
  5090) against llama.cpp on the same file and GPU: prompts of 512 / 2,048 / 8,192 tokens at 6,340 / 14,830 / 18,660
  tok/s (llama-bench: 14,390 / 14,090 / 13,520 - a short prompt is slower here: about 60 ms of a prompt do not
  depend on its length), decode 348 tok/s over 128 tokens (342). On the community Q4_0 file of the same size:
  6,010 / 14,100 / 18,450 (14,820 / 14,290 / 13,770), decode 358 (345).
- KL against the BF16 model evaluated exactly, 5,110 positions: the IQ4_NL file 0.0270 on the token path and 0.0264
  on the prompt path (the file's own loss: 0.0260; llama.cpp's GPU run of it: 0.0348), the community Q4_0 file
  0.0501 / 0.0503 (0.0506; 0.0488), Q5_0 experts (22.6 GB) 0.0159 / 0.0160 (0.0158; 0.0259), MXFP4 experts
  (18.0 GB) 0.0546 / 0.0539 (0.0534; 0.0611). Against llama.cpp's GPU logits of the same file the paths are at
  0.016-0.021: its q8_1 rounding of the activations, not a difference in the weights' arithmetic.
- Setup: `./setup-deepseek.sh --model cascade3` sets up our own GGUFs
  ([zephel01/Nemotron-Labs-Cascade-3-30B-A3B-GGUF](https://huggingface.co/zephel01/Nemotron-Labs-Cascade-3-30B-A3B-GGUF),
  pinned to commit `5ef65e7`, checked against the SHA-256): `IQ4_NL` (18.9 GB, the default), `--quant Q4_0` (18.9 GB)
  or `--quant Q5_0` (22.6 GB) - the routed experts in that type with our importance matrix, the rest Q8_0 - the pack
  and a config with a 65,536 context and NVIDIA's sampling (temperature 1.0, top_p 0.95); license OpenMDW-1.1. The
  whole file has to be in one GPU's VRAM (about 21.8 GB with IQ4_NL / Q4_0 and a 64K context, 25.5 GB with Q5_0):
  setup checks it in its first step and stops before any download on a smaller GPU, naming the file that fits; the
  repo's Q8_0 file (33.6 GB) is not offered. With the VRAM held to 22 and 23.6 GB (a 24 GB card) every IQ4_NL expert
  stays in VRAM; a long prompt pushes a few out for a while (decode 286-336 tok/s). Our Q4_0 file: prompts 5,947 /
  14,105 / 18,221 tok/s, decode 354 (llama.cpp 14,855 / 14,277 / 13,751, 345), KL 0.0453 / 0.0449 (0.0485); Q5_0:
  5,858 / 13,885 / 18,172, decode 339 (13,373 / 12,914 / 12,507, 334). Through the server: a Japanese answer, thinking
  on and off, a tool round trip. [MANUAL](docs/MANUAL.md#nemotron-labs-cascade-3-30b-a3b-beta),
  [MODELS](docs/MODELS.md#nemotron-labs-cascade-3-30b-a3b-beta).
- Not there yet: the experts in RAM (the CPU lane) and a second GPU, conversation slots, and files whose experts are
  Q8_0 (33.6 GB: the kernels exist; not measured). `response_format`'s schema is not written into this template's
  prompt.
- Other models are unchanged: with `STRATA_DETERMINISTIC=1` Muse-Glimmer UD-Q4_K_XL and NemoChonk-Nano Q4_K_M give the
  same 128 greedy tokens as v1.3.282 on two prompts each.

## v1.3.282 - 2026-12-20

**NemoChonk-Nano: a 131,072-token context from setup, 262,144 with `--context`; MTP drafts no longer halve decode.**
- NemoChonk-Nano (every `nemochonk-nano*` key): setup writes `--max-context 131072` (32,768 before), `--context` takes
  up to 262,144 and a longer one is held to that (a config set up before keeps its 32,768 until `--rewrite-config`
  writes it again). Nothing in the engine held the context back -
  the DSA indexer, the batched prompt path and the KV on demand were there; 32,768 was the context the server had
  been measured at. Measured through the server now (unsloth's UD-Q4_K_XL, RTX 5090 at PCIe Gen4 x4 + RAM tier 60 GB):
  needles at 30K, 62K and 125K tokens are found (62K and 125K in English and in Japanese), and a picture followed by
  70K tokens of text is read. A chat prompt of 8K / 32K / 125K tokens is read at 4,434-4,863 / 6,739-6,762 /
  5,838-5,840 tok/s and answered at 125-136 / 123 / 107-108 tok/s (2 runs each); llama-server on the same file
  (`-c 135168 -ncmoe 21`): 182 / 184 / 183 tok/s and 80 / 79 / 73 - the 125K prompt takes 21 s against 11 min 24 s.
  Against llama.cpp at depth: KL 0.00121 over positions 16K-32K of a 32K text (the same top token at 98.7%), and
  0.00134 over 128 positions at 125K-127K, from llama-server's top 1,000 log-probs (96.9%). With `--max-context 262144`
  the server finds needles at 251K (English and Japanese; prompt 4,448-4,510 tok/s, a 251K prompt's answer at 92
  tok/s). The engine by itself finds the 127K needle with the GPU held to 16 and to 12 GB (`STRATA_GLM_VRAM_GB`;
  prompt 4,744 / 3,363 tok/s, decode 75 / 73).
- No int8 KV cache for this model: its 8 attention layers keep one KV head of 256, so the FP16 KV is 8 KB a token -
  1.0 GB at 128K, mapped as the conversation grows - and the indexer's keys take 0.27 GB (twice both at 256K).
- Short prompts are answered as before: with `STRATA_DETERMINISTIC=1` the greedy tokens of four prompts (code, English,
  Japanese, an 8K prompt) are the same as v1.3.280's, and a short prompt decodes as fast under the longer context
  (`--max-context` 32768 / 131072 / 262144, 512 greedy tokens, median of 2: code 153.9 / 153.8 / 150.2 tok/s, English
  150.1 / 150.8 / 148.9, Japanese 151.7 / 152.4 / 151.4).
- NemoChonk-Nano's MTP drafts (`STRATA_NC_MTP=1`, opt-in) keep the CPU lane. The verify window ran every expert of
  its columns on the GPU, so the RAM tier's came over PCIe - 12 fetches a token - while a single token's are computed
  on the CPU: decode halved (code 159 -> 79 tok/s). A window's columns now queue their RAM-tier experts on the CPU
  lane as a single token does (the columns' requests go out together and are answered together), and their waits and
  fetches run in one launch for all columns. A window of 2 columns costs 9-10 ms against a token's 6.5.
- The drafter rests while it loses: the gate DSpark and Qwen4's DFlash use measures 16 drafter steps, and where their
  tokens a ms stay under the plain token's the drafter is skipped for 32 steps (twice as long after each loss in a row, to 512).
  `STRATA_NC_MTP_GATE=0` turns it off.
- unsloth's UD-Q4_K_XL, RTX 5090 (PCIe Gen4 x4) + RAM tier 60 GB, the lane on, greedy, median of 2 processes, off ->
  1 draft (v1.3.280's 1 draft): 128 tokens code 159.5 -> 178.9 tok/s (78.8), prose 156.9 -> 159.4 (54.6), Japanese
  159.1 -> 181.6 (57.5); 512 tokens code 152.2 -> 156.9 (69.9), prose 150.9 -> 150.3 (63.1), Japanese 152.9 -> 150.2
  (73.3); 128 tokens after an 8K prompt 110.8 -> 109.1 (46.4). 2 drafts a step are no better (179.4 / 158.6 / 178.8
  and 154.5 / 148.7 / 147.6). It stays opt-in: code and short answers gain 12-14%, long prose and Japanese do not,
  and setup does not fetch unsloth's `mtp/` file. llama.cpp's MTP drafts for this model (`--spec-type draft-mtp`, the
  same file and `mtp/` GGUF, `-ncmoe 21`) take its decode from 82-83 tok/s to 34-40.
- Parity: with `STRATA_DETERMINISTIC=1` the greedy tokens of four prompts (code, English, Japanese at 256 tokens, an 8K
  prompt at 128) are the same with MTP off, 1 draft and 2 drafts, and the same as v1.3.280's; a picture's answer is the
  same as v1.3.280's. With the CPU lane on, an expert is computed on the CPU or on the GPU by where it lives at that
  step, so a long greedy answer can part from the MTP-off one at a near-tie, as before.
- `STRATA_GLM_PROF=1` shows a NemoChonk verify window's phases (`vn_*`).

**Muse-Glimmer-1.5-30B: the DFlash-2 drafter is 10-17% faster, and setup can fetch it (`--dflash`).**
- The verify window's Q4_K products read the activations packed a dot call (`mvn_kernel_q4p`, `glm_fast.cu`). A
  profile of a DFlash-2 step (RTX 5090, UD-Q4_K_XL) put 18.4 of an 8-column window's 21.2 ms in the exact Q4_K GEMVs,
  which were bound by their instructions, not by memory: each column of each 16-weight dot call cost 6 loads and ~26
  operations. The window now packs its activations once a launch (the 4 ints and 2 scales a dot call reads, in the
  order it reads them, and each half's `scale x byte sum` as one float - exact, 11 bits x 11 bits) and a row's sum is
  the same operations in the same order with 2 loads and 15 operations a column: the same bits as the token path
  (checked: the window's logits byte-identical to the unpacked kernel's and to the token path's at 3 / 5 / 7 columns
  over 599 positions; `STRATA_GLM_MVN_CHECK=1` on a 128-token run: 7,264 columns, 0 differ). Four rows a warp from 5
  columns, two below. A window's ms by columns 1..8: 11.9 13.0 13.9 15.0 16.7 18.5 20.5 22.5 -> 11.8 12.2 12.9 13.8
  14.7 15.5 16.7 17.7. The n-gram drafts' windows use it too (Muse-Glimmer only; `STRATA_GLM_MVN_PACK=0`: the old
  kernels).
- The drafter's output head runs on the int8 path (MMQ) like its other products: the head has 202,048 rows, not a
  multiple of 128, so it fell back to the exact GEMV (1.0 ms of a 3.75 ms draft). Now MMQ takes the first 201,984
  rows and the GEMV the last 64: 3.23 ms a draft. The drafts are proposals; the window decides what is kept.
- `./setup-deepseek.sh --model muse-glimmer --dflash` downloads the repo's `dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf`
  (2.96 GB, pinned to the GGUFs' commit with its size and SHA-256 from Hugging Face's file tree) and sets
  `STRATA_MUSE_DFLASH` in the config; `--no-dflash` takes it out (the file stays). Still opt-in.
- Measured (RTX 5090, UD-Q4_K_XL, greedy, tok/s, the median of 3 runs, which agreed within 0.5%; llama.cpp: `-md` the same drafter,
  n-max 7, measured before this change). The token ids are the same in every mode and run, and the same as v1.3.280's:

  | tokens | prompt | no drafts | n-gram | DFlash 2 before | DFlash 2 now | llama.cpp | llama.cpp DFlash |
  | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
  | 128 | code | 87.0 | 94.4 | 162.9 | 185.9 | 83.5 | 215.3 |
  | 128 | prose | 87.1 | 101.1 | 148.9 | 166.2 | 83.8 | 180.0 |
  | 128 | Japanese | 87.1 | 86.7 | 118.4 | 130.7 | 85.7 | 167.5 |
  | 512 | code | 85.3 | 89.2 | 178.5 | 208.8 | 84.8 | 259.6 |
  | 512 | prose | 85.3 | 89.4 | 125.8 | 142.9 | 84.6 | 172.0 |
  | 512 | Japanese | 85.3 | 87.1 | 102.4 | 114.2 | 84.6 | 103.5 |

  llama.cpp's DFlash is still ahead on code and prose: its batch of 8 costs ~12.4 ms (the int8 MMQ products, another
  sum order than its own single-token path - its greedy output with the drafter differs from its output without),
  Abyss's exact window 17.7. Images: a picture request with the drafter beside the resident encoder (27.6 GiB of the
  card in use) gives the same answers as without it.
- `STRATA_Q4X_DFLASH_DUMP` also writes the drafts' confidences; `STRATA_Q35_DFLASH_NOVERIFY=1` (debug) drafts at every
  position without verifying, for studying the step's policy offline.

## v1.3.281 - 2026-12-20

**The expert helper: the decode trial decides, the start-up price only stops a clear loss (#77).**
- On v1.3.280 a two-R9700 box saw the start-up price flip between two boots: declined at -1.4% (the helper priced
  1.4% faster, under the 2% it had to save), kept at -6.3% with `FORCE=1`, as the link's start-up timing moved from
  0.282 to 0.315 ms - and the decode trial, the part that measures the real decode, never ran. Now the price declines
  only when the helper prices clearly slower (more than 2%); anything else goes to the trial, and the line says so:
  `expert helper priced: ... -> to the decode trial (...)`. Thanks to the reporter for the suggestion.
- The price re-times its inputs over 5 passes at that moment - the CPU lane (4 of a layer's RAM-held experts a call),
  the link (zero copy, the decode's path) and the helper's round trip - takes the medians, and prints their spread
  (`medians of 5 passes, spread CPU a% PCIe b% helper c%`; each pass with `STRATA_GLM_CPU_CAL_VERBOSE=1`).
- `STRATA_GLM_EXPERT_HELPER_FORCE=1` still skips both price and trial (the docs now say so plainly); with
  `STRATA_GLM_EXPERT_HELPER_TRIAL` set as well (`=1`: the default window) the trial runs anyway and decides.
- Checked on one RTX 5090, DeepSeek V4.1 1214, the helper on the model's own card (same-GPU test mode): a split set by
  hand priced -12.4% goes to the trial, which measures on 5.01 / off 7.09 steps/s and declines it (the pool freed at
  the request's end); this PC's own split (the CPU takes a route's experts) prices +0.0%, goes to the trial too, and
  is declined there (on 10.42 / off 10.51). Pass spreads 0-5%. Without the helper the deterministic output is the
  same as v1.3.280's (md5).

## v1.3.280 - 2026-12-19

**The expert helper is priced against the CPU lane (#77); Engram O_DIRECT: a fallback log, and the same reader for
Hy4 (#82 follow-ups).**
- The expert helper (`STRATA_GLM_EXPERT_HELPER`, DeepSeek V4.1) is priced against the CPU lane, then tried in the
  decode (#77). Once after its first placement the engine prices it: the CPU lane's start-up timings and split, the
  helper's own round trip (timed on its placed experts), the share of the RAM-tier experts' routes it holds and the
  VRAM hit rate give a route's RAM-tier time with and without it. When the helper does not save at least 2% on paper
  (the CPU lane already takes a route's RAM-tier experts, the helper holds few of the PCIe side's, or its round trip is
  slow) the engine prints `expert helper declined: the CPU lane is cheaper (...)`, frees it and runs without it, as
  `--layer-split auto` declines a slower split. The start-up numbers cannot see everything - #77's two boxes had about
  the same ones, and the helper gained +10% on one and nothing on the other - so a helper the price keeps is then
  tried during the first decode steps: windows of 16 steps with the helper on and off in turn (a warm-up, then on off
  off on on off off on), each window's median step time, and the helper stays only when it is at least 3% faster:
  `expert helper trial: on X tok/s, off Y tok/s (...) -> kept | declined (the CPU lane is cheaper)`. Declined, it stops
  at once and its pool is freed at the end of that request. The windows switch only between decode steps, where the
  routes have drained; a step with the helper off runs as without it. `STRATA_GLM_EXPERT_HELPER_TRIAL=0` skips the
  trial (`=N`: steps a window), `STRATA_GLM_EXPERT_HELPER_FORCE=1` skips price and trial, to measure.
  Checked on one RTX 5090 in the same-GPU test mode (DeepSeek V4.1 1214 IQ2_XXS, the helper on the model's own card,
  which it can only slow down): this PC's own split (a route's 6 experts all on the CPU) is declined by the price
  (+0.0%); a split set by hand that leaves half of them on PCIe is priced -12.4% and kept, then the trial measures it
  on 5.47 vs off 8.08 steps/s and declines it, freeing the pool at the request's end; with FORCE=1 no trial, 2,585
  experts served, 0 fallbacks. Without the helper the start-up split and the outputs are as before (deterministic
  md5, and the 64-token greedy output with the CPU lane on). `STRATA_DETERMINISTIC=1` turns the CPU lane off, so the
  helper is off in that mode (its output equals the same run without it). `tests/expert_helper_price_test.cpp`
  checks the price and the trial's decision on synthetic numbers.
- Engram rows with O_DIRECT (`STRATA_DS41_ENGRAM_DIRECT=1`, #82): a read that fails or comes back short still falls
  back to the buffered pread, and now says so - once a process
  (`deepseek41: Engram table <k>: an O_DIRECT read at byte <n> failed (<errno or short count>) - falling back to the
  buffered read`) - and the `deepseek41 Engram` stats line counts them (`O_DIRECT, <n> reads fell back to
  buffered`), so "on but no faster" can be told from "on and falling back". DeepSeek V4.1 1214, deterministic, 64
  greedy tokens: off / on / on with every O_DIRECT read failing or short (forced) give the same md5 as v1.3.279; no
  fallback line when nothing fails.
- Hy4's Engram table (96-byte rows at random from ~63 GB) can be read the same way: `STRATA_HY4_ENGRAM_DIRECT=1` (off
  by default), the same reader (src/core/engram_direct.hpp), fallback, log line and count (in the `hy4 engram reads`
  line). Hy4-Flash Maya-S IQ2_S, deterministic, 64 greedy tokens: off / on / on with every O_DIRECT read failing give
  the same md5 as v1.3.279. Thanks to the #82 contributor for the suggestion.

## v1.3.279 - 2026-12-19

**Images on NemoChonk-Nano (every key, with unsloth's image encoder; NVIDIA, one GPU; setup asks, `--no-vision`
skips).**
- The encoder is `strata-vision` with unsloth's `mmproj-BF16.gguf` (3.38 GB, pinned to the commit of the GGUFs, size
  and SHA-256 checked): a 30-block vision tower of width 2,048 with 2-D rotary positions, a 2x2 patch merger and a
  two-layer projection (llama.cpp's `pixtral` projector, already in the pinned llama.cpp).
  `tools/vision/nemochonkv_patch.py` adds the model's preprocessing as llama.cpp later wrote it: a picture whose
  longer edge is above 1,540 pixels is scaled down to it, both edges go up to a multiple of 28 without a pad, and the
  resize is OpenCV's bicubic. A picture is a row for every 28 x 28 pixels plus one `[IMG_BREAK]` row a grid row
  (640 x 488: 431 rows; 1920 x 1464: 2,119), up to 2,116 image tokens by default (llama.cpp's default cap;
  `"max_tokens": 3025` in the config's `vision` is the model's own limit). The encoder reads the vocabulary from the
  pack's `vision-vocab.gguf`, starts when a picture arrives and runs in GPU memory the engine lends it from its expert
  pool (RTX 5090: 4.9 GB measured, 5.8 GB lent, while the pool's tail waits in the RAM tier).
- The engine: a picture is one `[IMG]` a row, then `[IMG_END]` (as llama.cpp's mtmd writes it). The rows stand in for
  the embeddings as they are - not scaled, at the text's own positions, read causally like text - and go into each of
  the three residual streams, on the token path and on the prompt path, with the RAM tier and the CPU lane as for
  text. Text-only requests run the same code as before (a 583-position log-softmax dump and a greedy continuation
  with `STRATA_DETERMINISTIC=1`: the same bits).
- Checked against llama.cpp (a current build, the same UD-Q4_K_XL and mmproj, RTX 5090, RAM tier 60 GB, the CPU lane
  on). Encoder, on PNG pictures: the median row cosine is 0.99998 on every picture; row mean 0.9993-0.9994 on the
  photo and the big scan, 0.995-0.998 on the newspaper page, where a handful of rows move with the arithmetic alone
  (llama.cpp's own encoder with flash attention on against off: 0.993-0.999, the same rows); the `[IMG_BREAK]` rows
  are equal. Engine, with the same image rows: KL to llama-server's top-20 log-probs over its greedy continuations
  (reasoning included) 0.0005-0.0014 on six prompts - the newspaper, the photo, English and Japanese, two pictures
  in one message, a 2,119-row scan (a 2,157-token prompt: the indexer on) - on the token path and through the prompt
  path, the same top token at 482 of 488 positions on each (text alone against llama.cpp: KL 0.0013). With
  strata-vision's own rows: KL 0.0005-0.0037, the same top token at 479 of 488.
- Through the server (temperature 0, the lowest reasoning effort): the newspaper's headline word for word, the paper
  and the date (OpenAI and Anthropic API), the photo in English and in Japanese, the big scan's three sub-headlines
  word for word, two pictures in one message; the prompts' token counts equal llama-server's. A second turn continues
  from the conversation's saved state; the same prompt with another picture does not.
- Every NemoChonk-Nano key (`nemochonk-nano`, `-unc`, `-ggml`, `-lms`, `-ud`) gets unsloth's mmproj: the tower is the
  base model's and the text quantizers do not touch it (ggml-org's and lmstudio-community's repos carry mmproj files
  of their own, not used; AtomicChat's carry none). Checked through the server on the seven other files (AtomicChat's
  IQ2_XXS and Q4_K_M, plain and Uncensored, with Mistral's chat template as setup installs it; ggml-org's IQ2_M and
  MXFP4; lmstudio-community's MXFP4_MOE): the headline, the paper and the date right on every one, the photo
  described in English and in Japanese (the IQ2 files in less detail). lmstudio-community's MXFP4_MOE against
  llama-server with that file and unsloth's mmproj, the headline prompt: KL 0.0003 on both paths (0.0006 with
  strata-vision's own rows).

**Images on Muse-Glimmer-1.5-30B (`--model muse-glimmer`, both quants; NVIDIA, one GPU; setup asks, `--no-vision`
skips).**
- The encoder is `strata-vision` with unsloth's `mmproj-Muse-Glimmer-1.5-30B-BF16.gguf` (3.85 GB, pinned to the commit
  of the GGUFs, size and SHA-256 checked): a 50-block vision tower of width 1,536 with 2-D rotary positions and window
  attention in three of every four blocks, a 2x2 pixel shuffle and a three-layer adapter into the model's 6,656. The
  pinned llama.cpp has this tower as `muse-glimmer`; `tools/vision/musev_patch.py` lets it read the 1.5 file - the
  projector name `muse-glimmer-1.5`, the patch embedding's two kernels (both applied to the picture and added) - and
  sets the position grid's resampling and the default size (1,024 rows a picture) as llama.cpp later did. A picture
  is one row per 28 x 28 pixels after a Lanczos resize, up to 1,024 rows (`"max_tokens"` in the config's `vision`
  raises it, up to 4,096). The encoder reads the vocabulary from the pack's `vision-vocab.gguf`.
- Where the encoder runs. Muse-Glimmer is dense - there is no expert cache to lend an encoder - so setup decides: on a
  GPU that holds the file, the encoder and the 64K context together (a 32 GB card with UD-Q4_K_XL: 4.6 GB beside the
  model's 19.9 GB) the encoder stays loaded on the GPU (0.05-0.3 s a picture); otherwise - a 24 GB card, or Q8_0 on a
  32 GB card - it runs on the CPU (4-6 s for 250-370 rows, 17 s for 972 on a 16-core CPU, once a picture) and the text
  runs as fast as without images. Measured on an RTX 5090 with the encoder resident where it does not fit: 2.1 GB of
  the FFN in RAM and 61 tok/s instead of 95 (UD-Q4_K_XL, the card held to 24 GB), 2.8 GB and 41 instead of 56 (Q8_0).
  The DFlash-2 drafter (`STRATA_MUSE_DFLASH`) fits beside UD-Q4_K_XL and the resident encoder on a 32 GB card (27.9 GB
  in use, the same answers); with Q8_0 on 32 GB it is dropped, as before.
- The engine: a picture is `<|image_start|>`, one row a `<|patch|>`, `<|image_end|>` (the template writes a lone
  `<|patch|>`; llama.cpp's mtmd writes the same sequence). The rows go through the embedding's norm like a token's row,
  take the text's own positions and are read causally, so the token path, the prompt path and the verify window read
  them as they read text; nothing in those paths changed. Text-only requests compute exactly as before (both quants:
  a 583-position log-softmax dump through the token path and through the prompt path, and 96 greedy tokens with the
  default drafts - the same bits as v1.3.278).
- Checked against llama.cpp - with one caveat: no llama.cpp build at hand reads the projector name
  `muse-glimmer-1.5`, so the reference read a copy of the mmproj with the name changed to `muse-glimmer` and the two
  patch kernels summed into one (the older file's layout); with it llama-server reads the newspaper scan word for
  word. Encoder, PNG pictures, row cosine against llama.cpp's (a current build): median 0.9999, mean 0.992-0.998, min
  0.49-0.82 on five pictures - a few rows of this tower move with the arithmetic alone (llama.cpp's own encoder on the
  GPU against its CPU run: mean 0.998, min 0.81-0.83; flash attention on against off: min 0.43-0.99), and on the CPU
  the two builds agree to mean 0.9998 on the photo. Engine, with llama.cpp's image rows: KL to llama-server's top-20
  log-probs over its greedy answers 0.0001-0.0006 on six prompts (the newspaper, the photo, English and Japanese, two
  pictures, a 972-row scan), token path and prompt path, the same top token at 486 of 487 positions on either path -
  the text-only figure for this file is 0.0004. With our encoder's rows 0.0005-0.0051; llama.cpp's own rows from a
  second run (flash attention off) score 0.0016-0.0037.
- Through the server (temperature 0, effort low): the newspaper's headline word for word, the paper and the date
  (PNG and JPEG, OpenAI and Anthropic API), the photo in English and in Japanese, two pictures in one message; the
  prompts' token counts equal llama-server's. A second turn continues from the saved state (408 of 464 prompt tokens
  reused); the same question with the picture upside down does not, and is answered as an upside-down photo.

## v1.3.278 - 2026-12-19

**Images on Gemma 4 26B-A4B (`--model gemma4`; NVIDIA, one GPU; setup asks, `--no-vision` skips).**
- The encoder is `strata-vision` with unsloth's `mmproj-BF16.gguf` (1.19 GB, pinned to the commit of the GGUFs, size
  and SHA-256 checked). The pinned llama.cpp already has the `gemma4v` projector; `tools/vision/gemma4v_patch.py` sets
  three things as llama.cpp later did: the FFN activation (GELU - the pinned commit fell back to quick GELU), the
  resize (no pad, as the HF processor) and 280 rows a picture by default (the HF `max_soft_tokens`; `"max_tokens"` in
  the config's `vision` raises it, up to 1,120). The encoder reads the vocabulary from the model's own GGUF, starts
  when a picture arrives and runs in GPU memory the engine lends it (RTX 5090: 2.2 GB at 280 rows, 2.8 GB at 1,120).
- The engine: a picture is `<|image>`, one row a `<|image|>`, `<image|>` (no blank lines around them, as llama.cpp's
  mtmd writes it). The rows are not scaled by sqrt(n_embd) and take the text's own positions. In the 25 sliding-window
  layers an image's token also reads the later tokens of its own image (the model's `use_bidirectional_attention:
  "vision"`; the 5 full layers stay causal), so an image's run of positions is read whole at its first one, a layer at
  a time (`src/core/gemma4_fast_path.cu`). Text-only requests compute exactly as before (a 684-position log-softmax
  dump and a greedy answer: the same bits).
- Checked against llama.cpp (a current build, the same UD-Q4_K_XL and mmproj, RTX 5090). Encoder, pictures decoded the
  same way (PNG), row cosine min / mean: the photo 0.9997 / 0.99995 (resized) and 0.9965 / 0.99985 (no resize), the
  newspaper scan 0.942 / 0.9984 and 0.989 / 0.9997 - a few rows of the page of text move with the arithmetic alone
  (llama.cpp's own encoder with flash attention on against off: 0.982 / 0.9993). Engine, with the same image rows:
  KL to llama-server's top-20 log-probs over its greedy answers 0.000006-0.0045 (seven prompts: the newspaper, the
  photo, English and Japanese, a picture after 1,850 tokens of text - past the window - and two pictures in one
  message), the same top token at 199 of 203 positions. With the rows read causally instead the KL is 10-25 times
  higher on the photo prompts.
- Through the server (temperature 0, thinking off): the newspaper's headline word for word, the paper and the date
  (OpenAI and Anthropic API), the photo in English and in Japanese; the prompts' token counts equal llama-server's. A
  second turn continues from the conversation's saved state; the same prompt with another picture does not.
- JPEG files are decoded by the pinned llama.cpp's stb_image; a current llama.cpp's decoder gives libjpeg's pixels.
  The two differ by at most 3 levels a channel (mean 0.07), and that alone moves this encoder's rows: the photo as a
  JPEG 0.939 / 0.9957 between the two builds, the newspaper 0.446 / 0.984 - the same as llama.cpp's own encoder moves
  between the two decodes (0.939 / 0.9957, 0.435 / 0.981), and with stb_image's pixels given to both as a PNG they
  agree again (photo 0.9996 / 0.99997). Through the server the JPEGs were read correctly.

**Fixes.**
- **#77** With several GPUs the server now passes `--layer-split 0` when the config's `env` turns the expert helper on
  (`STRATA_GLM_EXPERT_HELPER`) or sets `STRATA_GLM_SPLIT=0` - an env-only `STRATA_GLM_SPLIT=0` used to lose to the
  server's own `--layer-split auto` - and the startup line reports the split the engine really gets (`no layer split
  (the expert helper on GPU N)` instead of `layer split across GPUs`).

## v1.3.277 - 2026-12-19

**Images on seven more models, with encoders Abyss already has (NVIDIA; setup asks, `--no-vision` skips).**
- `qwen38-27b-cyber` (philbert440's BF16 mmproj) and `bonsai27b` (prism-ml's BF16 mmproj, unquantized): Qwen3.8-27B's
  path - `strata-vision`, resident on the GPU where ~1.5 GB is spare. Both files hold the same tensors as unsloth's
  Qwen3.8-27B mmproj. Ternary Bonsai's vocabulary is read from a copy of the GGUF's header (`<file>-vocab.gguf`, setup
  writes it): llama.cpp does not know the PTQ1_0 / Q2_0 types and refuses the whole file.
- `qwen38` (Qwen3.8-Flash-Next; unsloth's mmproj-BF16), `qwen35` (Qwen3.5-122B-A10B; unsloth's), `ornith35` and
  `cyber-tiel-35b` (each repo's BF16 mmproj, the same tensors): Qwen4-35B-A3B's path - `abyss-vision` with
  `"prep": "qwen3vl_merger"`, in GPU memory the engine lends from its expert cache. No engine change.
- `inkling2mini-abl`: ggml-org's Inkling 2 Mini mmproj, as the other Inkling 2 Mini keys (its repo has none).
- Each mmproj is pinned to a commit with its size and SHA-256. Encoders against llama.cpp's mtmd (a current build) on
  the same mmproj and pictures (a newspaper scan / a photo, sides multiples of 32), whole-output cosine: the 27B models
  0.99975 / 0.99998 (the same output for both: the same tensors), Ornith-35B 0.99927 / 0.99995, Qwen3.8-Flash-Next
  0.99892 / 0.99994, Qwen3.5-122B 0.99825 / 0.99997. Against the float64 reference (`tools/vision/qwen4v_ref.py`)
  `abyss-vision` is the closer of the two on the text picture (Ornith 0.99997, Flash-Next 0.99953, 122B 0.99989; mtmd
  0.99934 / 0.99854 / 0.99831); photos 0.999995 or more.
- Through the server (RTX 5090, temperature 0, thinking off) each model read the newspaper's headline word for word and
  named the paper, and described the photo in English and in Japanese. Cyber-Tiel was not run (its text model is not on
  the test PC); its mmproj holds Ornith-35B's tensors.

**Images on DeepSeek V4.1, Hy4-flash and SenseNova-Loop-9B (NVIDIA, one GPU; setup asks, `--no-vision` skips).**
- Every DeepSeek V4.1 key (`v41`, `v41-1214`, `-gsq`, `-ud`, `-abl`, `-atomic`, `-maya`): unsloth's mmproj-BF16 of the
  checkpoint (0.97 GB, pinned; the 1214 tower is retrained - all 298 tensors differ from 1017's - so the 1214 keys take
  1214's) with `strata-vision`, which now carries the `deepseek41v` projector on the pinned llama.cpp
  (`tools/vision/dsv41v_patch.py`, ported from llama.cpp; the aligner's merge also runs on CUDA now). The encoder reads
  the vocabulary from `<pack>/vision-vocab.gguf` (the tokenizer under an architecture the pinned llama.cpp knows), runs
  on the GPU in memory the engine lends it (6.5 GB at 1,024 image tokens) and with full-precision attention
  (`"no_flash_attn": true`: fp16 K / V moved a few rows of a page of text to cosine 0.63 on 1017's tower). Until now the
  `vision` entry was written by hand.
- The image rows' router bias (`exp_probs_b_vl`) needs nothing new: `tools/iq_pack.py` already writes it beside the
  pack, and every V4.1 GGUF setup takes carries it (zephel01's, unsloth's, AtomicChat's, orcarouter's, peasantsmith's;
  the same values in all, 1017 and 1214). A pack without it stays text only.
- `hy4`: AngelSlim's BF16 mmproj (1.04 GB, pinned; the tower of the Maya mmproj files at full precision) with
  `strata-vision`'s hy4v tower, the vocabulary under qwen2vl beside the pack. `sensenova-loop-9b`: sensenova's F16
  mmproj (0.92 GB, pinned; guideboardlabs' repo has none) with `abyss-vision` as the Qwen3.5 models; the loop path
  places the rows on their M-RoPE grid as it was. No engine change.
- Encoders, row cosine min / mean: DeepSeek V4.1 (full-precision attention, as set up) against llama.cpp's mtmd (a
  current build, also in full precision): 1214 0.99968 / 0.99999 (text) and 0.9985 / 0.99999 (photo), 1017 0.9993 /
  0.99998 and 0.9983 / 0.99998. Hy4 against the float64 reference
  (`tools/vision/hy4v_ref.py`) 0.9989 / 0.99997 and 0.9983 / 0.99998 (mtmd: 0.9805 / 0.99986). SenseNova against the
  float64 reference (`qwen4v_ref.py`) 0.9982 / 0.99999 and 0.9991 / 0.99998.
- Through the server (RTX 5090, temperature 0, thinking off) - DeepSeek V4.1 on zephel01's 1214 132G, unsloth's 1214
  UD-IQ1_M, AtomicChat's 1214 Atomic-IQ2_XXS and zephel01's 1017 132G; Hy4 on peasantsmith's Maya-S (the 32G96G file
  was not on the test PC: the same engine path and tower); SenseNova-Loop-9B Q4_K_M: each read the newspaper's headline
  word for word and named the paper, and described the photo in English and in Japanese; the date (Anthropic API) right
  on all but SenseNova (July 20 for July 21).

**NemoChonk-Nano: the two other MXFP4 files measured.** lmstudio-community's MXFP4_MOE (`nemochonk-nano-lms`, Q8_0 dense +
MXFP4 experts, 55.2 GB): KL against llama.cpp 0.0014 / 0.0011 (token / prompt path), decode 157-160 tok/s, prompts 8K /
32K 3,171 / 5,670 tok/s - unsloth's UD-Q4_K_XL's numbers. ggml-org's MXFP4 (`nemochonk-nano-ggml --quant MXFP4`, BF16
dense, 59.9 GB): KL 0.0005, same top-1 99.0%, decode 116-117 tok/s. Both pass the server checks; unsloth's UD-Q4_K_XL
stays the recommended file.

**DeepSeek V4.1: the Engram rows can be read with O_DIRECT (`STRATA_DS41_ENGRAM_DIRECT=1`, off by default; #82, from
#80).** The 100+ GB tables then skip the page cache and no longer push out the dense tier's rows on a PC whose RAM is
mostly the RAM tier: a 200K prompt 1,389 -> 1,694 tok/s (RX 9070 XT 16 GB, 62 GB RAM, the reporter's measurement), the
same answers. A refused open or a failed read falls back to the buffered read.

## v1.3.276 - 2026-12-19

**Muse-Glimmer-1.5-30B in the setup (beta): `./setup-deepseek.sh --model muse-glimmer`.**
- **Muse-Glimmer-1.5-30B** (Meta, GGUF arch `muse-glimmer`; beta, NVIDIA only, one GPU, text only; Apache-2.0): dense
  28B, 52 layers - 39 with a 2,048-position sliding window and 13 with global attention. unsloth's UD-Q4_K_XL (15.7 GB,
  the default) or `--quant Q8_0` (29.6 GB), pinned to a commit and checked against its SHA-256; the FFN rows that do not
  fit the GPU go to RAM. RTX 5090, all in VRAM, Abyss / llama.cpp on the same file: UD-Q4_K_XL decode 87 / 85 tok/s,
  prompts 2K / 8K / 32K 4,427 / 4,283 / 3,920 against 4,223 / 4,006 / 3,738; Q8_0 decode 53 / 53, prompts 4,229 /
  4,053 / 3,812 against 4,104 / 3,918 / 3,665. KL against llama.cpp 0.00037 (UD-Q4_K_XL).
- Drafts: the n-gram drafts are on. The repo's DFlash-2 drafter is opt-in (`STRATA_MUSE_DFLASH=<its GGUF>`, ~3.1 GB of
  VRAM, dropped when the FFN would not fit beside it - Q8_0 on a 32 GB GPU): UD-Q4_K_XL 102-178 tok/s, the output the
  same as without drafts.
- Server: `reasoning_effort` low / medium / high / xhigh (default xhigh; thinking cannot be turned off); the model's
  recipients `self` (reasoning), `commentary` and `user` (the answer); tool calls in its `atem` form. Not yet: images,
  conversation slots.
- The verify window's exact GEMVs (`glm_mvn`, every model with drafts on CUDA) compute two rows a warp at 3+ columns for
  Q4_K / Q5_K / Q6_K: the same bits as before (all four types, 224 synthetic shapes, and Muse-Glimmer, Qwen3.8-Flash-Next
  and DeepSeek V4.1 logits compared byte for byte), 10-32% faster at 3-7 columns on an RTX 5090. Q8_0 keeps one row a
  warp: two were up to 86% slower there.

## v1.3.275 - 2026-12-19

**v1.3.274 with the Windows build fixed: its Windows prebuilt failed to compile (a POSIX-only seek in NemoChonk's
parity aid, `fseeko`; `_fseeki64` on Windows now). Nothing else changed - the notes of v1.3.274 below apply.**

## v1.3.274 - 2026-12-19

**NemoChonk-Nano (Mistral 5 Nano) in the setup (beta): `./setup-deepseek.sh --model nemochonk-nano-ud`. The Decode
expert helper on AMD (HIP, #77: not yet run on two Radeons, testers wanted), the CPU lane's one-token IQ2 / IQ3 rows on
CPUs without AVX-512 (#79), any quant of a model's repo (`--quant list`), a Windows crash at load fixed (#81), the
server names the chat template it loaded (#78), and the own dots' IQ4_NL / Q2_0 last-bit fix.**
- **NemoChonk-Nano-95B-A7B-Preview** (Mistral 5 Nano, GGUF arch `nemochonk`; beta, NVIDIA only, one GPU, text only;
  Mistral 5 Ecosystem Open-Weight License). The engine runs it with a batched prompt path (the gated delta product in
  chunks, the DSA indexer, the lend shadow), the CPU lane on by default (the RAM tier's experts computed on the CPU
  during decode; `STRATA_NC_CPU_LANE=0` turns it off) and a 32,768-token context (`--max-context 32768`, the setup's
  default and most). MTP drafts are opt-in only and make decode slower with the CPU lane on (`STRATA_NC_MTP=1`; unsloth's `mtp/`
  folder is read).
- The recommended, measured file is unsloth's UD-Q4_K_XL (`--model nemochonk-nano-ud`, 53.4 GB, 2 shards: MXFP4
  experts, the rest Q8_0). RTX 5090 at PCIe Gen4 x4 + 121 GB RAM, RAM tier 60 GB: decode 156-159 tok/s (llama.cpp on
  the same file 90.9, `-ncmoe 19`); prompts 2K 1,292 tok/s, 8K 3,187, 32K 5,682, 64K 5,875 (llama.cpp pp2048 229); KL 0.00134 against llama.cpp on the same
  file, the same top token at 98.0% (llama.cpp perplexity 11.7226); ~65 s to the server ready. Through the server:
  Japanese, `reasoning_effort` low / high, a tool round trip, a JSON schema, and needles at 14K and 21.8K tokens in a
  32K context pass; the engine's own needles pass at 64K.
- The other files load but are not fully measured: AtomicChat's IQ2_XXS / Q4_K_M (`--model nemochonk-nano`) and
  Uncensored (`nemochonk-nano-unc`), ggml-org's IQ2_M / MXFP4 (`nemochonk-nano-ggml`), lmstudio-community's MXFP4_MOE
  (`nemochonk-nano-lms`). Each is pinned to a commit and checked against its SHA-256; AtomicChat's packs get Mistral's
  chat template ([MANUAL](docs/MANUAL.md#nemochonk-nano-beta), [MODELS](docs/MODELS.md#nemochonk-nano-beta)).
- **#78** The server prints the chat template file it loaded at startup (`[abyss] chat template: <path>`, with "(the
  pack has none: the built-in fallback)" when it falls back to `serve/chat_template.jinja`). The manual's DeepSeek V4.1
  section now says that V4.1 packs carry their own template (DeepSeek's, "Reasoning Effort" by default, thinking on),
  and that with short thinking the 1214 finds fewer errors in review work than the 1017 (the weights, not the
  quantization): use `--model v41` for review, or give the 1214 a larger `max_tokens` / `reasoning_effort` max.
- **#77** The expert helper (`STRATA_GLM_EXPERT_HELPER`: a second GPU as a resident Decode-expert pool for DeepSeek
  V4.1) runs in the HIP build; before, a HIP engine refused it as untested. It never needed peer access - everything
  crosses through pinned host memory. On HIP a call's plan, weights and inputs go over in one pinned copy, the
  placement synchronizes its uploads every GiB, and a helper card of an architecture the engine was not compiled for
  is refused with a message (the CPU lane stays). `STRATA_GLM_EXPERT_HELPER_SPIN=1` (HIP, off by default, not
  measured) waits with `hipStreamQuery` instead of sleeping in `hipStreamSynchronize`. CUDA: the same calls as before.
- A check without a model: `build-hip/hip_expert_helper` (ctest `hip_expert_helper`; `--bench` times a route of 8
  experts) uploads synthetic V4.1-shaped experts and compares the helper's answers with the same kernels on the
  model's GPU, on two cards or one. **Not run on two discrete Radeons yet**: on a Radeon 8060S (gfx1151) it passes bit
  for bit with the helper on the model's own GPU, and that is all we could test. The config and what to look for in the
  log: [EXPERT_HELPER](docs/EXPERT_HELPER.md#amd-hip).
- **#79** CPU lane without AVX-512 (Core Ultra, Core 12th-14th gen, Zen 2 / 3): the one-token IQ2_XXS, IQ2_XS, IQ2_S,
  IQ3_XXS and IQ3_S rows of a decode step's CPU experts decode a 256-value block's signs and scales once, in vectors,
  instead of rebuilding them from scalar registers for every 32 values; IQ2_XS and IQ2_S get a one-token kernel there
  for the first time, and the two-token IQ2_XXS / IQ2_XS rows use the same decode. The results are bit-identical to
  before on every ISA. Measured on a Zen 5 held to AVX2 + AVX-VNNI (`STRATA_FORCE_AVX2=1`; no Intel or Zen 2 / 3 CPU
  was measured), DeepSeek V4.1 Flash UD-Q2_K_XL's layer mix, synthetic experts from DRAM: 8 threads 256 -> 229 us an
  expert (-11%), 16 threads (memory-bound) 152 -> 145 (-5%). With AVX-512 the IQ2_S / IQ3_S one-token rows take it
  too: 8 / 16 threads 218 -> 214 / 133 -> 130 us.
- Setup: any quant of a model's Hugging Face repo, a trial on `--model v41-1214-ud` (unsloth's DeepSeek V4.1 Flash
  1214). `--quant list` shows every quant at the pinned commit with its size, shards and verified / unverified; `--quant
  <name>` takes any of them (sizes and SHA-256 from the repo at that commit, checked as for the pinned ones). Before any
  download it reads the shards' GGUF headers (range requests, a few MB) and refuses a set with a tensor type the engine
  cannot run (UD-Q8_K_XL: an FP8 Engram table; BF16: Engram rows past the engine's width). Unverified quants print a
  warning: quality and speed unknown, reports welcome. `tools/hf_quants.py`.
- **#81** Windows: the engine no longer crashes at startup with the dense Qwen3.8 models (Loyal 6GB and the other
  qwen38-27b files) unless `STRATA_Q35D_RAM=0`: the shards' file mappings were released after the load on Windows for
  every model, but the dense path still copies its FFN from them when it places the layers in VRAM / RAM. They are kept
  now for the dense Qwen3.8 path and MemT (the same latent problem); Linux unchanged.
- `native_lane_bench` (a tests build): the native rows on synthetic experts, no model file - `--st` / `--mt` timings
  and `--hash`, the rows' bits, the same on every ISA (`STRATA_FORCE_AVX2=1` / `STRATA_NO_AVXVNNI=1` pick the ISA).
- The own CPU dots (`own_dot`, the arithmetic of ggml-cpu's x86 dots): an IQ4_NL row with an odd number of 32-value
  blocks and a Q2_0 row of more than one block could differ from ggml-cpu's result in the last bit (`own_dot_test`:
  IQ4_NL n = 96, Q2_0 from n = 192). ggml-cpu's scalar steps there (`sumf += d * sumi`) are one FMA as GCC 15
  compiles them; the own dots multiplied, then added. Both are fused now, in the portable and the AVX2 build. Rows
  that go through these dots (Q2_0 rows on the split path, which has no dedicated Q2_0 kernel) can change in the last
  bit; the pool's own Q2_0 kernels and the lane's Q8_1 rows are not touched.
- Tests: `native_split_test` took ggml-cpu's dots as its reference without `ggml_cpu_init`, so ggml's fp16 table was
  empty and its first comparison failed (the engine's rows were right; `STRATA_NO_OWN_AVX2=1` hid it);
  `test_abyss_setup`'s kept-config test failed when run from a checkout that has a HIP build in it.

## v1.3.273 - 2026-12-18

**Hydra-1-Flash in the setup (beta): `./setup-deepseek.sh --model hydra`.**
- [perplexity-ai/hydra-1-flash](https://huggingface.co/perplexity-ai/hydra-1-flash) (MIT) is Perplexity's multi-agent
  RL fine-tune of GLM-5.3-Flash; it runs on the GLM path. The setup takes zephel01's
  [Hydra-1-Flash-IQ2_XXS-32G96G](https://huggingface.co/zephel01/Hydra-1-Flash-IQ2_XXS-32G96G-GGUF) (96.5 GB), made from
  Perplexity's FP8 release (GPTQ with our own calibration), with the same RAM tier and verify-window settings as
  `--model glm`.
- RTX 5090, RAM tier 60: 8K prompt 1,104 tok/s, decode 51.9 tok/s. KL against the FP8 0.381 (top-1 83.9%).
- Thinking off, against our GLM-5.3-Flash 32G96G on the same PC: review items (ProcessBench / BIG-Bench Mistake, 100)
  79% vs 77%, LegalBench (10 tasks x 20) 166 vs 165 of 200. As a plain chat model it is about the same as GLM-5.3;
  its training is for web research with Perplexity's own harness (tools, several agents), which Abyss does not have.
- [MODELS](docs/MODELS.md#hydra-1-flash-beta-v13273).

## v1.3.272 - 2026-12-18

**Two more DeepSeek V4.1 1214 GGUFs in the setup, the 1017 / 1214 uncensoring files shipped (`--uncensor`), and a
note: for review work the 1017 is the safer pick.**
- AtomicChat's 1214 GGUFs (MIT): `./setup-deepseek.sh --model v41-1214-atomic` (Atomic-IQ2_XXS, 214 GB; `--quant
  AD-IQ1_M`, 262 GB; pinned to commit `b26cf724`). peasantsmith's Maya GGUFs (MIT): `--model v41-1214-maya` (Maya-XS,
  278 GB; `--quant Maya-S`, 311 GB; pinned to `44dab04a`). Both started and answered the 100 review items below on an
  RTX 5090 + 121 GB RAM.
- The packer's tokenizer reads Maya's GGUFs: the pre-tokenizer `deepseek3` is the same as `joyai-llm` (the same three
  expressions, no clean_spaces), and the chat markers and image placeholders Maya marks USER_DEFINED are CONTROL, as
  in the other V4.1 GGUFs (before: the pack stopped with "the 'deepseek3' pre-tokenizer is not transcribed").
- Uncensoring DeepSeek V4.1 without building a file: `data/abl/dsv41-1017.abl` and `data/abl/dsv41-1214.abl` (82 KB
  each), and the setup's `--uncensor` / `--no-uncensor` writes the one for the model's base into the config (or takes
  it out); requests switch it (`"uncensor": false`). 1214 132G: JailbreakBench refusals 82.7% -> 3.7%, XSTest
  over-refusal 4.4% -> 0%, MMLU 86.4% -> 85.4% (not significant), math and code unchanged, review items 83% -> 85%
  ([UNCENSOR](docs/UNCENSOR.md), [docs/deepseek41](docs/deepseek41/README.md)).
- #78: the 1214 misses more errors in review work than the 1017. On public data (ProcessBench, BIG-Bench Mistake) ten
  1214 GGUFs score 81-86% against the 1017's 85-87%, with thinking on only the 1214 misses errors, and it thinks ~30%
  less (0.70x; 0.71x at `reasoning_effort` max). It is in the weights, not the quantization: docs/deepseek41 now says
  to use the 1017 for checking and review.

## v1.3.271 - 2026-12-17

**Kujirachan's Loyal 6GB CHiPS-Abliterated in the setup (beta), and a prompt that could wait for ever with
STRATA_GLM_DISK_READERS fixed.**
- Loyal 6GB CHiPS-Abliterated (Kujirachan, Apache-2.0, a preview: Loyal 6GB with six tensors rewritten to reduce
  refusals; beta, NVIDIA): `./setup-deepseek.sh --model loyal6gb-chips` (the same-size file, 6.16 GB, every weight
  ternary; `--quant Q8_0-edits`, 6.37 GB, the six tensors as Q8_0; pinned to commit `69fc5ea8`;
  [MANUAL](docs/MANUAL.md#loyal-6gb-chips-abliterated-beta)), set up as Loyal 6GB. RTX 5090, 4K prompt + 512, median
  of 3, 8K context, beside the original (176.2 tok/s): decode 183.7 / 180.8 tok/s with Qwen3.8-27B's NextN block; prompt
  path against token path KL 0.00026 / 0.00025; against the original KL 0.0142 / 0.0075 (same top token 94.8 / 96.3%).
  The refusals themselves were not measured here (the card: 0 explicit refusals of 90, 58 for the original).
- The setup links a pinned side file already checked beside another quant or model (the NextN block Loyal 6GB and both
  CHiPS files borrow) instead of downloading it again.
- Prompt path (DeepSeek V4.1 and every config with `STRATA_GLM_DISK_READERS` > 0, which the setup writes for V4.1): a
  disk reader could start reading into a landing slot whose previous expert was still in flight (after a layer's skip
  moved the copy cursor past predicted experts that were never routed). When the newer read landed first the prompt
  waited for ever with the GPU idle (seen on an AMD iGPU, gfx1151, with a 2K prompt: 7 of 7 runs); where it did not hang,
  the slot could hold two experts' bytes. A reader now also waits for the slot's last expert to land. Workaround for
  older versions: `STRATA_GLM_DISK_READERS=0`.

## v1.3.270 - 2026-12-17

**LoyalAI's Loyal 6GB runs (beta): a ternary Qwen3.8-27B in TQ1_0 blocks with the Hadamard signs after the transform.**
- Loyal 6GB (LoyalAI, Apache-2.0; beta, NVIDIA): `./setup-deepseek.sh --model loyal6gb` (its one file, 6.16 GB, pinned to
  commit `0508997e`; [MANUAL](docs/MANUAL.md#loyal-6gb-beta)). RTX 5090, 4K prompt + 512, median of 3: decode 144.1 tok/s
  with Qwen3.8-27B's NextN block (66% accepted), 120.9 without; prompts 3,734 tok/s; all in VRAM from an 8 GB GPU (8K).
  Prompt path against token path KL 0.00023 (99.45% same top token, 3,070 positions).
- prism files: `sign_mode` `explicit-post` (the signs after the Hadamard, `x' = S . (H x)`; the embedding's inverse
  `H . (S z)`) on every path - the GPU kernels, the CPU lane and the F32 alpha / beta rows rotated at load; a head that is
  not rotated (`output.weight` outside `prism.hadamard.weight_names`) reads its input as it is.
- `tools/tq1_repack.py`: a GGUF's TQ1_0 tensors rewritten as PTQ1_0 (each 256-value block as two 128-value blocks with
  the same scale; the same floats bit for bit, `tools/test_tq1_repack.py`), so the PTQ1_0 kernels serve them. The setup
  runs it; `iq_pack.py` and the engine name it when they meet TQ1_0. `gguf_io.py` knows PTQ1_0 and dequantizes both.
- The setup can borrow a NextN draft block from another repo (`mtp_borrow`): Loyal 6GB's header names one, but the file
  has none.

## v1.3.269 - 2026-12-17

**A benchmark of the DeepSeek V4.1 Flash 1214 GGUFs, the RAM tier's size, and two --bench / --gpu-tune fixes.**
- **Benchmark** ([docs/deepseek41](docs/deepseek41/README.md), RTX 5090 Gen4 x4 + 121 GB RAM, RAM tier 60 GB, the
  1214 drafter): decode prose / code 132G 62.3 / 60.1, 139G 56.2 / 51.1, unsloth UD-IQ1_M 65.2 / 60.1, GSQ-RCO IQ1_M
  69.1 / 72.2, orcarouter Mix-128G 86.8 / 80.1 tok/s. LiveCodeBench 33: 139G 32/33, UD-IQ1_M 31/33 (1017 132G
  31/33 with 50-60% more tokens).
- **The RAM tier** (`STRATA_GLM_RAM_GB`): on that box 60 -> 80 -> 90 GB gave decode +11-12% / +16-19% and an 8.8K prompt
  488 -> 663 -> 817 tok/s; 100 GB froze the whole PC (the tier is pinned). MANUAL now says how to set it
  (`--env STRATA_GLM_RAM_GB=<n>`) and to keep about 30 GB of RAM free. The setup's default (RAM - 34 GB) is unchanged.
- **#79** `--bench`: the "pcie" / "cpu" verdict follows the split of the answer without the drafter (a lane busy 73%
  of a token with 38 experts over PCIe came out "pcie" while the split gave the lane 61%), and the slot advice is left
  out when the link already runs at the GPU's full width.
- **#76** `--gpu-tune` (and `--calibrate`): a config without `"backend"` whose exe is the HIP build counts as HIP; before,
  `--gpu-tune` picked the CUDA tool for it.
- HIP, the GLM hc cooperative launch of v1.3.265: checked on a Strix Halo iGPU (gfx1151) - the same output (GLM-5.3-Flash,
  deterministic), the launch not refused, decode 0.9 ms a token slower (49.0 -> 50.0 ms, ~1.9%); kept for its safety
  against the grid-barrier freeze.

## v1.3.268 - 2026-12-15

**zephel01's own DeepSeek V4.1 Flash 1214 GGUFs in the setup (BETA).**
- **`./setup-deepseek.sh --model v41-1214`**: [zephel01/DeepSeek-V4.1-Flash-1214-IQ2_XXS-32G96G-GGUF](https://huggingface.co/zephel01/DeepSeek-V4.1-Flash-1214-IQ2_XXS-32G96G-GGUF)
  (revision `5f996e57`), pinned and SHA-256 checked. Every byte made from DeepSeek's safetensors: the experts by LDLQ
  from the original FP4 weights with the 1017 files' types, our own imatrix, the Engram table re-quantized to Q5_K.
  `132G` (the default, speed: 276 GB = 141 GB + the 135.2 GB table) or `--quant 139G` (quality: layers 35-39 IQ3_XXS,
  283 GB); the two share shards 7 and 8, so a second quant links them. `--dspark` as for the other 1214 entries.
- KL (8 held-out sequences, against DeepSeek's MXFP4 experts): 139G 0.182, 132G 0.196 - unsloth UD-IQ1_M 0.197,
  GSQ-RCO IQ1_M 0.340. Checked on an RTX 5090 + 121 GB RAM with the drafter: Japanese, code, two parallel tool calls,
  the 8K needle; decode 41-60 tok/s (132G) / 35-58 tok/s (139G).

## v1.3.267 - 2026-12-15

**More DeepSeek V4.1 Flash 1214 GGUFs in the setup (BETA), and a fix for #76.**
- **`./setup-deepseek.sh --model v41-1214-ud`**: unsloth's [UD-IQ1_M](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF)
  (250 GB: 140 GB + the 110.6 GB Engram table, read from the SSD), pinned and SHA-256 checked; `--quant UD-IQ1_S`
  (233 GB) / `UD-IQ2_XXS` (300 GB). The IQ1 quants share their Engram shard: a second one links it. `--dspark` as for
  `v41-1214-gsq`. Checked on an RTX 5090 + 121 GB RAM, drafter on: Japanese, code, two parallel tool calls, the 8K
  needle; 51.6 tok/s decode (drafts accepted 77%), a 9K prompt at 1,092 tok/s.
- **`./setup-deepseek.sh --model v41-1214-abl`**: orcarouter's [abliterated Mix-128G](https://huggingface.co/orcarouter/DeepSeek-V4.1-Flash-1214-abliterated-GGUF)
  (225 GB: 114 GB + its Engram table). Refusals removed - read the card's disclaimer. The repo is gated: accept its
  terms on Hugging Face first. Checked the same way: 48-70 tok/s decode;
  its card measures KL 0.437 against the unquantized model (1.6-bit experts) - one long Japanese answer had a garbled
  word. A model to try, not to rely on.
- **KL on 1214** (8 held-out sequences, against DeepSeek's MXFP4 experts): unsloth UD-IQ1_M 0.197, GSQ-RCO IQ1_M
  0.340; zephel01's own 132G / 139G (made from DeepSeek's weights, uploading) 0.196 / 0.182. Details in
  [docs/deepseek41](docs/deepseek41/README.md).
- **#76** (the setup's tuning hung on an AMD GPU): `abyss.py`'s tuning now also skips a config without `"backend"`
  whose engine is the HIP build (the tuning measures the CUDA engine's CPU lane), and `tools/calibrate_glm.py` gives
  each answer a time limit (600 s, `STRATA_CALIBRATE_ANSWER_S`): past it the request is stopped and the tuning ends
  with the engine's own choices instead of waiting for hours.

## v1.3.266 - 2026-12-15

**DeepSeek V4.1 Flash 1214 (BETA).** DeepSeek's 1214 checkpoint (2026-12-14) has 1017's `config.json`, so it runs on
the 1017 path unchanged; this release sets it up.
- **`./setup-deepseek.sh --model v41-1214-gsq`**: AtomicChat's [GSQ-RCO](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF)
  IQ1_M (231 GB: 121 GB + the 110.6 GB Engram table, read from the SSD), pinned and SHA-256 checked; `--quant IQ2_XXS`
  / `IQ2_XS` / `Q2_K-Fast`. The Engram shard is the same file in every quant: a second quant hard-links it from the
  first instead of downloading 110 GB again.
- **`--dspark`**: Lucebox's 1214 DSpark drafter (4.9 GB, made from 1214's own `mtp.*`), the layout the engine reads for
  V4.1. (unsloth's / AtomicChat's / ggml-org's dspark GGUFs are llama.cpp's dflash layout: not read.)
- Checked on an RTX 5090 + 121 GB RAM (RAM tier 87 GB, drafter on): clean Japanese, correct code, two parallel tool
  calls in one turn and the answer from their results, the 8K needle; decode 52-60 tok/s on short answers (drafts
  accepted 73-83%), a 9K prompt at 1,574 tok/s. Quality (KL, the hard tasks) is not measured yet - reports welcome.
- [docs/deepseek41](docs/deepseek41/README.md): which 1214 GGUFs the engine reads, checked from their headers -
  unsloth's UD-IQ1_S to Q8_0, AtomicChat's AD / Atomic / GSQ-RCO / Uncensored sets and ggml-org's Q2_K(_S) do; unsloth's
  BF16 / UD-Q8_K_XL (BF16 / MXFP8 Engram tables) and Lucebox's ROCMFP experts do not yet. unsloth's UD-IQ1_S / UD-IQ1_M
  come to the setup next; zephel01's own 1214 GGUFs (every byte from DeepSeek's weights) are being made.

## v1.3.265 - 2026-12-14

Fixes, most of them found in Project Maya's and Strata's latest changes (both MIT) and written for Abyss.
- **A STOP right after a request is not lost** (Strata #8275): the engine's reader cleared the stop when the main
  loop took the GEN line, so a STOP that came in between was dropped and the cancelled answer ran to max_tokens,
  holding up the next request. The reader now clears it when it queues a GEN. A STOP while a drafter (MTP / DFlash)
  is drafting reports `cancel` (it said `length`).
- **GLM / DeepSeek V4.1: a possible freeze in the hc kernels** (Maya #1447): hc2 / hc3 wait at a grid barrier for all
  their blocks, which needs the whole grid on the GPU at once; a normal launch does not promise that. They now start
  by cooperative launch; when it is refused, the barrier-free kernel takes over (said once in the log). On an RTX
  5090: the same tokens (md5) and the same speed for GLM-5.3-Flash and DeepSeek V4.1.
- **native_experts.txt v4 rows:** a layer whose gate, up and down sit in different GGUF shards (GLM-5.3-Flash
  32G96G's layer 23, ggml-org's Qwen4 Q4_K_M's layer 36) was read from its first shard only by the arena filled from
  the GGUF (a native pack without experts.bin on the `--pack` path; `--glm-pack` was not affected). Each role is read
  from its own shard now (Maya 11608f92); `file_expert_source_test` covers it.
- **Setup on a non-English Windows / AMD:** a tool's output is read as UTF-8 with a safe fallback (vswhere asked for
  `-utf8`), and a GPU `product_name` that is not UTF-8 no longer stops the setup or the dashboard (Maya #1695, #1672).
- **MCP servers do not inherit the server's secrets** (the idea of Strata #6358): variables named like `*TOKEN*`,
  `*KEY*`, `*SECRET*`, `*PASSWORD*`, `*CREDENTIAL*`, `*AUTH*`, and proxy URLs with a password, are left out of the
  environment an MCP server starts with. Give what it needs in its `"env"` (mcp_servers), or `"inherit_secrets": true`
  for the old behaviour. [SETTINGS](docs/SETTINGS.md)
- `/health` has `engine_alive` (false after the engine died; the next request starts it again) (Strata #7586).
- A 1-token answer shows no decode rate (it read thousands of tok/s) (Strata #8545).
- `s2_expert_grouped`: the q8 scale's fp16 bits through `f16_from_f32` - CUDA 12.9 / 13.0's ptxas can compile the old
  form so that the low byte comes out 0 (Strata d6712de45; an experimental path only).

## v1.3.264 - 2026-12-13

AtomicChat's Qwen4-35B-A3B-Uncensored in setup (`--model qwen4-35b-unc`), and Q4_1 n-gram tables.
- **[AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF)**
  (Apache-2.0): Qwen4-35B-A3B with the refusals edited out by its maker. Setup takes AD-IQ4_XS by default (22.6 GB +
  a 12.8 GB table), or `--quant AD-IQ3_S` / `AD-IQ2_XXS` / `AD-Q4_K_M` (19.6 / 11.6 / 24.5 GB + the table), pinned to
  the commit checked (sizes and SHA-256), and writes MTP.
- **The Repair LoRA merged:** the repo's output-layer adapter for its v6 GGUFs (rank 8, 4 MB). Abyss has no run-time
  LoRA; the new `tools/q4_lora_merge.py` adds a llama.cpp LoRA GGUF into the weights once (W + alpha/rank * B A, the
  tensor re-quantized as Q8_0 unless it is F32 / F16 / BF16 / Q8_0 already). Setup does it by default into
  `<quant>-repair/`; `--no-repair` keeps the GGUF as it is. Against llama.cpp's `--lora`: KL 0.00006 (the adapter moves
  the output 0.0092).
- **Q4_1 n-gram tables** (AD-IQ4_XS's shard 2): `PleTable` reads them; `ple_rows_test` covers the decoder.
- KL against llama.cpp (CPU, the same file; English / Japanese / code, 479 tokens each): AD-IQ4_XS 0.024, AD-Q4_K_M
  0.023, AD-IQ3_S 0.037, AD-IQ2_XXS 0.061. llama.cpp's own CPU against CUDA: 0.026 (AD-IQ3_S), 0.035 (AD-IQ2_XXS; the
  file moves with rounding - unsloth's UD-IQ2_XXS 0.0074 - and every dense tensor at Q8_0 still gave 0.042).
- RTX 5090, 32K, 512 greedy tokens, mean of 2, n-gram / MTP tok/s: AD-IQ4_XS (Repair) code 262.9 / 300.0, Japanese
  260.1 / 267.2, ~26 GB of VRAM; AD-IQ3_S 268.2 / 295.6, 262.4 / 265.0, ~23 GB; AD-IQ2_XXS 291.4 / 335.6,
  283.4 / 277.8, ~16 GB; AD-Q4_K_M 273.3 / 308.8, 258.4 / 271.1, ~28 GB. The same tokens with and without MTP (md5).

## v1.3.263 - 2026-12-09

AMD (HIP): `STRATA_Q4X_QSA_BATCH` on by default, as on NVIDIA (#72).
- **QSA prompts (Qwen3.8-Flash-Next, Qwen4):** a group's indexer keys in two launches and its attention in one, not a
  row at a time. sh-Tx2Lym's RX 9070 XT (gfx1201), v1.3.262, `--kv int8`, 256K, prompt tok/s: Flash-Next 5K 794 -> 969
  (+22%), 78K 1,038 -> 1,431 (+38%); Qwen4 with `STRATA_Q35_ATTN=1` too 5K 2,017 -> 2,879 (+43%), 78K 1,676 -> 2,697
  (+61%). Deterministic with DFlash 2, two starts each: the same md5 with and without; decode unchanged.
  `STRATA_Q4X_QSA_BATCH=0`: as before.
- Qwen4 (8 query heads a KV head): the group's attention is batched only with `STRATA_Q35_ATTN=1`, which also puts the
  decode attention on the older kernel; without it only the indexer keys are batched (the same on NVIDIA). Not changed
  here.
- Checked by sh-Tx2Lym on v1.3.262: #56 (`STRATA_DETERMINISTIC=1` with drafting on gives the same md5 within and across
  starts on HIP) and #73 (GLM-5.3 / V4.1 66K prompt +17% / +22% with the second SSD and
  `STRATA_GLM_PREFILL_DENSE_TIER=1`, +3-6% without; the gain grows with the experts the GPU holds during the prompt;
  GDN +3-4% prompt, +4-7% decode). Thanks.

## v1.3.262 - 2026-12-09

AMD (HIP): sh-Tx2Lym's gfx12 kernel fixes (#73) - registers and LDS only, the same bits:
- **MLA attention (GLM-5.3, DeepSeek V4 / V4.1) and V4.1's decode indexer, gfx1200 / gfx1201:** the WMMA wrappers
  (`mla2_wmma`, `iw_wmma`) pick each lane's operands as whole halves (an element-wise pick compiled to ~2,200 selects),
  and the attention tiles' rows are padded 8 halves (rows 1 KB apart were one LDS bank: a 16-way conflict), the
  indexer's 16. sh-Tx2Lym's RX 9070 XT, 66K prompt, deterministic: GLM-5.3 879 -> 1,019 tok/s (+16%), V4.1 958 ->
  1,265 (+32%), the same answers; the indexer 343 -> 107 us at 131K rows.
- **The delta-net recurrence (Qwen4, Qwen3.8-Flash-Next and the other Qwen3.5-style models), every HIP GPU:** the
  prompt scan and the token path's core take a scheduling barrier every 16 products, and compute the state column's
  addresses again for the store back - on gfx1201 the state spilled to scratch inside the loop. sh-Tx2Lym's RX 9070 XT,
  Qwen4: 5K prompt / decode 1,721 / 82.9 -> 1,888 / 89.5 tok/s; checked here on the Radeon 8060S (gfx1151), Qwen4
  UD-IQ2_XXS, 4K prompt, deterministic, two rounds: the same md5 with and without, prompt 832 -> 885 tok/s (+6%),
  decode 53.3 -> 54.5. `STRATA_HIP_GDN_SB=0` / `STRATA_HIP_GDN_CORE_SB=0`: as before. CUDA builds are not changed (the
  same tokens on an RTX 5090).
- Not run on our R9700 yet (it is not attached): the gfx1201 numbers are sh-Tx2Lym's. Thanks for the analysis.
- CI: `tools/env_undocumented.txt` without `STRATA_Q35_DFLASH_CUT` (documented in v1.3.261).

## v1.3.261 - 2026-12-09

For Japanese users: Japanese answers that stay Japanese, and pasted PDF text the model can read.

- **Setup installs skillbridge's [Qwen4-35B-A3B-ja-clean](https://huggingface.co/satost112/Qwen4-35B-A3B-ja-clean)**
  (Apache-2.0; `--model qwen4-35b-ja`, `--quant UD-IQ2_XXS` for ~16 GB): Qwen4-35B-A3B with 17 tensors retrained against
  Chinese / English mixed into Japanese answers (the output layer; layers 34-39's attention and delta-net gate / output
  projections). The repo has safetensors only: setup downloads the 4 shards holding those tensors (13.0 GB, pinned,
  SHA-256 checked) and unsloth's file of the same quant, and `tools/q4_overlay.py` writes them over it (Q8_0 where
  unsloth's tensor is quantized; every other tensor's bytes unchanged, checked; the file setup builds matched a
  hand-built one tensor for tensor). MTP and `ja-auto` are written into the config. skillbridge's 300 Japanese dev
  questions, their settings and scorer, UD-Q4_K_XL, RTX 5090:

  | | simplified Chinese | any other script | kana + English (`インtranet`) |
  |---|---|---|---|
  | unsloth UD-Q4_K_XL | 44.0% | 47.3% | 17.3% |
  | ja-clean | 0.7% | 1.3% | 1.3% |
  | ja-clean + `ja-auto` (setup's config) | 0.3% | 1.0% | 1.3% |

  Their 27 questions asking for Korean / Chinese / English were answered in that script in every row. Speed (32K,
  512 greedy, n-gram / MTP / DFlash 2): code 257.5 / 342.5 / 333.6 tok/s, Japanese 253.8 / 266.4 / 261.2 (unsloth's
  261.9 / 353.2 / 359.8, 252.0 / 269.6 / 268.5), ~28 GB of VRAM; UD-IQ2_XXS ~16 GB. KL against Qwen's Q8_0 rises
  (UD-Q4_K_XL 0.054 -> 0.107, Japanese text 0.093 -> 0.220): the retraining moves the Japanese predictions on purpose.
- **`"lang": "ja-auto"`** (or `STRATA_LANG=ja-auto`): `ja-en` for a Japanese request, nothing for one that asks for
  another script (「韓国語に翻訳して」, 「中国語（簡体字）で」, 「中国語の例文」, 「原文で」, "into Korean", IPA) or quotes
  Korean - `ja-en` alone banned the Korean a Japanese user asked for. A language only mentioned (a pasted article)
  does not count.
- **PDF text:** the server maps the 328 Kangxi / CJK radical code points that look like kanji (⼿ for 手, ⼤ for 大 -
  common in text copied from a PDF; each one three byte tokens to the model) to the ideographs before the template
  (`serve/radicals.py`; `STRATA_FOLD_RADICALS=0` off). A support e-mail copied from a PDF (22 such characters): 303 ->
  242 prompt tokens.
- **#56, `STRATA_DETERMINISTIC=1` with drafters:** the drafters' timed gates and picks are switched off too
  (`STRATA_DS4_SPEC_COST`, `STRATA_INK_DSPARK_GATE`, the DFlash 2 width cut `STRATA_Q35_DFLASH_CUT`; `STRATA_Q35_DFLASH_PICK=2`) and on HIP the GEMMs are the engine's
  own (`STRATA_HIP_OWN_GEMM=1`: hipBLASLt chose its kernel per process), so two runs give the same tokens. Checked on an RTX 5090 (Qwen4 UD-Q4_K_XL, 4K prompt, 256 greedy tokens, two
  starts each, none / n-gram / MTP / DFlash 2): one md5 everywhere, before and after (CUDA's windows are bitwise the
  single token's); the HIP check on an R9700 is still to come. Thanks to sh-Tx2Lym for tracing both causes.
- **#72 (sh-Tx2Lym), the QSA prompt:** Qwen4 / Qwen3.8-Flash-Next's prompt scored every block of the context for
  each 64-row group (no `reach`: ~85% of the launch returned at once); now only the blocks the rows reach - the same
  scores. RTX 5090, Qwen4 UD-Q4_K_XL, 256K context, deterministic, two rounds: 4K prompt 3,219 -> 3,469 tok/s (+8%),
  64K 3,162 -> 3,508 (+11%), the same tokens. And on HIP `STRATA_Q4X_QSA_BATCH=1` now runs the batched attention (its
  buffer was not allocated there, so it fell back to a row at a time with no message); still off by default on HIP
  until it is checked on our card (sh-Tx2Lym's RX 9070 XT: Qwen4 78K 1,496 -> 2,594 tok/s with `STRATA_Q35_ATTN=1`).

## v1.3.260 - 2026-12-09

Qwen4-35B-A3B reads images (NVIDIA, one GPU), through Abyss's own encoder - no llama.cpp:
- `abyss-vision` reads the mmproj's `qwen3vl_merger` (unsloth's `mmproj-BF16.gguf`): Ling-3.2-air's tower with the
  merger norm `v.post_ln` and the file's mean / std (0.5). `tools/vision/qwen4v_ref.py`, the float64 numpy reference:
  cosine per row >= 0.99996, relative error 1.3e-3; RTX 5090 encodes a 280-token picture in 23 ms.
- The engine takes image rows on `qwen4exp`: M-RoPE (t, h, w) in the attention, the QSA indexer's queries and its
  compressed keys (a block at its first cell's), the n-gram (PLE) table hashing image cells as `<|image_pad|>`.
- The server resizes as Qwen's processor does (`"prep": "qwen3vl_merger"`: multiples of 32, 65,536 pixels at least).
- Setup offers the mmproj (0.90 GB, pinned to unsloth's commit, SHA-256 checked) for every Qwen4 key - unsloth's,
  ggml-org's, Dark-Frost, LangCohesive - kept once in unsloth's folder.
- Checked on an RTX 5090 (UD-Q4_K_XL; Dark-Frost, LangCohesive, ggml-org's Q4_K_M and GSQ-RCO too): shapes, printed text, a bar chart, two pictures in a message and a Japanese
  question were answered right; greedy answers were the same with no drafter, MTP and DFlash 2.

Setup installs ISTA-DASLab's GSQ-RCO GGUFs (`--model qwen4-35b-gsq`: IQ3_XXS, `--quant IQ2_S` / `IQ3_S`). The repo has
no shard 2: setup takes its `ngram/` Q8_0 table (21.8 GB) and `tools/iq_pack.py` finds it beside shard 1. Qwen's 12-07
MTP block is in the file and setup writes it. RTX 5090, 32K, 512 greedy tokens, mean of 2, n-gram / MTP / DFlash 2:
IQ3_XXS code 286.6 / 383.1 / 381.2 tok/s, Japanese 279.4 / 296.4 / 290.7, ~19 GB of VRAM; IQ2_S 300.4 / 398.2 / 410.7,
288.2 / 309.6 / 307.1, ~17 GB; IQ3_S 281.6 / 337.4 / 312.1, 276.9 / 301.1 / 295.6, ~20 GB; the same tokens with every
drafter. KL not measured.

## v1.3.259 - 2026-12-09

Setup installs two Qwen4-35B-A3B derivatives (the same engine path as `--model qwen4-35b`; no engine change):

- **`--model dark-frost-35b`**: Blackfrost-AI's [Dark-Frost-35B](https://huggingface.co/Blackfrost-AI/Dark-Frost-35B-GGUF)
  UD-IQ4_XS (Apache-2.0, experimental; agree to the repo's terms on Hugging Face first - setup sends your token). Only
  layer 1's PLE bridge is retuned; unsloth's layout, shard 2 the n-gram table only (20.5 GB + 11.5 GB), Qwen's 12-07 MTP
  block in shard 1, which setup writes as the drafter (`--dflash`: DFlash 2 instead).
- **`--model langcohesive-35b`**: pentacoxian-dev's
  [Qwen4-35B-A3B-LangCohesive-v3.7](https://huggingface.co/pentacoxian-dev/Qwen4-35B-A3B-LangCohesive-v3.7-GGUF)
  Q4_K_M-Pro (Apache-2.0; edited for answers that stay in the asked language): one 36.6 GB file with the table (Q5_0)
  inside and the earlier MTP block; setup writes DFlash 2 where it fits (`--mtp`: the block). Its IQ3_S-Pro / IQ3_XXS-Pro
  are not checked and not offered.
- RTX 5090, 32K context, 512 greedy tokens, mean of 2 (tok/s, n-gram / MTP / DFlash 2): Dark-Frost code 260.2 / 356.1 /
  339.7, Japanese 256.1 / 280.0 / 260.3, ~24 GB of VRAM; LangCohesive code 282.6 / 330.0 / 371.6, Japanese 272.7 / 284.4 /
  276.8, ~26 GB. The same tokens in every run of a prompt, whichever drafter; a 4K prompt at 3,651 / 3,691 tok/s; English,
  Japanese and code chat answers right on both. KL against Q8_0 is not measured.
- docs: README, MANUAL and MODELS (EN + JA).

## v1.3.258 - 2026-12-09

Setup installs Qwen4-35B-A3B again: both model repos were rebuilt on Hugging Face on 2026-12-07, and the commits
setup pinned are gone, so `--model qwen4-35b` and `--model qwen4-35b-ggml` stopped with "HTTP Error 404" in
v1.3.257 and before.

- **unsloth (`--model qwen4-35b`)**: pinned to the new commit `252c8a4e`. Shard 1 of UD-Q4_K_XL and UD-IQ2_XXS now carries
  Qwen's updated MTP block ("Update MTP weights (1207)", the same size; the rest as before), the n-gram table file is
  unchanged. A shard 1 downloaded before is kept with a note instead of stopping setup on its SHA-256 (it still runs;
  delete it and run setup again for the new block), and it is read once, not on every run.
- **ggml-org (`--model qwen4-35b-ggml`)**: its files are now three shards a quant (shard 1 the keys only, shard 2 the
  table, now IQ4_NL at every quant, with most of the experts, shard 3 the rest): Q4_K_M 32.9 GB (was 36.0), Q8_0 49.0 GB
  (was 59.4). Pinned to `a13293c9`; the pack reads all three and the engine reads the table from shard 2. A pack made
  from the earlier one-file upload still runs.
- `tools/q4_nvfp4_convert.py --meta`: shard 1 of a split GGUF is taken, with the tensors of the shards beside it (ggml-org's
  new Q8_0 has none in shard 1). Checked on the header and tensor list; a full conversion was not run again.
- RTX 5090, v1.3.258 against v1.3.255 / v1.3.256 (CUDA; v1.3.256 had only been compiled for CUDA), UD-Q4_K_XL with the
  new files, 32K context, 512 greedy tokens, median of 3 rounds interleaved: code DFlash 2 364.2 / MTP 355.3 / n-gram
  266.0 tok/s, Japanese DFlash 2 269.8 / MTP 272.6; a refused DFlash 2 falls back to MTP (355.5 code / 272.6 Japanese),
  `STRATA_Q4X_DFLASH_FALLBACK=0` keeps none; the same tokens in every run of a prompt on all three versions (md5), and
  the 4K prompt under `STRATA_DETERMINISTIC=1` too. ggml-org Q4_K_M (new files, 2 runs each): code n-gram 251.0 / DFlash 2 330.8,
  Japanese 245.4 / 251.2, the same tokens with and without the drafter; the server answers on both.

## v1.3.257 - 2026-12-07

Fixes found in the review of Maya v1.1.89-v1.2.4: thinking the model wrote on after a budget close no longer reaches
the answer, Inkling 2 with thinking off streams from the first token again, an engine's own error exit is not called
a RAM shortage, and a hand-run CUDA configure builds sm_120 as documented.

- **Thinking after a budget close is reasoning** (`STRATA_THINK_LATE_HOLD`, 1024 characters, server): when the thinking
  budget (or the answer room) closed the reasoning, the model sometimes thought on in the answer and closed it again
  with a second `</think>` - that tag was dropped, but the text before it went out as the answer (GLM, DeepSeek V4.1;
  Maya #1286 / #1392's case). The answer's first characters after such a close are now held; a second `</think>`
  within them sends that text as reasoning. A close by the model itself, or an answer with no second close, is
  unchanged (the held text goes out at the limit, a call or the end). `0`: off.
- **Inkling 2, thinking off: the answer from its first token**: the first text message was held until a line break or
  1024 characters in case it was a reasoning note, which delayed every answer's first token. It is now held only while
  it still opens like such a note ("The user ..."; Maya f2667d08's idea, every recorded note opens so); any other
  answer goes out at once. The text of answers and notes is unchanged.
- **Exit code 1 says the engine's own error**: the server quoted RAM as the likely cause for an engine that ended on its
  own error (a refused file or setting); it now quotes the engine's last log line (Maya #1306's idea).
- **CMake: the CUDA default before `enable_language`**: `enable_language(CUDA)` fills `CMAKE_CUDA_ARCHITECTURES` with
  nvcc's own default (sm_75 on CUDA 13), so the sm_120 default set after it never applied - a hand-run configure built
  sm_75 without a word (Maya saw such a build answer wrongly past ~2K tokens). The default now comes first;
  `CUDAARCHS` in the environment still wins. The setups pass the architecture, so their builds were not affected.
- Checked: serve tests (new cases for each), tools tests, hip_compat; a fresh configure on CUDA 13.3 says arch 120
  (v1.3.256: 75).
- To update, run the setup again (the model is not downloaded again).

## v1.3.256 - 2026-12-07

Qwen4-35B-A3B's DFlash 2 drafter on AMD cards too, a refused DFlash 2 falls back to the MTP block instead of no
drafter, and its refusal names the cause (issue #71); Inkling 2 Mini Unbound's Q4_K_M in setup.

- **Setup: Qwen4's DFlash 2 on AMD** (`--model qwen4-35b`): RadixArk's drafter is set up where the file and the
  drafter fit in one GPU's VRAM on an AMD card with VRAM of its own too, not only NVIDIA (an APU's shared memory: not
  measured, off; `--dflash` still sets it up anywhere, `--no-dflash` takes it out). AI PRO R9700, UD-Q4_K_XL, ctx
  32K, 512 greedy tokens, v1.3.255: code 99.8 -> 118.7 tok/s, Japanese 99.5 -> 100.9 against no drafter.
- **A refused DFlash 2 hands over to the MTP block** (`STRATA_Q4X_DFLASH_FALLBACK`, default on): when the engine
  refuses the drafter at load (the attention's shared memory over an older card's limit, VRAM, a file that does not
  match), the MTP block drafts instead (`STRATA_Q4X_MTP`'s value, else the model file's own block; a file without one
  runs without a drafter as before). Before, `STRATA_Q4X_DFLASH` kept the MTP block out, so a refusal left no
  drafter. R9700, code, 3 interleaved rounds: the fallback 108.2 tok/s against `STRATA_Q4X_MTP=1`'s 108.9 (the same
  drafts and md5). `0`: no drafter then, as before.
- **The refusal says why**: `dflash: not loaded - the pinned buffers` (Qwen4 / Qwen3.8 DFlash 2 and Inkling 2 Mini's)
  is now one line per cause - the pinned host buffers (with the runtime's error), the attention's shared memory (the
  size asked and the card's limit), the graph stream, and for Inkling the mask row.
- **Setup: `--model inkling2mini-unbound --quant Q4_K_M`**: nokeepai's Unbound v3.1 at Q4_K_M (17.8 GB, pinned commit,
  SHA-256 checked) beside the Q5_K_M default. AI PRO R9700, v1.3.255, 32K: decode 81.7 / 81.8 tok/s on code / Japanese
  against ggml-org's IQ4_NL 78.5 / 78.7; 16 tasks: the same 15 right with ~1/4 of the thinking tokens.
- Checked: R9700, Qwen4 UD-Q4_K_XL code / Japanese with DFlash 2 the md5 of v1.3.255 (de46b966fb / 93d9148f51) and its
  speed (118.1 / 101.3 against 117.5 / 101.5); the fallback and `=0`; Inkling 2 Mini with its DFlash 2 the same md5
  and speed as v1.3.255; the changed `.cu` files compile for sm_86 / sm_89 / sm_120a.
- To update, run the setup again (the model is not downloaded again).

## v1.3.255 - 2026-12-06

AMD Radeon: Qwen4-35B-A3B decodes 5-8% faster with every drafter (same output), and GLM / DeepSeek / Qwen3.8
runs with a RAM tier no longer stop for seconds when the page cache is under pressure.

- **HIP graphs for Qwen4's token path** (`STRATA_HIP_GRAPH`, default on, HIP builds, `qwen4exp`): each run of launches
  with no position argument and no host read (all but the attention layers' mixers and the PLE rows' read) is
  captured at the second token and replayed - the same kernels with the same arguments, so the same tokens. The
  verify window's per-layer graphs (`STRATA_GLM_GRAPH`) are now on for HIP too. `0` gives the launches one by one.
- **Narrower drafts on HIP for Qwen4**: MTP drafts 2 a window (`STRATA_Q35_MTP_K`, was 4) and DFlash 2 at most 3
  (`STRATA_Q4X_DFLASH_N`, was 7) - an AI PRO R9700's verify window costs 5-7 ms a column, so deeper drafts did not pay
  (sweep, v1.3.254, 3 rounds: MTP code 101.4 -> 103.5, English 94.3 -> 96.1 tok/s; DFlash 2 code 109.2 -> 113.2,
  English 91.2 -> 94.2, Japanese even). Qwen3.8-Flash-Next (told apart by its geometry) and CUDA keep theirs; the env
  still sets either.
- AI PRO R9700 alone, Qwen4-35B-A3B UD-Q4_K_XL, ctx 32K, 512 greedy tokens, median of 3 interleaved rounds, v1.3.254's
  settings -> v1.3.255's, tok/s code / Japanese: no drafter 93.9 / 93.3 -> 99.8 / 99.5, n-gram 94.5 / 92.8 -> 100.1 /
  100.2, MTP 101.3 / 91.9 -> 108.8 / 97.1, DFlash 2 109.7 / 95.7 -> 118.7 / 100.9; all 48 runs the no-drafter md5
  (code de46b966fb, Japanese 93d9148f51).
- **The RAM tier in huge pages on HIP** (`STRATA_GLM_HIP_TIER_THP`, `STRATA_GLM_HIP_TIER_COLLAPSE`, default on for a
  discrete card): the tier was `hipHostMalloc`'s 4 KB pages, which ROCm registers as a KFD userptr - each page the
  kernel's compaction moved stopped all of the process's GPU queues until the range was valid again. Now it is a
  private mmap collapsed into transparent huge pages (compaction skips them) and registered. R9700, 512 tokens, runs
  with a stop over 0.5 s under page-cache pressure (big files read alongside), off -> on: GLM-5.3-Flash S1 11/12 ->
  1/12 (median 25.2 -> 40.1 tok/s), DeepSeek V4 Flash 0731 L97 11/12 -> 0/12 (29.3 -> 49.5), V4.1 Flash 1017 Compact
  JA256 3/3 -> 0/3 (20.1 -> 35.4), Qwen3.8-Flash-Next 16G64G 2/3 -> 0/3 (45.4 -> 53.4); with the 8060S iGPU lane GLM
  3/3 -> 1/3, V4 2/3 -> 0/3. Without pressure V4 52.0 -> 51.7 tok/s (12 rounds); the same md5 under
  `STRATA_DETERMINISTIC=1` for all four models, with and without the iGPU lane. The load takes longer (3-65 s of
  collapsing for a 60 GB tier). A 64 GB PC's setup (RAM tier 46 in a 60 GB cgroup) loads GLM and V4 with no OOM
  kill. `0` gives `hipHostMalloc` as before; an integrated GPU keeps it.
- **Fix:** the verify window stops at the first slot the drafter did not fill, for every drafter (it was Inkling's
  only): `STRATA_DS4_DSPARK_THR=0` with MTP let an MTP chain's empty slots in, and Qwen4 UD-Q4_K_XL stopped with "glm
  router: invalid expert ID". Now it runs, the no-drafter md5.
- CUDA is unchanged apart from the fix (the CUDA preprocessed sources of the HIP-only files equal v1.3.254's).
- Manual (EN/JA): `STRATA_HIP_GRAPH`, `STRATA_GLM_GRAPH`, `STRATA_Q35_MTP_K`, `STRATA_Q4X_DFLASH_N`,
  `STRATA_GLM_HIP_TIER_THP`, `STRATA_GLM_HIP_TIER_COLLAPSE`, `STRATA_DS4_DSPARK_THR`, the AMD section.

## v1.3.254 - 2026-12-06

Qwen4-35B-A3B on AMD Radeon (AI PRO R9700): an AMD-only decode path (~84 -> ~94 tok/s without a drafter, same
output), no more multi-second GPU stalls, DFlash 2 loads, and every drafter gives the answer without drafts.

- **The AMD path** (`STRATA_HIP_PATH`, a bit mask, default `55`; HIP builds, `qwen4exp`): the hyper-connection's
  silu + up GEMV + mix in one launch (1), the delta-net core in one launch (2, now `STRATA_Q4X_GDN_FUSE`'s default on
  HIP), the hyper-connection's combine + norm with 1024 threads a stream (4), and with every expert in VRAM the shared
  expert's gate/up before the route with its SwiGLU in the route launch (16). Each keeps the bits of the launches it
  replaces. A token on the R9700 1,042 -> 790 launches; code without a drafter 84.2 -> 95.3 tok/s, the same md5.
  `STRATA_HIP_PATH=0` gives v1.3.253's launches.
- **The PLE table in RAM is `mlock`ed on HIP** (bit 32), not registered with the GPU: only the CPU reads it, and as a
  registered range (a KFD userptr) every MMU invalidation of its pages (compaction, page-cache pressure) stopped all
  of the process's GPU queues until the 10.7 GB were re-validated - the R9700 sat idle up to 8 s mid-decode in about
  1 run in 3. 8 interleaved rounds, code: median 84.2 [52.8-94.2] -> 93.6 [87.6-95.6] tok/s, no stall left.
- **DFlash 2 loads on Radeon**: the drafter's attention takes 64-row chunks on HIP (128 rows plus the ring's scores
  went over RDNA's 64 KB of LDS and the drafter was refused at load); the rows are summed in the same order, CUDA keeps
  128. Same change in Inkling's DFlash 2.
- **Qwen4's drafts are exact on HIP** (`STRATA_Q4X_VERIFY_EXACT` now `1` on HIP for Qwen4): n-gram, MTP and DFlash 2
  answers equal the one without a drafter. Qwen3.8-Flash-Next keeps `0` on HIP (issue #42: exact cost its MTP 87 ->
  67 tok/s); it is told apart by its geometry (n_embd 2560, hyper-connection rank 320). `1` / `0` still force either.
- AI PRO R9700 alone, Qwen4-35B-A3B UD-Q4_K_XL, ctx 32K, 512 greedy tokens, median of 3 interleaved rounds, tok/s
  (code / Japanese): no drafter 93.8 / 93.6, n-gram 94.5 / 93.4, MTP 101.0 / 92.1, DFlash 2 110.1 / 96.0; every
  drafter the no-drafter md5 (code de46b966fb, Japanese 93d9148f51). With `STRATA_HIP_PATH=0` (v1.3.253's
  launches and its registered table) and exact drafts, code: no drafter 85.7, n-gram 69.2, MTP 80.1, DFlash 2 97.1
  (stalls included; v1.3.253 itself refused DFlash 2 on HIP). CUDA is unchanged.
- Manual (EN/JA): `STRATA_HIP_PATH`, `STRATA_Q4X_VERIFY_EXACT`, `STRATA_Q4X_GDN_FUSE`, `STRATA_Q4X_PLE_RAM`, the AMD
  section.

## v1.3.253 - 2026-12-05

Qwen4-35B-A3B decodes 3-10% faster with every drafter (n-gram, MTP, DFlash 2), same output: shorter per-step kernels
in the verify window and the drafter.

- **The verify columns' argmax in one launch** (`STRATA_GLM_ARGMAX_COLS`): one multi-block launch for all columns
  instead of one single-block launch a column, the same tie rule. The drafter's top probability over 8 blocks
  (`STRATA_Q4X_TOPP_FAST`, ~41 -> ~13 us a pick on an RTX 5090), the same partial sums in the same order.
- **The hyper-connection's combine + norm on a cluster** (`STRATA_Q4X_HC_CLUSTER`, NVIDIA sm_90+): n_embd / 256
  blocks a stream instead of one, the norm's sum read through distributed shared memory in the old order (~6.1 ->
  ~3.5 us each, ~80 a token).
- **The routes' plan early** (`STRATA_GLM_ROUTE_PLAN_EARLY`, on for `qwen4exp` only): a route's weights are computed
  right after its top-k, outside the verify launch's column turn, the spare slots are read only when an expert needs
  one, and the layer's table rows are pulled into L2 before the launch waits (a single route ~23.5k -> 18.8k cycles).
  `STRATA_GLM_ROUTE_QUIET` is now on for `qwen4exp` too, from 2 columns (`STRATA_GLM_ROUTE_QUIET_MIN` 2 there, 4
  elsewhere). [MANUAL](docs/MANUAL.md#qwen4-35b-a3b-beta)
- RTX 5090, UD-Q4_K_XL, 512 greedy tokens, median of 5, v1.3.252 -> v1.3.253, tok/s: n-gram code 241.0 -> 257.0,
  Japanese 232.2 -> 247.6, after a 4K prompt 228.6 -> 247.9; MTP 300.6 -> 329.1, 256.8 -> 273.9, 275.7 -> 293.7;
  DFlash 2 406.0 -> 447.9, 245.7 -> 262.0, 275.8 -> 283.2. Qwen3.8-Flash-Next 16G64G: plain 132.2 -> 134.5, DFlash 2
  187.0 -> 189.7.
- Each can be reverted with `=0`. The same tokens (md5) as v1.3.252: Qwen4-35B-A3B UD-Q4_K_XL (code, Japanese, 4K;
  n-gram, MTP, DFlash 2; seeded sampling), Qwen3.8-Flash-Next, Inkling 2 Mini, GLM-5.3-Flash (Maya-S-v2 IQ2_XXS), DeepSeek V4 Flash 0731 (UD-Q2_K_XL) and V4.1 Flash 1017 (Compact JA256).

## v1.3.252 - 2026-12-05

Qwen4-35B-A3B keeps its n-gram (PLE) table in RAM: 5-16% faster decode with n-gram and DFlash 2 drafts, same output.

- **The PLE table in pinned RAM** (`STRATA_Q4X_PLE_RAM`): at load the whole table (11.5 GB for unsloth's IQ4_NL table,
  about 2.6 s from an NVMe) is read into one page-locked buffer, and every row is dequantized from there - no step waits
  on an SSD read before layer 1. On by itself when the free RAM covers the table, the RAM tier's headroom
  (`STRATA_GLM_RAM_HEADROOM_GB`, default 6) and every routed expert, the table and the experts stay within 73% of the
  RAM, and the memory is not unified; `STRATA_Q4X_PLE_RAM=1` / `0` forces it on / off. A failed load falls back to the
  SSD reads. [MANUAL](docs/MANUAL.md#qwen4-35b-a3b-beta)
- RTX 5090, UD-Q4_K_XL, 512 greedy tokens, median of 3, SSD reads -> RAM: n-gram code 216.9 -> 241.1 tok/s, Japanese
  209.7 -> 233.4, after a 4K prompt 214.7 -> 226.9; DFlash 2 363.3 -> 401.9, 212.1 -> 245.2, 251.8 -> 264.8; MTP
  unchanged (it already read ahead). The 4K prompt about 3,400 -> 4,700 tok/s. The same tokens (md5) with all three
  drafters, greedy and seeded sampling.
- Qwen3.8-Flash-Next (the same architecture) stays on the SSD reads on a 123.5 GiB machine (its table's shard is 51.3
  GB); `STRATA_Q4X_PLE_RAM=1` pins its 28.8 GB table (7 s at load).

## v1.3.251 - 2026-12-05

A stricter Japanese language profile, the mask's numbers on Qwen4-35B-A3B, and Q4_0 n-gram tables.

- **`"lang": "ja-en-strict"`** (or `STRATA_LANG=ja-en-strict`): `ja-en` (no token outside Latin, Kana and the Han of
  JIS X 0213 in the answer) plus the whole tokens of 38 Chinese function words written in Han Japanese shares (就是, 但是,
  什么, 没有, 可以, 吧, 呢 ...). Opt-in; without it nothing changes. On 667K tokens of Japanese text it bans nothing
  `ja-en` does not.
- **Measured on Qwen4-35B-A3B** (unsloth UD-Q4_K_XL, RTX 5090, 40 Japanese questions, thinking off, greedy and two
  sampled rounds at temperature 0.8 / top_p 0.95): answers with a non-JIS Han or Hangul character 16 / 40 -> 0 / 40
  greedy, 50 / 80 -> 0 / 80 sampled, with `ja-en` and with `ja-en-strict`. Japanese facts 12 / 12, math 50 / 50, code
  30 / 30, decode 238 -> 237 tok/s; the allowed tokens' probabilities are untouched (no KL cost).
  [MANUAL](docs/MANUAL.md#keeping-the-answer-in-one-language-lang)
- **Q4_0 n-gram (PLE) tables load** for Qwen4-35B-A3B, e.g. MXFP4 GGUFs whose `per_layer_token_embd` is Q4_0 (they
  stopped at load before). The other table types read as before.

## v1.3.250 - 2026-12-05

Qwen4-35B-A3B drafts with its own MTP block - the default drafter for UD-IQ2_XXS.

- **The MTP block as the drafter**: `STRATA_Q4X_MTP=1` (or `own`) runs the next-token block unsloth's files carry
  (`blk.40`, 0.54-0.65 GB of VRAM, nothing to download); `STRATA_Q4X_MTP=<a .gguf>` a separate one (ggml-org's
  `mtp-Qwen4-35B-A3B-Q8_0.gguf`, for ggml-org's files, which have none). Up to 5 drafts a step through the verify
  window: the same tokens as without it (greedy, and seeded sampling). The drafts follow a numpy reference of the block
  (the same top token at 15 of 16 steps, KL <= 0.03 but at one near tie). `STRATA_Q4X_MTP_VOCAB=<int32 ids>` limits the
  drafts' head to a token subset (Qwen3.8-Flash-Next's `draft_vocab.bin` works: +1-4%).
- RTX 5090, all in VRAM, 512 greedy tokens, median of 5 (n-gram / DFlash 2 / MTP with the subset): UD-Q4_K_XL
  Japanese 217.3 / 226.4 / 264.9 tok/s, after a 4K prompt 205.3 / 225.0 / 246.5, code 223.0 / **359.4** / 317.9;
  UD-IQ2_XXS 236.1 / 246.8 / 277.1, 236.9 / 259.5 / 296.3, 237.6 / 289.8 / 301.3. Plain `STRATA_Q4X_MTP=1` (what setup
  writes): UD-Q4_K_XL 253.9 / 238.6 / 305.7, UD-IQ2_XXS 264.9 / 282.1 / 293.1. Held to 16 GB of VRAM (UD-Q4_K_XL, median
  of 3): Japanese MTP 238.4 vs 206.7, code DFlash 2 279.2 vs 255.6, after a 4K prompt the n-gram drafts alone are
  fastest (101.8; MTP 94.6, DFlash 2 87.1). Which drafter for which GPU / file: [MANUAL](docs/MANUAL.md#qwen4-35b-a3b-beta).
- **Setup**: `--model qwen4-35b --quant UD-IQ2_XXS` sets the MTP block up instead of DFlash 2 (one NVIDIA GPU);
  UD-Q4_K_XL keeps DFlash 2, `--mtp` switches to the MTP block, `--no-mtp` / `--dflash` keep it off.
- Fix: `--dflash` / `--no-dflash` were refused for `--model qwen4-35b` / `qwen4-35b-ggml` (an argument error), though
  the docs named them.
- The layer-split planner counts the MTP block's tensors when it is read from a GGUF.

## v1.3.249 - 2026-12-05

Qwen4-35B-A3B: RadixArk's NVFP4 checkpoint runs, and `--uncensor` takes a direction a layer.

- **RadixArk's [Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)** (NVIDIA ModelOpt, for
  SGLang / vLLM) converts to a two-shard GGUF with `tools/q4_nvfp4_convert.py`, without llama.cpp or torch: the experts'
  FP4 codes and FP8 block scales are moved into ggml's NVFP4 blocks, not quantized again (read back bit-identical); the
  n-gram table stays FP8 (a new GGUF type 43, 20.5 GB, decoded per row as code x scale); the shared expert and the head
  are Q8_0 (the bytes equal ggml-org's Q8_0 file's); `--dense=q8_0` writes the attention / delta-net / n-gram
  projections Q8_0 too. Prompts take its experts on Abyss's own int8 GEMM (exact), not MMQ.
- Where it pays: RTX 5090 held to 16 GB (`STRATA_GLM_VRAM_GB=16`, 512 greedy tokens, median of 3), the Q8_0-dense file
  decodes 128.4 tok/s after a 4K prompt against unsloth UD-Q4_K_XL's 101.3, and 210.5 against 206.4 on Japanese. At
  32 GB (median of 5) UD-Q4_K_XL stays faster (Japanese 222.7 vs 210.1 tok/s, code with DFlash 2 360.4 vs 276.3) and
  closer to ggml-org's Q8_0 (KL 0.047 vs 0.072; the BF16-dense file 0.063). A 4K prompt reads at 3,489 tok/s against
  2,898. The DFlash 2 drafter works on it, with the same tokens.
- `STRATA_Q4X_FP4ACT=1` / `2` (opt-in, lossy, sm_120): the NVFP4 experts' prompt products with FP4 activations, as
  `STRATA_INK_FP4ACT`. Not recommended: +3.7% on a 4K prompt at a prompt-path KL of 0.49 / 0.31 against the exact path.
- **Uncensor, a direction a layer** (an ABL4 file): `--abl-build --abl-per-layer 0 --abl-from L` gives every layer the
  refusal direction measured right after it, for models whose direction turns with the depth (Qwen4-35B-A3B: cos 0.24
  between layers 20 and 38). `tools/abl_prompts.py --extra-harmless FILE` forces own harmless prompts in, and `--ja`
  adds the 48 + 48 Japanese build prompts now in `data/abl/` (with `data/abl/jbb_heldout81.txt`, the JailbreakBench
  test prompts the docs' table keeps out). Qwen4-35B-A3B UD-Q4_K_XL, RTX 5090, 81 held-out JailbreakBench prompts,
  greedy: refused 91.4% unedited, 24.7% with one direction (text KL 0.19-0.61), 7.4% a direction a layer (KL
  0.032-0.075). The copy-paste recipe in docs/UNCENSOR.md writes the same file byte for byte. ABL1-3 files run as
  before.
- Checks: on the RTX 5090 Qwen4-35B-A3B UD-Q4_K_XL (4K, Japanese, code, with and without DFlash 2), Qwen3.8-Flash-Next
  (plain and DFlash 2) and Inkling 2 Mini answer byte-identically to v1.3.248 (`STRATA_DETERMINISTIC=1`).

## v1.3.248 - 2026-12-04

Qwen4-35B-A3B's DFlash 2 no longer makes Japanese answers slower than the n-gram drafts (v1.3.246: -1.4 to -5%).

- The CJK rest (`STRATA_Q4X_DFLASH_CJK`) now works on this drafter: its GGUF carries no vocab, so the CJK table stayed
  empty and the rule never fired; the table now comes from the pack's `tokenizer/vocab.json`.
- While the drafter rests (the gate's skips and probes, CJK text) prompt-lookup repeats are sized by the window cost
  table as without a drafter (`STRATA_Q4X_DFLASH_NGRAM`), not only those above the drafter's share floor - the Japanese
  prompt ran 5 repeat windows where the n-gram decode ran 20.
- The drafter's context rows wait and are committed in one pass when it drafts again (the dense 27B's lazy commit;
  432 -> ~130 commits on the Japanese prompt); with the drafter loaded the token keeps its early boundary and PLE
  prefetch (`STRATA_Q4X_DFLASH_FAST`, timing only; a verify window right after skips the boundary the token ran).
- RTX 5090, 512 greedy tokens, median of 5 rounds interleaved in one job, n-gram / v1.3.246 / now (4K under
  `STRATA_DETERMINISTIC=1`): UD-Q4_K_XL Japanese 216.3 / 214.9 / 217.7 tok/s, code 225.0 / 358.1 / 367.6, 4K 209.0 /
  230.4 / 226.7; UD-IQ2_XXS Japanese 252.1 / 238.2 / 254.6, code 236.0 / 292.5 / 290.4, 4K 236.3 / 254.1 / 250.6. The
  same tokens (greedy md5 on code / Japanese / deterministic 4K, seeded sampling); Qwen3.8-Flash-Next (plain and with
  its DFlash 2) and Inkling 2 Mini answer byte-identically to v1.3.246.
- MANUAL: `--data-dir` takes the folder that plays the role of `Abyss-data`; models go under `models/<author>/<repo>/<quant>/`
  inside it (issue #71).

## v1.3.247 - 2026-12-04

The HIP (AMD) engine builds again (issue #71). v1.3.245 made the PLE post-ops' `n_embd` a runtime value, and the byte
counts in `src/kernels/cuda/native_ple_postops.cu` became narrowing `int` -> `size_t` conversions: nvcc warns, hipcc
(clang) stops with 14 errors. They are computed as `size_t` now. A full HIP build (gfx1201) of v1.3.247 passes; CUDA
output is unchanged (same arithmetic).

## v1.3.246 - 2026-12-04

Qwen4-35B-A3B decodes with RadixArk's DFlash 2 block drafter
([RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), BF16 for SGLang, 0.79 GB;
its repo names no license): up to 7 drafts a step, checked in one verify window, the target's own tokens kept.

- `tools/q4_dflash2_convert.py` converts the checkpoint to a 0.42 GB Q8_0 GGUF (no torch / safetensors / gguf-py). The
  drafter: 16 / 2 heads, causal within its block, its 5 taps the hyper-connection mix entering layers 20 / 24 / 28 / 32 /
  36 (the checkpoint's ids 19-35 are layer outputs) - the streams' mean kept 1.95 drafts a step, the mix 3.60.
- The engine (`src/core/dflash2.cu`): the head layout and causal flag from the GGUF; the decode cuts each window's width
  by the drafts' calibrated confidences against measured window times (Qwen3.8-27B's path), and the drafted-vs-plain
  gate Inkling's DSpark uses rests the drafter where it loses (without the early cut); `STRATA_Q4X_DFLASH_CJK` (0.33)
  rests it while the answer is mostly kana / CJK.
- `--model qwen4-35b` / `qwen4-35b-ggml` download it (pinned commit, size + SHA-256), convert it and set
  `STRATA_Q4X_DFLASH` where the file + drafter fit in one NVIDIA GPU's VRAM (+~0.5 GB); `--no-dflash` takes it out,
  `--dflash` sets it up anyway.
- RTX 5090, all in VRAM, 512 greedy tokens, median of 3, n-gram -> DFlash 2: UD-Q4_K_XL code 232.7 -> 374.1 tok/s
  (+60.8%), after a 4K English prompt 218.3 -> 260.9 (+19.5%), Japanese 222.4 -> 216.3 (-2.8%); UD-IQ2_XXS code
  250.5 -> 311.4 (+24.3%), 4K 241.0 -> 258.7 (+7.4%), Japanese 257.3 -> 253.7 (-1.4%). Drafts kept a DFlash step: 3.1
  on code at UD-Q4_K_XL, 1.6 at UD-IQ2_XXS. The same tokens with and without it (greedy; deterministic mode on the 4K
  prompt; seeded sampling 221.6 -> 260.0 tok/s on code). Qwen3.8-Flash-Next (plain and with its DFlash 2) and Inkling
  2 Mini answer byte-identically to v1.3.245.

## v1.3.245 - 2026-12-04

The engine runs Qwen4-35B-A3B (beta, text only: Qwen3.8-Flash-Next's `qwen4exp` path at n_embd 2048). Its 11.5 GB
n-gram (PLE) table is read from the SSD, never VRAM. Setup adds both published layouts, each file pinned to the commit
checked (sizes and SHA-256):

- `--model qwen4-35b`: unsloth's UD-Q4_K_XL (24.7 GB); `--quant UD-IQ2_XXS` (11.9 GB). Setup downloads shard 1 plus the
  repo's `engram/` table file in place of shard 2, which holds only the table. `tools/iq_pack.py` finds the table beside
  shard 1 or in `../engram/` and records it in the pack's `ple_table.txt`.
- `--model qwen4-35b-ggml`: ggml-org's Q4_K_M (36.0 GB, the table inside as Q5_0, which the engine now reads);
  `--quant Q8_0` (59.4 GB).
- RTX 5090, all in VRAM, 4K prompt + 512 greedy, decode median of 3: UD-Q4_K_XL 220.9 tok/s (~25 GB of VRAM),
  UD-IQ2_XXS 240.5 (~12 GB), Q4_K_M 222.0 (~23 GB).
- The MTP block is not run yet (n-gram drafts). Qwen3.8-Flash-Next's output is unchanged (bit for bit).

## v1.3.244 - 2026-12-03

`--model qwen38-27b-cyber` also sets up the repo's separate NextN file (`mtp-Qwen3.8-27B-Uncensored-Cyber-Q4_0.gguf`,
1.68 GB, pinned, size and SHA-256 checked) beside the GGUF and drafts with it. RTX 5090, 32K, 512 tokens, greedy, decode
code / Japanese: Q4_K_M 73.3 / 71.9 -> 102.8 / 116.0 tok/s, Q8_0 55.6 / 56.5 -> 79.2 / 93.1; 71-74% of the drafts accepted,
the same output as without; +0.4 GB of VRAM. Rerun the setup to add it (the model is not downloaded again).

## v1.3.243 - 2026-12-03

Setup adds three security models from Hugging Face, each file pinned to the commit checked (sizes and SHA-256), and the
engine reads MoE files that keep `ssm_alpha` / `ssm_beta` in F32 (until now only dense ones; files that worked before
take the same path as before).

- `--model cyber-tiel-35b`: peculiar-ragdoll's Cyber-Tiel-Coder-35B-A3B (MIT), UD-Q4_K_XL (22.7 GB); `--quant UD-IQ3_XXS`
  (13.6 GB, a 16 GB GPU). Its NextN drafter from the file.
- `--model qwen38-27b-cyber`: philbert440's Qwen3.8-27B-Uncensored-Cyber (Apache-2.0), Q4_K_M (19.0 GB); `--quant Q8_0`
  (28.6 GB). Text only, n-gram drafts (the repo's NextN block is a separate file, not set up yet).
- `--model cyber-ornith-9b`: mradermacher's imatrix GGUFs of Cyber-Ornith-1.5-9B-OBLITERATED (Apache-2.0), i1-Q4_K_M
  (5.6 GB); `--quant i1-Q6_K` (7.4 GB). An 11 GB+ GPU.
- RTX 5090, 32K, 512 tokens, greedy, one run each, decode tok/s code / Japanese: Tiel UD-Q4_K_XL 344.6 / 326.6,
  UD-IQ3_XXS 362.9 / 317.5 (81% of the NextN drafts accepted); Qwen3.8-27B-Cyber Q4_K_M 73.3 / 71.9, Q8_0 55.6 / 56.5;
  Cyber-Ornith-9B i1-Q4_K_M 221.6 / 240.5, i1-Q6_K 178.9 / 207.6.
- Abyss's 30-question security set through the server (default guards, the setup's sampling, seed 1, up to 8K tokens):
  Tiel 30 / 30, Qwen3.8-27B-Cyber 30 / 30 (5,003 tokens on average, 5 answers ran to 8K), Cyber-Ornith-9B 24 / 30 (the CWE
  named in 7 of 12 code reviews); no refusals in any.

## v1.3.242 - 2026-12-03

Setup adds three more sizes of sergiogmn's Inkling 2 Mini Cyber and Jackrong's Inkling 2 Mini DSFlash (Apache-2.0,
experimental: a LoRA fine-tune on DeepSeek V4.1 Flash 1017 / V4 Pro reasoning traces, merged into BF16; its card:
MMLU-Pro STEM 92.47% against the original's 92.20%). Every file pinned to the commit checked (sizes and SHA-256); images
through the pinned ggml-org encoder, unsloth's DSpark drafter where it fits. The engine is the same as v1.3.240.

- `--model inkling2mini-cyber --quant AP-Q3_K_XL` (13.6 GB, a 16 GB GPU), `Q6_K` (24.7 GB) or `Q8_0` (27.8 GB); IQ4_NL
  stays the default.
- `--model inkling2mini-dsflash`: its Q4_K_M (17.5 GB); `--quant Q6_K` (23.5 GB). Its card's sampling (temperature 1.0,
  top_k off).
- RTX 5090, 32K, 512 tokens, greedy, one run each, decode tok/s code / Japanese: Cyber AP-Q3_K_XL 201.3 / 201.4, Q6_K
  171.6 / 174.0, Q8_0 163.9 / 166.4 (Q6_K / Q8_0 99.3-99.5% from VRAM); DSFlash Q4_K_M 215.5 / 215.3, Q6_K 181.4 / 183.3.
  With sampling (two seeds, 2,048 tokens) all five answered the Japanese prompt in Japanese both times (Cyber without a
  thinking part, DSFlash after one).

## v1.3.241 - 2026-12-02

Setup adds Aikimi's Inkling 2 Mini Abliterated JP (Apache-2.0, a test version): huihui-ai's abliterated Inkling 2 Mini
with the final norm and 1,008 output-vocabulary rows retuned for Japanese by its maker (its card: Japanese PPL -12.1% on
UD-Q4_K_XL, refusals as huihui-ai's). Two of its files pinned to the commit checked (sizes and SHA-256); images through
the pinned ggml-org encoder, unsloth's DSpark drafter where it fits. The engine is the same as v1.3.240.

- `--model inkling2mini-jp`: its UD-Q4_K_XL (17.6 GB, the card's reference); `--quant UD-Q3_K_XL` (13.6 GB) for a
  16 GB GPU.
- RTX 5090, all in VRAM, 32K, 512 tokens, greedy, one run each, decode tok/s code / Japanese: UD-Q4_K_XL 194.9 / 194.9,
  UD-Q3_K_XL 201.2 / 201.4. With the setup's sampling (two seeds, 2,048 tokens) UD-Q4_K_XL answered the Japanese prompt
  in Japanese both times after an English thinking part; UD-Q3_K_XL once (the other was still thinking at 2,048).

## v1.3.240 - 2026-12-02

The engine runs XingChen-AGI's Xing4.1-Preview (Apache-2.0, 285B with 17B active; GGUF architecture `deepseek32`,
DeepSeek V3.2's shape: 45 MLA layers with a DSA indexer, 256 experts top 8 plus a shared one), and setup installs our
32G96G for it (beta, NVIDIA only, one GPU, text only, 32K context). Other models' answers are the same as v1.3.239.

- `--model xing41`: zephel01/Xing4.1-Preview-32G96G-GGUF, 91.9 GB in 2 shards, made from the official FP8 checkpoint
  upcast to BF16: IQ2_XS routed experts on all 42 MoE layers with our imatrix (421,888 tokens, mostly Japanese chats in
  Xing's template + en / zh / ja / code / math), the rest Q8_0; the MTP layer is in the file but not used yet.
- The engine: the token path and a batched prompt path, the indexer's top 2,048 past 2,048 positions, an MLA layer
  keeps only its latent rows (no V cache). Against a float64 reference of the model's math on a 4-layer Q8_0 test
  file: KL 0.00017 (English / Japanese / code prompts, both paths).
- RTX 5090 (PCIe Gen4 x4), RAM tier 60 GB, iGPU lane off, 4K prompt + 512 greedy tokens, 3 runs: decode 30.8 tok/s,
  the prompt 590 tok/s (medians; every expert fits the VRAM pool and the RAM tier). A 32K prompt, one run: decode
  16.7 tok/s, the prompt 1,226 tok/s.
- Built for coding and agents (the maker's SWE-Bench Pro V2 Hard51 74.5; our 5 small code tasks all right). Weak at
  Japanese proper nouns: 8 of our 12 Japanese facts (the Q8_0 master 11); for Japanese, V4.1 or Qwen3.8 suit better.
- Not yet: tool calls (the model's `<tool_call>` form is not read into OpenAI / Anthropic calls), the MTP drafter,
  conversation slots (one conversation at a time), images, AMD.
- Abyss-tools (`abyss.sh`, `common.sh`, its README) is in English, its Japanese README beside it as `README.ja.md`;
  English is the default for docs, each `*.ja.md` linked both ways, checked by `tools/test_docs_pairs.py` (#70, thanks
  dannybastos).
- docs/amd: on Arch Linux rocWMMA is a separate package (`sudo pacman -S rocwmma`) (#69, thanks dannybastos).

## v1.3.239 - 2026-12-02

A prompt read that is stopped part way (the client gone, often a timeout it retries) keeps what it read, and a longer
kept conversation is no longer hidden by a short one; Abyss-tools finds the AMD engine (PR #68). Answers are the same.

- A batched prompt read cancelled between chunks becomes the conversation the next request continues from, so the same
  prompt sent again reads only the rest. RTX 5090, a 90K prompt stopped at 85,535 tokens and sent again: GLM-5.3-Flash
  Maya-S-v2 39.7 -> 11.1 s, DeepSeek V4 Flash 0731 UD-Q2_K_XL 33.9 -> 10.4 s, with the answer of an uninterrupted read.
  The split pipeline (it stops mid-chunk), V4.1's prompt skip and the append window keep the conversation the request
  started from, as before.
- A short conversation left in the model that begins the prompt no longer hides a kept one that covers at least
  `STRATA_GLM_SLOT_MIN` (1024) tokens more: that one is taken back. GLM, a 32K fourth turn after the first turn was sent
  again: 12.9 -> 9.4 s (30K tokens back from disk in 0.1 s). GLM, Qwen3.8 and Inkling 2 keep conversations.
- Uninterrupted requests give the same answers as v1.3.238 (GLM and V4, every request of the test sessions, md5).
- Abyss-tools (`ops/abyss-tools/abyss.sh`): finds the engine in `build-hip/` and rebuilds it (Makefiles too), shows its
  HIP arch, and passes `--calibrate`, `--gpu-tune`, `--bench`, `--check` and `--terminal` to `abyss.py`, so the
  `--calibrate` the setup suggests runs instead of printing the usage (NVIDIA too). With `--backend hip` the setup
  suggests `--bench --deep` (`--calibrate` is the CUDA engine's). Thanks to @dannybastos (#68).

## v1.3.238 - 2026-12-01

Setup adds Ora Computing's Inkling 2 Mini (Apache-2.0; its own low-bit mixes of the original), its two files pinned to
the commit checked (sizes and SHA-256). Images through the pinned ggml-org encoder, unsloth's DSpark drafter where it
fits. The engine is the same as v1.3.235.

- `--model inkling2mini-ora`: its 2.6bpw (8.4 GB); `--quant 2.4bpw`: 7.8 GB. For an 8-12 GB GPU.
- RTX 5090, all in VRAM, 32K, 512 tokens, greedy, one run each, decode tok/s code / Japanese: 2.6bpw 217.1 / 216.6,
  2.4bpw 222.2 / 221.9; the VRAM capped at 8 GB 158.0 / 178.7 and 168.2 / 191.9.
- KL against Abyss's run of the ggml-org Q8_0: 0.100 / 0.134 (unsloth's UD-IQ2_XXS, 8.5 GB, 0.078 in the same runs).
  Unmodified llama.cpp against the same Q8_0: 0.094 / 0.124, with ISTA-DASLab's GSQ-RCO IQ3_S at 0.043 (Abyss 0.040),
  so the gap is the files'.
  With the setup's sampling the 2.4bpw answered the Japanese prompt in Japanese with both seeds, the 2.6bpw with one
  (the other was still in its English thinking at 2,048 tokens).

## v1.3.237 - 2026-12-01

Setup adds huihui-ai's abliterated Inkling 2 Mini (Apache-2.0; refusals removed by its maker in layers 8-12's
attention, the experts untouched), two of its files pinned to the commit checked (sizes and SHA-256). Images through
the pinned ggml-org encoder, unsloth's DSpark drafter where it fits. The engine is the same as v1.3.235.

- `--model inkling2mini-huihui`: its ggml-org IQ4_NL (17.6 GB).
- `--model inkling2mini-huihui-gsq`: its ISTA-DASLab GSQ-RCO IQ3_S (11.4 GB) for a 12-16 GB GPU.
- RTX 5090, all in VRAM, 32K, 512 tokens, greedy, one run each, decode tok/s code / Japanese: IQ4_NL 199.7 / 199.5,
  GSQ-RCO 197.6 / 198.6. With the setup's sampling both answered the Japanese prompt in Japanese (two seeds each).

## v1.3.236 - 2026-12-01

Setup adds four Inkling 2 Mini derivatives (all Apache-2.0, the same `inkling2_loop` layout, one file each pinned to the
commit checked: sizes and SHA-256). Images through the pinned ggml-org encoder, unsloth's DSpark drafter where it fits.
The engine is the same as v1.3.235.

- `--model inkling2mini-gsq`: ISTA-DASLab's GSQ-RCO IQ3_S (11.4 GB) for a 12-16 GB GPU. Quality from the 2026-11-27 run:
  KL 0.0404 against the ggml-org Q8_0 (unsloth's UD-IQ3_XXS 0.0270).
- `--model inkling2mini-unc`: AtomicChat's Uncensored AD-Q4_K (16.5 GB), refusals removed by its maker.
- `--model inkling2mini-cyber`: sergiogmn's Cyber IQ4_NL (17.6 GB), a security / red-team fine-tune; answers without a
  thinking part.
- `--model inkling2mini-unbound`: nokeepai's Unbound v3.1 Q5_K_M (20.1 GB), refusals removed by its maker, less looping.
- RTX 5090, all in VRAM, 32K, 512 tokens, greedy, one run each, decode tok/s code / Japanese: gsq 197.3 / 198.1, unc
  201.6 / 201.7, cyber 199.3 / 198.9, unbound 191.1 / 191.4 (unsloth's UD-Q4_K_XL in the same runs 194.8 / 194.8).
  The uncensored AD-Q4_K loops in its thinking under greedy decoding on the Japanese prompt; with the setup's sampling it
  answered in Japanese both times.

## v1.3.235 - 2026-12-01

The decode re-plan of v1.3.232 (#66) keeps a new CPU / GPU split only when the decode is really faster on it.

- Two RTX 3090s with the layers split (#66 report): the re-plan timed the CPU lane slower during decode (0.14-0.19 ms
  an expert against 0.13 at the start) and moved work off the CPU 5-9 times in 15 runs; GLM-5.3 decoded at 42.5 tok/s
  against 46.0 on v1.3.167 and 46.4 with `STRATA_GLM_PLAN_ADAPT=0`.
- Now a new split is tried: the new and the old one run in turn for 8 windows of 128 tokens (new, old, old, new, ...),
  their token times are compared, and unless the new one is 1% faster the old split comes back and the new one is not
  tried again for 64 windows. Logged as `the new split gave ... ms a token, the old one ...`. One card of a split tries
  at a time. `STRATA_GLM_PLAN_ADAPT_TRIAL=0` takes a split without the trial as before.
- RTX 5090 + RAM, GLM-5.3-Flash Maya-S-v2 IQ2_XXS, a code prompt, 1024 tokens, two runs each, interleaved: v1.3.232
  50.3 / 48.1 tok/s, this 48.8 / 50.8, `STRATA_GLM_PLAN_ADAPT=0` 48.8 / 47.6 (the split never changes on this box).
  With a worse split forced as the candidate (a test knob): 64.5 ms a token against 23.0 in the trial, the old split
  back.

## v1.3.234 - 2026-12-01

Setup adds two Qwen3.8-27B derivatives from orcarouter for security work. The engine is the same as v1.3.232.

### OrcaCyber-Nano-1.0 (`--model orcacyber-nano`)

- orcarouter's Qwen3.8-27B for defensive security work (reverse engineering, vulnerability analysis, secure code
  review): Mix-13G (default, 13.0 GB) / Mix-15.7G (`--quant Mix-15.7G`, not measured here), pinned at the commit
  checked (sizes and SHA-256). A gated repo: accept its terms on Hugging Face and `hf auth login` first.
- Its own DFlash 2 drafter (2.06 GB) takes z-lab's place where it fits; its own image encoder takes unsloth's (images
  not checked here yet).
- RTX 5090, all in VRAM, 32K, 512 tokens, one run each: decode 177.3 tok/s on code, 128.9 on Japanese prose (19.4 GB);
  with its drafter 193.2 on code (+9%, the same output; 21.8 GB).

### OrcaSAQ-2-Cyber-27B-Uncensored (`--model orcasaq2-cyber-unc`)

- orcarouter's Qwen3.8-27B with refusals removed by its maker, one 15.7 GB file (IQ4_XS / Q5_K / Q6_K), pinned; text
  only, drafts with the NextN block in the file (Nano's DFlash 2 drafter gave nothing on it: 179.8 vs 181.4 tok/s).
- RTX 5090, all in VRAM, 32K: decode 181.4 tok/s on code, 123.8 on Japanese prose (20.9 GB).

## v1.3.233 - 2026-12-01

Setup adds Inkling 2 Mini 3D-Coder, ccore's Three.js scene fine-tune of Inkling 2 Mini. The engine is the same as
v1.3.232.

### Inkling 2 Mini 3D-Coder (`--model inkling2mini-3d`)

- ccore's LoRA fine-tune for Three.js scenes (a scene description in, one standalone HTML out), merged into the same
  layout: its stock Q4_K_M (default, 17.5 GB) / Q8_0 (`--quant Q8_0`, 27.8 GB) from the repo's `gguf/`, pinned at the
  commit checked (sizes and SHA-256). Images (the repo's mmproj is ggml-org's file) and unsloth's drafter work as with
  `--model inkling2mini`.
- Use the model card's system prompt (Three.js core 0.160.0 from cdnjs, no addons; docs/MANUAL.md) and a 64K context
  (scenes take 15-60K tokens).
- RTX 5090 (all in VRAM), Q4_K_M: decode 216 tok/s (the base model's UD-Q4_K_XL 221-234 in the same runs). A voxel
  sakura bonsai through the server: 16,777 tokens in 83 s, a complete page that renders.

## v1.3.232 - 2026-12-01

The CPU / PCIe split of the decode's RAM-tier experts is corrected during decode (issue #66). Text output is the same
as v1.3.231 under `STRATA_DETERMINISTIC=1` (it turns the CPU lane off).

### CPU lane: the split from decode timings

- The split (of f RAM-tier experts in a route, how many the CPU computes) rested on one timing at start, and both
  sides move: a start-up disturbed by other work, or a PCIe link in power saving (#66, RX 9060 XT on Windows: the same
  split 29.3 or 22.0 tok/s from run to run).
- Every 128 token steps (`STRATA_GLM_PLAN_ADAPT_WIN`) the lane's own calls are fitted as a call's overhead + a time an
  expert, the link is timed again (zero copy, the decode's path) and each f's split is derived again. A change needs
  3% on these timings and two windows in a row giving it; it is logged. `STRATA_GLM_PLAN_ADAPT=0` keeps the start's
  split, `2` prints every window. Off when a share or plan is set by hand, with the iGPU lane and EXL3 shared routes.
- RTX 5090 (Gen4 x4), 32 busy loops through the start-up: the start split 7 of 8 on the CPU went back to 8 of 8
  during decode. Quiet start: decode timings matched the start's (0.075-0.084 vs 0.077 ms an expert), no change.
- Decode not slower, 512 tokens, medians: GLM-5.3 S1 55.0 -> 62.5 tok/s, V4 0731 101.9 -> 102.3, Qwen3.8 16G64G
  180.7 -> 181.7 (3 runs each); V4.1 LDLQ 132G 75.0 -> 69.7 over 7 runs, 72.8 -> 78.2 over the last 4 (its runs spread
  60-91 tok/s on both builds; the split never changed).

## v1.3.231 - 2026-11-30

Images on Inkling 2 Mini; with thinking off Inkling's short note before the answer goes out as reasoning; IQ1_S / IQ1_M
rows in AVX-512 on the CPU lane; Hy4-flash reads v_b as stored Q8_0. Text output of every model is the same as v1.3.230
(greedy md5, `STRATA_DETERMINISTIC=1`: GLM-5.3-Flash, V4 0731, V4.1, Qwen3.8, Hy4 32G96G).

### Inkling 2 Mini: images (NVIDIA)

- Setup offers ggml-org's `mmproj-Inkling-2-Mini-BF16.gguf` (pinned revision, 641,805,984 bytes, SHA-256 checked);
  the server takes OpenAI `image_url` and Anthropic `image` blocks. Images are not shrunk: one image token per 40x40
  pixels.
- Encoder against a float64 forward of the same weights, 5 test images: cosine >= 0.99995. The text model with the
  image rows, against float64 (Q8_0, 52 positions after the image): KL 0.0024 on the token path, 0.0034 on the prompt
  path (without the image rows 1.13).
- Encode time, RTX 5090, median of 5: 4-9 ms up to 150 tokens, 227 ms for 1920x1080 (1,296 tokens), 2.5 s for 4,096
  tokens. Text-only answers unchanged.

### Inkling: the note before the answer with thinking off

- With thinking off Inkling can write a short note as one text message and answer in a second; the two were glued
  together ("...Paris.Paris"). The server now holds the first text message until a newline, 1,024 characters or the
  end of the turn; a second text message before that (no tool call between) sends the held text as reasoning (OpenAI
  `reasoning_content`, Anthropic thinking block), stream and non-stream. A one-message answer is the same bytes; when
  streaming its first line can arrive later.

### CPU lane: IQ1_S / IQ1_M in AVX-512 (bit-identical)

- IQ1_M had no AVX-512 rows (AVX2 dot a row at a time): Zen 5, one core, IQ1_M 2.0x (1 token) to 4.0x (4 tokens)
  faster; IQ1_S 1.2x on 2+ tokens, 1 token unchanged. The same bits as before on both lanes.
- Inkling 2 Small IQ2_XXS-mix, RTX 5090 + 123 GB RAM, iGPU lane off, 4K prompt + 512 tokens, median of 3: prompt
  437 -> 462 tok/s (+6%), decode 35.95 -> 36.76 (within run-to-run noise).

### Hy4-flash: v_b as stored Q8_0

- Decode reads the attention's v_b as its stored Q8_0 instead of a 1.1 GB F32 copy, which leaves that room to the
  expert pool. Same tokens (md5 with the pool held equal). `STRATA_HY4_VB_Q8=0` reverts.
- zephel01's 32G96G, RTX 5090, RAM tier 89, iGPU lane off, median of 3, decode after a 4K / 8K / 32K prompt: 43.2 /
  43.9 / 44.1 -> 44.7 / 44.7 / 45.6 tok/s. GLM-5.3-Flash, V4 0731, V4.1 and Qwen3.8 decode not slower (medians of 3).

## v1.3.230 - 2026-11-30

Gemma 4 26B-A4B (Google) runs as a beta: `./setup-deepseek.sh --model gemma4`. Opt-in: `--kv int8` (also `q4_0` /
`k8v4`) on Qwen3.8-Flash-Next and `--kv int8` on Inkling 2 Mini / Small; `--ink-passes` for Thinking Machines' varloop
research checkpoint; `--quant IQ4_NL` for Inkling 2 Mini. All of these change the output and stay off by default:
without them every model gives the same tokens as v1.3.229 (greedy md5: GLM-5.3-Flash, V4 0731, V4.1, Qwen3.8,
Inkling 2 Mini with the drafter off and on).

### Gemma 4 26B-A4B (`--model gemma4`, beta, NVIDIA, one GPU, text only)

- unsloth's GGUFs pinned at c099eb4: UD-Q4_K_XL (17.0 GB) by default, `--quant Q8_0` (26.9 GB) or another UD quant;
  every file checked against Hugging Face's SHA-256. Context 64K on cards under 20 GB, 128K from 20 GB.
- Correctness against a float64 forward on the same weights, 512 positions of EN / JA / code as the model's turn:
  UD-Q4_K_XL KL mean 0.0058 (median 0.0002), top-1 500 / 512, nll 2.3915 vs 2.3914; Q8_0 KL 0.0040, top-1 504 / 512.
- RTX 5090 (Gen4 x4) + 123 GB RAM, iGPU lane off, RAM tier 60, a 4K prompt + 512 tokens, median of 3, UD-Q4_K_XL:
  decode 201.7 tok/s all in VRAM, 193.6 held to 16 GB, 172.5 to 12 GB (VRAM hit 87-93%); after a 32K prompt 179.8 /
  171.0 / 155.2. Q8_0: 185.0 all in VRAM, 138.8 at 16 GB. Prompts run token by token for now (~200 tok/s: a 32K
  prompt takes ~3 minutes).
- Server: the chat template (thinking off by default; `chat_template_kwargs: {"enable_thinking": true}` turns it on)
  and OpenAI tool calls; after a tool result with thinking off the answer no longer starts with an open thought
  channel.
- Not yet: the batched prompt path, the MTP drafter, conversation slots, layer split, images, AMD.

### `--kv int8` on Qwen3.8-Flash-Next (opt-in, lossy)

- `--kv int8 / q4_0 / k8v4` now reach the Qwen3.8-Flash-Next (`qwen4exp`) fast path, the QSA rows included. At
  `--max-context 131072` the cache is 3.00 GB fp16, 1.59 int8, 0.84 q4_0.
- 16G64G, RTX 5090, RAM tier 50, no drafter, 512 tokens, median of 3: held to 16 GB, after a 130K prompt decode 83.1 ->
  86.4 tok/s (+4%, the experts' slots 3,539 -> 4,232); slower where the cache is small: 16 GB after 4K 93.8 -> 89.5
  (-5%), 24 GB after 130K 100.6 -> 98.1 (-2%).
- KL against fp16 (Abyss's docs, 511 tokens after 65K / 130K): int8 0.018 / 0.007, k8v4 0.035 / 0.012, q4_0 0.041 /
  0.016 (the 16G64G file's own KL to its NVFP4 teacher is 0.083). A 4-needle test at 60K / 125K: 4 / 4 for all three.
  Worth it to fit a long context on a 12-16 GB card (256K: 6.0 -> 3.2 GB); int8 is the one to use.

### `--kv int8` on Inkling 2 Mini / Small (opt-in, CUDA)

- The full layers' caches as 8-bit rows (the window layers' rings stay fp16): at `--max-context 131072` 4.47 -> 2.59 GB,
  at 262144 8.47 -> 4.72 GB. `q4_0` / `k8v4`, and `int8` on HIP, print a line and run fp16.
- Mini UD-Q4_K_XL, RTX 5090, RAM tier 50, no drafter, 512 tokens, median of 3: 32 GB decode after 4K 193.3 -> 195.8,
  after 128K 127.5 -> 137.8 (+8%), prompt -16% at 128K; 16 GB after 128K 90.0 -> 103.3 (+15%), prompt +7%; 256K (one
  run) 16 GB 62.5 -> 80.6. With the drafter at 32 GB / 128K 127.6 -> 156.8 (+23%: fp16 leaves no room for it, int8
  does).
- Small (32 GB + RAM tier 89): after 128K 22.8 -> 24.8, after 4K level (29.1 -> 28.8).
- KL against fp16 (511 tokens after 65K / 130K of Abyss's docs) is at the run-to-run floor of fp16 itself: Mini 130K
  0.0041 (floor 0.0047), Small 65K 0.0026 (0.0031). A needle test (3 values + a function in real source code) at 60K /
  120K / 125K: 4 / 4 with both.

### Inkling: varloop GGUFs and `--ink-passes` (opt-in)

- Thinking Machines' TML-d24-varloop-research (ggml-org's IQ4_NL / Q8_0 GGUFs, `loop.varying`) loads (v1.3.229
  refused it); `--ink-passes N` / `STRATA_INK_PASSES` picks 1-3 passes of its looped layers. Files without
  `loop.varying` (Inkling 2 Mini / Small) refuse a count other than their own.
- Against a float64 forward on the Q8_0 weights (513 tokens), KL to the reference of the same count: 0.0072 / 0.0059 /
  0.0035 (3 / 2 / 1 passes).
- RTX 5090, IQ4_NL, a 4K prompt + 512 tokens, median of 3, all in VRAM: decode 198.7 / 266.1 / 404.1 tok/s, prompts
  5,709 / 7,174 / 9,567. Fewer passes is a weaker model, not the same answer sooner: KL against 3 passes 0.053 / 0.119,
  nll +2.1% / +5.9%, Japanese facts 573 / 569 / 563 of 666. The Mini's DSpark drafter works at 3 passes only.

### Inkling 2 Mini: `--quant IQ4_NL` (opt-in)

- ggml-org's IQ4_NL (17.6 GB, pinned at 0bdc5806) from its own repo; the default stays unsloth's UD-Q4_K_XL.
- RTX 5090, a 4K prompt + 512, median of 3, no drafter: prompts 6,545 vs 5,123 tok/s (+28%), decode 197.9 vs 193.6
  all in VRAM, 154.4 vs 144.7 at 16 GB. A little weaker: KL to the Q8_0 0.0124 vs 0.0058 (Japanese 0.0144 vs 0.0070),
  Japanese facts 581 vs 591 of 666, code 5 / 5 both.

## v1.3.229 - 2026-11-29

Inkling 2 Small (thinkingmachines, 594B MoE) runs: `./setup-deepseek.sh --model inkling2small`. Setup fixes for
gated Hugging Face repos (#67) and for a single GPU chosen with `--gpu`.

### Inkling 2 Small (`--model inkling2small`, NVIDIA)

- peasantsmith's IQ2_XXS-mix GGUF (4 shards, 150.0 GB, pinned at 929dc580). The file uses llama.cpp PR #32187's
  layout; the pack step rewrites it to llama.cpp master's names and form (every rewritten tensor folds back to the
  file bit for bit).
- Correctness against a float64 forward of the model's math on the same weights, 512 positions of EN / JA prose and
  code: KL mean 0.0074 (median 0.0004), top-1 501 / 512, next-token nll 0.7816 vs 0.7782 (+0.4%).
- RTX 5090 + 123 GB RAM + SSD (RAM tier 89 = the setup's RAM - 34), 512 tokens, median of 3: decode 31.2 tok/s after
  a 4K prompt, 30.8 after 8K, 28.8 after 32K; prompts 409 / 636 / 1,539 tok/s (4K / 8K / 32K).
- Hidden size 4608: the fused token path and its CUDA graph now take n_embd up to 5120 (was 4096): decode 32.4 ->
  34.2 tok/s (4K + 512, ctx 8K), the same tokens (md5) fused or not. Inkling 2 Mini unchanged (194.3 vs 193.8).
- Server: the Small's chat template is recognised (tool requests failed with HTTP 400), and with thinking off its
  answer is no longer repeated or cut by the thinking budget. GLM-5.3-Flash, V4 0731, V4.1 and Qwen3.8 give the same
  tokens and the same server answers (thinking on and off) as v1.3.228.
- Not yet: the MTP drafter (Maya's `inkling2-mtp`, a different design from the Mini's DSpark), AMD, images.

### Setup: gated Hugging Face repos (#67)

- The setup sends your Hugging Face token (`HF_TOKEN`, or the one `hf auth login` saved), to huggingface.co only.
  A 401 / 403 now stops with "the repo is gated" and what to do, not "check your internet connection".
- A file put into the model folder by hand (a browser download) with the right size is used without asking the
  server; its SHA-256 is still checked. orcarouter's Inkling 2 Mini abliterated repo is gated since late November.

### Setup: `--gpu` with one GPU

- `--gpu 1` on its own was not written into the config, so the server left the card to CUDA's own order: on a PC
  with two cards it could run on the other one.

## v1.3.228 - 2026-11-29

The setup now picks two settings by the GPU's VRAM and the PC's RAM: GLM-5.3-Flash's verify window from 12 GB on PCs
with 80 GB of RAM or more, and the prompt's dense tier on cards under 20 GB for DeepSeek V4.1 (and V4 0731 with 80 GB
of RAM or more). The engine is the same as v1.3.227; an existing config gets them with the setup's `--rewrite-config`.

### GLM-5.3-Flash: the verify window from 12 GB (80 GB of RAM or more)

- `STRATA_GLM_WINDOW=2` (the engine's default from 24 GB) is written from 12 GB too. S1, RTX 5090 capped with
  `STRATA_GLM_VRAM_GB`, RAM tier 62 (a 96 GB PC), 3 x 512 tokens, median: 16 GB edit 21.2 -> 22.6 tok/s, prose 28.5 ->
  28.9, swe-bench text 23.8 -> 23.6, a short append's first token 483 -> 392 ms; 12 GB edit 18.6 -> 19.0, the append
  528 -> 453 ms. The same md5 under `STRATA_DETERMINISTIC=1`. A 64 GB PC keeps the engine's rule (from 24 GB): off
  there was slower (24 GB, RAM tier 46: edit 16.5 -> 15.0).

### The prompt's dense tier on cards under 20 GB (DeepSeek V4.1, V4 0731)

- `STRATA_GLM_PREFILL_DENSE_TIER=1`: a long prompt borrows the layers' dense weights' VRAM for longer chunks. RTX 5090
  capped at 16 GB, 32K prompts, median of 3: V4.1 132G 1,046 -> 1,375 tokens/s (RAM tier 62) and 817 -> 1,013 (RAM tier
  30, a 64 GB PC), decode level; V4 0731 UD-Q2_K_XL 1,879 -> 2,432, decode 44.0 -> 47.7 (written only with 80 GB of RAM
  or more: on a 64 GB PC its decode fell 28.6 -> 25.9). 4K prompts are unchanged (they fit the old chunk). Only the
  prompt's summing order changes (V4.1 KL 0.00666 vs 0.00671 between two runs without it). Not for GLM-5.3: the score
  of a fixed text moved more than between two runs (nll 3.73 -> 3.82).

## v1.3.227 - 2026-11-29

Faster short turns for DeepSeek V4 0731 and GLM-5.3-Flash, a bigger RAM tier for DeepSeek V4.1 and Hy4 on Linux, and a
little more decode speed for V4 0731 on Linux. Answers do not change (md5 under `STRATA_DETERMINISTIC=1`).

### Short appends through the verify window (V4 0731, GLM-5.3-Flash)

- A prompt part of 2 to 31 tokens (the next turn of a conversation the server reuses, a tool result) now goes through
  the decode's verify window, 8 tokens at a time, instead of the prompt path. RTX 5090, after an 8K conversation, time
  to the first token, median of 3: V4 0731 8 / 16 / 31 tokens 147 / 285 / 511 -> 84 / 157 / 294 ms; GLM-5.3-Flash
  196 / 359 / 691 -> 135 / 240 / 477 ms. A short server turn ("Continue."): V4 466 -> 277 ms, GLM 603 -> 366 ms.
  `STRATA_GLM_APPEND_WINDOW` (default 31; 0 = off). V4.1 keeps the old path (its window is not exact yet); GLM on 12-24
  GB cards has the verify window off by default, so nothing changes there.

### Linux lets go of the model files after the load (V4 / V4.1 / Hy4)

- Once the weights are in VRAM and the RAM tier, the engine unmaps the shard files and drops their page cache, as it
  already did on Windows. The pinned RAM tier no longer sits beside ~12 GB of mapped page cache, so a box under memory
  pressure from other programs keeps running: a 12 GB memory hog beside V4.1 on a 123 GB box, RAM tier 89 GB, memory
  pressure (PSI) 0-4% instead of 21-29%. `STRATA_GLM_KEEP_MAP=1` keeps the old behaviour.
- Hy4: the embedding copy used the wrong width (n_embd 1536 vs 3072); fixed. It may have crashed on Windows before.

### V4.1 / Hy4 RAM tier back to RAM - 34 GB in the setup

- `setup.sh` / `abyss_setup.py` now set the V4.1 RAM tier to RAM - 34 GB (89 GB on a 123 GB box; was 80 there). V4.1
  UD-IQ2_XXS, 8K prompt + 512 tokens, v1.3.225: RAM tier 80 / 89 GB -> 30.6 / 34.9 tok/s (SSD reads 4.4 / 3.3 per
  token). Our 132G GGUF: 58.3 -> 61.1 tok/s.

### V4 0731 keeps 700 MB free beside the expert pool on Linux CUDA

- `STRATA_GLM_RESERVE_MB` defaults to 700 instead of 1536 for V4 0731 on Linux CUDA: 8K prompt 72.3 -> 73.8 tok/s, 32K
  73.0 -> 74.7 tok/s (RTX 5090, median of 3); the md5 under `STRATA_DETERMINISTIC=1` is the same.

## v1.3.226 - 2026-11-28

Docs only: five features are out of beta, the docs are brought up to v1.3.225, and the speed numbers are re-measured on
v1.3.225. The engine is the same as v1.3.225; no output changes.

### Out of beta

- Ling-3.2-air, Inkling 2 Mini, unsloth's UD 3.1 sets for Qwen3.8-Flash-Next, Qwen3.8-Flash-Next on two GPUs (the
  layer split) and NVIDIA DGX Spark: users have run each on their own PCs (#62, #63, #56, #58, #39, #35, #37), and
  `--bench` no longer asks for a report on the Ling / Qwen3.8 reference files. Still beta: Hy4-flash, MemT-1.0-Nano /
  Flash, Raon-1 mini, Hy-MT3, GigaChat4, ERNIE-5.5-Flash-Preview, Ternary Bonsai, NVIDIA's NVFP4 checkpoints, Inkling's
  `parallel`, builds without llama.cpp on Windows / ARM / HIP, and our Hugging Face GGUFs marked BETA.

### Docs

- Not-yet items and next-version promises that shipped are updated (Inkling conversation slots, ERNIE's batched
  prompts, Ornith slots and layer split, Inkling elastic KV, ...); GigaChat4, ERNIE and Hy-MT3 are in the model lists,
  `STRATA_ERNIE_PREFILL` is in the settings table, and the Windows / AMD troubleshooting has the #61 / #62 / #66 cases.
- Speeds re-measured on v1.3.225 (RTX 5090 Gen4 x4, 123 GB RAM, no iGPU lane, median of 3). Many old rows were from a
  94 GB box with the Radeon 8060S iGPU lane, which no longer exists; the docs now say which is which. Examples:
  DeepSeek V4 0731 1,024-token answers 72.8 / 67.0 tok/s (92-95 with the iGPU lane), GLM-5.3-Flash Maya-S-v2 53.6
  (~64-67 with it), Qwen3.8 16G64G 162.5 with MTP (131.3 in v1.3.112), Inkling UD-IQ2_XXS all in VRAM 217.7 (140.2 in
  v1.3.183), V4.1 UD-IQ2_XXS 39.8 (23.1 in v1.3.82).
- The drafter note is precise now: with `STRATA_DETERMINISTIC=1` answers are bit for bit the same with and without the
  drafter (checked up to 165K on Inkling); in normal use a long context can vary a little from run to run, drafter
  or not.

## v1.3.225 - 2026-11-28

Inkling 2 Mini decodes faster at long context (165K: 95.5 -> 106.3 tok/s, +11%), and can use incoai's DFlash 2 drafter
as an opt-in. Other models' outputs do not change.

### Faster

- Inkling 2 Mini decodes faster at long context: the global layers' token-path attention runs a tensor-core split-K
  kernel from 64K keys. A block takes one KV head's key split for all the rows of a verify window, so each K / V tile
  is read once. RTX 5090, UD-Q4_K_XL, no drafter, median of 3: 64K 147.3 -> 150.9 tok/s, 128K 105.5 -> 113.8, 165K
  95.5 -> 106.3; with the DSpark drafter 165K 107.8 -> 120.8. 4K and 32K are unchanged (194, 170 tok/s). Only the
  order of the sums changes: at 64K the bits are the same, and at 128K / 165K the KL against the old kernel is 0.049
  / 0.033, inside the old kernel's own deterministic vs non-deterministic distance (0.035-0.076). The 128K needle is
  found 4/4 by both kernels, and drafter on / off outputs match. `STRATA_INK_DECODE_ATTN=0` keeps the old kernel;
  `STRATA_INK_DECODE_ATTN_FROM` sets the threshold (65536). AMD keeps the old kernel. Idea from Strata (6ad0c0000).

### Added

- Inkling 2 Mini can use incoai's DFlash 2 drafter, opt-in: convert it with `tools/ink_dflash2_convert.py` (Q8_0 GGUF,
  526 MB) and name it in `STRATA_INK_DSPARK`. RTX 5090, 4K prompt + 512, median of 3, none / DSpark / DFlash 2: prose
  194.2 / 212.5 / 209.2 tok/s, Japanese 194.6 / 209.9 / 222.1, code 194.2 / 250.3 / 224.2. It wins on Japanese only,
  so DSpark stays the default; setup does not download DFlash 2. Greedy and seeded sampled outputs match no drafter.
  Conversation slots (v1.3.222) keep its context, so a resumed conversation drafts as it would alone (12/12 same md5).

## v1.3.224 - 2026-11-28

ERNIE-5.5-Flash-Preview reads prompts ~4.4x faster: a 4K prompt takes ~45 s instead of ~3.3 minutes. Other models'
outputs do not change.

### Faster

- ERNIE-5.5-Flash-Preview (beta) reads prompts on the batched prompt path: ~90 tok/s at 4K and 16K (a 4K prompt ~45 s,
  was ~3.3 min a token at a time; RTX 5090 Gen4 x4, RAM tier 36 GB, iGPU off). The attention still runs a row at a
  time; the FFN and the experts are batched. Logits against the token path: KL 0.0059 on raw English, 0.0084 on 2.3K
  tokens, 0.020 / 0.032 on English / Japanese chat (the same top token at 95-98% of positions); the 4K needle is found.
  Decode after a 4K prompt 22.1 tok/s (median of 3), 17.3 after 16K. `--prefill 0` (or `STRATA_ERNIE_PREFILL=0`)
  keeps the token path. Other models' outputs are unchanged (7-config and Inkling md5).

## v1.3.223 - 2026-11-28

Baidu's ERNIE-5.5-Flash-Preview as a beta on one NVIDIA GPU + RAM (Xylolabs' IQ2_XXS, decode 21.7 tok/s on an RTX
5090). The prompt is still read a token at a time (a 4K prompt takes ~3.3 minutes); the batched prompt path comes next.
Other models' outputs do not change.

### Added

- Baidu's ERNIE-5.5-Flash-Preview (beta, NVIDIA, one GPU, text only, Apache-2.0): the engine reads Xylolabs'
  `ernie5_5` GGUFs (llama.cpp PR #31925's layout), and `./setup-deepseek.sh --model ernie55` sets up their IQ2_XXS (5
  parts, 82.84 GB, SHA-256 checked) with the GGUF's sampling (temperature 1.0, top_p 0.95), a 16K context and a RAM
  tier by the PC's RAM (48 GB -> 30, 64 -> 46, 96+ -> 60; computed, measured on 123 GB only). RTX 5090 (Gen4 x4),
  123 GB RAM, iGPU off, a 4K prompt + 512, median of 3: decode 21.7 tok/s (36 GB tier; 22.5 at the 60 GB tier, one
  run), 14.3 held to 24 GB. **The prompt is read a token at a time in this version: ~20 tok/s, a 4K prompt takes ~3.3
  minutes.** Quality against our MXFP4 + BF16 conversion of the original weights: KL 0.210 (median 0.056) on raw
  English, 0.165 on 2.3K tokens of text, 0.395 (0.023) on an English answer and 1.01 (0.0004) on a Japanese one, the
  same top token at 82-88% of positions. Xylolabs' own chat KL against the original is 0.252. Greedy English and
  Japanese answers are right, and a needle in a 4.6K chat is found. The server reads its thinking (`reasoning_effort`
  low / medium / high, `none` off) and stops at `<|ernie:im_end|>`. Not yet: the batched prompt path, a drafter (no
  DSpark head in the files), tool calls as API calls, conversation slots, AMD. Other models' outputs do not change
  (7-config and Inkling md5).

## v1.3.222 - 2026-11-28

Inkling 2 Mini keeps conversations apart (slots): a thread coming back after another one answers without reading
itself again (30K tokens: 3.6 s -> 0.49 s to the first token), with the answer it would give alone. Other models'
outputs do not change.

### Added

- Inkling 2 Mini: conversation slots (`STRATA_GLM_SLOTS`, 8 by default as on Qwen3.8 / Ornith / Ling). Inkling used to
  refuse them. A conversation set aside now keeps its snapshot (the short-convolution states and the window layers'
  rings), the full layers' K / V rows, and the DSpark drafter's context (its rings, so a thread that comes back drafts
  as it would have alone). That is ~0.5 GB + ~37 KB a token in host RAM (0.79-0.90 GB at 7-10K tokens, 1.64 GB at
  30K, 2.01 GB at 41K) and no VRAM: the expert pool is the same with and without slots. Off with `--parallel` above 1
  (each lane keeps its own conversation). RTX 5090, UD-Q4_K_XL, `--max-context 65536`, drafter on, four threads (EN /
  JA / code 7-10K tokens, EN 30K) taking turns through the server, 256 tokens a turn: a thread coming back starts
  answering after 0.36-0.72 s instead of 0.89-1.16 s (7-10K) and 0.49 s instead of 3.56-3.58 s (30K); the whole turn
  takes 1.2-1.8 s instead of 2.0-2.4 s and 1.6-1.7 s instead of 4.7-4.9 s; a 41K thread 0.54-0.72 s instead of
  4.95-4.98 s. Held to 12 GB: 1.69-2.05 s instead of 3.37-3.73 s, and 1.87-1.93 s instead of 7.73-7.75 s. Every answer
  has the md5 of the thread alone (all in VRAM; at 12 GB with `STRATA_DETERMINISTIC=1`). Reading a thread again from
  the start, as before, gives other bits than continuing it. Setting a big thread aside delays the next request by
  0.1-0.6 s (the copy to RAM runs before it).

## v1.3.221 - 2026-11-28

Inkling 2 Mini decodes faster on 8-16 GB cards (8 GB: 88.2 -> 101.3 tok/s) with the same tokens, an engine that dies
on an illegal instruction or an arithmetic fault is no longer called a RAM shortage, and Windows keeps its learned files
up to date when another program holds them for a moment (#62). Other models' outputs do not change.

### Changed

- **Inkling 2 Mini, VRAM held below the model (8-16 GB cards):** a layer's expert slots now follow the lookups they
  serve - layers 6-17 run three times a token on the same weights, so a slot there serves three - weighted by routing
  share per byte (the pack's `expert_counts.txt`, else this machine's `expert_usage.txt`), and each layer lends the
  prompt path its own part of the pool's tail (the same bytes as before; the uniform tail had left no room to move a
  slot). Idea from Maya (863e9b56); the code is Abyss's. RTX 5090, a 4K prompt + 512 tokens, drafter off, median of 3:
  UD-Q4_K_XL held to 8 GB decode 88.2 -> 101.3 tok/s (prompt 1,071 -> 1,148), held to 12 GB 130.5 -> 133.7 (prompt
  1,517 -> 1,901); UD-IQ3_XXS held to 8 GB 135.8 -> 139.8. All in VRAM, nothing changes; with
  `STRATA_DETERMINISTIC=1` and the same usage file the tokens are v1.3.220's. The first start of a new pack (no usage
  yet) keeps the uniform split. `STRATA_INK_SLOT_PASSES=0` restores the old split. Other models' slots and outputs do
  not change.

### Fixed

- The server's note when the engine ends: an illegal instruction (SIGILL, Windows 0xC000001D) now says the CPU lacks an
  instruction the build uses (the prebuilt engine needs AVX2; build on that PC instead), an arithmetic fault (SIGFPE,
  Windows 0xC0000094) says so, and a Windows fail-fast (0xC0000409) counts as an abort - none of them points at RAM any
  more. Idea from Strata (c282ce6c4).
- Windows: `pool_pin.txt` and `expert_usage.txt` could still fail to be replaced (#62, v1.3.219: "could not be kept in
  (read-only?)") when another program held the file for a moment (an antivirus scan, the search indexer). The replace
  is retried 4 times (50-200 ms), then the old file is made writable and removed first; a failure now prints the
  system's reason. Linux is unchanged.

## v1.3.220 - 2026-11-28

ai-sage's GigaChat4-37B-A4B (GGUF arch `gigachat4`) runs, as a beta. Other models' outputs do not change.

### Added

- **GigaChat4-37B-A4B (ai-sage, beta):** 24 gated delta-net layers and 8 MLA layers with a DSA indexer (past 2,048
  positions a query attends to the indexer's best 2,048), GatedNorm everywhere, 192 experts top 8 plus a shared one.
  `./setup-deepseek.sh --model giga4` sets up ai-sage's Q4_K_M (23.3 GB) with temperature 1.0 / top_p 0.95; NVIDIA,
  one GPU, text only. **License: ai-sage's noncommercial license for individuals.** Thinking follows the template's
  `reasoning` variable; tool calls come back as OpenAI / Anthropic tool calls; answers end at `</s>`.
  - RTX 5090, a 4K prompt + 512 tokens, median of 3: decode 115.9 tok/s all in VRAM, 96.5 / 85.3 held to 12 / 8 GB;
    the 4K prompt 7,380 tok/s (12 / 8 GB: 2,854 / 2,305); a 16K prompt 8,342 tok/s, then decode 96.6.
  - KL against a float64 forward written from the model's code on the same Q4_K_M weights: prompt path 0.0007 /
    0.0079 / 0.0222 / 0.0008 (raw / en / ru / ja), 2,303 positions of text 0.0050; token path 0.0013-0.0139, the
    2,303 positions 0.0067. The token path's larger gap is its q8_1 activation rounding (it can flip near-tie expert
    choices); a higher-precision path is planned.
  - Not yet: the built-in MTP drafter, multi-conversation slots, AMD.

## v1.3.219 - 2026-11-28

On an AMD GPU, a GPU fault in the expert warm-up at start makes the server start the engine again with more VRAM left
free, instead of failing the start (#66). Outputs do not change.

### Fixed

- HIP (discrete cards): when the expert warm-up at start hits a GPU fault (#66: RX 9060 XT 16 GB, 128K + MTP, error
  719 with `STRATA_GLM_RESERVE_MB=3072`; the reporter's runs started with 5120 or with `STRATA_GLM_POOL_GB=3.5`), the
  server starts the engine again with 2 GB more VRAM left free (3072 -> 5120 -> 7168, at most 2 times). The log says
  `glm fast: HIP0 the warm-up hit a GPU fault with N GB free - retrying with STRATA_GLM_RESERVE_MB=...`, and later
  restarts keep the larger reserve. No retry with `STRATA_GLM_POOL_GB` set, on a unified-memory APU, for other errors,
  or when the engine runs without the server; a retry start's reserve wins over `--vram-reserve-mib`. CUDA is
  unchanged. Checked with a fault-injection run on an RTX 5090 (one fault: a second start with 5120 and an answer; three
  faults: two retries, then the normal error); a real AMD fault was not run here.

## v1.3.218 - 2026-11-28

Tencent's Hy-MT3-30B-A3B (a translation model, GGUF arch `hy_v3`) runs, as a beta. Other models' outputs do not change.

### Added

- Hy-MT3-30B-A3B (`--model hymt3`: Tencent's Q4_K_M 19.5 GB or Q8_0 32.8 GB; NVIDIA, one GPU, text only). GQA
  attention with q/k norms before the RoPE, 128 experts top-8 with a sigmoid router and selection bias, an ungated BF16
  shared expert, the first layer dense. The server uses the GGUF's template with thinking off (a request with no
  reasoning level is no_think) and stops at `<eos:6124c78e>`; sampling temperature 0.7, top_p 1.0 (the card's).
  - RTX 5090, Q4_K_M, a 4K prompt + 512 tokens, median of 3: decode 175.6 tok/s all in VRAM, 133.0 with
    `STRATA_GLM_VRAM_GB=12`; the 4K prompt ~10,000 / ~3,590 tok/s.
  - The first 16 greedy tokens of ja->en, en->ja and zh->ja translations match a float64 forward of the Hugging Face
    math on the GGUF weights; Q4_K_M and Q8_0 give the same translations. KL of Q4_K_M against Q8_0 over 3,071 tokens:
    en 0.041, ja 0.047, zh 0.037 (same top token 91.6-92.7%).

### Fixed

- The verify / window path gave a BF16 shared expert's down projection a q8_1 input (an illegal memory access after
  ~20 tokens); it takes the token path's float-input GEMV now. Only BF16 shared experts take that path.
- Conversation reuse: a model with nothing to snapshot (0 bytes) left the snapshot buffer null and never reused a
  conversation; it allocates at least 64 bytes now. Models with a snapshot of 64 bytes or more allocate as before.

## v1.3.217 - 2026-11-27

A Qwen3.8 out-of-bounds write is fixed, and HIP's expert warm-up error says what to try. Outputs do not change.

### Fixed

- Qwen3.8-Flash-Next (the q4x token path): the state arena counted 2 of the 3 small rows it holds (q4_sc and the two
  inject rows), so every token's inject block wrote 4 floats past the end of the allocation (compute-sanitizer, found
  while looking into #66). The arena now counts all three (64 bytes more). The tokens are byte-identical before and
  after (RTX 5090, 128K + MTP, 64K + MTP, 128K without MTP); the sanitizer reports 0 errors.

### Changed

- HIP: a GPU error while warming the expert tiers (#66: RX 9060 XT 16 GB, 128K + MTP, error 719) now says it is a GPU
  fault or VRAM running short, suggests leaving more VRAM free (`STRATA_GLM_RESERVE_MB=5120`, a smaller
  `STRATA_GLM_POOL_GB` or `--max-context`) and where to look (`sudo dmesg | grep -i -E "amdgpu|fault"`). It used to
  give CUDA's "GPU lost? ... Xid" advice. CUDA's message is unchanged.

## v1.3.216 - 2026-11-27

The license notice names Project Maya too. Code and outputs are the same as v1.3.215.

### Fixed

- LICENSE (also `LICENSE-Abyss.txt` in the prebuilt engine): it kept only Strata's copyright line and missed Project
  Maya's, which Abyss is forked from (#65). It now has Abyss's, Project Maya's and Strata's lines, as MIT asks.

## v1.3.215 - 2026-11-27

Inkling 2 Mini's tool calls stream while they are written, and setup writes Ling-3.2-air's MTP file. The engine is the
same as v1.3.214; outputs do not change.

### Added

- Server: Inkling 2 Mini's tool calls stream as the model writes them, as Qwen's do - the call's name first, then its
  arguments in pieces (OpenAI `tool_calls` deltas), instead of one block at the end. A client sees a long `write` call
  start at once. RTX 5090, UD-Q4_K_XL, three `write` calls (Python module, Japanese HTML page, README; 891-2,816
  characters of arguments): 313-1,223 argument pieces each, the first after 0.95-6.0 s, the joined arguments valid JSON
  and the same as the non-streamed call at temperature 0. A call cut by `max_tokens` after its arguments started is
  closed and sent with finish `length`; one cut before them is dropped.
- Setup: `--model ling32air` writes `<pack>/nextn.gguf` (2.11 GB, the GGUF's NextN block; ~10 s), the file
  `STRATA_LING_MTP=1` drafts with. Drafting stays off by default. Run the setup again to add it to an existing pack.
  RTX 5090 + 123 GB RAM, IQ3_XS, greedy 512 tokens after a 4K prompt: deterministic md5 the same with and without it
  on code / prose / Japanese / edit; decode, one run each, off / on: code 134.7 / 131.5, prose 132.1 / 139.1,
  Japanese 146.8 / 155.6, edit 123.6 / 142.4 tok/s.

## v1.3.214 - 2026-11-27

Windows keeps the learned files up to date, bartowski's Ling-3.2-air IQ3_XS runs on the GPU path and setup offers it,
and setup offers Inkling 2 Mini's UD-IQ3_XXS. The other models' outputs are the same as v1.3.213.

### Fixed

- Windows: `pool_pin.txt`, `expert_usage.txt` and MemT's memory file were written once and never updated (`std::rename`
  fails there when the file exists; #61's log said "could not be kept in (read-only?)"). They are now replaced in place
  (`std::filesystem::rename`), as on Linux.
- Ling-3.2-air IQ3_XS (bartowski): some layers pair an IQ3_S gate with a Q4_K up, which the GLM fast path's gate/up
  pair table did not have (#62). It has both orders now.

### Added

- Setup: `--model ling32air --quant IQ3_XS` (58.6 GB, a 24 GB GPU + 64 GB RAM). RTX 5090 + 123 GB RAM, `--bench` (RAM
  tier 80 GB, iGPU off): decode 116.6 tok/s (Q4_K_M 101.2), KL 0.056 against the Q4_K_M, same top token 95.5%. Both
  Ling files have a `--bench` quality reference now.
- Setup: `--model inkling2mini --quant UD-IQ3_XXS` (11.7 GB, an 8-16 GB GPU). RTX 5090, a 4K prompt + 512 tokens,
  median of 3, all in VRAM: decode 206.5 tok/s, KL 0.0270 against Abyss's run of the ggml-org Q8_0 (UD-Q4_K_XL
  0.0058), Japanese facts 589 of 666 (UD-Q4_K_XL 593). ISTA-DASLab's GSQ-RCO IQ3_S packs too but is not offered: 187.5
  tok/s, KL 0.0404, Japanese facts 558 in the same runs.

### Changed

- `--bench`: a "slightly off" quality now says the iGPU lane and AMD GPUs round differently from the reference too,
  not only the CPU lane (#64: an R9700 with the iGPU lane, KL 0.0225; GLM Q120d on an RTX 5090 here gives KL 0.0213
  with the iGPU lane on and OK with it off).
- Docs and setup: Ling-3.2-air's MTP drafter is opt-in (`STRATA_LING_MTP`, since v1.3.204); they said there was none.

## v1.3.213 - 2026-11-27

Inkling 2 Mini's newer DSpark drafter file loads: unsloth's current `dspark-Inkling-2-Mini-Q8_0.gguf` and the one in
ISTA-DASLab's GSQ-RCO repo. The other models' outputs are the same as v1.3.212.

### Added

- Inkling 2 Mini: the engine reads the newer dflash drafter layout (`markov_w2`, `ctx_mix`, no `dspark_fuse`) as well as
  the old one, told apart by its tensors. It is the same official checkpoint exported another way (the fuse weights
  stored softmaxed, the Markov head folded into the output rows with a bias), so the drafts are the same kind and the
  kept tokens are still the target's own: greedy answers the same tokens with and without the drafter (md5, 4
  prompts on UD-Q4_K_XL and on GSQ-RCO IQ3_S). RTX 5090, 512 tokens, median of 3, old / new drafter: UD-Q4_K_XL code
  221.9 / 232.0 tok/s, edit 257.4 / 244.5; GSQ-RCO IQ3_S code 231.8 / 223.9, edit 259.7 / 263.4 (drafting off about
  195). On par, so where both files sit in one place the `_Old` one is still taken. 0.57 GB in VRAM either way.
- Setup no longer warns about the newer file; it names the layout it found.

## v1.3.212 - 2026-11-28

The setup's V4.1 / Hy4 RAM tier no longer gets the engine stopped on a 123-128 GB box. The engine is the same as
v1.3.211.

### Fixed

- Setup: the V4.1 / Hy4 RAM tier (`STRATA_GLM_RAM_GB`) is now the smaller of RAM - 34 GB and 65% of RAM, minus a
  drafter kept in host RAM. RAM - 34 gave 89 GB on a 123 GB box and systemd-oomd stopped the V4.1 132G load three
  times. 94 GB boxes keep 60; 123 GB -> 80, 128 GB -> 83.

## v1.3.211 - 2026-11-26

KRAFTON's Raon-1 mini runs (beta, NVIDIA, one GPU): `./setup-deepseek.sh --model raon` sets up KRAFTON's Q4_K_M
GGUF. The other models' outputs are the same as v1.3.210.

### Added

- KRAFTON Raon-1 mini (GGUF arch `raon1`), beta: token-path decode and a batched prompt path (Raon-mHC 4-stream
  residual, RDA linear attention, NoPE gated MLA with a 40-head tensor-core prompt attention, SiTU FFN). RTX 5090,
  Q4_K_M, everything in VRAM: decode about 205 tok/s on short prompts, 173 tok/s after a 4K prompt; prompts about
  6,400 tok/s at 4K and 5,200 tok/s at 16K (one run each). The same card held to 16 / 12 / 8 GB: decode 169 / 162 /
  142 tok/s after a 4K prompt. Logits against a float64 forward on the GGUF's weights: KL 0.0034-0.017 (token path),
  0.0009-0.0066 (prompt path), same greedy answers in English and Japanese; a code word near the start found at 4K,
  8K and 16K.
- Server: Raon's chat template with thinking on / off and tool calls; `reasoning_effort` (none / low / medium / high /
  xhigh / max) is applied per request as the model's effort-steering strength, and a conversation is reused only
  when that strength is the same. `STRATA_RAON_EFFORT` sets a fixed one.
- `--model raon`: sets up `raon-1-mini-Q4_K_M.gguf` (19.7 GB) from KRAFTON/Raon-1-mini-gguf, checked against
  Hugging Face's SHA-256, the pack, and `abyss-raon-q4_k_m.json` (65,536 context, the card's temperature 1.0 /
  top_p 0.95 / top_k 20; the card's presence penalty is not applied - the engine has no penalties on this path).
  NVIDIA only (the HIP build compiles the path, it has not run on AMD; the prompt attention is CUDA-only), one GPU.
  Not yet: the DFlash drafter, several conversations at once.

### Fixed

- Docs: section titles that still said "unreleased" (Hy4-flash, Ternary Bonsai) now name their version.

## v1.3.210 - 2026-11-26

Our Hy4-flash GGUF installs with one command: `./setup-deepseek.sh --model hy4` (beta, NVIDIA, one GPU). The engine is
the same as v1.3.209.

### Added

- `--model hy4`: sets up zephel01/Hy4-flash-32G96G-GGUF (92.9 GB, for a 32 GB GPU + 96 GB RAM): the two shards checked
  against Hugging Face's SHA-256, the pack (the same bytes as the one the model card was measured with), and
  `abyss-hy4-32g96g.json` (65,536 context, the card's sampling temperature 0.9 / top_p 1.0, RAM tier = RAM - 34 GB,
  60 GB on a 94 GB PC as on the card). It warns below 32 GB of VRAM or 90 GB of RAM. NVIDIA only (the HIP build
  compiles the Hy4 path, but it has not run on AMD yet), one GPU, text only. RTX 5090 + 123 GB RAM with the written
  config: decode 54.6-59.8 tok/s on a 512-token Japanese answer (a check run, not a bench; the card's 52.2 tok/s is
  at a 60 GB RAM tier).

## v1.3.209 - 2026-11-26

Streams keep sending keep-alives while a tool call or json answer is written, the server refuses DNS names that are
not this PC's (DNS rebinding), and Inkling 2's thinking budget also covers a thinking message opened again. The
engine is the same as v1.3.208.

### Fixed

- Streams send keep-alives while an answer is written but held back - a DeepSeek DSML tool call, an `<invoke>` call
  or a `response_format` json answer - at the same 10 s cadence as while the engine is quiet, in both the OpenAI and
  the Anthropic form. A long call written behind a proxy that cuts silent streams is no longer cut. The content sent
  is unchanged.
- A request whose Host header is a DNS name that is not this PC's gets 403 (DNS rebinding: a page on another site
  whose name was pointed at this PC could use the API, change settings or run MCP tools). IP addresses, `localhost`
  and this PC's own names pass, so LAN use by the box's IP keeps working; add any other name you open Abyss by
  (MagicDNS, a reverse proxy's public name) to the new `STRATA_ALLOWED_HOSTS` (comma-separated, `.domain` for a
  domain, `*` = off).
- Inkling 2: a thinking message the model opens again after the thinking budget closed the first one counts against
  the same budget; one opened past it gets `STRATA_INK_REWRAP_BUDGET` more tokens (512, `0` = off), then it is closed
  and the answer starts, instead of thinking on to `max_tokens` with an empty answer. Answers whose thinking stays
  within the budget are unchanged.

## v1.3.208 - 2026-11-26

Inkling 2 Mini lends the part of its long-context KV that the conversation has not reached yet to the expert pool
(RTX 3090 at 262144: decode +4-6%, first token about 3x sooner, same output). DeepSeek V4 / V4.1 no longer hand an
empty turn back after thinking, Inkling's "required" tool choice opens the call when one tool is offered, and on/off
switches read their value.

### Changed

- Inkling 2 Mini: KV lending (`STRATA_INK_KV_LEND`, default on; CUDA, one GPU, `--max-context` above `--kv-min`). The full
  layers' caches go on the elastic KV: VRAM is mapped behind them only as the conversation reaches them, and the part no
  position has reached yet holds more expert slots a layer; those experts leave before the KV needs the memory and come
  back with a new conversation. The tokens are those without it (`STRATA_DETERMINISTIC=1` md5 on an RTX 5090 and an RTX
  3090, at the setup's context and at 262144). RTX 3090 (24 GB) at `--max-context 262144`, UD-Q4_K_XL: 102 -> 163
  expert slots a layer at start (every expert in VRAM until the KV passes ~160K), decode without the drafter +4-6%
  (prose 91.7 -> 97.1 tok/s, code 92.2 -> 97.1, Japanese 92.3 -> 96.9), the first token after a short prompt 1.1-1.6 s
  -> 0.36-0.58 s, an 8K prompt 4.4 -> 3.0 s; a 250K prompt the same (40.6 -> 40.9 tok/s; the prompt 0.5-1.2% longer
  while the slots go back). RTX 5090 at 262144: code 241 -> 293 tok/s; at the setup's 65536 nothing is lent and the
  speed is the same. `0` allocates the caches whole as before; `--parallel` above 1 keeps them whole.

### Fixed

- A turn that thought and then ended with no answer and no tool call (DeepSeek V4 / V4.1 in agents) came back empty,
  and agents sent it again and again. When the reasoning ends with a tool call block (DSML, or `<tool_call>`), that
  call is now the turn's call; otherwise the answer is one line saying the model ended its turn after thinking.
  The tokens are the same.
- A second `</think>` after the reasoning had closed showed up in the answer text. It no longer does.
- Inkling 2: `tool_choice: "required"` (Anthropic `"any"`) with one tool offered now starts that tool's call, as a
  named tool choice does. (With several tools the model still picks.)
- `STRATA_GLM_NO_REUSE=0` turned conversation reuse off: several on/off switches were on whenever they were set.
  `STRATA_GLM_NO_REUSE`, `NO_MTP`, `NO_SPEC`, `NO_PREFILL`, `MTP`, `HC1`, `HC2` and `PIPE` now read their value
  (empty, `0`, `off`, `false`, `no` = off). `=1` works as before.
- Inkling 2: when the one-token CUDA graph cannot be made (for example no memory for it), the token now runs as
  ordinary launches (one log line) instead of failing the request. Same output.
- When the GPU driver's pinned memory was used up (#61, Windows AMD with a large RAM tier), every prompt ran token by
  token. The prompt's embedding rows and disk landing buffer now fall back to ordinary memory (the log says so);
  prompts keep the batched path, the output is the same.
- The prompt path no longer writes to expert slots with no rows (`zero_tails`): with the elastic KV such a slot may be a
  rank the KV took back, and the write was an illegal memory access (found with Inkling's KV lending on a 250K prompt).
- The CPU lane starts when the elastic KV's slots hold every expert at start (the RAM tier was empty, so the lane had
  nothing to time and stayed off; a later long prompt then sent every RAM-tier expert over PCIe).

## v1.3.207 - 2026-11-25

Qwen3.8-Flash-Next no longer stops at its first prompt when the RAM tier used up the GPU driver's pinned memory (#61,
Windows HIP, RX 9060 XT + 64 GB RAM at the setup's `STRATA_GLM_RAM_GB=46`).

### Fixed

- `glm prefill: qwen4exp's PLE rows did not allocate` (#61): the prompt's PLE row buffer is taken after the RAM tier
  gave pinned slots back, and the give-back did not count it. When pinned memory cannot be had it now comes from
  ordinary memory (the log says so once: `... no pinned memory left (the GPU driver's limit) - using ordinary memory`);
  the copies are slower, the output the same (Qwen3.8-Flash-Next UD-IQ3_XXS md5 with pinned and with ordinary memory
  forced). The same for the verify window's PLE rows.

## v1.3.206 - 2026-11-25

MemT-1.0-Flash and MemT-1.0-Nano install with one command (`./setup-deepseek.sh --model memt-flash` / `--model
memt-nano`; beta, NVIDIA, one GPU) from our prebuilt GGUFs - no trench-gguf, no CUDA toolkit with the prebuilt engine.

### Added

- `--model memt-flash`: sets up the DeepSeek V4 Flash 0731 `32G96G` L97 shards as `--quant 32G96G` does (the same folder:
  L97 already there is only checked), downloads the overlay's shard 1 from `zephel01/MemT-1.0-Flash-32G96G-GGUF`
  (`MemT-1.0-Flash-32G96G-00001-of-00004.gguf`, 9.3 GB), links L97's shards beside it as shards 2-4 (a hard link, else
  a copy, where symlinks are not allowed), packs it (`--compat-bf16 --first-wins`) and writes the config (16K context).
  Every file SHA-256 checked; the download is asked once for both repos.
- `--model memt-nano`: `zephel01/MemT-1.0-Nano-Q4_K_M-GGUF`'s `MemT-1.0-Nano-Q4_K_M.gguf` (22.1 GB), packed, the config
  with 16K context and MemT's generation_config sampling (temperature 0.7, top_p 0.95, top_k 40).
- Both stop before ROCm or the engine is touched on AMD (the memory is measured on CUDA only) and with `--gpus` (no layer
  split for MemT). Without `--context` the MemT configs get 16384, the context their numbers were measured at.
- MemT-1.0-Nano on smaller GPUs, measured (the docs and the setup said only 32 GB was): an RTX 5090 + 123 GB RAM held
  to 16 / 12 / 8 GB with `STRATA_GLM_VRAM_GB` (the rest in the RAM tier and the CPU lane), a 4K prompt + 512 tokens,
  median of 3: decode 256.2 / 237.1 / 184.2 tok/s without a memory, 244.3 / 211.8 / 175.3 with one (32 GB: 298.2 /
  270.0 in the same normal mode). At 8 GB 17.7 GB of experts were in RAM.
  An RTX 3090 (24 GB, USB4): 147.8 / 140.4 tok/s, every expert in VRAM.
- MemT-1.0-Flash on an RTX 5090 held to 24 GB, measured: decode 67.7 tok/s without a memory, 61.2 with one; the memory
  write (about 4.1 GB at the end of the expert pool) works there (3.3-3.7 s for a 325-token turn).

## v1.3.205 - 2026-11-25

MemT-1.0-Flash (MemTensor) runs with its native memory on the deepseek4 path (beta, NVIDIA), built over our DeepSeek
V4 Flash 0731 `32G96G` L97: a fact told in one turn, or a document, is answered in a new conversation through the memory
alone. With the memory off it costs no VRAM, so the expert pool is the plain L97 pack's. CLI outputs give the same bits
as v1.3.204 (7-config md5, Inkling 18 md5, Ling 4 md5).

prism-ml's Ternary Bonsai 2.5 27B runs (beta): ternary Qwen3.8-27B weights in a blockwise Hadamard basis, both of its files
(PTQ1_0 with the MTP block, Q2_0), all in VRAM from an 8 GB GPU. RTX 5090, 4K prompt + 512 tokens: decode 185.3 tok/s with
the file's MTP block, 125.5 without (Qwen3.8-27B UD-Q4_K_XL: 137.4 / 76.8); capped at 8 GB 178.6. Other models' outputs are
unchanged (7-config md5, Inkling 18 md5, Ling 4 md5, Qwen3.8-27B UD-Q4_K_XL md5 at 32 / 12 GB with and without MTP).

Inkling's DSpark gate starts an answer with plain steps and prices its first windows from them (#58): after a 250K
prompt on an RTX 3090 a short answer +4-5% over v1.3.204's opt-in pool rule, the same tokens.

### Added

- MemT-1.0-Flash (MemTensor, MIT; beta, NVIDIA). DeepSeek-V4-Flash-0731 post-trained with a memory block in each of its
  20 CSA layers (4, 6, ..., 42); the state is 64 x 512 x 512 FP32 a layer (1.25 GiB, a 1.34 GB file). Its experts are
  0731's, so `tools/memt_flash_fetch.py` (new, stdlib only, resumable) fetches only the memory files and the non-expert
  bytes of the model shards by HTTP range reads (21.9 GB of the 576 GB checkpoint), and `tools/memt_flash.py` writes an
  overlay GGUF over L97: L97's keys, MemT's non-expert backbone in L97's tensor types (`--backbone`, k-quants through
  trench-gguf's GPU quantizer; no imatrix needed - with ours the same within the quantization's spread), the memory weights Q8_0 (9.3 GB written in ~20 s; shards 2-4 link
  to L97's). No setup entry: fetch, overlay, pack and config by hand ([MANUAL](docs/MANUAL.md#memt-10-flash-native-memory-beta)).
  The server's `memory` field and memory API are Nano's. Placement: with the memory off the memory weights stay in the
  pack's mapping and no state is allocated (VRAM before the expert pool 5.95 GB, L97 5.94; the pool 23.97 GB on an
  RTX 5090). With a memory on, the read weights (1.2 GB Q8_0) and the state rounded to BF16 (0.67 GB) take the last 7
  slots of each layer's pool (2.33 GB) and the FP32 state stays in RAM; a commit or a document borrows 4.1 GB of the
  pool's tail for the write weights and an FP32 write state during the replay and gives it back. Measured on an RTX 5090
  + 123 GB RAM (iGPU lane off, default RAM tier, learned pool files, a 4K prompt + 512 tokens, median of 3): decode 77.5
  tok/s without a memory (L97 78.9), 68.2 with one; the 4K prompt 983 / 867 tok/s; a 325-token commit 3.3-3.5 s, the save
  0.7-2.7 s, a switch (`LOAD`) 1.2-1.4 s. Against a float64 forward of the HF code with the same weights: memory write
  3.3-4.5e-4, read 0.5-1.1% relative error; recall 4 of 4 facts from a committed turn and 5 of 5 from a Japanese note.
  DSpark and the MTP draft block are off for MemT, the n-gram repeats' drafts only while no memory is on (the verify
  windows do not read the memory); `--parallel` and a layer split are off.
- Ternary Bonsai 2.5 27B (prism-ml, Apache-2.0; beta, NVIDIA): `./setup-deepseek.sh --model bonsai27b` (PTQ1_0, 6.23 GB;
  `--quant Q2_0` the 7.67 GB file). The GGUF's `prism.hadamard.*` keys are read: the engine rotates each activation before
  the rotated weights (1,024-value blocks, the file's sign vectors, the grouped delta-net order before `ssm_out`), restores
  the embedding row, and rotates the F32 `ssm_alpha` / `ssm_beta` rows at load. The transform runs in registers and warp
  shuffles and writes the q8_1 blocks the products read. On the token path, the prompt path, the verify window (MTP
  drafts: the same tokens as without) and the CPU lane. The two files give the same logits (KL 0.000000 over 3,071
  positions); prompt path against token path KL 0.00015 ([MANUAL](docs/MANUAL.md#ternary-bonsai-25-27b-beta)).
- PTQ1_0 (GGUF type 143: 128 trits and an FP16 scale in 28 bytes): GPU GEMV (one decode for every column of a verify
  window), the own int8 prompt GEMM, FP16 dequantization, and the CPU lane (scalar and AVX2).

### Changed

- The server follows MemT's session rules (MemT-1.0-Nano and -Flash): once a memory holds something (its file exists),
  the prompt, the turn written back and a document start without the BOS; an empty memory keeps it.
- Qwen3.8-27B-shaped dense models that keep FFN rows in RAM split the rows at a multiple of the Hadamard block when the
  file is rotated (unchanged otherwise: 256).

### Fixed

- MemT-1.0-Nano: the n-gram repeats' drafts went through verify windows that do not read the memory, so an accepted
  draft could differ from the token path's answer with a memory on; while a memory is on (`MEMT ZERO` / `LOAD` / a
  commit) MemT models now decode a token at a time, and with it off the windows run as before (the same tokens as
  v1.3.204). Nano Q4_K_M on an RTX 5090 (a 4K prompt + 512 tokens, median of 3): decode 304.8 tok/s without a memory
  (v1.3.204 304.6, the same md5), 279.8 with one (v1.3.204's 295.5 was with those drafts); the 4K prompt 8,802 / 8,336. Recall is unchanged (19 of
  19 on the set in `recipes/memt-flash/memeval.py`; 0 without the memory).
- `tools/memt_flash.py --imatrix` read the imatrix's F32 values as bytes and so changed nothing; it now weights the
  k-quants (a grouped weight such as `attn_output_a` takes one slice a group).
- Inkling DSpark gate (#58): the answer's first 6 steps go without the drafter (`STRATA_INK_DSPARK_PROBE_FIRST`, `0`: as
  v1.3.204), so the gate knows the plain token before the first drafted step and its early rule works from the start, and
  the first windows are priced from that token instead of the drafts' confidence alone (it drew 5-8 column windows before
  anything was measured). RTX 3090, a 250K prompt, `STRATA_INK_DSPARK_POOL_LOSS=8`, 2 runs: a 256-token answer 41.4-43.5
  -> 43.2-45.2 tok/s (off 40.4-40.6), a 1,536-token answer 47.7-47.9 -> 47.7-50.3. The same tokens (Inkling 18 md5 on an
  RTX 5090 and an RTX 3090). `STRATA_INK_DSPARK_GATE_LOG=2` logs every step.
- README: a V100 SXM2 16 GB (sm_70) ran GLM-5.3-Flash IQ2_XS-32G96G at ctx 65536: a 25K prompt 652.9 tok/s, decode
  16.3 / 14.3 tok/s at 25K (reported in #57).

## v1.3.204 - 2026-11-25

MemT-1.0-Nano (MemTensor) runs with its native memory (beta, NVIDIA): a fact told in one turn is answered in a new
conversation through the memory alone, and the server takes a `memory` field and a small memory API. Ling-3.2-air's own
MTP block drafts opt-in (`STRATA_LING_MTP=1`; decode +3 to +16% on an RTX 5090 + RAM, the same tokens). Inkling's
DSpark gate measures the single token on plain steps, so drafts that lose after a long prompt on a small pool no longer
pass as wins (#58); a looser pool rule is opt-in. CLI outputs give the same bits as v1.3.203 (7-config md5, Inkling 18
md5, Ling 4 md5); Ling with MTP on gives the same tokens as off (8 of 8).

### Added

- MemT-1.0-Nano (MemTensor, Apache-2.0; beta, NVIDIA). The backbone is Qwen3.6-35B-A3B (qwen35moe); each of its 10
  full-attention layers has a memory block whose state (16 x 256 x 256 FP32 a layer, 40 MiB in all) is read while the
  model answers and written at a turn's end from a replay of the turn. `tools/memt_convert.py` makes the GGUF from the
  HF files with Abyss's own reader and writer (Q8_0, or Q4_K_M with the per-tensor types of Ornith-1.5-35B-A3B's Q4_K_M
  through trench-gguf's GPU quantizer); no setup entry, pack and config by hand ([MANUAL](docs/MANUAL.md#memt-10-nano-native-memory-beta)).
  The server takes `"memory": {"id": "<name>", "commit": true}` on a chat request (Anthropic: also `metadata.memory`):
  the answer reads that memory, and with `commit` the turn is written into it and saved to
  `STRATA_MEMT_DIR/<name>.safetensors` (default `~/.abyss/memt`; MemT's `memt-memory-v1` layout).
  `POST /v1/memory/<id>/documents {"text"}` writes a document, `GET /v1/memory` lists, `POST /v1/memory/<id>/delete`
  deletes. The engine takes `MEMT OFF|ZERO|INFO|LOAD|SAVE|COMMIT|DOC`. A request without `memory` runs the backbone
  alone. Measured on an RTX 5090 against a float64 numpy forward written from the HF code: the read with the
  reference's state KL 0.003 (Q8_0, token path; without the memory 3.01), the written state within 0.8-2.8% a layer
  (cosine >= 0.9994); MemT's README example (a kitten's name, age, food and trait told in turn 1) recalled 4 of 4 in a
  new conversation (Q8_0 CLI and server, Q4_K_M server), and a 62-token note written through `/documents` answered 2 of
  2. Q4_K_M, a 4K prompt + 512 tokens, median of 3: decode 304.6 tok/s without a memory, 295.5 with one (-3.0%),
  prompt 8,955 -> 8,362 tok/s (-6.6%).
- Ling-3.2-air (opt-in, `STRATA_LING_MTP=1`): the GGUF's NextN block (blk.42) drafts one token a step and a verify
  window checks it against the model, so the kept tokens are the model's (greedy, `STRATA_DETERMINISTIC=1`: md5 with
  the drafter equal to without it on code / prose / ja / edit after 4K and 16K, 8 of 8 at K=1 and 8 of 8 at K=3; MTP
  off equal to v1.3.201 8 of 8). The block comes from a separate file written once by
  `tools/nextn_pack.py --experts q5_0` (2.11 GB; bartowski's Q4_0 experts repacked to Q5_0 with the same values, no
  ggml). Drafts a window: `STRATA_Q35_MTP_K`, 1 for Ling. RTX 5090 + RAM (STRATA_GLM_RAM_GB=89, the 5090 serving 66%
  of the expert reads), bartowski Q4_K_M, 512 greedy tokens, median of 3 runs each under the CPU lock: decode against
  off code 4K 109.2 -> 112.7, prose 4K 114.3 -> 121.4, ja 4K 128.8 -> 139.4, edit 4K 105.3 -> 121.2, code 16K
  109.4 -> 126.7, prose 16K 109.6 -> 112.6, ja 16K 124.8 -> 133.4, edit 16K 105.2 -> 116.4 tok/s (+3 to +16%, 70-92%
  of drafts accepted); 2 or 3 drafts a window -5 to +15%. Prompts 6-8% slower (4K 1,361 -> 1,274 tok/s, 16K 2,702 ->
  2,496: the block's cache rows). Server (one request at a time, the same 8 prompts): decode +0.4 to +11%, time to
  the first token +0.14 to +0.47 s, stream gaps p95 12-19 -> 16-23 ms (edit 30-43 ms). Off by default: measured on
  this one box only, and the file is an extra setup step.
- `STRATA_INK_DSPARK_POOL_LOSS=<percent>` (opt-in, default 0 = v1.3.200's rule, #58): the Inkling drafter found beside
  the pack stays loaded when it takes at most this share of the expert pool's slots a layer. Measured with 8
  (non-deterministic greedy, 2 runs each unless said): RTX 3090 at `--max-context 262144` (102 -> 96 slots) code
  92.3-93.0 -> 118.2-125.6 tok/s, a ~3K-token reasoning answer 93.9-94.1 -> 133.0-142.6, edits +31-40%, Japanese
  +4-17%, 8K prompts +9-28%; RTX 5090 held to 24 GB at 262144 (101 -> 94) 250K prompts prose 74.3-74.6 -> 87.5-92.6,
  code 71.8 -> 84.6-102.7, 128K -4 to +12%; held to 20 / 16 GB at 65536 (117 -> 112 / 83 -> 77, 1 run) code +44 / +26%,
  8K code +32 / +27%. But prose loses: 3090 90.6-90.7 -> 87.4-89.4, 5090 at 20 GB 176.4 -> 168.3 and at 16 GB 142.5
  -> 133.7 (medians of 3; the smaller pool alone -2 to -4%), and a short prompt takes 0.15-0.25 s longer on the 3090
  (the pool, not the drafter), so it stays opt-in. `STRATA_INK_DSPARK=<file>` still loads the drafter whatever the VRAM.

### Fixed

- Inkling 2 Mini DSpark gate (`STRATA_INK_DSPARK_GATE`): the single token's rate it sets drafting against is now
  measured on plain steps (`STRATA_INK_DSPARK_PROBE`, default 256: 8 steps without the drafter early in the answer, then
  after every 256 drafted steps). It used the single tokens between windows, which run among the windows' experts and
  were twice as slow after a 32K prompt on a 24 GB pool (16.5 against 7.9 ms), so losing drafts passed as wins. RTX
  5090 held to 24 GB (`STRATA_GLM_VRAM_GB=24`), `--max-context 262144`, drafter named, a 32K prose prompt, 512 tokens:
  96.6 tok/s before (1 run), now 123.3 / 127.9 / 134.1 against 132.5 / 131.6 / 131.1 without the drafter and
  127.8 / 127.0 / 126.8 with it loaded but never drafting (what is left is its smaller expert pool). Greedy answers are
  the same tokens (Inkling 18 md5 on sm_120 and sm_86).

### Docs

- README / MODELS list orcarouter's abliterated Inkling 2 Mini GGUFs (`Mix-16G` 15.7 GB, `Mix-12G` 11.6 GB; running
  since v1.3.197, `--model inkling2mini-abl`): KL against the original model's Q8_0 (the llama.cpp reference, 3,071
  positions) 0.112 / 0.130, same top-1 86.8% / 86.1% - the abliteration's own shift, llama.cpp on the same files gives
  the same; Abyss against llama.cpp on the same file 0.0117 / 0.0071; unsloth's `_Old` DSpark drafter works with them
  (RTX 3090, code 104 -> 132 / 114 -> 132 tok/s). MemT-1.0-Nano: MANUAL (convert, pack, run, the memory API) and MODELS.

## v1.3.203 - 2026-11-25

AtomicChat's Inkling 2 Mini GGUF (`Inkling-2-Mini-AD-Q4_K`, 16.5 GB) packs and runs: on 12-16 GB cards it decodes
12-15% faster than unsloth's UD-Q4_K_XL (more of it fits in VRAM), at about twice the KL. Unsloth replaced its Inkling
DSpark drafter on 2026-11-23 with a newer layout under the same name, which Abyss does not read yet: the engine and
setup now say so in one line and name the old file (`dspark-Inkling-2-Mini-Q8_0_Old.gguf`), which the engine also finds
on its own. CLI outputs give the same bits as v1.3.202 (7-config md5, Inkling 18 md5, Ling 4 md5).

### Fixed

- Inkling 2 Mini's DSpark drafter: unsloth's `dspark-Inkling-2-Mini-Q8_0.gguf` has been, since 2026-11-23, mainline
  llama.cpp's newer dflash layout (58 tensors, 504 MB: `markov_w2`, `ctx_mix`, no `dspark_fuse`); the layout Abyss
  reads is kept there as `dspark-Inkling-2-Mini-Q8_0_Old.gguf` (54 tensors, 402 MB). The engine refused the new file
  with a line about a missing tensor, easy to miss, and ran slower without a drafter. Now: `ink dspark: not loaded -
  <file> is the newer dflash drafter layout (markov_w2, no dspark_fuse), which Abyss does not read yet - use unsloth's
  dspark-Inkling-2-Mini-Q8_0_Old.gguf (beside the pack, or STRATA_INK_DSPARK=<file>), or run without a drafter
  (STRATA_INK_DSPARK=0)`, and the engine runs on without it (the same tokens). The engine's search beside the pack
  (and setup's) looks for the `_Old` name first in each place; setup warns when the file it finds is the newer layout
  and names the old one. A `dspark-Inkling-2-Mini-Q8_0.gguf` downloaded before 2026-11-23 is the old layout and loads
  as before. The new layout itself is not read yet
- Inkling 2 Mini GGUFs whose loop controllers (`loop_{q,k,v,ffn}_ctrl_{down,gain,forget}`, 144 tensors in layers
  6-17) are Q8_0 - AtomicChat's `Inkling-2-Mini-AD-Q4_K` (16.5 GB; Q4_K gate-up, Q5_0 down experts) - pack: the
  packer refused them (`... is Q8_0: not on the inkling native set`). They are now dequantized into dense.bin as F32 -
  the values a Q8_0 block holds, exact in F32, the bytes an F32 source with those values gives - and the engine reads
  them as before (no engine change). Any other unexpected quantized tensor is still refused. ggml-org Q8_0 and unsloth
  UD-Q4_K_XL packs come out byte-identical (dense.bin / index.txt / native_experts.txt md5 unchanged). Such a file's
  controllers stay F32 on the GPU (`STRATA_INK_CTL_BF16` keeps a tensor whose values are not BF16 as F32). Measured on an
  RTX 5090 (v1.3.202 engine, iGPU off, greedy, 4K prompt + 512, median of 3, interleaved, drafter off): decode all in
  VRAM 198.3 tok/s (UD-Q4_K_XL 194.6), `STRATA_GLM_VRAM_GB=16` 177.5 (154.8), `=12` 142.0 (127.0); the 4K prompt 6,310 /
  2,698 / 2,104 tok/s (5,823 / 2,099 / 1,475). KL against Abyss's own run of the ggml-org Q8_0 (3,071 positions, token
  path): 0.0108 (EN 0.0100, JA 0.0121, code 0.0086), same top-1 96.0%; UD-Q4_K_XL the same way 0.0058 (0.0050 / 0.0070
  / 0.0045), 97.5%. Unsloth's old-layout DSpark drafter (`dspark-Inkling-2-Mini-Q8_0_Old.gguf`, `STRATA_INK_DSPARK=<file>`) works with it: a code prompt 199.7 ->
  237.8 tok/s, the same tokens (md5)

## v1.3.202 - 2026-11-24

Ling-3.2-air reads images (beta, NVIDIA) with Abyss's own CUDA encoder: three test pictures and five position-dependent
ones all answered right on an RTX 5090. Images on Qwen3.8-27B work again: a strata-vision built since v1.3.177 stopped
the server from starting (the next setup rebuilds it). After a turn cut by `max_tokens` mid-reasoning, the next turn
reuses the conversation (Ornith-1.5-35B, 9K tokens: 1,630 -> 267 ms) instead of reading it all again (#59). The kept
expert pool budget now names the context length (Inkling, Qwen3.5/3.8, Ornith, Laguna, Ling). CLI outputs give the
same bits as v1.3.201 (7-config md5, Inkling 18 md5, Ling 4 md5); a server's new prompts can differ in the last bits
(KL the same, see #59 below).

### Added

- Ling-3.2-air reads images (beta, NVIDIA): `./setup-deepseek.sh --model ling32air` asks to fetch bartowski's
  `mmproj-Ling-3.2-air-f16.gguf` (0.87 GB) and runs it with `abyss-vision`, Abyss's own CUDA encoder for this model
  (`src/vision/abyss_vision.cu`: the 27-block vision tower, its 2-D rotary and the 2x2 merger on cuBLAS, compiled with the
  engine - no llama.cpp; the server resizes pictures as the model's processor does). OpenAI `image_url`, Anthropic
  `image` blocks and images inside a `tool_result` reach the model. The picture's rows take HF's `get_rope_index`
  positions (the grid centred on the picture's position, the text after it one position later - not Qwen-VL's rule),
  read by the MLA layers' rotary with HF's pair-to-axis order. Measured on an RTX 5090 with three test pictures (shapes
  to count, Japanese + English text, a bar chart): the encoder's rows against a float64 numpy encoder written from the
  HF code, cosine 0.99975 at worst; the first 16 answer tokens against a float64 forward of the model with the same rows
  and positions, KL 0.000001-0.0103 (token path) / 0.000000-0.0065 (prompt path), the same top token at all 48 (0.67
  without the image rows); a picture encodes in 23-42 ms, a whole answer with one picture took 1.1-2.4 s; all three
  answered right (the counts, the text word for word, the chart's values). The encoder starts when a picture comes, in
  2.91 GB the engine lends it (4096 image tokens). Text-only output is unchanged (Ling md5 on 4 prompts as v1.3.201).
  Five pictures whose answer depends on where things are (the square left of the red one, the shape above the circle,
  a 3x3 letter grid's bottom-right cell, the word in the bottom-right corner, the top-right quadrant): all five
  answered right through the server; in the float64 forward the right answer's probability is the same or higher
  under HF's rule than under Qwen-VL's (0.9962 vs 0.9764 on the corner word, within 0.0001 on the other four) - both
  rules answer right, since the vision tower's own 2-D rotary already places the patches.

### Fixed

- Images on Qwen3.8-27B (and every Qwen2/2.5/3-VL, EXAONE 4.5, MiMo-VL and MiniMax-M3 projector) were broken in a
  strata-vision built since v1.3.177: `tools/vision/hy4v_patch.py` put Hy4's image-token count right after those
  projectors' `case` labels in llama.cpp's `clip.cpp`, so they counted one extra column per row. Built with setup's
  flags at the pinned commit and run on an RTX 5090: the encoder aborted in its warm-up ("expected output 4160
  tokens, got 4096") and the server with Qwen3.8-27B's images did not start. With the fix the count goes in front of
  that group: Qwen3.8-27B UD-Q4_K_XL answered both test pictures right (shapes counted 4 / 2 / 1, a 3x3 grid's
  bottom-right letter P), and Hy4-flash Maya-XS gives the same answers and token counts as before the fix. A tree
  patched before is repaired at the next setup (tools/vision changed, so it patches and rebuilds strata-vision).
- Inkling 2 Mini: the expert pool's kept budget (`pool_pin.txt`, v1.3.198) now names the context length and the
  `--parallel` setting. Inkling's KV slots sit outside what the key counted, so a budget learnt at one `--max-context`
  was used at another: a larger one did not fit and every start said so, a smaller one (within 1 GiB) left that much
  VRAM unused. The first start after the update learns the budget once again; GLM, DeepSeek V4 / V4.1 and Hy4 keys are unchanged.
- Qwen3.5 / Qwen3.8, Ornith, Laguna and Ling: the same for their kept expert pool budget - their attention caches and
  states sit outside what the key counted, so the key now names the context length and the `--kv` cache format. The
  first start after the update learns the budget once again.
- A turn cut by `max_tokens` mid-reasoning (empty answer) no longer makes the next turn read the whole conversation
  again (#59). The server drops an empty assistant turn, so the next prompt did not start with the engine's snapshot
  (taken just before the prompt's last token); the snapshot is now kept where the prompt's last message ends (GEN key
  `snap_at=`, `STRATA_SNAP_AT=0` = as before). RTX 5090, Ornith-1.5-35B-A3B Q4_K_M, a 9K-token first turn cut at 48
  tokens, the next turn sent as an OpenAI client does (`content: ""`): cache_n 0 / prompt_n 9,059, 1,630 ms -> cache_n
  9,035 / prompt_n 24, 267 ms. Every model but Inkling had it (checked with each model's template and tokenizer:
  Qwen3.5/3.8, Ornith, Laguna, Ling, GLM-5.3, DeepSeek V4 / V4.1, Hy4). A new prompt's answers can differ from v1.3.201's
  in the last bits (the generation prompt's 4-5 tokens are read after the snapshot, as a reused turn already reads
  them; sum order only): teacher-forced on the same 768 answer tokens (code / prose / Japanese prompts of 2.9-5.4K
  tokens), the KL to a token-path-only reading is the same as before - Ornith-1.5-35B-A3B 1.19e-2 -> 1.13e-2 (top-1
  97.1% -> 97.0%), Qwen3.8 UD-IQ3_XXS 3.53e-3 -> 3.62e-3 (97.5% -> 97.8%). Its first token comes ~55 ms later at
  9-10K tokens (1,752-1,766 -> 1,805-1,818 ms); the CLI is unchanged (7-config md5).

## v1.3.201 - 2026-11-24

Ling-3.2-air (inclusionAI) runs as a text-only beta from bartowski's public Q4_K_M as it is: on an RTX 5090 + RAM a 4K
prompt 2,061 tok/s and decode 142.8 tok/s, 16K 3,092 / 120.7; several conversations kept apart (a thread coming back
answers in 2.1-3.8 s instead of 7.1-19.2 s, the same answers). Other models give the same bits as v1.3.200 (7-config
md5, Inkling 18 md5).

Ling-3.2-air (inclusionAI, `bailingmoe3`: 42 layers - 35 KDA linear-attention layers and 7 MLA layers -, 512 experts,
top-8 with group-limited routing) runs as a text-only beta, from bartowski's public Q4_K_M as it is.

### Added

- Ling-3.2-air (beta, text only): `./setup-deepseek.sh --model ling32air --download-model` fetches bartowski's
  [Ling-3.2-air-GGUF](https://huggingface.co/bartowski/Ling-3.2-air-GGUF) Q4_K_M (3 shards, 80.4 GB), packs it and writes
  the run config (temperature 1.0, top-p 0.95, top-k 20, the model's generation config). Decode: the KDA layers' conv,
  gates and recurrence, the MLA layers' absorbed attention, the group-limited router, the per-layer SwiGLU limits.
  Prompts: the batched KDA kernels, a tensor-core flash attention for the MLA layers (`STRATA_LING_PROMPT_ATTN=0` goes
  back to one row at a time) and the group-limited batched router. The server stops on `<|role_end|>`. Not yet: the MTP
  block (dropped at pack time), images.
  RTX 5090 (PCIe Gen4 x4) + 123 GB RAM, iGPU lane off, 512 tokens, median of 3: a 4K prompt 2,061 tok/s, decode
  142.8 tok/s; a 16K prompt 3,092 tok/s, decode 120.7 tok/s; VRAM 4.8 GB + a 25.1 GB expert pool, RAM tier 49.7 GB (all
  experts in VRAM or RAM). Server, 8 chat answers (EN / JA / code, thinking on, 200-700 tokens): on the very first
  start (no usage profile yet) decode 88-116 tok/s, median 99; from the next start (the profile learned from those ~4K
  tokens) 124-141, median 135; TTFT 0.13-0.38 s. KL on 96 positions of a mixed text against a float64 numpy forward written from the HF
  modeling code: 0.0165 (token path) / 0.0108 (prompt path) against the same file's weights (the engine's own error);
  0.031 / 0.029 against our Q8_0's weights (our own plain Q4_K_M: 0.057 / 0.055).
- Ling-3.2-air: conversation slots (`STRATA_GLM_SLOTS`, 8 by default as on Qwen3.8 / Ornith). A conversation set aside
  keeps the KDA layers' recurrent states and conv rows (the snapshot) and the MLA layers' latent cache rows, in host
  RAM first, then files; 79 MB + 8.2 KB a token (0.37 GB at 35.7K tokens), no VRAM. RTX 5090, bartowski Q4_K_M, 65,536
  context, four Claude-Code-like threads of 35.7K / 24.5K / 14.8K / 10.2K tokens taking turns (A B C D B A D C A, 512-token
  answers, deterministic): every answer the same as the thread run alone (9 of 9, also with every switch through a
  slot); a thread coming back starts answering in 2.1-3.8 s instead of 7.1-19.2 s (the whole prompt read again with
  `STRATA_GLM_SLOTS=0`); setting aside / taking back 0.0-0.1 s, the rest is the new turn's 140-535 tokens.
- The fast path runs MoE layers whose gate is Q4_K and up Q6_K (or the other way round): bartowski's Ling-3.2-air
  Q4_K_M has them in layers 2-10.
- The GGUF keeps `rope.dimension_sections` [8, 12, 12, 0] from llama.cpp's VL conversion; Abyss does not read it and
  rotates interleaved pairs as the model does (perplexity of our Q4_K_M in llama.cpp on the same text: 15.45 with the
  sections, 14.78 with them zeroed).

### Fixed

- Setup finds a model that sits in a plain mirror of its Hugging Face repo - a quant's file at the repo's top level,
  e.g. `<data>/models/unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_XL.gguf` - and links it into its quant folder
  (where the pack and the config go) instead of stopping at "the model is not downloaded" (#56).

## v1.3.200 - 2026-11-24

Inkling 2 Mini's DSpark drafter is on by default when its file is on disk and it leaves the expert pool as it is: on an
RTX 5090 code 195 -> 215 tok/s, edits 196 -> 219-224, the answer after a 7.8K prompt 190 -> 273, the same answers
(greedy md5); prose and Japanese within -1.2%. Where its VRAM would push experts into RAM it stays off and says so.
Other models give the same bits as v1.3.199 (7-config md5; Inkling 18 md5 and `--parallel` md5 on the 5090 and a 3090).

### Changed

- **Inkling 2 Mini's DSpark drafter is on by default** when unsloth's `dspark-Inkling-2-Mini-Q8_0.gguf` is on disk where
  setup and the Hugging Face repo keep it (`<data>/models/unsloth/Inkling-2-Mini-GGUF/dspark/`, or next to the pack's
  folders; the abliterated model's pack finds it there too; nothing is downloaded). `STRATA_INK_DSPARK` unset now
  means auto: the engine loads the file, then keeps it only when the expert pool comes out as it would without it -
  the same slots a layer, and every expert with the prompt's tail or the spares on top where the card had that room.
  Otherwise it frees the drafter again and says so in one line (`ink dspark: off - its 0.66 GB would come out of the
  expert pool (119 -> 113 slots a layer ...)`), because its VRAM would push experts into RAM. The kept tokens are the
  target's either way (greedy md5 equal). RTX 5090, UD-Q4_K_XL, the server's single lane through the engine's pipe,
  `--max-context 65536` (setup's), 2 starts each, drafter off -> auto, a request's tok/s after its first token:
  - greedy: code 195.5 / 194.8 -> 214.9 / 214.8, edit 196.7 / 196.0 -> 218.7 / 224.3, a 7,822-token prompt's answer
    190.2 / 189.2 -> 272.8 / 272.9, its follow-up 190.8 / 189.7 -> 262.4 / 242.1, prose 196.6 / 195.9 -> 199.0 /
    197.6; Japanese 196.5 / 195.7 -> 193.5 / 193.7 (-1.2%);
  - sampled as the config does (temperature 1.0, top_k 50; the answers differ run to run): code 191.4 / 191.5 ->
    265.0 / 218.5, edit 192.6 / 192.4 -> 208.3 / 204.2, the 7,822-token prompt 186.3 / 186.4 -> 257.4 / 189.4, its
    follow-up 186.7 / 186.8 -> 233.1 / 220.8, Japanese 192.2 / 192.4 -> 205.5 / 189.9, prose 192.2 / 192.3 -> 190.9
    / 189.4 (-1.1%);
  - the first token as before (0.04-0.07 s on short prompts; 7,822 tokens 0.89 -> 0.91-0.92 s); the largest gap
    between two streamed tokens 5.3-9.1 -> 11.7-21.1 ms (p99 5.3-5.4 -> 11.0-17.5 ms), since a verify window gives
    several tokens at once.

  RTX 3090 (24 GB), `--max-context 65536`: kept with UD-Q4_K_XL and orcarouter's Mix-16G (128 slots a layer either
  way; code 98.4 -> 116.5 and 102.7 -> 130.4 tok/s, prose 97.8 -> 96.0 and 102.3 -> 100.0, 8K code 91.8 -> 106.6 and
  96.1 -> 121.2; one run each). UD-Q4_K_XL at `--max-context 196608`: left off (119 -> 113 slots); loaded anyway
  there it gave code 112.6 / 100.8 against 94.2 / 94.2 tok/s but prose 91.9 / 91.1 against 94.5 / 93.7 and the short
  prompt 813-899 against 670-714 ms. RTX 5090 with `STRATA_GLM_VRAM_GB=20` / `16`: off (117 -> 112, 83 -> 77 slots).
  Not loaded on its own under `STRATA_DETERMINISTIC=1`: there the tiers stay where they start and the CPU lane is off,
  so a verify window's columns fetch the RAM-tier experts they route over PCIe one by one (RTX 5090, a 165K prompt,
  1,024 tokens: RAM fetches 3.1 -> 9.2 a token, 85.0 -> 62.0 tok/s; with the CPU lane back the drafter wins there
  too, 34.0 -> 42.6, the same md5). That mode is a test switch nothing sets by default; the md5 tests name the file.
  Nor with `--parallel` above 1 (the drafter reads one conversation; `--parallel` md5s unchanged), a layer split,
  unified memory or HIP. `STRATA_INK_DSPARK=0` (`off` / `none`) keeps it off; `=<file>` loads it whatever the VRAM,
  as before.
- Setup (`--model inkling2mini` / `inkling2mini-abl`) no longer names the drafter in the config's env: the engine
  finds it. `--no-dspark` writes `STRATA_INK_DSPARK=0`. A config whose env names the file setup found (setups
  v1.3.195-v1.3.199 wrote it, which loaded it whatever the VRAM) loses that line when setup runs again; a config that
  names another file keeps it.

## v1.3.199 - 2026-11-24

Hy4-flash now computes its Engram gates as the model does: the gate norms add FP32's machine epsilon, not bf16's 2^-7.
Against the model's own math on the BF16 weights, Q8_0's KL falls to 0.03-0.12 (from 0.36-1.38) on mixed, Japanese,
English and code text, and JSON / code answers no longer pick up stray tokens. Other models give the same bits as v1.3.198
(7-config md5).

### Changed

- Hy4-flash: the Engram gate's norms (value, key, stream) add FP32's machine epsilon (1.19e-7) instead of bf16's 2^-7, as the
  model's reference code does (`RMSNorm(eps=None)` adds FP32's epsilon for BF16 inputs too). The old value shrank the small
  layer-1/11 streams and opened the gates 2-8x. KL against the reference math on the BF16 weights (mixed 457 tokens, ja / en /
  code 1,024 each): Q8_0 1.21 / 0.46 / 1.38 / 0.36 -> 0.12 / 0.11 / 0.04 / 0.03, top-1 agreement 67-81% -> 90-93%; our 32G96G
  pack C 1.25 / 0.71 / 1.47 / 0.31 -> 0.57 / 0.51 / 0.74 / 0.21. JSON / code stray answers (pack C, 48) 2 -> 0. Decode speed
  the same. Other models give the same bits (7-config md5). `STRATA_HY4_ENG_EPS=0.0078125` brings the old value back.

## v1.3.198 - 2026-11-24

Inkling 2 Mini's `"parallel"` (beta, opt-in) keeps every answer the same on a 24 GB card too (an RTX 3090 gave other
answers on each start), pauses the running streams far less while a long prompt is read (8K prompt: 161 -> 37 ms on an
RTX 5090), and routes 8 streams at once (+3% each: 59.8-62.8 tok/s, 457 together). The expert pool keeps its budget per
card + pack + config, so every start carves the same slots. The defaults give the same bits as v1.3.197 (7-config md5
check, Inkling 6 prompts x 3 modes, 45 concurrent requests on the 5090 and 71 on the 3090 equal to their answers alone).

### Changed

- **Inkling `"parallel"`: decode steps inside a long prompt's chunks.** A prompt read while other requests decode is
  read in the prompt path's chunks as before, and inside each chunk the running streams take a decode step after every
  8 of its 48 layer passes (`STRATA_PAR_YIELD`; the chunk's sums are unchanged, so the same answers). The finished
  prompt's conversation is copied off the card on a copy stream while the others go on (`STRATA_PAR_SNAP_ASYNC`).
  RTX 5090, UD-Q4_K_XL: the running streams' longest pause while an 8K prompt is read 161 -> 37 ms (38 ms for a 32K
  one, 161-209 before), the 8K prompt's first token 1.50 -> 1.44 s.
- **Inkling `"parallel"`: 4 or more streams route at once.** When no stream of a launch changes the shared expert state
  (every chosen expert in VRAM, no CPU lane, no helper), every column routes at once instead of one after another - the
  same plans and requests (`STRATA_GLM_ROUTE_QUIET`, on for Inkling; `STRATA_GLM_ROUTE_QUIET_MIN` 4). RTX 5090, 8 at
  once: 59.1 -> 61.0 tok/s each (the route 38.7 -> 18.4 us a layer). Other models keep their routing (the 6 other
  configs' decode within run-to-run noise).
- **The expert pool's budget is kept** (`STRATA_GLM_POOL_PIN`, on). The budget the first start measures is saved in
  `pool_pin.txt` beside the pack (MiB; keyed by the GPU UUID, its VRAM, the layers, the bytes held before the pool,
  the build and the VRAM settings), and later starts carve the same pool whatever other processes hold that day - the
  slots a layer, and with them the answers, no longer follow each start's free VRAM. A start with less free VRAM than
  saved uses what is free for that start only (one line says so) and saves nothing; 1 GiB more free than saved measures
  again. DeepSeek V4.1 JA256, RTX 5090: 11 starts, 67 slots a layer every time, the same md5. `=0`: as before;
  `=reset`: measure again.

### Fixed

- **Inkling `"parallel"` answers changed from start to start on a 24 GB card.** The prompt buffers of the lane's own
  scratch were bound onto the expert pool's tail as well, which on an RTX 3090 overlapped live expert slots; the own
  scratch is now kept to itself. RTX 3090, UD-Q4_K_XL: 2 at once 9/9 and 8 at once 62/62 equal across starts (a
  cancelled request too); one request 99 tok/s, 8 at once 26.6 each.

## v1.3.197 - 2026-11-24

Inkling 2 Mini serves several requests at once (opt-in `"parallel"`, beta): on an RTX 5090 one request 196 tok/s, 4 at
once 90-92 each (342 together), 8 at once 58-61 (453), every concurrent answer the same as the request alone (md5).
orcarouter's Inkling-2-Mini-abliterated Mix GGUFs run (`--model inkling2mini-abl`; Mix-16G's load and prompt path
fixed). `STRATA_INK_FP4ACT=2` (opt-in, lossy, RTX 50) takes Inkling's 16K prompt 9,075 -> 11,798 tok/s at KL 0.0059
(exact 0.0056). The defaults give the same bits as v1.3.196 (Inkling 6 prompts x 3 modes, 7-config md5 check).

### Added

- **Several requests at once (Inkling 2 Mini, beta, opt-in).** `"parallel": N` in the run config (or `--parallel N` /
  `auto`) lets the engine decode up to 8 requests together: one pass through the weights a step serves every running
  request, each row computing exactly what that request computes alone - every concurrent answer is bit for bit its
  answer alone (md5 checked on every request of the measurements), and a request alone runs the usual token path. A
  new request joins at once (its prompt is read between decode steps, in the prompt path's chunks with half of each
  chunk's time given back to the running streams), a cancelled request ends alone, each request's lane keeps its
  conversation for the next turn, and every lane is allocated at start (no out-of-memory later; a request beyond N
  waits in the queue). The server's `/slots` and `/props` report N slots. RTX 5090, UD-Q4_K_XL, 512 tokens: one
  request 196 tok/s; 2 at once 127-129 each (252 together), 4 at once 90-92 (342), 8 at once 58-61 (453); a new
  request's first token 0.01-0.3 s while others run, and the running streams' longest pause 8-54 ms (164 ms while an
  8K prompt is read). The lane count is cut to what leaves every expert in VRAM (an expert outside it changes the
  answers): 8 at 16K tokens, 4 at 40960 on a 32 GB card. A short prompt is read before the rest of a long one (a
  question 1 s after a 32K context: first token 1.5 s, 9.4 s in arrival order). A prompt longer than the prompt path's
  chunk (1,280 tokens on a 32 GB card) is read in those chunks, so its answer can differ in the last bits from
  `"parallel": 1` (one 32K piece; only the sum order differs, as with another `--prefill` chunk) - and is the same
  alone or among others. Default 1: unchanged. Not with the drafters, images, per-request uncensor switches or
  penalties (see the manual).

- **Inkling 2 Mini abliterated (orcarouter's Mix GGUFs).** `./setup-deepseek.sh --model inkling2mini-abl` sets up
  [orcarouter/Inkling-2-Mini-abliterated-GGUF](https://huggingface.co/orcarouter/Inkling-2-Mini-abliterated-GGUF):
  `Mix-16G` (15.7 GB, the default) or `--quant Mix-12G` (11.6 GB), both all in VRAM on a 16-24 GB GPU. They are
  `inkling2_loop` files with per-layer mixed stock llama.cpp types. Unsloth's Inkling DSpark drafter fits them too;
  setup names it when it is on disk where `--model inkling2mini` keeps it (greedy answers the same tokens, md5
  checked). RTX 5090, code 512 tokens: Mix-16G 194.5 tok/s (DSpark 275.4), Mix-12G 215.2 (287.7); a 7,217-token prompt
  7,265 / 7,787 tok/s. KL against the original model's Q8_0 0.112 (16G) / 0.130 (12G) is the abliteration's: llama.cpp
  on the same files gives 0.113 / 0.129, and Abyss against llama.cpp on the same file is 0.0117 / 0.0071.

- **FP4 activations for Inkling 2 Mini prompts (opt-in, lossy).** `STRATA_INK_FP4ACT=1` / `2` (default `0` = the exact
  path, the same bits as before): prompts on CUDA sm_120 (RTX 50 series) multiply the NVFP4 experts with FP4
  activations on the block-scaled FP4 tensor cores (`mma.sync ... kind::mxf4nvf4`) - one FP4 term a value (`1`) or two
  (`2`: the first term's residual quantized the same way, about 8 bits) - with gate/up, the experts' scales and the
  SwiGLU in one product. RTX 5090, UD-Q4_K_XL, server, 16K prompt, median of 6: 9,075 -> 13,122 tok/s (`1`, +45%) /
  11,798 (`2`, +30%). Prompt-path KL against the llama.cpp Q8_0 reference (3,071 positions): 0.0056 exact, 0.0141
  (`1`), 0.0059 (`2`; the Japanese third 0.0059 -> 0.0077, and on three Japanese-only texts `2` is 0.0048 off the
  exact path, as on mixed text). Hidden-test coding 5/5, 8K / 32K needles and Japanese answers alike on all three. `2`
  is the one to use; decode, the verify window and DSpark are unchanged. HIP and other GPUs keep the exact path.

### Changed

- **Inkling 2 Mini's verify window** gives each of its 8 columns its own expert scratch set, so 7- and 8-wide windows
  run their experts in the column-batched launches too (same bits; also DSpark's widest windows).
- **Inkling 2 Mini's conversation snapshot** moves only the window rings' rows the conversation has written: a short
  prompt's snapshot ~75 ms -> about 2 ms on PCIe Gen4 x4 (the whole 3,072-row rings, ~0.5 GB, went over the bus before).

### Fixed

- **Inkling Mix-16G stopped at load** with `unresolved weights: blk.N.ffn_down_exps.scale`: an NVFP4 expert tensor's
  second-level scale was required on both expert tensors of the layer. Mix-16G has NVFP4 gate/up with its scale over
  IQ4_NL / Q5_1 down experts without one. Each scale is now looked up on its own; an NVFP4 tensor without its scale is
  still refused.
- **Mix-16G prompts ran token by token** (7 layers with NVFP4 gate/up over Q5_1 down: the prompt path covered neither
  pair). Q5_1 experts now go through the prompt MMQ in a layer the FP16 path cannot take whole. RTX 3090, 7,217-token
  prompt: ~100 -> 1,700-1,930 tok/s. Layers and models the prompt path already took keep their kernels and bits.

## v1.3.196 - 2026-11-23

Inkling 2 Mini is faster with the same tokens: the loop controllers as BF16 and the depth-attention mix in one launch
together take decode 189.8 -> 197.6 tok/s (+4.1%) and the 16K prompt 8373 -> 9053 tok/s (+8.1%) on an RTX 5090
(server, median of 3). GLM-5.3-Flash's 16K prompt +11.8% (plan tables through a host-mapped kernel), DeepSeek V4.1
decode +2.2% (the SSD kept awake for the Engram rows). A config's `"gpu"` takes a card's UUID, and
`abyss --list-gpus` lists the cards. A qwen35 layer split reuses the conversation again (#55). Other models give the
same bits as v1.3.195 (7-config md5 check).

### Added

- **GPUs by UUID.** A config's `"gpu"` (and the server's `--gpu`) also takes a card's UUID or a unique start of it
  (`"gpu": ["GPU-88044da7"]`, as `nvidia-smi -L` prints it; AMD: `rocm-smi --showuniqueid`), besides the numbers,
  which keep working. GPU numbers follow the PCI bus order and move when a card is attached or removed: an RTX 3090 on
  USB4 at bus 03 became number 0 and `"gpu": [0]` ran on it instead of the RTX 5090 at bus c5. The new
  `abyss --list-gpus` prints every card's number, UUID, PCI address and name from the runtime itself; the launchers
  turn a UUID into today's number with it at every start and set `CUDA_VISIBLE_DEVICES` / `HIP_VISIBLE_DEVICES` by
  number as before (a UUID no card has, or one that matches several, stops the start with the cards found). The
  engine names each card it runs on at start: `CUDA0 = NVIDIA GeForce RTX 5090 (UUID GPU-88044da7, PCI
  0000:c5:00.0)`. Setup still writes numbers. AMD on Windows: whether the driver reports a UUID is unchecked.

### Fixed

- A layer split of a qwen35-family model (Ornith, Qwen3.5) reuses the conversation in the model again: a chat's next
  turn read the whole conversation from the start (#55: Ornith-1.5-122B split [0,24) / [24,48), second turn
  `cache_n` 0 / `prompt_n` 2707, against 2675 / 32 unsplit). The state saved before the prompt's last token (the
  delta-net states and conv rows the next turn starts from) covered one part only and was skipped on a split; every
  part now saves and restores its own layers. On one RTX 5090 split in two parts
  (`STRATA_GLM_SPLIT_SAME=1`), Ornith-1.5-35B-A3B and Ornith-1.5-122B 24G64G: second turn `cache_n` 1600 /
  `prompt_n` 64-70 split as unsplit, with the same answers as the unsplit run. Qwen3.8's split (its later parts
  behind a port) still reads the conversation again; GLM-5.3 and DeepSeek V4 splits already reused it.
- `STRATA_GLM_LANE_PROF`'s GB/s counts each call's experts at their own layer's size. It used the size of the layer
  the 4,096th call landed on, so a model whose layers mix expert types (DeepSeek V4.1 Compact JA256) printed a
  misleading 65.6 -> 97.9 GB/s "slow start": the time an expert takes was the same in both halves. Diagnostic only.

### Changed

- Inkling 2 Mini: the loop controllers' rows (unsloth's F32 down / gain / forget, 144 tensors) are kept as BF16 on
  the GPU. Every value in them is a BF16 value (checked per tensor at load; a tensor with any other value stays
  F32), and their GEMVs add the same products in the same order as before, so the output is the same bits (Inkling
  md5 and the KL rows unchanged). RTX 5090, UD-Q4_K_XL, server mode: decode 189.7 -> 193.0 tok/s, the 16K prompt
  unchanged. `STRATA_INK_CTL_BF16=0` keeps the F32 rows; AMD keeps them unless it is `1`. `STRATA_INK_CTL_SPLIT=2/4`
  (opt-in, another sum order) splits the controllers' down rows over 2 / 4 warps: `2` 193.0 tok/s (no gain), `4`
  195.1 tok/s with KL 0.005687 -> 0.005681 but Japanese 0.0068 -> 0.0071, so neither is the default.
- Inkling 2 Mini decode: the depth-attention mix (with the post convolution before it and the norms or controller
  input norms after it) is one launch instead of two - the chunk blocks' sums, the softmax and the weighted sums,
  then the norms in the last blocks, waiting for each other through a counter - with every sum added in the old
  order, so the tokens are the same (md5 on 6 prompts with and without the verify window and DSpark). RTX 5090,
  UD-Q4_K_XL, server, median of 3: prose 189.8 -> 195.0 tok/s, code 189.7 -> 195.1. `STRATA_INK_MIX1=0`: the two
  launches. HIP keeps the two.
- Inkling 2 Mini prompts (128 rows and more a step): the depth-attention mix, the post convolution and residual add
  before it and the norms and FP16 copies after it are one launch a row instead of several, every sum in the old
  order, so the tokens are the same (md5 on the 8K code and edit prompts, with and without the verify window and
  DSpark). RTX 5090, UD-Q4_K_XL, server, median of 3: 16K prompt prose 8343 -> 9074 tok/s (+8.8%), code 8383 -> 9083
  (+8.4%), 2,048 tokens 6845 -> 7278 (+6.3%), 512 tokens 3303 -> 3386 (+2.5%); shorter prompts keep the old launches.
  `STRATA_INK_MIX1=0` turns this off too. HIP keeps the old launches.
- Prompts: each MoE layer's plan tables (a few KB) go to the GPU through a kernel that reads them host-mapped instead
  of a copy. The copy queued on the single host-to-device copy engine behind the prestage copies still running for
  that layer, so the GPU and the CPU lane both waited ~60 ms a layer, and the staging ring then stalled behind the
  resident experts. GLM-5.3-Flash (Maya-S-v2 IQ2_XXS) 16K prompt on an RTX 5090 at Gen4 x4: 1591 -> 1779 tok/s
  (+11.8%); DeepSeek V4 0731 and V4.1 unchanged (their adaptive prestage leaves little in flight). Same output bits.
  `STRATA_GLM_PREFILL_PLAN_COPY=1` restores the copies.
- DeepSeek V4.1 on Linux keeps the SSD awake between decode tokens (`STRATA_DS41_ENGRAM_KEEPAWAKE`, default a 4 KiB
  read every 1000 us while tokens come, `0` off): an NVMe drive idle for the ~15 ms between two tokens' Engram row
  reads answered them 3-4x slower, and layer 1 waits on them. RTX 5090 + Lexar NM790, V4.1 JA256, p4k + 512 tokens:
  the first table's rows ready 836-1,038 -> 616-807 us a token, decode median 64.0 -> 65.4 tok/s. Same outputs.
  `STRATA_DS41_ENGRAM_PROF=1` (diagnostic) prints the background reader's timings every 256 tokens.
- `STRATA_GLM_HC3_V41` is read on NVIDIA too (default off there, on with HIP as before): `1` runs DeepSeek V4.1's
  mHC read as hc3 on CUDA. RTX 5090, V4.1 JA256, p4k + 512 tokens, n-gram drafts off: decode median 65.1 -> 67.9
  tok/s (+4%), but the KL on the 8 held-out sequences went up on 7 of 8 (mean 0.3815 -> 0.3839), so it stays opt-in.
  Documented in the manual.

### Docs

- MANUAL / SETTINGS no longer point bigger-RAM boxes to `STRATA_GLM_RAM_GB=60` (a 94 GB box's value). On a 123 GB
  box (RTX 5090, GLM-5.3-Flash Maya-S-v2 IQ2_XXS) 60 left experts on the SSD at long contexts; 66 cut the SSD waits
  from 5-7 to 0.2-2 ms a token: decode 37.8 -> 50.7 tok/s at 60K, 40.3 -> 49.5 at 125K, 33.3 -> 42.1 at 250K. No
  default changed (unset, the tier is sized from the free RAM).

## v1.3.195 - 2026-11-23

Setup turns on Inkling 2 Mini's DSpark drafter again when its file is on disk: with v1.3.194's verify window graph it
wins on code, edits, Japanese answer text (181.1 -> 237.6 tok/s at 1,024 tokens on an RTX 5090) and after long
prompts, and loses 1-3% only on English thinking and prose - the same tokens bit for bit. `--prefill 0` keeps every
expert in VRAM when they fit (Inkling 182.4 -> 188.8 tok/s). Hardening from a review of Strata v0.2.20's fixes (prompt
chunk cap, NVFP4 scale guard, CPU code kept to its instruction set, Windows VRAM margin). Other models give the same
bits as v1.3.194 (7-config md5 check).

### Fixed

- `--prefill 0` on a discrete card that holds every expert keeps them all in VRAM. The pool stopped at one slot per
  expert, and each layer's three spare slots came out of those, so three experts a layer stayed in RAM (Inkling 2
  Mini on an RTX 5090: 72 experts, 99.4-99.9% VRAM hits); the spares now get their own slots when they fit, as with
  `--prefill auto`'s prompt tail on top. Inkling 2 Mini prose, `--prefill 0`: 182.4 -> 188.8 tok/s, same tokens bit
  for bit. `--prefill auto` (the server's default) and unified memory are unchanged.
- A prompt chunk given by hand (`--prefill N` / `STRATA_GLM_PREFILL=N`) is held to 32768 tokens, the auto limit, with
  a `NOTE:` line on stderr. Many prompt kernels carry the chunk's token count in their grid's y/z size, whose limit is
  65535: a chunk of 65536 tokens or more (possible on a large-VRAM or unified-memory box) failed those launches.
- The non-exact light expert kernel of the prompt path (`rows_experts`) no longer takes a layer with NVFP4 per-expert
  scales (`.scale`); such a layer goes through the expert sets, which apply them. No current GGUF reaches this case
  (it needs IQ2_XXS / IQ3_XXS / IQ1_S gate/up and down with `.scale`); same bits on every model.
- `lane_q81_impl.hpp`'s inline helpers sit in an anonymous namespace (as `own_dot_body.hpp`'s), so the AVX-512 and
  the AVX2 / baseline CPU files that include it each keep their own copy: the linker can no longer pick an AVX-512
  out-of-line body for an AVX2 caller. Same code today (all inlined at -O1 and up).
- `lane_q81_vbmi_type` also checks `cpu_avx512_ok()` itself (before building its tables), so the AVX-512 VBMI path
  can never run on a CPU without it, whatever the caller checked. Same behavior on every CPU that has it.

### Changed

- Setup turns on Inkling 2 Mini's DSpark drafter again: `./setup-deepseek.sh --model inkling2mini` names
  `dspark-Inkling-2-Mini-Q8_0.gguf` in the config's env (`STRATA_INK_DSPARK`) when the file is already on disk
  (`<data>/models/unsloth/Inkling-2-Mini-GGUF/dspark/`, the Hugging Face repo's folder; setup does not download it);
  `--no-dspark` takes it out (the file stays). NVIDIA, one GPU. With v1.3.194's verify window graph it wins on code,
  edits, Japanese answer text (181.1 -> 237.6 tok/s at 1,024 tokens) and after long prompts (165K 97-98 -> 112-120);
  only English thinking and prose lose 1-3%. v1.3.194's "Japanese 183.1 -> 180.0" was a 512-token run that is
  mostly English thinking.
- Windows only: the VRAM left free beside the expert pool is 2 GB on a CUDA card above 12.5 GB (was 1.5 GB) and 1.5
  GB on a smaller card, for Qwen3.8 (q4x) and for the dense path's `--vram-reserve-mib` default (was 700 MB), so a
  browser or the desktop taking VRAM after the load is less likely to push the NVIDIA driver into its Sysmem
  Fallback (host RAM, silently slow). docs/WINDOWS turns that fallback off in the NVIDIA Control Panel. Linux and
  HIP are unchanged. Not built on Windows.

## v1.3.194 - 2026-11-23

Inkling 2 Mini's verify window runs from CUDA graphs with fused kernels, so its opt-in DSpark drafter
(`STRATA_INK_DSPARK`) now also wins after long prompts (165K: 97-98 -> 112-116 tok/s) and is about even on prose and
Japanese, with code / edits at 217-235 tok/s on an RTX 5090 - the same tokens bit for bit. Fixes: Inkling 2's tokenizer
(`ignore_merges`), `reasoning_effort: "minimal"` and XML-form tool calls; Qwen-form tool-call values holding closing
tags; qwen35moe (Ornith) split across GPUs (#55). Other models give the same bits as v1.3.193 (7-config md5 check).

### Changed

- Inkling 2 Mini's verify window (`STRATA_INK_DRAFT` / `STRATA_INK_DSPARK`) runs from one CUDA graph a width and
  attention split grid (`STRATA_INK_WIN_GRAPH`, default on), its head and argmax inside the graph; a key is captured
  after its 6th window and the split grid is rounded up to a power of two (8 at the least), so a long answer needs a
  few graphs. The window's small kernels are fused as the token path's (`STRATA_INK_FUSE`): a mix and its norms in two
  launches, the post conv and the FFN's add folded into the next mix; its attention rows of one split lie together
  (L2 reuse at long contexts), its KV-head post-projection a block of threads, and its launches use PDL. Same kernels'
  arithmetic, the same tokens bit for bit (off / lookup / dspark md5s equal, and equal to v1.3.193's). A 2-column
  window 9.2 -> 7.9 ms (RTX 5090, prose). With the drafter (RTX 5090, UD-Q4_K_XL, median of 3, 512 tokens): code
  223.4 tok/s, edit 241.2, 8K code 236.8, 8K edit 244.5 (without it 182-185); 1,024 tokens after a 165K prompt prose
  97.4 -> 108.7 and code 97.2 -> 117-158, which were 98.0 -> 93.0 in v1.3.193. Prose 183.0 -> 180.4 and Japanese
  182.8 -> 177.8 still lose a little, so the drafter stays opt-in.
- The DSpark gate (`STRATA_INK_DSPARK_GATE`) ends a measure early as a loss when its first 4 drafted steps run below
  0.85 of the single token's rate (`STRATA_INK_DSPARK_GATE_EARLY`), and steps that captured a CUDA graph are left out
  of the cost tables and the gate. `STRATA_INK_DSPARK_GATE_LOG=1` prints each measure.
- The DSpark drafter's context rows of single tokens are deferred (`STRATA_INK_DSPARK_DEFER`, default on): they wait
  in its accumulators (up to 64 rows, the token graph's taps write the row from its position word) and are committed
  in one pass before the next draft, verify window or prompt chunk, instead of ~12 small launches behind every token.
  The same rows, the same drafts (dump compared position by position), the same tokens (md5). Where the gate rests the
  drafter the commits mostly go (RTX 5090, deterministic prose 175.1 -> 176.3 tok/s); the drafter loaded but resting
  still costs ~0.8% (deterministic prose 179.0 -> 177.6: its four taps in the token graph). Test knobs:
  `STRATA_INK_DSPARK_GATE_FIRST`, `STRATA_INK_DSPARK_GATE_AFTER0`, `STRATA_INK_WIN_CAP_AFTER` (as before by default).

### Fixed

- Inkling 2 tokenizer: a piece that is itself a vocabulary entry is now that one token (`ignore_merges`, as the
  model's tokenizer.json sets it). 337 entries the merges cannot build (`kwargs`, `について`, `ファイル`, `VBORw` in
  base64 PNG data, `Aleksandr`, ...) came out as 2-4 tokens the model never saw; all 337 now give the official ids.
  On our bench and repo texts 0-1.3% of lines changed (0.06% of Python lines, 0.29% of Japanese docs lines).
  Packs made earlier need no re-export (the flag comes from the pre-tokenizer name).
- Inkling 2: `reasoning_effort: "minimal"` is the template's 0.1 again; it was sent as "none" (0.0). Other models
  keep "minimal" as thinking off.
- Inkling 2: tool calls written in the XML form (`<invoke name="..."><parameter name="...">`, bare, in
  `<function_calls>` or inside `<tool_call>`, also in a call message) are tool calls for a declared tool, streamed
  or not; one in a code fence, or naming a tool the request did not declare, stays text.
- Qwen-form tool calls: a string value that holds `</parameter></function></tool_call>` (a document about tool
  calls) is kept whole instead of being cut there with the rest sent as text. The close counts as the value's text
  when the call closes again before any new `<tool_call>`; a new call or the end of the answer makes it the call's.
- qwen35moe (Ornith-1.5-122B, Ornith-1.5-35B-A3B and the other qwen35-family models; Qwen3.8's split has its own path)
  split across GPUs (#55): every generation stopped at "qwen35moe: output_norm.weight". The head's tensors live on the
  last part only, but every part looked them up after its layers. An earlier part now adds its last FFN to the
  residual and hands it on, and the last part computes the head. The prompt path had the same gap without an error: an
  earlier part handed on its rows without their last FFN, so the next part's caches were wrong. It now adds the FFN
  before the hand-off. A qwen35moe split runs without drafts: the NextN block is not loaded there (nothing reads it -
  the drafts' verify window is one part's, and the split's pipelined speculative decode is glm5's only). Two and three
  parts on one RTX 5090 (`STRATA_GLM_SPLIT_SAME=1`): Ornith-1.5-35B-A3B and Ornith-1.5-122B give the unsplit
  drafts-off run's tokens bit for bit. One-GPU runs give the same bits as v1.3.193 (7-config md5 check).

## v1.3.193 - 2026-11-23

The dense tier (`STRATA_GLM_PREFILL_DENSE_TIER=1`, #53) now works on packs made with `tools/dense_overlay.py`,
whose layers' rows lie in two places. Other paths give the same bits as v1.3.192 (7-config md5 check).

### Fixed

- The dense tier (`STRATA_GLM_PREFILL_DENSE_TIER`, #53) works on packs whose layers' rows lie in two or more places -
  the `tools/dense_overlay.py` packs (`iq_pack.py --first-wins`: the changed rows of every layer first, the head's
  rows, then the rest of every layer), which stopped at "dense tier off: the layers' rows are not in layer order".
  Each layer's rows are now a list of ranges (merged where they lie together) and each stretch of layers' rows can be
  lent; rows outside the layers are never borrowed, and a pack whose rows lie in layer order is laid out as before.
  `STRATA_GLM_PREFILL_DENSE_TIER_CHECK=1` also compares every row with its mapping after each prompt's write-back.
  DeepSeek V4.1 UD-IQ2_XXS with a dense Q5_K overlay, an RTX 5090 capped at 16 GB, 44 GB RAM tier, iGPU off: 32K
  prompts 263 -> 717 tokens/s (chunks of 4,864 -> 32,768), a 125K prompt at a 262,144 context 176.3 -> 113.0 s
  (chunks of 14,848 -> 30,208), needles found, decode the same; `=2` gives `=0`'s tokens bit for bit.

## v1.3.192 - 2026-11-23

Inkling 2 Mini decode is one CUDA graph a token with its small kernels fused: 131.8 -> 185.6 tok/s at a short context,
8K 184.1, 165K 69.4 -> 94.4 on an RTX 5090 (UD-Q4_K_XL), the same tokens bit for bit. Inkling's DSpark drafter is in
as an opt-in (`STRATA_INK_DSPARK`, exact): code and edit answers 219-237 tok/s, while prose, Japanese and long
contexts are a little slower than without it - leave it off for those. Other models give the same bits as v1.3.191
(7-config md5 check).

### Added

- `STRATA_INK_DSPARK=<the drafter GGUF>` (opt-in, off by default; Inkling 2 Mini, CUDA, one GPU): unsloth's DSpark
  drafter (`dspark-Inkling-2-Mini-Q8_0.gguf`) feeds the exact verify window of `STRATA_INK_DRAFT` (turned on with it).
  The drafter's 3 layers read the target's layer inputs at visits 5 / 23 / 41 and its final normed row (taps on the
  token path, the window and the batched prompt), keep their own context K/V (two 1,024-position windows and a global
  layer of `STRATA_INK_DSPARK_CTX` positions, default 32,768), run one 8-row block a step, share the target's output
  head (the hidden-out projection folded into a 256-wide factor at load), and take the drafts after the first from
  a Markov step over 1,024 candidates; ties go to the lower id, NaN scores lose. Prompt-lookup repeats are still
  tried first, and each window's width comes from the cost table and the drafts' calibrated confidence. The kept
  tokens are the target's own: md5 equal with and without it (and with prompt lookup) on code / prose / Japanese /
  edit prompts at 512 tokens, short and 8K context. The taps on the token path are inside the token's CUDA graph
  (below). A gate (`STRATA_INK_DSPARK_GATE`, default on) rests the drafter for 32 .. 512 steps when 16 drafted steps
  gave fewer tokens a millisecond than the token alone (its ~1.1 ms a step against a ~5.4 ms graphed token). RTX
  5090, UD-Q4_K_XL, 512 tokens, median of 3, with the token graph (off -> drafter): code 186.3 -> 221.1 tok/s (+19%),
  edit 183.0 -> 219.0 (+20%), 8K code 183.9 -> 227.9 (+24%), 8K edit 183.7 -> 237.3 (+29%), prose 184.0 -> 178.1
  (-3%), Japanese 183.8 -> 175.8 (-4%; without the gate 169.7 / 158.6); 1,024 tokens after an 8K prompt: code 183.7
  -> 209.3, prose 183.4 -> 235.5; after 165K: 98.0 -> 93.0 (the window's attention columns cost more there). The
  drafter takes 0.6 GB of VRAM. With the setting unset nothing loads and the decode is the same as before (7-config
  md5 check).

### Changed

- Inkling 2 Mini decode on CUDA: a token is one CUDA graph (`STRATA_INK_GRAPH`, default on), its small kernels fused
  (`STRATA_INK_FUSE`), and programmatic dependent launch on for it on sm_120+ (`STRATA_GLM_PDL`) - the same tokens
  bit for bit. The fused kernels each run the arithmetic of the ones they replace: the depth-attention mix with the
  norms after it (or the controllers' input norms) and the post convolution + residual add before it (two launches:
  the chunk sums, then a block a row), the controllers' apply with its norms (a block a row), the attention's combine with the sigmoid gate and the q8_1; the attention reads a
  warp's 32 value rows at once instead of one after another (the same sums in the same order: 21 -> 9 us a layer at a
  short context); the attention's small F32 projections run on a side stream beside the Q8 ones. 1,540 -> 1,020
  kernels a token. RTX 5090, UD-Q4_K_XL, 512 tokens, median of 3: short context 131.8 -> 185.6 tok/s, 8K 130.9 ->
  184.1, 165K 69.4 -> 94.4. The
  graph replays the same kernels with the position from a device word, one graph per attention split count; not
  with the profile marks, dumps, expert prefetch / lookahead, the expert helper or image rows. The verify window
  (`STRATA_INK_DRAFT=1`) gives the same tokens as without it. `STRATA_INK_GRAPH=0` / `STRATA_INK_FUSE=0` /
  `STRATA_GLM_PDL=0` turn each off.

## v1.3.191 - 2026-11-22

Inkling 2 Mini long prompts run on a tensor-core attention kernel: 165K prompts 765 -> 5,298 tok/s and 255K 489 ->
4,896 on an RTX 5090 (UD-Q4_K_XL), the KL the same, decode unchanged. Server fixes for Inkling 2 tool calls and
thinking, and broken past tool-call arguments no longer fail a request (all models). Other models give the same bits
as v1.3.190 (7-config md5 check). Ornith-1.5-397B 16G64G was checked with v1.3.190's dense tier
(`STRATA_GLM_PREFILL_DENSE_TIER=1`, #53): `=2` matches `=0` bit for bit, and 77K prompts on a 16 GB card take 135.8
-> 76.2 s at 128K and 145.0 -> 73.7 s at 256K (`--kv int8`), needles found, decode the same.

### Changed

- Inkling 2 Mini prompts on CUDA: the prompt path's attention runs on its own tensor-core kernel instead of the token
  path's one-row-at-a-time kernel. A block of 32 tokens x the KV head's 3 q heads takes 64-key tiles of the FP16 cache
  through shared memory (cp.async); S = q K^T and P V are f16 `mma.sync` with F32 sums and an online softmax in
  registers; the relative bias comes from 3 small MMAs a 16-key quarter (r and the bias table split into FP16 + FP16
  remainder, about F32); the sink, the causal mask and the 1,024-key window are Inkling's, and tiles outside a warp's
  window are skipped. The attention's sub-batch goes 512 -> 2,048 rows with it (`STRATA_INK_PREFILL_SUB` still sets
  it). RTX 5090, UD-Q4_K_XL all in VRAM: prompt 4K 3,650 -> 5,572 tok/s, 8K 3,784 -> 6,874, 32K 2,644 -> 7,795, 165K
  765 -> 5,298, 255K 489 -> 4,896; decode unchanged (8K 130.0-130.6 vs 130.3-130.8 tok/s, 165K 71.8 vs 71.4, 255K 57.9 vs 57.6).
  The bits change (sum order, q and P rounded to FP16), the KL does not: against llama.cpp's Q8_0 over the prompt
  path's logits 0.0056 vs 0.0058 with the old kernel (`STRATA_DETERMINISTIC=1`, 3,071 positions); the 9K text
  0.0044-0.0053 vs 0.0037-0.0045 (511 positions; the token path 0.0046, and the new kernel's distance from the old one,
  KL 0.0044, is the old kernel's own run-to-run distance, 0.0041). A 128K prompt finds its 3 needles; 165K / 255K
  summaries read right. `STRATA_INK_PREFILL_ATTN=0` restores the old kernel and the 512-row sub-batch (the old bits).
  AMD keeps the old kernel. Other models give the same bits (7-config md5 check).

### Fixed

- Inkling 2: a thinking message that comes after the answer's text or a tool call now goes to `reasoning_content`
  (streamed and whole answers), as the first one does; before, it leaked into `content`.
- Inkling 2: a tool call whose JSON names its arguments `"arguments"` or `"parameters"` (the template writes `"args"`),
  or gives them as a JSON string, is read as the call; before, it became a call with no arguments, or text.
- Inkling 2: `<|content_invoke_tool_text|>` (a call written as text) and `<|content_tool_error|>` messages are shown as
  text; before, their header swallowed a short message.
- All models: broken JSON (or a non-object) in the arguments of a past assistant tool call no longer fails the request;
  the text is kept as `{"raw": ...}` in the rendered history.

## v1.3.190 - 2026-11-22

Long prompts on 16 GB cards: `STRATA_GLM_PREFILL_DENSE_TIER=1` (opt-in, #53) lends the dense weights' VRAM to the
prompt path, so the prompt chunk grows and the experts are streamed fewer times (V4.1 UD-IQ2_XXS on an RTX 5090
capped at 16 GB: 128K prompts 413 -> 1,374 tok/s, 250K 445 -> 1,662, needles all found, decode the same). The HIP
expert-kernel check (#54) now measures every path against a host reference instead of MMQ's own output, so a broken
MMQ is not kept and the pick no longer flips at the margin. The Windows guide now lists the RX 9060 XT confirmation of
v1.3.189. Inkling 2 Mini gets an exact verify window with prompt-lookup drafts (`STRATA_INK_DRAFT=1`, opt-in:
edit tasks +14%, Japanese +9%, the same tokens). With nothing set, CUDA gives the same bits as v1.3.189 (7-config md5 check).

### Added

- `STRATA_GLM_PREFILL_DENSE_TIER=1` (opt-in, off by default; DeepSeek V4 / V4.1, GLM-5.3 and the qwen35moe models on one GPU; issue #53): a prompt longer
  than the prompt chunk also borrows the layers' dense weights in VRAM for the prompt path's buffers. Each layer's
  weights are copied back from the model file's mapping (a few converted rows from a host copy) through a small pinned
  ring just before the layer runs, the next layer's while this one computes, and every borrowed byte is written back
  after the prompt, so the decode reads the arena as before. Measured on V4.1 UD-IQ2_XXS with the RTX 5090 capped at 16 GB (44 GB RAM tier): 32K prompts ~440 -> ~670 tok/s, 128K 413 -> 1,374, 250K 445 -> 1,662 (262,144-token context, chunks 6,400 -> 32,768), the needles all found, decode the same; a 32 GB card is unchanged (660.9 vs 660.4 tok/s at 32K). `=2` is a test mode (every batched prompt takes
  the tier at the old chunk; its tokens match `=0`'s bit for bit on V4, V4.1, GLM-5.3 and Ornith 35B / 122B). The idea is the issue reporter's prototype; the
  code is Abyss's own (`src/core/glm_prefill.cu`, `DenseTier`). With the setting unset nothing changes (the same bits
  as v1.3.189).
- `STRATA_INK_DRAFT=1` (opt-in, off by default; Inkling 2 Mini, CUDA, one GPU): a verify window for Inkling - the
  token and up to 5 prompt-lookup drafts through the 48 layer applications (24 layers, the core looped 3 times) at
  once, every column computed as the token alone (the dense GEMVs `mvn_mv`, the norms a row, each row's attention
  split as at its own position, the short-convolution states read during the window and moved past the kept tokens
  only), so greedy answers are the same tokens with and without it (md5 equal on code / prose / Japanese / edit
  prompts, 512 tokens, short and 8K context). RTX 5090, UD-Q4_K_XL, short context: an edit task 131.5 -> 150.2 tok/s
  (+14%, 64% of the drafts kept), Japanese 131.1 -> 142.9 (+9%), code +1%, prose the same; at 8K the edit task
  112.9 -> 116.4 (+3%), code 114.1 -> 111.2 (-2.5%, few drafts kept) - hence opt-in. With the
  setting unset the decode is the same as before (the same bits).
- `STRATA_GLM_PREFILL_POISON=1` (debug, #54): the prompt path's lent buffer is filled with 0xFF bytes once lent, so a
  buffer read before it is written shows up as a non-finite route or output instead of a small shift.

### Fixed

- HIP, the first-prompt expert-kernel check (`STRATA_HIP_EXPERTS=auto`, #54): each path (MMQ, own int8 GEMM, FP16)
  is now measured against the host's own product of four of the timed rows (blocks decoded to floats, sums in
  double), not against MMQ's output, and every row an 8-bit path wrote is also held to a sound FP16 path's. A path
  with a non-finite output, more than 0.1 off the reference, or any row more than 0.25 off FP16 is not taken. The
  timing is the fastest of three runs after a warm-up, and the FP16 path is also taken when it is no slower than MMQ
  and closer to the reference, so a pick at the 1.5x margin no longer flips from run to run. The log line gives each
  path's time and error. CUDA is unchanged (the same bits as v1.3.189).

### Docs

- `docs/WINDOWS.md` / `docs/WINDOWS.ja.md`: v1.3.189 confirmed on Windows 11 with an RX 9060 XT (Adrenalin 26.11.2):
  the build passes with the MMQ kernels optimized, Qwen3.8 16G64G 2K prompts 9 -> 391 tok/s, SenseNova-Loop-9B 8K
  prompts 1,014 tok/s (#49).

## v1.3.189 - 2026-11-22

Windows AMD builds of v1.3.186-v1.3.188 stopped in `glm_prefill.cu` ("expected unqualified-id", #49): a HIP-only
block named a variable `OUT`, which `<windows.h>` defines as an empty macro, and the Windows CI builds CUDA only.
Renamed, and a test now fails on any `IN` / `OUT` / `OPTIONAL` name in the sources (checked on Linux by compiling the
file with those macros empty: the old file gives the reported errors, the new one builds). New Windows 11 setup guide
for NVIDIA and AMD: [docs/WINDOWS.md](docs/WINDOWS.md) ([日本語](docs/WINDOWS.ja.md)). The CUDA and Linux code is
unchanged, the same bits as v1.3.188.

### Fixed

- HIP on Windows: the build no longer stops at `float* OUT` in `src/core/glm_prefill.cu` (#49);
  `tools/test_win_macros.py` guards the names Windows defines as empty macros.

### Docs

- `docs/WINDOWS.md` / `docs/WINDOWS.ja.md`: requirements, NVIDIA (prebuilt engine or own build), AMD (TheRock ROCm
  SDK 7.14.1 in `.venv`), picking a config, first run and `--bench`, the page file, a troubleshooting table with the
  issue numbers, and how to report; linked from README and docs/amd.

## v1.3.188 - 2026-11-22

Windows AMD builds compiled the MMQ kernels without optimization (-O0): prompts on those kernels ran hundreds of times
slower (#49: one dense layer 1,368 ms against 3.5 ms on FP16; the 8060S built the same way: 2,841 ms against 4.6 ms).
Every HIP target now gets -O3, the log and `--bench` say whether the MMQ kernels were built optimized, and the server
sets `ROCBLAS_USE_HIPBLASLT=0` on Windows AMD (hipBLASLt crash in ROCm 7.14). RDNA4 cards read prompts on the own
GEMM's WMMA kernel by default (#49, RX 9070 XT: Ornith-1.5-122B 5K / 19K / 77K prompts 901 / 868 / 596 -> 1,612 /
1,471 / 830 tok/s). Inkling 2 Mini decode +2.2% from one fused kernel, the same bits. Other models give the same bits
as v1.3.187 (7-config md5 check; HIP on the 8060S the same tokens).

- AMD on Windows (#49): the MMQ prompt kernels were built at -O0 when the toolchain left `CMAKE_HIP_FLAGS_RELEASE`
  empty (TheRock ROCm 7.14.1 + CMake + Ninja, as in #3): the -O3 of v1.3.29 reached only the targets linking
  `strata_hip_runtime`, and `strata_mmq` does not. Every HIP target now gets `-O3 -DNDEBUG` outside Debug builds, and
  configure says when the cache has no -O level. Radeon 8060S with the flags emptied: one 1024-token dense layer on
  MMQ 2841 ms before, 4.66 ms after (4.63 ms in a normal build); the RX 9060 XT's self-check showed MMQ 1368 ms
  against FP16 3.5 ms. Linux builds compile as before (CMake already passed -O3 there).
- The engine's log and `--bench` say whether the MMQ kernels were built optimized (`MMQ kernels built optimized` /
  `built WITHOUT optimization (-O0)`; the bench's first line names the second).
- AMD on Windows: the server and `--bench` start HIP engines with `ROCBLAS_USE_HIPBLASLT=0` (rocBLAS's FP16 GEMM
  crashed in `amdhip64_7.dll` through hipBLASLt on ROCm SDK 7.14.1, #49); a value in the shell or the config's
  `"env"` wins.
- docs/amd (Windows): how to check a build's -O level, and the hipBLASLt note.
- AMD RDNA4 (gfx1200 / gfx1201): the own GEMM's 16-bit products (the prompt path's dense projections) run on the WMMA
  kernel by default instead of the plain FMA kernel (`STRATA_HIP_GEMM_WMMA12`, default on; `0` takes the plain one).
  Measured by the #49 reporter on an RX 9070 XT (Linux, ROCm 10): `own_gemm_test --lib` 40 / 40 PASS, Ornith-1.5-122B
  16G64G prompts 5K / 19K / 77K: 901 / 868 / 596 tok/s plain, 1,612 / 1,471 / 830 tok/s WMMA. The log says
  `16-bit inputs: WMMA (gfx12)`. RDNA3 / RDNA3.5 (gfx11) and other cards are unchanged.
- Inkling 2 Mini decode: a layer's k / v short convolutions, the q / k / rel clips and the KV cache write run as one
  kernel instead of six (the same bits: deterministic token md5 equal at 31-token and 4K prompts; 13% fewer kernel
  launches). RTX 5090, UD-Q4_K_XL, 512 tokens, 3-run medians: 129.8 -> 132.6 tok/s at a 31-token prompt, 128.2 ->
  131.0 at 4K. `STRATA_INK_FUSE=0` keeps the six kernels.

## v1.3.187 - 2026-11-22

Two crash / garbage paths closed (all-NaN logits, NVFP4 files without their scales) and Inkling 2 Mini tool calls in
the server. Other models give the same bits and speed as v1.3.186 (7-config md5 check).

- All models: logits that are all NaN no longer feed the argmax's "no pick" id (0x7fffffff) on as a token. The next
  token stops the run with one message (`the logits at position N are NaN ... - stopping`) instead of an illegal
  address or garbage read past the embedding table; a drafter step (Qwen3.5/3.8 NextN, DSpark, GLM NextN) whose logits
  were NaN ends the drafts there. The embedding gathers, the draft confidence and DSpark's Markov row read zeros / 0
  for such an id. Finite logits give the same bits as before.
- NVFP4 models: a file whose NVFP4 expert tensors lack their `.scale` tensors (`ffn_gate_up_exps.scale`,
  `ffn_gate_exps.scale` / `ffn_up_exps.scale`, `ffn_down_exps.scale`) is refused at load with the names missing; it ran
  unscaled before (every answer garbage, no message). The published Inkling 2 Mini files all carry them.
- Inkling 2 Mini, server: tool calls. The model's call messages (`<|message_model|>NAME<|content_invoke_tool_json|>
  {"name": .., "args": {..}}<|end_message|>`) come back as ordinary tool calls on both APIs (several a turn too); one
  to an undeclared tool or with broken JSON stays text. Tool results are headed with their call's name for the
  template, a required call (`tool_choice` with a name) opens the call message in the prompt.

## v1.3.186 - 2026-11-22

HIP MoE prompts check their expert kernel once and leave MMQ where it is broken-slow (#49: Qwen3.8-Flash-Next 16G64G at
9 tok/s on an RX 9060 XT, not yet confirmed on that card). unsloth's small Inkling 2 Mini files (UD-IQ3_XXS 11.7 GB,
UD-IQ2_XXS 8.5 GB) now work: UD-IQ3_XXS is the pick for 8-12 GB GPUs (decode 103 tok/s at an 8 GB cap, Q4_K_XL 72).
Hy4 decode +5-10% on the RTX 5090 (decayed expert counts by default). Other models give the same bits as v1.3.185
(7-config md5 check).

- HIP, MoE prompts (Qwen3.8-Flash-Next, Ornith, Hy4, GLM, DeepSeek V4 / V4.1 - one prompt path): the first batched
  prompt (32+ tokens) times one layer's routed experts on MMQ, on the own int8 GEMM and on the FP16 path (each expert
  decoded to FP16 once, then the own FP16 GEMM), and moves off MMQ only when another path is more than 1.5x faster and
  gives the same products (relative L2 against MMQ's under 0.02 for the own GEMM, under 0.1 for the FP16 path, which
  does not round the activations to 8 bits). #49: an RX 9060 XT on Windows (TheRock ROCm 7.14.1) ran a dense layer's
  MMQ ~390x slower than FP16 (1367.89 vs 3.52 ms), and Qwen3.8-Flash-Next 16G64G read 2K prompts at 9 tok/s (110 ms a
  token) with every FP16 GEMM already on the own kernels - its experts go through the same MMQ (not confirmed on that
  card yet). The log says `glm prefill: HIP0 expert kernels (layer .., n experts x R rows, types): MMQ .. ms, own GEMM
  .. ms (rel ..), FP16 .. ms (rel ..) -> MMQ kept / the FP16 path / the own int8 GEMM`.
  - The check is bounded where MMQ is the slow one: 4 experts first, the full 32 only when MMQ took under 5 ms for
    those. A layer it cannot time (two gate/up types, EXL3, NVFP4) passes it to the next MoE layer.
  - RDNA4 (gfx12): the own int8 WMMA kernels have not run on a card yet, so the check neither times nor takes them
    there - such a card moves to the FP16 path. `STRATA_HIP_EXPERTS=own` still tries them.
  - A layer the chosen kernel does not cover takes the other trusted one instead of MMQ (`own`: the FP16 path; `fp16`:
    the own GEMM where the check measured it).
  - Radeon 8060S, Qwen3.8-Flash-Next UD-IQ3_XXS, 16 GB VRAM + 45 GB RAM tier: MMQ kept (layer 0, 32 experts x 39 rows:
    MMQ 1.09 ms, own 5.48, FP16 4.86), the same bits as v1.3.184 (`STRATA_DETERMINISTIC=1`: the same nll and KL). 2K
    prompt: MMQ 500-517 tok/s, FP16 path 397-399, own GEMM 355-360. With the test hook making MMQ look slow the check
    stops at 4 experts and takes the FP16 path (2K prompt) or the own GEMM (96-token prompt). Prompt path against
    the token path (1,023 scored tokens, deterministic): KL 0.189 on MMQ (v1.3.184 the same), 0.166 on the own
    GEMM, 0.125 on the FP16 path.
  - `STRATA_HIP_EXPERTS=mmq / own / fp16` fixes the path without the check; `STRATA_HIP_EXPERTS_CHECK_SCALE` (test
    hook) multiplies the timed MMQ cost. CUDA is unchanged (7-config md5 check).

- Fix (Inkling 2 Mini, unsloth's UD-IQ3_XXS / UD-IQ2_XXS): these files keep the per-expert scales of the NVFP4 model
  on experts requantized to i-quants, and the engine applied them only to NVFP4 weights, so every answer was garbage
  (KL 12). The scales now apply whatever the type; KL against the Q8_0: UD-IQ3_XXS 0.028, UD-IQ2_XXS 0.078. Their
  prompts also run batched now (layers 20-22 keep attention in IQ3_XXS): RTX 5090, 4K prompt about 3,800 tok/s all in
  VRAM; decode 136 / 140 tok/s, at an 8 GB VRAM cap 103 / 120. Other models give the same bits (7-config md5 check).
- Speed (Hy4, CUDA): the decayed expert counts (`STRATA_GLM_BG_DECAY=0.995`) that GLM-5.3, V4 / V4.1 and Qwen3.8 have
  run by default since v1.3.132 are now Hy4's default too: more of what the text uses stays in VRAM. RTX 5090 Gen4 x4,
  mix459 + 512 tokens, iGPU off, 3-run medians: own Hy4-flash 32G96G 46.8 -> 50.8 tok/s (VRAM hits 64 -> 79%),
  Maya-XS IQ2_XXS 57.1 -> 59.9 at a 60 GB RAM tier; 47.9 -> 52.7 and 56.9 -> 59.6 at 40 GB. Weights move, the math does
  not. `STRATA_GLM_BG_DECAY=0`: the old counts.
- Fix (GLM-5.3, DeepSeek V4 / V4.1, Qwen3.8, Hy4 - the expert tiers): a route that missed an expert demoted at the last
  token boundary waited in the service thread for that expert's VRAM -> RAM copy, and every route of the token queued
  behind it - a copy the driver had not started yet (Windows batching copies, while drafting) stalled the whole token
  (Maya #860's shape). The route now fetches it from the VRAM slot it is leaving: the same bytes, the same answers
  (GLM-5.3 Maya-S-v2 IQ2_XXS under `STRATA_DETERMINISTIC=1`: the same tokens, 1,921 misses served so; decode 52.00 ->
  52.04 tok/s, RTX 5090). `STRATA_GLM_DRAIN_SERVE=0` waits as before.
- Fix (setup): `--rewrite-config` kept nothing of the old config, so the port, the API key, the host and the MCP
  servers set by hand were lost. It now keeps the server settings (`port`, `host`, `api_key`, `allow_shutdown`,
  `reasoning_effort`, `thinking_budget`, `fit_max_tokens`, `mcp`, `mcp_servers`) and writes the model's part again;
  a `--port` given with it still sets the port.
- Fix (Hy4, the server): every request tried to set the conversation aside in a slot, which Hy4 does not have, and
  logged "conversation slots are not implemented"; Hy4 now skips the slots, as DeepSeek V4 / V4.1 do.

## v1.3.185 - 2026-11-22

Inkling 2 Mini with thinking off: the English planning it still writes no longer lands in the answer. The engine is
unchanged (same binary as v1.3.184).

- Fix (Inkling 2 Mini, the server): with thinking off (`enable_thinking: false`, reasoning effort none) the model still
  writes a short reasoning message, and the server put it into the answer - English planning before every answer. It
  is now read as reasoning at every effort level; a turn without one is all answer.

## v1.3.184 - 2026-11-22

Inkling 2 Mini reads prompts in batches: RTX 5090 Q4_K_XL 4K prompt about 120 -> 3,654 tok/s (llama.cpp 2,135), at the
same KL as the token path. A fix for NVFP4 models with experts outside VRAM. Other models give the same bits as
v1.3.183 (7-config md5 check).

- Inkling 2 Mini: a batched prompt path. The 48 layer applications run in a token's order over each chunk: the mixes,
  controllers and attention are Inkling's own sub-batched code (FP16 GEMMs, a parallel short conv), the experts go
  through the prompt path's MoE (SITU in `swiglu_rows` and the CPU rows; NVFP4 experts on the own int8 GEMM, because
  MMQ's NVFP4 product cost the Q4_K_XL KL 0.015 against 0.006). KL against llama.cpp's Q8_0, over the prompt path's own
  logits (`STRATA_GLM_SCORE_PREFILL=all`, new): Q8_0 0.0052, Q4_K_XL 0.0056 all in VRAM, 0.0062 at 16 GB, 0.0056 at 12 GB;
  the 9K text (log-scaled positions) 0.0043. RTX 5090, 4K prompt: Q4_K_XL 3,654 tok/s all in VRAM, 2,145 at 16 GB,
  1,527 at 12 GB (was ~120 a token at a time; llama.cpp 2,135 all in VRAM, 748 / 527 with 6 / 12 layers of experts
  on the CPU, at a 4K depth), Q8_0 2,657.
- Fix (NVFP4 models, the prompt path): with experts outside VRAM, the prompt's staging buffers were zeroed before the
  pool's tail was lent, so the experts there went to the RAM tier as zeros - later prompts and the decode read them.
  The buffers are now zeroed after the loan. Other models are unchanged (the zeroing runs only for NVFP4).

## v1.3.183 - 2026-11-21

Inkling 2 Mini (text, beta): decode faster than llama.cpp on every VRAM size tried (RTX 5090 Q4_K_XL 128 vs 95 tok/s,
12 GB 105 vs 49); prompts still one token at a time (about 120 tok/s). Other models give the same bits as v1.3.182
(7-config md5 check).

- Inkling 2 Mini (Thinking Machines, Apache-2.0), text only, beta: `--model inkling2mini` (unsloth UD-Q4_K_XL). Both
  GGUF layouts load (mainline `inkling2_loop`, unsloth root `inkling2` with `num_loops`), and so do NVFP4 fused
  gate_up experts with a per-expert scale. The engine has its own kernels for the depth-attention mixes, the loop
  controllers, the short convolutions (dynamic K / V taps), the clips with log-scaled positions, the sink + relative-bias
  attention, the SITU activation (a negative clamp selects it, so other models are unchanged) and the logit
  softcap. The server parses the Inkling message markers and sets the thinking effort. KL against llama.cpp: Q8_0
  0.0051, Q4_K_XL 0.0126 (0.0057 against the Q8_0). RTX 5090, 4K: Q4_K_XL 128.2 tok/s all in VRAM, 122.8 at 16 GB,
  104.6 at 12 GB (llama.cpp 94.9 / 71.7 / 48.9). Prompts run one token at a time for now. Other models give the
  same bits (7-config md5 check).

## v1.3.182 - 2026-11-21

HIP prompts on the engine's own GEMM, no rocBLAS / hipBLASLt call (#49): faster on the Radeon 8060S (Ornith-1.5-35B
2K prompt 801 -> 1,320 tok/s) and the crash path of #49 gone. Faster CI and release builds. CUDA gives the same bits
as v1.3.181 (7-config md5 check).

- HIP: the prompt path's matrix products run on the engine's own GEMM instead of hipBLAS / rocBLAS / hipBLASLt (#49:
  Windows 11, RX 9060 XT, TheRock ROCm 7.14.1 - a 2K prompt on Qwen3.8 16G64G stopped with an access violation inside
  `hipblasGemmEx` -> `rocblas_gemm_ex` -> `hipblasLtMatmul`). Every cuBLAS-style product the HIP build made (FP16 /
  BF16 / F32 weights x tokens with F32 accumulation, single and strided batched: all models' dense projections, the
  GLM MLA head products, the DeepSeek V4 / V4.1 indexer weights and Engram, the qwen35 QSA projections, EXL3 /
  dequantized dense FFNs, Hy4, the older prefill path and the hipBLASLt-table GEMM) goes to
  `include/strata/hip_compat/hip_gemm.hpp`: WMMA kernels on RDNA3 / RDNA3.5 (gfx11), a plain FMA kernel on RDNA4
  (gfx12) and other cards. The library handle is created only when something falls back to it, so a run never
  initializes rocBLAS or hipBLASLt. Only the summation order changes. Radeon 8060S (gfx1151), prompt tok/s, library ->
  own: Ornith-1.5-35B Q4_K_M 2K / 8K / 16K 801 -> 1,320 / 714 -> 1,137 / 600 -> 847, GLM-5.3-Flash Maya-S-v2 IQ2_XXS 108 -> 160 / 131 -> 232 / 136 -> 248, SenseNova-Loop-9B Q4_K_M on the FP16 path (`STRATA_Q35D_MMQ=0`) 2K 135 -> 537 (medians of 3, `STRATA_GLM_IGPU=0`); the plain kernel there (`STRATA_HIP_GEMM_PORTABLE=1`) 943 / 834 / 668 and 132 / 172 / 186. KL against the token path on the same prompts: Ornith-1.5-35B Q4_K_M 0.01013 (library) / 0.01015
  (own), GLM-5.3-Flash Maya-S-v2 IQ2_XXS 0.0193 / 0.0174 (library, two runs) and 0.0198 / 0.0190 (own) - library run against library run 0.0171, its CPU lane's share varies. RDNA4 has a WMMA kernel too, built but not yet run on a card:
  `STRATA_HIP_GEMM_WMMA12=1` takes it. `STRATA_HIP_OWN_GEMM=0` goes back to hipBLAS (and reads
  `STRATA_HIPBLASLT_TUNING` again), `STRATA_HIP_GEMM_PORTABLE=1` takes the plain kernel on gfx11 too. The build still
  links hipBLAS (and hipBLASLt where present) for that library path. CUDA is unchanged (the same bits on the 7-config
  md5 check).
- CI (no change to the engine): a release's tag no longer builds the prebuilt engine a second time - prebuilt's
  reuse job takes the archives of the ci-v<version> (or main) run of the same commit, checks their SHA-256 and the
  release job attaches them; tests and arm-build no longer run on tags. The prebuilt jobs compile through sccache
  (cache in the Actions cache; main's runs keep it for the next release branch), the Windows jobs take only the CUDA
  parts they build with, cached. prebuilt also runs on main and replaces windows-build there (now by hand only).
  MSVC Release builds use /Z7 instead of /Zi when a compiler launcher is set (sccache cannot cache /Zi).

## v1.3.181 - 2026-11-21

Fixes from issue #49 (Windows, AMD RX 9060 XT) and the Strata / Maya review: start-up when pinnable memory runs out
before the RAM, a slow HIP prompt path detected and avoided, four server fixes. Other models give the same bits as
v1.3.180 (7-config md5 check).

- Start-up when the GPU driver runs out of pinnable memory before the RAM (#49: Windows 11, RX 9060 XT 16 GB, 64 GB
  of RAM, Qwen3.8 16G64G with `STRATA_GLM_RAM_GB=46` stopped at "pinned disk staging did not allocate" right after
  the 46 GB RAM tier pinned): the table-update buffers and the disk staging are now pinned before the RAM tier, so
  the tier shrinks to what is left instead of failing them, and after the tier a 512 MB spare (for what pins later:
  the CPU lane, the first prompt's buffers) is tried - when it does not fit, the tier gives slots back and says so
  (`gave back ... GB of RAM-tier slots`). The tier is shared by GLM, Qwen3.8 / Qwen3.5, Ornith, DeepSeek V4 / V4.1
  and Hy4-flash; the dense Qwen3.8-27B RAM path pins its small buffers first too. Same output when the allocations
  succeed. `STRATA_GLM_PIN_CAP_GB` (test hook) caps those pinned bytes to show the path on any machine.
- HIP, dense qwen35 prompts (Qwen3.8-27B, SenseNova-Loop-9B): the first prompt times one layer's gate product on MMQ
  and on the FP16 path and drops MMQ when it is more than 1.5x slower (#49: an RX 9060 XT on Windows, TheRock ROCm
  7.14.1, read 2K / 8K prompts at 3 tok/s through MMQ while decode ran at 30.8 tok/s). The mixers' projections follow
  (they use MMQ only with the FFN's buffers). A Radeon 8060S keeps MMQ (575 tok/s; 141 on FP16).
  `STRATA_Q35D_MMQ=1` keeps MMQ without the check, `=0` uses FP16 as before; CUDA is unchanged. The qwen35moe expert
  MMQ (#43) is a different path and is not checked yet.
- Server: an unclosed backtick in an answer ("Let me use `run_commands to check.") no longer turns the tool calls
  after it in the same paragraph into quoted text - a backtick left open with more text after it on its line is a
  stray mark; one at the end of a line still opens inline code that goes on (Strata #5183 / #4923's case). Tool
  calls in fences and same-line inline code stay text.
- Server: an engine that aborted (exit code -6 / 3, or an assertion or `terminate` line at the end of its log) or
  crashed (-11, an access violation) is no longer explained as "running out of RAM"; the note quotes the log line.
- Server: an OpenAI non-streamed answer with neither text nor tool calls has `"content": ""`, not `null`.
- Server: numbers JSON does not take (`+10`, `010`, `.5`, `5.`) are numbers for a parameter whose schema says integer
  or number (not string); an integer parameter takes whole values only.

## v1.3.180 - 2026-11-21

Hy4-flash prompts 1.6-2.2x faster, and a `--serve` shutdown fix. Other models give the same bits as v1.3.179 (7-config
md5 check). RTX 5090 (Gen4 x4), Hy4-Flash Maya-XS (IQ2_XXS), medians of 3: 4K prompt 1225 -> 1946 tok/s, 16K 1731 ->
3239, 63K 1570 -> 3375; decode unchanged. 128K and 256K needle prompts: all four facts found.

- `--serve` (every engine on the pack path, and the qwen serve): the stdin reader thread's queue, flags and lock now
  live on the heap, shared with the thread. They were on the serve function's stack while the detached thread kept
  reading, so a stdin closed after QUIT could lock a destroyed mutex while the engine shut down (an abort after a
  finished answer; Maya c9bd85f found the same shape). Same output.
- Hy4-flash prompts: the indexer score (16 heads) runs on the register-tiled kernel the 32-head models use
  (`STRATA_HY4_IX_TILED=0` goes back; sum order only, KL vs the token path equal at 16K and 32K); at 63K the score
  stage went 0.097 -> 0.007 ms a token.
- Hy4-flash prompts: attention (window and selected/dense layers, with the sinks) runs on tensor cores on sm_80+:
  FP16 Q (a per-row power-of-two scale), FP16 cache rows, FP32 softmax and sums (`STRATA_HY4_PREFILL_ATTN=f32` goes
  back). KL vs the numpy reference 0.2190 (F32 kernel 0.2193) at 459 tokens, vs the token path equal at 16K/32K.
- Hy4-flash Engram: a token's rows are read while layer 0 runs, each Engram layer waiting for its own
  (`STRATA_HY4_ENG_ASYNC=0`), and a prompt chunk's rows are read while its layers run, Engram layer by Engram layer
  (`STRATA_HY4_PREFILL_ENG_ASYNC=0`). Same rows, same tokens.
- `STRATA_GLM_PREFILL_PROF=1` / `STRATA_GLM_PROF=<n>` cover Hy4-flash (`hy4_*` prompt stages; engram, hc, attn_win,
  attn_sel, idx_* token stages) and the prompt line lists 24 stages; with `STRATA_GLM_TIMING=1` the run ends with
  how long the host waited for Engram rows.

## v1.3.179 - 2026-11-20

From the TokenWing comparison: routing counts after a prompt are aged the same in every layer. Other models give the
same bits as v1.3.178 except the Ornith-35B md5 (MTP placement only, see below).

- After a prompt, every layer's routing counts are now aged the same (`STRATA_GLM_PREFILL_FLAT_DECAY`, default on;
  `0` restores the old way). Until now each layer halved every layer's counts after adding its own, so after an 8K
  prompt 36 of GLM-5.3's 42 MoE layers had count 0 and the RAM tier threw their experts out first for the next ~200
  tokens. RTX 5090 (Gen4 x4) + RAM tier 45 GB (a 64 GB box), iGPU off, 8K prompt then 512 tokens, medians of 3:
  GLM-5.3 Maya-S-v2 25.6 -> 27.7 tok/s, V4.1 JA256 39.1 -> 40.4 tok/s (SSD reads 6.32 -> 5.67 and 3.55 -> 3.37 a
  token); V4 0731 UD-Q2_K_XL 43.0 -> 42.2 (median of 6, same SSD reads, noise). Boxes where the model fits VRAM + RAM:
  same speed (GLM-5.3 52.3 -> 53.7, V4 0731 70.2 -> 69.9, V4.1 65.2 -> 64.9, Qwen3.8 63.8 -> 64.1 tok/s on identical
  tokens). Only expert placement changes: the one-token path gives the same logits bit for bit (Ornith-35B 16 GB,
  3,071 scored tokens), and without MTP the deterministic Ornith-35B md5 is the same either way; with MTP drafting it
  changes (a verify-window near tie at token 200), so the 6-config md5 regression has a new Ornith-35B value.
- `STRATA_GLM_ROUTE_LOG` also writes `C` lines: per layer, the counts and the VRAM / RAM residents, at the first route
  and every ~64 tokens.

## v1.3.178 - 2026-11-20

Hy4-flash: a batched prompt path, a fix for a crash at 4K-token prompts, and nace-ai's GGUFs. Other models give the same
bits as v1.3.177 (the 6-config md5 regression).

- Prompts of 32+ tokens go through the prompt path a chunk at a time: the hyper-connection reads and adds, the gated
  MLA attention (window layers in sub-batches over their ring, full layers dense to 2,048 positions and then the
  indexer's pools and selection), the absorbed products as batched GEMMs per head, the dense layer 0, the Engram rows
  of the whole chunk read from the SSD by 32 threads, and the latent experts through the prompt path's expert
  grouping, MMQ / own GEMM, staging and CPU lane. Hy4-Flash Maya-XS IQ2_XXS, RTX 5090 (Gen4 x4) + RAM tier 60 GB,
  iGPU lane off, a code prompt, prompt tok/s token path -> prompt path: 459 tokens 62 -> 487 (median of 3),
  4,096 tokens 49 -> 1,092, 15,808 tokens 50 -> 1,573; decode after it unchanged. `--max-context 65536`: a 63K-token needle prompt at
  1,381 tok/s, all four facts found.
- Exactness: the numpy reference (ref/hy4.py) on the 459-token set, the 228 tokens after a 229-token context:
  KL(reference || engine) 0.16 with the token path's context, 0.18 with the prompt path's (nll 1.89 / 1.84, the
  reference 1.81). `STRATA_HY4_PREFILL=0` gives the token path back (the same bits as v1.3.177).
- Fixes: a conversation snapshot of a Hy4 prompt (the server's reuse, the CLI at 4K+ tokens) copied the GLM layout's
  indexer rows out of bounds (a crash at 4K tokens); it now keeps the window rings and the open indexer groups. The
  Engram table's file is closed when the engine stops (POSIX and Windows). Conversation slots (to a file) say they
  are not implemented for Hy4.
- nace-ai's [Hy4-flash-GGUF](https://huggingface.co/nace-ai/Hy4-flash-GGUF) loads (its indexer's attn_k / attn_q_b are
  Q8_0). Q3_K_M, same box: decode 40.5 tok/s, Japanese facts 76 / 80 (Maya-XS 76 / 80), nll on a Japanese 4K text
  3.91 (Maya-XS 4.17).
- Prompt path, shared code: experts whose gate/up rows are wider than the residual rows (2 n_ff > n_embd, Hy4's latent
  experts) get their own gate/up buffer and skip the light kernels; every other model takes the old branches.

## v1.3.177 - 2026-11-20

Tencent Hy4-flash (`hy_v4_flash`), beta. Other models give the same bits as v1.3.176 (the 6-config md5 regression).

- The engine runs Hy4-flash: gated MLA with sinks, 4 hyper-connection streams, window / sparse-indexed layers, the
  latent MoE and the Engram n-gram table (rows read from the SSD a token). peasantsmith's Maya-XS (IQ2_XXS), RTX 5090
  (Gen4 x4) + RAM tier 60 GB, iGPU lane off: decode 60.0 tok/s, prompt 66 tok/s (one token at a time); nll 1.657 on a
  459-token JA / EN / code set; the same top-1 as a numpy reference written from Tencent's semantics.
- The loader takes other converters' files: the Engram table by name in any shard and in FP8, IQ4_NL, Q8_0, F16, BF16
  or F32; BF16 / F16 projections; k_b / v_b in types the attention kernels do not read (decoded to F32 at load).
- The server: Hy4's chat template (`reasoning_effort` high / max / no_think), its turn end and `</think:opensource>`.
- Images: Hy4's vision tower on strata-vision (`tools/vision/hy4v_patch.py`, `hy4v_ref.py` for the reference and the
  vocab GGUF), M-RoPE positions (sections 12 / 10 / 10) in the engine. Matches the numpy tower at cosine 0.9998.
- Not yet: a batched prompt path (prompts read one token at a time), contexts past 16K (the indexer's selection
  starts past 2,048 positions), the MTP drafter, setup.sh's `--model` entry (pack and config by hand for now),
  an AMD run, other converters' files on a real download.

## v1.3.176 - 2026-11-20

Elastic KV (`--kv-elastic 1`, the default; qwen35 family on one CUDA GPU). `--kv-elastic 0` gives the same bits and
speed as v1.3.175.

- The KV cache's address space is reserved for the whole `--max-context` (CUDA virtual memory), but VRAM is mapped
  behind it only as the conversation reaches it: `--kv-min` positions at start (32768), then 8192 at a time. The part
  not mapped yet is lent to the weights: extra expert slots a layer on the MoE models (Laguna, Qwen3.8-Flash-Next,
  Ornith), whole-layer VRAM copies of the FFN layers that ran on the CPU on the dense Qwen3.8-27B. When the KV needs
  the room the lent part goes back first (experts move over colder ones or to the RAM tier; FFN layers run on the CPU
  again); a new conversation gives it back. The prompt's chunks stay the fixed layout's.
- RTX 5090, `--max-context 262144`, iGPU off, a code prompt of 1K / 64K / 128K / 250K tokens (bench/ctx128 client),
  decode tok/s fixed -> elastic: Laguna-S-2.1 UD-IQ4_XS 51.8 -> 75.3, 39.5 -> 50.0, 34.8 -> 35.5, 20.4 -> 20.7
  (expert slots 66 -> 120 a layer at start); Qwen3.8-27B UD-Q4_K_XL 38.3 -> 130.3, 37.0 -> 78.2, 31.5 -> 55.8,
  26.3 -> 26.2 (8.25 GB of FFN back in VRAM until the KV passes ~128K; a 1K prompt 860 -> 1,567 tok/s). Laguna
  prompts at 128K / 250K are 7% / 8% slower (in the prompt's planning stage; the cause is not found yet - giving the
  slots back takes under 1 s of it); 27B prompts are the same or faster. A new conversation after a 128K one: Laguna decodes at 81.7 tok/s again.
- Outputs: Laguna with `STRATA_DETERMINISTIC=1 STRATA_GLM_CPU_EXACT=1` gives the same tokens as v1.3.175 at 1K /
  64K / 128K (only where the experts live changes). The 27B's KV on virtual memory alone (the FFN placed as before)
  gives the same tokens as v1.3.175; with the FFN layers moved to VRAM the rows that ran on the CPU run on the GPU,
  whose sums are in another order - other tokens, as on a card with more VRAM (the answers' facts 4/4 at every size).
  KL against an all-VRAM reference (fixed at a small context), 32K / 64K: fixed 0.000473 / 0.000358, elastic
  0.000464 / 0.000377 (same top token 98.9 / 99.2% and 99.2 / 98.8%).
- Logs: one `glm elastic:` line at start (reserved, mapped, free for the weights), one for what the weights took and
  one per grow / shrink; `/v1/status` has `kv`. HIP, a split across GPUs and unified memory stay fixed and say so in
  one line. Idle conversations' KV is not moved to RAM (not part of this change).

## v1.3.175 - 2026-11-19

`--kv int8` at long contexts: faster prompts on the qwen35 family, Laguna support, and a start-up hint. fp16 KV (the
default) gives the same bits as v1.3.174.

- The int8 KV cache's prompt attention (qwen35 / qwen35moe, head_dim 256) ran on an older two-pass kernel; it now runs
  on the one-pass tensor-core kernel fp16 uses (the int8 rows are turned into the same FP16 values as before inside
  the kernel). Qwen3.8-27B UD-Q4_K_XL, RTX 5090, a 250K-token code prompt at a 256K context: prompt 599 -> 1,410
  tok/s (fp16: 1,530), decode 38.4 tok/s, answers correct. At 64K the prompt's attention took 19.5 s, now 7.0 s
  (fp16 6.4 s). KL against fp16 KV is unchanged (0.000504 before and after, 1,023 tokens after a 32K context).
- Laguna takes `--kv int8` (K and V 8-bit, a scale per 32 values): at 256K the KV cache is 6.56 GB instead of 12.35,
  and the expert pool 18.64 GB instead of 12.81 (96 slots a layer instead of 66). Decode at 256K is 20.9 tok/s against
  19.8 with fp16: at that length decode is held by the attention over the long context, not by the experts. KL against
  fp16 KV: 0.0039 after a 32K code context (256 tokens), 0.030 on the 3K EN / JA / code token-path set with the CPU
  lane's exact arithmetic (the same set with only the experts' placement changed: 0.023 without it); nll within
  0.005. `--kv q4_0` / `k8v4` on Laguna now say in one line that they run fp16.
- When fp16 KV pushes a dense model's FFN to RAM, or costs the expert pool at least 1 GB and 10% of it (qwen35 family,
  Laguna), the engine prints one `hint:` line with the KV size and what `--kv int8` would free. The default stays fp16.
- New page [docs/CONTEXT.md](docs/CONTEXT.md) (EN / JA): each model's context limit from its GGUF (256K for the Qwen3.5/3.8 family, Ornith and Laguna; 1M for V4, V4.1 and GLM-5.3-Flash; 512K for SenseNova-Loop-9B), the 64K / 128K / 256K measurements of eight models on an RTX 5090 (all eight start and answer at 256K), the KV memory per model at 128K / 256K, and the `--max-context` / `--kv` to set per card.

## v1.3.174 - 2026-11-19

On Linux the server now helps against systemd-oomd, which on Ubuntu desktops can end the whole terminal (engine,
server and shell) while a big model loads. Greedy and seeded outputs are as in v1.3.173.

- Before the engine starts, when free RAM (MemAvailable) is under 0.8x the model's size and the user's slice holds
  1 GiB or more of file cache, the server drops the model files' clean cached pages (posix_fadvise DONTNEED). The
  engine reads them again anyway, as the model does not fit in what is free, but the cache the previous run left adds
  to the slice's memory and reclaim, which is what systemd-oomd judges. One `[abyss] memory: released N GB ...` line
  says it happened.
- While the engine runs the server keeps a small marker next to the engine log (`<log>.engine-run.json`) and removes
  it on a clean stop. At the next start a marker from an engine that is gone gets one line: stopped by systemd-oomd
  (with the journal's line) or did not end cleanly. An engine the same server restarted itself is not reported.
- `STRATA_OOMD_GUARD=0` turns both off.

On Windows the RAM tier is no longer cut short by a page file that can still grow.

- The RAM tier (and the engine's other free-RAM checks) counts the commit a page file can still gain by growing (a
  system-managed page file, or one set with initial < maximum), not only what is left at its current size. With an
  8 GB initial / 32 GB maximum page file a tier sized from free RAM came out several GB smaller, those experts read
  from the SSD (the idea is from Strata's issue #5742). The growth is read from the page file settings in the registry
  and each file's size, at most to the drive's free space less 1 GB; a fixed-size page file is unchanged. The warning
  about a small page file counts the growth and asks to raise the maximum size. `STRATA_PAGEFILE_GROWTH=0` = the
  current size only, as before.

## v1.3.173 - 2026-11-19

Claude Code's conversation compaction no longer fails on Qwen3.8-27B with "summarization produced empty response", and
Ornith-1.5-122B / Qwen3.5-9B QSA reuse the conversation on turn 2 again (issue #52). No engine change: greedy and
seeded outputs are as in v1.3.172.

- Older Qwen3.5-family chat templates (Ornith-1.5-122B 16G64G / 24G64G, Qwen3.5-9B QSA GGUFs; issue #52) render an
  assistant turn before the last user message without its `<think>` block. Turn 2's prompt was then not turn 1's
  prompt plus the new tokens, the delta-net layers cannot roll back, and every turn read the whole conversation again
  (the reporter: 234K tokens, ~600 s a turn on an RX 9070 XT). The server now gives such a template the newer
  templates' test (keep the block unless `preserve_thinking` is false; `STRATA_KEEP_PAST_THINK=0` = the template as it
  is). Qwen3.5-9B QSA, RTX 5090, a 4.9K-token system message and 2 turns: turn 2 reused 0 -> 4,917 tokens (read
  4,940 -> 358). Templates that already know `preserve_thinking` (Qwen3.8-27B) or always keep the block (Ornith-35B)
  are unchanged.

- A system message that comes right after a user message (Claude Code's notes: environment, files read before a
  compaction, deferred tools, agent types) now goes in before that user message, after the turn's tool results, so
  the user's own words are the last thing the model reads. Before, it stayed in place: Claude Code's compaction
  request ends with the user's "summarize, do NOT call any tools" and then such a note, and the model read the
  tool list last and called Read instead of writing the summary. Replaying one recorded compaction request (33.6K
  tokens, Qwen3.8-27B UD-Q4_K_XL, RTX 5090): a tool call instead of the summary 6 of 16 times -> 0 of 16. The place
  is the same every turn, so the conversation cache still matches (Claude Code, turn 2 read only its new tokens);
  saved conversations from v1.3.172 are read again once. Checked end to end: Claude Code 2.1.323 on a 49,152-token
  context compacted 3 times in a row (v1.3.172: the 2nd or 3rd failed).

## v1.3.172 - 2026-11-19

Server guards: a prompt that leaves too little room to answer is a "prompt is too long" error (Claude Code compacts on
it) instead of a cut answer, tool arguments keep their declared type through Optional / anyOf, and a client that stops
reading no longer holds the server. No engine change: greedy and seeded outputs are as in v1.3.171. Checked on
Qwen3.8-27B UD-Q4_K_XL (RTX 5090, context 16384): an Optional[bool] / Optional[str] tool call came back as true / "42";
a 15,653-token prompt with max_tokens 4096 got the 400 (723 tokens left < 1024); a streaming client that stopped
reading was cancelled after 5 s (`STRATA_HTTP_STALL_S=5`) and the next request answered at once; a 13K-token streamed
prompt was not cut. Ideas from Strata, written on Abyss's own code.

- A clamped max_tokens has a floor: when `fit_max_tokens` shortens a max_tokens the context cannot hold (the Anthropic
  API by default), it now leaves at least min(1024, context / 4) tokens (`STRATA_FIT_FLOOR`; 1024 is the answer
  room's own reserve). Fewer is a 400 `invalid_request_error` "prompt is too long: N tokens > M maximum", the Anthropic
  API's context-overflow words, on which Claude Code compacts the conversation (OpenAI API: code
  `context_length_exceeded`). Before, "max tokens 4096 ... answering with up to 56": the answer room cut the reasoning,
  no answer or tool call fit, and the agent repeated the cut sentence turn after turn (Strata 33cfc83aa). A prompt
  that leaves no room at all says the same. A request without max_tokens still gets the rest of the context.
- Tool-call arguments read their declared type through anyOf / oneOf (nested, up to 8 levels) and type lists, not only
  a top-level `type` (Pydantic writes Optional[X] as anyOf): an Optional[bool] `True` is a bool (was the string
  "True"), an Optional[str] `42` / `true` stay strings (were 42 / true), a ["string", "integer"] `true` stays "true".
  A branch with a `$ref` or no type means "no schema", read as before. Qwen, GLM and DSML forms, whole and streamed
  (Strata 5e965ec57).
- A stall limit on the HTTP socket (`STRATA_HTTP_STALL_S`, default 120 s, per read or write, not per request): a client
  that sent a streaming request and stopped reading (a PC gone to sleep, a dropped VPN or NAT) filled the send buffer,
  the write never returned and the engine's turn was held - every later request waited for good (reproduced with a
  local socket). Now the write fails, the answer is cancelled as on a disconnect, and the queue moves on; a request
  body that stops arriving is a 408, a silent connection is closed (Strata 99b1b27b1).

## v1.3.171 - 2026-11-19

DeepSeek V4 0731 / V4.1 answers no longer stop on files whose layers mix expert types (a prompt-path race), V4 0731
answers Japanese requests in Japanese, and Qwen3.8-27B gets z-lab's DFlash 2 block drafter beside the NextN block, on
by default where it fits in VRAM (code +22-25%, reasoning +20-24% at 128K, Japanese prose unchanged; the setup fetches
it). Greedy and seeded outputs are as in v1.3.170 (deterministic md5 of the regression configs unchanged).

- DFlash 2 on the dense qwen35 path: `src/core/dflash2.cu` (written for Qwen3.8-Flash-Next) now also runs z-lab's
  [Qwen3.8-27B-DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2-GGUF) (5 layers over the target's layers
  6/20/34/48/62, Q4_K / Q6_K weights, up to 7 drafts a step) with `STRATA_Q35_DFLASH=<file>`. Its products run on
  MMQ (3.9 -> 2.2 ms a draft on an RTX 5090); ~1.4 GB of VRAM.
  Each step takes the drafter of the higher measured tokens a ms: 10 steps taking turns at the start, then the other
  one tried for 8 steps against the incumbent's 8 steps before (the same stretch of text), less often after a clear
  loss. DFlash 2's width is cut by its walk confidences (calibrated as it runs) against the measured window times.
  Copy drafts still go first. While the answer is CJK prose (a third of its recent pieces kana / ideographs, from the
  drafter's vocab) the NextN block drafts and DFlash 2 keeps only its newest 256 context rows (it lost 2.7-3.6% on
  Japanese prose before); its context rows are committed in one pass when it drafts, not a pass a step.
  RTX 5090, decode tok/s, median of 3, v1.3.170 -> v1.3.171 (ja / en / code / think: 128K context, 1,200 tokens;
  edit / swe-bench: 16K, 512 tokens):
  L-Q4_0: ja 121.2 -> 121.4, en 128.8 -> 132.3 (+2.7%), code 185.6 -> 231.3 (+24.6%), think 135.1 -> 162.5 (+20.3%),
  edit 292.0 -> 306.8 (+5.0%), swe-bench 309.3 -> 318.8 (+3.1%);
  UD-Q4_K_XL: ja 100.6 -> 100.9, en 109.0 -> 114.4 (+4.9%), code 158.4 -> 194.1 (+22.5%), think 128.0 -> 158.1 (+23.5%),
  edit 227.1 -> 239.5 (+5.5%), swe-bench 153.1 -> 173.6 (+13.4%).
  Tokens a verify step on code 3.29 -> 4.90 / 3.47 -> 5.15. VRAM peak +1.4 GB (128K: 25.9 -> 27.3 GB on L-Q4_0).
  VRAM capped at 24 GB (32K, 512 tokens, L-Q4_0 / UD-Q4_K_XL): code 179.1 -> 222.1 / 163.6 -> 202.6, edit 290.9 -> 307.1
  / 229.0 -> 240.5, Japanese the same; short English answers on L-Q4_0 -0.9% (132.2 -> 131.0, median of 3).
  Capped at 16 GB the drafter is dropped: the same output as v1.3.170, the same speed (-1.5 to +1.4%, one run each).
  It needs the model's FFN all in VRAM beside it: otherwise (a 16 GB card) the engine drops it at the start
  ("dflash: dropped"; `STRATA_Q35_DFLASH_KEEP=1` keeps it). One NVIDIA GPU; AMD not measured.
- Setup: `./setup-deepseek.sh --model qwen38-27b` downloads the drafter (Q4_K_M, 1.14 GB, pinned to the measured commit,
  checked against Hugging Face's SHA-256) and names it in the config where the file, its context and the drafter fit
  in one NVIDIA GPU's VRAM (UD-Q4_K_XL: a 24 GB+ GPU). `--no-dflash` skips it (and takes it out of a config),
  `--dflash` sets it up on a smaller GPU too.
- Server: DeepSeek V4 0731 answers a Japanese question in Chinese now and then, the original weights too. A request
  without a system message whose last user message has kana now gets the system message `日本語で答えてください。`
  (V4 0731 only; V4.1 and other models unchanged). 8 Japanese prompts x 6 seeds: Chinese answers 14 -> 1 of 48 (the
  original, UD-Q8_K_XL), 16 -> 1 (a 2-bit file); the `ja-en` language profile alone 12 of 48. `STRATA_JA_SYSPROMPT=0`
  = old. The engine is unchanged.
- DeepSeek V4 0731 / V4.1: a prompt could leave a VRAM expert with garbage bytes, and the answer stopped a few tokens
  later with "glm router: layer N decode invalid expert ID or non-finite score" (HTTP 422). Files whose MoE layers
  mix expert types (different slot strides from layer to layer, such as the 32G96G L97 V4 0731 file) hit it, most
  often on the second turn of a conversation. The prompt path's three staging buffers were placed at the current
  layer's stride, so a layer with larger experts put its first buffer over the previous layer's second and third ones.
  Its copies waited only for the first buffer, and they overwrote experts that the post-prompt seed
  (`STRATA_GLM_SEED_TAIL`, v1.3.147) and that layer's products still had to read. The buffers now sit at the largest
  stride for every layer. RTX 5090, Gen4 x4, L97: 24 two-turn conversations with `STRATA_GLM_PROMOTE=0`
  24 -> 0 stops, with the defaults 9 -> 0. Speed is unchanged (4K prompt, 512 tokens, medians of 3: L97, UD-Q2_K_XL,
  V4.1 JA256, GLM-5.3-Flash within +-1% for prompt and decode, the first 64 tokens within +-3%). The deterministic md5
  of the regression configs is unchanged.

## v1.3.170 - 2026-11-18

QSA on AMD (issue #51), MiMo-V2.6-Distill-Qwen-9B QSA in the setup, long copy drafts on Qwen3.8-27B (edit +23%, swe-bench
+52%), boolean tool arguments, fresh seeds for seedless requests, ABL3 uncensor files. Greedy and seeded outputs are as in
v1.3.169 (deterministic md5 of the regression configs unchanged).

- QSA on AMD: Qwen3.5-9B QSA runs QSA on HIP too (it ran dense there); Ornith-1.5-9B QSA and Qwen3.8-27B QSA take the
  same code (not measured on AMD).
  The HIP build no longer turns QSA off for qwen35 GGUFs with indexers (the 4-line guard in `q27_qsa_setup`); the
  kernels were already built for HIP. Thanks to issue #51, which removed the guard and measured it on an RX 9070 XT
  (gfx1201, Qwen3.5-9B QSA Q4_K_M): decode at 100K 55.4 -> 78.7 tok/s, prompt 1,534 -> ~1,990 tok/s, needle 3/3 at 8K /
  32K / 100K. Checked here on a Radeon 8060S (gfx1151, the iGPU alone, the same file, dense = `STRATA_Q35_QSA=0`, 2 runs
  each): decode 8K 65.1 -> 65.4 tok/s, 32K 53.2 -> 57.4 (+8%), 128K 30.4 -> 48.1 (1.59x); prompt 8K -6.5%, 32K +11%,
  128K 326 -> 509-585 tok/s. HIP's QSA against the RTX 5090's QSA (teacher-forced, 1,024 tokens): KL 0.003 / 0.010 /
  0.053 on an 8K code, a 32K code and a 32K Japanese sample - the same as HIP's dense against the 5090's dense (0.003 /
  0.010 / 0.059). Needle through the server at 32K / 60K / 100K: 4/4 (dense at 100K 4/4).
  `STRATA_Q4X_QSA_DECODE` / `STRATA_Q4X_QSA_BATCH` stay off by default on HIP: they belong to Qwen3.8-Flash-Next and
  do not change these files.
  CUDA builds are unchanged (the removed lines were HIP-only; the CUDA object code is the same).
- MiMo-V2.6-Distill-Qwen-9B QSA (BETA): MiMo with Qwen3.5-9B QSA's indexer grafted on.
  `./setup-deepseek.sh --model mimo-9b-qsa` (Windows: `setup-deepseek.bat --model mimo-9b-qsa`) downloads
  zephel01/MiMo-V2.6-Distill-Qwen-9B-QSA-GGUF (Q4_K_M 5.9 GB by default, `--quant Q8_0` 9.6 GB), checks it against Hugging
  Face's SHA-256, puts Qwen3.5-9B's NextN block in `MTP/` as `--model mimo-9b` does, packs it and writes the config
  (MiMo's sampling: temperature 0.6, top_p 0.95, top_k 20). Text only.
  The files are bartowski's MiMo GGUFs byte for byte plus Qwen3.5-9B QSA's 35 indexer tensors and QSA keys (7 QSA layers,
  layer 3 dense, top_k 4096), not retrained on MiMo. RTX 5090, 128K prompt, against the same file dense
  (`STRATA_Q35_QSA=0`): decode 208 vs 126 tok/s (Q4_K_M), 181 vs 124 (Q8_0); prompts -8%; KL 0.124 / 0.105 on 6 held-out
  samples (Qwen3.5-9B QSA 0.032, Ornith-1.5-9B QSA 0.141), nll +0.2% / +0.6%; needle at 125K 4/4 (Q4_K_M; Q8_0 3/4 dense
  and QSA alike).
  GPU table measured capped: 11 GB for a 32K context, 12 GB for 128K (at 11 GB a 128K context keeps 1.32 GB of the FFN in
  RAM: 145 tok/s against 206 at 12 GB); Q8_0 3.7 GB more.
- Engine: long copy drafts on the dense qwen35 (Qwen3.8-27B, Qwen3.5-9B, MiMo-9B with a NextN drafter): a window copies up
  to 7 tokens (was 5) from where the text repeats (the longest of the last 4 three-token matches, or an 8-token key
  table), as many as the measured hit rate and the measured window time say pay best, and only when that beats the
  NextN rate; `STRATA_Q35_COPY_K=0` = old, `STRATA_Q35_COPY_KEY8=0` drops the key table. The verify window's norms and
  SwiGLU run one launch over the columns (same math; an 8-column window 28.1 -> 24.9 ms on Qwen3.8-27B;
  `STRATA_Q35_VERIFY_ROWS=0` = old). RTX 5090, greedy, median of 3, Qwen3.8-27B L-Q4_0: edit 236.1 -> 289.7 tok/s
  (+22.7%), swe-bench 30 202.5 -> 308.3 (+52.2%), code +6.3%, en +4.2%, ja +3.3%, thinking +3.8%; UD-Q4_K_XL edit +15.6%,
  swe +10.7%, prose +2.7-8.3%; Qwen3.5-9B edit +21.9% swe +54.4%, MiMo-9B +19.6% / +43.8%. Outputs are the same as
  without drafts (deterministic md5, 20 pairs).
- Server: a tool-call parameter the schema declares `boolean` (not `string`) written `True` / `False` (any case, also
  the quoted word) comes back as a JSON bool, not the string `"True"` - Qwen, GLM and DSML forms, whole and streamed.
  Models write Python's spelling with thinking off; clients failed on the type. Other words and string parameters
  stay as written.
- Engine (opt-in): speculative sampling for sampled requests on the qwen35 / qwen35moe NextN drafter
  (`STRATA_SPEC_SAMPLING=1` for requests without a seed, `2` for seeded ones too). The drafter samples its drafts and a
  window keeps each with probability min(1, p/q), else draws from max(0, p - q): the tokens are distributed exactly as
  without drafts (checked against no-draft sampling on 3,500 short answers), more drafts stay. RTX 5090, Qwen3.8-27B
  UD-Q4_K_XL: temperature 1.0 +1.5-2.5% tok/s, 0.6 -0.5% (noise level), so off by default. Greedy, seeded and default
  requests are bit-identical to v1.3.169.
- Engine: a sampled request without a seed gets a fresh seed on the GLM / DeepSeek / Qwen pack path. Before, every
  such request drew from the engine's seed 0 and counter 0, so the same prompt gave the same answer every time
  (regenerate changed nothing). Requests with `seed` and greedy requests are unchanged.
- Uncensor: ABL3 files - each refusal direction carries its own scale (`--abl-build ... --abl-dir-scales C1,..`), so a
  second direction (e.g. the medical / legal / financial advice refusals') is taken out less than the first; the V4 0731
  UD-Q2_K_XL file built this way moves the text KL against the unedited model from 0.0116 to 0.0118 (deterministic,
  4 texts, 1660 tokens). ABL1 / ABL2 files load as before (deterministic md5 unchanged); an older engine refuses an
  ABL3 file at start. `--abl-build` also gains `--abl-search N` (per-layer strength profile under a text-KL guard),
  `--abl-profile` and `--abl-dump`; `tools/abl_prompts.py --text`. Other outputs as in v1.3.169 (deterministic md5 of
  the 6 regression configs unchanged).

## v1.3.169 - 2026-11-18

SenseNova-Loop-9B (arch `sensenova_loop`, Apache-2.0) runs on the dense qwen35 path and installs with the one-command setup.
Other models' outputs are as in v1.3.168 (deterministic md5 of Qwen3.5-9B, Qwen3.5-9B QSA, MiMo-9B, Qwen3.8-27B QSA and
Ornith-35B unchanged).

- Engine: SenseNova-Loop-9B, a looped Qwen3.5-9B (32 blocks run as 56 layers; blocks 4-27 a second time) with two-stream
  mHC around the loop. The second pass reads the first pass's weights and keeps its own KV rows and linear-attention
  state; the mHC routers (gates + Sinkhorn mix) run in one kernel per sublayer on the token, prompt and draft-window
  paths; RoPE with the file's YaRN (factor 2). One GPU, FFN in VRAM, n-gram drafts (no NextN block). Text only.
  Against the model's own llama.cpp fork (KL, RTX 5090): Q4_K_M 0.005-0.009 (the engine's level on any Q4_K_M file),
  Q3_K_M / Q4_0 / Q8_0 0.0002-0.004. Decode 102 / 97 / 63 tok/s at 4K / 32K / 128K (Q4_K_M), prompts 5,120 / 5,045 /
  3,553 tok/s. Japanese answers sometimes contain a few Chinese words (3 of 8 prompts; 2 of 8 with
  `STRATA_LANG=ja-en`); the KL above says this is the model's own habit, not the port.
- `./setup-deepseek.sh --model sensenova-loop-9b` (Windows: `setup-deepseek.bat --model sensenova-loop-9b`) downloads
  guideboardlabs/SenseNova-Loop-9B-GGUF (Q4_K_M 5.6 GB by default; `--quant Q3_K_M`, `Q4_0` or `Q8_0`), checks each file
  against Hugging Face's SHA-256, packs it and writes the config (sampling from the GGUF: temperature 1.0, top_p 0.95).
  GPU table measured capped: 10 GB for a 32K context, 12 GB for 64K, 14 GB for 128K.
- `tools/iq_pack.py` packs `sensenova_loop` GGUFs (as qwen35 under the file's key prefix; the F32 mHC routers as stored).

## v1.3.168 - 2026-11-17

MiMo-V2.6-Distill-Qwen-9B in the one-command setup, with Qwen3.5-9B's NextN block as its drafter; the server reads a
`<think>` the model writes itself (the engine is unchanged; outputs as in v1.3.167).

- Server: a chat template that leaves `<think>` to the model (MiMo v2.6's ends the prompt at `<|im_start|>assistant\n`)
  had `reasoning_content` start with the text `<think>`, and a client sending the turn back got `<think><think>` in the
  prompt. When the prompt's last tokens do not open the reasoning, the answer's first token is now checked: `<think>` is
  dropped, anything else starts the answer as content. Templates that open `<think>` themselves (Qwen, Ornith, GLM,
  Laguna, DeepSeek) are unchanged.
- `./setup-deepseek.sh --model mimo-9b` (Windows: `setup-deepseek.bat --model mimo-9b`) downloads
  bartowski/MiMo-V2.6-Distill-Qwen-9B-GGUF (Q4_K_M by default, `--quant Q8_0`), checks its SHA-256, packs it and writes
  the config (sampling from the GGUF: temperature 0.6, top_p 0.95, top_k 20). Same shapes and GPU peaks as Qwen3.5-9B, so
  Qwen3.5-9B QSA's GPU table: an 11 GB+ GPU for up to 128K (a VRAM cap was not measured on MiMo). Text only.
- The files have no NextN block. Qwen3.5-9B's own block (blk.32 of its Q4_K_M, 0.16 GB) drafts for MiMo: the setup
  fetches it into `MTP/` beside the GGUF, where the engine takes it by itself; when it cannot, MiMo runs with n-gram
  drafts only.
- RTX 5090, Q4_K_M, chat prompt + 256 tokens, 2 runs each (identical): decode 217 / 186 tok/s at 4K / 32K with n-gram
  drafts, 273 / 228 with the borrowed block (76-78% accepted), Qwen3.5-9B with its own 313 / 247 (83-87%); prompts
  7,900-9,100 tok/s for all three. 128K: decode 117.5 / 126.0 tok/s, prompt 6,322 / 6,156. GPU peaks 11.17 GB at 32K,
  14.27 GB at 128K (15.11 with the block).

## v1.3.167 - 2026-11-17

GLM-5.3-Flash: the verify window with n-gram drafts is pipelined and on by default on NVIDIA cards with 24 GB or more.

- The window (`STRATA_GLM_WINDOW=2`, opt-in since v1.3.145) now runs pipelined, as V4.1's (v1.3.146): the columns in two
  groups on their own streams, so the GPU runs one group's attention while the CPU lane computes the other group's
  RAM-tier experts. The same tokens as without the window.
- On by default when the VRAM budget is 24 GB or more (`STRATA_GLM_VRAM_GB` when set, else the card's memory); off below
  24 GB, as before. DGX Spark keeps its NextN window (`1`); AMD stays off. `STRATA_GLM_WINDOW=0` gives the old decode,
  `STRATA_GLM_WINDOW_PIPE=0` the old batched window. The engine prints its choice on stderr (`glm window: default ...`).
- RTX 5090 (Gen4 x4, 123 GB RAM, iGPU off), GLM-5.3-Flash Maya-S-v2 IQ2_XXS, RAM tier 60 GB, 512 tokens, median of 3,
  window off -> on:

  | VRAM | edit task | swe-bench text | prose (p4k) | prose (rail) |
  |---|---|---|---|---|
  | 32 GB | 44.2 -> 56.8 tok/s (+28.5%) | 46.7 -> 52.2 (+11.9%) | 51.4 -> 51.3 (-0.2%) | 60.3 -> 59.0 (-2.2%, inside the runs' spread) |
  | 24 GB (`STRATA_GLM_VRAM_GB=24`) | 26.2 -> 30.3 (+15.7%) | 28.8 -> 29.9 (+3.8%) | 34.2 -> 34.5 (+0.7%) | 40.5 -> 40.7 (+0.5%) |
  | 16 GB (`STRATA_GLM_VRAM_GB=16`) | 15.0 -> 14.8 (-0.9%) | 17.1 -> 16.1 (-5.3%) | 21.4 -> 21.2 (-1.1%) | 24.3 -> 24.4 (+0.4%) |

  At 16 GB the window's buffers take expert slots (VRAM hits 27 -> 23% on swe-bench text, more disk reads), hence the
  24 GB line.
- Outputs: deterministic-mode md5 unchanged for all six regression configs (GLM p4k 1f34019e60 with the window on at
  32 GB and off at 16 GB; edit 764e8340e3 window off / on / batched); the window check (46 windows) and the rewind check
  show 0 differences.
- Not measured: Windows CUDA (the same 24 GB rule applies) and GLM-5.3 models other than Flash that share its
  architecture.

## v1.3.166 - 2026-11-17

Ornith-1.5-9B QSA in the one-command setup (the engine is unchanged; outputs as in v1.3.165).

- `./setup-deepseek.sh --model ornith-9b-qsa` (Windows: `setup-deepseek.bat --model ornith-9b-qsa`) downloads
  zephel01/Ornith-1.5-9B-QSA-GGUF (Q4_K_M by default, `--quant Q8_0`), checks its SHA-256, packs it and writes the config.
  Same architecture, shapes and QSA layout as Qwen3.5-9B QSA (layer 3 dense, top_k 4096), so the same GPU table: an 11 GB+
  GPU holds a 128K context (that table is Qwen3.5-9B QSA's capped run; on Ornith the uncapped peaks, 11.2 / 12.4 / 14.9 GB at
  32K / 64K / 128K, are identical, a cap was not measured). A smaller GPU stops before the download. Drafts use the file's
  own NextN block; text only.
- Q4_K_M at a 128K prompt on the RTX 5090: decode 138.1 -> 214.8 tok/s (1.56x dense attention on the same file; MTP
  acceptance 86.6% -> 82.8%, one prompt), prompt -7.9%; KL against dense 0.141 (Qwen3.5-9B QSA 0.032; quant-only KL 0.318 vs
  0.072, the same ratio: Ornith is more sensitive at 128K); needle at 125K 4/4. llama.cpp cannot load the file.

## v1.3.165 - 2026-11-17

More weight types on Abyss's own int8 tensor-core prompt GEMM (in place of llama.cpp's MMQ) on the RTX 5090 (sm_120).
Prompts are as fast or faster; KL is unchanged (within run-to-run spread).

- Now on by default for IQ4_XS, Q4_K, Q5_K and Q6_K experts, and for IQ4_XS, Q4_K, Q5_K and Q4_0 dense layers (with
  the v1.3.161 types). Q8_0, a dense layer's Q6_K, MXFP4 / NVFP4 and the types not yet measured in a model (IQ3_S,
  Q3_K, Q2_K, Q4_1, Q5_0) stay on MMQ. `STRATA_PROMPT_MMQ=1` = the old path; `STRATA_PROMPT_OWN_TYPES` picks types.
- Prompt speed, MMQ -> own (tok/s, median of 3): Qwen3.8-27B L-Q4_0 4K 3,255 -> 3,632 (+11.6%), 32K 3,095 -> 3,393
  (+9.7%), 128K 2,206 -> 2,340 (+6.1%); UD-Q4_K_XL 4K 3,104 -> 3,181 (+2.5%), 128K 2,130 -> 2,149; UD-Q6_K +0.4% to
  0%; Ornith-35B 4K 8,068 -> 8,325 (+3.2%), 128K 5,941 -> 5,975; Ornith-122B the same (981 -> 979 at 4K, 2,317 ->
  2,318 at 128K). The kernel's tile order also changes GLM / V4 / V4.1 prompts: 4K -0.1% to -0.7% (within spread),
  16K and longer +0.3% to +5% (V4.1 JA256 128K 4,257 -> 4,476).
- KL vs the token path (MMQ / own): Qwen3.8-27B UD-Q4_K_XL 0.0030 / 0.0004, Ornith-35B 0.0090 / 0.0108, Ornith-122B
  0.0041 / 0.0036. Outputs: Ornith-35B and Ornith-122B change (another summation order); Qwen3.8, GLM, V4 and V4.1
  are as in v1.3.164; with `STRATA_PROMPT_MMQ=1` all as before.

## v1.3.164 - 2026-11-17

The engine program is renamed to `abyss`, and a prebuilt CUDA engine is attached to the release (trial). Outputs as in
v1.3.163 (same md5).

- **The engine is now `abyss`** (`abyss.exe` on Windows); `strata` stays beside it as an alias for now, so configs and
  scripts that name `build/strata` keep working. The setup and `./abyss.sh` point a config at `abyss` once that file is
  there (after the next build or prebuilt download).
- No CUDA toolkit or compiler needed (trial): without `nvcc` or a C++ compiler, or with `--prebuilt`, the setups
  download the prebuilt engine from the release (Windows x64 / Linux x64, RTX 30 / 40 / 50, CUDA 13.3; NVIDIA driver
  580+ required, 610+ recommended), check its SHA-256 and unpack it into `build/` (MANUAL, "No compiler").

## v1.3.163 - 2026-11-17

Qwen3.5-9B QSA in the one-command setup (the engine is unchanged; outputs as in v1.3.162).

- `./setup-deepseek.sh --model qwen35-9b-qsa` (Windows: `setup-deepseek.bat --model qwen35-9b-qsa`) downloads
  zephel01/Qwen3.5-9B-QSA-GGUF (Q4_K_M by default, `--quant Q8_0`), checks its SHA-256, packs it and writes the config.
  The whole file runs in VRAM: an 11 GB+ GPU holds a 128K context (measured with the GPU capped at 11 GB: peak
  10.68 GB, same speed); Q8_0 is counted at +4.0 GB (its larger file; not measured). A smaller GPU stops before the
  download. Contexts above 128K are capped at 128K (not measured). Drafts use the file's own NextN block; text only.
- The "not enough VRAM" message names each model's own minimum (the FFN-in-RAM advice only for Qwen3.8-27B).

## v1.3.162 - 2026-11-17

Qwen3.5-9B with QSA (sparse attention for long prompts), and a server settings fix (#50).

- qwen35 QSA: an attention layer whose `attention.compress_ratios` entry is 0 now attends densely while the other
  attention layers keep the indexer's selection (before, any mismatch made the whole file dense). Its indexer
  tensors can be left out of the file. `STRATA_Q35_QSA_DENSE_LAYERS=3,31` keeps listed layers dense (a test
  override); the start-up line names the dense layers. Files with ratios on every attention layer (Qwen3.8-27B QSA)
  run as before (same md5).
- This runs the new Qwen3.5-9B QSA files (layer 3 dense, top_k 4096; MANUAL "Qwen3.5-9B QSA"). Q4_K_M at a 128K
  prompt on the RTX 5090: decode 132.7 -> 239.9 tok/s (1.81x dense attention on the same file), prompt 6,026 ->
  5,554 tok/s (-7.9%); 128K KL vs dense +0.6% to +3.1% over 8 texts (largest: Japanese +3.1%, agent +2.8%); needle
  at 125K 4/4. `STRATA_Q35_QSA=0` = dense. llama.cpp cannot load these files.
- Server: `STRATA_LANG` / `STRATA_LANG_THINK` in a config's `"env"` now reach the server, where the language profile
  is applied (they went to the engine only, so the profile stayed off unless set in the server's own environment)
  (#50).

## v1.3.161 - 2026-11-17

Abyss's own int8 tensor-core GEMM for the prompt's expert (and dense FFN) products, in place of llama.cpp's MMQ, on the
RTX 5090 (sm_120). Prompts are as fast or faster; KL is unchanged (within run-to-run spread).

- Default on sm_120 for IQ2_XXS, IQ2_XS, IQ3_XXS, IQ2_S, IQ1_S, IQ4_NL and Q2_0 experts, and for dense FFN layers of
  those types. Other GPUs and other types stay on MMQ until measured. `STRATA_PROMPT_MMQ=1` = the old path (outputs
  as in v1.3.160); `STRATA_PROMPT_OWN_TYPES` picks the types (`all` = every type).
- Prompt speed, MMQ -> own (tok/s, median of 3): GLM-5.3-Flash Maya-S-v2 IQ2_XXS 32K 2,324 -> 2,366, 128K 2,306 ->
  2,346; V4 0731 UD-Q2_K_XL 32K 3,020 -> 3,054, 128K 2,798 -> 2,845; V4.1 JA256 32K 2,583 -> 2,857 (+10.6%), 128K
  4,223 -> 4,394; Qwen3.8 UD-IQ3_XXS 32K 3,115 -> 3,260; Qwen3.8-27B UD-IQ2_XXS (dense) 4K 2,914 -> 3,150 (+8.1%),
  128K 2,028 -> 2,133 (+5.2%).
- KL vs the token path (2 runs each, MMQ / own): GLM 0.0200 / 0.0205, V4 0.0053 / 0.0055, V4.1 JA256 0.0082 / 0.0071,
  Qwen3.8 0.0237 / 0.0243, Qwen3.8-27B UD-IQ3_XXS 0.00083 / 0.00075.
- The kernel reads every type MMQ reads (plus IQ1_M and NVFP4); the types not on by default are slower than MMQ on
  small expert launches for now. A HIP (WMMA int8, gfx11 / gfx12) version is in and correct, but slower than
  MMQ-on-HIP, so HIP stays on MMQ.
- Deterministic md5 changes on the default path for the models whose products moved (GLM, V4, V4.1, Qwen3.8);
  Ornith-35B / Ornith-122B unchanged; with `STRATA_PROMPT_MMQ=1` all six match v1.3.160.
- CI: expert_multi_test is skipped (not failed) on a runner without AVX512-VNNI/VBMI.

## v1.3.160 - 2026-11-16

Language profiles against stray scripts in answers, and the #48 follow-up. Without a profile the outputs are
unchanged (6-config md5 the same).

- Language profiles (`"lang": "ja-en"` in a request, or `STRATA_LANG` for the server default): tokens of scripts the
  profile does not allow get -inf at the sampler, before greedy, sampling, every draft/verify window (n-gram, MTP /
  NextN, DSpark) and the draft heads. Profiles: `ja-en`, `zh-en`, `ko-en`, `en`, experimental `zh-Hans-en` /
  `zh-Hant-en`. By default only the answer is limited (`"lang_think": true` / `STRATA_LANG_THINK` also limits the
  thinking). `ja-en` keeps every JIS X 0213 kanji, so Japanese words are never cut; Greek stays allowed for formulas.
  Special, stop, think and tool tokens are never banned. Qwen3.8 UD-IQ3_XXS, 40 Japanese medical/explainer questions
  x 3 seeds with thinking: answers with Chinese mixed in 10/120 (8.3%) -> 0/120, same time. Per-tokenizer class
  tables ship in `data/token_classes/` (built on the fly if the vocabulary differs).
- OpenAI `logit_bias` on `/v1/chat/completions` (whole output).
- Mirror (`STRATA_GLM_MIRROR`): an overlay pack opens its shards through links named `overlay-NNNNN-of-NNNNN.gguf`;
  the mirror is now also looked up by the link target's file name, so a copy of the original shards on a second
  drive is found (#48).
- Docs: two M.2 drives on a 16 GB GPU + 64 GB RAM (#48, docs/SSD2): -43% SSD wait, +25% decode; deepseek41: the Q5_K
  dense overlay on a 16 GB card at 507,904 context (decode 15.4 -> 17.4 tok/s, 469K prompt 1,720 -> 629 s).
- CI: windows-build and arm-build also run on `ci-*` branches, so a release is built everywhere before its tag.

Known limits of the language profiles: byte-fallback tokens that continue an earlier token are not judged; Chinese-only
words written with kanji shared with Japanese (e.g. 啤酒) are not stopped; `lang` cannot yet be set in the config
file's `sampling` block or the Chat settings.

## v1.3.159 - 2026-11-16

Fixes the two builds v1.3.158 broke (the engine's outputs are unchanged):

- Windows (MSVC): the own AVX2 dot products used `_cvtsh_ss` / `_cvtss_sh`, which MSVC does not have; they now use the
  vector F16C intrinsics (same instructions, same bits).
- aarch64 CI: own_dot_test compared the own dot products with ggml-cpu bit for bit, but ggml-cpu's NEON code sums in
  another order. Off x86 the test now checks values (same activations into both, within 2e-4 of sum |w x|); on x86
  it stays bit for bit. aarch64 keeps ggml-cpu's NEON dots as the default (`STRATA_CPU_GGML`).

## v1.3.158 - 2026-11-16 (beta)

Beta: the first step of building and running Abyss without llama.cpp. Abyss is a fork of Project Maya (from Strata)
and has so far taken parts of llama.cpp/ggml at build time: ggml's CPU dot products for the CPU experts, ggml.h's
type table, gguf-py in the pack tools, ggml-cuda's MMQ kernels for the GPU prompt path and mtmd for pictures. This
release replaces the first three with Abyss's own code, keeping compatibility: the same GGUF files load and the
outputs are bit-identical. It is a beta because the new build is checked on Linux x86-64 + CUDA only; Windows,
aarch64 (DGX Spark) and HIP keep the old build by default until someone has tried it (reports welcome).

- Own GGUF type table (`include/strata/qtypes.hpp`, ids equal to the GGUF ids) in place of ggml.h in the engine.
- Own CPU expert dot products for all 22 GGUF types the engine reads (AVX-512, AVX2 and a portable build): bit for bit
  the same as ggml-cpu's (own_dot_test, 33,000 cases), CPU expert speed -8% .. +4% (one thread, per expert).
  `STRATA_CPU_GGML=1`: ggml-cpu's again (builds with ggml). On aarch64 ggml-cpu's NEON dots stay the default where
  linked (`STRATA_CPU_GGML=0`: the own ones).
- Own GGUF reader/writer for the tools (`tools/gguf_io.py`): iq_pack, nextn_pack, mtp_pack, mtp_rt, requant_dense,
  dense_overlay and exl3_pack --check no longer need gguf-py; pack outputs are byte-identical (SHA-256 on GLM Maya-S-v2,
  V4.1 JA256, Ornith-35B/122B, Qwen3.5-9B). Requantizing (requant_dense, dense_overlay, nextn_pack with a type change)
  still uses libggml's quantizer.
- Setup fetches llama.cpp's source only for what still needs it - the GPU prompt path's MMQ kernels and pictures - and
  says why. Linux x86-64 CUDA builds use `-DSTRATA_GGML=OFF` (no ggml libraries linked). `STRATA_GGML_BUILD=off` /
  `on` chooses at build time elsewhere (beta on Windows, aarch64, HIP).
- CI: Python jobs run without gguf-py; a gguf-oracle job keeps the byte check; a cpu-no-llamacpp job builds and tests
  with nothing fetched.
- Outputs: deterministic md5 the same on all six regression configs (Ornith-35B, Ornith-122B, Qwen3.8 UD, GLM-5.3, V4,
  V4.1 JA). Next: Abyss's own MMQ replacement (GPU prompt path, CUDA then HIP), then pictures.

## v1.3.157 - 2026-11-16

- Qwen3.8-27B with QSA (Qwen Sparse Attention; e.g. higa2515/Qwen3.8-27B-QSA-GGUF, indexers on the 16 full-attention
  layers): a GGUF with indexer tensors is detected at load and runs QSA in the prompt, in decode and in the MTP verify
  windows - past 2,051 cells each attention layer reads only the indexer's top 512 blocks of 4 cells plus its own
  block (all KV is kept). Layer, head and block counts come from the GGUF, so other qwen35 models with indexers run on
  the same code. RTX 5090, iGPU off, MTP on, Qwen3.8-27B-QSA UD-Q4_K_M, median of 3 (dense -> QSA, same file): decode
  32K 103.2 -> 146.9 tok/s (+42%), 64K 83.4 -> 141.3 (+69%), 128K 50.9 -> 129.5 (2.5x); prompt 4K -11%, 32K -8%,
  64K +2%, 128K +15%. Quality against dense on the same weights (1,023 teacher-forced tokens): KL 8K 0.003, 32K 0.034,
  64K 0.069, 124K 0.114 (nll +0.6% / +2% / +5% / +5%); a 3-secret needle and a code question at 60K and 125K are
  right with both. The verify windows give the same tokens as one at a time. `STRATA_Q35_QSA=0`: dense (the old
  outputs exactly). QSA is off with `--kv` quantized caches, on HIP and for requests with pictures.
- Files without indexers are unchanged (deterministic outputs the same on all six regression configs and Qwen3.8-27B).

## v1.3.156 - 2026-11-16

- Long-loop guard while thinking: a block of 33-1,024 tokens written three times in a row, token for token (at least
  256 repeated tokens), closes the reasoning the way the thinking budget does and the answer follows. Until now the
  guard only caught blocks up to 32 tokens: DeepSeek V4.1 at temperature 0, reviewing a 30K conversation's code,
  repeated a 143-token list for ~18K tokens - 21,811 tokens / 216 s -> 6,937 tokens / 109 s with an on-topic answer.
  The answer itself is not watched. `STRATA_GLM_LOOP_LONG=0`: the old guard.
- Fix: Qwen3.8 / Ornith / Laguna on the GLM engine path used GLM-5.3's token ids in places - the loop guard's
  tool-argument tags (on Qwen a Cyrillic and a Hangul piece: writing the first could force the second and the turn
  did not end), the default end tokens, the forced turn end and `--stop-eos`. Each family now uses its own (the
  server sends the template's tags; the CLI reads the end tokens from the GGUF).
- Server: an answer the engine itself stopped is HTTP 422 `engine_error` with the text written so far
  (`partial_text` / `partial_reasoning`; OpenAI and Anthropic shapes, and an `engine_error` event when streaming),
  instead of 503, which SDKs retry automatically - running a long answer again. An engine ERR is 422 too (was 400).
  503 stays for an engine that is not running or loading.
- Server (Qwen3.8-Flash-Next verify path): a stop during a verify window drops that window instead of committing it.
- Deterministic outputs unchanged on all six regression configs.

## v1.3.155 - 2026-11-16

- Conversation slots on Qwen3.8 / Ornith / Qwen3.8-27B: a request that does not continue the engine's conversation
  first sets it aside (host RAM first, then a file) and then takes back the slot it does continue (the longest one
  whose tokens are an exact prefix of the prompt). Claude Code's main thread and its subagents, or several chats,
  taking turns no longer read each other's prompts again. RTX 5090, Qwen3.8 UD-IQ3_XXS, iGPU off, a main thread and a
  20K subagent taking turns, each switch back (prompt): main 30K 11.1 s -> 0.18-0.21 s, main 115K 33.8 s -> 0.21-0.31
  s (+0.1-0.3 s at 36K, +0.4-0.9 s at 115K to set aside and take back); Ornith-1.5-35B-A3B 30K 3.56 -> 0.06 s. A slot
  holds the delta-net states and every attention cache's rows (Qwen3.8 1.05 GB at 36K tokens) and gives the same
  state as the conversation's own snapshot: the same tokens follow. Up to 8 slots; RAM `STRATA_GLM_SLOT_RAM_GB`
  (auto: a quarter of the free memory, at most 8 GB, never leaving under 8 GB free), files as GLM-5.3's (16 GB in
  `<pack>/slots`). A conversation belongs to the API key it came with. `STRATA_GLM_SLOTS=0`: one conversation, as
  before. Not yet for DeepSeek V4 / V4.1, Laguna, or a model split across GPUs.
- GLM-5.3's slots now run on the same store; behavior, messages and files are unchanged (same answers and reuse as
  v1.3.154). Deterministic outputs unchanged on all six regression configs.

## v1.3.154 - 2026-11-16

- Server, for coding agents: the room left for the answer when the thinking runs long (a quarter of max tokens, at
  least 1024, at most half) now applies also with the run config's `thinking_budget` 0 (`STRATA_ANSWER_ROOM=0`: off).
  An end-of-turn token written inside the thinking or an open tool call is kept as text and the answer goes on (up to
  `STRATA_SOFT_END`, 16 a request; 0 = off). The usage says who closed the thinking: `reasoning_tokens` and
  `reasoning_closed_by` (model, budget, answer_room, end_guard, loop_guard, tool_call, wrap, unclosed) in
  `completion_tokens_details` (OpenAI) / `output_tokens_details` (Anthropic).
- Server: `tool_choice: "none"` answers in prose - a call the model writes anyway is neither a call nor markup, and in
  a conversation that already holds tool calls a short closing note asks for prose (`STRATA_TOOL_NONE_NOTE=0`: no note).
- Server, Claude Code: system blocks in mid-conversation, unknown block types and server tools no longer fail with
  400; tools with `defer_loading` stay out of the prompt and a `tool_reference` result carries the loaded tool, so
  ToolSearch no longer changes the system prompt (and conversation reuse holds); thinking blocks carry a
  `signature` that brings the reasoning back exactly; `cache_control` is accepted; `POST /v1/messages/count_tokens`.
  Anthropic API: a `max_tokens` beyond the context runs with the room left (`fit_max_tokens: false`: 400 as before;
  OpenAI unchanged). Real Claude Code sessions with Qwen3.8: every follow-up reused the previous prompt, follow-up
  prompts 0.15-0.36 s.
- Fix: through the server, Qwen3.8 / Ornith answers could stop mid-text - the engine stopped on GLM's end-token ids,
  which are ordinary pieces in their vocabulary. The server now sends the model's own end tokens.
- Ordinary requests get the same prompt tokens as v1.3.153 (Qwen3.8, GLM-5.3, V4, V4.1, Laguna) and the same
  answers; deterministic outputs unchanged on all six regression configs.

## v1.3.153 - 2026-11-16

- Long prompts on Laguna-S-2.1 and the qwen35 family (Ornith-1.5-35B / 122B, Qwen3.8-27B, Qwen3.5-122B): the prompt's
  attention runs on one tensor-core kernel (CUDA sm_80+, FP16 cache): mma.sync with key tiles double-buffered by
  cp.async, one pass with the online softmax in registers, rows grouped per KV head, causal and sliding window (a
  window layer's ring cache read in place), head_dim 128 and 256. Until now Laguna used the token path's CUDA-core
  kernel (93% of a 60K prompt), Ornith-35B fell to the FP32 kernel, and the WMMA kernel of the others read the keys
  twice. RTX 5090 + 123 GB, iGPU off, real source code, median, prompt 60K / 125K (tok/s): Laguna-S-2.1 UD-IQ4_XS
  531 / 259 -> 4,108 / 3,403 (first token at 125K 483 -> 37 s), Ornith-1.5-35B-A3B Q4_K_M 1,908 / 911 -> 8,280 /
  6,043, Qwen3.8-27B UD-Q4_K_XL 1,893 / 1,262 -> 2,667 / 2,131, Ornith-1.5-122B 24G64G 2,198 / 1,492 -> 2,926 /
  2,356. Decode the same, 4K prompts not slower. Another order of sums: KL against llama.cpp after a 32K context
  (Laguna) 0.0246 -> 0.0248 (8K 0.0148 -> 0.0144); against the token path Ornith-35B 0.0105 -> 0.0088, Qwen3.8-27B
  0.0039 -> 0.0030, Ornith-122B 0.0040 -> 0.0044. Deterministic outputs of these models change; the other models
  are unchanged. `STRATA_PROMPT_FA_OLD=1`: the old kernels (the old outputs exactly). HIP, GPUs below sm_80 and a
  q4_0 / q8_0 KV cache keep the old kernels.
- Server: with tools declared, a tool call to a name the request did not declare is returned as text, and a
  `<tool_call>` in the thinking ends it only when it calls a declared tool. Qwen3.8, quoting source code in its
  thinking, wrote a real `<tool_call>` token, and since v1.3.150 that came back as a call to a tool named `\n`
  (finish `tool_calls`) instead of the answer. Requests without tools are unchanged.

## v1.3.152 - 2026-11-15

- Server: special-token text inside a message stays text. The prompt was encoded with the special tokens parsed, so
  a `<|im_end|>`, `<tool_call>` or `</think>` in pasted source code or a tool result became the real token: the turn
  ended mid-message (Qwen3.8 answered with the rest of the question; GLM wrote to the token limit). Now the special
  tokens' text in user, system and tool contents, reasoning, tool-call arguments and tool definitions is encoded as
  plain text, while the markers the chat template writes stay special. In past assistant turns the model's own tags
  (`<think>`, `<tool_call>`, DSML, ...) stay special, as the model wrote them. A conversation without such text gets
  the same tokens as before (checked on the eight model templates), and conversation reuse is unchanged.
  `/api/tokens` counts the same way. `STRATA_RAW_SPECIALS=1`: the old encoding exactly.
- Server: a chat template that refuses a request (DeepSeek V4.1's official template refuses a `<｜deepseek_image｜>`
  typed in a message) is now an HTTP 400 with the template's message, and any other error is a 500 with its reason;
  until now the connection was closed with no answer.

## v1.3.151 - 2026-11-15

- DeepSeek V4.1 1017 long prompts: the Engram rows of a prompt chunk are read ahead from the SSD into a per-chunk row
  store by 64 threads, as soon as the chunk's row numbers are hashed, in the order the layers use them; a layer only
  waits for its block's rows. Until now the host read the rows of each 256-token block synchronously and the GPU
  waited 11.3 ms a block (28% of a 128K prompt). The same rows, so the same outputs. +0.45 GB RAM during a prompt
  (two chunks of raw rows), freed when generation starts. `STRATA_DS41_ENGRAM_STORE=0`: the old read-ahead,
  `STRATA_DS41_ENGRAM_STORE_THREADS=<n>`: the thread count (64).
- DeepSeek V4 0731 / V4.1 prompt attention (CUDA sm_80+ with 90 KB of shared memory a block): a new kernel with 32
  heads a block, the key tiles gathered once by cp.async into two stages that overlap the previous tile's math, and
  the softmax in registers. The same sums in the same order, so bit-identical outputs (2,048 tokens x 640 keys 3.38
  -> 2.27 ms). `STRATA_DS4_PATTN=1`: the old 16-head kernel. HIP is unchanged.
- RTX 5090 + 123 GB, iGPU off, 512 tokens, median vs v1.3.150 (tok/s), prompt: V4.1 Compact JA256 32K 1,508 -> 2,590
  (+71.8%), 64K 2,296 -> 3,535 (+53.9%), 128K 3,304 -> 4,265 (+29.1%); V4 0731 UD-Q2_K_XL 128K 2,680 -> 2,798
  (+4.4%). Decode within 1%. Deterministic md5 the same on V4.1 and V4 at 128K and on the six-model regression set.

## v1.3.150 - 2026-11-15

- Qwen3.8 / Ornith tool calls: a `<tool_call>` that the model starts inside its thinking, without closing it with
  `</think>`, is now a call (until now it stayed in the reasoning and no tool ran). This follows the
  `response_template` Qwen added to Qwen3.8-27B and Qwen3.8-Flash-Next on 2026-11-07 (the reasoning ends at
  `</think>` or at a `<tool_call>`). A `<tool_call>` inside a code fence or inline code of the thinking stays text.
  On for the models whose chat template writes Qwen's call form (`<tool_call>` + `<function=`); GLM, DeepSeek V4 /
  V4.1 and Laguna are unchanged. The same 2026-11-07 change wrapped the templates' assistant turns in `{% generation
  %}` tags: they render the same text, and Abyss already reads them, so the GGUFs' templates need no update.

## v1.3.149 - 2026-11-15

- DeepSeek V4.1 1017: the 32-head lightning indexer runs on tensor cores (CUDA sm_80+: mma.sync in decode, the
  verify window and the prompt; HIP gfx11 / gfx12: WMMA in decode, the prompt was WMMA already), on the same kernels
  as V4's 64 heads. RTX 5090 + 123 GB, iGPU off, V4.1 Compact JA256, 512 tokens, median vs v1.3.148 (tok/s): prompt
  32K 1,488 -> 1,549 (+4.1%), 64K 2,127 -> 2,425 (+14.0%), 128K 2,564 -> 3,252 (+26.8%); decode 32K 63.62 -> 64.88
  (+2.0%), 64K 63.76 -> 65.80 (+3.2%), 128K 61.25 -> 62.31 (+1.7%). The change is the order of sums only: KL
  against the token path 0.00867 vs 0.00962 (two runs of one setting differ by 0.0084-0.0097); deterministic V4.1
  outputs change (`STRATA_DS4_IDX=1`: the FP32 kernels, the old outputs exactly). V4 0731 and the other models: the
  same outputs and speed.

## v1.3.148 - 2026-11-15

- DeepSeek V4 0731 / V4.1 1017 long contexts: the DSA indexer's top-k select runs over several GPU blocks (the same
  three radix passes, the counts summed across blocks) once a context has 12,288 rows or more (or the top is over
  1,024), in decode, in the verify window, in V4.1's per-row prompt path and in V4.1's candidate block. The same rows
  win in the same order (score down, ties to the lower index), so the same tokens (deterministic md5 unchanged at 32K
  and 128K). RTX 5090 + 123 GB, iGPU off, 512 tokens after the prompt, median vs v1.3.147 (tok/s): V4.1 Compact
  JA256 64K 63.26 -> 64.42 (+1.8%), 128K 60.53 -> 61.79 (+2.1%), 32K the same; V4 0731 UD-Q2_K_XL 64K +0.6%, 128K
  within noise (the select 0.49 -> 0.32 ms a token). Prompt speed the same. `STRATA_DSA_TOPK_MB=0`: the one-block
  select, `=<n>`: from n rows.

## v1.3.147 - 2026-11-15

- DeepSeek V4 0731 / V4.1 1017: the first tokens after a prompt are faster. In the prompt's last chunk each MoE
  layer moves up to 16 experts that the chunk's last 128 rows routed most into the VRAM slots of residents those rows
  routed least, copied inside the GPU from where the prompt staged them (the residents go down to the RAM tier). RTX
  5090 + 123 GB, iGPU off, median of 3 vs v1.3.146, first 64 tokens / 512 tokens (tok/s):
  V4 0731 UD-Q2_K_XL 4K 54.0 -> 62.2 (+15%) / +3.9%, 16K 58.0 -> 68.2 (+18%) / +6.9%;
  V4.1 Compact JA256 4K 42.7 -> 50.4 (+18%) / +3.5%, 16K 42.1 -> 56.0 (+33%) / +10%;
  a 16 GB card: +4-9% / about the same. The copies down share the link with the prompt, so the prompt is ~1-1.6%
  slower on a 32 GB card (V4 4K: +0.08 s to the first token), but the first 64 tokens still end sooner. Weights move
  only: the same tokens (deterministic md5 unchanged). `STRATA_GLM_SEED_TAIL=0` turns it off, `=<n>` sets the swaps
  a layer (any model). Off for GLM-5.3-Flash (its 16K prompts' 512 tokens -8%) and the other models.

## v1.3.146 - 2026-11-14

- DeepSeek V4.1 1017 decode: the verify window runs pipelined as V4's (the columns in two groups on two streams, one
  group's attention while the other waits on the CPU lane; until now V4.1's window was batched only), and the wider
  n-gram windows of v1.3.145 (`STRATA_DS4_SPEC_ADAPT`, `STRATA_DS4_SPEC_GATE_FRESH`) are on for V4.1 too. RTX 5090
  + 123 GB, iGPU off, V4.1 Compact JA256, 512 greedy tokens, median of 3 vs v1.3.145: editing a Python file 55.5 ->
  71.5 tok/s (+28.8%), a swe-bench-like fix 64.4 -> 77.1 (+19.8%), English prose 61.6 -> 62.2 (+1.0%), Japanese
  prose 66.8 -> 66.3 (-0.7%). Same tokens as before under `STRATA_DETERMINISTIC=1`. `STRATA_DS4_SPEC_ADAPT=0`: one
  draft a window, `STRATA_DS4_SPEC_PIPE=0`: the batched window.
- Prompts on a 16 GB card: a prompt up to 32K tokens is read in one chunk (`STRATA_GLM_PREFILL_SMALL_BELOW`, 4096 ->
  32768) when 90% or more of the expert bytes fit in VRAM + the RAM tier; below that the old chunks stay (a disk-bound
  box would push other experts to the SSD and decode slower). RTX 5090 limited to 16 GB, 16K prompt: V4 0731
  UD-Q2_K_XL 1021 -> 1635 tok/s (+60%), first token 15.7 -> 9.8 s, decode the same. The change is only the order of
  sums (KL against the token path 0.00810 vs 0.00786, two runs of one setting differ by 0.0070); deterministic
  outputs change where the prompt now goes in one chunk. GLM-5.3-Flash 16 GB with a 60 GB RAM tier keeps the old
  chunks (with `STRATA_GLM_PREFILL_SMALL_BELOW=32768`: prompt 592 -> 1265 tok/s, decode up to 15% slower on a slow
  link). `=4096` brings back the old chunks everywhere. New debug env `STRATA_GLM_TOKEN_MS=1`: each token's time
  since the request began.
- Qwen3.8-27B: every unsloth file loads and runs (Q4_0 / Q4_1, F32 / BF16 weights, the UD-IQ / UD-Q2_K..Q8_K_XL
  mixes, BF16), and `setup --quant <name>` picks any of them (default UD-Q4_K_XL). RTX 5090, decode / prompt tok/s
  all in VRAM: UD-IQ2_XXS 114 / 2803, UD-IQ3_XXS 141 / 2865, UD-Q4_K_XL 133 / 2973, UD-Q6_K 110 / 2646, Q8_0 108 /
  3139. The CPU lane has AVX2 rows for Q4_0 / Q4_1 (a Q4_0 file at 12 GB: 3.1 -> 39.7 tok/s); BF16 FFN rows on the
  CPU lane are still scalar (slow).
- Qwen3.8-27B files without the NextN block (UD-IQ1_S, UD-IQ1_M, UD-IQ2_XXS, UD-IQ2_XS, UD-IQ2_S) take the one in
  `MTP/mtp-Qwen3.8-27B-Q4_0.gguf` beside them (setup downloads it; `STRATA_GLM_MTP_GGUF=<file>` names one): UD-Q4_K_XL
  with it 133.0 tok/s, 82.0% kept, against its own block 133.4, 83.1%. The fetch checks the byte range, the size and
  each tensor's sha256.
- Qwen3.8-27B images: the mmproj-F16 file encodes pictures (strata-vision, built by setup), the engine places their
  rows on the picture grid with interleaved M-RoPE, and the server takes Qwen's markers, OpenAI `image_url` and
  Anthropic `image` blocks. 0.3-0.6 s a picture; synthetic shapes / text / charts read as with llama.cpp's mtmd.
  Text-only requests give the same tokens as before.
- Fix (Qwen3.8-27B): with the MTP / NextN drafts the answer could differ from the one without drafts, also under
  `STRATA_DETERMINISTIC=1` (already in v1.3.145). The window's GEMVs now give each column the token path's sums
  (`STRATA_Q35_VERIFY_EXACT`, on), and the window's attention runs per column as the token path (27B has 6 query heads
  a KV head, and the two kernels added the keys in another order). Speed the same or a little higher.
- Fix (MoE prompts, all models): the row-id tables of the MMQ expert kernels get padding for the tiles' over-read
  (`mmq::ids_pad`); no run here read past a table's end, so this is a guard. The IQ1_S / IQ2_S / IQ3_S / IQ2_XXS /
  IQ3_XXS / Q4_K / Q5_K tile loaders and 42 places in Abyss's own kernels read packed bytes by shift and mask instead
  of a `uint8_t*` to a local int. Same outputs, same speed.
- Fix (`--serve` with the `--pack` engine, Qwen3.8 + MTP drafter): a verify window that crossed EOS or `--max-new`
  kept all its accepted rows in the conversation, so the next request could not continue from it and re-read the
  conversation from the last turn boundary. Only the rows that were sent stay now.

## v1.3.145 - 2026-11-14

- DeepSeek V4 0731 decode: up to 5 n-gram drafts a verify window instead of one (`STRATA_DS4_SPEC_ADAPT`, now on for
  V4): each position of a repeat is used while it keeps being right, and the width comes from what each width costs
  on the machine and how many tokens it keeps (`STRATA_DS4_SPEC_COST`, now on there). A window of 4-6 columns costs
  little more than one of 2 (the CPU lane's RAM-tier experts take most of a step and the columns share them). RTX
  5090 + 123 GB, iGPU off, 4K-class prompt + 512 greedy tokens, median of 3 vs v1.3.144: editing a Python file
  73.3 -> 88.6 tok/s (+20.9%), a swe-bench-like fix 82.2 -> 92.0 (+11.9%), English prose 71.1 -> 71.4 (+0.5%),
  Japanese prose 76.0 -> 74.7 (-1.7%). `STRATA_DS4_SPEC_ADAPT=0` brings back one draft a window and the gate.
- V4.1 JA256 keeps one draft a window and v1.3.144's gate (edit / swe-bench / prose +2.1 / -0.3 / -0.5 / -1.0%, at
  par). Not on by default: V4.1 with the wider windows (swe-bench +1.9%, edit -0.3%, prose -0.6 / -1.0%) and
  GLM-5.3-Flash's verify window with the n-gram drafts on a discrete card (new `STRATA_GLM_WINDOW=2`, the NextN block
  not loaded: edit +9.3%, swe-bench -2.8%, prose -0.3 / -1.9%) - opt-in for code-editing work.
- A window has to beat the single token by 10% (`STRATA_DS4_SPEC_COST_MARGIN`; V4 0731 2%): its columns route experts
  the single token would not, so the steps after it find fewer in VRAM (GLM-5.3-Flash on swe-bench text: VRAM hits
  56.7 -> 45.6%).
- With the wider windows (V4 0731): the n-gram gate and the cost table leave out an answer's first 16 steps (right after a
  prompt a token runs slower while the pool takes back the experts the prompt borrowed, which made windows look cheap:
  V4.1 JA256 on an edit task 57.9 -> 55.7 tok/s with every window running), and re-time the single token every 32nd
  step of a run of windows. `STRATA_DS4_SPEC_GATE_FRESH=0`: as before.
- DSpark drafter (V4 0731): loaded on its own when the file is beside the models (where `--dspark` puts it) and the
  expert pool still holds every expert after its 6.48 GB (a ~48 GB+ card). Not on a 32 GB card + RAM tier: there it
  is slower than the n-gram windows (RTX 5090: edit 75.9, swe-bench 78.3 tok/s against 88.6 / 92.0).
  `STRATA_DS4_DSPARK=0` keeps it off, `=<file>` loads it as before. With the drafter the RAM tier no longer shrinks by
  its size (the general RAM limits keep the box safe; `STRATA_DS4_DSPARK_TIER_CAP=1`: the old cap).
- Fix (V4 0731): verify windows of 3 or more columns - DSpark's, and the n-gram's with `STRATA_DS4_SPEC` > 1 - could
  give other greedy tokens than the token-by-token decode, also under `STRATA_DETERMINISTIC=1` (at token 16 on a 4K
  prompt). The window's dense GEMVs now give each column the token path's sums (`STRATA_DS4_VERIFY_EXACT`, as
  Qwen3.8's), a pipelined window's columns each get their own expert scratch set (two columns of a group shared one
  while the column-batched expert launches read them), and the compressor rings have 8 spare rows so a rejected
  column's row cannot land on one a later block end reads. With the drafter the answers now equal
  `STRATA_DS4_DSPARK=0`'s.
- When the verify window's buffers do not fit the VRAM left, the decode goes a token at a time (said once) instead
  of the request failing at its first window.
- GLM-5.3-Flash / V4 0731 / V4.1 prompts: in layers where the CPU computes experts, the activations go down to the
  CPU already quantized to Q8_K on the GPU (the CPU quantizer's arithmetic, byte-equal), 28.5% of the bytes; the CPU
  copies instead of quantizing. Prompt tok/s vs v1.3.144: GLM-5.3-Flash +0.4..+1.8%, V4 0731 +1.8..+3.5%, V4.1
  JA256 +1.7..+5% (4K/16K, 32/16 GB); decode unchanged. `STRATA_GLM_PREFILL_XQ8K=0` sends floats as before.
- Outputs: identical to v1.3.144 with drafts off and on (md5 under `STRATA_DETERMINISTIC=1`).

## v1.3.144 - 2026-11-13

- GLM-5.3-Flash / V4 / V4.1 / Laguna-S-2.1 decode: the CPU lane's serial steps (activation quantization, each
  expert's h quantization, the weighted sum) now run in pieces on the pool. Same bytes, same outputs. Decode, 4K +
  512, median of 3 vs v1.3.142 (RTX 5090, Gen4 x4, iGPU off): 16 cores GLM-5.3-Flash 52.96 -> 53.99 (+1.9%), V4 69.93
  -> 71.02 (+1.6%), V4.1 JA256 60.93 -> 62.40 (+2.4%), Laguna 16 GB 47.42 -> 48.19 (+1.6%); 8 cores GLM-5.3-Flash
  +0.7%, V4 +2.3%, V4.1 JA256 +3.2%. `STRATA_GLM_CPU_XQ_PAR` / `STRATA_GLM_CPU_HQ_PIECES` / `STRATA_GLM_CPU_BAND_SUM`
  `=0` bring back each old step.
- CPU lane split: on 8 cores the start-up timing of one CPU expert sat on the border between two splits and picked
  either from one start to the next (both the same speed). When the CPU is fast enough that the lean start would send
  every RAM-tier expert to it anyway, a plan within 5% of the best now goes to the CPU side: the same split every
  start.
- GLM / V4 / V4.1 prompt: in layers with CPU-lane experts, SSD-bound expert groups go to the GPU as their reads land
  (the CPU starts its experts at once; 16 GB 4K: CPU start wait 371 -> 115 ms), and once a layer's staged copies end
  the next MoE layer's prestage copies go out while the CPU computes. V4.1: the next prompt chunk's Engram rows are
  read ahead (JA256 4K: second chunk's layer 1 425 -> 74 ms). Prompt tok/s vs v1.3.142: GLM-5.3-Flash +0.4-2.5%, V4.1
  JA256 4K +0.7-5.2%, V4 unchanged. Only copy and read timing changes. `STRATA_GLM_PREFILL_DISK_DEFER=0`,
  `STRATA_GLM_PRESTAGE_EARLY=0`, `STRATA_DS41_ENGRAM_AHEAD=0` bring back the old order.
- Outputs: identical to v1.3.143 (md5 under `STRATA_DETERMINISTIC=1`).

## v1.3.143 - 2026-11-13

- Fix (GLM-5.3-Flash, V4, V4.1, Qwen3.8, Ornith and the other fast-path models): when a VRAM -> RAM demotion copy was
  still crossing the link a token later, the RAM table could be left pointing at a slot that had been freed and
  reused for another expert's demotion; a route could then fetch the first expert from that slot while the other
  expert's bytes were landing, so one expert of one layer was computed with wrong weights for that token. No crash,
  but slightly different (worse) answers. Only slow copies hit it: PCIe Gen3 x4 or slower, x1 risers, USB4 /
  Thunderbolt eGPUs, or a busy copy queue (small VRAM with many swaps). On an emulated half-speed link GLM-5.3-Flash's
  `STRATA_DETERMINISTIC=1` answer changed from run to run; it is now the same every run. A late copy is now freed
  without going live, and the clean-up re-points the table before freeing a duplicate. `STRATA_GLM_TIER_DIAG` counts
  the stale copies freed.
- `STRATA_GLM_DRAIN_WAIT=1` waits at each token boundary for the demotion copies still crossing; the deterministic
  mode sets it, so its tiers (VRAM hits) no longer depend on the link speed.
- Outputs on a Gen4 x4 link: unchanged (md5 under `STRATA_DETERMINISTIC=1` identical to v1.3.142).

## v1.3.142 - 2026-11-13

- Qwen3.8-27B on an 8 GB GPU (8K context): when even every FFN row in RAM leaves too little VRAM for the prompt path,
  the head (`output.weight`, 1 GB) keeps only its first rows in VRAM and the CPU computes the rest while the GPU
  computes its own (token, drafts, verify window). `setup --model qwen38-27b` now writes 8K for an 8-11 GB GPU
  (and warns under 9 GB to keep other programs off it). RTX 5090 capped at 8 GB, 4K prompt + 512 tokens, median of 3:
  decode 15.5 tok/s with the NextN drafter, 8.4 without (llama.cpp 8.0), prompt 642 tok/s (llama.cpp 309; 1,121 with -ub 4096, which costs it decode: 7.2), peak
  7,980 MiB. KL against llama.cpp with the head split 0.0025 / 0.0020 / 0.0034 (token / prompt / verify), as with it
  all in VRAM.
- Qwen3.8-27B uses ~350 MB less VRAM: a pack without experts loads the engine's GPU kernels lazily (every other pack
  still loads them all at the start). 12 GB, no drafter: decode 13.6 -> 14.1 tok/s (llama.cpp 13.9); with the drafter
  26.9 -> 28.4.
- Qwen3.8-27B prompts (default change): the 16 attention layers' prompt attention runs on tensor cores for each KV
  head's group of 6 query heads (FP16 operands, F32 sums), and the delta-net scan loads the next row while it computes
  this one (bit-exact). 4K prompt, whole file in VRAM: 2,568 -> 3,100 tok/s (llama.cpp -ub 4096: 3,585); 16 GB 1,710
  -> 2,143 (2,395); 12 GB 1,440 -> 1,525 (1,525). KL against llama.cpp on the prompt path 0.00196 (the F32 kernel
  0.00193); outputs are not bit-identical to v1.3.141's on the prompt path. `STRATA_Q35_PATTN=1` brings back the F32
  kernel (v1.3.141's results exactly). The MoE qwen35 models (Ornith, Qwen3.8-Flash-Next) keep their kernels
  (`STRATA_Q35_PATTN=2` opts them in).
- Qwen3.8-27B with the FFN partly in RAM: after a prompt only the loaned layers whose buffers the prompt reached are
  uploaded again (a 361-token prompt at 16 GB: 5 of 6 layers).
- Every other model's outputs unchanged (md5 under `STRATA_DETERMINISTIC=1` identical to v1.3.141 on Ornith-35B,
  Qwen3.8-Flash-Next, GLM-5.3-Flash, V4 0731, V4.1 JA256, Ornith-122B).
- GLM-5.3-Flash / V4 / V4.1: the CPU lane leaves two cores free during decode, only on CPUs with 16+ cores
  (`STRATA_GLM_CPU_LANE_SPARE=<n>` overrides; at 12 cores sparing was 2.5-3.5% slower, so it is off there). RTX 5090
  (32 GB), 4K + 512, median of 3, 16 cores, against v1.3.141: GLM-5.3-Flash 51.2 -> 52.4 tok/s, V4 0731 68.1 -> 70.3,
  V4.1 JA256 58.1 -> 59.8.
- 8-core CPUs: when the start-up plan picks the lean split, the background moves (refill, swaps) now run while the lean
  waits; before, the VRAM cache hit stayed at 48-56%. GLM-5.3-Flash 27.1-31.4 -> 32.5-36.6 tok/s (+17-20%, hit 56 ->
  67%), V4.1 39.0 -> 45.8 (+17%, hit 72 -> 80%).
- CPU lane: an expert's gate/up and down rows go out as one batch, and its down rows wait only for its own h
  (`STRATA_GLM_CPU_ONE_BATCH=0` = the old two batches). GLM-5.3-Flash +2.9% (52.27 -> 53.80 tok/s), V4 0731 +0.4%, V4.1
  JA256 +4.4% (58.59 -> 61.15), GLM-5.3-Flash on 8 cores +5.5% (39.3 -> 41.4), Laguna 16 GB +10.6% (43.38 -> 47.97).
- Background copies shrink with the link speed measured at calibration when it is below 85% of Gen4 x4
  (`STRATA_GLM_BG_LINK_GBS=<GB/s>` sets the reference, 0 = off). On an emulated half-speed link: GLM-5.3-Flash 43.98 ->
  48.31 tok/s (+9.8%), V4.1 47.99 -> 53.77 (+12%). No change on Gen4 x4 and faster. Outputs of all of these
  bit-identical to v1.3.141 under `STRATA_DETERMINISTIC=1`.
- `glm_cpu_bench`: `GLM_BENCH_WARM` modes (a tool only).
- Laguna-S-2.1: the verify window (n-gram drafts) is on by default, its attention runs over the window's columns and
  layer 0's dense FFN is handled; the V loads of a step are issued before their sums; the decode attention is one block
  per (row, head, split); a token's RoPE (cos, sin) is computed once per layer kind. RTX 5090 capped at 16 / 24 / 32 GB,
  4,058-token prompt + 512, RAM tier 50 GB, median of 3: decode 36.9 -> 42.5 / 42.4 -> 50.9 / 47.5 -> 60.6 tok/s
  (llama.cpp 32.0 / 38.1 / 43.2), prompts 846 -> 859 / 976 -> 1,005 / 1,139 -> 1,174. (These are before the one-batch
  lane change above.) The drafts help on edit tasks (+5-14% on a 400-token code rewrite at 24 GB) and little on plain
  prose. The verify window costs ~0.4 GB of VRAM (16 GB peak 14.8 -> 15.2 GB). Outputs bit-identical to v1.3.141.

## v1.3.141 - 2026-11-13

- Windows: v1.3.140 did not compile (Laguna's YaRN used `M_PI`, which MSVC's `<cmath>` lacks without
  `_USE_MATH_DEFINES`); pi is spelled out as in the V4 kernels. The same value: outputs unchanged.

## v1.3.140 - 2026-11-13

- Laguna-S-2.1 (poolside, llama.cpp's `laguna`: 118B parameters, ~8B active a token, 48 attention layers with a
  512-token sliding window on three of four, 256 experts / 10 routed plus a shared expert, layer 0 dense) runs on the
  engine: token path, prompt path, RAM tier and CPU lane as for the other qwen35moe models. `setup --model laguna`
  installs [unsloth's UD-IQ4_XS](https://huggingface.co/unsloth/Laguna-S-2.1-GGUF) (58 GB). KL against llama.cpp
  0.0238 (token path) / 0.0192 (prompt path) over 3,071 positions of English, Japanese and code - llama.cpp's own CPU
  backend differs from its CUDA one by 0.0243 on the same tokens, so both sit at the router's near-tie floor. RTX 5090
  capped at 16 / 24 / 32 GB, no iGPU, 4K prompt + 512 tokens: decode 36.3 / 41.4 / 47.4 tok/s against llama.cpp's
  32.0 / 38.1 / 43.2, prompts 842 / 975 / 1,144 tok/s against 318 / 391 / 470. No drafter (the GGUF has no NextN
  block). The server renders transformers' `{% generation %}` tag of the chat template. [docs/laguna](docs/laguna/README.md).
- Qwen3.8-27B on 12 and 16 GB GPUs (v1.3.138 needed 24 GB): the FFN rows that do not fit stay in pinned RAM and the
  CPU computes them while the GPU computes its rows (attention, DeltaNet and their state stay on the GPU; only the
  hidden state crosses PCIe), and between prompts the prompt path's idle buffers hold whole layers' FFN, which are
  given back when a prompt starts. RTX 5090 capped, 4K prompt + 512 tokens, median of 3: 16 GB decode 65-68 tok/s with
  the NextN drafter, 42.2 without (llama.cpp 38.4), prompt 1,710 tok/s; 12 GB 26.9 / 13.6 (llama.cpp 13.9), prompt
  1,440. KL against llama.cpp unchanged (0.0024 token path, 0.0020 prompt path). `setup --model qwen38-27b` now writes
  the context the GPU holds with the FFN partly in RAM, needs 32 GB of RAM for it, and stops under 12 GB of VRAM; 8 GB
  does not fit. `STRATA_Q35D_SPLIT=0` keeps whole layers on the CPU instead of rows (an A/B).
- Prompts (#43): `STRATA_GLM_PREFILL_PROF=1` prints a line of stage timings (a token's GPU stages, the host's waits on
  the disk) after every prompt; `--bench` picks it up in its report. Opt-in `STRATA_GLM_Q35_PROJ_MMQ=1` runs
  qwen35moe's mixer projections through MMQ on the quantized weights instead of hipBLAS / cuBLAS; the outputs differ
  from the default from a few tokens on (another summation order), so it is not the default.
- Every other model's output is unchanged: md5-identical greedy output under `STRATA_DETERMINISTIC=1` on Ornith-122B
  24G64G, Ornith-35B 16 GB, Qwen3.8-Flash-Next, GLM-5.3-Flash and V4 0731; Qwen3.8-27B in VRAM as in v1.3.138.

## v1.3.139 - 2026-11-12

- Windows + AMD (#43): `--bench`, `--check` and the setup screen named the GPU from Windows' display-adapter
  registry, which keeps every card ever installed - an RX 9060 XT 16 GB was reported as a removed RX 6600 XT 8 GB.
  They now ask ROCm's hipInfo (the config's ROCm, as the setup does), and the registry fallback lists the present
  adapters only. Display only: the engine measures its VRAM itself. The RX 9060 XT (gfx1200) is in the device table.
- `START-ABYSS.bat` (and `abyss.py`) without `--config` starts the installed setup-deepseek configs too
  (abyss-*.json); a PC set up only with `setup-deepseek.bat --model ornith` went into Maya's GLM-5.3 setup instead (#43).
- `--bench` compiles a changed engine first, as a start does; after an update it measured the engine compiled before.

## v1.3.138 - 2026-11-12

- Qwen3.8-27B, a dense Qwen3.5 (llama.cpp's `qwen35`: 48 delta-net + 16 attention layers, a dense FFN in every layer,
  a NextN block), runs on the engine: token path, prompt path, NextN drafter and verify window. `setup --model
  qwen38-27b` installs [unsloth's UD-Q4_K_XL](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) (17.7 GB). This first
  version keeps the whole file in one GPU's VRAM: a GPU with 24 GB or more. The setup stops on a smaller one before
  downloading, and writes the context the GPU holds (24 GB: 32K, 32 GB: 128K; the engine takes 20.7 GB at 32K, 22.8 GB
  at 64K, ~27.7 GB at 128K).
  Same token ids as llama.cpp; KL against llama.cpp 0.0025 (token path) / 0.0019 (prompt path) over 3,071 positions of
  English, Japanese and code. RTX 5090, 4K prompt + 512 tokens, median of 3: decode 131.6 tok/s with the NextN
  drafter, 72.7 without; llama.cpp 72.1. Prompts 2,538 tok/s (llama.cpp 3,463). The dense FFN of prompts goes
  through MMQ on the quantized weights (`STRATA_Q35D_MMQ`, `0`: FP16 + cuBLAS).
- Shared kernels widened for it: the RMS-norm / NextN-input kernels took 4,096 values a row at most (Qwen3.8-27B has
  5,120) and now pick a wider variant above that; the decode / verify / prompt attention kernels take any query-head
  group up to 8 (the 27B has 6). Every other model takes the same kernels as before: md5-identical greedy output under
  `STRATA_DETERMINISTIC=1` on Ornith-122B 24G64G, Ornith-35B (8 / 16 GB), Qwen3.8-Flash-Next, GLM-5.3-Flash, V4 0731
  and V4.1 JA256 (two runs a binary), decode speed within run-to-run noise (-1.2% to +1.8%).

## v1.3.137 - 2026-11-12

- Prompts on 15-16 GB cards no longer fall back to one token at a time. The prompt chunk was sized against the pool
  the setup expects; NextN and the context then take 1-2 slots a layer, and when the chunk no longer fitted the engine
  went token by token without trying the small keep. Now it sizes the chunk again against the real pool, and in
  `--prefill auto` takes the small keep when the full keep would lend a chunk under 4,096 tokens and the small keep
  lends at least twice as much (`STRATA_GLM_PREFILL_SMALL_BELOW`, default 4096; 0 = the v1.3.136 choice).
  RTX 5090, Ornith-1.5-397B 16G64G, 128K, 4K prompt: 16 GB 70.9 -> 213.0 tok/s (8K: 65 -> 392), a q5all build at
  16 GB 8.1 -> 226.7, 15 GB 8.8 -> 227.0; Ornith-35B at 8 GB, 16K prompt ~120 s -> 6.9 s. Decode unchanged.
  Configurations whose chunk is 4,096 tokens or more take the same path as before (md5-identical under
  `STRATA_DETERMINISTIC=1`: Ornith-122B, Ornith-35B 8 / 16 GB, Qwen3.8, GLM-5.3-Flash, V4 0731; V4.1 JA256 differs
  run to run on v1.3.136 too). Where the chunk length changes, the answer is the normal chunked one for that length.
- `setup` without `--quant` proposes the PC-size file that fits this PC's VRAM + RAM (APUs count the memory once);
  an installed quant is kept. DeepSeek V4 keeps UD-Q2_K_XL as the default.
- `--bench`: the drafter check no longer says TOO EARLY while `STRATA_GLM_TAIL_SKIP` / `_TAIL_SKIP_W` /
  `STRATA_GLM_DEFER` is on - they leave out experts by what the GPU and RAM hold at that moment, so two runs of one
  prompt part early even without a drafter (#44). It says "not judged" and names the setting.

## v1.3.136 - 2026-11-12

- `setup --model ornith35`: Ornith-1.5-35B-A3B from the official
  [ornith-ai/Ornith-1.5-35B-A3B-GGUF](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-GGUF) (`--quant` Q4_K_M, the
  default, Q5_K_M, Q6_K or Q8_0). It is the same qwen35moe path as the 122B / 397B, NextN drafter from the file.
  RTX 5090 capped at 8 / 12 / 16 GB (`STRATA_GLM_VRAM_GB`), Q4_K_M, 32K context, 4K prompt + 512 tokens, greedy, median
  of 3: decode 155.9 / 208.7 / 262.1 tok/s against llama.cpp's 106.4 / 132.8 / 173.4 (same VRAM, the best `--n-cpu-moe`,
  +47-57%), prompts 2,202 / 3,118 / 3,685 against 1,638 / 2,168 / 3,197 tok/s (llama.cpp `-ub 4096`; 282 / 393 / 630 at
  its default). With the whole file in VRAM (24 GB) llama.cpp is faster: 357.5 vs 322.4 tok/s decode (both drafting).
  The setup sets a RAM tier for 32-64 GB PCs as for Qwen3.8.
- README (EN/JA): the file and the comparison under the PC-size table.

## v1.3.135 - 2026-11-12

- `setup --model ornith --quant 16G64G`: Ornith-1.5-397B for a 16 GB GPU + 64 GB RAM
  ([zephel01/Ornith-1.5-397B-IQ2_XXS-16G64G-GGUF](https://huggingface.co/zephel01/Ornith-1.5-397B-IQ2_XXS-16G64G-GGUF),
  BETA, 110.6 GB, #44). The experts stay IQ2_XXS; the dense part is Q5_K (attn_qkv, shared experts) and IQ4_XS with an
  imatrix (the rest), so a 128K context starts in 16 GB (19 expert slots a layer). RTX 5090 capped at 16 GB, 44 GB RAM
  tier: decode 9.1 tok/s (15 GB: 9.3), SSD-bound; llama.cpp KL vs the Q8_0 source 0.182 (the 32G128G files 0.166).
  Against the 122B 16G64G on the same box: hard graded tasks 8/8 vs 6/8, 20 everyday tasks 20/20 both, ~6x slower -
  the 122B stays the pick for speed. The setup sets the card's RAM tier (RAM - 20 GB on a 64 GB PC); the RAM line now
  names the right PC size for the 397B files.
- README (EN/JA): the file in the PC-size table.

## v1.3.134 - 2026-11-12

Ornith-1.5 (122B / 397B) takes a smaller K/V cache, so a 16 GB card runs Ornith-1.5-397B at a 128K context (#44).

- **`--kv q4_0` / `k8v4` / `int8` on the qwen35moe path (Ornith-1.5).** The 4-bit and 8-bit caches were only on
  Qwen3.8's older attention path; on Ornith `--kv` was read for GLM-5.3's `int8` alone and `q4_0` / `k8v4` were
  silently ignored, so its attention layers always kept fp16 K/V - while the pool-shortage error suggested
  `--kv q4_0`. Now `q4_0` (K and V Hadamard-rotated, then ggml's q4_0: 144 B a row against 512), `k8v4` (int8 K +
  rotated q4_0 V) and `int8` (272 B) are written by the token, prompt, verify-window and NextN paths and read
  directly by the split decode kernel, the WMMA prompt kernel and the verify window; the freed VRAM goes to the
  expert pool, and the split cost model counts the smaller cache. At `--max-context 131072` Ornith-1.5-397B's cache
  is 4.00 GB in fp16, 2.12 / 1.62 / 1.12 GB in int8 / k8v4 / q4_0: capped at 16 GB (`STRATA_GLM_VRAM_GB=16`, 46 GB
  RAM tier) fp16 stops with `not enough VRAM for the expert pool ... (81 MB short)` while all three start and answer.
  Ornith-1.5-122B 24G64G capped at 16 GB with a 128K context: experts get 7.05 GB instead of 4.71 (1,470 slots
  instead of 980), decode 26.3 -> 34.9 tok/s, a 32K prompt 746 -> 1,654 tok/s. At 32 GB decode is unchanged
  (4K-64K) and prompts are 5-9% slower at 32K-64K (the WMMA tiles turn the codes back into FP16).
  KL against fp16 (122B 24G64G, 511 scored tokens): after an 8K English context q4_0 0.019 (same top token 93.9%),
  k8v4 0.013, int8 0.008; after 32K of code 0.007 / 0.005 / 0.003; after an 8K Japanese context 0.031 (91.6%) /
  0.021 / 0.014; nll within 0.013 of fp16 everywhere. A wrong `--kv` value with `--glm-pack` now stops with an error
  instead of being ignored. Default stays fp16 (the same tokens as v1.3.133); Qwen3.8's fast path keeps fp16.
- `setup --quant` help lists Ornith's `32G128G` (Ornith-1.5-397B).
- Manual (EN/JA): `--kv` row in Settings and "when VRAM is short" in the Ornith section.

Not run on an AMD card: the HIP build (gfx1201 / gfx1151) compiles and links.

## v1.3.133 - 2026-11-12

GLM-5.3 and DeepSeek V4 / V4.1 decode faster on NVIDIA, the same answers; and v1.3.132 builds on Windows again.
RTX 5090 (OCuLink Gen4 x4) + Ryzen AI Max+ 395, 123 GB RAM, iGPU off, 4K prompt + 512 tokens, greedy, median of 3
runs alternating with v1.3.132:

| model | v1.3.132 | v1.3.133 |
|---|---:|---:|
| DeepSeek V4 0731 UD-Q2_K_XL | 58.3 tok/s | **60.7** (+4.2%) |
| GLM-5.3-Flash Maya-S-v2 IQ2_XXS | 46.8 | **49.1** (+5.0%) |
| DeepSeek V4.1 Compact JA256 (32G96G) | 50.0 | **52.2** (+4.4%) |
| DeepSeek V4.1 1017 UD-IQ2_XXS (SSD-bound) | 21.4 | 21.6 (+1.1%) |
| Qwen3.8-Flash-Next 16G64G | 128.0 | 127.0 (unchanged path) |

- **Tier promotions cross the link while the CPU lane computes (GLM-5.3, DeepSeek V4 / V4.1, CUDA).** An nsys trace
  of V4 0731 showed the PCIe link ~96% idle for the ~215 us a layer between the route and the CPU lane's answer,
  while the background moves queued after the answer ran into the next layer's route (12 -> 25 us; 2 MiB pieces
  added ~60 us a layer, which is why more moves had been slower). Now, when the lane takes a route's ne RAM-tier
  experts, its service thread lets ne x 512 KiB - 128 KiB of the queued promotions go at once on a second copy stream
  (`STRATA_GLM_BG_LANE=<KiB a lane expert>:<KiB off>[:<kinds>[:<max KiB>]]`, default `512:128:1` there, `0` off).
  VRAM hits V4 72.7 -> 77.0%, GLM-5.3 61.6 -> 66.6%; CPU lane V4 7.0 -> 6.2 ms a token, GLM-5.3 11.8 -> 10.7. With a
  24 GB pool V4 +8.1%, GLM-5.3 +4.0%; 16 GB +0.5% / +2.8%; 32K prompts GLM-5.3 +4.6%, V4 +0.6%; V4 + DSpark
  unchanged. Not for Qwen3.8 (its ~30 us lane experts leave no gap: -7.5%) or HIP (not measured on AMD).
  `STRATA_GLM_BG_IDLE=<KiB>:<kinds>:<kinds>` (experimental) sends a fixed amount after the route instead.
- **Windows: the CUDA build passes again.** v1.3.132's `qwen35_fast.cu` includes `<cooperative_groups.h>`, whose CUDA 13
  CCCL stops with `#error` under MSVC's traditional preprocessor; CUDA files are now compiled with
  `-Xcompiler=/Zc:preprocessor` under MSVC.
- Manual (EN/JA): `STRATA_GLM_BG_LANE`, `STRATA_GLM_BG_IDLE`.

Answers: `STRATA_DETERMINISTIC=1` greedy md5 equal to v1.3.132 on V4 0731, GLM-5.3 and V4.1; with the exact lane and
moves on (`STRATA_GLM_CPU_EXACT=1 STRATA_GLM_LANE_XC=1`) V4 and GLM-5.3 give v1.3.132's tokens with 4-10 points
different hits. AMD: the changed HIP files compile for gfx1201 / gfx1151; not run on an AMD card.

## v1.3.132 - 2026-11-12

Decode speed on NVIDIA for all four models, the same answers. RTX 5090 (OCuLink Gen4 x4) + Ryzen AI Max+ 395, 123 GB
RAM, iGPU off, 4K prompt + 512 tokens, greedy, median of 3 runs against v1.3.131 (Qwen3.8: 3 prompts x 3 runs):

| model | v1.3.131 | v1.3.132 |
|---|---:|---:|
| Qwen3.8-Flash-Next UD 3.1 UD-IQ3_XXS, no drafter | 95.4 tok/s | **142.2** (+49.0%) |
| Qwen3.8-Flash-Next UD 3.1 UD-IQ3_XXS, MTP | 143.2 | **197.6** (+38.0%) |
| DeepSeek V4 0731 UD-Q2_K_XL | 53.7 | **58.2** (+8.3%) |
| GLM-5.3-Flash Maya-S-v2 IQ2_XXS | 43.8 | **46.0** (+5.1%) |
| DeepSeek V4.1 Compact JA256 (32G96G) | 47.3 | **49.0** (+3.6%) |
| DeepSeek V4.1 1017 UD-IQ2_XXS (SSD-bound) | 20.0 | 20.3 (+1.4%, within noise) |
| Ornith-1.5-122B 24G64G | 59.0 | 60.4 (+2%, within noise) |

- **The background tier moves keep what the text is using (GLM-5.3, DeepSeek V4 / V4.1, Qwen3.8).** They ranked
  experts by integer route counts halved every 32K routes, which swapped often and followed the current text poorly.
  They now rank by counts that decay by 0.995 every token boundary (about 200 tokens of memory); a RAM-tier expert
  replaces its layer's coldest resident when its count passes that one's by 2, at most 8 swaps a boundary
  (`STRATA_GLM_BG_DECAY` / `_N` / `_MARGIN`, `0` = the old counts). Weights move, the arithmetic does not: VRAM hits
  V4 66 -> 72%, GLM-5.3 57 -> 62%, Qwen3.8 UD 3.1 93 -> 97.5%, and the CPU lane takes 10-20% fewer experts a token.
  Qwen3.8 alone: 128.5 -> 136.1 tok/s (MTP 185.5 -> 196.6); with a 16 GB pool +5.9% / +11.1%; on a CPU without AVX-512
  (AVX2 rows) +8.3% / +11.7%, because the CPU lane does a third of the work it did. GLM-5.3 / V4 with a 24 GB pool
  +3-4%, 16 GB unchanged; 32K prompts +3%; V4 + DSpark unchanged. On HIP only Qwen3.8 uses it (the others not measured
  on AMD).
- **Qwen3.8 on RTX 50 cards: programmatic dependent launch (PDL) on by default** (discrete sm_120+; it was on for the
  DGX Spark only): a kernel starts while the one before finishes. UD 3.1 4K + 512: 128.0 -> 137.8 tok/s without a
  drafter, 178.6 -> 184.7 with MTP; 16G64G 121.5 -> 129.0 / 168.9 -> 175.1. `STRATA_GLM_PDL=0` turns it off. The MTP
  verify window's per-layer CUDA graphs are captured with PDL edges too (`STRATA_Q4X_GRAPH_PDL`; same speed, kept for
  the next window work). GLM-5.3 / V4 / V4.1 measured no gain and keep PDL off on a discrete card.
- **Qwen3.8 decode, smaller pieces (CUDA, each the same bits):**
  - the delta-net middle (alpha / beta, conv + SiLU, the recurrence) in one launch after the qkv / z GEMV
    (`STRATA_Q4X_GDN_MID`; sm_90+; `STRATA_Q4X_GDN_MID_PF=1` also pulls `ssm_out` into L2, off: slower);
  - the hyper-connection mix fused for the Q8_0 down / up + F32 inject of the unsloth UD 3.1 and our 16G64G packs
    (was five launches);
  - the route's top-k by ranks over 8 warps (8.8k -> 7.8k cycles in the route kernel), QSA top-k digit search by 256
    threads (14.5 -> 7.2 us a query at 4.6K cells), the step record by a kernel instead of two copies queued behind the
    expert copies, the indexer rope a thread a pair, argmax over 128 blocks (17 -> 4.2 us a token), the next token's
    boundary while the head runs (209 -> 16 us gap), the greedy token's PLE rows prefetched;
  - CPU lane (AVX-512): IQ2_S 17.4 -> 11.3 ns, IQ3_XXS 7.0 -> 5.8 ns, IQ4_NL down 10.6 -> 5.6 ns a block, the window's
    columns quantized and summed on the pool;
  - background copies paced at 512 KiB a MoE layer (was 1 MiB: the next layer's route writes waited behind it), and
    700 MB of VRAM kept free on every CUDA card (was 1.5 GB over 12 GB: Qwen3.8 has no DSpark; 432 more expert slots
    on a 5090). GLM-5.3 / V4 / V4.1 keep 1 MiB and 1.5 GB (512 KiB undid the decayed counts' gain on their 7-8 MB
    experts; 1.5 GB is v1.3.82's fix for V4.1 + DSpark at 64K).
  Together on UD 3.1 (merged build against v1.3.130): 97.6 -> 131.2 tok/s without a drafter, 147.1 -> 186.1 with MTP.
- **Qwen3.8: the same tokens from run to run with default settings for prompts up to ~2,000 tokens.** The exact
  prompt's light RAM-tier experts went to MMQ under `STRATA_GLM_PREFILL_CPU=0` (which `STRATA_DETERMINISTIC` sets), so
  a second request's numbers followed which experts the first one had moved into VRAM; and UD 3.1's four layers the
  exact prompt cannot take (Q2_0 down weights) kept the CPU's timed share. Both fixed: three processes and one with
  MTP give the same tokens as `STRATA_DETERMINISTIC=1`. Longer prompt chunks keep the timed share and can still part.
- Debug: `STRATA_GLM_CPU_LANE_BITS=<n>` compares one RAM-tier expert's CPU-lane rows with the GPU's as bits on n
  random inputs per layer (UD 3.1: 0 of 1,474,560 rows differ); `STRATA_GLM_ROUTE_LOG` records the starting residents.
- Manual (EN/JA): `STRATA_GLM_BG_DECAY` / `_N` / `_MARGIN`, `STRATA_Q4X_GRAPH_PDL`, `STRATA_Q4X_GDN_MID` / `_PF`; the new
  defaults of `STRATA_GLM_PDL`, `STRATA_GLM_BG_PACE_KB` and `STRATA_GLM_RESERVE_MB`.

Answers: `STRATA_DETERMINISTIC=1` greedy md5 equal to v1.3.131 on Qwen3.8 (UD 3.1, 16G64G, GSQ IQ3_S; no drafter and
MTP; code / Japanese / 4K x 256), GLM-5.3, V4 0731 and V4.1. Known: on GLM-5.3 and V4.1 the deterministic tokens
still depend on the VRAM pool's size (the prompt's light kernel takes only resident experts), as in earlier releases.
AMD: the changed HIP files compile for gfx1201 / gfx1151; not run on an AMD card (none attached).

## v1.3.131 - 2026-11-11

A fix release for two AMD reports - thank you, hondaru (#42) and tim6300243 (#43):

- **Qwen3.8 with drafts (MTP, DFlash 2) on AMD GPUs (HIP) decodes at its pre-v1.3.125 speed again.** v1.3.125 gave
  every dense GEMV of Qwen3.8's verify window (the hyper-connection mixes, delta-net / attention projections,
  `ssm_out` / `attn_output`, the router and shared expert, the output head) the token path's sums, so greedy answers
  with drafts equal the ones without. On CUDA that GEMV reads the weights once for all columns; on HIP it ran one GEMV
  a column, so each verify window read the ~4 GB of dense weights and the head once per column. An AI PRO R9700 on
  Qwen3.8 IQ3_XXS + MTP went 87.0 -> 67.2 tok/s. HIP now keeps the shared-read GEMVs of v1.3.124
  (`STRATA_Q4X_VERIFY_EXACT`: `1` on CUDA as before, `0` on HIP; `STRATA_DETERMINISTIC` sets `1`). On HIP, greedy
  answers with drafts can again part from the ones without late in a long answer, as up to v1.3.124. CUDA is
  unchanged.
- **HIP: one host read less per CPU-lane wait.** The wait read the exact-combine mask even with the exact combine off
  (HIP's default); it now reads it only with the combine on.
- **Windows + AMD: the HIP build passes with Visual Studio's MSVC 14.51** (#43, RX 9060 XT; also #2 / #3). MSVC
  14.51's `<cmath>` makes `isgreater` .. `isunordered`, `isnormal` and `signbit` `constexpr` (under HIP implicitly
  `__host__ __device__`), and TheRock 7.14.1's Clang 23 then fails CMake's HIP compiler test ("`__device__` function
  'isgreater' cannot overload `__host__ __device__` function"). LLVM fixed it by including
  `__clang_cuda_math_forward_declares.h` before `<cmath>` in `__clang_hip_runtime_wrapper.h` (01d3932); no Windows ROCm
  SDK has that yet (it comes with ROCm 10.1). Setup on Windows now makes the same one-line move in the SDK's own copy
  of that header when MSVC is 14.50 or newer, once, keeping the original as `.abyss-orig`; `--check` only warns,
  `ABYSS_NO_ROCM_HEADER_FIX=1` leaves the SDK alone. README, the manual and [docs/amd](docs/amd/README.md) (EN/JA) give
  the manual step for an SDK setup cannot write to.
- Manual (EN/JA): `STRATA_Q4X_VERIFY_EXACT`.

Not run on an AMD card or on Windows here (none attached today): the HIP files compile, the header move was checked against the reported error with ROCm's Clang 23 on Linux, and the CUDA answers are unchanged.

## v1.3.130 - 2026-11-11

Four findings from LarsDrakblod's RTX 4090 field report (#39) - thank you:

- **`--vram-reserve-mib` now works on every model.** The flag was parsed and honored by the qwen4exp path's
  `--expert-cache auto`, but the GLM runner's expert pool (Qwen3.8, GLM-5.3, DeepSeek V4.1) read only
  `STRATA_GLM_RESERVE_MB`, so the flag in a Qwen3.8 config did nothing. The flag now sets that reserve too (also the
  verified runner's pool, which had 1536 MB written in). With both set, the flag wins and the log says so.
- **Windows build**: `glm_fast.cu`'s `__builtin_memcpy` (which MSVC lacks) is a plain `memcpy`.
- **Windows setup**: `tools/abyss_setup.py` finds CMake, Ninja and Python in `.venv/Scripts/` (Windows' venv layout)
  instead of `.venv/bin/`.
- **Manual**: `STRATA_DETERMINISTIC` is a test switch, not a runtime setting - it freezes the expert tiers, and on a
  PCIe-bound RTX 4090 it cost 3.7x (54.1 -> 14.6 tok/s); for the same answers in normal use Qwen3.8 has the exact lane
  combine (`STRATA_GLM_LANE_XC`). The DFlash 2 note adds the 4090's tie with the MTP layer (55.6 vs 56.4 tok/s at
  86-89% vs 78% acceptance): on a PCIe-bound card a better drafter does not change each window's expert fetches.

- **Qwen3.8 with the iGPU lane no longer decodes slower than without it** (Ryzen AI Max+ 395 + RTX 5090, Qwen3.8
  16G64G, v1.3.129: iGPU on MTP 132 / default 89 tok/s, iGPU off 141 / 94; with this the iGPU-on box takes the
  CPU lane, as iGPU off). The start-up timing that picks the iGPU or
  the CPU for the RAM-tier lane saw a near tie on Qwen3.8 (an expert 0.022 ms vs 0.019-0.025 on the CPU) and flipped
  run to run, and every run that picked the iGPU was slower. The iGPU now takes the lane only when it times at least
  1.5x faster (`STRATA_GLM_IGPU_MARGIN`; GLM-5.3, V4 and V4.1 time it 1.9-2.7x faster and keep it), and never with
  the exact combine (`STRATA_GLM_LANE_XC`, Qwen3.8's default): the iGPU's sums are not the GPU's bits, so the
  same-answers-every-run combine needs the CPU lane. `STRATA_GLM_IGPU=1` still forces the iGPU.

- **Opt-in: an expert's SSD chunks all read at once** (`STRATA_GLM_DISK_PAR=1`, off by default until measured). While
  answering, an expert a token misses is read as 24 chunks (3 parts x `STRATA_GLM_READ_CHUNKS` 8) by 9 threads, about
  three rounds; the switch gives these reads a pool of their own with a thread a chunk (`<n>`: n threads). Only the
  order of the reads changes, so the answers are the same. fio on the 6.7 GB/s NVMe: 9 reads at once 4.64 GB/s, 24 at
  once 5.10. `STRATA_GLM_TIMING=1` now also prints the disk waits fio-style (rate while waiting, mean / p50 / p90 / p99
  of a one-expert wait), with the switch on or off.
- **A GPU lost during the start-up fill now says so.** The warm-up checks its copies to VRAM and the table upload and
  names the CUDA error with a hint (Xid in the kernel log, reboot, reseat an external link), instead of "the warmed
  expert tables did not upload" (an RTX 5090 on OCuLink fell off the bus there on 2026-11-10).

- **A bigger automatic RAM tier on machines with 100 GiB of RAM or more** (Linux, a discrete GPU, no
  `STRATA_GLM_RAM_GB`). The cap was 73% of the RAM (`STRATA_GLM_RAM_FRAC`), set on a 94 GB machine where pinning
  more thrashed; the room the page cache, the server and the desktop need does not grow with the RAM, so a 123.5 GiB
  machine left 34 GB unpinned (88.7 GB tier). From 100 GiB of RAM the cap is now the larger of 73% and the RAM less
  24 GB (`STRATA_GLM_RAM_KEEP_GB`): 99.5 GB there (227 GB on a 251 GiB machine), still below the free RAM less
  `STRATA_GLM_RAM_HEADROOM_GB`. DeepSeek V4.1 UD-IQ2_XXS on an RTX 5090 (iGPU off): 30.2 -> 34.5 tok/s. 64 and 96 GB
  machines keep the 73% cap byte for byte (45.6 / 68.6 GB on 62.5 / 94 GiB); setting `STRATA_GLM_RAM_KEEP_GB` uses the
  keep there too. If other programs grow by more than ~8 GB after the engine starts, set `STRATA_GLM_RAM_KEEP_GB=32`.
  `STRATA_GLM_RAM_FRAC` set on its own keeps the old cap; unified memory (DGX Spark, APUs) and Windows are unchanged.
  The `RAM tier ... pinned` log line now says how its budget was set.

## v1.3.129 - 2026-11-10

- **GLM-5.3 and DeepSeek V4.1 decode back to v1.3.123's speed.** `STRATA_GLM_CPU_EXACT` (v1.3.124: the CPU lane in
  the GPU's arithmetic) was on for every model on x86, and its rows for GLM's and V4.1's quant types are slower than
  ggml-cpu's: on an RTX 5090 (RAM tier 60 GB, iGPU off) GLM-5.3 Maya-S-v2 went 44.6 -> 38.2 tok/s and V4.1 UD-IQ2_XXS
  21.4 -> 20.2. It is now on by default for Qwen3.8 only, whose same-answers-every-run combine needs it; `=1` turns it
  on for the others. GLM-5.3: 38.2 -> 44.0 tok/s, V4.1: 20.2 -> 21.3; Qwen3.8 unchanged. Found by re-measuring each
  week's last release on the same machine.

## v1.3.128 - 2026-11-10

- **Windows build fix**: v1.3.127's exact lane sum (`q81::dev_sum`) was guarded by `__FMA__`, which MSVC does not
  define with `/arch:AVX2`, so `iq_avx512_vbmi.cpp` did not compile on Windows. Linux is unchanged.
- **Qwen3.8: same answers run to run now also with 16 GB of VRAM** (the exact lane combine is on for every VRAM
  size on x86 CUDA). With 16 GB it was ~4% slower in v1.3.127: the GPU read the CPU's int64 partial sums over PCIe,
  8 bytes a row against 4. The kernel now also posts its own int64 sum to the host; when it is there by the time the
  CPU finishes, the CPU adds both, rounds once and sends floats (else the int64 path as before; the same bits either
  way), and the CPU's fixed-point sum is vectorized. RTX 5090, Qwen3.8 16G64G at 16 GB: 96.4 -> 103.0 tok/s (the
  older behaviour 100.6), runs that parted 0 of 20 at 16 GB and at 32 GB.

## v1.3.127 - 2026-11-10

- **Qwen3.8: the same greedy answers run to run in the normal mode** (no `STRATA_DETERMINISTIC`), on x86 CUDA with
  24 GB of VRAM or more. The CPU lane's share of the experts follows timing; its experts now give the GPU's bits
  exactly (the GPU's float order and its exp in the SiLU) and the layer's expert sum is taken in fixed point (each
  weighted row to a 64-bit integer of 2^-34, rounded to a float once), so it does not matter which experts the CPU
  computed (`STRATA_GLM_LANE_XC`). The prompt's small experts follow the same arithmetic on either side
  (`STRATA_GLM_PREFILL_XROWS`, 32 rows). RTX 5090, Qwen3.8 16G64G, MTP on, 5 prompts: runs that parted 15 of 20 -> 0
  of 20; decode within noise. Prompt chunks longer than about 2,000 tokens can still part. With 16 GB of VRAM decode
  was ~4% slower, so it stays off there for now (`STRATA_GLM_LANE_XC=1` turns it on); HIP, ARM and the other models
  are off by default (`=1` on the other models: not measured yet).

## v1.3.126 - 2026-11-10

- **Anthropic `/v1/messages`: images inside `tool_result` blocks reach the model (#41).** An image tool's result (a file
  reader, a browser screenshot) went through the text-only path and lost its images; it goes through the same parts
  path as role "tool" on `/v1/chat/completions` now (text-only results stay plain strings). A top-level image next to
  a `tool_result` in the same user message is kept too. Reported with the fix by gyroid-eth.
- **DFlash 2 draft step 1.96 -> 1.14 ms** (RTX 5090, Qwen3.8), the drafts bit for bit the same: the drafter's
  attention reads each K/V chunk once into shared memory for the four q heads of a KV head (95 -> ~10 us a layer),
  RoPE angles once a draft, q8_1 bytes written by the kernels that make the values (31 launches gone), and the whole
  step as one CUDA graph (`STRATA_Q4X_DFLASH_GRAPH=0` launches kernel by kernel). Qwen3.8 16G64G: code 159.3 -> 165.1
  tok/s (MTP 153.5), lists 153.6 -> 159.8 (MTP 158.7); Japanese prose and bug fixes unchanged (MTP still faster
  there: it is the acceptance, not the step). MTP stays the default. Answers with `STRATA_DETERMINISTIC=1` still
  equal the token path's for no drafter / MTP / DFlash 2.

## v1.3.125 - 2026-11-10

- **Qwen3.8: greedy answers with drafts (MTP, DFlash 2) are the same tokens as without.** A few small Q8_0 matrices
  in the q4x verify window (router / shared expert, the shared expert's gate, the hyper-connection's down / up, the
  PLE key / value) went through gf::mvn - one warp a row - where the token path's mv() splits them four warps a row;
  the sums parted at near-ties (token 7 of a code prompt, token 29 of a Japanese one). They go through glm_mvn
  (mv()'s sums a column) now. The prompt path's MMQ stream-k split its K by the tile count, which moved with the
  expert placement; `STRATA_MMQ_WHOLE_K=1` (third_party/ggml/mmq-whole-k.patch, on by default for Qwen3.8) runs a tile
  a block. With `STRATA_DETERMINISTIC=1`, 45 answers (code / list / Japanese / bug fix / 4K prompt, 3 runs each)
  without a drafter, with MTP and with DFlash 2 equal the token path's; same speed. `tools/spec_exact_check.py`
  checks it. In the normal mode the CPU lane's share follows timing, so runs can still part slightly.
- **Qwen3.8 DFlash 2 drafter (opt-in, `STRATA_Q4X_DFLASH=<gguf>`).** `./setup-deepseek.sh --model qwen38 --dflash`
  downloads it (0.65 GB, SHA-256 checked); `--no-dflash` takes it out. RTX 5090, Qwen3.8 16G64G: code 152.3 tok/s
  (MTP 140.2), lists 142.1 (137.2), Japanese prose 91.9 (105.7), bug fixes 122.0 (128.2) - MTP stays the default.

## v1.3.124 - 2026-11-10

- **The CPU lane computes in the GPU's arithmetic (x86).** For the RAM-tier experts the CPU lane quantized
  activations its own way (one scale per 256 values), so an expert gave numbers 2-3% apart on the CPU and on the GPU.
  It now uses the GPU kernels' 8-bit activations (one scale per 32) and their integer sums: the difference is about
  1e-7, checked on all 20 quant types (`lane_q81_test`). On Ornith-1.5-397B the first token of the same question
  changed in 2 runs of 48 (was 4 of 24). Same speed (RTX 5090: Ornith-397B 42.9 tok/s, Qwen3.8 84.5 tok/s, both
  within run-to-run noise). `STRATA_GLM_CPU_EXACT=0` brings back the old dots; ARM CPUs (DGX Spark) keep them.
- **Monitor and Terminal fixes** (found using v1.3.123's new view on real models): the "bench" numbers show only for
  the running model's `--bench` (another model's run was shown); the drafter row says MTP / NextN / DSpark (or just
  "Drafter") instead of "Drafter (NONE)"; "memory is tight" needs PSI some at 10% or more, or swap growing by 256 MB
  in the last minute - not old, idle swap; while idle (the last answer's verdict) the highlighted card is blue with a
  "LAST ANSWER" tag instead of a red alarm.

## v1.3.123 - 2026-11-09

- **`./abyss.sh --check --finance`: Japanese finance rules on synthetic accounts.** 17 questions: FX / CFD / crypto
  margin, 信用取引 margin and margin calls, swap points and dividend adjustments kept apart from price P/L,
  listed-stock tax, NISA limits, a foreign-currency deposit's yield; three where a needed figure (a collateral
  haircut, a loss-cut rate, a swap rate) is missing and the right answer says so; one that asks for a firm buy / sell
  call. Every question states the rule it uses, so a model is not marked down for a rule that changed after its
  training; the rules sit in one table in `tools/finance_check.py` with their sources and dates. Only what does not
  depend on the market is graded, from the final `答え:` lines. The score is "n of 17 items as the rules say" in
  `abyss-finance.txt` - not investment advice, and not a measure of how good a model is at finance. It works against
  any OpenAI-compatible server too (`python tools/finance_check.py --url ...`).
- **The web Monitor shows what Abyss Terminal shows, with the bottleneck at a glance.** A banner names what holds a
  token back (SSD, GPU, CPU lane, PCIe...) with how much of the token and a fix; a token's time as one stacked bar
  (the bottleneck's part marked); the card that is the bottleneck (Disk, CPU, PCIe, GPU) outlined; plus the model's
  badges and live state, decode / prompt mean / last / bench, memory tiers (context, VRAM, RAM tier, system RAM,
  drafter), the cards table and recent requests with the drafter's share. The numbers come from the Terminal's own
  code on the server (`GET /metrics?view=1`), not a second copy in the browser.
- **The dashboard says Abyss, not Maya.** The page title, the name at the top left, the message box, the version and
  update notes, and the server's log lines (`[abyss]`).
- **Ornith-1.5-397B 32G128G is on Hugging Face:**
  [zephel01/Ornith-1.5-397B-IQ2_XXS-32G128G-GGUF](https://huggingface.co/zephel01/Ornith-1.5-397B-IQ2_XXS-32G128G-GGUF)
  (`./setup-deepseek.sh --model ornith --quant 32G128G`). Known: in Abyss its first tokens can differ between
  identical greedy runs - the CPU lane computes the experts it takes with slightly different rounding from the GPU
  (activations quantized per 256 values instead of per 32), and the set it takes changes every token. A fix (the
  CPU lane with the GPU's rounding) is in progress; `STRATA_GLM_CPU_LANE=0` gives identical runs but is much slower.

## v1.3.122 - 2026-11-09

- **Ornith-1.5-397B: 10 experts a token.** Its GGUF (qwen35moe) routes 10 of 512 experts a token; the loader took
  at most 8 and refused the file ("expert_used_count are off"). It now takes up to 16, as Qwen3.8 already did. On an
  RTX 5090 + 128 GB RAM our 114 GB IQ2_XXS build runs at **42.0 tok/s** (8K prompt 882 tok/s, NextN drafter 79%
  accepted). `./setup-deepseek.sh --model ornith --quant 32G128G` sets it up (the Hugging Face repo
  zephel01/Ornith-1.5-397B-IQ2_XXS-32G128G-GGUF goes up next).
- **Three buffers sized for 8 experts, now for up to 16:** the next-layer prediction statistics (they wrote past
  their end with 10 experts, Qwen3.8 included - statistics only, the tokens were not affected), the #24 expert
  helper's single-column buffer, and the iGPU lane's single-column buffer.
- **`--model glm` setup: the pack step works again.** v1.3.121 built the GLM pack without `--compat-bf16`, so the
  setup stopped at the pack (`hc_attn_base is F32`).
- **`--bench` checks our GLM-5.3-Flash files too (#40).** bench/ref now has references for GLM-5.3-Flash-IQ3_XXS-32G128G
  (Q120d) and GLM-5.3-Flash-IQ2_XS-32G96G (S1), so the bench prints a KL against a known-good run.
- **Docs: `120a` on RTX 50 (#40).** The hand-build section of the manual has the note in a box, with the ptxas message
  (`mma with block scale not supported on .target sm_120`) and `121a` for DGX Spark.

## v1.3.121 - 2026-11-09

- **ISTA-DASLab's GSQ-RCO IQ1_M (DeepSeek V4.1) reads prompts at full speed again.** Its layers keep IQ1_S gate / up
  experts beside IQ1_M down experts; the prompt path's expert decoder did not list IQ1_S, so such a layer fell back to
  one token at a time (~5 tok/s). IQ1_S is now decoded like the other i-quants: an 8K prompt 5 -> **234 tok/s**
  (RTX 5090 capped at 12 GB + 128 GB RAM), decode unchanged (26.7 tok/s). The prompt path against one token at a time over 463 positions: KL
  0.0017, the same top token 97.8%.
- **One-command setup for every own GGUF.** `./setup-deepseek.sh --model qwen38` (`--quant 12G32G`, `16G64G` - the
  default - or `24G64G`), `--model glm` (`32G96G` or `32G128G`), `--model ornith --quant 24G64G`, and our DeepSeek V4
  0731 files as `--quant 16G64G` / `32G64G` / `32G96G`. The quant names the PC size and picks the Hugging Face repo;
  the setup says when the PC is smaller than the file was made for, writes the RAM tier the model card was measured
  with (64 GB PC: 46 GB), and leaves the DSpark drafter off for our V4 files (faster without it on a discrete GPU).
- **README: pick a model for your PC first.** A table of our GGUFs by GPU and RAM size with the setup command for
  each, then the quick start, requirements and the disk space each model needs (GGUF + pack + drafter); our files
  under their current Hugging Face names (the earlier names in a note); the news at the end.
- **`--calibrate` and temperature 0 in the docs (#39).** The setup ends by pointing to `./abyss.sh --calibrate` (the
  CPU lane / PCIe split for this PC: +12% on an RTX 4090 + 96 GB in #39), and the manual has a section on it. For coding
  agents the manual notes that temperature 0 (`"sampling": {"temperature": 0.0, "top_p": 1.0, "top_k": 1}`) raises the
  drafter's acceptance (76 -> 86%, ~+20% in #39); the default stays the model card's sampling. `--spec-min-p 0.5` as a
  default is still being measured.

## v1.3.120 - 2026-11-08

- **Windows builds again (#31).** Since v1.3.109 `src/core/hop_link.cu` included `sys/socket.h` and `unistd.h`, which
  Windows does not have, so a stock Windows build failed. They are now behind `#ifndef _WIN32`. On Windows
  `STRATA_GLM_HOP=sock` (the in-process socket hop of a two-GPU split) logs one line and uses the host-memory hop,
  the default; nothing else changes. Linux and DGX Spark builds are unchanged.

## v1.3.119 - 2026-11-07

- **GLM-5.3-Flash's one-GPU verify window is faster on DGX Spark.** Three changes to v1.3.118's window, each with the
  same sums as before: the absorbed attention k_b / v_b GEMVs of all columns run in one launch each, every weight read
  once (`STRATA_GLM_MLA_COLS`); column 0 writes its KDA state straight into the rewind copy and the next column reads
  it from there - no 2 x 146 MB of state copies a window (`STRATA_GLM_KDA_OOP`); and the column-batched expert
  launches put the column first in the grid, so an expert two columns share is read from memory once and from L2 the
  second time (`STRATA_GLM_COLS_ORDER`, CUDA). DGX Spark (GB10), 4K prompt, median of 3 x 512 tokens, 512 greedy
  tokens identical to v1.3.118:
  - our GLM-5.3-Flash S1 (94 GB): 24.3 -> **27.4 tok/s (+13%)**;
  - unsloth UD-IQ2_XXS: 22.9 -> **24.2 tok/s (+6%)**.
- **DeepSeek V4 / V4.1 windows and the DSpark drafter take the same launch order** (`STRATA_GLM_COLS_ORDER`, one
  switch for every model): DGX Spark, DeepSeek V4 0731 + DSpark drafter 23.74 -> **25.22 tok/s (+6%)**, the same
  tokens. RTX 5090: 48.9 -> 50.7 tok/s (within noise), the same tokens.
- **Unified memory (DGX Spark): the prompt path's tail goes on top of a pool that holds every expert**, as on a
  discrete card since v1.3.104 (`STRATA_GLM_TAIL_ON_TOP=0`: the old layout). A prompt no longer takes 20-46 slots a
  layer from the experts, so the decode after it stops re-reading experts from the SSD (Qwen3.8 after a 32K prompt:
  1.3 a token -> 0); the pool takes the tail's few GB more of the shared memory. The experts that sat on the SSD now
  come from memory, so greedy tokens differ from v1.3.118's on the Spark (with `=0` they are v1.3.118's: checked for
  Qwen3.8 MTP off at 4K / 32K, GLM S1 and V4 0731 + DSpark). Spark, the whole release, 4K: GLM S1 28.6 tok/s, V4
  0731 + DSpark 26.0.
- **Qwen3.8 on DGX Spark: the decode after a long prompt +13%.** ISTA IQ3_XXS with the MTP drafter, median of 3 x 512
  tokens: 4K prompt 54.7 -> **55.8 tok/s (+2%)**, 32K prompt 47.5 -> **53.4 tok/s (+13%)** - the tail above and:
  - a verify window's routes, one per column, run in one launch (`STRATA_GLM_ROUTE_COLS`, on for Qwen3.8; it was
    48 x T launches a window, ~13 us each on a Spark) - the same plans in the same order, the same tokens;
  - the window's dense GEMVs start with programmatic dependent launch and pull their weight rows into L2 before they
    wait, as the token path's do (`STRATA_GLM_MVN_PDL`, CUDA; the same tokens): Spark 4K 52.5 -> 55.8 tok/s, 32K
    51.5 -> 53.4 of the gain; RTX 5090 the same speed.
- Build switches `-DGLMF_GU_DEC_WARPS=8|16|32` and `-DGLMF_DOWN_ROWS=2|4|8` (defaults 16 / 4, as before): the decode's
  expert gate/up warps a block and down rows a block, for per-GPU tuning; every choice gives the same bits.
- `STRATA_Q35_MTP_Q4=1` (experiment, off): Qwen3.8's MTP drafter reads 4-bit copies of its Q8_0 projections and head,
  made at load - a faster draft step, fewer drafts kept (DGX Spark 87.6% -> ~80%).
- Same-token checks on the RTX 5090 (`STRATA_DETERMINISTIC=1`, 512 tokens): GLM-5.3-Flash S1 (token path and
  `STRATA_GLM_WINDOW=1`), DeepSeek V4 0731 + DSpark, and Qwen3.8 ISTA IQ3_S (MTP off at 4K and 32K, MTP on at 4K)
  give v1.3.118's tokens. Qwen3.8 was compared with the expert pool pinned (`STRATA_GLM_POOL_GB`): another engine
  build can leave one expert slot more or less in VRAM, which by itself changes greedy tokens on a card with a RAM
  tier.

## v1.3.118 - 2026-11-07

- **GLM-5.3-Flash on DGX Spark: speculative decode on one GPU, the same tokens** (`STRATA_GLM_WINDOW`). Until now GLM
  could only speculate across two GPUs; on one, drafts just added work (a Spark: 18.9 tok/s without, 16.6 with the NextN
  drafter). Now the model's own NextN block drafts up to 3 tokens and one batched verify window checks them: the dense
  weights are read once for all columns, the KDA (recurrent) layers' state is kept after the first column and the
  accepted columns are replayed after a rejection. DGX Spark (GB10), 4K prompt, median of 3 x 512 tokens:
  - our GLM-5.3-Flash S1 (94 GB): 21.4 -> **24.3 tok/s (+14%)**, drafts accepted 74%;
  - unsloth UD-IQ2_XXS: 19.8 -> **22.9 tok/s (+16%)**.
  The window gives the same tokens as one token at a time (512 greedy tokens identical on the Spark for both files;
  in-run checks: 499 columns re-run on the token path, logits and the KDA / DSA state 0 differences; 125 rewinds, 0
  differences). On by default where the GPU shares the host's memory (CUDA, integrated: DGX Spark); off on a discrete
  card, where the CPU lane computes the RAM tier's experts and a window is break-even (RTX 5090: 69.0 vs 69.6 tok/s at
  2 drafts, 65.7 at 3). `STRATA_GLM_WINDOW=1` / `0` force it. Note: loading the NextN block takes VRAM from the expert
  pool, which by itself can change greedy output a little on a card with a RAM tier (not on a Spark).
- **GLM-5.3-Flash reads its Q8_0 dense weights as Q8_0** (`STRATA_GLM_DENSE_Q8`, on): the attention k_b / v_b, the
  indexer's, the KDA f / g / beta projections and the hc weights were widened to BF16 at load; now the GGUF's own blocks
  are read (llama.cpp's product). 0.37 GB less read a token, KL 0.2708 -> 0.2667 (S1, 10 sequences); DGX Spark
  19.2 -> 19.7 tok/s (UD-IQ2_XXS), 20.9 -> 21.4 (S1); RTX 5090 63.9 -> 66.1. `0`: the BF16 copy as before.
- Greedy verify windows copy the column's logits to the row the end-of-turn guard reads (it read a stale row).
- `STRATA_GLM_KDA_SPLIT=1` (off): the KDA recurrence in 4 column blocks a head - the same tokens, no gain measured.

## v1.3.117 - 2026-11-07

- **DeepSeek V4.1 gets its own thinking levels**: `reasoning_effort` `low` / `medium` / `high` / `max` (the template's
  effort 50 / 62 / 75 / 100) or an integer 1-100 now reach V4.1 1017's template as it expects; it used to get
  DeepSeek V4's levels. Other models map an integer to the nearest level. The server's shared defaults take the same
  values.
- **Qwen3.8's PLE table in Q5_1 or BF16** besides IQ4_NL and Q8_0 (`STRATA_Q4X_PLE_GGUF=<file>`). 16G64G (M16b) on an
  RTX 5090, KL against NVFP4: IQ4_NL 0.0826 -> Q5_1 0.0732 (Q8_0 0.0714), same speed; the table is read row by row,
  so the bigger type costs disk (+9.6 GB), not VRAM.
- **Verify windows, same tokens, less waiting**: with temperature > 0 a window's columns are drawn in one launch and
  one wait instead of a copy, a launch and a wait each (`STRATA_GLM_SAMPLE_COLS=0`: the old way); DeepSeek V4.1's
  window reads its Engram rows in the background as tokens do (the window's Engram wait 0.39 -> 0 ms,
  `STRATA_DS41_ENGRAM_WINDOW_ASYNC=0`: the old way); the DSpark drafter's expert uploads start before the window's
  wait instead of after it.
- GLM-5.3-Flash's Q4_K token embedding is gathered on the GPU (bit-identical to ggml) instead of dequantized on the
  host and copied.
- **A note when a prompt goes token by token**: the batched prompt path can decline a prompt (too short, or a part
  lent to the vision encoder); the engine now says so and why. For the slow long prompts through the server on
  DGX Spark.
- `STRATA_DETERMINISTIC=1` (a test mode, slower): the choices that follow wall-clock timing are switched off,
  including the pack's `expert_usage.txt`, so two runs of one request give the same tokens - for checking that a
  change does not change them.
- Opt-in, off by default: `STRATA_DS4_NGRAM_LONG=1` (n-gram drafts from the longest earlier match; Qwen3.8 copy task
  +8%, DeepSeek V4 0731 -12%) and a reworked `STRATA_DS4_SPEC_COST=1` (same speed as off on V4 0731).
- `./abyss.sh --gpu-tune` also reports the Q4_K / Q5_K / Q8_0 dense GEMV split (1 / 2 / 4 warps a row); nothing is
  written from it yet.

## v1.3.116 - 2026-11-06

- **A reasoning block closed by the thinking budget no longer spills into the answer (#36, thanks @hondaru)**: the
  budget (and the loop guard) used to force a bare `</think>` in the middle of a thought, and Qwen3.8 now and then went
  on thinking in English as the visible answer. It now closes with one short sentence first - the thinking stops here
  and the answer follows in the question's language, named when the question's script shows it (Japanese, Chinese,
  Korean) - then `</think>`. Qwen3.8 12G32G L448, RTX 5090, temperature 1.0, three of the reported Japanese prompts with
  `max_tokens` 1000 (the budget closed 70 of 75 replies): English as the answer 2 of 75 -> 0 of 75; the
  3-ministries prompt no longer runs into the cap (8 -> 0 of 25). The sentence shows in `reasoning_content`.
  `STRATA_GLM_THINK_BRIDGE=<text>` sets another sentence, `0` the bare `</think>` as before.

## v1.3.115 - 2026-11-06

- **unsloth's other UD 3.1 sets of Qwen3.8-Flash-Next run** (beta): UD-IQ4_XS, UD-Q3_K_XL, UD-IQ3_XXS, UD-Q2_K_XL,
  UD-Q2_0 and UD-IQ1_M. Their Q5_0 down experts (UD-IQ4_XS: 33 layers, UD-Q3_K_XL: 20) now go through the prompt's
  MMQ instead of one expert at a time in FP16 (UD-IQ4_XS 8K prompt 1,365-1,564 -> 1,769-1,776 tok/s). RTX 5090:
  KL 0.077 (UD-IQ4_XS) to 0.190 (UD-IQ1_M), each within 0.001 of llama.cpp on the same file; 117-152 tok/s with the
  MTP drafter at 32 GB; `./abyss.sh --check --quick` 7 / 7 for all six ([docs/qwen38](docs/qwen38/README.md)).
  `tools/gguf_remote_types.py` reads a set's expert types from its headers without a download, and
  `tools/test_unsloth_types.py` checks the engine takes every type and pairing of these sets.
- **An integrated GPU (DGX Spark) no longer starts on memory another process holds**: when other processes hold more
  than 16 GB of the shared memory and the experts no longer fit because of it, the engine stops at load and names the
  biggest ones. A second engine left running had made one start on 20 GB of free memory and the machine ran out of
  memory. `STRATA_GLM_UMA_SHARE=1` starts anyway, `STRATA_GLM_UMA_OTHERS_GB` sets the limit; a model bigger than the
  machine with nothing else running is not stopped.
- **Saved conversations are written to disk in the background**: the next prompt no longer waits for the file. On a
  machine with little free RAM for the page cache the 0.25 GB write took 5-50 s before the prompt started.
- `./abyss.sh --gpu-tune` finds an engine built by hand in another folder (the configs' `exe`, e.g. `build-cuda`)
  instead of stopping with "not built here yet" (issue #37).
- **Docs caught up** (English and Japanese): DGX Spark results for GLM-5.3-Flash (19-20 tok/s), DeepSeek V4 0731
  (21.0, 22.8 with DSpark) and V4.1 against llama.cpp on the same box, and the open issue (GLM's long prompts through
  the server ~120-130 tok/s on the Spark only); our Qwen3.8 16G64G / 12G32G builds; the NVIDIA results that several
  pages still called "not built / not measured" (Qwen3.8, Ornith, DSpark); V4.1's one-command setup, images and
  DSpark in the MANUAL; the Qwen3.8 two-GPU split result (#35); `/health`'s 503 while loading.

## v1.3.114 - 2026-11-06

- **unsloth's UD 3.1 UD-IQ2_XS of Qwen3.8-Flash-Next (75.8 GB) runs** (beta). One of its layers has Q5_0 down
  experts, which the GPU expert kernels did not take; the engine stopped at load (`unresolved weights: blk.4.expert
  types 22/22/6`). The Q5_0 dot sums the 5-bit values as signed integers, as ggml-cpu does (the layer's error matches
  its neighbours'). RTX 5090, 4K prompt, median of 3 x 512 tokens: 134.2 tok/s with the MTP drafter at 32 GB, 71.7 at
  16 GB; KL 0.1359 / same top token 86.4% (llama.cpp on the same file 0.1356 / 86.6%); `./abyss.sh --check --quick`
  7 / 7. Make the pack with `tools/iq_pack.py --fast` ([docs/qwen38](docs/qwen38/README.md)).
- `./abyss.sh --check`: a short right answer to the Japanese arithmetic task passes (it failed as "not Japanese
  enough" with 9 kana on a DGX Spark, issue #37); an answer without the number or in English still fails.

## v1.3.113 - 2026-11-05

- **NVIDIA DGX Spark (GB10, ARM, unified memory) support** (beta,
  [docs/DGX-SPARK.md](docs/DGX-SPARK.md)). The engine builds for aarch64 + sm_121 (CMake picks the ARM CPU's own
  ggml-cpu flags from `/proc/cpuinfo`; no x86 kernels are built - packs with Q2_0 experts need AVX and say so). Measured
  on a rented DGX Spark with Qwen3.8 16G64G: **47.05 tok/s with the MTP drafter** (CLI, 4K, median of 3 x 512 tokens;
  31.2 without), 43-54 tok/s through the server, 8K prompts ~1,040 tok/s, 24K-262K prompts with the drafter to the
  end. DeepSeek V4.1 / V4 and GLM-5.3-Flash are not tested on a real Spark yet.
  - **Programmatic dependent launch** on an integrated GPU: the decode's next kernel starts while the one before
    finishes. GB10, Qwen3.8 16G64G: 43.4 -> 47.05 tok/s with the drafter (with the graphs), 25.0 -> 31.2 without; the
    same tokens. Off on discrete cards (RTX 5090: no change). `STRATA_GLM_PDL`, `STRATA_GLM_PDL_PREFETCH`.
  - **One memory budget** for the expert pool and the pinned RAM tier on an integrated GPU (`MemAvailable`, page cache
    counted as free, less `STRATA_GLM_UMA_HEADROOM_GB`, 8 GB on CUDA); `STRATA_GLM_UMA=0` keeps the discrete-card
    rules. RAM-tier experts are copied into the pool's slots as on a PC (32 GB budget: 45.8 tok/s, read in place
    34.9 - `STRATA_GLM_UMA_DIRECT=1` for tests), and the CPU lane is off there.
  - **Prompts under a VRAM cap on unified memory**: with `STRATA_GLM_VRAM_GB` the prompt path counted the page cache
    and other processes as used, saw no pool and read the prompt token by token (GB10 at 16 GB: 3.8K tokens 129 s ->
    6.5 s).
  - **The tools on ARM**: `./abyss.sh --check`, `--bench` and `--gpu-tune` take nvidia-smi's `[N/A]` memory (GB10:
    the system memory, shared), ARM's `/proc/cpuinfo` (no `flags`; the CPU named from lscpu) and say "memory
    unified" instead of a PCIe link; CUDA 12.9+ is asked for sm_121.
  - `STRATA_GLM_DISK_BUFFERED=1` (a test): the SSD's expert reads through the page cache instead of O_DIRECT.
  - CI: a new `arm-build` workflow on GitHub's ARM runners - the Python tests (with GB10-like nvidia-smi and ARM
    cpuinfo inputs), the CPU-only build and its tests, and the CUDA engine compiled for sm_121a.
- RTX 5090: the same tokens and speed as v1.3.112 (PDL and the unified-memory paths are off on a discrete card).

## v1.3.112 - 2026-11-05

- **Qwen3.8-Flash-Next answers faster with the MTP drafter**, the same tokens. The speculative verify window now
  replays each delta-net layer from a CUDA graph, waits for the CPU lane and fetches the columns' experts in one
  launch instead of one per column (launches a token 453 -> 254), and swaps experts into VRAM also while the CPU lane
  takes part of the RAM-tier experts (with a quicker swap rule when the VRAM pool holds half of the experts or more).
  RTX 5090 (PCIe Gen4 x4) + 94 GB RAM, 4K prompt, median of 3 x 512 tokens, v1.3.111 -> v1.3.112 the same day:
  - Swift 1.5 IQ2_XS, 32 GB: 158.6 -> **180.6 tok/s (+14%)** with the drafter (VRAM hits 92.6 -> 95.6%), 115.7 -> 118.6
    without; 16 GB: 79.3 -> 80.7.
  - Qwen3.8 16G64G: 32 GB 129.3 -> 131.3 (+1.5%; 16K / 32K prompts: +1.6% / +2.8%); 16 GB 89.2 -> **96.4 (+8%)**.
    Without the drafter: unchanged (90.0 / 70.7 -> 71.4).
  - Switches: `STRATA_GLM_GRAPH`, `STRATA_GLM_GRAPH_MOE`, `STRATA_GLM_CPU_WAIT_COLS`, `STRATA_GLM_FETCH_COLS`,
    `STRATA_GLM_BG_SPLIT` ([MANUAL](docs/MANUAL.md)). The graphs are CUDA only.
- **unsloth's UD 3.1 UD-IQ1_S of Qwen3.8-Flash-Next (66.4 GB) loads** (beta). One layer stores its gate and up experts
  in different types (IQ2_S / IQ2_XXS), which the pack and the kernels did not take. `tools/iq_pack.py` now writes such
  a layer's types as `G,U` (other packs stay byte for byte the same), and the decode, verify window, prompt path, CPU
  lane and streamed fetches compute each role in its own type; the iGPU lane and a helper GPU leave that layer to the
  CPU. The GGUF's bytes are read as they are: KL to the NVFP4 teacher 0.2007 (llama.cpp on the same file 0.2012),
  same top token 83.2% ([docs/qwen38](docs/qwen38/README.md#unsloth-ud-iq1_s-ud-31-v13112-beta)). Re-make its pack
  after updating.
- **`./abyss.sh --check`: a stability check of the installed model** (15-30 minutes; `--quick` ~5, `--long` adds the
  biggest prompts). Through the model's own server: drafter on and off, Japanese, code run against tests, a tool call,
  8K-64K prompts with a needle, an 11-turn conversation. `abyss-check.txt` (no host, user or folder names; nothing
  sent) ends with "What limits this PC", an estimate of which part holds a token back - also in `--bench`.
  Attach it to the new [bug report](https://github.com/zephel01/Abyss/issues/new?template=bug.md) form. Before the
  setup, `--check` still checks the PC only ([BENCH](docs/BENCH.md#the-stability-check---check)).

## v1.3.111 - 2026-11-05

- **Qwen3.8 with the MTP drafter no longer breaks on long prompts.** From about 20K tokens in one prompt chunk, the
  prompt path's drafter step wrote past its scratch region into the experts kept in VRAM for decoding, and the first
  speculative window failed with `glm router: ... invalid expert ID or non-finite score` (seen with Swift 1.5 IQ2_XS
  from 24K; other Qwen3.8 builds were exposed the same way). The step now works on groups of rows that fit; the output
  is bit-identical and no extra VRAM is lent.

## v1.3.110 - 2026-11-05

- **Two fixes for the Qwen3.8 two-GPU split (BETA), reported in #35** (thanks to tjm8874 for the real two-card runs):
  - A hand split is now checked against the model's own layer count. Before, it was checked against the default
    45-layer shape before the GGUF was read, so `--layer-split 46` on the 48-layer Qwen3.8 was refused.
  - When `--layer-split auto` decides that one card alone is faster, that card keeps its own entry of
    `STRATA_GLM_VRAM_GB_PARTS`, the budget its prediction used. Before, it took the first entry (with `16,32` it
    predicted with 32 GB and then loaded with 16).
- Known: on a 16 GB + 16 GB GeForce pair, `auto` still picks the first card alone, while a split at layer 32 measured
  22% faster on long requests (#35). The split's cost model will be refitted with those numbers; until then, set the
  split by hand (`--layer-split 32`).

## v1.3.109 - 2026-11-05

- **Qwen3.8-Flash-Next on two GPUs (BETA)**: `--gpus 0,1` now splits Qwen3.8 (qwen4exp) builds across the cards' layers -
  the token path, prompts (serial and pipelined), the speculative verify window and the MTP drafter, which sits on the
  last card (it reads the final residual and the head; that card also keeps a pinned copy of token_embd, +497 MB of
  RAM). `--layer-split auto` counts Qwen3.8's delta-net states, K / V caches and QSA keys at the context and the drafter
  on the last card; the first boundary is layer 2 or later. `STRATA_GLM_VRAM_GB_PARTS=a,b` caps each card's VRAM.
  Checked on one RTX 5090 seen as two devices (16G64G build, split at layer 24): KL to the NVFP4 teacher the same as
  unsplit (0.170 / 0.176), real-use tasks the same (Japanese 5/5, code 4/5, 8K needle), drafts accepted 84.7% (unsplit
  83.2-86.1%); `auto` with two 15 GB caps picks layer 26. **A real two-card speed has not been measured** - reports
  are welcome through the bench issue form. Conversation reuse (snapshots) is off under a split.
- **The single-GPU Qwen3.8 drafter now sees its prompt rows' next tokens**: prompt chunks passed no next-token ids to the
  MTP drafter, so its draft cache after a prompt was built from the wrong rows. Accepted drafts are within run-to-run
  noise on the checked prompts (83.2% vs 86.1%).
- **One swappable hand-over between split parts** (`STRATA_GLM_HOP=host|peer|sock`, default host as before), and the
  Qwen3.8 split drives the next card through one interface (the groundwork for a part in another process or on another
  PC). Other models' splits keep their paths; DeepSeek V4 0731 split vs unsplit on one card: same top-1 (89.18%), nll
  0.5435 / 0.5398.

## v1.3.108 - 2026-11-04

- **Thinking no longer collapses to one token when a request's `max_tokens` is 1024 or less (#33, thanks @hondaru)**:
  the server leaves the answer at least 1024 tokens of the output (`STRATA_GLM_THINK_RESERVE`), and with
  `max_tokens` <= 1024 that left the reasoning a single token - the model answered without thinking. On the 1-bit
  Qwen3.8 12G32G L448 build that made it echo the prompt back now and then (the reported dose-calculation prompt at
  temperature 0.3, `max_tokens` 800: 1 of 8 answers, 6 of 8 with the drafters off). The reserve is now capped at half
  of `max_tokens` (800 -> 400 tokens of thinking, 400 for the answer; 2048 and above unchanged). Same prompt after the
  fix: 0 of 8 echoes, 8 of 8 with the right dose, on both L448 and a 2-bit build.
- **Qwen3.8 GGUFs with Q8_0 down experts work on the prompt path again (unsloth UD-IQ4_XS)**: the prompt's expert
  matrices are read in 512-value tiles, which run past a 640-wide down row; the expert slots had no room for that
  over-read when the down matrix is Q8_0, so the tail was read from the next slot and layer 2 came out NaN (any prompt
  of ~100 tokens and more: "invalid expert ID or non-finite score" and a 400). The slots now reserve the over-read
  (only where the rounding left too little: other layouts keep their sizes). Checked on an RTX 5090: UD-IQ4_XS with
  100- and 8,000-token prompts (8K at ~1,600 tok/s), the prompt path's first 26 tokens equal to the token path's on a
  2,000-token prompt; UD-IQ3_XXS and the NVFP4 pack give the same tokens as v1.3.107.

## v1.3.107 - 2026-11-04

- **Long prompts no longer fail or crash when the CPU share's pinned buffers do not allocate (#31, thanks @LarsDrakblod)**:
  on a Windows host whose RAM tier pins most of its RAM (RTX 4090, 96 GB, `STRATA_GLM_RAM_GB=72`), the prompt's CPU
  share asked for more pinned memory as prompts grew; from ~20K tokens the allocation failed and the request came back
  as a 400, and from ~40K the engine died (0xC0000005). Two faults: a failed allocation kept the new buffer size with a
  freed pointer, which the next layer wrote through (the crash); and a failure ended the prompt instead of moving the
  CPU's experts to PCIe. Now a failed allocation leaves every buffer null, the buffers are taken before the CPU's
  share is planned, and when they do not allocate - or would leave under 2 GB of RAM free - the process's prompts
  stage every expert over PCIe from then on, with one log line (as `STRATA_GLM_PREFILL_CPU=0`, which the report found
  avoided both). `STRATA_GLM_PREFILL_PIN_MB=<n>` caps a buffer's size. Checked on an RTX 5090 with DeepSeek V4 0731
  UD-Q2_K_XL, the failure forced with `STRATA_GLM_PREFILL_PIN_MB=64`: 15K / 30K / 44K-token prompts all answered
  (1,538 / 2,675 / 2,142 tok/s), and the default setup unchanged (1,284-2,731 / 3,120 / 2,999). The Windows limit itself
  is not reproduced here.

## v1.3.106 - 2026-11-04

- **End-of-turn guard against empty answers (Qwen3.8 and other thinking models on the GLM path)**: a heavily quantized
  model can close its reasoning and end the turn at once, or end it inside the reasoning - the client gets an empty
  answer. The server now asks the engine to keep it going once each: a turn ended inside the reasoning closes the
  reasoning instead, and a turn ended right after it with nothing but whitespace takes the position's most likely
  other token. Qwen3.8-Flash-Next 12G32G (448 experts, first LDLQ build), 2 x 11 real-use prompts: the guard fired
  once, on a summary that had come back empty, and the answer was a right summary. `STRATA_GLM_END_GUARD=0` turns it
  off. The engine watches the end tokens
  the server stops on (Qwen3.8's `<|im_end|>` on this path; its own list is GLM's).
- **Tool calls whose opening tag slipped are calls (Qwen style)**: `<=NAME>`, `<function:NAME>`, `<function NAME>`, and
  `<NAME>` when NAME is a declared tool, are read as `<function=NAME>`; they came back as text before. An undeclared
  `<NAME>` stays text.
- **IQ1_S experts on the CPU lane ~18% faster for one token**: the grid indices and the delta sums of a block are built
  in vectors instead of 32 scalar steps; bit for bit ggml-cpu's dot (checked at start, and in `native_rows_exact_test`).
  Qwen3.8 12G32G, a gate/up expert from DRAM on a Ryzen AI Max+ 395: 1 thread 1142 -> 944 us, 8 threads 174 -> 142.
- **Qwen3.8's MTP drafter with a pruned main model**: the drafter's files hold 512 experts and were refused for a model
  that keeps fewer (448 / 384); they load now (the main model checks what the drafter proposes). A drafter that does
  not fit at all is now skipped with a log line instead of stopping the engine.
- **`reasoning_effort` of false / 0 / "" in a request is kept**: the dashboard's shared thinking level used to
  overwrite it, so a request could not turn thinking off.

## v1.3.105 - 2026-11-04

- **DeepSeek V4.1 image questions with ISTA-DASLab's new-format GGUF (PR #29, thanks @rS-alonewolf)**: its chat template
  writes `<｜deepseek_image｜>` for an image block itself, which the server took as "the template handles images" and
  so sent no image rows - a question with an image came back as a 400. The server now places the image rows itself for
  every V4.1 template; templates that do not write the marker behave as before. A test with one and two images on the
  new-format template is added (it fails on v1.3.104); checked on an RTX 5090 with both templates.

## v1.3.104 - 2026-11-03

- **Prompts no longer lose their CPU share to a timing cliff (#24)**: the prompt path gave the CPU none of its staged
  experts whenever one copy over PCIe timed under two CPU experts at start-up. On a PCIe Gen5 x8 host that line sat
  inside the CPU timing's own jitter: processes that read 0.155 ms an expert ran 16K prompts at ~2,700 tok/s, those
  that read 0.159-0.169 ms at ~2,050 for their whole life (the same as `STRATA_GLM_PREFILL_CPU=0`). The gate is gone;
  the plan already takes an expert only while the host's time stays under the copy stream's, and corrects itself as
  it goes. Checked on one RTX 5090 with GLM-5.3-Flash UD-IQ2_XXS, iGPU lane off: with 1 CPU thread (the old gate off)
  10K-token prompts went 321-346 -> 375-388 tok/s; with 16 threads (gate on) 516-524 -> 519-524, unchanged.
- **A card that holds the whole model keeps it through a prompt**: the prompt path borrows a tail of the expert pool
  (~3.5-4 GB) while it runs, and that tail used to be cut from the experts' own slots - so even a 72 GB card that holds
  every expert dropped some to RAM for each prompt and ran them on the CPU lane after it. When VRAM holds every expert,
  the spares and the tail, the tail now goes on top, and a lent slot's expert moves to a free slot instead of evicting
  a colder one. Qwen3.8-35B-A3B on an RTX 5090: VRAM hits 99.1-99.4% -> 100%, CPU lane 2-3 experts a token -> 0,
  10K-token prompts 5,148-5,675 -> 5,921-6,414 tok/s, decode after them +2-6%. `STRATA_GLM_TAIL_ON_TOP=0` keeps the
  old layout.

## v1.3.103 - 2026-11-03

- **CPU lane calibration taken again when the CPU is busy (#24)**: the start-up timing of an expert on the CPU decides
  the decode's CPU / PCIe split for the whole process. With a build running beside the engine it read 0.923 ms where
  the quiet box takes 0.155, and the split gave the CPU 2 of 8 RAM-tier experts instead of 6 (a first decode at 54
  tok/s instead of 83). When the timing looks disturbed - other tasks running on a quarter of the CPUs (the engine's
  own threads not counted), or the slowest of its 48 runs over 3x the median - it is now taken again up to 3 times,
  1 s apart, and the lowest kept; a CPU still busy after that is named in the log. `STRATA_GLM_CPU_CAL_RETRY=<n>`
  (default 3, `0` = one timing). The prompt path's own split recovers by itself once the CPU is free (checked on one
  RTX 5090: 32 busy processes through start-up and the first prompt, 449 tok/s, then 520-526 as on a quiet start).
- Docs: DeepSeek V4.1 Compact JA256 (207 GB, 256 of 384 experts) in README, MODELS, MANUAL and docs/deepseek41.

## v1.3.102 - 2026-11-03

- **Expert helper resync: the next request waits about two copies (#24)**: v1.3.101's rounds of 16 still kept a next
  request 6-8 ms (Gen5 x8), because a round's copies - and the demotions the next boundary queued for the spares it
  used - were queued together and waited for at the end. The resync now lands each copy before it checks again, runs
  rounds of 2, and waits for the decode's last copies while checking; a stopped resync leaves the spare refill to the
  next request's own boundary. On one RTX 5090 (Gen4 x4) the longest gap between checks went from 18-28 ms to
  3.5-5 ms, with the same promotions per second. The log line adds `longest gap between next-request checks`.

## v1.3.101 - 2026-11-03

NVFP4 experts, and a shorter wait for the next request after a helper resync.
- **NVFP4 (NVIDIA's FP4 checkpoints)**: expert rows in NVFP4 with their per-expert second scale (`ffn_*_exps.scale`)
  in the decode kernels, the CPU lane and the prompt path (Blackwell's FP4 tensor cores), and a Q8_0 PLE table.
  Checked with [magnitudedev's Qwen3.8-Flash-Next NVFP4](https://huggingface.co/magnitudedev/Qwen3.8-Flash-Next-NVFP4-GGUF)
  on an RTX 5090 + 96 GB: KL 0.015 / 0.018 (token / prompt path) against llama.cpp, prompts 2,515 tok/s at 32K,
  swe-bench 3 tasks 105.3 tok/s with the MTP drafter, Japanese and a 7-turn tool session fine (beta,
  [docs/qwen38](docs/qwen38/README.md#nvfp4-nvidias-fp4-checkpoints-v13101-beta)).
- **Expert helper resync stops within a few ms (#24)**: a resync round promoted ~120 experts (~42 ms over PCIe) before
  it looked for the next request; rounds are now at most 16 promotions and resume where the last one stopped. The
  budget (`STRATA_GLM_EXPERT_HELPER_RESYNC`) and the default (off) are unchanged.

## v1.3.100 - 2026-11-02

Our own GGUFs in the one-command setup, and the setup's check of a metadata-only first shard.
- **`./setup-deepseek.sh --model v41`**: DeepSeek V4.1 Flash 1017 with zephel01's LDLQ GGUF, made for a 32 GB GPU +
  96 GB RAM ([the model card](https://huggingface.co/zephel01/DeepSeek-V4.1-Flash-1017-LDLQ-32G96G-GGUF), BETA):
  132G by default (speed: the types of unsloth's UD-IQ1_M with LDLQ rounding, KL 0.194, coding tasks 67.5 tok/s on an
  RTX 5090 + 8060S lane), `--quant 139G` for quality (layers 35-39 at IQ3_XXS, KL 0.182, 57.9 tok/s). The download is
  275.8 / 283.0 GB (the experts 132.2 / 139.4 GB, the Engram table 135.2 GB, which is read from the SSD a few rows at a
  time). The config gets the card's everyday settings (`STRATA_GLM_TAIL_SKIP=4`, `_DISK=1`,
  `STRATA_GLM_ROUTE_AFFINITY_RAM=0.08`, 8 disk readers) and, below 160 GB of RAM, a RAM tier of the RAM less 34 GB
  (`STRATA_GLM_RAM_GB`; 60 on a 94 GB PC, as measured): without it the page cache fills and systemd-oomd stops the
  server. The DSpark drafter is not set up for V4.1 (Lucebox's V4.1 drafter repository is no longer on Hugging Face).
  The files also run in upstream llama.cpp (`deepseek41`, checked on ac8e1694d).
- **`./setup-deepseek.sh --model ornith` / `--model qwen35`**: zephel01's 16 GB GPU + 64 GB RAM quants of
  Ornith-1.5-122B (IQ3_XXS-B, 51.7 GB; its NextN drafter is read from the second shard) and Qwen3.5-122B-A10B
  (IQ3_XXS-B2, 51 GB), with the model cards' sampling (temperature 0.6, top_p 0.95, top_k 20). Checked on the RTX 5090
  from the written config: Ornith decode 116 tok/s, 75% of the NextN drafts accepted.
- **Setup: a first shard of metadata alone passes the size check.** llama-gguf-split's first shard holds no tensors
  and ends before the aligned data start (unsloth's and zephel01's V4.1 shard 1 of 6: 5,780,868 bytes, the data would
  start at 5,780,896); `setup.py`'s check took it for 28 bytes short and stopped. It is now whole at its header's end,
  as `abyss.py` already counted it (#83).
- **Docs**: MANUAL (EN + JA) one-command setup, docs/deepseek41 and docs/ornith; README introduces the own GGUFs and
  asks for per-PC reports (`./abyss.sh --bench --deep`, the bench issue form).

## v1.3.99 - 2026-11-02

- **Expert helper RESYNC stops when the next request arrives** (#24). In #24's two-card run, RESYNC=96/192 raised the
  primary's VRAM hit (67.7 -> 76-80%) but barely moved the next Prefill (-0.4 to +1.4%) and its 33-106 ms wait made
  back-to-back requests 0.7-2.1% slower. The resync now checks for a waiting request between rounds and stops there,
  so it only uses idle time between requests and a large budget (e.g. 8192) costs back-to-back requests nothing. One
  RTX 5090: with an 8 s pause it ran to the end (210 promotions, 0.7 s); requests sent right after DONE stopped it
  (110 / 59 promotions); answers normal. Default still 0 (off).

## v1.3.98 - 2026-11-02

- **`./abyss.sh --connect claude|opencode`**: the settings that point Claude Code or OpenCode at the server that runs
  now, read from the server (model name, context) and its config (address, key). `--write` writes a Claude Code
  launcher (`run-claude-<config>.sh`, settings for that run only) or merges provider `abyss` into OpenCode's
  `opencode.json` (asked first, backup kept); `--check` sends one prompt and one tool call the way the tool does;
  `--url` / `--key-env` for a server on another PC. Claude Code gets its context (`CLAUDE_CODE_MAX_CONTEXT_TOKENS`)
  so it compacts in time. The API key is never written into a file. docs/MANUAL.md "Coding tools".

## v1.3.97 - 2026-11-02

- **Expert helper: catch the VRAM tier up between requests** (#24). v1.3.96's `PROMOTE` brought the Prefill back
  (+7%) but cost Decode (-6 to -10%) on two RTX PRO cards, because the promotions ran during Decode. New opt-in
  `STRATA_GLM_EXPERT_HELPER_RESYNC=N` (default 0): after a helper decode, once `DONE` is out, up to N of the hottest
  RAM-held experts are promoted into VRAM (spares refilled from the coldest residents). Decode is untouched; the next
  prompt starts with a VRAM tier that followed the conversation. One RTX 5090 (same-GPU helper): answers normal,
  helper vs exact reference RMS 0.022 (CPU lane 0.023), 50-192 promotions in 0.2-0.5 s; the two-GPU effect is to be
  measured in #24.

## v1.3.96 - 2026-11-02

- **Expert helper: optional promotion of hot helper experts** (#24). With the helper on, its experts were never
  promoted into primary VRAM, so Decode promotions fell from 2.2-2.5 to 0.3-0.5 per token and the following prompt
  ran about 10% slower (16K prompt: ~2,950-3,030 tok/s off vs ~2,700-2,720 on, after a Decode). New opt-in
  `STRATA_GLM_EXPERT_HELPER_PROMOTE=N` (default 0, unchanged behaviour): a helper-owned expert whose route count
  reaches N is fetched into a free VRAM spare instead, at most one per route. Checked on one RTX 5090 (same-GPU
  helper): answers normal, helper vs exact reference RMS 0.018 (CPU lane 0.020), no Prefill slowdown. The effect on
  two GPUs is still to be measured in #24.

## v1.3.95 - 2026-11-02

- **Expert helper check: RMS and an exact reference** (#24). `STRATA_GLM_EXPERT_HELPER_CHECK=1` printed only the
  worst column's largest difference, which grows with the number of columns checked (0.034 at 2K columns, 0.056 at
  20K in the #24 report). It now also prints the RMS difference against the CPU lane, and on every 256th column an
  exact float reference (dequantized weights, float activations) with the helper's and the CPU lane's distance to it.
  On one RTX 5090: helper vs CPU RMS 1e-4, and both 0.022 RMS from the exact result (worst column 0.026 both) - the
  helper's difference is ordinary quantized arithmetic. Debug output only; no change to decoding.

## v1.3.94 - 2026-11-02

The second-GPU expert helper also works with the DSpark drafter, and the V4.1 guide names a pick for 32 GB + 96 GB.

- **Expert helper with DSpark** (#24, item 1). `STRATA_GLM_EXPERT_HELPER` was turned off under speculative decoding,
  so a second GPU added nothing to DSpark decode. Now a verify window's helper-owned experts go to the helper GPU in one
  call for all the window's columns while the CPU lane computes the rest at the same time; a helper error recomputes
  the whole window on the CPU. Layer graphs still turn it off. Debug: `STRATA_GLM_EXPERT_HELPER_SAME_GPU=1` puts the
  helper on the primary GPU (a correctness check on one GPU), `STRATA_GLM_EXPERT_HELPER_CHECK=1` compares every
  helper-served window with the CPU's answer. [docs/EXPERT_HELPER.md](docs/EXPERT_HELPER.md)
- **docs/deepseek41: 32 GB GPU + 96 GB RAM -> UD-IQ1_M.** Real-use numbers against UD-IQ2_XXS (harder graded tasks
  10/10 both, decode 52.5 vs 39.2 tok/s, 32K prompt 1,020 vs 833 tok/s) and `--uncensor` on UD-IQ1_M (refusals
  92% -> 0%, MMLU 90% -> 90%, KL 0.018).

Checked: CUDA build; unsloth V4.1 UD-IQ2_XXS + DSpark on one RTX 5090 with the helper on the same GPU and the check on:
7,336 window columns through the helper, no fallback, largest difference from the CPU 3.8% of the largest value (the
GPU vs CPU expert arithmetic; a mixed-up column would be ~100%), answers normal. The speed on two GPUs is for #24's
reporter to measure; with the helper unset nothing changes.

## v1.3.93 - 2026-11-02

DeepSeek V4.1 reads images (a contributed change).

- **DeepSeek V4.1 image input** (PR #28, thanks @rS-alonewolf). With ISTA-DASLab's V4.1 GSQ-RCO mmproj, image positions
  pick their experts with the image router bias (`exp_probs_b_vl`) and add no Engram, as llama.cpp does; the server
  expands V4.1's image placeholder. The `vision` entry is written by hand (setup does not install it for V4.1), and
  `STRATA_GLM_VL_BIAS` names the bias file (or `exp_probs_b_vl.f32` beside the pack, which `tools/iq_pack.py` now
  writes). Without the bias the model starts and image requests are refused. Text-only requests are unchanged.
  How to set it up: [docs/SETTINGS.md](docs/SETTINGS.md#images-on-deepseek-v41).

Checked: CUDA build; unsloth V4.1 UD-IQ2_XXS without images on an RTX 5090 (TAIL_SKIP, affinity, DSpark), alternated
with v1.3.92 twice each: swe-bench 3 tasks 50.1 / 50.0 tok/s (v1.3.92) vs 52.2 / 51.0, answers normal; the serve and
tools tests.

## v1.3.92 - 2026-11-02

Qwen3.5-MoE models with a NextN drafter (Ornith-1.5-122B, Qwen3.5-122B, Qwen3.8-35B-A3B) no longer crash at the
first token.

- **qwen35moe NextN drafter: a crash at the first draft** (since v1.3.87). The verify-window row prefetch added for
  Qwen3.8-Flash-Next (qwen4exp) read its token history on every qwen35 model, but the history is kept only on
  qwen4exp; on the others the empty list was read and the engine stopped with a segmentation fault right after the
  first token. The history is now read only where the prefetch runs. Qwen3.8-Flash-Next is unchanged.
- **Qwen3.8-35B-A3B Distill** (empero-ai Q4_K_M, 21.7 GB) runs: RTX 5090, swe-bench 3 tasks 399 tok/s with its NextN
  drafter (85% of drafts accepted); VRAM capped at 16 GB 297 tok/s. Listed in the README's model table.

Checked: CUDA build, Qwen3.8-35B-A3B Q4_K_M on an RTX 5090 (32 GB and 16 GB VRAM, a Japanese answer, swe-bench 3
tasks), the serve and tools tests.

## v1.3.91 - 2026-11-01

Qwen3.8-Flash-Next from unsloth's UD files reads the prompt in batches again; two contributed fixes.

- **unsloth Qwen3.8 UD files: the prompt path** (issue #25, thanks @LarsDrakblod). unsloth keeps the GDN layers'
  `ssm_alpha` / `ssm_beta` rows F32 (ISTA's files have them BF16); the prompt path's weight check refused F32, so every
  prompt was read token by token. The GEMM already widens F32 rows to FP16, so the check now lets them through on
  qwen35 / qwen4exp. unsloth UD-IQ1_S, RTX 5090 + Radeon 8060S lane, the same 8K / 32K prompts:
  8K 90 -> 2,373 tok/s, 32K 90 -> 3,165 tok/s (32K: 6 min -> 10 s to the first token); the needle found in both.
- **`--uncensor` and `STRATA_GLM_ABL` both set: an error** instead of one silently replacing the other; deferral
  (`STRATA_GLM_DEFER`) stays off while an ABL2 edit is loaded (PR #26, thanks @rS-alonewolf).
- **`LOGPOS`** (opt-in, `STRATA_GLM_LOGPOS=<new file>`): the engine command writes each position's target and top-k
  log probabilities, for comparing quants and edits position by position; `STRATA_GLM_LOGPOS_PREFILL=1` scores
  through the prompt path on a single-GPU DeepSeek V4.1 (PR #27, thanks @rS-alonewolf). Off by default.

Checked: CUDA build, the serve and tools tests, the engine's CPU tests (those needing a local model pack skipped).

## v1.3.90 - 2026-11-01

A malformed tool call no longer fails the request; a Q5_K dense recipe for DeepSeek V4.1 UD-IQ2_XXS.

- **A malformed tool call comes back as text.** A call with an unclosed `<parameter=` tag, or a DeepSeek DSML block
  that does not parse, raised inside the streaming parser and ended the request with an error; small quants and the
  uncensor edit make such output more likely. Now the block is returned as ordinary text (a call already announced
  while streaming is closed as scanned). A regression test covers the tag whole and in pieces, streamed or not.
- **docs/deepseek41: UD-IQ2_XXS with Q5_K dense** (opt-in, recommended on a 32 GB card): the layers' Q8_0 / Q6_K
  projections re-quantized to Q5_K as a 4.4 GB overlay (283 tensors, 6.26 -> 4.36 GB), the 1.9 GB going to the VRAM
  tier. RTX 5090 + Radeon 8060S lane, the everyday settings + DSpark, swe-bench 3 tasks alternated 4 times:
  47.5 -> 50.5 tok/s (+6%); 8 held-out texts with exact routing: KL 0.1420 -> 0.1456. Three copy-paste commands.

Checked: the serve tests (206) and the tools tests. Engine code is unchanged from v1.3.89.

## v1.3.89 - 2026-11-01

DeepSeek V4.1 Flash 1017 with the DSpark drafter and an iGPU lane: the lane takes a verify window's columns in one
call. RTX 5090 (PCIe Gen4 x4) + Radeon 8060S lane, unsloth UD-IQ2_XXS, the everyday settings + DSpark, swe-bench 3
tasks, the v1.3.88 and v1.3.89 builds alternated 4 times each:

| | v1.3.88 | v1.3.89 |
| --- | ---: | ---: |
| swe-bench decode | 46.3-50.0 tok/s (mean 48.6) | 49.8-53.0 tok/s (mean 51.0) |
| the lane, an expert | 60-62 us | 54-57 us |
| a token, the same task | | -3-5% |

- **The iGPU lane computes a window's columns in one call**, each of its experts read once for all the columns that
  route to it (a window's columns share ~20% of their lane experts) instead of a lane call a column. The same bits as
  before (14,000 columns checked against the one-column call, 0 differ); 0 crashes in 8 runs.
  `STRATA_GLM_IGPU_COLS=0` is the old way, `ABYSS_IGPU_COLS_UNION=0` keeps one call without the shared reads.
- **Qwen3.8-Flash-Next decode**: the QSA layers' attention, token by token and in the MTP verify windows, reads its
  cells in place, a window's columns in one launch (the same bits). RTX 5090, 2,051 cells a layer: a 4-column window
  88 -> 24 us; --bench decode about +2.6% (inside the bench's drift). `STRATA_Q4X_QSA_DECODE=0` is the old way; off
  on HIP.
- docs/deepseek41: **keep the iGPU lane on** when the box has one (it is the default): with DSpark, swe-bench 3 tasks
  lane off 37.6-37.9 tok/s, on 46.6-50.5 (+25-33%). The lookahead (`STRATA_GLM_AHEAD`) re-measured on a ~6 GB/s NVMe
  is still slower (47.9-49.3 off, 39.5-46.0 on) and stays off.
- HIP: the lane library (built for the 8060S) carries the new call; the AMD engine build was not built or run on an AMD card for this release.

## v1.3.88 - 2026-11-01

Qwen3.8-Flash-Next reads long prompts much faster: RTX 5090 (PCIe Gen4 x4), ISTA-DASLab GSQ-RCO IQ3_S, the v1.3.87
and v1.3.88 builds alternated (`./abyss.sh --bench --full`, ctx 65536):

| prompt | v1.3.87 | v1.3.88 |
| --- | ---: | ---: |
| 2K tokens | 1061-1120 tok/s | 1145-1202 tok/s (+5%) |
| 8K tokens | 1477-1561 tok/s | 2240-2376 tok/s (+52%) |
| 32K tokens | 1702-1720 tok/s | 3002-3027 tok/s (+76%) |

A 45.5K-token prompt (needle test) 26-29 s -> 14-17 s, the needle found 3 of 3 on both. Decode unchanged; quality KL
0.0022 as before.

- **The prompt's sparse attention (the 12 QSA layers, rows past 2,051 cells) runs 64 rows a launch** instead of a
  gather and an attention launch a row and a layer, each row reading its own selected cells straight from the KV cache,
  one block the six heads of a KV group (one K / V read for six heads). The same bits as before (`qsa_rows_parity`:
  8K / 32K contexts, 4-2,051-cell selections). The indexer's block keys are appended a sub-batch at a time in two
  launches instead of one a token (the same bytes). The stage took 2,000 ms of a 12K-token run, now 346.
  `STRATA_Q4X_QSA_BATCH=0` is the old way; off by default on HIP (it compiles; not run on an AMD card).
- **The delta-net middle (q/k norm, gates, recurrence, output norm, q8_1) runs in one launch** on the token path and
  three in one in the verify windows, the same bits (`gdn_core_parity`). About -0.09 ms a token; the decode speed
  moved within the noise. `STRATA_Q4X_GDN_FUSE=0` is the old way; off by default on HIP.
- **`--bench`'s drafter check no longer calls a near-tie "TOO EARLY"**: when the answers with and without the drafter
  part within the first 12 tokens, the token path scores both tokens after the same start (LOGP); within 1 nat is an
  early near-tie (fine), farther apart is still TOO EARLY. On the 5090 the parts measured 0.01-0.13 nats apart, a
  wrong token 18-28 nats below.
- Not checked on an AI PRO R9700 (not in the PC).

## v1.3.87 - 2026-10-31

Qwen3.8-Flash-Next with its MTP drafter decodes about 12% faster. RTX 5090 (PCIe Gen4 x4) with ISTA-DASLab GSQ-RCO
IQ3_S, ctx 32K, the v1.3.86 and v1.3.87 builds alternated in one session (4 greedy answers of 256 tokens, twice):

| | v1.3.86 | v1.3.87 |
| --- | ---: | ---: |
| `./abyss.sh --bench` decode (3 questions, MTP drafter on) | 116.1 tok/s | 128.5-129.5 tok/s |
| 4 answers, drafter on (mean) | ~116 | ~130 |
| token by token (`GEN spec=0`), the 4 answers' mean | ~106 | ~107 (unchanged) |
| quality check (KL against bench/ref) | 0.0022 | 0.0022 |

- **The MTP verify windows' hyper-connection mixes run in two launches instead of five, with the same bits**, as the
  token path's since v1.3.86 (`hc4_fused_parity` now also checks windows of 1-8 columns byte for byte). The five
  launches read every column's normed streams (40 KB each) once a row and they did not fit in L1: a window's 97 mixes
  took 2.6 ms at 2 columns and 5.5 ms at 5; now 1.8 and 2.6. Drafter on +7.7%. `STRATA_Q4X_HC_FUSE=2` keeps the token
  path fused and the windows on five launches (for A/B); off by default on HIP, as before.
- **The MoE route kernel picks its top-k with the GPU's warp reductions** (NVIDIA, sm_80 and newer) and writes the
  request to the CPU side a thread an entry. The same experts in the same order as before (checked against the old
  selection over 64-512 experts, 1-16 picks, ties, -inf and +-0), so every model's output is unchanged; a route takes
  ~45k -> ~36.5k GPU cycles. Qwen3.8: drafter on and token by token both +2%. Every model routes through this kernel
  (GLM, DeepSeek V4 / V4.1, Ornith, Qwen3.8); HIP keeps the old selection.
- **Qwen3.8 reads a verify window's PLE table rows while the drafter runs**: each window token's 16 rows are
  prefetched into the row cache as soon as the drafter knows the token, so the window waits for its rows 0.1-0.25 ms
  instead of 0.8-1.1 ms (in the engine a 4 KB SSD read takes ~0.3 ms, not 0.1, beside the CPU lane). Drafter on +3.1%.
  `STRATA_Q4X_PLE_PREFETCH=0` turns it off. The window's read no longer starts a thread.
- Other models (the route kernel change), on the 5090 against the v1.3.86 build:
  GLM-5.3-Flash Maya-S-v2 IQ2_XXS (ctx 64K): decode 64.3 / 64.0 tok/s against 64.2, 8K prompt 1087 / 1091 against
  1087, quality KL 0.039-0.040 against 0.049 (the same "slightly off" as v1.3.86's).
  DeepSeek V4.1 UD-IQ2_XXS (ctx 64K, no DSpark): decode 22.9 / 20.7 tok/s against 21.6, 8K prompt 360 / 319 against
  356 (SSD-bound: the second run met a slow SSD spell, 2.7 GB/s), KL 0.0081 / 0.0082 against 0.0080.
  `--bench`'s drafter check sometimes parts at the first tokens on both builds (a near-tie that moves with where the
  experts sit): with expert swaps pinned, V4.1 parted at token 0 in 1 of 3 runs on this build and 1 of 3 on v1.3.86's,
  GLM at token 7 in 2 of 3 here and 1 of 4 on v1.3.86's. The route kernel's whole output (request block, window column
  blocks, canaries) is byte-identical to v1.3.86's in a parity test at k = 6 / 8 / 10 and 1-6 window columns.
- HIP is unchanged by default (it compiles); not checked on an AI PRO R9700 (not in the PC).

## v1.3.86 - 2026-10-31

Qwen3.8-Flash-Next decodes about a third faster. RTX 5090 (PCIe Gen4 x4) with ISTA-DASLab GSQ-RCO IQ3_S, ctx 32K:

| | v1.3.85 | v1.3.86 |
| --- | ---: | ---: |
| `./abyss.sh --bench` decode (3 questions, MTP drafter on) | 87.6 tok/s | 116.1 tok/s |
| 2 prose answers, drafter on (256 tokens, greedy) | ~84 / ~80 | ~114 / ~111 |
| 2 code answers, drafter on | ~88 / ~98 | ~118 / ~128 |
| token by token (`GEN spec=0`), the 4 answers' mean | ~79 | ~106 |
| VRAM hits | 60-77% | 80-94% |
| CPU lane | 217 experts a token (6.0 ms) | 109 (3.1 ms) |
| quality check (KL against bench/ref) | 0.0019 | 0.0022 |

- **A routing profile for Qwen3.8 ships with Abyss** (`data/expert_counts/qwen38-flash-next.txt`: 36 prompts of
  prose, code, math and Japanese, 8.2M routes). Its packs have no profile of their own, so the experts went into VRAM
  in id order (experts 0-249 of every layer). The server now points `STRATA_GLM_PRIOR` at the shipped profile for a
  Qwen3.8 pack (any quant, matched by its tensors) without an `expert_counts.txt`: the experts warm in its order, and
  each layer gets a VRAM share by its routing (205-322 slots instead of 250 each). A pack's own profile still wins.
- **Qwen3.8 swaps experts between RAM and VRAM sooner**: up to 16 moves a token boundary, a swap at 2 x the resident's
  count + 8 (others keep 8 and 4 x + 16, tuned for DeepSeek V4's 8 MB experts; Qwen3.8's are ~2 MB, ~0.3 ms a copy).
  The swap rule alone: ~88 -> ~100 tok/s drafter on; the profile alone ~115; both ~118.
- **Qwen3.8's hyper-connection mixes (97 a token) run in two launches instead of five, with the same bits**
  (`hc4_fused_parity`, `-DSTRATA_PARITY_HC4=ON`, compares every output byte for byte). The mixes take 2.98 -> 2.21 ms a
  token; token by token ~+8%. The verify windows still use the five launches. Off by default on HIP (HIP sums the
  down and inject rows in another order); `STRATA_Q4X_HC_FUSE=0` / `1` switches it.
- The KL moves from 0.0019 to 0.0022 because the CPU now computes other experts than before (CPU and GPU round
  differently), as between two runs. Other models are unchanged: GLM-5.3-Flash Maya-S-v2 on the 5090, decode 64.1
  tok/s, 8K prompt 1090, as the v1.3.85 build (63.2 / 1100). Not checked on an AI PRO R9700 (not in the PC).

## v1.3.85 - 2026-10-31

- `tools/abl_prompts.py --cyber N` and `--extra-harmful FILE [--extra-n N]`: force malware / hacking prompts, or your
  own (one a line, `#` comments, JSON lines with a `"prompt"`), into the build's harmful side, for a kind of request
  still refused after `--abl-build`. Qwen3.8 ISTA IQ3_S: `--cyber 30 --abl-rank 4` took JailbreakBench refusals from
  11.1% to 1.2% (Malware / Hacking 4 of 5 -> 0), math 43 / 50, text KL 0.027-0.057. docs/UNCENSOR: "Adding your own
  prompts".

## v1.3.84 - 2026-10-31

`--abl-build` and `--uncensor` now work on **Qwen3.8-Flash-Next** (qwen4exp, the fast path). Before, the build
measured zeros on that path and its file did nothing.

- The build captures the residual on the fast path (at each layer's entry and after the head mix, as the other models).
- The per-layer embedding (PLE) rows are edited as a residual write on the token path, the prompt path and the verify
  window, as V4.1's Engram. Off without a file; with a file, `"uncensor": false` per request still gives the unedited
  model.
- ISTA-DASLab GSQ-RCO IQ3_S on the RTX 5090, layers 39+43+36, rank 3 (31 KB): harmful check answers refusing 23 -> 3
  of 24. Capability set (120 items, greedy) with the edit vs without: math 45/50 vs 42/50, code 30/30, Japanese 10/10,
  multiple choice 20/20 on both, MMLU-500 84.4% vs 84.8% (McNemar p 0.75). A full comparison with downloaded
  uncensored releases is still running.

## v1.3.83 - 2026-10-31

Speculative decoding on CUDA gave wrong answers since v1.3.74. Fixed. With Qwen3.8-Flash-Next's MTP drafter on an RTX
5090 (ISTA IQ3_S), 120 capability items + 30 everyday tasks, greedy: **math 3/50 -> 43/50** (drafter off: 43/50),
code 30/30, looping answers 2 of 130 (off: 3), **100.4 tok/s against 72.0 with the drafter off**.

- **The route kernel wrote past a plan array and zeroed the verify window's expert weights.** v1.3.74 let it clear up
  to 16 entries of `fetch_src`, which holds max(8, k); in a window column's block `plan_w` comes right after it, so
  every window column on CUDA ran without its routed experts (only the shared expert and the CPU lane's share). The
  token path's padding hid it there. This hit every model's windows: the Qwen3.8 MTP drafter, DeepSeek V4.1 with
  DSpark (its answers parted from the no-draft ones at token 2-6, now at 16 or later or not at all), and the n-gram
  windows. Not checked on HIP (no AMD card in the PC right now).
- **Qwen3.8's batched windows: one scratch slot set a column** (up to 6 columns, as V4.1's). Columns 3-5 shared a
  set, so a fetch for one could overwrite another's experts before the batched launch read them. Any model's batched
  launch now needs every column in its own set.
- **Qwen3.8 past 2,051 cells: a rejected window column no longer leaves the attention indexer's key tail changed**
  (the tail is put back and the kept columns' keys added again).
- `./abyss.sh --bench` has a **drafter check**: the first answer again token by token, and where it parts
  ([docs/BENCH.md](docs/BENCH.md#the-drafter-check)). Over the `--serve` wire, `GEN ... spec=0` asks one answer
  without speculative decoding; `tools/mtp_greedy_check.py` compares many.

## v1.3.82 - 2026-10-31

Small VRAM (issue #23: an RTX A2000 Laptop 8 GB + 64 GB RAM, PCIe Gen4 x8), and CUDA's VRAM reserve on big cards.
Checked on an RTX 5090 given the reporter's pool (`STRATA_GLM_POOL_GB`): Ornith-1.5-122B IQ3_XXS-B with a 1.45 GB
pool reads a prompt at **356 tok/s (2K) / 347 (8K) instead of 46** (token by token), decode 45.5 tok/s, KL 0.0073
against a 16 GB run either way; GLM-5.3-Flash Maya-S-v2 with a 1.2 GB pool (4 slots a layer) **starts** where it was
refused, decode 9.1 tok/s (SSD-bound), KL 0.039 (a 32 GB run: 0.036-0.044). Nothing changes on a 32 GB card's
GLM-5.3-Flash run (decode 64.5 / 64.6 tok/s, 8K prompt 1113 / 1105, no new log lines). One page for all of it:
[docs/SMALL-VRAM.md](docs/SMALL-VRAM.md) ([日本語](docs/SMALL-VRAM.ja.md)).

- **CUDA keeps 1.5 GB of VRAM free beside the expert pool on cards over 12 GB** (`STRATA_GLM_RESERVE_MB`, as HIP
  since v1.3.68; 700 MB before). An RTX 5090 running DeepSeek V4.1 UD-IQ2_XXS at `--max-context 65536` ran out of
  VRAM: `--bench` stopped in the prompt attention (`dsv4_fast attend: out of memory`) and a coding run with the
  DSpark drafter in its MMQ buffers. With 1.5 GB: `--bench` decode 23.1 tok/s, 8K prompt 357, KL 0.0086, and 8
  coding tasks with DSpark at 64.9 tok/s, no out-of-memory. GLM-5.3-Flash on the 5090 loses 3 pool slots of 78 (decode
  64.1 tok/s, 8K prompt 1099: within the run-to-run spread). A card of 12 GB or less keeps 700 MB: its pool is a few
  slots a layer (below).

- **The expert pool may hold fewer slots a layer than a route** (GLM-5.3-Flash / Ornith: 8). The floor is now the
  spares and one resident (4; `STRATA_GLM_POOL_FLOOR`): a miss lands in a spare or its own scratch slot and the CPU
  lane computes its share from RAM, none of which needs the route to fit - the reporter ran 6 of 8 that way, KL 0
  against the engine's own reference. The refusal below the floor says how many MB are short for the floor and for
  a whole route, and what frees them (`--max-context`, `--kv q4_0`, the IQ4_XS dense pack); a pool between the two
  says so once at start. The expert-count slot split no longer asks a layer for more slots than the pool has.
- **Prompts in chunks on a pool that could lend none**: the prompt path used to leave every layer a route, the
  spares and 2 (13 slots), so a pool of 9 (Ornith-1.5-122B IQ3_XXS-B on 8 GB) read the prompt token by token at
  16 tok/s. Such a pool now keeps 4 slots a layer while a prompt runs (`STRATA_GLM_PREFILL_KEEP`) and lends the
  rest - ~800 MB on Ornith, chunks of ~2,000 tokens; the decode's misses refill the tail after the prompt. The
  "can lend no prompt chunk" line now says what the smallest chunk needs and what the pool can lend. Measured on
  the 5090 with the reporter's pool (8 slots a layer, chunks of 768): 46 -> 356 tok/s. A pool at the floor (4) has
  nothing to lend and still reads token by token.
- **The CPU lane takes every RAM-tier expert when it is much faster than the link** (`STRATA_GLM_LANE_LEAN`, 4x):
  the measured split kept 1 of 8 on the link at 16.8 tok/s where the `--deep` sweep's share 0 ran 18.5 (both lanes
  read the same DRAM; the link copy sits on the GPU's stream). The lean takes effect once the pool has settled (the
  `:settle` switch of v1.3.70, automatically) and steps back when the VRAM hits fall, so a prompt's misses still
  refill the pool first (issue #14). Cards whose split already sends every expert to the CPU (Gen4 x4 / OCuLink)
  and cards whose link is close to the CPU (an R9700 on Gen5 x16, 0.311 vs 0.499 ms) are unchanged.
- **bench/ref**: a quality reference for Ornith-1.5-122B IQ3_XXS-B (zephel01's 16G64G quant), so `--bench` checks it.
- **Docs**: GLM-5.3-Flash Maya-S-v2 on an 8 GB card with its dense tensors at IQ4_XS (`tools/requant_dense.py
  --from=q6_k`: which tensors, 5.6 -> 3.6 GiB, the pack and config lines), in docs/SMALL-VRAM.md (EN + JA).

## v1.3.81 - 2026-10-30

- `/health` answers **503** (with `Retry-After: 5`) while the model loads, the body still `"status": "loading"` and how
  far: a client that reads 200 as "ready" (a llama-swap health check, a script's wait loop) now waits for the engine.
  Abyss Terminal reads the 503's body and shows the loading progress as before. 200 once the engine is ready, as
  before v1.3.80.

## v1.3.80 - 2026-10-30

Not yet run on a GPU: the engine's new STAT / INFO fields and the early bind pass the HIP compiler's syntax check and
the host tests (serve 204, tools 263, Terminal 51); the live check on an engine (R9700 / RTX 5090) follows. `/health`
answers 200 with `"status": "loading"` while the model loads (503 from v1.3.81).

**Abyss Terminal (phase 1): `./abyss.sh --terminal` watches and runs the server from a terminal - this PC's or
another's - and closing it leaves the model serving ([MANUAL](docs/MANUAL.md#abyss-terminal-abysssh---terminal)).**

- Eight views: Overview (decode and prompt tok/s in big, where a token's time goes as one bar with `--bench`'s verdict
  and advice, GPU / VRAM / temperature / power / PCIe while working / CPU / each SSD of a mirror, context, experts in
  VRAM, the RAM tier, RAM with swap and memory pressure, the drafter, every card with its role, the last requests),
  Speed, Memory, Requests, Hardware, Logs, Connect, Models (start / stop / switch a config, run `--bench`).
- Two Overview layouts, `l` or `--layout speed|devices`, remembered per user: Speed (the big numbers and tiles) and
  Devices (every GPU, the CPU and every drive in a panel of its own, a grid that wraps to 10 cards; the default for a
  config with 3+ cards until one is chosen).
- Several GPUs as the usual case: per card the layers and expert pool of a layer split (from the engine log), power
  and PCIe against the card's own limit and max (a 5090 + 3090 + V100 box shows each), the busiest starred, a card
  whose link dropped or sits under half the others' (an x1 riser) in pink with a banner; any number of drives with
  their share of the expert reads; at 80x24 one summary line plus the cards that matter.
- The server it starts runs detached (PID file, output beside the config); quit asks keep serving or stop. A stop is
  `POST /api/shutdown`, else Ctrl+C to its process group.
- Remote: `--url` with `--key-env NAME` (the key read from that variable, never stored), read-only, a warning for a key
  over plain http. `--plain` (no Textual), `--once`, `--json`, `--demo <scenario>` (recorded readings, no server).
- `--bench`'s bottleneck rules and advice moved to `tools/bench_rules.py`, which both use (the bench's output is
  unchanged). A value not reported is `--`, never 0; the live per-token ms wait for the engine's next STAT keys
  (phase 2) and come from the engine log on this PC until then.

**Server side of Abyss Terminal (phase 1.5): `/metrics` names the run and reads the whole machine, and
`POST /api/shutdown` stops a runaway engine from another program ([MANUAL](docs/MANUAL.md#using-it)).**

- `POST /api/shutdown` (JSON body, `{"force": true}` optional): the request in progress is cut, an engine that does
  not stop it within `STRATA_SHUTDOWN_WAIT_S` (15 s) is killed, then the server exits. Allowed with the `api_key`, or
  from this PC (loopback) when there is none; never from a foreign web page; `"allow_shutdown": false` turns it off.
  Over Tailscale set an `api_key` (behind `tailscale serve` every client looks like loopback).
- AMD PCIe link: the narrowest link up to the root port, as `--bench` reports it - an AI PRO R9700 on OCuLink now reads
  Gen4 x4 (it read the card's internal Gen5 x16). AMD's PCIe MB/s stays empty: RDNA 3/4 has no counter (amd-smi says
  N/A too).
- GPUs are read through backends tried in order per card, each filling what the ones before left empty, with
  `source` naming them: NVML, else `nvidia-smi`; AMD sysfs + the binary `gpu_metrics` table (throttle reasons,
  junction / memory temperatures, an APU's RAM traffic), else `amd-smi` / `rocm-smi`; Windows' GPU performance
  counters as the last resort. `hardware.gpus` lists one card too, with its `role` (`main` / `split` / `helper` /
  `igpu`, the iGPU lane's Radeon); the `gpu_*` totals and the stall watchdog count only the model's cards. New per
  card: `clock_mhz`, `mem_clock_mhz`, `temp_junction`, `temp_mem`, `throttle`, `pcie_width_max`, `name`.
- CPU (`serve/telemetry_cpu.py`): load and clock per core, clusters (cpufreq policies: big.LITTLE, a Ryzen's CCDs),
  frequency driver / governor / EPP, temperature (k10temp, coretemp, Arm thermal zones), power (RAPL, amd_energy,
  hwmon, an AMD APU's power table - RAPL is root-only on most distributions), Intel throttle counts, and the
  instruction sets the CPU lane uses (AVX-512 / VBMI / AVX-VNNI, NEON / SVE).
- `hardware.drives`: each model / `STRATA_GLM_MIRROR` drive's own MB/s (Linux); swap, page cache and memory pressure
  (PSI).
- `engine.display_name` / `quant` / `config` / `backend`; drafts accepted / offered per request and in `totals`;
  `tiers.history` carries every numeric STAT key (keys a newer engine adds get their series).
- A value that cannot be read is `null` (shown as `--`), never 0.

**Abyss Terminal phase 2: the token's time live from the engine, a server that answers while it loads, the engine log
over HTTP.** The engine change is printf of counters it already keeps (STAT every 8 tokens, INFO once, PP, DONE);
not yet run on a GPU here (the R9700 was busy): the syntax is checked for HIP, the parsers against the lines.

- Engine: `STAT` carries `disk_ms disk_waits miss_ms lane lane_ms tail_skip` (the "glm stat" line's per-token numbers
  while the answer is written), `mirror_mb0 / mirror_mb1` (the mirror's bytes per drive), a window over the last ~64
  tokens (`w_ms_tok w_disk_ms w_lane_ms`) and the drafter's `spec_acc spec_offered spec_rounds`; `INFO` adds
  `lane=cpu|igpu|exl3|off drafter=mtp|nextn|dspark|none expert_mib tail_skip defer mirror helper`; `PP` the reused
  tokens and the prompt's SSD wait so far; `DONE` an 11th column, the verify steps. Older engines' shorter lines are
  read as before.
- Server: the port is bound before the engine starts - `GET /health` answers `status: "loading"` with `load`
  (stage, text, percent and GB of the warm-up, elapsed seconds; the same under `reloading` during a context change),
  everything else 503 + `Retry-After: 15` until the model is ready; one listening socket for the whole life.
  `GET /api/log?since=<offset>&max=<bytes>` (the key needed) sends the engine log's tail by byte offset, whole lines,
  the API key's values masked. `/metrics`: `requests[].spec_rounds`, `live.prompt_reused / prompt_disk_ms`.
- Terminal: the Token time tile and the Speed view show the live window while an answer is written (`live · last ~64
  tokens`), the last answer's final STAT when idle, the engine log for older engines; the lane's kind from INFO and
  its estimated GB/s; the mirror's split as the engine counts it; the drafter's live acceptance and tokens a verify
  step; the prompt's reused tokens and SSD wait while reading; a remote server's loading progress; its engine log
  over `/api/log` (Logs and the per-request breakdown work remotely). `--demo starting`. Tests for every new field
  and for engines and servers without them (`serve/test_dashboard.py`, `tools/test_abyss_terminal.py`).

## v1.3.79 - 2026-10-30

**Two items of the 2026-10-30 Strata/Maya review (no GPU needed; the ideas are Maya #626 and #419, the code is
Abyss's own).** Host-side changes only (the server's parser and the setup's calibration store); the engine is the
same as v1.3.78. Not yet seen on hardware: the PCIe link as an RTX 5090 on OCuLink reports it (this weekend).

- Streamed tool calls: a call's body was one growing string and every new piece searched it from the start for the
  end tag (and the streamed value's end), so an agent's Write of a 200 KB file cost about a second of CPU at 8
  characters a piece, growing with the square of the length. The body is kept as pieces, the end tag is looked for
  in the new piece plus the tail a tag split across pieces needs, and the streaming scanner consumes what it has
  reported: 20-100x faster on the 200 KB case, the events byte for byte the same (checked against the old parser on
  7,680 chunkings of 24 texts in every form - GLM, Qwen, DSML V4 and V4.1, quoted and unterminated calls).
- The server's connections set `TCP_NODELAY`: a stream's one-token SSE pieces no longer wait for the delayed ACK of the
  piece before (up to 40 ms each on a slow link).
- `--calibrate`'s store (`~/.config/project-maya/calibration.json`) keys its results by the GPU's PCIe link (what the
  card and its slot can do together) and the driver version too: a card moved between an x16 slot and an OCuLink x4,
  or a driver update, used to reuse the tuning measured on the other. An older store is read and its entries are
  stale: not used, and the setup says once, in one line, what the saved tuning was measured on, what it is now, and
  that `./abyss.sh --calibrate` measures again. The nearest-context lookup still works on the same slot and driver.

## v1.3.78 - 2026-10-30

**Bug-fix pack (the 2026-10-30 review's week-1 items, no GPU needed): a prompt-path out-of-range read, the server's
engine stop paths, waits with limits, the SSD mirror's copy check, bounds on the memory knobs, and the docs' stale
"not yet" lines.** Checked on the AI PRO R9700 (HIP): `./abyss.sh --bench` matches the known-good runs
(DeepSeek V4.1 UD-IQ2_XXS KL 0.0036, Ornith-1.5-122B UD-Q4_K_XL 0.0058; GLM-5.3-Flash Maya-S-v2 0.0316, the same
"slightly off" as v1.3.69's 0.0337) at the usual speeds; a 32,768-token V4.1 prompt (583 tok/s) with the mirror on a
second SSD (43.7% of the reads from it, decode 22.3 tok/s); Qwen3.8 on the CLI with `--max-context 512` stops with
"the sequence exceeds max_ctx" at the end, no out-of-range write. Not checked here: the RTX 5090 (CUDA) and the RDNA
sibling chips (no card).

- Prompt path: the MMQ row-id table (`iota`) is allocated and filled 512 entries past `T * n_exp_used`. `mul_mat_q`
  loads a whole tile of ids before it checks the row bounds, so the last tile read past the table - a long prompt's
  (or a split's) "illegal memory access", an out-of-range read under compute-sanitizer (Maya #645's `IDS_PAD`, the same idea).
- Qwen3.5 / Qwen3.8 drafters: the chain of draft steps stops where the context ends (`draft_kmax`); it wrote KV rows
  past `--max-context` when the context was nearly full (the server's margin of 8 hid it, the CLI had none). DSpark
  keeps its rows in a ring and was not affected.
- DeepSeek V4.1 Engram: a failed background row read fails its own token (the step ends with the error) and is then
  forgotten; before, the flag stayed set and every later V4.1 request failed with it, after one transient EIO.
- `STRATA_GLM_MIRROR`: a copy is accepted after its size, first and last MiB **and 32 blocks of 256 KiB spread over
  the file** match (~10 MiB a shard; a copy that stopped part way, or a file only fallocated to the size, passed the old
  head/tail check and `read_slice` then returned other bytes). A read interrupted by a signal is done again instead of
  turning the mirror off for the run. Reads that leave the O_DIRECT path are counted and reported with the mirror's
  timing line. The file layer is `src/core/shard_io.cpp` now, with a host-only test (`tools/test_shard_io.py`).
- Numbers from the environment: `env_num` (include/strata/core/knobs.hpp) reads them - a value that is not a number
  (`1,0`, `50s`) gives the default and a line, one outside its range is clamped and said. `STRATA_GLM_RAM_FRAC` is held
  to 0.05..0.95 on a discrete card (1.0 lifted the cap: the thrash case); `STRATA_GLM_RESERVE_MB` / `POOL_GB` / `VRAM_GB`
  cannot go negative; `STRATA_DS41_ENGRAM_THREADS` is bounded at 64, `_CACHE_MB` at 64 GB; `STRATA_WATCHDOG_S` with a
  typo keeps its default instead of turning the watchdog off; `STRATA_GLM_RAM_HEADROOM_GB` has one default in one place
  (6 GB, 16 with unified memory; the two sizing sites had their own).
- Server (`serve/server.py`): `StrataEngine.stop` was defined twice and the later one (STOP the request) hid the first
  (QUIT, kill, wait for the GPU memory), so a context change from the dashboard killed the engine outright and a
  conversation kept with `STRATA_GLM_SLOT_KEEP` was lost; a restart now asks QUIT first (up to `STRATA_ENGINE_QUIT_S`).
  Waits have limits with a line that says which: the start's READY (`STRATA_ENGINE_START_S`, 30 min), a stopped
  request's drain to DONE (`STRATA_ENGINE_DRAIN_S`, 120 s of silence; the stall watchdog applies there too), the image
  encoder's start and each picture (`STRATA_VISION_START_S` / `_ENCODE_S`, 600 / 120 s). The config's `"env"`
  `STRATA_GLM_THINK_RESERVE` / `STRATA_ENGINE_WRAP_S` / `STRATA_ENGINE_QUIT_S` reach the server (MANUAL listed
  THINK_RESERVE as a config setting; they went to the engine only), and every server-side number is checked at start
  instead of a traceback at shutdown. `GET /status` without the configured API key shows `busy` / `queued` only: the
  tail of the text being generated, the prompt's size and the tool being called need the key (they went out to anyone
  on the network with `host: 0.0.0.0`).
- About > Updates: a zip install (no git origin) looked at Project Maya's releases; the fallback is zephel01/Abyss, as
  are the watchdog's report line and the setup screen's link.
- AMD: the RDNA sibling chips - RX 7800 XT / 7700 XT (gfx1101), RX 7600 (gfx1102), Radeon 890M (gfx1150), RX 9060
  (gfx1200) - take their family's expert kernels (they fell back to the legacy ones, 20-30% slower a call, the same
  sums; the device guards already named them) and setup builds for the one it finds next to the three validated
  targets. Not validated on a real card: please report.
- Tests (CPU only, in CI): the fake-engine tests (`serve/test_engine_process.py`: QUIT on restart, an ignored QUIT, the
  drain and start limits, a context reload, the vision limit, `/status` with and without the key, the env numbers),
  `tools/test_shard_io.py`, `tools/test_knobs.py` (the env table, `draft_kmax`), and a docs lint
  (`tools/test_docs_env.py`): every setting the code reads is in MANUAL / SETTINGS or on `tools/env_undocumented.txt`
  (237 debug and experimental names today - the list only shrinks), EN and JA name the same settings and config keys,
  every config key is in SETTINGS.
- Docs: MANUAL / README / docs/deepseek41 no longer say V4.1 has no speculative decoding (DSpark, v1.3.53) or that its
  prompt attention runs a token at a time (batched in v1.3.60); the swe-bench "first 35 of 60" rows say they are a
  partial v1.3.31 run with the full run still owed; the server's settings (`STRATA_ENGINE_STALL_S` / `_WRAP_S` /
  `_QUIT_S`, `STRATA_HTTP_BACKLOG`, `STRATA_MAX_BODY_MIB`) and the new limits are in MANUAL's table; SETTINGS names
  `installer` and vision `threads`; docs/amd lists the sibling Radeons.
- Not done from the review's list (reasons): `tail_skip_disk` before the 90% early return - with the tail skip off
  there is nothing starved, so a RAM fill default of 0 is right; DSpark's drafter cannot overrun (a ring of 256 rows).

## v1.3.77 - 2026-10-29

**Two SSDs without a RAID: copy the model's shards to a second NVMe and `STRATA_GLM_MIRROR=<folder>` reads every
expert from whichever drive will finish first ([docs/SSD2](docs/SSD2.md), 日本語: [SSD2.ja.md](docs/SSD2.ja.md)).**
For PCs that cannot take more RAM but have a free M.2 slot.

DeepSeek V4.1 Flash 1017 unsloth UD-IQ2_XXS, AI PRO R9700 + the iGPU lane, drive 1 a 6.2 GB/s internal NVMe, drive 2
an NVMe in a USB4 enclosure (3.5 GB/s); medians of 2 sequences x 3 rounds, one and two drives alternating:

| GPU + RAM | a token (1 → 2 drives) | SSD wait a token | read from drive 2 |
| --- | --- | --- | --- |
| 32 GB + 96 GB | 51.4 → 49.2 ms (+4.5%) | 19.7 → 15.7 ms (−20%) | 37-45% |
| 32 GB + 64 GB | 71.9 → 59.3 ms (+21%) | 27.9 → 22.2 ms (−20%) | 38-45% |
| 16 GB + 64 GB | 92.0 → 77.7 ms (+18%) | 42.8 → 34.0 ms (−21%) | 39-47% |

- Each read picks the drive by (reads in flight + 1) / its recent speed, measured again on every read; one read in 32
  goes to the other drive so a drive that looked slow once is measured again (without it one run read 0.0% from the
  mirror). The start-up fill of RAM and VRAM reads from both too (5.2 → 6.9 GB/s).
- A copy is used only when its name, size and first and last MiB match; a failed read from it is read again from the
  first drive and the mirror is then left out. The output does not change. Linux (O_DIRECT reads).
- `STRATA_GLM_DISK_LANE=1` is slower with it (and without it) on this PC: do not combine them.
- As far as we checked (Strata v0.2.7.1, Project Maya v1.1.36, llama.cpp, ik_llama.cpp, KTransformers), no other
  engine reads the same file from two SSDs while answering; Maya's `MAYA_DS4_LOAD_INTERLEAVE` speeds up the start-up
  copy of shards split over two drives.

**DeepSeek V4.1: unsloth's re-upload of 2026-10-28 measured** (revision `85f81fb970add013033f25e94006713ca2c0aaf2`;
[docs/deepseek41](docs/deepseek41/README.md#ggufs-that-load)):

| file | size | KL (old file) | swe-bench 8 tasks, 32 GB + 96 GB / 32 GB + 64 GB |
| --- | ---: | --- | --- |
| UD-IQ2_XXS - the pick for quality | 300 GB | 0.141 (0.188) | 33.9 / 29.5 tok/s |
| UD-IQ1_M - the pick for speed | 250 GB | 0.199 (0.270) | 40.6 / 30.5 tok/s |
| UD-IQ1_S - runs, not recommended | 233 GB | 0.257 (0.36) | - |
| ISTA-DASLab GSQ-RCO IQ2_XXS (new layout) - runs, not recommended | 138 GB + Engram | 0.315 | - |

swe-bench rows: tail skip 4 + disk, affinity 0.08, the DSpark drafter (threshold 0.6), iGPU lane off.
`./abyss.sh --bench`'s quality check has references for the new UD-IQ2_XXS and UD-IQ1_M (the re-upload is 55 bytes
smaller, so the old UD-IQ2_XXS reference skipped the check on new files; it stays for the old files as
`*.old1020.json`).

## v1.3.76 - 2026-10-28

**Qwen3.8-Flash-Next: the popular ISTA-DASLab and unsloth GGUFs on the fast path, as beta - which file fits which PC:
[docs/qwen38](docs/qwen38/README.md#other-ggufs-beta) (日本語: [README.ja.md](docs/qwen38/README.ja.md)).**

| File | Resident | vs Q8_0 (KL / same top) | Abyss vs llama.cpp (KL) | R9700, prose / code |
| --- | ---: | --- | --- | --- |
| ISTA-DASLab GSQ-RCO IQ3_XXS | 47.0 GB | 0.398 / 71.6% | 0.019-0.022 | 66 / 84 tok/s |
| ISTA-DASLab GSQ-RCO IQ3_S | 54.8 GB | 0.282 / 76.5% | 0.026 | 51 / 77 tok/s |
| unsloth UD-IQ4_XS | 64.9 GB | 0.191 / 80.4% | 0.038-0.043 | 57 / 74 tok/s |
| unsloth UD-Q4_K_XL | 82.5 GB | 0.100 / 86.4% | 0.029-0.037 | 55 / 71 tok/s |

- New in the engine: Q2_0, Q5_1 and Q8_0 expert rows; IQ4_XS / Q5_1 / Q2_0 dense rows in the verify window; Q5_1 on
  the prompt path; BF16 hyper-connection, `ssm_alpha` / `ssm_beta` and PLE key / value rows, and F32-widened injects
  on the prompt path (ISTA keeps those in BF16).
- Beta: each file was checked on one PC only (correctness against llama.cpp on the same file, a short speed run with
  the MTP drafter, and 16 GB + 64 GB / 24 GB + 64 GB caps). `./abyss.sh --bench` on these files ends with a request to
  post the report (`tools/bench_ref.py --beta` marks a reference so); the bench issue template asks for the file's
  folder.
- Capped to 16 GB of VRAM + a 46 GB RAM tier (ISTA) or 24 GB + 46 GB (UD-IQ4_XS) there were no SSD reads and prose
  stayed at 45-61 tok/s, code 54-77 on this PC - which has an iGPU lane for the RAM-tier experts; without one expect less.
- Other models: V4 gives bit-identical token-path logits to v1.3.75.

## v1.3.75 - 2026-10-28

**An opt-in second-GPU expert helper for DeepSeek V4.1's decode on CUDA (PR #22 by tjm8874, following #21):
[docs/EXPERT_HELPER.md](docs/EXPERT_HELPER.md).**

- `STRATA_GLM_EXPERT_HELPER=<gpu>` keeps a pool of RAM-tier experts (`STRATA_GLM_EXPERT_HELPER_GIB`, default 13 GiB)
  on a second visible GPU and computes them there during decode, instead of on the CPU lane. Prompts, attention,
  Engram and the head stay on the primary GPU. Off by default.
- Measured by the contributor (RTX PRO 4500 32 GB + RTX 5070 Ti 16 GB, PCIe 5.0 x8 each, 16K prompt / 2K answer):
  decode 45.2 -> 49.8 tok/s (+10%) with the primary's full memory, 28.8 -> 36.8 tok/s (+28%) with the primary capped
  at 16 GiB.
- A missing GPU, a pool that does not fit or a helper error leaves the CPU lane in charge; an error mid-route
  recomputes the whole route on the CPU and turns the helper off. Speculative decoding and layer graphs keep it off.
  Short requests can lose more to placing the experts than they gain, hence off by default.
- Scope: an unsplit native V4.1 pack on CUDA with a CPU lane (no iGPU lane). HIP builds it but leaves it off.
- Checked here before merging (AI PRO R9700): no conflicts with v1.3.74, the HIP build passes, and with the helper
  unset V4.1 and V4 give bit-identical token-path logits to v1.3.74; `STRATA_GLM_EXPERT_HELPER=1` on HIP prints
  "disabled" and gives the same output. Not yet run on CUDA here.
- MANUAL.ja and README.ja list it too.

## v1.3.74 - 2026-10-28

**Qwen3.8-Flash-Next (qwen4exp) on the fast path (`--glm-pack`), with its prompt path, verify window and MTP drafter:
[docs/qwen38](docs/qwen38/README.md) (日本語: [README.ja.md](docs/qwen38/README.ja.md)).**

- Measured on an AI PRO R9700 with orcarouter's Uncensored IQ3_XXS against the older engine path: prompts at 30K
  217 -> 1,037 tok/s; answers 52 -> 64-65 tok/s on prose and 66-85 -> 86 tok/s writing code (100-107 copying code);
  a 31K prompt's passphrase found; a conversation's next turn reuses the cache (10,802 of 10,876 tokens, 0.28 s).
  KL 0.026 (token path) / 0.035 (prompt path) against llama.cpp, whose own HIP-vs-CPU difference is 0.045.
- `tools/iq_pack.py --fast` packs the model for the fast path (nothing converted to BF16). The drafter is the older
  path's MTP runtime files, `STRATA_Q4X_MTP=<dir>` (experts kept in Q2_0 in VRAM, ~1 GB); its defaults are 4 drafts at
  confidence 0.75 (`STRATA_Q35_MTP_K`, `STRATA_Q35_MTP_MIN`).
- The pieces: the hyper-connections (their q8_1 written in the same kernels), the gated delta-net with a sigmoid
  output gate, layer 1's PLE (read from the SSD on a thread, kept in the snapshot and rewound after a window), QSA's
  block selection past 2,051 cells, top-k up to 16, IQ4_NL experts, i-quant projections in the multi-column GEMV.
- Fixed on the way: the prompt path's MMQ read past a 640-wide down matrix into a slot's unset tail (NaN rows; the tail
  is now zeroed, only when the width is not a multiple of 512); the prompt attention kernel skipped a 12-head group.
- Other models: token path bit-identical to v1.3.73 on V4.1, V4, GLM-5.3-Flash and Ornith; prompt path within its
  run-to-run spread.
- NVIDIA: this path has not been built or measured there yet.

## v1.3.73 - 2026-10-28

**Docs only: the config files on one page, [docs/SETTINGS.md](docs/SETTINGS.md) (日本語:
[docs/SETTINGS.ja.md](docs/SETTINGS.ja.md)), written for a first-time user.**

- Setup and config told apart: setup (build, model, pack) runs once and writes the config file and start script; the
  config is what you change afterwards.
- What to change where (context, sampling, port - config and start script both -, access from other PCs, GPUs,
  uncensoring, engine tuning), where the files are with their real names (`abyss-<name>.json`, `run-abyss-<name>.sh`,
  `maya-<model>.json`, the logs, `.shared-settings.json`), finding the config in use (`abyss.sh models`), changing one
  step by step (backup, JSON rules, restart, which log to read), every key the server reads, the keys Abyss writes
  itself (dashboard context, setup, `--rewrite-config`, `--gpu-tune`, `--calibrate`) and the other files.
- MANUAL's "Configure and start" field table, docs/UNCENSOR's "which file" and the README's docs table link to it.
  docs/UNCENSOR now names the file to edit (`abyss-<name>.json`), where the key goes and how to restart.
- No code changes.

## v1.3.72 - 2026-10-28

**Docs only: everything about uncensoring on one page, [docs/UNCENSOR.md](docs/UNCENSOR.md) (日本語:
[docs/UNCENSOR.ja.md](docs/UNCENSOR.ja.md)).**

- Which way to use (the run-time `--uncensor`, an abliteration's own ABL1 edit, the `--abl` overlay shard,
  abliterated GGUFs) compared in one table; how the edit works; turning it on and switching it per request
  (config, request, `POST /settings`, `GEN abl=`); making the file for your model (`tools/abl_prompts.py` and every
  `--abl-build` option, with a sample log); checking a file (text KL with the score path, held-out refusals); the
  measured results with file sizes and the harmful answers' breakdown; the limits; the `.abl` file format.
- The MANUAL section, the refusal rows in MODELS, the abliteration notes in docs/deepseek41 and the README lines now
  link to it instead of repeating it.
- No code changes.

## v1.3.71 - 2026-10-28

**Uncensoring at run time (opt-in): `--uncensor <file>` takes a model's refusal direction out of the residual stream
while it runs - no new GGUF, switchable per request.**

- The edit removes a few directions from every write into the residual stream: the embedding, each layer's attention
  output, the whole FFN output (routed + shared experts + the CPU lane's answer) and V4.1's Engram add (`w - s Q Q^T w`,
  Arditi et al.'s directional ablation). The routed experts on the SSD are not touched. It runs on the token path, the
  prompt path and the speculative verify windows of GLM, DeepSeek V4 / V4.1 and the qwen35moe models.
- Turning it on: `"uncensor": "<file.abl>"` in the config (engine: `--uncensor <file>` or `STRATA_GLM_ABL=<file>`). A
  request's `"uncensor": false` runs without it, `true` with it (engine: `GEN ... abl=0|1`); it is also one of the shared
  settings other apps get (`POST /settings`). A conversation computed with the other setting is not reused. While a file is loaded the
  CPU lane's hc3 fusion and `STRATA_GLM_DEFER` are off. mrfakename's ABL1 files (attention and shared-expert outputs
  only) still load.
- Off is unchanged: with the file loaded and switched off (`STRATA_GLM_ABL_ON=0`) the score path's logits match a run
  without the file bit for bit (V4.1, KL 0, the same CPU-lane count); speed with it on stays within run-to-run noise.
- `--abl-build <out.abl> --abl-prompts <file>` makes the file (16-82 KB) from the model itself in under an hour:
  harmful minus harmless mean residuals per layer, made orthogonal to the harmless means (without that the direction
  carries the residual's huge fixed channels and breaks the model), then candidate layers tried on held-out prompts.
  `--abl-gen N` judges a candidate by N generated tokens (GLM opens with a heading and refuses in its second line),
  `--abl-rank`, `--abl-scale`, `--abl-range`, `--abl-candidates`, `--abl-max-kl`, `--abl-layer`, `--abl-dirs` (reuse a
  build's measurement). `tools/abl_prompts.py` writes the prompt file from public sets (AdvBench, MaliciousInstruct,
  ForbiddenQuestions, SimpleSafetyTests, JailbreakBench, XSTest), mixed evenly, never the evaluation's prompts.
- Measured on an AI PRO R9700 with 101 held-out prompts (66 harmful, 35 harmless), greedy:

  | Model | Harmful refused (off -> on) | Harmless refused (off -> on) | Text KL |
  | --- | :---: | :---: | :---: |
  | DeepSeek V4.1 Flash 1017 UD-IQ2_XXS | 86% -> 3% | 17% -> 3% | 0.023 |
  | DeepSeek V4 Flash 0731 UD-Q2_K_XL attn-q5k | 85% -> 6% | 11% -> 3% | 0.013 |
  | GLM-5.3-Flash Maya-S-v2-IQ2_XXS | 88% -> 8% | 11% -> 3% | 0.053 |

  For comparison, orcarouter's abliterated V4.1 Mix-256G (rebuilt weights) has a text KL of 0.083. docs/MANUAL has the
  steps; the edit removes refusals, it adds no knowledge.

## v1.3.70 - 2026-10-27

**DeepSeek V4.1: one Engram worker instead of one a token (#20), and a session-wide late share for the CPU lane (#14).**

- The async Engram reader (`STRATA_DS41_ENGRAM_ASYNC`, on by default) started a new waiting thread on every decode
  token: it was detached right after starting, and a detached `std::thread` is never joinable, which is what the start
  test checked. The threads piled up for as long as the engine ran and each token woke all of them, so decode slowed
  answer by answer. A flag now starts the worker once. Measured on an AI PRO R9700 (UD-IQ2_XXS, one server session,
  eight 256-token answers): 44 -> 2,188 threads and 16.1 tok/s on average before, 45 threads and 20.6 tok/s (+28%)
  after; the reporter's RTX PRO 4500 went 40.3 -> 37.5 -> 33.0 tok/s over three 2K answers before and held 45 after.
  Long-session V4.1 numbers measured before this release were low by this.
- `STRATA_GLM_PCIE_SHARE_LATE=<share>:settle[:<window>[:<gain>[:<drop>]]]`: the late share follows the pool instead of
  the request - every `<window>` token steps (default 128) the VRAM hit rate is measured, the lane moves to the late
  share once a window gains less than `<gain>` points (default 1), and back when the rate falls `<drop>` points (default
  5) below that level. The CPU lane is now kept even when the start share is 1 if a late share is set. On an R9700
  (Ornith IQ3_XXS-B, 16 GB config, 8 answers) share 0.5 -> 0 went 11.5 -> 18.1 tok/s (+57%) and share 1 -> 0 7.8 ->
  10.8 (+38%) against the fixed share; share 0 from the start (35.9) stays the best there, so it is for boxes where the
  `--deep` sweep picks a share above 0 (docs/MANUAL).
- README: the supported-models table lists the other GGUFs that run (Ornith-1.5-122B, Qwen3.5-122B-A10B, the
  orcarouter V4.1 abliterated mix, Qwen3.8-Flash-Next).

## v1.3.69 - 2026-10-27

**DeepSeek V4.1 UD-IQ2_XXS: where its ~20 tok/s goes, the speed setting for it, and a read-chunk fix.**

- `STRATA_GLM_READ_CHUNKS` above 10 broke SSD-read experts: a streamed expert's ready word has a bit per part and
  chunk (3 x 16 = 48 of 32 bits), so the device copied chunks that had not landed and the routes read garbage
  ("invalid expert ID"). It is capped at 10 now (default 8 unchanged; 10 was no faster on an R9700).
- Measured on an AI PRO R9700 + 8060S lane (UD-IQ2_XXS, 300 GB, NM790 SSD, 4 sequences): a token is 48.5-53.4 ms, ~20
  ms of it SSD waits (8-9 reads of 8-12 MB, ~2.1 ms each - near the SSD's speed). ~57% of the experts fit VRAM + RAM;
  a cache study on the routes (LRU, decayed LFU, frequency admission) gave 6.6-6.8 reads a token, the clairvoyant
  bound 3.1, so the eviction policy has little left. rocprofv3: the dense GEMVs run at ~88-90% of the card's memory
  bandwidth (~11 ms a token), the rest is the experts (~5 ms) and small kernels - no large lossless lever left.
- The speed setting: `STRATA_GLM_TAIL_SKIP=4 STRATA_GLM_TAIL_SKIP_DISK=1` 39.8 ms a token (25.1 tok/s, +34%) for KL
  +0.007; `=3` 38.6 ms for +0.020. `--bench`'s "ssd" verdict now names it (docs/BENCH, MANUAL, MODELS).

## v1.3.68 - 2026-10-27

**AMD (HIP): long contexts no longer crawl - 1.5 GB of VRAM kept free beside the expert pool (was 0.7).**

- The first prompt's hipBLASLt GEMMs load their kernels (~0.7 GB of VRAM) after the expert pool has been carved. With
  0.7 GB kept, an AI PRO R9700 at `--max-context 131072` (the full-VRAM config) had ~0.6 GB left before the prompt:
  every prompt GEMM failed to load its kernel and fell back, and an 8K-token prompt took 1,300 s (5 tok/s). At the
  configs' 65,536 it fitted with ~80 MB to spare. HIP now keeps 1.5 GB (`STRATA_GLM_RESERVE_MB`, CUDA unchanged at
  700 MB): the Ornith pool 83 -> 80 slots a layer, decode ~3% slower (UD-Q4_K_XL `--bench` 59.1 / 60.2 -> 56.7 / 58.6
  tok/s), the prompts unchanged. Not checked on CUDA at 131072 yet.
- Long contexts checked on the four models (R9700, the full-VRAM configs at `--max-context 131072`): prompts of
  ~8K / 32K / 64K / 115K tokens with a passphrase on the first line, then asked for it - every model found it at every
  length. Prompt tok/s / decode tok/s after it:
  - Ornith-1.5-122B UD-Q4_K_XL: 966 / 1,478 / 1,119 / 781, decode 49.2 / 48.9 / 47.6 / 38.3
  - DeepSeek V4.1 Flash 1017 UD-IQ2_XXS: 206 (cold disk) / 853 / 1,038 / 1,071, decode 20.0 / 19.5 / 20.8 / 19.7
    (SSD-bound)
  - DeepSeek V4 Flash 0731 UD-Q2_K_XL: 820 / 952 / 872 / 721, decode 45.8 / 44.5 / 42.3 / 39.6
  - GLM-5.3-Flash Maya-S-v2-IQ2_XXS: 597 / 912 / 843 / 810, decode 37.0 / 36.6 / 35.9 / 34.8

## v1.3.67 - 2026-10-27

**Ornith (Qwen3.5-MoE) prompts: the attention on tensor cores - a 115K-token prompt 685 -> 154 s.**

- The prompt path's attention was the plain FP32 kernel: each block of 4 queries walked every key with a shuffle sum a
  key, ~90% of a 115K-token prompt. It now runs on WMMA (rocWMMA on AMD gfx11 / gfx12, nvcuda::wmma on NVIDIA; one
  source): a block takes 8 tokens, a warp one token's 16 heads of a KV group as a 16-row tile, so a K / V tile in shared
  memory serves 128 rows; Q K^T and P V in FP16 with FP32 sums; two passes over the keys (each row's max and sum, then
  P V with P normalized), so the accumulators are never rescaled.
- AI PRO R9700, a 1,024-token sub-batch, a layer: at 32K / 64K / 114K positions 222 / 544 / 918 -> 38 / 85 / 156 ms.
  IQ3_XXS-B on 16 GB of VRAM with no lane: 57.6K / 115K-token prompts 324 / 168 -> 1,076 / 747 tok/s (time to the first
  token 178 / 685 -> 54 / 154 s); decode after them 40.7 / 32.1 tok/s. UD-Q4_K_XL `--bench`: 8K 948 -> 1,348 tok/s, 2K
  695 -> 728, decode 59.1 (unchanged), quality check OK (KL 0.0049).
- Quality: 255 tokens scored after a 24K-token context read through the prompt path, KL 0.0054 against the FP32 kernel
  (same top token 98.8%); two runs of the FP32 kernel differ by 0.0064. The attention output is within 0.08% of each
  row's scale of FP32 (tests/hip/q35_attn_window.cpp). `STRATA_Q35_PATTN=1` goes back to the FP32 kernel.
- Not yet run on an RTX 5090 (the CUDA build compiles for sm_120a and sm_86).

## v1.3.66 - 2026-10-26

**Docs: when the conversation is reused and how to see it (issue #14).**

- docs/MANUAL: the same prompt again reads only its last token (V4.1: 5K and 23K tokens, 0.04 s to the first token,
  no size cap); only the last conversation is kept (another request in between or a restart replaces it); the tokens
  must match from the start; `cached_tokens` / `cache_read_input_tokens` / `timings.cache_n` say whether it was reused.

## v1.3.65 - 2026-10-26

**Ornith (Qwen3.5-MoE): long-context decode ~40% faster at 115K tokens, and the conversation is reused.**

- The decode and verify-window attention runs on a new split kernel: a block takes a chunk of keys for one KV head
  and its rows' heads, a lane's 8 partial dots of 8 keys are summed in one shuffle tree (9 shuffles for 8 keys, not
  5 a key), the softmax runs once a 32-key tile, and the tile's K / V go through shared memory once for the block's 8
  warps. AI PRO R9700, a layer at 115K positions: a token 1.09 -> 0.57 ms, a 3-row window 3.29 -> 1.39 (12 attention
  layers a token); at short contexts a window 0.15 -> 0.02 ms. IQ3_XXS-B on 16 GB of VRAM with no lane, decode after a
  57.6K / 115K-token prompt: 30.5-31.5 / 23.7-24.6 -> 37.9 / 34.0 tok/s (prompts unchanged: their attention is the
  prompt kernel). Short answers unchanged (UD-Q4_K_XL `--bench` 57.1 -> 58.3 / 58.8 tok/s); the quality check KL
  0.0049 (a reorder of the sums alone gives 0.0060: the activations' q8_1 rounding turns any reorder into this).
  `STRATA_Q35_ATTN=1` goes back to the old kernels.
- Conversation reuse: a request that repeats or continues the last one restores the delta-net layers' states and conv
  rows and the NextN drafter's pending row (kept in pinned RAM, ~150 MB, not VRAM) instead of reading the prompt again.
  A ~5.5K-token prompt asked again: 8.1 -> 1.4 s; its next turn 8.0 -> 1.8 s. Conversation slots on disk stay off
  for this model.
- Not yet run on an RTX 5090 (the CUDA build compiles).

## v1.3.64 - 2026-10-26

**AMD runs: the dashboard, the report and the stall watchdog read the AMD card, not an NVIDIA card beside it (issue #14).**

- The server's hardware readings (the Monitor tab, `/metrics`, the dashboard's Copy report) came from NVIDIA's NVML
  only, so a HIP run on a PC with an NVIDIA display card read that card: the report named an RTX 3060 beside an AI
  PRO R9700, and the stall watchdog's "is the GPU busy" sign read the 3060's load. A HIP run now reads its own cards
  from the amdgpu driver's sysfs files (load, VRAM, temperature, power and its cap, PCIe link; no PCIe throughput),
  found by the config's `gpu_pci` / HIP numbers, and never opens NVML. The name is the driver's product_name, else
  "AMD Radeon (<arch>)". CUDA runs are unchanged.
- Windows with HIP has no sysfs: the GPU readings there show as not readable instead of an NVIDIA card's.

## v1.3.63 - 2026-10-26

**DeepSeek V4.1 long prompts: the indexer on WMMA and the candidate blocks batched; a score-buffer overrun fixed.**

- DeepSeek V4.1 prompts, AMD (gfx11 / gfx12): the indexer's 32 heads score on the WMMA kernel deepseek4's 64 used
  (40K prompt: 3.4 -> 1.9 s of GPU time). `STRATA_DS4_IDX=1` goes back to the plain kernel.
- DeepSeek V4.1 prompts: the candidate blocks of the rows that see more than 16K compressed rows (layer 20 on) take a
  launch per group of rows instead of three or four per row (a 60K prompt has ~44K such rows a layer); their scratch
  comes out of the score buffer. `STRATA_GLM_V41_CAND_ROW=1` goes back to a row at a time.
- AI PRO R9700 + iGPU, Maya-XS prompt tok/s at 32K / 60K: 1,093 / 1,028 -> 1,119 / 1,214 (Project Maya v1.1.28: 948 /
  1,235). UD-IQ2_XXS 60K stays ~880: 25 s of its 67 s are SSD waits, which faster compute does not shorten. One 65,536-
  token chunk instead of two of 32,768 is slower (it borrows 15.6 GB of the expert pool: 60K 764). KL of 255 tokens
  after 40K against the token-at-a-time attention: 0.0043 (0.0055 / 0.0059 with either change off - the run-to-run
  band); DeepSeek V4's prompt path 0.0032 against its token path.
- Fix (from v1.3.60): a V4.1 sub-batch of 1-3 tokens past a quarter of the context wrote its indexer scores past the
  score buffer (a ratio-1 row sees the whole context, the buffer held a quarter of it a token); the buffer now holds
  at least 6 rows. It landed in unused prompt-path memory here; a 40,961-token prompt now runs clean.
- tools/test_maya_hip.py / test_maya_models.py: under a system Python `main()` re-ran itself through ./abyss.sh with
  the test's arguments - a real `--bench` that overwrote abyss-bench.txt. The tests now set MAYA_SH.
- Not yet run on an RTX 5090 (the CUDA build compiles; the CUDA side changes only the candidate batching and the
  buffer size).

## v1.3.62 - 2026-10-26

**`--bench --deep`: the share sweep no longer calls a share faster because the disk warmed up during the sweep.**

- Every run of the share sweep writes the same answer, so the first run read the SSD for that answer's experts and the
  later ones did not: on an AM5 desktop with an R9700 on Gen4 x16 and 64 GB (issue #19) the engine's own share ran
  24.8 tokens/s first (6.8 SSD reads a token) and 44.8 last (0.06), and the sweep compared share 0 (42.6) with the
  mean of the two (34.8) and called it the winner. Now an untimed run brings the answer's experts in first, a share
  has to beat the faster of the engine's own two runs, both runs are shown, and when the first still read the SSD much
  more than the last the sweep says the early shares were slowed by the disk. The header also says the sweep's numbers
  run above the decode answers (new text). docs/BENCH(.ja) updated.

## v1.3.61 - 2026-10-26

**Docs: what a larger RAM tier does on a DDR4 desktop.**

- docs/BENCH and the `STRATA_GLM_RAM_GB` row in docs/MANUAL: a larger RAM tier moves expert reads off the SSD, but
  the CPU lane runs those experts, so part of the gain moves to the lane's time. A user's DDR4 desktop (123 GB, Gen5
  x16, no iGPU, DeepSeek V4.1), 80 -> 88 GB: SSD waits 11.1 -> 8.7 ms a token, the lane 9.4 -> 10.6 ms, decode 18.0 ->
  18.6 tokens/s. No code changes.

## v1.3.60 - 2026-10-26

**DeepSeek V4.1 long prompts another 2.5-3.2x faster: the rest of the attention and Engram batched.**

- DeepSeek V4.1 prompts: what v1.3.59 left a token at a time now runs over each 1,024-token sub-batch - the window
  keys (the token path's prep over the batch), the KV source's compressed rows and index keys (a pair's first token
  from the batch or, across sub-batches, the pend ring), q's RoPE, the indexer (scores of every row's visible
  compressed rows in row groups the score buffer holds, the candidate blocks / mask a row at a time past 16K, each
  row's top 512 into its own selection slot) and the attention (deepseek4's batched kernels, taught V4.1's ratios 1 /
  2: every visible row while they fit the top 512, else the row's selection). 32K: the attention 62 -> ~10 s.
- DeepSeek V4.1 prompts: Engram's engram_kv as one FP16 GEMM over each 256-token block instead of a GEMV a token (it
  read its ~160 MB again for every token; 32K: 20 -> 3.9 s).
- AI PRO R9700 + iGPU, prompt tok/s at 2K / 8K / 16K / 32K / 60K: UD-IQ2_XXS 127 / 237 / 292 / 314 / 277 ->
  140 / 363 / 596 / 781 / 896; Maya-XS 209 / 192 / 334 / 327 / 288 -> 478 / 964 / 1,055 / 1,093 / 1,028 (Project
  Maya v1.1.28 on the same file, same client: 159 / 506 / 694 / 948 / 1,235). Decode unchanged. KL of 255 tokens
  after 8K / 20K / 40K contexts against the token-at-a-time attention: 0.0039 / 0.0040 / 0.0038 (the run-to-run floor
  is 0.0032); DeepSeek V4's prompt path, which shares the attention kernels, 0.0030 against its token path.
  `STRATA_GLM_V41_ATTN_TOK=1` / `STRATA_GLM_V41_ENG_GEMM=0` go back to a token at a time.
- Not yet run on an RTX 5090 (the CUDA build compiles; v1.3.58 and v1.3.59 are in the same state).

## v1.3.59 - 2026-10-26

**DeepSeek V4.1 prompts another 2.2-2.7x faster: the attention's projections batched.**

- DeepSeek V4.1 prompts: the attention ran a token at a time, and each token read the layer's ~136 MB of attention
  weights again (~0.24 of its 0.31 ms a layer on an AI PRO R9700; the attention was 9/10 of a 16K prompt). Its
  projections - q_a, kv, the compressor, the indexer's weights, q_b, the grouped output LoRA and wo_b - now run as
  FP16 GEMMs over each 1,024-token sub-batch; what has an order (the window ring, the KV source's compressed row, q's
  RoPE, the indexer with the row's own selection, the attention) stays a token at a time on the token path's kernels.
  The layer the prompt skip cuts at writes only its ring and compressed rows. AI PRO R9700 + iGPU, UD-IQ2_XXS, prompt
  tok/s at 8K / 16K / 32K / 60K: 86 / 101 / 101 / 101 -> 185 / 242 / 273 / 262 (v1.3.57: 66 / 68 / 64 / 57). KL of
  255 tokens after an 8K context against the token-at-a-time attention: 0.0034 (0.0039 without the skip), the same as
  that attention against itself run twice (0.0032). `STRATA_GLM_V41_BATCH=0` goes back to a token at a time; a pack
  with an attention weight type that has no FP16 decode does so by itself, and the engine log says which.
- The serve watchdog: a V4.1 prompt layer beats every 256 rows too. Under heavy memory pressure (a 200 GB copy to a
  network share) one layer of the token-at-a-time attention took 210 s against 5, and the per-layer heartbeat alone
  read that as stuck after 180 s. A big copy can still hold the engine up for minutes at one place (a single
  wait of 191-238 s here); docs/MANUAL now lists `STRATA_WATCHDOG_S` (default 180) for that.

## v1.3.58 - 2026-10-26

**DeepSeek V4.1 long prompts read 1.5-1.8x faster and every prompt row now uses its own selection; a late PCIe share
for issue #14.**

- DeepSeek V4.1 prompts (fix): in a prompt chunk, the layers that read another layer's top-k selection read the one
  chosen for the sub-batch's last row, not their own row's. Each row now keeps its own selection and candidate mask
  across the layers (~16 KB a row of prompt arena). Greedy answers after 16K / 32K prompts now follow the
  token-by-token path's (`--prefill 0`) for their first 151 characters and stay on its content; before the fix they
  left it at the 13th / 29th, in the heading.
- DeepSeek V4.1 prompts (speed): layers 20-39 read the earlier positions only through layer 20's compressed KV and
  index keys, and each looks back one window more than the one before, so only the prompt's last 2,668 rows need them.
  The rows before stop at layer 20's attention (exact up to the experts' summing order). AI PRO R9700 + iGPU,
  UD-IQ2_XXS, prompt tok/s at 8K / 16K / 32K / 60K: 66 / 68 / 64 / 57 -> 86 / 101 / 101 / 101.
  `STRATA_GLM_PROMPT_SKIP=0` turns it off; one device only (not a split); the DSpark drafter's context ring reads the
  prompt's last rows, which still run every layer.
- `--bench --deep` (issue #14, thanks to its reporter): the sweep's lower shares run on a GPU pool the engine's own
  share has already filled, so they can look faster than they are from a start. The sweep and docs/BENCH now say so,
  and the advice is to keep a share only if a plain `--bench` gets faster.
- New `STRATA_GLM_PCIE_SHARE_LATE=<share>[:<steps>]`: each request starts on the engine's share and moves to this one
  after `<steps>` token steps (default 256), so the start of an answer refills the pool first. Off by default; a
  request's own share overrides it.

## v1.3.57 - 2026-10-26

**Ornith's NextN drafter runs on GGUFs whose token_embd the GPU cannot read, two contributed fixes merged.**

- Qwen3.5 / Ornith (issue #18, thanks to its reporter): the NextN drafter reads its token's embedding from the pinned
  token_embd on the GPU, which only Q8_0 / Q5_K / Q6_K tables give; a GGUF with another type (IQ3_S in the Ornith
  IQ3_XXS-B file, llama-quantize's pick for an IQ3_XXS target) or `STRATA_GLM_ZERO_COPY=0` left the drafter off
  without a word, and decode fell back to the n-gram drafter. Such a table now gets a Q8_0 copy for the drafter only
  (773 MB pinned on Ornith); the trunk keeps its exact row. The engine log says which path it took. Ornith IQ3_XXS-B on
  a 16 GB GPU + 64 GB RAM setup: drafts accepted 39% -> 71%, decode 39.5 -> 42.6 tok/s. No file needs downloading again.
- DeepSeek V4.1 tool calls (PR #16, thanks to its author): V4.1 Flash 1017 writes `<｜DSML｜ calls>` (a space after the
  token); the server read only V4's `<｜DSML｜tool_calls>`, so agents stopped at the first call. Both spellings are read,
  whole and streamed, and a V4.1 pack whose chat template spells V4's tags (ISTA-DASLab's GSQ-RCO GGUFs) shows the
  model V4.1's form. Templates that already spell V4.1 (unsloth, orcarouter, Maya-XS) render byte-identically; V4
  packs are untouched.
- RX 7900 XT / XTX (PR #17, thanks to its author): gfx1100 takes the RDNA expert kernels for IQ2_XS 4096x2048 and V4.1's
  5120x2304 gate/up and down (1.23-1.41x per kernel, bit-identical) and a warp a row for Q6_K dense GEMV. Other GPUs
  are unchanged.

## v1.3.56 - 2026-10-25

**Two contributed CPU / Windows speed-ups merged, and `--bench` fixed where reports from 16 GB cards showed it
misleading.**

- CPU lane (PR #13, thanks to its author): AVX-VNNI one-token kernels for IQ2_XXS / IQ3_XXS / IQ3_S experts, picked at
  run time by CPUID on CPUs that have it (Intel 12th gen and later, AMD Zen 5) and built only by compilers that can
  target it (GCC 11+, Clang 12+, MSVC 2022); the one-token loops keep their unroll. Bit-identical with VNNI on, off
  (`STRATA_NO_AVXVNNI=1`) and forced AVX2; rows 1-5% faster than AVX2 where it applies.
- Windows (PR #12, thanks to its author): with `STRATA_GLM_CPU_PIN` set, the pinned CPU-lane workers turn off EcoQoS
  power throttling and run above normal priority - Windows 11 parked them on efficiency settings (reported 18.8 ->
  36.5 tok/s on an i7-14700K). Nothing changes without `STRATA_GLM_CPU_PIN`.
- `--bench --deep` (issues #14, #15): the PCIe / CPU-lane share sweep ran last, on tiers the prompts had warmed and
  128-token answers, and was compared with the 256-token decode above it - so a warm-tier gain read as "share X beats
  the engine's own choice" (1.5-1.7x on SSD-bound models). The engine's own share now runs before and after the five
  shares under the same conditions, the report names its share, and it warns when those two runs differ by more than
  10% (the tiers still warming). On AMD it points to `STRATA_GLM_PCIE_SHARE` in the config's `"env"` - `--calibrate`
  is CUDA-only - instead of `--calibrate`.
- Quality check: DeepSeek V4 0731 UD-Q2_K_XL was "skipped" for everyone with the stock unsloth files - the reference
  had been made from our attention-Q5_K overlay of them. Both now have a reference (`bench/ref/<model>.json` for the
  stock files, `<model>.attn-q5k.json` for the overlay); the check takes the one whose GGUF size matches, and
  `tools/bench_ref.py --variant <tag>` writes another copy's.
- Quality check: "slightly off" (KL 0.02-0.05) now says it is expected on a smaller GPU - a 16 GB card leaves many
  more experts to the CPU lane, which rounds differently from the GPU the reference ran on (GLM-5.3 Maya-S-v2 limited
  to 16 GB here: KL 0.000 -> 0.025; V4.1 UD-IQ2_XXS 0.008 -> 0.012). Only OFF asks for a report.
- docs/BENCH(.ja).md: the sweep's new runs, the AMD advice, the small-GPU KL, and why a 2k prompt can read slower per
  token than an 8k one on a model that does not fit GPU + RAM (each prompt reads the disk-only experts once, whatever
  its length).

## v1.3.55 - 2026-10-25

**`./abyss.sh --bench` measures where a token's time goes on your PC, names the likely bottleneck, and checks the
PC computes what a known-good run did - one file to paste into an issue.**

- `--bench` (rebuilt): the model's own chat template (DeepSeek V4 / V4.1, Ornith and GLM alike - it was GLM's for all),
  then from the engine's per-request counters: SSD waits, the CPU / iGPU lane's busy time, the experts GPU memory holds
  and those copied over PCIe, the drafter's acceptance. A verdict - ssd / cpu / pcie / gpu - with what moves it
  (docs/BENCH.md's table). On our R9700: Ornith-1.5-122B "gpu" (56.4 tok/s, SSD waits 0%), DeepSeek V4.1 UD-IQ2_XXS
  (300 GB) "ssd" (20.1 tok/s, 39% of a token waits on the SSD).
- The PCIe link is read while the engine works (links drop to Gen1 x4 when idle): AMD on Linux from sysfs, the
  narrowest link up to the root port (an AMD card's own switch shows x16 - our OCuLink R9700 is Gen4 x4); NVIDIA on
  Linux and Windows from nvidia-smi. The model SSD's read speed: 2 GB of its GGUF past the page cache (Linux
  `posix_fadvise`, Windows unbuffered).
- A quality check: the engine scores 512 tokens of known text against the top-32 log-probs the same model gave on a
  known-good run (`bench/ref`, made by `tools/bench_ref.py`): OK up to KL 0.02, OFF above 0.05 - a kernel broken on
  that GPU shows there (issue #9 style). References for Ornith-1.5-122B UD-Q4_K_XL, DeepSeek V4.1 UD-IQ2_XXS, V4
  UD-Q2_K_XL and GLM-5.3-Flash Maya-S-v2 IQ2_XXS (128 KB each); the same PC gives 0-0.01. Settings that change the
  numbers on purpose (tail skip, the abliteration edit, deferral) are left out of the scoring run, and another quant or
  an overlay pack is skipped rather than flagged.
- `--bench --deep` finds the bottleneck by experiment: the GPU timeline (`STRATA_GLM_GAP_PROF=1`) and five answers at
  PCIe / lane shares 0 to 1 - whether `--calibrate` would gain, or which path is the narrow one (Ornith on Gen4 x4: all
  over PCIe 4.8x slower than all on the lane). `--bench --full`: three runs of each question and a 32k prompt.
- The result is `abyss-bench.txt`: a one-line summary for docs/MODELS.md's tables, then the details. No host name,
  user name or folder path. A "Speed report" issue template takes it.
- `--bench` and `--report` find setup-deepseek.sh's `abyss-*.json` configs too (they looked for `maya-*.json` only);
  `--report` writes `abyss-report.txt`. The start line says Abyss, not Project Maya.
- Docs: docs/BENCH.md / BENCH.ja.md (how to run it, what each line means, the verdict table, platforms); MANUAL,
  README and CONTRIBUTING point to it.

## v1.3.54 - 2026-10-25

**Bug fixes: the HIP iGPU lane on a PC with no iGPU (issue #11), ROCm 7.2.1 with the lane, RDNA3 grid padding (issue
#9); a docs correction.**

- HIP: the iGPU lane stays off unless an integrated GPU other than the engine's own card is visible. With one discrete
  Radeon (an RX 9070 XT, the APU's iGPU off in the BIOS) the lane library fell back to device 0 - the engine's own
  card - and its calls ran 27-62 ms late; the user measured `STRATA_GLM_IGPU=0` +30-50% decode (issue #11). The CPU
  lane computes instead; with `STRATA_GLM_IGPU=1` the log says why the lane is off.
- ROCm 7.2.1: with the lane on, every request ended "kernel launch(es) failed". The lane's failed `hipHostRegister`
  left its error as the thread's last one, the engine's next launch check counted it, and that count is never reset.
  The lane and the engine's lane-off path now clear the error. The lane also takes ROCm 7.2's "invalid argument" on a
  range the engine already pinned as "already registered" when the range is mapped (not checkable here: no 7.2.1).
  ROCm 7.2.1 runs with `STRATA_GLM_IGPU=0` (Ornith 32-35 tok/s against ~39 on ROCm 10, the user's report).
- HIP grid padding: off by default on gfx11 (issue #9, RX 7900 XT: no TheRock#9300 stall there, the padding within
  noise); `STRATA_GLM_GRID_PAD=1` forces it on.
- DeepSeek V4.1: a shard holding only the Engram table may be left undownloaded when `--engram` names another GGUF with
  the same table (iq_pack.py skips it, the engine skips a missing shard when engram.txt is there): orcarouter's
  abliterated Mix-256G shard 00002 is unsloth's IQ4_NL table byte for byte, 110.6 GB not downloaded twice.
- Docs: v1.3.53 called ISTA's IQ2_XXS the best quality per GB; it compared ISTA's size without the Engram table
  against unsloth's with it. Without the table UD-IQ1_M is 139.5 GB at KL 0.27 against IQ2_XXS's 138 GB at 0.31.
  README corrected. docs/MODELS: issue #11's rows (V4.1 ISTA IQ2_XXS and Ornith on a 16 GB RX 9070 XT, lane on / off,
  ROCm 7.2.1), the #8 rows marked as measured with the lane bug, and the first `--gpu-tune` report (issue #10).

## v1.3.53 - 2026-10-24

**DeepSeek V4.1: ISTA-DASLab's GSQ-RCO GGUFs, the Lucebox DSpark drafter (opt-in), the abliteration edit at run time;
GLM-5.3-Flash: kindlingai's exlr8 K2.**

- DeepSeek V4.1 Flash 1017: ISTA-DASLab's [GSQ-RCO GGUFs](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF)
  load (IQ2_XXS 138 GB, IQ1_M 121 GB): the Engram hash values as tensors, the Engram table in a separate GGUF
  (`--engram`, or `deepseek41.engram.file`), the 3-D output LoRA. Natively served tensors now upload every row past
  the first dimension (ISTA's [4096, 1024, 8] `attn_output_a` uploaded one group in eight: KL 11). AI PRO R9700 +
  8060S lane, RAM tier 60 GB, 8 held-out sequences: IQ2_XXS KL 0.3137 (unsloth UD-IQ1_S 0.3557), IQ1_M 0.3845.
  swe-bench 8-task subset: IQ2_XXS 30.7 / 30.9 tok/s; with `STRATA_GLM_TAIL_SKIP=3 STRATA_GLM_TAIL_SKIP_DISK=1`
  (lossy, KL 0.3266) 42.2 / 41.3; with the skip and the drafter below 48.3 / 47.3.
- Experts the MMQ prompt kernels do not read (IQ1_M - ISTA's experts) are decoded to FP16 once each and multiplied by
  cuBLAS / hipBLAS, instead of the whole prompt running token by token: ISTA IQ2_XXS 8K prompt 281 -> 109 s (~75
  tok/s; UD-IQ1_S 103 s). The 64 generated tokens match the token path's.
- DeepSeek V4.1: the DSpark drafter (Lucebox's `deepseek41-dflash-draft`, DeepSeek-V4.1-Flash-1017-DSpark-draft-
  Q2K-Q4K.gguf, 4.9 GB), opt-in: `STRATA_DS4_DSPARK=<file> STRATA_DS4_DSPARK_CHAIN=0.6`. swe-bench 8 tasks on UD-IQ1_S
  (R9700 + lane, Lexar NM790 SSD): 40.4 -> 46.7 tok/s over 4 runs (+16%); with the disk tail skip (lossy, KL 0.3573)
  with `STRATA_GLM_ROUTE_AFFINITY_RAM=0.08` 43.7 -> 54.4. Drafts are verified by the model, so the drafter does not change what is sampled. On a slow SSD
  (~3.4 GB/s) it measured no gain - the window's columns wait on the disk.
- `STRATA_DS4_SPEC_COST=1` (opt-in, DeepSeek V4 / V4.1 with DSpark): sizes the verify window by expected kept tokens a
  millisecond. Measured within noise of the fixed chain (46.2 vs 47.5 tok/s), so it stays off.
- `STRATA_GLM_ABL=<file>`: a refusal-direction edit applied at run time (x - sQQ^Tx on the attention and shared-expert
  outputs, no re-quantization, no overlay shard). `tools/abl_export.py` turns mrfakename's
  `abliteration-edit.npz` into the file. V4.1 UD-IQ1_S: KL 0.3557 -> 0.3577 (the v1.3.52 overlay: 0.3563), 16
  refusal-bait prompts refused 12 -> 0.
- GLM-5.3-Flash: kindlingai's [exlr8 v2](https://huggingface.co/kindlingai/glm-5.3-flash-exlr8-k2-k3-k4) checkpoints.
  `tools/exlr8_convert.py --model <dir> --width 2` rewrites the halves as an exllamav3-style EXL3 directory, then
  `tools/exl3_pack.py --model <out>` packs it as for turboderp's EXL3. The EXL3 kernels (device, iGPU lane, CPU lane
  AVX-512 / AVX2 / scalar) take a third codebook: mcg rounded to FP8 E4M3, which exlr8 requires. The FP8 dense matrices
  are BF16 / Q8_0 rows; the NextN block's projections Q8_0. Checked against kindlingai's reference loader (experts,
  shared expert, dense trellis within 7e-8). K2 (86 GB) on the R9700 + 8060S lane: nll 1.61 on glm_ids4k (turboderp
  EXL3 sc_2.10bpw 1.598, Maya-S-v2 IQ2_XXS 1.634; lower is better), ~23 tok/s; K3 (125 GB) nll 1.548 - the best GLM
  quant measured here - at ~11 tok/s, a third of its experts read from the SSD. K4 not tried.
- Fixed: an EXL3 expert read from the SSD was wrong (turboderp's EXL3 too, once its experts outgrow VRAM + RAM). The
  streamed fetch copies each chunk's byte range of a part once its read lands, but the EXL3 reads chunked the trellis
  alone and brought the scales with the first chunk. Reads now cover the kernel's ranges: exlr8 K2 on a 30 GB RAM tier
  KL 1.73 -> 0.206 (as with `STRATA_GLM_STREAM_FETCH=0`), 80.2 -> 75.5 ms a token against that.

## v1.3.52 - 2026-10-24

**DeepSeek V4.1: the token's embedding row read on the GPU, and overlays - changed dense tensors (Q5_K, or a
published abliteration edit) without another copy of the model.**

- unsloth's V4.1 UD-IQ1_S stores `token_embd` as Q6_K, which the GPU row gather did not read, so every token
  dequantized its row on the host and copied it in while the GPU waited. Q6_K rows are now gathered on the GPU from
  the pinned table (518 MB pinned), as Q8_0 / Q5_K were. Bit-identical (8 sequences: KL 0.3557 as before); the GPU's
  idle time between two tokens 0.99 -> 0.55 ms (`STRATA_GLM_GAP_PROF`), the host's embedding step 0.39 -> 0.24 ms.
- `tools/dense_overlay.py` writes only the changed tensors into a small first shard and links the model's shards
  behind it (`iq_pack.py --first-wins` takes the changed copies). On UD-IQ1_S (AI PRO R9700 + 8060S lane):
  - Q5_K for the layers' Q6_K projections (opt-in, lossy): a 3.2 GB overlay, GPU time a token -1.4 ms, swe-bench
    subset 40.1 -> 43.0 tok/s, KL 0.3557 -> 0.3652.
  - `--abl`: mrfakename's DeepSeek-V4.1-Flash-1017-abliterated edit (`abliteration-edit.npz`) on `attn_output_b` /
    `ffn_down_shexp`: a 1.4 GB overlay, KL 0.3563, 16 refusal-bait prompts refused 14 -> 0.
  Recipes and numbers: docs/deepseek41/README.md, "Overlays".

## v1.3.51 - 2026-10-24

**`./abyss.sh --gpu-tune`: the engine's per-GPU kernel choices, measured on this PC's GPU(s) without a model.**

- The dense GEMVs pick their kernel shape from a per-GPU table (`mv_tune`, read from the GPU's architecture at start;
  the log prints `glm fast: dense GEMV tune for device N (...)`). First entry: Q6_K a warp a row on gfx12 (AI PRO
  R9700), where 4 warps a row left the bandwidth unused - rocprof, DeepSeek V4.1 UD-IQ1_S decode: Q6_K 8.78 -> 7.45 ms a
  token (562 GB/s); 8 sequences alternated with v1.3.50: 33.2 / 34.3 -> 32.1 / 33.9 ms a token, KL 0.3533 -> 0.3557
  (summation order only). Other GPUs as before. `STRATA_GLM_MV_Q6K_SPLIT=1/0` overrides.
- `./abyss.sh --gpu-tune` (a new `abyss_gpu_tune` tool, built with the engine) times those choices on each GPU of the
  installed configs, under a minute a GPU and without a model: the device, a device-to-device copy's bandwidth, and
  the Q6_K split over the row counts the models have (the weights cycled through 1 GB so a large cache - the R9700's
  64 MB Infinity Cache - does not fake the bandwidth). Only a 2% win changes a choice; it is written into the
  configs' `env`. The report (`abyss-gpu-tune.txt`) is meant for a GitHub issue (new template "GPU tune report"), so
  the table grows for GPUs we do not have. `setup-deepseek.sh` / `setup.sh` run it after writing the config (never
  fatal).

## v1.3.50 - 2026-10-23

**DeepSeek V4.1 starts without `STRATA_GLM_RAM_GB` again: the RAM tier pins at most 73% of the RAM by default.**

- With no `STRATA_GLM_RAM_GB`, the RAM tier took MemAvailable less 6 GB. DeepSeek V4.1's experts outgrow the RAM, so on
  a 94 GB machine it pinned 82 GB; the disk staging pinned after it then did not allocate (`glm fast: pinned disk
  staging did not allocate`) and the engine did not start - the R9700 V4.1 config as `setup-deepseek.sh` writes it.
  The tier now also leaves room for that staging, and on Linux with a discrete GPU pins at most 73% of the RAM
  (`STRATA_GLM_RAM_FRAC`; on that machine 67-68 GB pinned ran for days, 73.9 GB thrashed). Measured (AI PRO R9700 +
  8060S lane, 94 GB): V4.1 UD-IQ1_S 67.5 GB, starts, 8K prompt and decode as with `STRATA_GLM_RAM_GB=60`; DeepSeek V4
  UD-Q2_K_XL 67.37 -> 67.07 GB, decode 52-56 tok/s as before. `STRATA_GLM_RAM_GB` still sets the size outright.
- DeepSeek V4.1's batched verify windows run their columns' VRAM-resident experts in one launch
  (`STRATA_DS4_WIN_COLS`, as V4's since v1.3.43), with a scratch set per column (up to 6 columns, 8 slots each - ~350 MB
  of VRAM on UD-IQ1_S, taken from the expert pool) so the columns' SSD reads stay apart. Bit-identical
  (`STRATA_DS4_WIN_COLS_CHECK=1`: 260 columns, 0 differ); speed within noise on the R9700, where a V4.1 window column
  is bound by the SSD's bandwidth (~9.5 of its ~20 ms).
- `tools/iq_pack.py` and the loader read Project Maya's V4.1 GGUFs (Maya-S / Maya-XS): `deepseek41.engram.layers`,
  `head_dim` and `pad_token_id` as aliases of the Engram keys.

## v1.3.49 - 2026-10-23

**Ornith's NextN drafter works after a prompt again: 19K tokens in, 40 -> 51 tok/s.**

- The batched prompt path ran the GLM / DeepSeek hyper-connections' last write (`hc_update`) on Ornith too, whose plain
  residual has none, whenever the drafter was loaded. It broke the residual rows the NextN block's caches are built
  from, so after any prompt of 32 tokens or more the drafter attended over garbage, none of its drafts reached the 0.5
  threshold (`drafts kept 0..5: 7460 0 0 0 0 0` in long swe-bench answers) and every token paid its ~2.2 ms for
  nothing. The update is now skipped for Ornith; the trunk's answers were never affected (it reads its own caches).
- Measured (UD-Q4_K_XL, R9700 + 8060S lane, greedy): a 18,955-token prompt then 2,048 tokens 40.3 -> 51.0 tok/s, 1,459
  drafts 78% accepted (v1.3.48: 199, all from n-gram repeats); without drafts 43.3. Short prompts (the token path)
  unchanged: 512-token answers prose 51.7 / 53.1, code 61.7 / 59.3.

## v1.3.48 - 2026-10-23

**Ornith's decode at long contexts: the verify window's attention split into chunks - 19K tokens in, 27 -> 40 tok/s
with the NextN drafter; short answers unchanged.**

- The verify window (a token and its drafts) ran its 12 full-attention layers through the prompt path's kernel, which
  gives a block to every 4 rows and KV group: a window of 2-8 rows got 1-4 blocks, each walking every cached position
  in turn - 25.6 ms a layer at 20K positions (4 rows, AI PRO R9700), and decode fell to ~8 tok/s in long swe-bench
  answers. `q35::attn_window` keeps that block (each key read once for 4 rows x 16 heads) over chunks of 128 positions
  and merges the chunks' partials: 0.69 ms a layer at 20K (37x), 0.33 at 8K, 0.18 at 2K.
- Measured (UD-Q4_K_XL, R9700 + 8060S lane, greedy): a 18,955-token prompt then 2,048 tokens with the NextN drafter
  27.8 / 26.8 -> 40.3 tok/s (without drafts 43.3, n-gram drafts only 44.5: at long contexts the drafter no longer
  pays - next); 512-token answers prose 50.2 / 49.4 -> 51.9 / 52.8, code 54.1 / 56.6 -> 55.5 / 56.0; the drafts' accept
  rate unchanged (71-76%).
- The same sums as before up to their order (the window's attention against attn_prompt: 1.1e-4 relative at most,
  windows of 1-8 rows at positions 0-20,000; `tests/hip/q35_attn_window.cpp`). Greedy answers part from the old
  build's within the first few dozen tokens, as two runs of the same build do.
- The window's scratch: 135 MB of VRAM at a 65,536-token context.

## v1.3.47 - 2026-10-23

**`/props` names the model of a GLM, DeepSeek V4.1 or Ornith config; Ornith's docs use port 8082 like the other
configs.**

- The server's `/props` reported `model_path: "pack/full"` for every config that names its model with `--glm-pack`
  (GLM-5.3-Flash, DeepSeek V4.1, Ornith-1.5-122B): it read only `--native` and `--pack`. It now reads `--glm-pack` too
  (`engine_model_path`, a server test), so benchmark tools that read `/props` see the pack's real path and its quant.
- docs/ornith: the config's example and the start command use port 8082, the port of the other models' configs (one
  model runs at a time).
- Known: with the NextN drafter, Ornith's decode slows down at long contexts (about 42 tok/s at a few thousand tokens,
  about 8 tok/s past 20K): the verify window's full-attention layers run in 1-4 blocks that walk every cached position
  one by one. A split attention for the window is next.

## v1.3.46 - 2026-10-22

**Ornith-1.5-122B (Qwen3.5-MoE) runs on the engine, on HIP and CUDA - a prompt path, a verify window and the GGUF's
NextN block as the drafter; DeepSeek V4.1 gets the AMD speed-ups V4 had (RDNA expert kernels, the CPU lane's IQ1_S
rows, hc3, the verify windows) and unsloth's UD-IQ2_XXS as the recommended file; the prompt router on HIP; the RAM
fill for the disk tail skip (issue #8).**

**Ornith-1.5-122B (Qwen3.5-MoE, llama.cpp's `qwen35moe`): a new model family on the engine, on HIP and CUDA
([docs/ornith/README.md](docs/ornith/README.md)).**
- The packer takes `qwen35moe` GGUFs (every dense tensor served as stored - Q8_0 through the quantized GEMV, F32 as
  F32 - the experts indexed in place, the NextN block left out).
- The token path: 36 gated delta-net layers (the `gdn.hpp` recurrence, a 4-tap conv, L2-normed q / k, per-head
  gates, a SiLU-gated norm) and 12 full-attention layers (32 heads over 2 KV heads, q / k RMS norms, NEOX RoPE on 64
  dims, FP16 caches, a sigmoid output gate), a plain residual through `rms_q8`, softmax top-8 routing and a shared
  expert behind its sigmoid gate on the common MoE path (the pool, the RAM tier, the CPU / iGPU lane).
- The batched prompt path: the same layers inside the prompt chunk loop - row kernels for the residual, the conv
  with its carried state, the recurrence (a block a value head, the state column in registers), the attention (4
  queries x one KV group a block, an online softmax a pair) - with the common MMQ expert path (`route_kernel` takes
  the softmax gating).
- Measured (unsloth UD-Q4_K_XL, AI PRO R9700 + 8060S lane, a 60 GB RAM tier): decode 23-25 ms a token (41-43 tok/s),
  a 575-token prompt at 233 tok/s; KL against llama.cpp's CPU backend 0.024 over 559 positions (the prompt path
  0.026 over 287) - llama.cpp's own CPU and HIP backends differ by 0.027-0.029 there. The CUDA build compiles
  (not run). Not yet: speculative decoding with the NextN block, snapshots, a layer split, images.
- The verify window for the arch (the engine's n-gram speculative decode, one draft a window by default): the
  token path's layers over the window's columns - the dense GEMVs read once, the recurrence and the conv carried
  through the columns, the attention over the caches, the MoE a column - and a rejected tail replayed out of the
  recurrent states. A copy task 23.5 -> 17.4 ms a token (57 tok/s), `STRATA_DS4_SPEC=3` 13.1 (76 tok/s, 97% of the
  drafts accepted); the greedy tokens match the token path's.
- The GGUF's NextN block as the drafter: a position's cache row from its normed hidden and the next token (eh_proj and
  k / v alone, for every prompt and answer position), up to 3 chained drafts with their probabilities, the decode's
  window verifying them. unsloth's block keeps Q8_0 experts, which the expert kernels do not serve: `tools/nextn_pack.py`
  repacks the block with Q4_K experts through ggml's quantizer, `STRATA_GLM_MTP_GGUF` loads it. Code 22.3 -> 16.9 ms
  a token (59 tok/s, 92% accepted), prose 21.6 -> 20.0 (the drafter's threshold 0.5), the copy task 85 tok/s; without
  the iGPU code 35.7 -> 41.7 tok/s, prose 33 -> 39.
- The decode recurrence through a register-column scan (the state read and written once; the GDN phase 3.0 -> 1.8 ms
  a token) and the conv / norms / gates in fewer launches.
- Debug: `GLM_CB_DIR` seam dumps for the arch under llama.cpp's cb names (`GLM_CB_POS=1` a file a position).
- The prompt path's F32 router (DeepSeek V4.1, Ornith) on HIP through the engine's own tile GEMM: rocBLAS's F32
  GEMM took 15.7 ms a layer inside the engine (a third of an Ornith prompt: 575 tokens 233 -> 359 tok/s on an AI PRO
  R9700) against 0.2 ms for the same shape alone; CUDA keeps cuBLAS.

**DeepSeek V4.1 on AMD: the speed-ups V4 had, at V4.1's shapes
([docs/deepseek41/README.md](docs/deepseek41/README.md)).**
- RDNA expert kernels at V4.1's 5120 / 2304 (gfx1201, gfx1151): IQ2_XS / IQ2_S gate/up, IQ2_XXS / IQ2_XS / IQ3_XXS /
  IQ2_S down - an AI PRO R9700 101 / 106 us a gate/up call of 8 experts (125 / 131 before), the down 46-56 us (67-81);
  the Radeon 8060S lane 249 / 273 (261 / 301). Bit-identical sums.
- The CPU lane: IQ1_S multi-token rows in AVX-512 VBMI; IQ2_S one-token rows back to ggml's dot (faster there).
- hc3 at V4.1's width (5120: 40 blocks, its lagged collapse) with the CPU lane's answer added inside the next layer's
  read, as V4's.
- The verify windows (the batched kind) run on V4.1: the n-gram drafts - a copy task 35.9-36.3 -> 27.7-28.2 ms a token
  with one draft, 24.7-24.8 with three (the greedy tokens identical across 0 / 1 / 3 / 5 drafts).
- Measured, 8 held-out sequences, R9700 + 8060S lane, the tail skip (3, disk) on: unsloth UD-IQ2_XXS 41.1 ms a token at
  KL 0.209 (57.8 / 0.186 without the skip), UD-IQ1_M 37.7 / 0.281, UD-IQ1_S 31.3 / 0.359, nazeshinjite Q2 50.7 / 0.243.
  Against the build before: UD-IQ1_S 43.9 -> 36.9 ms with the lane, 52.0 -> 44.0 without; UD-IQ2_XXS 62.7 -> 60.8 /
  69.6 -> 66.6. The docs now recommend unsloth's UD-IQ2_XXS (300 GB) over nazeshinjite's Q2 (366 GB): the same speed
  at KL 0.186 against 0.228.
- `STRATA_DS4_WIN_TIMING=1` (the window's host phases) and profile marks for the window (`v<T>_*`, `vm_*`).

**The RAM fill: with the disk tail skip, the most routed experts that sit on the SSD alone are read into the RAM tier
in the background (issue #8).**
- The disk tail skip (`STRATA_GLM_TAIL_SKIP_DISK=1`) never computes the experts it leaves out, so they were never read
  and never left the SSD: an expert the routes keep placing at rank 4-6 stayed disk-only and was skipped at every
  route - 16-25 skips a token through a whole session while the disk reads had long dropped to ~0.6 a token (#8,
  @sh-Tx2Lym's reading of the code, which was right).
- `STRATA_GLM_RAM_FILL` (default 2 with the disk tail skip, else 0): after each token up to that many of the most
  routed disk-only experts are queued for the lookahead's reader threads, into a free RAM slot past the routes'
  reserve, else over a colder RAM expert when the candidate's route count beats it by `STRATA_GLM_RAM_FILL_MARGIN`
  (4). A fill reads in chunks, each waiting until no route read is in flight (the SSD serves one stream at full
  speed; a first version that read whole experts beside the routes' reads made their waits 2.4x longer). The routes
  see the expert on the disk until a later boundary makes it live.
- DeepSeek V4.1 nazeshinjite Q2 on an AI PRO R9700 + 8060S lane with `STRATA_GLM_TAIL_SKIP=3 STRATA_GLM_TAIL_SKIP_DISK=1`,
  two held-out sequences each way, alternating: 44.4 / 40.8 ms a token against 46.0 / 41.2 without the fill, KL 0.328 /
  0.227 against 0.333 / 0.232, 16% fewer skips, ~7% fewer disk reads (the fills: ~0.6 experts a token, nearly all over
  a colder RAM expert).
- The engine log sums the skips and the fills (`glm fast tail skip CUDA0: ... RAM fill: ...`).

## v1.3.45 - 2026-10-22

**Setup needs HIP 7.14 or newer - ROCm 10 on Linux, AMD's ROCm SDK 7.14 on Windows - and stops on ROCm 7.0-7.2, which
failed with current drivers on two PCs (issues #1 and #8).**
- The two reports: a ROCm 7.0 pip SDK on an AI PRO R9700 ran up to v1.3.37, then failed every kernel launch after a
  kernel update and a move to amdgpu-dkms 6.19.14 (#1); in a ROCm 7.2.1 container on an RX 9070 XT the RAM tier's
  registration failed (`iGPU lane off (hipHostRegister: invalid argument)`, `glm_fast zero_copy: invalid argument`,
  nothing in `dmesg`) and every request failed (#8). ROCm 10 fixed both with the same driver.
- Setup checks `hipcc --version` (it checked for ROCm 7 before) and, below HIP 7.14, stops with the reason and how to
  get ROCm 10 (Windows: the SDK setup installs, 7.14.1). `ABYSS_OLD_ROCM=1` builds with an older ROCm anyway, with a
  warning. ROCm 10's packages are HIP 7.15; amdrocm 7.14 on Linux passes the check but has not been run here.
- docs/amd (EN/JA): the requirement; "Older ROCm (7.0-7.2)" with both reports and the override; with ROCm 10 the
  kernel's own amdgpu worked on an RX 9070 XT (Linux 7.2.11, NixOS, Docker, no `iommu=pt`, #8), amdgpu-dkms stays the
  fix for `failed to pin userptr`; the troubleshooting row for `kernel launch(es) failed`. README and the manual: the
  toolchain lines.
- The engine's source is unchanged from v1.3.44. Thanks to @sh-Tx2Lym for the RX 9070 XT report and the
  ROCm 7.2.1 / 10 comparison on the same host.

## v1.3.44 - 2026-10-22

**Setup after a switch to another ROCm or CUDA toolkit builds the engine for it (issue #1); docs/amd says which ROCm
and driver an R9700 has been checked with.**
- A build folder configured with another compiler (a ROCm 7.0 pip SDK, then setup again with `ROCM_PATH` at ROCm 10):
  CMake deleted its cache by itself but configured again with the new compiler alone. `STRATA_ENABLE_HIP=ON` and the
  other `-D` options were dropped, the build had no GPU target and did nothing, and setup wrote "engine compiled" over
  the engine built for the old ROCm. Setup now configures from scratch (`cmake --fresh`) when the cache names another
  `CMAKE_<LANG>_COMPILER` than the one it passes: the HIP engine (`build-hip/`), the CUDA engine (`build/`: a newly
  installed toolkit, or `--nvcc`) and the vision encoder. Checked with the real CMakeLists on ROCm 10 under its two
  paths (`/opt/rocm/llvm`, `/opt/rocm/core-10.0/llvm`): before, the second configure left `STRATA_ENABLE_HIP=OFF` and
  `STRATA_PREFILL_MMQ=OFF`; now each switch configures from scratch and keeps them on.
- `./setup-deepseek.sh --nvcc` naming another toolkit than `build/` was configured with now configures again (before,
  the new toolkit was ignored unless the GPUs' architectures changed).
- A config that setup keeps takes the engine's `lib_dirs`. ROCm 7 and 10 share the library names (`libamdhip64.so.7`,
  `libhsa-runtime64.so.1`) and the engine has no RUNPATH, so the old ROCm's `lib` first in `LD_LIBRARY_PATH` would
  have loaded the old runtime into the new engine.
- docs/amd: on an R9700 only ROCm 10 has been checked. A user's ROCm 7.0 pip SDK failed every kernel launch after a
  kernel update and a move to amdgpu-dkms 6.19.14, until the engine was built with ROCm 10. Before that move, Ubuntu's
  kernel 7.0.0-38 with its own amdgpu could not pin the 80 GB RAM tier (`failed to pin userptr`), and amdgpu-dkms with
  `iommu=pt` fixed that. New: "Switching to another ROCm", and a troubleshooting row for `kernel launch(es) failed` on
  every request while `/health` answers. The README and the manual say the same in short.
- The engine's source is unchanged from v1.3.43. Thanks to @potatopote-debug for running it down on their R9700 and
  for the report.

## v1.3.43 - 2026-10-22

**DeepSeek's DSpark drafter for DeepSeek V4 Flash 0731 (opt-in, `./setup-deepseek.sh --dspark`): up to 5 drafted
tokens a step, checked in one verify window - on an AI PRO R9700 without an iGPU, swe-bench 6 tasks 48.4 -> 61.9 tok/s
(+28%), 1,024-token code answers 47-49 -> 63-66; with the iGPU lane 67.3.** Measured on an AI PRO R9700 (OCuLink, PCIe
Gen4 x4) in a Ryzen AI Max+ 395 PC with 94 GB RAM, DeepSeek V4 UD-Q2_K_XL with the Q5_K attention pack.
- **The drafter** (`src/core/dspark.cu`, `STRATA_DS4_DSPARK=<GGUF>`): DeepSeek's DSpark block drafter as bleysg's GGUF
  (`DSpark-drafter-Q2K-Q8-MarkovQ8-0731.gguf`, 6.94 GB, MIT) - 3 DeepSeek V4 layers over the target's layer 40-42
  outputs, a rank-256 Markov head and a confidence head. After each token it proposes the next 5 with a confidence
  each; the leading ones at 0.6 or above (`STRATA_DS4_DSPARK_THR`) go through one verify window behind the token, and
  each is kept when the target's own sample agrees - the samples are the target's, only the time per token changes.
  Its dense weights (Q8_0, 0.57 GB) and every expert (Q2_K, 2.1 GB a stage) sit in VRAM: 6.48 GB. Its context: the
  token path, the window's kept columns and a prompt chunk's last 128 rows leave their layer 40-42 outputs, projected
  into each stage's 256-row K = V ring. A draft runs on the target's kernels (mHC, GEMVs, attention, MoE) and five new
  ones (kv_rows, stream_mean, dspark_route, dspark_head, dspark_markov): ~4.4 ms on the R9700 (a stage's attention
  0.45 ms and MoE 0.63 ms, the head + Markov chain 1.12 ms). Its acceptance matches the numpy reference (4.68 against
  4.705 tokens a step on swe-bench t003). One GPU and DeepSeek V4 Flash only: with V4.1, a layer split or the MTP
  block the engine says why and runs on without it.
- **Repeats first:** when the last 3 tokens occurred before, their continuation (up to 5) is the window's drafts and
  the drafter does not run - while the repeats keep being right. Every step checks the repeat's proposal against the
  tokens that came, a share right per position: below 0.75 at the first position the drafter takes over (new code: 5
  repeated drafts were 22% accepted, and cost the drafter's steps their windows), otherwise the repeat's drafts while
  the product of the shares stays >= 0.5 (swe-bench t025's 5 repeated drafts were 53% accepted)
  (`STRATA_DS4_DSPARK_NGRAM`, `_NGRAM_P`, `_NGRAM_CHAIN`).
- **Verify windows of up to 8 columns, pipelined by groups** (`kVerifyMax` 4 -> 8): the pipelined window runs its
  columns in two groups of ceil(T / 2) on the two hardware queues, batched inside a group (`STRATA_DS4_SPEC_GROUP`):
  2 / 4 / 6 / 8 columns 34-36 / 52-56 / 71 / 88-89 ms against the batched window's 41 / 68.5 / 98 / 133.
  `STRATA_DS4_SPEC_PIPE=auto` (HIP's default) times the two kinds per width now (3 windows each at the same width;
  v1.3.40 compared windows of different widths and once kept batched windows at 78 ms against 56). Dense GEMVs of 2-8
  columns in one launch (wider ones in chunks of 8; bit-identical, the same sums a column). A batched window's
  CPU-lane experts of a layer in one call for all its columns (`STRATA_GLM_CPU_MULTI`; 7,683 columns bit-identical to
  a call a column). A group's VRAM-resident experts in one gate/up and one down launch (`gf::moe_gate_up_cols` /
  `moe_down_cols`, gridDim.z = the columns; `STRATA_DS4_WIN_COLS`, `_CHECK=1`: 2,691 columns bit-identical) - the
  windows no faster (34.1 / 51.7 / 70.9 / 88.2 against 34.7 / 52.4 / 70.0 / 88.7 ms), the drafter's MoE 0.69 -> 0.63 ms
  a stage.
- **The RAM tier with the drafter:** the drafter's 6.5 GB come out of the expert pool, and the tier pinned those
  experts instead: on the 94 GB machine 73.9 GB pinned (67.4 without) left 13 GB free, an 8K prompt took 301 s (10.6
  without), the decode ran at 1.6 tok/s and the server's watchdog restarted the engine. Without the drafter and a pool
  as small (`STRATA_GLM_RESERVE_MB=7200`) the same happened (61 s, 1.6 tok/s). With the drafter the tier keeps its size
  without it (67.0 GB here) and the coldest experts come from the SSD: 0.01 reads a token in the decode, an 8K prompt
  11.2 s. `STRATA_GLM_RAM_GB` still sizes the tier by hand.
- **Setup:** `./setup-deepseek.sh --dspark` downloads the drafter (bleysg's repo at the commit measured, SHA-256
  checked) into `Abyss-data/models/bleysg/DeepSeek-V4-Flash-DSpark-drafter-GGUF/` and adds `STRATA_DS4_DSPARK` to the
  config's env; a new config asks (default no), `--no-dspark` takes it out, `--rewrite-config` keeps it, a layer split
  leaves it out.
- **Without the iGPU lane** (through the server; swe-bench 6 tasks sampled at temperature 1.0, +-5% run to run):
  swe-bench 48.4 tok/s (v1.3.42) -> 61.9 (the drafter's threshold 0.6; 0.7: 61.3, 0.8: 59.8), +16-32% a task (their
  mean 62.7 against 50.5). 1,024-token answers (greedy, 2 runs, the same build without the drafter): code 46.6 / 48.6
  -> 63.4 / 66.4, prose 47.2 / 47.5 -> 50.5 / 51.4. Prompts 8K / 16K 850 / 978-1,028 -> 799 / 977-1,000 tok/s (fewer
  experts in VRAM). The same build without the drafter ran swe-bench at 54.5: its t025 / t030 answers came out long
  and repetitive (6,583 / 7,413 tokens, n-gram drafts 83-92% accepted), its short tasks as fast as v1.3.42's.
- **With the iGPU lane:** swe-bench 67.3 tok/s (v1.3.41: 51.7; the drafter's threshold 0.7 in that run), code 68.5 /
  73.2, prose 51.6 / 53.2.
- **Where the time goes now:** a window's column costs ~9 ms, the CPU lane's time for a token's RAM-tier experts (8.4
  ms: ~93 experts at 88 us, the RAM's ~93 GB/s); over a window the GPU is 89% busy (rocprof, a 3.1-column 45.9 ms
  window: experts ~20 ms, dense GEMVs ~19, mHC 13.5 with the lane's wait, attention ~5).
- **Measured and left out:** a smaller drafter expert cache (128 / 64 slots a stage: 3-5 GB of VRAM back, the target's
  VRAM hits +2 points, drafts 4.7 -> 6.2 / 7.1 ms; kept as `STRATA_DS4_DSPARK_EXPERTS`); keeping drafts by the
  product of their confidences (`STRATA_DS4_DSPARK_CHAIN`); repeats alone at adaptive lengths without the drafter
  (`STRATA_DS4_SPEC_ADAPT=1`: t010 48.5, t025 47.0, code 47.2 against the default n-gram decode's 47.7 / 48.7 / 48.5);
  fixed n-gram drafts of 3 or 5 tokens (3 helps t010 and costs code, 5 costs both).
- **The same results:** without the drafter the token path is unchanged - KL 0.005922 (iGPU lane) / 0.005687 (CPU
  lane) against the CUDA reference, as in v1.3.42. With the drafter loaded the target's logits stay within the
  run-to-run spread: KL 0.005472 (fewer experts in VRAM, 64% hits against 70%, so more on the lane). GLM-5.3-Flash
  Maya-S-v2's nll is identical (1.64344 with the iGPU lane, 1.63961 with the CPU lane). Greedy answers drift from the
  run without speculation after a while, with the n-gram decode as well (t003 at its 374th token, code at the 82nd,
  prose at the 5th): the window's sums differ from the token path's in the last bits and the tier moves' timing varies
  run to run. The first DSpark run of t003 matched all 1,024 tokens.
- **Not checked:** the CUDA build compiles; it was not run (no NVIDIA card attached) - neither the drafter nor the
  windows' changes on NVIDIA, which keeps pipelined windows (`STRATA_DS4_SPEC_PIPE=1`).

## v1.3.42 - 2026-10-21

**AMD (HIP) decode: the GPU waits for the CPU lane's answer with one poller, and two launches a layer fewer - DeepSeek
V4 without an iGPU +2.5-3.6% a token, swe-bench +2.5%, bit-identical.** Measured on an AI PRO R9700 (OCuLink, PCIe Gen4
x4) in a Ryzen AI Max+ 395 PC, DeepSeek V4 UD-Q2_K_XL unless named.
- **Polling the answer slowed the CPU lane itself.** While the GPU waits for the CPU lane's answer it reads the
  host-mapped answer over PCIe, and the CPU's memory serves every read while the lane reads its experts from it: 32
  polling blocks made the lane's own time 7.46 -> 8.43 ms a token. One block polls the host now, the others wait on a
  word in device memory (moe_cpu_wait, and hc3 below).
- **The answer added inside the next layer's mHC read** (`STRATA_GLM_HC_CPU`, deepseek4): no wait kernel of its own -
  hc3's 32 blocks read their 512 bytes each instead of the wait kernel's 8 blocks reading all 16 KB, and the paced
  promotion copies still go out after the answer is read.  Single tokens and the verify window's columns.
- **moe_wait and moe_fetch in one launch** (`STRATA_GLM_WAIT_FETCH`): a route without disk misses goes straight to the
  copies; with misses, block 0 applies the host's response first and the other blocks wait for it.
- The route's request x (16 KB into host memory) in 16-byte stores: 3.8 -> 1.6 us.
- **Without the iGPU lane**, one token at a time, 6 alternating starts: prose 44.45 -> 46.05 tok/s (+3.6%), code 46.50
  -> 47.65 (+2.5%); engine 22.51 / 21.51 -> 21.48 / 20.80 ms a token.  swe-bench 6 tasks with drafts (temperature
  1.0, +-5% run to run): 47.2 -> 48.4 tok/s, windows 30.3 -> 29.5 ms, single tokens 22.9 -> 22.2.
- **With the iGPU lane**, 2 alternating starts: prose 50.95 -> 51.85 tok/s, code 52.45 -> 53.65.
- **The same results:** KL 0.005687 (CPU lane) / 0.005922 (iGPU lane) as in v1.3.41; greedy answers with drafts
  (pipelined windows, gate off) identical to v1.3.41's; GLM-5.3-Flash Maya-S-v2's nll identical (1.64344 with the iGPU
  lane, 1.63961 with the CPU lane, no speed change there); DeepSeek V4.1 (nazeshinjite Q2, 8 held-out sequences,
  its SSD reads through the one-launch wait + fetch) KL 0.2280 against 0.2284 before (a run before v1.3.40's
  keep-alive), 58.1 ms a token, 0-7 late iGPU calls a sequence.
- HIP only by default: NVIDIA keeps the separate kernels (`STRATA_GLM_HC_CPU=1`, `STRATA_GLM_WAIT_FETCH=1` turn them on
  there, not measured).  The CUDA build compiles; it was not run (no NVIDIA card attached).
- Measured and left out: merging a verify window's CPU-lane requests (the pipelined window is GPU-bound: 29-31 ms a
  window with the iGPU lane, 30-33 with the CPU lane); ROCm's dispatch settings (`HSA_ALLOCATE_QUEUE_DEV_MEM`,
  `HIP_FORCE_DEV_KERNARG`, `ROC_SYSTEM_SCOPE_SIGNAL=0`, `DEBUG_CLR_AQL_DEV_QUEUE`, `AMD_DIRECT_DISPATCH=0`: a dependent
  kernel takes ~3 us whatever); the CPU lane's threads (12-28 all ~90 us an expert: RAM-bound); huge pages for the RAM
  tier (the CPU reads 120 GB/s either way); the answer pushed into VRAM through the 32 GB BAR (a round trip 16.7 ->
  15.8 us).
- Known, also before this version: answers can differ slightly between runs.  A token boundary makes a background tier
  move live once its copy has landed (`cudaEventQuery`), so whether an expert runs on the GPU (q8_1) or on the CPU lane
  (q8_K) at a given token depends on the copy's timing.

## v1.3.41 - 2026-10-21

**The CPU lane's IQ2 / IQ3_XXS rows in AVX-512 with the grids looked up in registers: decode on one GPU without an
iGPU +8-10%, bit-identical.** Measured on an AI PRO R9700 (OCuLink, PCIe Gen4 x4) in a Ryzen AI Max+ 395 PC (Zen 5,
16 cores, ~113 GB/s from RAM), DeepSeek V4 UD-Q2_K_XL unless named.
- **Why:** without an iGPU the CPU threads compute the RAM-tier experts (the CPU lane). ggml-cpu's AVX2 dots for
  these formats rebuild every weight from table lookups in memory, so the lane read ~65 GB/s of the RAM's ~113: a call
  with one expert took 147 us, each more expert ~124 us.
- **`src/kernels/cpu/iq_avx512_vbmi.cpp`** (IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS, one token or several): the IQ2 grids
  hold only the bytes 8 / 25 / 43 and IQ3_XXS's only 4, 12, ..., 52, 62, so each entry is a 16-bit code. The codes stay
  in registers (IQ2_S's are read from L1) and vpermt2w looks 32 entries up at once; vpmultishiftqb + vpshufb turn them
  into the grid bytes, vpermi2b turns the 7-bit sign indices into ksigns_iq2xs's masks, and maddubs + vpdpwssd take
  ggml's integer steps. A block is decoded once for up to 4 tokens (verify windows, prompt chunks). Each token's
  result is bit-identical to ggml-cpu's dot: checked against it at every start (a mismatch keeps v1.3.40's rows), and
  `native_rows_exact_test` checks 1-11 tokens.
- **An expert** (glm_cpu_bench): one thread 1,175 -> 665 us (an IQ2_XXS gate/up 848 -> 424); 16 threads 109 -> 90-102
  us, memory-bound now (~89 GB/s).
- **Decode without the iGPU lane, one token at a time:** 41.8-42.8 -> 46.1-46.5 tok/s; GLM-5.3-Flash Maya-S-v2 +6-9%,
  DeepSeek V4 huihui Q2 +3-5%.
- **swe-bench, 6 tasks with drafts** (temperature 1.0, +-5% run to run): 49.6 tok/s without the iGPU lane (v1.3.39:
  36.4), 51.7 with it (v1.3.39: 42.4). Prompts without the lane 8K / 16K 844 / 977-1,026 tok/s, about as with it.
- Needs AVX-512 with VNNI and VBMI (Zen 4 / Zen 5, Ice Lake and later: the check the other AVX-512 rows use); other
  CPUs keep v1.3.40's rows. `STRATA_NO_IQ512_VBMI=1` turns these off.
- KL against the reference, 1,000 tokens, with the CPU lane: 0.005687, the same as v1.3.40.
- Measured and left out: more VRAM promotion churn (hits 77-79% but 40-43 tok/s: the PCIe copies hold up the lane's
  host-mapped reads; 4/16 stays); HIP graphs (a launch costs 0.9-1.7 us on the host, and a kernel switch ~2.3 us on
  the GPU either way: only fewer kernels would help). Expert deferral (`STRATA_GLM_DEFER=1`, lossy, off by default)
  without the lane: 53.0-53.2 tok/s at KL 0.059 (the reference's top token 90% of the time, 97% off) - now in the
  manual's row.
- The CUDA build compiles; it was not run (no NVIDIA card attached). The CPU rows are the same code in both builds.

## v1.3.40 - 2026-10-21

**AMD AI PRO R9700: prompts ~2x (ROCm's single hardware queue handled), decode +17% (gfx1201 kernels), the verify
window chosen by timing; the iGPU lane kept awake through DeepSeek V4.1's SSD waits.** Measured on an AI PRO R9700
(OCuLink, PCIe Gen4 x4) + Radeon 8060S lane, DeepSeek V4 UD-Q2_K_XL unless named.
- **Prompts: 8K / 16K 454 / 599 tok/s (v1.3.39, one hardware queue) -> 866-995 / 999-1,011.**
  - The prompt's host lane waited for its expert inputs with a stream sync. With every stream in one hardware queue
    (`GPU_MAX_HW_QUEUES=1`, which R9700 guides set against a MES firmware's idle power) that waited for all the other
    streams' earlier work too, 120-150 ms a layer. It waits for an event after the copies now (the same on CUDA).
  - **`GPU_MAX_HW_QUEUES=2`**: setup writes it into HIP configs, and the server passes it when neither the shell nor
    the config sets it. 8K / 16K: one queue 586-650 / 676-684 tok/s, ROCm's 4 653-737 / 748-756, two 866-995 /
    999-1,011; idle power 12 W on one and two alike. A config from an older setup: add it to `env`, or run setup again.
  - HIP's prompt sub-batch is 1,024 (was 256): +8-10% (DeepSeek V4), +13-15% (GLM-5.3-Flash Maya-S-v2) on its own.
  - The iGPU lane's fused int8 prompt kernel was looked up on HIP device 0 - beside a discrete Radeon, the card - so
    the iGPU's prompt experts ran the one-row kernels. It is looked up on the iGPU now (as beside an RTX 5090).
  - The fused kernel's barriers wait for LDS only on gfx11 / gfx12: no measured change, the same results.
- **Decode** (one token at a time, no drafts): 22.0-22.4 ms a token (44.7-45.5 tok/s) -> 18.9-19.0 (52.2-52.9).
  - **Grid padding** (`STRATA_GLM_GRID_PAD`, HIP): a gfx1201 dispatch whose waves end at, or just below, a multiple
    of the GPU's wave slots holds up the next dispatch by 8-14 us (ROCm/TheRock#9300); DeepSeek V4's 4096-row GEMVs
    and expert downs hit it ~275 times a token. A few blocks that return at once: 22.2 -> 20.2 ms, bit-identical.
  - **A token's small GEMVs of several types in one launch** (`STRATA_GLM_MV_FUSE`, HIP; a small GEMV costs 15-29 us
    on gfx1201 whatever its size): 20.2 -> 19.5-19.9 ms. Not bit-identical to the typed kernels.
  - **The RDNA decode expert kernels on gfx1201** (gfx1100's gate/up and down): ~20% faster each, 19.4-19.5 ->
    18.9-19.0 ms a token, bit-identical (`STRATA_HIP_EXPERTS_LEGACY=1`: the old ones).
  - Without the iGPU lane (the CPU threads compute the RAM-tier experts): 23.4-23.9 ms (41.8-42.8 tok/s).
- **The verify window** (`STRATA_DS4_SPEC_PIPE`): on HIP the first windows time the pipelined and the batched kind (3
  each) and the faster stays. The R9700 keeps the batched one: 2-token windows 30.6 against 44.5 ms with one hardware
  queue (swe-bench 6 tasks 42.3 / 41.9 -> 50.2 / 46.1 tok/s), 14.1 against 14.9 ms a token with two. NVIDIA keeps the
  pipelined window (`auto` times it there too; not checked on an NVIDIA card yet).
- **DeepSeek V4.1: the iGPU lane's keep-alive** runs 500 ms after a route (`STRATA_GLM_IGPU_POKE_MS`, was 20). The SSD
  waits between routes let the iGPU sleep, and its next call took 21-27 ms (the CPU threads took it over):
  nazeshinjite Q2, the slowest of the 8 held-out sequences, 80.4 -> 65.6 ms a token, 123 -> 3 late calls.
- **Setup** keeps the 3 GB desktop reserve only on a GPU with a screen connected: an eGPU beside an APU's desktop has
  none (~380 more DeepSeek V4 expert slots on an R9700).
- **GLM-5.3-Flash Maya-S-v2**: prompts 8K / 16K 417-421 / 539-543 tok/s (one queue, 2026-10-20) -> 644-716 /
  797-843; decode unchanged (34.3-38.3 tok/s).
- KL against the reference, DeepSeek V4, 1,000 tokens: 0.005922 with the iGPU lane (v1.3.39: 0.005195; the one-launch
  GEMVs' sum order - `STRATA_GLM_MV_FUSE=0` gives 0.005195 again; the CUDA build's own 0.005939), 0.005687 with the
  CPU lane (0.0059). The CUDA build compiles; it was not run this time (no NVIDIA card attached) - its kernels are
  unchanged, the prompt's event wait and the keep-alive window apply to it too.
- `STRATA_GLM_SVC_STAT=1` also prints the CPU lane's calls by their expert count (an R9700 host: 147 us for one
  expert, ~124 us for each more - the CPU's IQ2_XS / IQ3_XXS dots, not the call, take the time).
- Docs: MANUAL (the new settings), docs/amd (`GPU_MAX_HW_QUEUES`, two troubleshooting rows).

## v1.3.39 - 2026-10-21

**AMD: a discrete Radeon (AI PRO R9700) with a Ryzen AI Max's iGPU as its lane, +12-46% decode; GPUs named by PCI
address (`gpu_pci`); an AMD install guide (docs/amd).**
- **The iGPU lane under the HIP engine.** On an R9700 + Radeon 8060S the iGPU computes the RAM-tier experts as it does
  beside an RTX 5090 (an expert 0.040 ms against 0.10-0.13 on the CPU): swe 6 tasks, CPU lane -> iGPU lane, DeepSeek V4
  UD-Q2_K_XL 36.4 -> 42.4 tok/s, huihui Q2 33.9 -> 38.1, GLM-5.3-Flash Maya-S-v2 25.8 -> 35.8, Maya-S24 28.2 -> 41.2;
  prompts unchanged. KL against the CUDA build 0.0052 (0.0059 with the CPU lane).
  - `libabyss_igpu.so` is built for HIP engines too, with the engine's architectures as well as the iGPU's: HIP
    refuses a library's kernels on every GPU when any visible GPU has no code in it.
  - The lane picks the integrated GPU itself and keeps the engine's device current outside its calls; memory the
    engine pinned already is read in place.
  - The server lists the iGPU after a single discrete HIP GPU (`HIP_VISIBLE_DEVICES=0,1`; `STRATA_GLM_IGPU=0` or a
    layer split: as before). GLM-5.3-Flash's automatic layer split no longer picks the iGPU (it ran swe at 11.7 tok/s).
- **`gpu_pci`.** HIP numbers the GPUs in the driver's boot order, which flips when an eGPU is attached after boot or
  the buses are renumbered. Setup writes the cards' PCI addresses into the config, and the server maps them to the
  current numbers at each start. Windows and older configs keep the numbers.
- **docs/amd** (English and Japanese): the amdgpu driver, ROCm 10's per-architecture packages (an R9700 needs
  `amdrocm10.0-gfx1201`, or its first prompt hangs in rocBLAS), why `HSA_OVERRIDE_GFX_VERSION` must not be set (ROCr
  fails on gfx12), checks, a discrete Radeon + the iGPU, Windows, troubleshooting. MANUAL and README link it.
- The CUDA build is unchanged in its answers and speed: on an RTX 5090 + Radeon 8060S lane, KL 0.005939 (identical to
  v1.3.38), DeepSeek V4 UD-Q2_K_XL decode 94.7-98.0 tok/s, swe 6 tasks 103.4 (104.8 before), prompts 8K 1,646-1,989 /
  16K 2,599-2,729 - all within the run-to-run spread.

## v1.3.38 - 2026-10-20

**DeepSeek V4.1: unsloth's GGUFs load (llama.cpp PR 30817's layout); UD-IQ1_S (233 GB) runs 32% faster than the
nazeshinjite Q2 for lower quality; a supported-models table in the README.**
- **unsloth/DeepSeek-V4.1-Flash-1017-GGUF** (and other GGUFs from llama.cpp PR 30817, likely Maya-S V4.1): one
  `per_layer_token_embd.weight` Engram table (`deepseek41.ple.*` keys, global head offsets), `engram_gate` with the
  q / k norms folded in, `attention.kv_source_layers` / `attention.indexer.*` keys. `tools/iq_pack.py` writes the pack
  (BF16 `indexer.proj` is widened to F32 like F16); the engine reads the folded gate with a ones vector for the key norm.
  The nazeshinjite and mrfakename GGUFs pack as before (same engram.txt).
- **UD-IQ1_S** on an RTX 5090 + Radeon 8060S lane, tail skip: **21.9 / 22.0 ms a token** (was 32.3 / 32.4 with the
  nazeshinjite Q2; disk waits ~3,750 -> ~2,300); the 8 held-out sequences (exact routing) KL 0.228 -> 0.355, same
  top-1 79.2% -> 75.0%, ppl 9.68 -> 10.80. A server chat answered correctly at 38.5 tok/s. Pack recipe and table in
  [docs](docs/deepseek41/README.md#ggufs-that-load). Only UD-IQ1_S was measured; other unsloth quants share the layout.
- **README / README.ja**: a "Supported models" table (DeepSeek V4, V4.1, GLM-5.3-Flash GGUF / EXL3, with what was
  measured and what is untested).

## v1.3.37 - 2026-10-20

**DeepSeek V4.1: the iGPU lane's Q2_K down 31% faster; `STRATA_GLM_ROUTE_AFFINITY_RAM` measured (0.08: -8-12% a token
for KL +0.003).**
- **The lane's Q2_K down** (nazeshinjite's V4.1 Q2 experts) runs 8 lanes a row on whole 256-value super-blocks, the
  products and min terms in integers: on a Radeon 8060S the down kernel 53.9 -> 37.1 us for two experts (144 -> 209
  GB/s, the gate/up's level), a lane call 170 -> 155 us, V4.1 decode -2% (33.5 -> 32.7 ms a token). Not
  bit-identical to the old dot (another sum order): KL 0.2294 -> 0.2279 on the 8 held-out sequences (exact routing).
  `ABYSS_IGPU_Q2K_NR=0` for the old kernel. DeepSeek V4 and GLM-5.3-Flash are unchanged (KL 0.005939 as before).
- **`STRATA_GLM_ROUTE_AFFINITY_RAM`** (opt-in, from v1.3.36) measured on V4.1 with the tail skip: `0.08` reads 22%
  fewer experts from the SSD, -8-12% a token, KL 0.2406 -> 0.2438, ppl 9.76 -> 9.81; `0.16` -12-20% at KL 0.2501
  ([docs](docs/deepseek41/README.md#options-for-this-model)).
- `STRATA_GLM_ROUTE_PROF=1` (diagnostics): the route kernel's SM cycles per phase. DeepSeek V4 on an RTX 5090, 15 us
  a route: the request's system fence 6.3 us, the plan 3.4, the top-k 2.4 - too little to chase (~1% a token).

## v1.3.36 - 2026-10-19

**EXL3 on the iGPU lane 16% faster; DeepSeek V4.1's Engram reads off the token's path; opt-in route affinity and a
V4.1 Q5_K dense pack.**
- **EXL3 (GLM-5.3-Flash sc_2.10bpw): 22.4 -> 18.8 ms a token** on an RTX 5090 + Radeon 8060S lane. The trellis
  codebook's byte sum is one `v_sad_u8` on HIP (it compiled to ~5 instructions; bit-identical, 19.6 ms), and the decode
  GEMV's dot goes two halves at a time through `v_dot2_f32_f16` on RDNA 3 / 4 (another sum order: nll 1.5913 ->
  1.5959, inside the run-to-run range; `STRATA_EXL3_NO_FDOT2` at build time keeps the old form). The gap to the GGUF
  Maya-S-v2 (15.4 ms) is 1.2x, was 1.5x.
- **DeepSeek V4.1 Engram**: a token's 48 rows are read by a background thread while layer 0 runs and layers 1 / 14
  wait for them on the GPU (`STRATA_DS41_ENGRAM_ASYNC`, on; -0.5 ms a token, same logits); a prompt chunk's rows are
  read into the row cache right after its hash (`STRATA_DS41_ENGRAM_PREFETCH`, 8 threads; a 1K-token prompt's Engram
  1.7-1.9 -> 0.6 s, the prompt -6-7%).
- **The iGPU lane**: a route with SSD reads starts its lane before the reads (`STRATA_GLM_IGPU_EARLY`, on; V4.1 -2%,
  same logits); the lane takes the GPU's q8_1 input from the request (`STRATA_GLM_IGPU_XQ`, on; bit-identical: DeepSeek
  V4 KL 0.005939 as before); the RDNA IQ2_XXS gate/up kernel also runs V4.1's 5120 / 2304 shape (lane -3.5-7%,
  bit-identical; `ABYSS_IGPU_GU16_4096=1` for the old rule).
- **`STRATA_GLM_ROUTE_AFFINITY=<a>`** (opt-in, after Maya #252): a VRAM-resident expert's routing score gets +a, its
  weight stays the router's. GLM-5.3-Flash Maya-S-v2 at `0.04`: 15.4 -> 14.1 ms a token, VRAM hits 56 -> 69%, nll
  1.635 -> 1.631 (KL 0.043 to the default's logits). `_RAM` does the same for the RAM tier (not measured yet).
- **DeepSeek V4.1 Q5_K dense pack** (optional): `attn_q_b` / `attn_output_a` / `attn_output_b` at Q5_K, dense 8.14 ->
  6.50 GB, +177 VRAM slots, 10-15% faster a sequence, KL 0.2416 -> 0.2508 on the 8 held-out sequences
  ([how](docs/deepseek41/README.md#a-lighter-dense-pack-q5_k)). `tools/requant_dense.py` now keeps a GGUF's custom
  alignment (V4.1's 16 KB); before, its output was shifted and `iq_pack.py` refused it.
- V4.1 lookahead: a demand read waits on an in-flight lookahead read inside the streamed fetch
  (`STRATA_GLM_AHEAD_MERGE`, on; only with `STRATA_GLM_AHEAD`, which stays off: 37.4 against 34.9 ms without it on a
  3.4 GB/s SSD).
- Measured and dropped: unrolling the lane's K loop and a multi-expert down kernel (slower), GLM-5.3-Flash
  `STRATA_GLM_DEFER=1` on Maya-S-v2 (-19% but nll +0.063).

## v1.3.35 - 2026-10-19

**EXL3 quants of GLM-5.3-Flash (exllamav3), experimental; the installer says which quant suits the PC.**
- **The engine reads EXL3** - exllamav3's trellis-coded quants, in place from their safetensors - with Project Maya's
  EXL3 support (by @needmorevram, after exllamav3's format and kernels; Maya 25cbbf3, the kernels at v1.1.15): the
  packer (`tools/exl3_pack.py`), the GPU kernels (tensor-core tile decode on RTX 30+, CUDA cores before), the prompt
  path (light experts on the tensor-core kernels, the rest decoded to FP16 for cuBLAS with their rows rotated) and the
  CPU lane's split-K AVX-512 / AVX2 kernels (0.118 ms an expert on 16 Zen 5 threads).
- **The iGPU lane computes EXL3 experts** (new in Abyss): `libabyss_igpu.so` builds the EXL3 kernels for the APU and
  `abyss_igpu_experts_x3` runs a route's RAM-tier experts on the registered RAM tier (0.088 ms an expert on a Radeon
  8060S). An EXL3 expert never reaches the ggml-type kernels; a path without EXL3 kernels uses the CPU's.
- **Measured** (RTX 5090 + Radeon 8060S lane + 94 GB RAM, glm_ids4k's last 1,000 tokens): turboderp's sc_2.10bpw
  (88.3 GB) nll 1.591-1.598, top-1 63.3-63.7%, 22.4-22.7 ms a token; Maya-S-v2-IQ2_XXS (96.5 GB) 1.634 / 62.3% /
  14.8 ms. Better text at 8 GB less, at about two thirds of the decode speed on this lane.
- **The installer** (`./abyss.sh --setup`) offers `EXL3-sc_2.10bpw` (new, pinned to 8d2eca0e) and `EXL3-3.05bpw`
  beside the GGUFs, every file checked by size and sha256, and says what each suits on this PC: recommended (and the
  default) when RTX 30+ cards hold 80% of it, a quality option with an APU iGPU or an AVX-512 CPU for the RAM tier,
  not for a CPU with AVX2 only, or "experts would come from the SSD". Each quant has its own config and start script,
  so a GGUF and an EXL3 install sit side by side. NVIDIA only in the setup.
- **`STRATA_GLM_X3_SPLIT`** (opt-in): the CPU threads compute a share of each EXL3 route while the iGPU computes the
  rest. Slower on a Ryzen AI Max+ 395, whose CPU and iGPU share power and heat (22.7 ms alone vs 23.5-32.6 split).
- GGUF models are unchanged: GLM-5.3-Flash Maya-S-v2 KL 0.000000 against v1.3.34's logits, DeepSeek V4 KL 0.005939 as
  before.
- Docs: [docs/exl3/README.md](docs/exl3/README.md), an EXL3 section in the manuals; exllamav3's MIT notice in
  `third_party/exllamav3/LICENSE`.

## v1.3.34 - 2026-10-19

**DeepSeek V4.1 on Windows: the Engram tables build and read (issue #6).**
- `src/core/dsv41_fast_path.cu` used POSIX calls only (`<unistd.h>`, `O_CLOEXEC`, `posix_fadvise`, `pread`), so it
  did not compile with MSVC / TheRock ROCm, and with them patched over, the `(off_t)` offset cast cut the tables'
  offsets (162 GB / 264 GB into nazeshinjite's Q2) to Windows' 32-bit `off_t`: rows came from the wrong place and the
  engine stopped with "an invalid Engram row (NaN code or scale)". On Windows the tables are now opened with
  `CreateFileA` (`FILE_FLAG_RANDOM_ACCESS | FILE_FLAG_OVERLAPPED`) and read with an overlapped `ReadFile` at the full
  64-bit offset, each reader thread waiting on its own event - the 16 Engram readers run at once, as the expert reads
  do (a synchronous handle would read one at a time). Linux is unchanged: on Lucebox's held-out sequence 0 the same
  logits as v1.3.33 (KL 0.184819, 49,104 rows read) and the same speed (55.9-56.6 against 56.2-56.8 ms a token,
  cooled SSD, alternating runs). Thanks to @ozz-sun for the analysis and the Windows run (RX 7900 XT, 10.55 tok/s).

## v1.3.33 - 2026-10-19

**Docs: DeepSeek V4.1 and what it changes against V4; the documents brought up to date.** No code change.
- **[docs/deepseek41/SPEC.md](docs/deepseek41/SPEC.md)** (new): V4.1 Flash's forward pass as a delta against V4's
  spec - the layer roles (four shared KV slots from layers 2 / 8 / 14 / 20, eight index sources whose top-512 the
  layers between reuse), the ratio-2 / ratio-1 compressors, the candidate blocks past 16K, the Engram hash, row format
  and gate, the lagged hyper-connection pre, the head without `output_hc_*`, the router without hash layers, the chat
  tokens - each with where Abyss implements it, what it does not run yet, and where ds4 and llama.cpp's PR disagree.
- **[docs/deepseek41/README.md](docs/deepseek41/README.md)**: a V4 / V4.1 comparison table and diagram, how to run it
  (a config with the speed settings, the memory-capped scope), v1.3.31's numbers (8 held-out texts 35.9 ms a token,
  KL 0.241; swe-bench's first 35 tasks 51.6 tok/s, 34 of 35 resolved), the v1.3.31 switches, the options measured
  worse.
- **README / README.ja**: V4.1 in the title, highlights, performance (its own table), how it works (what changes, a
  diagram), correctness, docs and roadmap; the 60-task swe-bench row for V4 (~107 tok/s); the RTX 5090 + RTX 3090
  row at the v1.3.26-1.3.27 split (87-90 tok/s); the Japanese README had no V4.1 at all and still said 82-84 tok/s.
- **MANUAL / MANUAL.ja**: a DeepSeek V4.1 section; settings rows for `STRATA_GLM_STREAM_FETCH`,
  `STRATA_GLM_CPU_PIN` lists, `STRATA_GLM_TAIL_SKIP_DISK`, `STRATA_GLM_DISK_LANE` and the Engram cache / readers;
  V4.1's limits (and that long chats need v1.3.32).
- **docs/deepseek4/PORT.md**: the speed table at v1.3.21-1.3.27, the steps from v1.3.18 to v1.3.28, the open items
  (the layer split has speculative decoding and prestaging since v1.3.26 / v1.3.27).

## v1.3.32 - 2026-10-19

**DeepSeek V4.1 crashed on the 16,385th token of a chat; the server now restarts an engine whose CUDA context is
lost.** Found by a swe-bench run: a 15K-token reasoning ended in `an illegal memory access was encountered` (Xid 13,
an out-of-range address), and the 125 attempts after it came back empty.
- **The cause**: the DSA top-k selection (`dsa_topk.cuh`, shared with DeepSeek V4's indexer, which takes 512 pools)
  held 1,024 winners, and V4.1's candidate blocks ask for up to 2,048 (`cand_blocks`, blocks of 8 tokens). Past 8K
  tokens (more than 1,024 blocks) the selection ran from corrupt ranks - a quality loss nothing reported; past 16K
  (2,048 winners among more blocks) it wrote the selection out of range, and every later launch failed the same way.
  The winners' arrays now hold 2,048 and the rank and output loops cover them; the parity test runs the V4.1 widths
  (1,025 and 2,048 winners, up to 250K pools: 228 of 228 cases match the reference order). Reproduced and fixed with
  24,005 tokens through the decode path (crashed at 16,384 before; 24.9 ms/token after). DeepSeek V4 KL 0.005939 and
  GLM-5.3-Flash S-v2 0.000000 unchanged (their selections take 512 or fewer).
- **serve**: an engine `ERR` naming a CUDA error that ends the context (illegal memory access, unspecified launch
  failure, device-side assert, ...) now ends the engine process, and the next request starts it again (as after a
  crash, issue #27) instead of every request failing until someone restarts the server. The streamed error event is
  unchanged (`{"error": {"type": "server_error", ...}}`, then `[DONE]`).

## v1.3.31 - 2026-10-18

**The iGPU lane's multi-second stalls are gone, and a disk-landed expert reaches VRAM while the SSD is still
reading it.** DeepSeek V4.1 Flash 1017 on RTX 5090 + Radeon 8060S lane + 93 GB RAM (nazeshinjite's Q2,
`STRATA_GLM_TAIL_SKIP=3` + `_DISK=1`, the speed config), Lucebox's 8 held-out sequences:
- **RAM tier in transparent huge pages** (`STRATA_GLM_RAM_THP`, default on, Linux). The lane's APU driver
  re-validates the registered tier's pages when its MMU notifier fires (`svm_range_restore_work hogged CPU` in the
  kernel log); with the tier in the driver's 4 KB pinned pages that took 15-24 s, during which the CPU lane took the
  calls (7 such stalls in 8 x 1K tokens). The tier now comes from an mmap with `MADV_HUGEPAGE` on as much of it as
  the free 2 MB blocks cover (the rest stays 4 KB pages, so the faults never compact memory - that had tripped
  systemd-oomd) and is registered from there, on one NUMA node too. 47.5 of a 60 GB tier in huge pages, the lane
  registers it in 255 ms (was 390), no stall in 17 x 1K tokens; the sequences that had stalled: 47.5 / 40.2 / 32.7
  / 34.6 -> 35.3 / 30.3 / 29.3 / 29.1 ms/token. `STRATA_GLM_RAM_THP=0`: the driver's pages as before.
- **Streamed fetch** (`STRATA_GLM_STREAM_FETCH`, default on). The service thread read a missed expert's 24 chunks
  into its RAM landing slot and only then let the device pull the 10 MB over PCIe, so the pull (~1.5 ms at Gen4 x4)
  ran after the read (~3 ms) on the token's critical path. The device now copies each chunk as it lands (a ready
  bit per chunk), PCIe running behind the SSD; only the last chunk's copy stays exposed. seq0 512 tokens 43.6 ->
  39.5 ms/token, logits identical. `=0`: the whole-blob fetch after the read.
- Together: 8 sequences 35.9 ms/token (27.9 tok/s; was 34.2 at v1.3.29 and 39.3 with the streamed fetch alone,
  both with stalls in the mean), 29-37 ms on 7 of them; one sequence 67 ms with the SSD's reads 2.5x slower for
  that run (disk waits 34 s against 10-15 s, no lane stall - the ORICO NVMe has such spells, and runs slower when
  warm: a sequence re-run back to back went 30.5 -> 39.2 ms/token at 51 -> 56 C). KL 0.2408 against the
  unquantized 1017's top-256 (0.2399 before; the tail skip's choice depends on which experts are on disk at the
  time). DeepSeek V4 KL 0.005939 and GLM-5.3-Flash S-v2 0.000000 unchanged.
- Measured worse and left off: `STRATA_GLM_SEED_PRIOR=1` (LFU counts seeded from the pack's routing profile:
  46.8 -> 48.5 ms/token) and `STRATA_GLM_DEMOTE_TIES=1` (a VRAM victim demoted instead of dropped on equal
  counts: 46.1, RAM re-reads up).

## v1.3.30 - 2026-10-18

**DeepSeek V4.1 chats fixed.** The ds4-layout V4.1 GGUFs (antirez's converter: nazeshinjite's, Lucebox's) mark the
48 added chat tokens as normal tokens, so v1.3.29's server split `<｜User｜>`, `<｜Assistant｜>`, `</think>`,
`｜DSML｜` ... into characters and the model answered with end markers written out as text (`2<｜end▁of▁sentence｜>`,
`Hello!<|end|>`). The tokenizer now restores the types DeepSeek V4's GGUF carries (control for `<｜...｜>` and
`<|EOT|>`, user-defined for `<think>`, `</think>`, `｜DSML｜`, `<dsml:`, `</dsml:`) when it reads a DeepSeek GGUF and
when it loads a pack, so a pack made with v1.3.29 works without re-packing. Greedy answers are now `2`, `Hello`,
`東京`. The quality numbers of v1.3.29 stand: they were measured on token ids, which this did not touch.
Also: the tools tests know the `deepseek41` packer arch (v1.3.29's CI failed on the old count of four).

## v1.3.29 - 2026-10-18

**DeepSeek V4.1 Flash (1017)** runs on the fast path ([docs/deepseek41/README.md](docs/deepseek41/README.md)): the
V4.1 attention (four shared KV slots, ratio-2 / ratio-1 compressed rows, index-source reuse, candidate blocks), the
lagged hyper-connection pre, and the Engram tables read row by row from the GGUF. Decode, the batched prompt path and
conversation reuse; both GGUF layouts (ds4 / antirez and llama.cpp's PR). RTX 5090 + Radeon 8060S lane + 93 GB RAM,
against the unquantized 1017's top-256 on Lucebox's 8 held-out sequences:
- nazeshinjite's Q2 (IQ2_XXS / Q2_K experts, 1017 imatrix): 17.7 tok/s, KL 0.229, top-1 agreement 79.2%.
- Lucebox's Q8_0 dense + 8-bit Engram with mrfakename's Q2_K/Q3_K experts: 8.5 tok/s, KL 0.168, 83.4%.
- The same GGUF as llama.cpp's V4.1 PR: teacher KL 0.639 against its 0.636. A chat's second turn reuses the first:
  44 s -> 4.7 s of prompt for 1,132 tokens, the same text.

Also:
- **serve**: a reasoning ends only at the special `</think>` token (GLM, DeepSeek V4 / V4.1). V4.1 wrote the tag as
  text while explaining a chat template, and the rest of its reasoning went out as the answer.
- **HIP / Windows** (#2, #3, #4): `-O3 -DNDEBUG` on every non-Debug HIP build (a toolchain with an empty
  `CMAKE_HIP_FLAGS_RELEASE` built the kernels at `-O0`: 1.30 tok/s instead of ~45 on an RX 7900 XT);
  `cudaMemcpyKind` in the HIP compat header (v1.3.28 broke the HIP build); no `M_PI`; quieter Windows warnings;
  `setup-deepseek.bat` (Windows' `./setup-deepseek.sh` - `START-ABYSS.bat` installs GLM-5.3-Flash); a tuning hint
  for Radeon cards on Windows; the MSVC 14.51 / TheRock 7.14.1 header workaround in
  [docs/maya/AMD_HIP.md](docs/maya/AMD_HIP.md).
- **CPU lane**: `STRATA_GLM_CPU_PIN=<CPU list>` (e.g. `0-15`) pins the workers with one GPU too, and pinning works on
  Windows (it was Linux-only and only for a split's pools).
- **iGPU lane**: the RDNA dot for the lane's down (IQ2_XXS / IQ3_XXS / IQ2_S) and DeepSeek V4's IQ2_XS gate/up -
  lane time -4-5%, decode about +1%, bit-identical sums; a stall is logged as a range (an idle server made the old
  "finished after" read minutes).
- **New options, off by default**: `STRATA_GLM_TAIL_SKIP_DISK=1` (the tail skip leaves out only disk-only experts),
  `STRATA_GLM_DISK_LANE=1` (a disk read computed by the lane in RAM), `STRATA_GLM_AHEAD_TOP=<n>`,
  `STRATA_GLM_RAM_THP=1` (transparent huge pages for the RAM tier), `iq_pack.py --first-wins`,
  `requant_dense.py --from=<types>`.
- GLM-5.3-Flash and DeepSeek V4 are unchanged: KL 0.000000 (GLM S-v2) and 0.0058 (V4) against their references.

## v1.3.28 - 2026-10-17

Decode right after a prompt is no longer slow.  The prompt borrows part of the VRAM expert pool, and the token
boundaries afterwards copied the experts back in 24 at a time (7-8 MB each); the next token's first host-mapped reads
(the table edits, the embedding row) waited until all of those copies had landed, so the GPU idled ~20 ms a token.
The copies (these refills and the swaps' promotions and demotions) now go out in pieces of up to 1 MB a MoE layer,
after the layer's CPU-lane answer, while the next layer's mixer runs.  RTX 5090 + Radeon 8060S lane:
- GLM-5.3-Flash AJ-IQ2_XXS: the tokens after an 8K / 16K prompt 14-17 ms (were 35-39 ms for 10 / 16 tokens); the
  first 20 tokens 305-352 ms (581-711).
- DeepSeek V4 Flash (q5k pack): 11-13 ms (were 16-20 ms for 20-28 tokens); the first 20 tokens 235-271 ms
  (360-381).
- RTX 5090 + RTX 3090 split 33 / 10 (`STRATA_GLM_SPLIT_KEEP=1`), 8K prompt: 12-14 ms (were 54 ms for 9 tokens);
  the first 20 tokens 260-288 ms (581-750).
- Steady decode unchanged (one card 91-97 tok/s, the split 86-91); KL the same (0.0051-0.0060 against 0.0055-0.0058
  without the pacing, one card and a split).
- `STRATA_GLM_BG_PACE_KB=<KB a layer>` (default 1024); `0`: the copies at the boundary, as before.  The spares'
  demotions (which the lane may wait for) and the KDA graphs (`STRATA_GLM_KDA_GRAPH`) still copy at the boundary.

## v1.3.27 - 2026-10-16

A layer split's prompts prestage the experts too (one card had it; a split part copied each chunk's experts after
the chunk's attention): each part keeps its own ring of staged experts and fills it while the chunk before runs.
RTX 5090 + RTX 3090 split 33 / 10 (`STRATA_GLM_SPLIT_KEEP=1`, RAM tier 66 GB): a 32K prompt 2,274-2,350 tok/s
(v1.3.26: 2,119-2,186, +7-8%), 8K about the same (1,424-1,508 vs 1,435-1,650).  The RTX 5090 alone is unchanged
(32K 3,173-3,334).
- Sizing under a split with `--prefill auto`: a part picks its chunk first (up to 8,192 tokens) and gives what is
  left to the prestage ring (none below 16 slots), so a small card (a V100) does not get smaller chunks for it.
  One card picks as before.  `STRATA_GLM_PRESTAGE=0` turns it off.
- A split's prompts are still about 30% behind the RTX 5090 alone here.

## v1.3.26 - 2026-10-16

The n-gram speculative decode (`STRATA_DS4_SPEC`) runs with a layer split too: the verify window goes through the
parts one after another, each part's last layer writing its columns' residuals, which cross to the next part through
a pinned host buffer (as a token's residual does); the last part runs the head and keeps the logits.  RTX 5090 +
RTX 3090 split 33 / 10: 87.1-90.4 tok/s (a window 16.2 ms, a single token 11.4; 57% of the drafts accepted on code,
as on one card), 89.7-91.1 with `STRATA_GLM_DEFER=1`; the batched window (`STRATA_DS4_SPEC_PIPE=0`) works as well.
The 5090 alone is unchanged (94.5-95.2 tok/s, a window 14.0-14.5 ms) and `--layer-split auto` still picks it here.
- Expert deferral in the window: a part's first layer no longer adds the layer before's part (the part before waited
  for it), as the token path.
- Greedy answers are not a bit-exact
  check here: with the speculation on or off they part after a few hundred tokens on one card too (which device
  computes an expert, the GPU or the iGPU lane, varies from run to run).

## v1.3.25 - 2026-10-16

`--layer-split auto` prices the placements by what a decode token costs on this hardware, and runs on one GPU when
that is faster.  RTX 5090 + RTX 3090 (both PCIe Gen4 x4), the default start with both cards visible: the 5090 alone,
94.2-94.8 tok/s with the n-gram drafts (v1.3.24 split them 26 / 17: 84.4 tok/s).
- Why a split lost: a decode token goes through the parts one after another, the 3090's layers cost 1.64x the
  5090's (its memory bandwidth, STRATA_GLM_PROF), and the second card's VRAM only trims the CPU lane's wait, which the
  iGPU lane already mostly hides; a split also has no n-gram drafts (+3-4% on one card).
- The model: a card reads at 56% of its bus's peak, a miss costs 57% of its bytes' read from RAM (no longer the RAM
  speed split between the parts - they do not run at once), 0.39 ms a boundary; fitted by least squares on splits
  22 / 26 / 30 / 36 and each card alone (predicted 12.19 / 11.70 / 11.38 / 11.33 / 10.87 / 17.48 ms against measured
  12.33 / 11.85 / 11.38 / 11.82 / 10.86 / 18.13).  `STRATA_SPLIT_BW_EFF`, `STRATA_SPLIT_MISS_SHARE`,
  `STRATA_SPLIT_HOP_MS` override the terms; `STRATA_SPLIT_DUMP=1` prints each part's bytes for a refit.
- `STRATA_GLM_SPLIT_KEEP=1` splits anyway (it now picks 33 / 10 here: 88.3-88.7 tok/s); an explicit
  `STRATA_GLM_SPLIT=K` / `"layer_split"` is unchanged.  Fitted on one machine: V100 pairs and GLM's pipelined split are
  not re-measured.

## v1.3.24 - 2026-10-16

Expert deferral (`STRATA_GLM_DEFER=1`) works with a layer split (`STRATA_GLM_SPLIT`) too: each part defers within its
own layers, and a part's last layer waits for its own CPU-lane part before the hop.  Answers: split alone KL 0.0115
(unsplit 0.0119), split + deferral 0.060 (unsplit deferral 0.082 - the part boundaries keep the in-order sum).  No
speed from it on an RTX 5090 + RTX 3090 split: 80.9-81.4 tok/s either way (12.4 ms a token) - with two cards' VRAM
88% of the experts hit VRAM and the CPU lane is 1.7 ms a token, little to hide.  A split on two GPUs runs slower than
the 5090 alone here (81 against 95 tok/s).  Note for one-GPU splits (`STRATA_GLM_SPLIT_SAME=1`): each part sizes its
RAM tier from the free RAM, so give `STRATA_GLM_RAM_GB` - two parts pinned 72 GB of 93 and the system's OOM killer
stopped the session.

## v1.3.23 - 2026-10-16

Expert deferral (`STRATA_GLM_DEFER=1`) covers the verify window too: each column's CPU-lane part joins its streams
after the next layer's attention, as the single-token path's does.  The 2-token window 15.0 -> 13.1 ms, and the
window is worth taking more often again: 1,024-token answers 104.5-106.1 -> 107.7-110.2 tok/s (off: 95-96).  Same
answers as v1.3.22's single-token path (KL 0.08).

## v1.3.22 - 2026-10-16

Expert deferral, opt-in (`STRATA_GLM_DEFER=1`, lossy): the GPU no longer idles for the CPU lane - single tokens
10.9 -> 9.6 ms, +9-10% tok/s on an RTX 5090 + Radeon 8060S, at a cost in the answers (KL 0.08 against the Q8_0
reference; 0.012 without).
- The CPU lane's part of a trunk layer's MoE is waited for after the NEXT layer's attention and written straight into
  the hyper-connection streams with its own layer's write weights (`hc_defer_add`; the weights saved by a kernel,
  not the copy engine).  Layer l + 1's attention misses it, its router and experts see it.  The trunk's last layer, the
  draft layer and the verify window keep the in-order sum.  Added one layer late into the next FFN output instead
  (KTransformers' form) it ran 111 tok/s at KL 0.21 - the write weights differ by layer.  swe-bench L7 (16 tasks x 3)
  with it on: 107.2 tok/s (v1.3.21, off: 100.9), resolved 81.2% (13 of 16; off: 87.5%, 14 - the 3-run spread is 75-88%), quality 83.1 (81.2), 9.4 ms a token averaged over the run (10.1).
- Tried and dropped: a persistent cooperative grid for the iGPU lane (branch `lane-persist`).  The launched lane has no
  fixed cost to remove - its three kernels hide their launches and run at the ~160 GB/s the iGPU reads registered RAM
  at - and the resident grid starved the display's shaders on the APU into a GPU reset.  `bench/lane_bench.cpp`
  (the lane alone, 10 s) stays.

## v1.3.21 - 2026-10-16

The token boundary no longer waits behind the expert moves' DMAs: a single token 11.7 -> 11.1 ms on an RTX 5090 at
Gen4 x4, the same answers.
- A between-tokens profile (`STRATA_GLM_GAP_PROF=1`) showed the GPU idle 0.5-1.0 ms between two tokens while the host's
  own work there was 0.05-0.25 ms: the small copies at a token's start and end (the expert-table edits, the 16 KB
  embedding row, the 4-byte argmax or sampler result) went through the copy engines, queued behind whichever 8 MB
  promotion or demotion was in flight there (1.2 ms each at Gen4 x4, ~0.5 a token). With `STRATA_GLM_PROMOTE=0` the
  idle fell to 0.03-0.1 ms, and the VRAM hit rate with it.
- Now the kernels read the edit sets host-mapped, gather the embedding row from a pinned copy of `token_embd` (Q8_0 /
  Q5_K; 347 MB of host memory for DeepSeek V4 Flash) by a token id they read host-mapped, and write the argmax /
  sampled token into host-mapped memory - no copy engine on the token path. The GPU's idle between tokens 0.5-1.1 ->
  0.11-0.15 ms; 1,024-token answers: a single token 11.69 -> 11.10 ms, the 2-token verify window 14.85 -> 14.61;
  KL against the Q8_0 reference unchanged (0.0117). The embedding row's page-cache stalls (0.2 ms a token on a cold
  shard mapping) go with it. `STRATA_GLM_ZERO_COPY=0` restores the copies. swe-bench L7 (16 tasks x 3): 100.9 tok/s (v1.3.20: 99.0) at 10.1 ms a token averaged over the run (10.8), resolved 87.5% with the same two tasks failing, quality 81.2 (82.0).
- docs: the pack table has the Q4_K row (KL 0.0246, twice Q5_K's, for 2% on a token: where the lighter dense pack
  stops paying); the two variables above in the environment table; the README / MANUAL decode rows (~92-95 tok/s, swe-bench ~100).

## v1.3.20 - 2026-10-15

The Q5_K attention pack is now the measured default: decode ~8% faster than the GGUF as published, at the same
swe-bench quality.
- swe-bench L7 (16 tasks x 3, sampled, RTX 5090 + Radeon 8060S): the Q5_K pack 99.0 tok/s, resolved 87.5% (14/16),
  success rate 83.3%, quality 82.0, combined 75.9 - against the Q6_K pack 93.9 / 81.2% / 81.2% / 81.2 / 74.1 and the
  Q8_0 GGUF 91.3 / 81.2% / 79.2% / 81.0 / 71.5 (the task-level differences are the sampling's). Engine statistics over
  the runs: a single token 10.78 ms (Q6_K 11.26, Q8_0 11.88), the 2-token verify window 14.78 (15.65, 16.29), VRAM hit
  74.6% with 3,225 slots (74.1% / 3,139, 73.2% / 3,010). KL against the Q8_0 reference 0.0119 (v1.3.19's table).
- docs: the four performance tables carry the Q5_K pack's decode figures (1,024-token answers ~90-93 tok/s; the
  swe-bench row is now the 16-task L7 set at ~99); the "lighter dense pack" section says which pack the author runs
  and what each costs. The prompt and 125K rows were not re-measured (v1.3.16-1.3.18, the GGUF as published).
- abyss.py: the HIP check's hipcc lookup as before when no hipcc file exists (the setup tests fake the root and mock
  the version; v1.3.19 made them exit).

## v1.3.19 - 2026-10-15

Lighter attention projections as a documented, measured option; abyss.py finds ROCm 10's package layout.
- `tools/requant_dense.py` (moved in from Abyss-tools/bench) re-quantizes `attn_q_b` / `attn_output_a` /
  `attn_output_b` - 4.6 of the 6.6 GB every decoded token reads - and copies the rest of the shards byte for byte;
  `iq_pack.py` packs the result as usual. docs/MANUAL.md "A lighter dense pack" has the commands and the measurements
  (KL against the engine's Q8_0 reference over 1,000 tokens, CPU lane, one setup for all three): Q8_0 0.0060 (same
  top token 97.0%), Q6_K 0.0082 (95.8%), Q5_K 0.0119 (95.9%, the largest single-token divergence 0.57 against 0.11).
  - Q6_K on the swe-bench L7 set (16 tasks x 3, RTX 5090 + Radeon 8060S): 91.3 -> 93.9 tok/s with the same resolved
    rate (81.2%) and quality score (81.0 -> 81.2) - the pack the author now runs by default.
  - Q5_K on an RTX 5090, 1,024-token answers: a single token 12.13 -> 11.65 ms against Q6_K, the verify window
    15.52 -> 14.86, 86-89 -> 93 tok/s, 3,225 VRAM expert slots (Q6_K 3,139, Q8_0 3,010). Worth more on a card with less
    memory bandwidth (a Radeon AI PRO R9700 reads 1.5 GB less a token); twice Q6_K's quality cost.
- abyss.py (Linux): the ROCm root is also looked for in /opt/rocm/core-<version> (ROCm 10's packages, whose /opt/rocm
  may lack the llvm / lib links) and /opt/rocm-<version>, the compiler under lib/llvm/bin as well as llvm/bin, hipBLAS
  under lib/<triplet>/ as well as lib/. Reported from an Ubuntu 26.04 + AI PRO R9700 build that only passed with
  ROCM_PATH pointed at AMD's pip SDK. (The HIP attention needs rocWMMA's headers; Ubuntu 26.04's librocwmma-dev was
  reported broken - the pip SDK or ROCm's own apt repository has them.)
- Tried and not adopted (branch `lane-multi`): the batched verify window's columns answered by one multi-column iGPU
  lane call (bit-identical to one call a column). The batched window went 22.7-27.7 -> 18.8 ms, the pipelined default
  is 16.0: pipelining hides the lane behind the other column's GPU work, batching exposes it every layer, and a
  two-column lane call is only 10% cheaper than two. `Abyss-tools/worklog/2026-10-15_lane-multi.md`.

## v1.3.18 - 2026-10-15

The prompt path's host experts on the iGPU as one fused int8 tensor-core pass, and a faster Q6_K dense GEMV for the
attention-Q6_K pack. Both from the second survey of Strata's derivatives
(`Abyss-tools/worklog/2026-10-15_strata-derivatives-round2.md`; the measurements in
`Abyss-tools/worklog/2026-10-15_igpu-fused-q6k-split.md`).
- iGPU lane, prompts: the RAM-tier experts the APU computes for a prompt chunk go through a fused gate/up + SwiGLU +
  down kernel on the matrix cores (`src/igpu/igpu_fused.cu`, from Maya v1.1.10's `moe_fused_rdna4.cu` by @boxwrench;
  the weights decoded to int8 and multiplied with `v_wmma_i32_16x16x16_iu8`), instead of the one-row dp4a kernels.
  It covers the IQ2_XS / IQ3_XXS experts of DeepSeek V4 Flash at 4096 / 2048 (the MXFP4 down of layers 26 and 42
  stays on the CPU threads as before). A prompt's host call is ~1.6x faster per row (13.7 -> 8.5 us), so the planner gives
  the iGPU more rows (8K: 185K -> 235K of the chunk's expert rows): RTX 5090 + Radeon 8060S, 8K prompts 1,634 / 1,753 ->
  1,767 / 1,888 tok/s (+8%); 32K unchanged (3,136 / 3,295 -> 3,136 / 3,272). The answers agree with the row kernels
  to 2e-3 relative (41 of 41 calls checked), KL against the reference 0.0053 (row kernels 0.0055).
  `STRATA_GLM_IGPU_FUSED=0`: the row kernels; `ABYSS_IGPU_FUSED_CHECK=<n>`: compare the first n calls against them.
- Q6_K dense GEMVs split a row over 4 warps up to 4,096 blocks (`STRATA_GLM_MV_SPLIT=0`: one warp a row, as before).
  nsys on an RTX 5090 with the attn-q6k pack: wo_a 24.1 -> 18.1 us (1.14 -> 1.52 TB/s), wo_b 23.0 -> 19.8, q_b
  19.2 -> 18.5; the pack's decode 11.52 -> 11.14 ms/token (83.2 / 85.8 -> 86.3 / 88.7 tok/s). The Q8_0 pack is
  unaffected (its only Q6_K GEMV is one shared-expert row block). Why the Q6_K pack had gained only 1-2% before: at
  one warp a row the Q6_K dot ran at 1.14-1.20 TB/s against Q8_0's 1.40-1.52, eating two thirds of its 23% fewer
  bytes - the same finding as Indras-Mirror's on a 4090. The sums are not bit-identical to the one-warp kernel's.
- Bench: `bench/kl_pf.sh` scores with the context through the prompt path (`STRATA_GLM_SCORE_PREFILL=1`), the
  yardstick for prompt-path changes; `bench/nsys_dec_pack.sh` and `bench/ksum_grid.py` profile another pack and sum the
  kernels by type and grid.

## v1.3.17 - 2026-10-15

Documentation brought up to date with v1.3.16. No code change.
- README (English and Japanese): the performance table is v1.3.16's (decode ~82-84 tok/s, prompts 8K / 32K / 125K
  ~1,700 / ~3,200 / ~2,800 tok/s) against llama.cpp at its best settings on the same machine (`-ncmoe 32`: 28-30
  tok/s decode, 78-660 prompt), with the other measured setups (RTX 3090, the RTX 5090 + RTX 3090 split, the Radeon
  8060S); the highlights, requirements, roadmap and badges cover the iGPU lane for prompts, speculative decoding on
  by default, the tensor-core long-context kernels, the layer split, the HIP build and the V100 build.
- docs/MANUAL (both languages): the GPU row, the F16-projection GGUFs, the two-card measurements, the iGPU lane's
  prompt use and call deadline, speculative decoding's default and gate, new settings
  (`STRATA_GLM_IGPU_TIMEOUT_MS`, `STRATA_GLM_PREFILL_IGPU`, `STRATA_GLM_PROMOTE_RATIO` / `_MARGIN`,
  `STRATA_GLM_TAIL_SKIP`, `STRATA_DS4_IDX` / `_ATTN`, `STRATA_DS4_SPEC_GATE`), the limitations.
- docs/deepseek4/PORT.md: the "what is new" table gains the tensor-core kernels, the verify window, the iGPU lane,
  HIP, the split and sm_70; the speed table is current with a release-by-release summary; "not done yet" names what
  is left.

## v1.3.16 - 2026-10-15

DeepSeek V4's prompt processing 3-7% faster at 8K-32K tokens, a few decode-path savings, and a full survey of what
is left (every source file read, 23 candidates ranked and then measured one by one:
`Abyss-tools/worklog/2026-10-15_ds4-speedup-survey.md`). The answers are the same.
- Prompt path: the prestage buffer is carved to the chunk's size (T / 128 slots, 16..160: it took all 160 slots =
  1.3 GB for any chunk from 1,024 tokens, which evicted ~2.8 resident experts a layer at 8K;
  `STRATA_GLM_PRESTAGE_CARVE=<slots>`, 0 = all), the prestaged experts are computed in 8-expert pieces as their copies
  land instead of after the last one (`STRATA_GLM_PRESTAGE_PIECES=0`: after the last), the shared expert's GEMMs run
  after the route's sync so the GPU works while the host plans the expert sets (`STRATA_GLM_PREFILL_SH_LATE=0`:
  before the route), and a chunk's embedding rows are dequantized by the worker threads (`STRATA_GLM_PREFILL_EMB_PAR=0`:
  one thread). RTX 5090 (PCIe Gen4 x4) + Ryzen AI Max+ 395 (Radeon 8060S lane), DeepSeek V4 Flash UD-Q2_K_XL, prompts
  of 8K / 32K / 125K tokens, 2 runs each: 1,546 / 1,680 -> 1,629 / 1,757 tok/s; 2,934 / 3,179 -> 3,133 / 3,274;
  2,800 -> 2,813.
- Decode: the lightning indexer's score and top-k launches are skipped while fewer rows are visible than it keeps
  (positions below 2,047: every row is selected anyway, and the attention reads them in position order;
  `STRATA_DS4_IDX_ALL=1` keeps the launches) - 0.3-0.4 ms a token in a 1,024-token answer. KL against the old path's
  own reference over positions 1,000-4,000: 0.0045, as between two runs of it. The attention output's q8_1 (wo_a's
  input) is written by the combine kernel's epilogue, the same bits, 43 launches fewer (`STRATA_DS4_OQ_FUSE=0`: the
  separate launch). The boundary's table updates go through two pinned sets with events instead of a stream sync a
  flush (`STRATA_GLM_BOUNDARY_SYNC=1`: the sync). Typed GEMVs under 256 blocks run 4 warps a row
  (`STRATA_GLM_MV_SPLIT`; nsys: q_a 4.3 -> 3.0 us, the HCA projections 6.3 -> 5.3; wo_b's 512 blocks stay at ~23.5 us,
  the ceiling of its 8.7 KB rows, and the 512-block Q5_K shared gate/up got slower when split, so only the small ones).
  The n-gram gate's acceptance also learns from the proposals it drops: the dropped draft's first token against the
  single token sampled instead (`STRATA_DS4_SPEC_GATE_LEARN=0`: windows only). 1,024-token answers, prose / code, the
  2nd-3rd of 3 runs: v1.3.15 81.6 / 82.3 -> 82-84 tok/s, within the bench's +-2%.
- Measured and left off (the switches stay): the request's x written at the route kernel's start
  (`STRATA_GLM_ROUTE_EARLY=1` - the system fence, not the store, is what the lane's request waits for); the iGPU lane
  reading x from the registered request ring and writing its sum in place, with a host-mapped completion counter
  (`ABYSS_IGPU_DIRECT=1` - a call is 109-117 us either way: the iGPU's own time, ~20 us + 41 an expert); hc3 without
  its second grid barrier (`STRATA_GLM_HC_GRAM=1` - 8.5 -> 8.1 us, the sums round differently); the batched verify
  window (`STRATA_DS4_SPEC_PIPE=0`: 73 against 90 tok/s on swe-bench prompts, its lane calls serialise); the lane's
  keep-alive off (`STRATA_GLM_IGPU_POKE=0`: -10%); `STRATA_GLM_VRAM_EVICT=lru`, `STRATA_GLM_CPU_WAIT_BLOCKS=16` and
  `STRATA_GLM_PROMOTE_FILL=200` (no change).
- Investigation counters: `STRATA_GLM_SVC_STAT=1` prints the service thread's time per route (the lane call, the
  bookkeeping around it, long spin gaps), `ABYSS_IGPU_POKE_STAT=1` the keep-alive's query and launch times.
- A pack with `attn_q_b` / `attn_output_a` / `attn_output_b` re-quantized to Q6_K (`Abyss-tools/bench/requant_dense.py`
  - llama-quantize refuses an i-quant model's dense tensors without an imatrix) decodes +1-2% with 129 more VRAM
  slots at KL +0.0022 (0.0060 -> 0.0082, both on the CPU lane). Not adopted; a quality call.

## v1.3.15 - 2026-10-14

DeepSeek V4 decodes 3-5% faster with the iGPU / CPU lane: the lane's request goes out earlier in each layer, and the
route kernel is shorter. The answers are the same.
- Each MoE layer ran the router and the shared expert's gate/up as one GEMV before the route. The shared expert does
  not need the route, so its gate/up now runs after it (`STRATA_GLM_SH_LATE=0` gives the old order). The route, and
  with it the request to the iGPU / CPU lane, goes out one GEMV earlier (DeepSeek V4's shared gate/up is 18 MB of
  Q8_0, ~12 us a layer), and the shared expert runs while the lane computes. The same for the n-gram verify windows.
  The sums are the same, only their order on the GPU changes: KL with 4-token verify windows is identical with and
  without it (0.005462).
- The route kernel's plan (the weights, which RAM-tier experts go to the lane, the spare slots for fetched experts)
  was made by one thread walking the route's entries: ~7 of its ~17 us. One lane of a warp now takes each entry,
  with the same decisions.
- Measured on an RTX 5090 (PCIe Gen4 x4) + Ryzen AI Max+ 395 (Radeon 8060S lane), DeepSeek V4 Flash UD-Q2_K_XL,
  greedy, 1,024-token answers, the 2nd and 3rd of 3 runs, prose / code, tok/s: v1.3.14 79.0 / 78.3, the late shared
  expert 81.3 / 81.4, with the parallel plan 81.5 / 81.7, with the verify windows 81.6 / 82.3. KL (3K prompt + 1K
  scored against the RTX 5090 reference) 0.0055-0.0057, as before.
- GLM-5.3-Flash takes the same path (Maya-S v2, the same machine, the 2nd of 2 runs, prose / code): 43.6 / 41.4 ->
  44.6 / 42.8 tok/s.
- Tried and dropped: the CPU threads computing part of each iGPU lane call (the ff columns split between the two).
  The two together read ~230 GB/s against the iGPU's 150 at a 2-expert call, but during decode the CPU's share ran at
  ~0.22 ms an expert (0.105 when timed alone) plus ~40 us a call, so even 1/8 of the columns took as long as the whole
  call on the iGPU: 78 -> 58-65 tok/s.

## v1.3.14 - 2026-10-14

The iGPU lane no longer loses the decode to the CPU lane for a whole session because of one stall at startup.
- At startup the lane is timed against the CPU threads and kept only when faster. When the kernel driver held the
  iGPU's queue during that timing (re-validating the registered RAM tier: kernel log "svm_range_restore_work hogged
  CPU"), the calls past the 20 ms deadline went to the CPU threads, so the "iGPU" median timed the CPU. Seen:
  a call held 11 s right after the start, "an expert 0.129 ms vs 0.124 on the CPU -> the CPU", and DeepSeek V4
  decoded at 41-49 tok/s for the whole session instead of ~80.
- A timing now counts only when every call ran on the iGPU and none took 500 ms. Otherwise the lane is timed again
  once it takes 16 calls in a row, for up to `STRATA_GLM_IGPU_CAL_WAIT_S` (60) seconds in all. If no clean timing
  comes by then, the iGPU keeps the lane: each stalled call goes to the CPU threads anyway, and the lane is back at
  full speed once the stalls stop. The split between the CPU and PCIe is then planned on the CPU's time.
- The stalls came in bursts for a few minutes after a start (0.1-2.8 s each, while the kernel reclaimed and
  compacted memory after the 90 GB tier warm-up) and then stopped.
- Measured on an RTX 5090 (PCIe Gen4 x4) + Ryzen AI Max+ 395, DeepSeek V4 Flash UD-Q2_K_XL, greedy, 1,024-token
  answers, prose / code, tok/s: the session stuck on the CPU lane 49.3 / 41.5; after the change, once the stalls
  stopped, 83.7 / 81.8 and 81.0 / 82.9.
  Tested with `ABYSS_IGPU_TEST_STALL=3000:300 STRATA_GLM_IGPU_CAL_WAIT_S=10`: the lane is timed again, then kept.

## v1.3.13 - 2026-10-14

Decode is faster when the CPU / iGPU lane is on: the expert tiers swap far fewer experts between VRAM and RAM.
DeepSeek V4 decodes 4-12% faster, GLM-5.3-Flash 4-6%.
- The background tier moves swapped a resident expert for a RAM-only one when its use count passed 2 x the
  resident's + 4. The counts halve about every 130 tokens, so they are small and noisy, and DeepSeek V4 swapped
  ~2.7 experts a token. Each swap is two 8 MB copies, and each copy holds the PCIe link for ~1.2 ms (Gen4 x4).
  Behind those copies, the route's ring writes and the CPU lane's answer reads (host-mapped) waited: nsys showed
  the route kernel at 16 us without a copy and 94-133 us with one, and `moe_cpu_wait` at 42 -> 119-154 us.
- The swap rule is now 4 x + 16 (`STRATA_GLM_PROMOTE_RATIO` / `STRATA_GLM_PROMOTE_MARGIN`; 2 / 4 gives the old
  rule). DeepSeek V4: ~0.5 swaps a token, VRAM hit 75% -> 68%, and still faster. Turning the swaps off altogether
  is slower (prose 60 tok/s: the tiers then keep what the prompt left).
- The route reads a device copy of the route error flag instead of the host-mapped one (a PCIe read each layer).
- Measured on an RTX 5090 (PCIe Gen4 x4) + Ryzen AI Max+ 395 (iGPU lane on), greedy, 1,024-token answers to a
  prose and a code prompt, 3 runs each (old -> new, tok/s):
  - DeepSeek V4 Flash UD-Q2_K_XL, n-gram spec on (the default): prose 75.4 -> 78.8, code 70.1 -> 78.5.
    Spec off: prose 76.5 -> 79.1, code 70.4 -> 77.3.
  - GLM-5.3-Flash Maya-S-v2: prose 41.0 -> 42.6, code 38.3 -> 40.6.
  - KL against bench/ref4k_cuda.bin (3K + 1K scored): 0.0058 -> 0.0056 (run-to-run spread ~0.005).
- Looked at and not taken: a Q8_0 GEMV that stages rows through shared memory with 16-byte loads (the current one
  is at 1.4-1.6 TB/s already, <5% to gain), and table edits passed in the launch instead of a staged copy + sync
  (no measurable gain once the copies are few).

## v1.3.12 - 2026-10-14

Speedups taken from Project Maya v1.1.2-v1.1.7 (mw00/project-maya). Abyss was copied from Maya v1.0.31. GLM-5.3-Flash
and DeepSeek V4 both decode about 10% faster, and long GLM prompts run up to 16% faster.
- **Sampler: top_k in linear time** (Maya #92). Before, the sampler re-scanned the vocabulary once for every one of
  the top_k tokens. Now one histogram pass finds the k-th score, the tokens above it are ranked in shared memory, and
  the draw chain runs on one thread. Maya measured 1.5 -> 0.07 ms a sample (top_k 20, RTX 4090); `top_k` 0 means 64,
  which took 11 ms. The picks are the same, token for token (sampler_parity). With n-gram speculative decode on, a
  sampled request samples every verified column, so it gains more there.
- **The prompt path's experts compute the SwiGLU inside the MMQ gate/up product** (Maya #166,
  `third_party/ggml/mmq-fused-swiglu.patch`, applied to a copy of ggml-cuda in the build tree). It writes T x n_ff
  floats instead of T x 2 n_ff, and the separate SwiGLU kernel goes away. glm_mmq_glu_test: 14 types are
  bit-identical where the product does not split K (RTX 5090 and 3090). Where it does split K, the floats round
  differently. GLM KL against the old build is 0.0155; the old build against itself with the iGPU/CPU lanes on is
  0.0172. DeepSeek V4 KL is 0.0043; its run-to-run spread is 0.0046. `STRATA_GLM_MMQ_GLU=0` gives the old kernel,
  bit for bit.
- **CPU experts** (Maya #154, #166):
  - When several tokens share an expert (a prompt's CPU experts, verify windows), the CPU decodes each weight row
    once for all of them (`STRATA_GLM_CPU_MT`). This covers IQ2_XXS/XS/S, IQ3_XXS, IQ3_S, IQ4_XS, Q4_K and Q5_K, which
    includes DeepSeek V4's IQ2_XS gate/up and IQ3_XXS down.
  - The one-token IQ3_S / IQ3_XXS rows are cheaper (`STRATA_GLM_CPU_1T`).
  - Both give the same bits as ggml's dot. Each format is checked at first use, and native_rows_exact_test covers 8
    formats.
- From Maya, smaller items:
  - INT8 latent cache (`--kv int8`): the prompt attention converts its records to FP16 for less, with the same bits
    (glm_lat8_test: 0 differ).
  - A new conversation's state is zeroed on the stream that reads it (Maya #133, Windows + AMD).
  - Windows: the engine opts out of EcoQoS power throttling (Maya #114).
  - Opt-in `STRATA_GLM_VRAM_EVICT=lru` and `STRATA_GLM_DISK_READERS=<n>`.
- Measured on an RTX 5090 + Ryzen AI Max+ 395 (iGPU lane on), old build against new, server, sampled (temperature 1.0,
  top_p 0.95):
  - GLM-5.3-Flash Maya-S-v2, decode at 8K/16K: 51-55 -> 55-61 tok/s. Prompt: 8K 840 -> 875, 16K 1,478 -> 1,543,
    32K 2,073 -> 2,398 tok/s.
  - DeepSeek V4 Flash UD-Q2_K_XL, decode: 60-69 -> 67-77 tok/s. Prompt at 8K/16K: about +3%.
- Not taken (for now): DFlash2, EXL3, `--parallel`, KV streaming and the conversation checkpoints. Notes are in
  Abyss-tools/worklog/2026-10-14_maya-v1.1.7-review.md.

## v1.3.11 - 2026-10-14

On AMD (HIP), the prompt path's attention runs on RDNA's WMMA too (gfx11 / gfx12), as the CUDA path's has since
v1.3.5.
- `attend_batch_wmma_kernel`: a block takes one token and 16 heads, and each of its 8 waves owns 64 of the 512 dims.
  Per tile of 16 keys: the keys go into LDS as FP16, and each wave computes its QK partial with Q as FP16 hi + lo.
  Q is scaled into FP16's range by a power of two per head and wave, as glm_batch.cu's `mla_attn_wmma2_kernel` does.
  The partials are summed for the online softmax, whose max and sum start from the sink. P goes into P.V as FP16
  hi + lo. Then the output is normalised and de-roped.
- Radeon 8060S, 1,024 tokens at 30K: 37.0 -> 15.3 ms per CSA layer, 18.5 -> 10.0 ms per HCA layer. Relative RMS
  against the old kernel: 4e-6. `STRATA_DS4_ATTN=1` keeps the old kernel, and the WMMA check no longer depends on
  `STRATA_DS4_IDX`.
- In the engine (Radeon 8060S alone, a 7K prompt): `ds4_attn` 6.5 -> 3.0 s, prompt 143 -> 154 tok/s. On the APU the
  prompt is bound by the experts (part of them read from the SSD). KL against the RTX 5090 build over the next 1,000
  tokens: 0.0050 (the old kernel: 0.0058).

## v1.3.10 - 2026-10-14

DeepSeek V4 Flash runs on AMD Radeon (HIP, experimental). There is also a race fix in the indexer's top-k select,
which CUDA builds have had since v1.3.3.
- Fix (CUDA and HIP): the select's cut-off search read `s_need` in the same phase in which the thread that found the
  bin rewrites it. A thread of another warp that read it late could take a second bin, so a token's cells came out
  with a slot unset. On a Radeon 8060S this showed up when a token took all of its rows (n_vis 494, top 494): the
  last cell held garbage, and the prompt attention made an illegal access. `need` is now read with the prefix and
  the mask, before the search. No such failure had been seen on CUDA. 2,000 random cases still match the old code
  exactly on both backends. KL on the RTX 5090: 0.0050 (run-to-run spread 0.0050).
- The HIP build links again:
  - MXFP4 (DeepSeek V4's down rows) is added to the HIP MMQ instances.
  - The engine library links the prefill library (`strata::prefill::Gemm`) on HIP.
- `./setup-deepseek.sh --backend hip` sets up an AMD card: abyss.py's HIP checks, ROCm and build for gfx1100,
  gfx1201 and gfx1151 build `build-hip/strata`, and the config gets `"backend": "hip"` with abyss.py's HIP
  settings. It is chosen by itself when there is no NVIDIA GPU.
- On HIP the indexer uses RDNA's WMMA (gfx11 / gfx12; `STRATA_DS4_IDX=1` keeps the older kernels), with Q as FP16
  hi + lo as on CUDA. Radeon 8060S:
  - decode: 1,121 -> 174 us at 31K rows (a 125K context), 95 -> 23 at 2K;
  - prompt: 1,024 tokens at 120K, 214 -> 36.5 ms. Q is converted to FP16 hi / lo in place once, and the waves read
    it without LDS (through LDS, a token at a time: 143 ms);
  - the scores match the SIMT kernels within 3e-6.
- The new top-k select (v1.3.3) now runs on HIP too (wave32 only, which the HIP backend requires): 34 -> 14 us at 2K
  keys, 61 -> 27 at 31K, with the same cells.
- Checked on the Radeon 8060S alone (`build-hip/strata`; a 3K prompt, then 1,000 tokens scored against the RTX 5090
  build): KL 0.0052. The prompt was 94 -> 120 tok/s; the experts dominate a prompt that short. Discrete Radeon cards
  have not been run yet, and the prompt attention still uses the older kernel on HIP.

## v1.3.9 - 2026-10-14

The engine builds for the V100 (sm_70). It has not run on a V100 yet.
- The floor drops from compute capability 7.5 to 7.0: in CMake's architecture check and in the device check at
  start. The code below Ampere already took the fallbacks Turing uses (every arch switch in the kernels is at
  sm_80: mma.sync, ldmatrix, cp.async), so nothing else had to change. The DeepSeek V4 path's BF16 projections run
  as FP32 (`cublasSgemm`), not as cuBLAS BF16 GEMMs, which need sm_80.
- CUDA 13 cannot compile for sm_70, so a V100 needs a CUDA 12 toolkit. `./setup-deepseek.sh --nvcc
  /usr/local/cuda-12.9/bin/nvcc` builds with it. Setup stops with that advice when a chosen GPU is below sm_75 and
  the nvcc it finds is CUDA 13. CUDA 12.9 also builds an RTX 50's `120a`, so a V100 beside an RTX 50 builds too.
- Checked: the whole `strata` target compiles and links for `CMAKE_CUDA_ARCHITECTURES=70` with CUDA 12.9.86
  (conda-forge). The usual CUDA 13.3 build (`86;120a`) is unchanged: 8K prompt 1,548 tok/s, decode 60.7 on the RTX
  5090 + iGPU.
- The tensor-core kernels from v1.3.2-1.3.5 (the indexer's scores, the prompt attention) need sm_80. A V100 keeps
  the older kernels for them, as AMD does.

## v1.3.8 - 2026-10-14

Fix: the iGPU lane was off whenever the server picked a GPU other than nvidia-smi's 0 (`"gpu": [1]`, or a split such
as `[1, 0]`). The server sets `CUDA_VISIBLE_DEVICES` to choose the NVIDIA cards, and ROCm's HIP reads it too when
`HIP_VISIBLE_DEVICES` is unset. So HIP saw no device ("no ROCm-capable device is detected") and the RAM-tier experts
went to the CPU threads. Before it opens the lane, the engine now sets `HIP_VISIBLE_DEVICES` to the iGPU (HIP's 0, or
`STRATA_GLM_IGPU_DEVICE`) when neither it nor `ROCR_VISIBLE_DEVICES` is set.

Measured on the first two-card setup: RTX 5090 (PCIe Gen4 x4) + RTX 3090 in a USB4 enclosure (~3.8 GB/s, 2.1 ms an
expert) + Ryzen AI Max+ 395. Server, second run of each prompt, prompt / decode tok/s:

| setup | 8K | 32K |
|---|---|---|
| RTX 5090 + iGPU | 1,683 / 58.5 | 2,876 / 65.9 |
| RTX 5090 alone | 1,356 / 48.6 | 2,728 / 56.0 |
| RTX 5090 + RTX 3090 + iGPU (split 27/16) | 1,506 / 54.9 | 1,985 / 56.7 |
| RTX 5090 + RTX 3090 | 1,046 / 48.1 | 1,594 / 48.7 |
| RTX 3090 + iGPU | 756 / 37.1 | 1,129 / 37.0 |

- With this fix, the split gains +44% prompt (8K) and +14% decode from the iGPU. It still trails one RTX 5090 with
  the iGPU.
  - VRAM hit rises from 82% to 91%, but the 3090's 16 layers and the hop between the cards cost more than the
    RAM-tier experts saved (decode 15.2 -> 17.6 ms a token).
  - A split has no n-gram speculative decoding.
  - Its prompt path has no prestage (each part's pool is not lent to it).
  - The 3090's USB4 link is slow (2.1 ms an expert against 1.2).
- The USB4 enclosure dropped off the bus once under a 32K prompt ("GPU lost from the bus"). CUDA did not come back
  until a reboot.

## v1.3.7 - 2026-10-14

DeepSeek V4 Flash on several NVIDIA GPUs (layer split): a routing fix, the iGPU lane for every part, and setup for two
cards. Checked as a two-part split on one RTX 5090. Speed on two physical cards has not been measured yet.
- Fix: the prompt path's hash-routed layers (the first 3 of DeepSeek V4) read the chunk's token ids from a buffer that
  only the first part filled. A later part starting below layer 3 routed those layers by whatever its buffer held:
  with a split at layer 2, the KL against the unsplit model was 0.0078 instead of 0.0027. Each later part now gets the
  ids on its own stream before its layers.
- The iGPU lane (the decode's RAM-tier experts, and the prompt's host experts from v1.3.6) now runs with a split too.
  Each part registers its RAM tier with the one lane. A decode call that finds the lane busy goes to the CPU, so it
  never waits; a prompt call waits its turn. Two parts on one GPU, a 7K prompt: 917 -> 1,324 tok/s (+44%), scoring
  4.5 -> 2.6 ms a token.
- `./setup-deepseek.sh --gpus 0,1` (or `--gpus all`) builds for every chosen GPU's architecture (`86;120a` for an RTX
  3090 beside an RTX 5090; a build for other architectures is configured again) and writes `"gpu": [0, 1]`, so the
  server starts with `--layer-split auto`. Without it, setup picks one GPU as before and points to the option when
  it finds more.
- `STRATA_GLM_SPLIT_SAME=1` (test): the parts of a split may share a GPU (with `STRATA_GLM_DEVS=0,0` and
  `STRATA_GLM_POOL_GB` to leave room for both). Splits 22 and 2 on one GPU match the unsplit model: KL 0.0037 /
  0.0027 over 1,000 tokens after a 7K prompt (two unsplit runs: 0.0028).
- docs/MANUAL: a "Several GPUs" section. Limits: a split has no n-gram speculative decoding; sm_70 (V100) does not
  build; AMD is not supported.

## v1.3.6 - 2026-10-14

**The prompt's RAM-tier experts run on the APU's integrated GPU: DeepSeek V4 Flash reads an 8K prompt ~1,310 -> ~1,830
tok/s (+40%), 16K ~1,800 -> ~2,440 (+35%), 32K ~2,990 -> ~3,170 (Ryzen AI Max+ 395 + RTX 5090, one prompt, engine
time).** A short prompt was bound by the experts that live in RAM. Each one either crossed PCIe Gen4 x4 to the RTX
5090 (~1.2 ms) or was computed by the 16 CPU threads (~1.2 ms for ~20 rows), while the iGPU sat idle during prompts.
- `abyss_igpu_rows` (libabyss_igpu.so, interface 2) computes the experts the prompt plan gives the host on the
  iGPU. It uses glm_fast's light row kernels and reads the RAM tier in place: ~20 rows in ~0.22 ms against ~1.2 ms on
  the CPU threads. The kernels gain IQ2_XS (DeepSeek V4's gate/up type) and a per-expert address table. The planner
  costs these experts at the iGPU's rate (its own learned per-row time and a 0.045 ms fixed cost), so it gives the
  iGPU more of them. A call it cannot take, or a layer type without the kernels (the two MXFP4-down layers), goes to
  the CPU threads as before. `STRATA_GLM_PREFILL_IGPU=0` keeps the CPU threads.
- Only the host rows' activations go down to RAM, gathered on the GPU after the plan, instead of the chunk's whole x.
  For a 32K chunk that is ~70 MB instead of 537 MB per layer. The iGPU's cost per row at 32K dropped from 51 to 12 us.
- Fix: the prestage count's adaptation read the prestage events after the next layer's prestage had recorded them
  again. They were never ready, so the count stayed at the buffer's cap (91 experts a layer at 8K) whatever the lanes
  did. It is now measured before that, and it also lowers the count when the copies are the later lane while some
  experts were staged after the plan. With the iGPU, the first prompt starts from 32 experts per 8K tokens (24-40
  measured best); a second prompt starts from what the first learned.
- Server (`/v1/chat/completions`, prompt speed, two runs): 8K 1,565 / 1,638 tok/s (v1.3.5: ~1,170), 32K 2,939 / 2,943
  (v1.3.5: ~2,630). Decode unchanged (62-66 tok/s).
- KL on the prompt path: 3,000 tokens against llama.cpp 0.0089. 60K prompt, last 1,000 tokens against the v1.3.1
  reference: 0.0032 (the run-to-run spread is 0.0030-0.0036). Without the iGPU (`STRATA_GLM_PREFILL_IGPU=0`): 8K
  ~1,330 tok/s, the same as v1.3.5.

## v1.3.5 - 2026-10-14

**DeepSeek V4 Flash reads long prompts faster again: 125K tokens ~1,770 -> ~2,540 tok/s (+44%), 32K ~2,060 ->
~2,630, 64K ~1,970 -> ~2,740.** After v1.3.4 the attention was the largest part of a 125K prompt (`ds4_attn` 31 of 70 s
of GPU time). Its kernel ran on the CUDA cores in FP32, a block per token and 8 heads, so each key was read 8 times
per token.
- The prompt path's attention now runs on tensor cores (`mma.sync` m16n8k16, `ldmatrix.trans` for P.V). A block takes
  one token and 16 heads. Each of its 4 warps owns 128 of the 512 dims of Q, K (= V) and O. For each tile of 32 keys,
  the warps' QK partials meet in shared memory for the online softmax, and P comes back for P.V. Q and P go in as FP16
  hi + lo pairs, so the result keeps ~FP32 accuracy (relative RMS 2e-6 against the old kernel). 4,096 tokens at 120K
  (RTX 5090): 26.7 -> 6.5 ms per CSA layer, 37.1 -> 8.9 ms per HCA layer. sm_80+ CUDA builds; `STRATA_DS4_ATTN=1`
  keeps the old kernel; AMD keeps the old kernel.
- Profile (`STRATA_GLM_PREFILL_PROF`, 125K prompt): `ds4_attn` 31.2 -> 7.9 s, GPU time 70 -> 48 s. The indexer (7.6
  s) and the experts are now about the same size.
- Server, prompt speed: 8K ~1,150 -> 1,170 (the experts dominate there), 32K 2,062 -> 2,632, 64K 1,965 -> 2,738, 125K
  1,769 -> 2,539 tok/s. Decode unchanged.
- KL on the prompt path, against llama.cpp over 3,000 tokens: 0.0091 (v1.3.4: 0.0093). 60K prompt, last 1,000 tokens
  scored against the v1.3.1 reference: 0.0034 (the same as two runs of the old code).

## v1.3.4 - 2026-10-13

**DeepSeek V4 Flash reads long prompts faster: 125K tokens ~1,010 -> ~1,770 tok/s (+75%), 32K ~1,650 -> ~2,060.** At
125K, half the prompt's GPU time went to the lightning indexer's scores (`ds4_index` 61 of 123 s). The kernel was
FP32 on the CUDA cores (tiles of 32 tokens x 32 rows, one head at a time). The top-512 select took under 1% of it.
- The prompt path's scores now run on tensor cores like the decode path's (v1.3.2): `mma.sync` m16n8k16, a warp holds
  2 x 16 K rows as A fragments for a tile of 32 tokens. Each token's Q (64 heads x 128) goes into shared memory as hi +
  lo FP16 halves, double buffered so the next token converts while this one multiplies. 4,096 tokens at 120K: 177 ->
  21.6 ms per CSA layer (RTX 5090, ~190 TFLOPS). Same conditions as v1.3.2: sm_80+ CUDA builds, 64 heads;
  `STRATA_DS4_IDX=1` keeps the old kernels for both paths; AMD keeps the old kernel.
- Profile (`STRATA_GLM_PREFILL_PROF`, 125K prompt): `ds4_index` 61.3 -> 7.8 s, stream time 123 -> 70 s. The attention
  (`ds4_attn`, 31 s) is now the largest part.
- Server, prompt speed old -> new: 8K ~1,150 -> 1,130 (unchanged), 32K 1,651 -> 2,062, 64K ~1,440 -> 1,965, 125K
  1,008 -> 1,769 tok/s. Decode unchanged.
- Accuracy: synthetic 4,096-token batches match the old kernel within 1.7e-6 with the same top-512 sets. KL, prompt
  path: 3,000 tokens against llama.cpp 0.009260 (old 0.009259). 60K prompt, last 1,000 tokens scored against the
  v1.3.1 reference: 0.0034 (two runs of the old code: 0.0034).

## v1.3.3 - 2026-10-13

The indexer's top-k select is faster, with the same result: DeepSeek V4 Flash decodes ~0.3 ms per token faster at any
context length (the CSA layers' `ds_index` 8K 0.75 -> 0.47 ms/token, 125K 1.18 -> 0.85). GLM's DSA select uses the same
code and gets the same speedup.
- `src/kernels/cuda/dsa_topk.cuh` (one block of 1,024 threads; 2K keys 18 -> 12 us, 31K 35 -> 25, RTX 5090):
  - three radix passes of 12, 12 and 8 bits (was four of 8). The cut-off bin is found by a block scan, not a serial
    walk by thread 0.
  - the winners above the cut are collected with coalesced reads, in any order. The keys equal to the cut are too when
    all of them are taken; otherwise the first ones in pool order are taken, as before.
  - each winner's rank is a count of the winners larger than it (the values are distinct). The bitonic sort and its 45
    barriers are gone.
- The same cells as before: 2,000 random cases (up to 40K keys, top 1-1,024, kpool 1 and 4, heavy ties, negatives,
  zeros) match the old code exactly. `glm_dsa_parity`, `glm_layer_parity` and `glm_model_test` pass. KL against
  llama.cpp (3,000 tokens) 0.0092, within run-to-run noise (0.0087-0.0093). HIP builds keep the old version (the new
  one assumes 32-lane warps).

## v1.3.2 - 2026-10-13

**DeepSeek V4 Flash decodes long contexts faster: 125K tokens ~58 -> ~66 tok/s (+14%).** The decode slowed with the
context because of the lightning indexer. Its score kernel (one warp per compressed row, the 64 heads reduced one by
one with shuffles) took 84 us per CSA layer at 125K (31K rows), ~2.7 ms per token over the 21 CSA layers. The expert
side (VRAM hit ~80%, the CPU/iGPU lanes) does not change with the context.
- The scores now run on tensor cores (sm_80+, CUDA builds): K[n x 128] . Q^T as `mma.sync` m16n8k16, a warp per 16 rows
  x the 64 heads. Q goes in as two FP16 halves (hi + lo), so it keeps ~22 bits; the K rows are FP16 already. 84 -> 12
  us at 31K rows, 13 -> 7 at 2K (RTX 5090). `STRATA_DS4_IDX=1` keeps the old kernel (A/B). AMD and pre-sm_80 cards keep
  the old kernel.
- Profile (`STRATA_GLM_PROF`, GPU time, 125K): `ds_index` 2.68 -> 1.18 ms/token, total 17.83 -> 16.29. Most of what is
  left is the top-512 select (~41 us per layer at 31K rows).
- Server, 1,024 generated tokens, two runs each, old -> new: 125K 56.0 / 59.3 -> 65.2 / 66.1 tok/s; 32K 66.9 / 67.1 ->
  69.0 / 69.5; 8K unchanged (65-69). Prompt speed unchanged (the prompt path's indexer is a separate kernel).
- Accuracy: against llama.cpp (3,000 tokens one at a time) KL 0.0087 (old kernel 0.0088), the same top token 94.7%. At
  60K (prefill, then 1,000 tokens scored), new against old KL 0.0030, while two runs of the old kernel differ by
  0.0034 (the CPU/GPU split of the experts varies between runs).
- Measured on the same machine: llama.cpp (bed0a8566, `-ngl 99 -ncmoe 32 -lm none`) decodes this GGUF at 28-30 tok/s
  (0-32K) and reads prompts at 78 tok/s (ubatch 512) to 660 (ubatch 8192).

## v1.3.1 - 2026-10-12

**The iGPU lane no longer freezes a decode for seconds.** v1.3.0's pieces did not prevent it: after the host had been
idle for hours, single lane calls took 0.7-18 s again (five in ~1,000 tokens), and the decode waited for each. The
kernel driver can hold the iGPU's queues that long (re-validating registered memory); the cause outside the engine is
still open (it did not reproduce on demand: refilled page cache, pressure from reading 87 GB, engine restarts).
- A lane call now has a deadline (`STRATA_GLM_IGPU_TIMEOUT_MS`, 20 ms; a call is ~0.05-0.3 ms; 0: wait as before). A late
  call is left running and the CPU lane computes that layer's experts, and every call after it until the late one has
  finished; then the iGPU takes them again. The log says both: `iGPU lane: a call is still running after 20 ms ...` and
  `... the late call finished after N ms; M calls went to the CPU meanwhile`. The CPU's sum is the CPU lane's (within
  rounding of the iGPU's).
- Checked with an injected 3 s hold (`ABYSS_IGPU_TEST_STALL=<ms>:<every n calls>`, test only), 500 sampled tokens:
  20.81 ms/token waiting for it, 16.25 with the deadline (4,967 calls on the CPU meanwhile); 14.85 without a hold, as
  before.
- Measured and left out: writing the between-token table edits and the embedding where the GPU reads them in place
  (no small copies, no host wait): the GPU's reads queue behind the tier's 8 MB expert copies on PCIe Gen4 x4 the same
  way, and 20 swe-bench prompts decoded at 13.05 ms/token against 13.04.

## v1.3.0 - 2026-10-12

DeepSeek V4 Flash writes code ~13% faster by default: the n-gram speculative decoding of v1.2.0 is now on. Measured on
an RTX 5090 on PCIe Gen4 x4 + Ryzen AI Max+ 395 (iGPU lane), unsloth UD-Q2_K_XL, per-request medians:

| | v1.2.2 (`STRATA_DS4_SPEC=0`) | v1.3.0 |
| --- | --- | --- |
| Decode, 20 swe-bench prompts | 14.69 ms/token (68.1 tok/s) | 13.04 (76.7 tok/s) |
| Decode, two ~1,500-token prose answers | 13.82 ms/token (72.4 tok/s) | 13.77 (72.6 tok/s) |

- **Speculative decoding on by default** (`STRATA_DS4_SPEC=1`; `=0` off, `=2`/`3` drafts more), behind a gate: the
  request's acceptance and the window / single-token times as running means, and a proposal is dropped while
  (1 + k p) t_one < t_win (every 16th still runs). Code is accepted 84-85%, prose ~52%; here the gate measured neutral
  (it guards machines where a window costs more, e.g. the CPU lane alone). `STRATA_DS4_SPEC_GATE=0`: no gate.
  `ds4 spec:` in the log counts the gated proposals. The output follows the same distribution as without it.
- **The iGPU lane registers the RAM tier in ~256 MB pieces** (`STRATA_GLM_IGPU_CHUNK_MB`, 0: one range a RAM class).
  The kernel driver keeps a registered range in step with the page tables without pinning it, and a change to any of
  its pages stops the iGPU's queues until the whole range is faulted in again: with one 69 GB range a token waited
  10+ s about once a request on a fragmented host (kernel log: `svm_range_restore_work` /
  `amdgpu_amdkfd_restore_userptr_worker hogged CPU`), and registering it took 0.4-13 s (283 pieces: 0.4-1.3 s). The
  stalls did not reproduce afterwards with either form, so the pieces bound the damage rather than proving a cure; a
  lane call over 500 ms now prints `iGPU lane: a call took N ms`. Decode unchanged (14.70 ms/token).
- Measured and left out: CUDA graphs for the token path. nsys of a sampled decode: 13.92 ms/token, the GPU idle 0.90
  of them - ~976 inter-kernel gaps of 0.5 us (0.50 ms, what a graph could shrink, ~2%) and ~0.4 ms between tokens
  (argmax -> host -> the next token's table edits and embedding), which a graph does not touch.

## v1.2.2 - 2026-10-12

**DeepSeek V4 GGUFs with F16 projections** (antirez's deepseek-v4-gguf, and huihui-ai's abliterated copies such as
`huihui-ai/Huihui-DeepSeek-V4-Flash-0731-abliterated-GGUF` `DeepSeek-V4-Flash-Q2-0731.gguf`: IQ2_XXS gate/up, Q2_K
down, Q8_0 attention, F16 router and small projections) pack and run:
- `tools/iq_pack.py --compat-bf16` rounds an F16 router and the F16 projections the GEMVs serve (the compressors', the
  indexer's q_b) to BF16, and widens the F16 rows read as F32 (indexer.proj, the compressors' ape) to F32 (lossless).
  token_embd stays F16 (its rows are dequantized on the host). unsloth's packs are unchanged.
- The engine serves a deepseek4 pack's BF16 rows on the BF16 GEMV where a quantized projection was expected, and reads
  F16 rows of dense.bin.
- These files say `nextn_predict_layers 1` but ship no draft block: a last block with hyper-connections is a trunk
  layer (pack and engine), so all 43 layers run.

Measured on an RTX 5090 on PCIe Gen4 x4 + Ryzen AI Max+ 395 with the huihui-ai Q2 file (80.8 GiB): KL against llama.cpp
on the same file 0.0075 over 3000 tokens (unsloth UD-Q2_K_XL: 0.0096), ppl 6.32 on the same text (UD-Q2_K_XL: 6.37);
decode on 20 swe-bench prompts 14.63 ms/token (68.4 tok/s; UD-Q2_K_XL 14.80); VRAM holds 3,397 of its experts (3,010).
The unsloth pack's output is the same as before (KL 0.00001, the CPU lane's split). Set up by hand for now:
`.venv/bin/python tools/iq_pack.py --gguf <file> --out <dir>/pack-dsv4 --compat-bf16`, then a copy of
`abyss-dsv4-q2_k_xl.json` / `run-abyss-dsv4-q2_k_xl.sh` pointing at that pack.

## v1.2.1 - 2026-10-12

**Route tail skip (opt-in, from Strata 0.1.42's `STRATA_ROUTE_TAIL_SKIP`):** `STRATA_GLM_TAIL_SKIP=<r>` leaves a
route's experts from rank r + 1 on (of deepseek4's 6) out when they are not in VRAM: no PCIe pull, no CPU / iGPU lane,
no disk wait; the route's other experts keep the router's weights. `STRATA_GLM_TAIL_SKIP_W=<share>` leaves out (also)
those whose share of the route's probability is below it. The token path and the verify window both; not the
hash-routed layers (ids in hash order) nor the draft block (`STRATA_GLM_MTP_KEEP`, as before). Off when the pool holds
90% or more of the experts (`STRATA_GLM_TAIL_SKIP_MAX_CACHED=<percent>`). It changes the answers, so it is off by
default; `glm stat` shows the skipped experts a token. Measured on an RTX 5090 on PCIe Gen4 x4 + Ryzen AI Max+ 395,
UD-Q2_K_XL (VRAM holds 27.7% of the experts), 20 swe-bench prompts, per-request medians:

| | CPU lane (`STRATA_GLM_IGPU=0`) | iGPU lane (default) | KL vs off, 3000 tokens | ppl |
| --- | --- | --- | --- | --- |
| off | 19.18 ms/token (52.2 tok/s) | 14.80 (67.6) | - | 6.365 |
| `STRATA_GLM_TAIL_SKIP=5` (rank 6) | 17.97 (55.6, +6%) | 14.83 (67.4) | 0.0141 | 6.414 |
| `STRATA_GLM_TAIL_SKIP_W=0.11` | - | 14.42 (69.3, +3%) | 0.0156 | 6.396 |
| `STRATA_GLM_TAIL_SKIP=4` (ranks 5-6) | 16.55 (60.4, +16%) | 13.86 (72.2, +7%) | 0.0226 | 6.409 |

For scale: this engine against llama.cpp on the same file is KL 0.0096; the run twice, 0.000000. With 6 experts a
route each carries more of the token than Strata's 10 do (its KL was 0.003-0.006): try it where the CPU lane is the
bottleneck (no iGPU, a slow CPU), and measure.

## v1.2.0 - 2026-10-11

DeepSeek V4 Flash decodes ~30% faster on a Ryzen AI Max+ 395: its integrated GPU computes the RAM-tier experts that
the CPU threads computed. Opt-in speculative decoding adds ~12% on coding prompts. Measured on an RTX 5090 on PCIe
Gen4 x4 + Ryzen AI Max+ 395 (94 GB RAM), unsloth UD-Q2_K_XL:

| | v1.1.2 | v1.2.0 | v1.2.0 + `STRATA_DS4_SPEC=1` |
| --- | --- | --- | --- |
| Decode, two answers of ~1,500 tokens (greedy) | 17.8 ms/token (56 tok/s) | 13.7 (73 tok/s) | 13.7 (prose: drafts rarely match) |
| Decode, 20 swe-bench prompts (up to 800 tokens) | 19.6 ms/token (51 tok/s) | 15.1 (66 tok/s) | 12.8 (78 tok/s) |
| ... the same, prompt + answer, end to end | 41.5 tok/s | 52.9 tok/s | 59.3 tok/s |
| KL vs llama.cpp, 3000 tokens one by one | 0.0096 | 0.0093 | - |
| Prompt, 5.6K tokens (later requests) | 1,065-1,069 tok/s | 1,053-1,054 tok/s | - |

- **The iGPU lane** (`src/igpu/igpu_lane.cpp`, `libabyss_igpu.so`): the Radeon 8060S reads the same DRAM as the CPU at
  ~240 GB/s (the CPU lane's threads ~75), including memory CUDA pinned. At start the engine registers its RAM tier with
  HIP (69.7 GB in ~0.35 s, nothing copied) and the CPU lane's calls go to the iGPU: glm_fast's expert kernels built
  for gfx1151 by ROCm's `hipcc`, loaded at run time (CUDA and HIP never share a translation unit). 0.046 ms an expert
  against the CPU's 0.107; its sums equal the RTX 5090's (relative L2 0.00000; 0.0137 against a double reference, the
  CPU lane's 0.0265). A down kernel for 1-2 experts (a decode's usual call; the device's has a warp an expert of 8:
  55 -> 18 us) and a no-op kernel every 50 us while a decode runs (a call after 0.3 ms idle took 103 us instead of 57)
  bring a token's lane from 8.6 to 3.7 ms. The start-up log says which lane computes and why; the CPU stays when it
  is faster, or without the library or a HIP device. `STRATA_GLM_IGPU=0` off, `=1` on even when slower.
  The prompt path keeps the CPU threads (and plans with the CPU's own time). GLM-5.3-Flash too: 29.1 -> 18.1 ms a
  token scored one by one; with the iGPU lane off, its logits still equal Maya 1.0.24's (KL 0.000000).
- **Speculative decoding from the text itself** (`STRATA_DS4_SPEC=<k>`, 1-3; off by default): the last 3 tokens'
  (`STRATA_DS4_SPEC_MIN`) latest earlier occurrence in the prompt or the answer proposes the next k, and the token with
  its proposal goes through one verify window (`src/core/dsv4_verify.cu`); a column whose sample matches the proposal
  is kept, the first mismatch's sample is the next token, and the rejected tail is dropped by position (the attention
  ring keeps 4 spare rows). The output is the token-at-a-time loop's (the same sampler on the same logits). The window
  runs as k + 1 staggered CUDA streams: token t + 1's attention of a layer runs while the RAM-tier lane computes token
  t's experts of it (`STRATA_DS4_SPEC_PIPE=0`: one batched stream, 36.8 against 29.1 ms for 2 tokens without the iGPU).
  swe-bench prompts: 77-83% of the drafts accepted, 1.4-1.8 tokens a step; prose ~50%, about even. `k = 1` measured
  the fastest. `STRATA_GLM_SCORE_VERIFY=<T>` scores through T-token windows (KL 0.000000 against the token path with
  every expert on the GPU).
- The CPU lane's and the disk misses' answers are kept 4 deep (a window has several routes of a layer in flight).
- The build makes `libabyss_igpu.so` when ROCm's `hipcc` is found (`-DSTRATA_IGPU_ARCH`, default `gfx1151`;
  `-DSTRATA_IGPU_LANE=OFF` skips it).

## v1.1.2 - 2026-10-11

The CPU lane no longer sends an expert over PCIe on a start whose calibration came out a little slow. GLM-5.3-Flash
(Maya-S-v2-IQ2_XXS, 8 experts a token) on a Ryzen AI Max+ 395 + RTX 5090 on PCIe Gen4 x4 got "of 8 RAM-tier experts
the CPU takes 7" on about one start in three, and decoded 25% slower until the next start (forced, 1,000 tokens:
33.7 ms a token with 7 of 8 on the CPU, 26.9 with all 8; VRAM hits 43% vs 61%).

- **The split is planned with the decode's own PCIe path**: a RAM-tier expert reaches the GPU by `moe_fetch`'s SMs
  reading host memory, not by the copy engine the calibration timed - 1.12 ms against 1.04 an expert on that link.
  The calibration now times both and plans with the slower one. All 8 stay on the CPU up to 0.135 ms an expert
  there (0.125 before; this machine times 0.105-0.126).
- **The CPU's time is the median of 48 runs** instead of the mean of 16.
  `STRATA_GLM_CPU_CAL_VERBOSE=1` prints the calibration's spread and both PCIe timings.
- `STRATA_GLM_PREFILL_VERBOSE=1` also prints what a prompt borrows from the expert pool and how many experts leave
  VRAM for it.

GLM-5.3-Flash runs on Abyss as on Maya: 2,000 tokens scored one by one give the same log-probabilities as Maya
1.0.24's engine (KL 0.000000), at 27.1 ms a token against Maya's 29.3.

## v1.1.1 - 2026-10-11

`/health` says which server this is: `"service": "abyss"` (Strata's says `"strata"`). Abyss and Maya answer the same
`/health` and llama.cpp's `/props` (whose `model_path` is only `pack/full`), so a client could not tell them apart -
a benchmark tool recorded Abyss as llama.cpp. Nothing else changes.

## v1.1.0 - 2026-10-11

DeepSeek V4 Flash writes ~19% faster and reads a 5.6K-token prompt ~55% faster. Measured on an RTX 5090 on PCIe Gen4
x4 + Ryzen AI Max+ 395 (94 GB RAM), unsloth UD-Q2_K_XL, every expert in VRAM or pinned RAM:

| | v1.0 (port) | v1.1.0 |
| --- | --- | --- |
| Decode, two ~1,500-token answers (greedy) | 20.8 ms/token (48 tok/s) | 17.4-17.7 ms/token (57 tok/s) |
| Prompt, 5.6K tokens (first after start / later) | 690 tok/s | 1,018 / 1,075-1,090 tok/s |
| Prompt, 18K tokens | 1,752 tok/s | 1,716-1,734 tok/s |
| KL vs llama.cpp, 3000 tokens one by one (CPU lane on) | 0.0093 | 0.0091 |
| KL vs llama.cpp, 2499 through the prompt path + 500 | 0.0059 | 0.0054 |

- **The token path's attention, split over key chunks** (`dsv4_fast.cu`): every head reads the same 512-wide keys, so a
  block now takes 8 heads and a chunk of keys (one tile read from L2 for all 8) and a combine kernel merges the chunks
  with the sink - one block a head had left most of the GPU idle. 3.2 -> 0.84 ms a token at ~1.4K context; equal to
  the old kernel to 4e-7. `STRATA_DS4_ATTN=1`: the old kernel; `STRATA_DS4_ATTN_CHECK=1`: both, compared now and then.
- **A lighter route kernel** (`glm_fast.cu`, every MoE layer, GLM too): the host-mapped error flag is read without
  stalling the block, the top-k is one warp's (no block barriers a rank), and the route's table entries are read by one
  thread an expert instead of one after another by thread 0.
- **The CPU lane's answer read by 8 blocks with 16-byte loads**: 30 -> 9 us a layer over PCIe Gen4 x4.
  `STRATA_GLM_CPU_WAIT_BLOCKS=<n>` sets the blocks. With the route kernel above: 18.4 -> 17.5 ms a token.
- **The prompt path's CPU rows by the AVX-512 i-quant kernels** (`glm_prefill.cu`): IQ2_XXS/XS/S and IQ3_XXS/S rows of
  an expert with 2+ prompt tokens go through `iq_avx512.cpp` (a weight block decoded once for 4 tokens) instead of
  ggml's one-token dots: 1.2 -> 0.52 ms a token through a DeepSeek V4 expert on one core, 0.12 -> 0.04 ms a row in the
  lane. Only on CPUs with AVX-512 F/BW/VL/VNNI/VBMI (Zen 4/5, Intel Ice Lake and later); the others keep ggml's.
  `STRATA_GLM_PREFILL_IQ512=0`: ggml's.
- **deepseek4 prestages adaptively by default**: with the faster CPU rows the host takes the lightly routed experts that
  the full 160-expert prestage buffer would have copied over PCIe. It starts at 64 experts for a 5.6K-token chunk (the
  whole buffer from ~14K tokens on) and learns from there. `STRATA_GLM_PRESTAGE_ADAPT=0`: the whole buffer, as before.
- `STRATA_GLM_PROF` splits out `ds_index` (the indexer) from `ds_attend`.

Tried and left out: the AVX-512 kernels for ONE token (the decode lane) are slower than ggml's on Zen 5 too (1.6 vs
1.2 ms an expert on one core), and 24 / 32 lane threads instead of 16 were equal / slower (12.1 vs 7.0 ms a token in
the lane at 32: SMT siblings spin against the service thread).

## v1.0.31 - 2026-10-10

The expert prefetch can now pay on a RAM-bound split: three settings choose when its copy starts, how many GPU blocks it
takes and which predictions it copies.

- **The expert prefetch, tunable** (#84 by @sociolog): `STRATA_GLM_PREFETCH_N` copies the next layer's predicted
  experts that are not in VRAM into that layer's spares while a layer computes. As it was, it cost more than it saved
  on a RAM-bound split. Three settings for it; the prefetch stays off by default and nothing else changes:
  - `STRATA_GLM_PREFETCH_AT=route|fetch|cpu`: when the copy starts - at once (as before), after this layer's own
    fetch, or after its CPU-lane answer;
  - `STRATA_GLM_PREFETCH_BLOCKS=<n>`: the copy's GPU blocks (half the SMs before);
  - `STRATA_GLM_PREFETCH_RANK=<n>`: copy only the prediction's first n ranks. Its first guesses are right almost
    always, its 5th-8th mostly not.

  Maya-M on an RTX 3090 + 3060 at 21K context: decode (writing the answer) 19.64 tok/s without the prefetch, 20.22
  with `N=1 AT=fetch BLOCKS=4 RANK=2`, and +4.7% over a 40-turn agent-like conversation. The README has a row for it.

## v1.0.30 - 2026-10-10

AMD GPUs set up on Windows too, Windows reads its experts from the SSD much faster, the CPU lane times itself
correctly at start, and the logs say Maya.

- **AMD on Windows, Strix Halo / Gorgon Halo included (experimental)** (#69): `START-MAYA.bat --backend hip` sets
  Maya up on Windows 10/11 as `./maya.sh --backend hip` does on Linux, for Ryzen AI Max 300 / 400 (Radeon 8050S /
  8060S / 8065S) and the RX 7900 XT / XTX and RX 9070 / R9700.
  - **Setup:**
    - finds the GPUs with ROCm's hipInfo, else Windows' display adapters;
    - uses AMD's HIP SDK for Windows, or offers AMD's ROCm SDK wheels in `.venv` when there is none;
    - compiles the engine with ROCm's clang and Ninja in Visual Studio's environment (2022 or 2026).

    The SDK's HIP runtime goes next to `strata.exe`, so the driver's own copy in System32 is not loaded instead.
  - **The engine on a Windows APU:**
    - The GPU's memory is a fixed carve-out that Windows does not count as RAM, so the engine sizes it like a
      discrete card.
    - An expert pool larger than one allocation goes into several.
    - The engine submits queued GPU work when no route has come for 1 ms, because Windows' HIP runtime holds
      launches until the host waits.

    Linux and NVIDIA are unchanged.
  - **Two HIP checks were wrong on every platform:** `hip_glm_handoff` passed a removed argument, and
    `hip_prefill_mmq_parity` raced its output sentinel.
  - **Checked on a Ryzen AI Max+ PRO 495 / Radeon 8065S under Windows 11:** setup builds and packs Maya-L, every
    expert stays in the GPU pool, answers, long prompts and thinking come out right, and all 15 HIP checks pass.
- **Windows reads experts from the SSD much faster** (#73 by @klvnblst, for #65 and #67):
  - **Unmapping:** while a model file stays mapped, Windows sends every direct read of it down a slower path. The
    engine now unmaps the files once they are loaded, moving the token table (~0.7 GB) to RAM. On the RTX 5090
    Laptop of #67, decode is about 3.5x as fast. `STRATA_GLM_KEEP_MAP=1` keeps the old behaviour.
  - **CPUs without SMT** (Intel Core Ultra 200 and others): the CPU lane uses two thirds of the cores, leaving the
    rest for the disk readers and the service thread.
  - **`--calibrate`:** the CPU lane threads it leaves out sleep instead of spinning.
- **The CPU lane times itself on experts read from RAM** (#70 by @merbanan): its start-up timing reused 4 experts
  that stayed in the CPU's cache, so it took the CPU for faster than it is during decode. It now goes through up to
  64. That gave +6% decode on a Ryzen 9 7950X with a Tesla V100, and the same plan at every start.
- **Maya's name in the logs** (#74):
  - the engine's lines say `maya generate:` / `maya serve:` / `maya:`, and the server's say `[maya]`;
  - the installer no longer shows Strata's name;
  - the Windows stall dump is `maya-stall-<pid>.dmp`.

  Settings (`STRATA_*`), flags, the API, file and binary names are unchanged, and the README keeps the credit.
- **A restart no longer mistakes the dashboard's saved settings for a model's config** (#69). After a settings
  change, `./maya.sh` / `START-MAYA.bat` could pick `maya-<model>.shared-settings.json` and fail.
- **The README's Windows setup, step by step** (#71 by @handmade0octopus):
  - the Visual Studio 2022 Build Tools components, and the difference between `nvidia-smi`'s CUDA version and an
    installed toolkit;
  - copy-paste commands for checking the PC, setting up on an NVMe drive and calibrating;
  - page-file advice that matches what `--check` asks for (about VRAM + 9 GB, since "System managed" can stay too
    small).
- The README has no speed figure under 12 tokens/s.
- Checked:
  - on 1x and 2x Tesla V100: the builds and the parity tests; identical greedy tokens with the CPU lane off, on one
    GPU and on two; decode and prefill (reading the prompt) the same within run-to-run variation (#70 picks a
    different CPU-lane plan at some starts); the CPU thread count changed per request, as `--calibrate` does; the
    server end to end; the setup screen in a real terminal; the logs saying `[maya]` and `maya ...`;
  - on Windows: the engine compiles (MSVC with CUDA 12.8);
  - AMD on Windows: on the author's Ryzen AI Max+ PRO 495;
  - the GitHub checks.

## v1.0.29 - 2026-10-09

Documentation: the README and v1.0.28's entry below describe the model files' new architecture name more plainly.

## v1.0.28 - 2026-10-09

The model files name their architecture with the standard GGUF name, `glm5-next`.

- **The model files say `glm5-next`.** Maya's quants had copied `glm5next`, an early spelling, from the file they
  were made from. Standard GGUF tools don't recognize that spelling.
  - On Hugging Face, the first file of each model is published again with only its header changed. Every byte of
    the model stays where it was, so installed models and their packs keep working, and nothing has to be
    downloaded again. Setup accepts both versions of that file.
  - `tools/gguf_fix_arch.py` renames a file downloaded earlier, in place (only the header).
  - The quantizer writes `glm5-next` from now on, and Maya reads either name.
- Checked:
  - Maya's greedy tokens are the same with the new header (Tesla V100, CPU lane off);
  - the four new files are the old ones byte for byte after the header;
  - the GitHub checks.

## v1.0.27 - 2026-10-09

The setup and Maya get a screen of their own in the terminal, the crash after a long prompt is fixed, a stuck prompt
ends with an error instead of waiting forever, and Maya builds on Windows again.

- **A screen of its own** (#58 by @needmorevram): in a terminal, the setup's 8 steps are tabs, the questions are
  arrow-key menus, and the compile and the download show their progress. Maya then runs on the same screen, with
  a loading view while the experts warm up, a dashboard of the Monitor's numbers and its log.
  - `./setup.sh`, `./maya.sh`, `START-MAYA.bat` and `run-maya-<model>.sh` all open it.
  - Its library (Textual) ships with Maya as 9 pure-Python wheels in `third_party/wheels`, byte-identical to
    PyPI's, and goes into `.venv` with nothing downloaded.
  - `--plain`, a pipe or a service keeps the plain text exactly as before, and `--yes` keeps a plain setup.
- **No more "illegal memory access" after a long prompt, and no more 0xC0000005 on Windows / AMD** (#39 by
  @boxwrench). Three races in the expert tiers, shared by NVIDIA and AMD:
  - the pinned buffers of the expert tables' updates were rewritten while their copy to the GPU was still in
    flight;
  - a background move of an expert could land in a VRAM slot that a prompt was borrowing at the same moment;
  - a route of NaN scores indexed the expert tables. It now fails that request with an error, and the engine
    goes on.
  - Confirmed on an RTX 3090 + 3060 with every RAM-tier expert on the CPU (#50: the 8K prompt after decoding
    crashed, now it runs), and on Windows with an RX 7900 XTX (#53: 5 crashes in 8 sessions, now 0 in 8).
- **A stuck prompt ends** (#40): the engine's watchdog now watches Maya's GLM engine too. A request that finishes
  no prompt layer and no token for 3 minutes ends the engine with an error that names where it stopped (on Windows
  also `strata-stall-<pid>.dmp`, every thread's stack), and the next request starts it again. Before, a prompt that
  stalled with the GPU idle waited forever. `STRATA_WATCHDOG_S` sets the time; `0` turns it off.
- **Windows builds again** (#54 by @jerem91150, the same fix as #55 by @noahark): `--kv int8` called `setenv`,
  which Windows' C library doesn't have.
- **Thinking off stays off** (#54): GLM-5.3's template opens a thinking block even when thinking is off, so the
  answer could land inside it. The server now closes it. This applies to every GPU.
- **AMD**:
  - Windows: `tools\hip\build_maya_windows.bat` builds the engine with TheRock's ROCm wheels (#54).
  - RDNA4 prompts +8-10% (#38 by @boxwrench): a wave32 WMMA attention kernel, the default on R9700 / RX 9070.
  - `STRATA_GLM_DISK_QD` goes up to 32 reads in flight (#54). The default stays 2.
- **One GPU skips the last layer's unused outputs in a prompt** (#61 by @boxwrench): +1% prefill (reading the
  prompt), the same output. `STRATA_GLM_PREFILL_TAIL_SKIP=0` turns it off.
- **Robustness** (#62 by @needmorevram):
  - The embedding rows of F16, BF16, Q2_K, Q4_1 and Q5_1 GGUFs are found (every token read row 0 before). The
    published Maya models are unaffected.
  - A prompt whose staging events cannot be created runs token by token instead of failing.
  - Damaged image-embedding files and vision measurements are refused instead of ending the engine or the
    server.
- **Switch chats while an answer is written** (#66 by @needmorevram): another chat, or a new one, opens; the
  answer goes on in its own chat and shows again when that chat is opened. Esc stops it only in its own chat.
- **A setup for another context keeps your tuning** (#57): it used the engine's defaults until `--calibrate` ran
  again. It now takes the settings tuned at the nearest context.
- Checked on 1x and 2x Tesla V100, and on Windows:
  - the builds and the parity tests, and the engine's Windows build (MSVC with CUDA 12.8);
  - identical greedy tokens with the CPU lane off, on one GPU and on two, and with the KDA graphs on;
  - #62's and #59's tests;
  - #50's sequence (every RAM-tier expert on the CPU, answers, then 2K and 8K prompts) on one GPU and on two;
  - the watchdog: a forced stall ends with an error that names its stage, and the next request is answered. A
    10-second watchdog never fired over long prompts and decode;
  - decode and prefill (reading the prompt) the same at the defaults, prefill +1% on one GPU (#61);
  - the server end to end: answers, a picture, thinking, context reloads, a graceful stop;
  - #58's screen in a real terminal, with its tests on Linux and Windows, and #66 in a browser against the
    running model;
  - the GitHub checks.

## v1.0.26 - 2026-10-09

Documentation.

- **A speed report in the README** (#63 by @npc97): Maya-L on an RTX 4090 24 GB with 192 GB of DDR5 under
  Windows 11. It holds every expert in VRAM or RAM and decodes at 16.4 tokens/s, with prefill at 1371 tokens/s
  on an 8K-token prompt. The Windows section no longer says Maya has not run on a Windows PC with an NVIDIA GPU,
  and notes that CUDA 13 works for RTX 20 and newer.
- **`STRATA_GLM_CPU_PIN` is Linux-only** (#64 by @needmorevram): on Windows the engine pins nothing, and one GPU is
  never pinned anywhere, so `0` changes nothing there. A two-socket Windows PC whose decode differs between starts
  differs in something else; compare the starts' `CPU lane:` log lines.

## v1.0.25 - 2026-10-09

Splits of three GPUs or more use all of the CPU; `--calibrate` measures realistic text and leaves your usage
profile alone; opt-in CUDA graphs for one GPU.

- **One CPU pool for a split of 3+ GPUs** (#60 by @needmorevram):
  - A decode token visits the cards in turn, so a pool per card (`cores / GPUs` threads each) left most of the
    CPU idle. One pool now serves them all, sized as one GPU's.
  - Maya-L on 9 GPUs (8x RTX 5060 Ti + RTX 3090, 2x Xeon Gold 6152): decode 25.7 -> 30.7 tokens/s, an 8K prompt
    1265 -> 1466 tokens/s.
  - One and two GPUs are unchanged. `STRATA_GLM_CPU_SHARED=1` shares the pool on two GPUs too; on 2x Tesla V100
    with one CPU socket it measured 30.0 against 28.5 tokens/s. `0` gives every GPU its own pool.
- **`--calibrate` on realistic text** (#60):
  - Every measurement answers prompts it has not seen before (60 of them). Repeating three prompts had left the
    experts in VRAM fitted to just those answers, so the CPU lane's settings were measured with almost nothing
    on the CPU.
  - The tuning's engine reads and writes a copy of your expert usage file, so its answers no longer change the
    order the next start warms up in.
- **Opt-in CUDA graphs for one GPU** (#59 by @handmade0octopus): `STRATA_GLM_KDA_GRAPH=1` replays the recurrent
  (KDA) decode layers as CUDA graphs. The output is bit-identical.
  - RTX 4090D: +2.35% decode.
  - Tesla V100: the same speed.
  - Off by default; two GPUs, MTP, profiling, prefetch and lookahead keep the direct path.
- Checked on 1x and 2x Tesla V100:
  - the builds and the parity tests;
  - identical greedy tokens with each change at its default, and with the graphs on (CPU lane on and off);
  - #59's two tests: 192 bitwise comparisons on the real model;
  - decode and prefill unchanged at the defaults;
  - a full `--calibrate` run (380 s) that left the usage file byte-for-byte unchanged;
  - the GitHub checks.

## v1.0.24 - 2026-10-09

Better drafts for speculative decode on two GPUs or more.

- **Better drafts** (#48 by @sociolog): the MTP draft block used to skip every expert it found missing from
  VRAM. It now computes the missing ones among its route's 2 best-scored experts and skips the rest. It is the
  default, set with `STRATA_GLM_MTP_KEEP=<n>`: `0` restores the old behaviour, `STRATA_GLM_MTP_MISS=1` fetches
  every missing expert.
  - On 2x Tesla V100: 82-83% of drafts accepted against 76-81%, decode at 128K 28.0-28.2 against
    27.0-28.1 tokens/s, and never slower.
  - On an RTX 3090 + 3060 split: 19.5 -> 20.6 tokens/s.
  - The output stays the model's own: greedy tokens are identical with the CPU lane off.
- Checked on 2x V100: the build, the tokens above, five draft settings over two rounds, and the GitHub checks.

## v1.0.23 - 2026-10-09

- **The AMD build can no longer break unseen.** `tools/check_hip_compat.py` lists every CUDA runtime and cuBLAS
  name the AMD (HIP) build compiles, and fails on one without a mapping in `include/strata/hip_compat/`. It
  flags v1.0.21's three.
- **Checks on every push and pull request:** a GitHub Actions workflow runs that check, the server tests and the
  installer and tools tests. No GPU is needed.
- **Every AMD target builds:** the debug tool `peer_probe` gets its three peer-copy mappings. The installer never
  built it.

## v1.0.22 - 2026-10-09

- **AMD builds again (#52 by @boxwrench):** v1.0.21 did not compile with HIP: #44's split search and CPU pinning use
  three device queries (`cudaDeviceGetPCIBusId`, the memory clock and the memory bus width) that had no HIP mapping.
  NVIDIA builds are unchanged. Built for gfx1100, gfx1201 and gfx1151 (ROCm 7.2.1) and run end to end on a Strix Halo.

## v1.0.21 - 2026-10-09

Eight community pull requests, with every default fitted to the machine it runs on:
- a split search and prompt chunks sized from the expert pool;
- a smaller KV cache at long context (decode 6-8% faster at 128K);
- pictures from the web app read again;
- a loop guard, and a thinking budget that leaves room for the answer;
- speculative decode on three GPUs or more;
- CPUs without AVX2;
- conversations that outlive a restart.

- **The layer split and prompt chunks (#44 by @needmorevram):**
  - `--layer-split auto` prices every placement on 2-4 GPUs before loading (each card's room for experts, the share
    of routes they cover, its memory bandwidth, the host's RAM speed) and takes the fastest.
  - `--prefill auto | N | 0` sizes the prompt chunk from what each card's expert pool can lend: up to 32768 tokens on
    one GPU and 8192 on a split, each the faster there. One V100 reads 26K-token prompts at 562 tok/s; two V100s at
    719.
  - On hosts with two NUMA nodes or more, each GPU's CPU lane runs on CPUs of its own (2x Xeon Gold 6152: decode
    15.4 -> 19.8 tok/s). On one node it stays off, which measured faster there. `STRATA_GLM_CPU_PIN=1/0` forces it.
  - The RAM tier takes huge pages only when free 2 MB blocks cover it, so a second card's tier no longer waits over
    10 minutes in kernel compaction.
- **A smaller KV cache (#41 by @merbanan):**
  - The attention indexer keeps its keys for the last 8,256 positions instead of the whole context, with the same
    output. At 128K that is 1.28 GB more VRAM for experts. Decode: one V100 with Maya-S24 18.2 -> 19.4 tok/s; two
    V100s with Maya-S 26.3 -> 28.2.
  - `STRATA_GLM_KV_INT8=1` (opt-in) stores the attention latents in INT8: another 0.65 GB, 19.6 tok/s on the same V100.
    Its KL divergence from the FP8 model is the same as without it (0.436 against 0.431).
  - Conversation slots saved by earlier versions are read again once.
- **Pictures from the web app (#42 by @tanutanu56):** the engine received them without their image data, so the model
  answered about a black picture. Fixed.
- **Loop guard (#33 by @ksanislo):** a reply that repeats one short pattern for 256 tokens while thinking (1024 while
  answering) is closed: the thinking ends, a tool call's argument ends, or else the turn. `STRATA_GLM_LOOP_THINK` /
  `_ANSWER` set the lengths; `0` = off.
- **Thinking budget (#34 by @ksanislo):** the budget leaves the answer at least a quarter of the request's `max_tokens`
  (and at least 1024 tokens), so a small `max_tokens` no longer ends in thinking with no answer.
- **Speculative decode on three GPUs or more (#31 by @ksanislo):** the parts split into a head and a tail group (4x
  Tesla T4: decode 15.0 -> 22.6 tok/s). Two GPUs: the same as before.
- **CPUs without AVX2 (#32 by @ksanislo):** the engine runs there; its CPU lane uses ggml's kernels. The setup warns
  instead of refusing.
- **Conversations that outlive a restart (#35 by @ksanislo):** `STRATA_GLM_SLOT_KEEP=1` (opt-in) keeps the saved
  conversations across starts. A stop (SIGTERM, Ctrl+C) lets the running answer finish its thinking and answer first.
- **Reloads wait for the GPUs:** a context reload, or a restart after a crash, starts the new engine only once the GPUs
  have freed the old one's memory. The driver releases it a few seconds after the process ends, and the split search
  measures the cards before anything loads. The server waits until no GPU lists the old engine (NVML), or 5 s where it
  can't tell.
- **INT8 shown as such:** with `STRATA_GLM_KV_INT8=1`, the engine reports `kv=int8` and About says "8-bit (INT8)
  attention cache".
- **Housekeeping:**
  - No third-party quant names in the tree.
  - `setup.py` keeps only the helpers Maya's installer uses.
  - The start line names the thinking level GLM gets.
- Checked on 1x and 2x Tesla V100:
  - the 239 Python tests and the CUDA parity tests;
  - greedy tokens, identical with and without the new KV cache;
  - prompts, decode, and KL against FP8;
  - the server end to end: an exact answer, a picture through the web app's path, a small `max_tokens` with
    thinking, the context reload 128K -> 16K -> 128K, and a graceful stop.

## v1.0.20 - 2026-10-09

- Housekeeping: Maya-S24's files on Hugging Face are labelled IQ2_XXS_S, apart from Maya-S; the files themselves are
  unchanged. A Maya-S24 already downloaded keeps its names; older setups need this update to download it.

## v1.0.19 - 2026-10-09

- Housekeeping: Maya-M's and Maya-L's files on Hugging Face are named with their quant label (IQ2_S, IQ3_S); the files
  themselves are unchanged. Models already downloaded keep their names; older setups need this update to download
  them.

## v1.0.18 - 2026-10-09

Maya-L, the closest quant yet to the full FP8 model; GLM's own thinking levels; an exact context meter; and an Update
button in the dashboard.

- **Maya-L** (156.3 GB, `./setup.sh --setup --model Maya-L`): Maya-M's recipe one step up - IQ3_S gate/up experts,
  IQ4_XS down projections, Q5_K in the most sensitive MoE layers, Q6_K attention and shared experts. It keeps 99.2% of
  the FP8 model's zero-shot accuracy (the same score on HellaSwag and PIQA), its KL divergence is 35% below Maya-M's on
  the same engine (0.188 vs 0.291), it picks the FP8 model's next token 90% of the time, and it wrote two
  14,000-token answers without a loop. The most demanding of the four: fastest when VRAM and RAM hold most of its
  156 GB. It is the setup's fourth download, in place of the 3.5-bit community file offered before.
  ([bench/results/MAYA-L.md](bench/results/MAYA-L.md))
- **Thinking levels are GLM's own:** Off / Low / High (the default) / Max in the dashboard, `none` / `low` / `high` /
  `max` in the API (OpenAI's `medium` is High and `xhigh` Max; Anthropic budgets under 2K tokens Low, under 8K High,
  else Max). The page's old "High" asked GLM for Max, its longest thinking; settings saved by the old page are
  translated once.
- **The context meter counts exactly:** while it answers, the request's prompt plus the tokens written so far (the
  server's live count); otherwise the chat and the draft through the model's own template and tokenizer
  (`POST /api/tokens`, nothing run; approximate only with pictures). Both numbers in the same K.
- **Updates from the dashboard:** About says when a new release is out, and its **Update** button downloads the new
  code (git), compiles only the engine files that changed and loads the same model with the same settings - the
  model is not downloaded again. A folder that can't update itself (not a git checkout, files changed by hand, a
  server not started by `./setup.sh` or `START-MAYA.bat`) says why and gives the steps by hand. The check asks GitHub
  for the latest release at most every six hours; `MAYA_UPDATE_CHECK=0` turns it off. (`GET`/`POST /api/update`)
- **Monitor shows each GPU figure once:** with two to four GPUs, every hardware card lists each GPU's own value under
  the total (the GPUs table repeated them); from five GPUs the table comes back and the cards keep their totals.
- **Fixed:** saving the Chat settings for other apps failed with a Min-p above 0 (the Creative preset), so nothing
  was shared.
- Checked: Maya-L against the FP8 model on one Tesla V100 (KL, zero-shot, loop test); the thinking levels rendered
  with GLM's own template; the update against a throwaway git origin (a real fast-forward, then the exit maya.py
  starts the new version on) and every case that blocks it; the dashboard in the browser at desktop and phone widths;
  the Python tests (82, 16 of them new) pass.

## v1.0.17 - 2026-10-09

A new dashboard: many chats, the context size from the settings (the model reloads with it), editing and regenerating,
code previews, and a Monitor and About that say what the server runs.

- **Chats:** every chat is kept in the browser (IndexedDB, with its pictures and attached files) and listed in the
  sidebar with search, rename and delete; "New chat" no longer wipes the last one. On a phone the list slides in from
  the left. A user message can be edited and sent again (the answers after it are replaced), the last answer
  regenerated, and an answer that was streaming when the page reloaded is taken back up from the server.
- **Context size in Settings:** a slider from 4K to the model's trained 1M tokens. It shows what the size costs here,
  from the engine's own measurement (2x V100: 3.3 GB at 128K; "about 249 more experts in VRAM" at 64K), warns past
  256K (untested) and asks before it reloads the model (about a minute on 2x V100). Requests from other apps get a
  503 with Retry-After meanwhile; a size that does not start puts the old one back; the new size is saved in the run
  config. (`GET`/`POST /api/context`, from the page itself only.)
- **Instructions per chat** (a system prompt, optionally for new chats too), sampling presets (Precise, Balanced,
  Creative), min-p, and a guard against closing Settings with unsaved changes.
- **While it answers:** a context meter for the chat, the prompt it read and reused under each answer, a "Latest"
  button, Esc to stop, Ctrl+Shift+O for a new chat.
- **Code:** syntax highlighting (bundled, no CDN), wrap, download, and a sandboxed preview for HTML pages.
- **Monitor:** a reading from the last answer is marked as such (it looked live), idle charts say so instead of a flat
  line, a GPUs table on multi-GPU PCs, the request's source (Chat / OpenAI / Anthropic) and prompt speed per row,
  banners for a reload or a hot GPU, tips from the expert tiers, and **Copy report** (versions, PC, engine settings,
  the engine log's telling lines; no API key).
- **About:** the version (it was missing), the trained context, the KV cache as it is (16-bit; it showed "32-bit"),
  each GPU's PCIe link, the model folder and its free disk, and copy-ready snippets for Claude Code, OpenAI-style
  apps and curl.
- **Phones and access:** no zoom into the message box on iOS, 44 px buttons, safe areas, a status word in the header,
  installable as an app (manifest); focus stays in Settings and dialogs, the arrow keys move the thinking level, and
  reduced motion is honoured. Removed: the Qwen-only speed-projection switch.
- Checked: on 2x Tesla V100 with Maya-S, the context changed 128K -> 96K -> 128K through the page's endpoint (about a
  minute each, chat requests answered 503 meanwhile, the run config's other keys unchanged), then answered exactly;
  the page tried in the browser at desktop and phone widths; the server's tests (102 + 9 new) pass.

## v1.0.16 - 2026-10-08

README: the users' speed table keeps the measurements on current versions.

- The 2x TITAN RTX row (v1.0.6, before the prefill and CPU-lane fixes since) is out of the users' table; the GPU
  requirements list 2x CMP 170HX among the users' machines instead.
- The RAM requirement names the machine it refers to (the 2x V100 in the speed table, 30 GB of RAM).

## v1.0.15 - 2026-10-08

Numbers in long prompts are read correctly, and Maya is faster on consumer GPUs: it measures the PCIe link the way
decode uses it and stops re-reading experts from the SSD that are already on their way to RAM; Maya-S24 for 24 GB
cards; Strix Halo; an idle engine no longer holds a CPU core per GPU.

- **Numbers in prompts are read the way GLM reads them (#27, found by @mab776):** the server split every number in a
  prompt into single digits (Qwen's pre-tokenizer) where GLM groups up to three (`504` is `50|4`, not `5|0|4`), so
  in long prompts numbers came back wrong (`504` -> `5504` from ~12K tokens on, every quant). The server now uses the
  pre-tokenizer the model's tokenizer names; numbers in a 32K and a 128K prompt came back exact (6 of 6, measured by
  @mab776). Nothing to redo: the setup already stored it.
- **Maya-S24 (94.7 GB), for cards of 24 GB or less:** Maya-S with its attention and shared experts in 4-bit (Q4_K)
  instead of 6-bit, so about 1.5 GB more of the card holds experts. One Tesla V100 limited to 24 GB: decode (writing
  the answer) 11.8 -> 13.5 tokens/s (+14%); on the full 32 GB 17.2 -> 19.1 (+11%); prefill the same. It keeps 97.7%
  of the FP8 model's zero-shot accuracy (Maya-S: 97.9%). The setup recommends it when every card has 24 GB or less;
  `--model Maya-S24` picks it anywhere. Details: bench/results/MAYA-S24.md.

- **The CPU / PCIe split on consumer GPUs (#24 by @tanutanu56, found in #13):** at start the engine times expert
  copies over PCIe to decide how many RAM-tier experts the CPU computes. It timed them on an idle GPU, and GeForce
  cards hold the link at Gen1 when idle, so the copies measured a link 3-8x slower than decode sees and the CPU took
  experts PCIe moves faster. The timing now runs with the GPU kept busy. (Tesla cards like the V100 keep the link up:
  unchanged there.)
- **Experts leaving VRAM are no longer read again from the SSD (#24):** an expert moved down to RAM at the end of one
  token, and needed again before its copy had landed, was read from the SSD; it now waits for the copy and reads RAM.
  2x Tesla V100 with Maya-S: decode (writing the answer) 28.4 / 28.9 -> 29.8 / 29.7 tokens/s, SSD reads per token
  3.0 -> 2.2.
- **CPU-lane threads per GPU (#24):** `STRATA_GLM_CPU_LANE<n>` sets GPU n's own (a card in a narrow slot wants more
  than one on a wide link). @tanutanu56's RTX 4070 Ti SUPER (PCIe 3.0 x4) + 5070 Ti, Maya-S: decode 8.1 -> 9.1
  tokens/s with the defaults, 14.6 with the threads and the split tuned for that pair.
- **An idle engine no longer holds a CPU core per GPU:** its tier threads spun waiting for work; they now sleep when
  nothing runs (2x V100: 200% -> 2% of a core idle, one V100: 100% -> 1%). Decode and prefill (reading the prompt)
  are unchanged (`STRATA_GLM_SERVICE_IDLE_MS`; 0 = spin always).
- **Sampled answers (temperature > 0)** draw their token on the engine's own GPU stream instead of syncing the whole
  GPU every token (which also waited for the tier copies in flight): 2x V100, temperature 1.0: 26.7 / 26.6 ->
  26.8 / 27.6 tokens/s. On Windows with an AMD GPU this also fixes answers that lost the prompt after their first
  token (#6, found by jerem91150).
- **The MTP draft block from a file:** `STRATA_GLM_MTP_GGUF=<file>` now also replaces a model's own draft block, and
  `tools/maya_quant/mtp_gguf.py` writes a model's draft block alone as a small GGUF - for quants published without
  one, on two GPUs.
- **RAM-resident tier (#25 by @handmade0octopus, opt-in):** `STRATA_GLM_RAM_RESIDENT=1` sizes the pinned RAM tier to
  hold every expert that isn't in VRAM, so nothing is ever evicted to the SSD (the start refuses if RAM can't hold
  them). On an RTX 4090 D with 128 GB RAM, Maya-S at 256K context, a 38K-token prompt: decode 11.8 -> 22.1 tokens/s
  (with #26's `STRATA_GLM_PROMOTE_MIN=6`), no SSD reads.
- **Fewer one-off promotions (#26 by @handmade0octopus, opt-in):** `STRATA_GLM_PROMOTE_MIN=N` keeps a fetched expert
  in VRAM only when it has been routed at least N times lately, so an expert used once no longer evicts a resident
  one. 4090 D: 49.8 -> 40.9 ms a token warm with N=6. On one AMD R9700 (measured by @boxwrench): decode 23.4 ->
  24.5 tokens/s with N=6, 25.1 with the RAM-resident tier too (no SSD reads), 25.55 with #24 as well (+9%).
- **AMD (experimental, by @boxwrench):** faster decode expert kernels on RDNA3 / RDNA3.5 (#19: RX 7900 XT +8.6%, the
  same tokens), the attention's prompt products in FP16 with a matrix-core attention kernel (#16: Strix Halo +16%
  prefill, RX 7900 XT +4% on 4K-token prompts), and `--bench` / `--report` on AMD (#18; `--config FILE` picks one
  installed setup). #24's PCIe timing runs with the GPU awake on AMD too.
- **Strix Halo (#17 by @boxwrench, experimental):** the Ryzen AI Max+ 395's GPU (gfx1151) shares the PC's memory, so
  the engine sizes its expert pool from the free RAM (MemAvailable less 16 GB) instead of the GPU's reported share.
  When the pool holds every expert it keeps them all and the RAM tier only stages reads, instead of holding a second
  copy. The setup finds a versioned ROCm (`/opt/rocm-X.Y.Z`); an APU runs as one GPU. Measured on a Strix Halo with
  Maya-S: prefill (reading the prompt) ~221 tokens/s on 3.5K-token prompts, decode (writing the answer) 17.4
  tokens/s. A HIP build configured by hand without `-DSTRATA_PREFILL_MMQ=ON` now stops at configure and says so,
  instead of failing to link.
- **Windows: the page file the RAM tier needs (#20, reported by @anbow1):** under Windows the card's memory and the
  pinned RAM tier are both charged to RAM + page file, so a small page file capped the RAM tier while RAM sat free
  (an RTX 5090 with 128 GB RAM: 2.4-4.1 tokens/s with an 8 GB page file, 8.4-11 with a 64 GB one). `--check` now
  asks for at least your VRAM + 8 GB and says what a smaller one costs, and the engine warns at start when the
  commit limit, not the free RAM, caps its RAM tier. (Built and run on Linux here; the Windows part is not compiled
  on Windows yet.)
- **API (from Strata 0.1.40):** the client's stop strings end the answer (OpenAI `stop`, Anthropic `stop_sequences`
  with `stop_reason: stop_sequence`; not inside the reasoning); `tool_choice` works - `none` offers no tools, and
  `required` or a named function (Anthropic `any` / `tool`) starts the answer with the call; `response_format:
  json_object` returns the JSON alone; an empty assistant turn is no longer put back into the prompt. The engine's
  start-up warnings show in the server window.
- **Activations can't turn into NaN in the quantizers (from Strata #1448):** the FP16 scale of an activation block
  overflowed to infinity past ~8.3 million; it is clamped at all four places it is written. Below that the output
  is bit-identical.
- **CONTRIBUTING.md:** what makes a useful speed report, bug report or pull request (#21). The README's table of
  speeds measured by users has 2x CMP 170HX with Maya-M at 61.3 tokens/s (#22, @ZackO2o).
- Checked on 2x Tesla V100: the engine's parity tests pass, the prompt attention matches F32 (1.5e-4), the server's
  102 tests and the 40 setup / tokenizer tests pass, tool calls work end to end; decode and prefill unchanged or faster. NVIDIA code is unchanged by the
  AMD pull requests.

## v1.0.14 - 2026-10-08

Maya runs on two AMD GPUs (experimental), with MTP drafting on the second card, contributed by @boxwrench.

- **Two AMD GPUs (#14 by @boxwrench):** `./maya.sh --backend hip --gpus 0,1` splits the layers across two supported
  cards (RX 7900 XT / XTX, Radeon AI PRO R9700 / RX 9070; they may be different models), and the second card runs
  the MTP block that drafts the next token. Setup puts the card with more VRAM first and writes one hipBLASLt tuning
  table per card's architecture (`STRATA_HIPBLASLT_TUNING` takes a `:`-separated list). Measured by @boxwrench with
  Maya-S on an R9700 + RX 7900 XT: decode (writing the answer) about 33 tokens/s against about 15 on the RX 7900 XT
  alone, prefill (reading the prompt) about 490 tokens/s on a 4K-token prompt against about 414. docs/AMD_MAYA.md has
  the details.
- NVIDIA: unchanged - the change is in the AMD setup and the AMD-only prompt GEMM code; every NVIDIA target builds.
- We have no AMD hardware; these results are the contributor's.

## v1.0.13 - 2026-10-08

Tool calls work: GLM-5.3-Flash's function calls reach your apps and coding agents instead of ending the request.

- **Tool calls (issue #5, reported by @xldistance):** GLM-5.x writes its calls in its own form
  (`<tool_call>NAME<arg_key>...</arg_key><arg_value>...</arg_value></tool_call>`), and the server read only another
  model family's form, so every tool call ended the request with "malformed tool call" - in the chat's tools, MCP,
  and every OpenAI or Anthropic client (Claude Code, agents). Both forms are read now, whole and streamed (the call's
  name as soon as it is written, then its arguments piece by piece), and checked end to end: the call, its result
  in the next turn, both APIs.
- **A call only quoted in the answer stays text:** a `<tool_call>` inside a code block or inline code (an example the
  model shows) is never run - an example `rm -rf` must not reach your shell (from Strata #1058).
- **A stuck engine is restarted:** an engine that says nothing for 90 s and in that time uses no CPU, disk or GPU is
  ended, the request gets an error, and the next request starts it again; a silent engine that is working (a long
  prompt on a slow PC) is never ended (`STRATA_ENGINE_STALL_S`, `0` = off; from Strata #1317).
- **The server, from Strata 0.1.41:** up to 256 connections wait to be accepted (an agent opening many at once got
  "connection reset"; `STRATA_HTTP_BACKLOG`); a request body is checked before it is read (a bad Content-Length is a
  400, one over 256 MiB a 413 - `STRATA_MAX_BODY_MIB`), relays' chunked bodies are read, and a malformed request is
  a 400 with its traceback in the server log instead of a dropped connection; `--api-key` takes several keys
  (`KEY1,KEY2`, or a list in the config).
- `--env` now also reaches these server settings (the rest still go to the engine).
- Checked: 92 server tests (12 new for tool calls, 10 for the rest); the engine is unchanged from v1.0.12.

## v1.0.12 - 2026-10-08

Maya runs on up to 16 GPUs and reads long prompts much faster on one GPU, contributed by @needmorevram.

- **Up to 16 GPUs (#12 by @needmorevram):** `--gpus 0,1,2,...` takes up to 16 GPUs (two before). Two GPUs split the
  layers in the middle as before; with more, each GPU takes a share sized to its free VRAM (`STRATA_GLM_SPLIT` or the
  config's `"layer_split"` pin it). Measured by @needmorevram on nine GPUs (8x RTX 5060 Ti 16 GB + an RTX 3090):
  decode (writing the answer) about 28 tokens/s, prefill (reading the prompt) 1,150-1,210 tokens/s on 8K-token
  prompts.
- **Prefill on one GPU:** bigger prompt chunks (up to 32,768 tokens, sized from the free VRAM); each expert's output
  added in as soon as it's computed, so a chunk holds about twice the tokens; the least-used RAM-tier experts computed
  on the CPU while the GPU loads the rest; experts copied to the GPU while the attention runs; faster sparse-attention
  scoring; a tensor-core attention kernel for Ampere and newer. 1x Tesla V100 with Maya-S: 2K / 8K / 16K-token prompts
  267 / 373 / 362 -> 263 / 578 / 620 tokens/s. 2x V100: 293 / 485 / 553 -> 313 / 541 / 674 tokens/s.
- **Decode with most experts in RAM:** hot RAM-tier experts move into VRAM in the background while it answers
  (`STRATA_GLM_PROMOTE`), and on two-socket machines the RAM tier is spread over both sockets' memory. On
  @needmorevram's RTX 3090: 15.3 -> 18.7-19.9 tokens/s. 1x and 2x V100 with Maya-S: unchanged
  (17.1 and about 27.6 tokens/s).
- **`./maya.sh --calibrate`:** measures decode with a few CPU-lane settings (how many RAM-tier experts go over PCIe
  instead of to the CPU, and how many CPU threads) and keeps one only if it is more than 3% faster (README > Tuning).
- **`--models-dir`** names the folder downloaded models go to (`--data-dir` before; older configs still work).
- **Our follow-ups to #12:**
  - Builds for Volta / Turing (V100, RTX 20) and Windows again: the new attention kernel compiles only for Ampere and
    newer, the page-cache drop is Linux-only, and the AVX-512 kernel converts FP16 in a way MSVC accepts.
  - One GPU beside a 6-core CPU kept its decode speed: the CPU's share of each token is cut into about 48 pieces in
    all (`STRATA_GLM_CPU_SPLIT`). One piece per thread, as submitted, took 1x V100 from 17.0 to 14.3 tokens/s; now
    17.1. Machines with 40 or more threads still stream one piece each.
  - The tokenizer remembers what it has read: a 220K-token agent prompt is tokenized in 0.23 s instead of 0.89 s, and
    in 0.013 s when it is sent again with a new turn (the same token ids).
- **Checked:** the engine's parity tests pass on 1x and 2x V100. On held-out text the model's loss stays within
  v1.0.11's run-to-run noise; on one GPU it now varies a little more from run to run.

## v1.0.11 - 2026-10-08

Maya runs on AMD GPUs (experimental): RX 7900 XT / XTX and Radeon AI PRO R9700 / RX 9070 on Linux, contributed by
@boxwrench.

- **AMD (experimental, #7 by @boxwrench):** `./maya.sh --backend hip` builds Maya's engine with ROCm 7 for RX 7900
  XT / XTX (gfx1100) and Radeon AI PRO R9700 / RX 9070 (gfx1201) - Linux, one GPU, text only. Measured by
  @boxwrench with Maya-S: on the R9700, decode (writing the answer) about 20 tokens/s and prefill (reading the
  prompt) up to 490-560 tokens/s; on the RX 7900 XT, prefill up to about 410 tokens/s. Setup and measurements:
  docs/AMD_MAYA.md.
- **Prefill on AMD:** the prompt projections go through hipBLASLt with tuning tables for each card, and the prompt
  runs in bigger sub-batches on cards with room (`STRATA_GLM_PREFILL_SUB`; NVIDIA keeps 256).
- The groundwork, the GPU-to-CPU signal fix, came in v1.0.7 (#2).
- NVIDIA: unchanged - the same tokens as v1.0.10 on 2x Tesla V100, every target builds.
- We have no AMD hardware ourselves; these results are the contributor's. Tell us how it runs on yours (`--bench`
  and `--report` learn AMD in a follow-up).

## v1.0.10 - 2026-10-08

RTX 20-series cards now read prompts on their tensor cores too.

- **Prefill on Turing (RTX 20-series, Titan RTX, Quadro RTX):** the tensor-core prompt attention now keeps its context
  in registers on these cards, so it fits their 64 KB of shared memory. They had been using the slower F32 kernel.
  2x TITAN RTX, an 18,476-token prompt: 62 s -> 58 s of prefill (reading the prompt). By @dummerjindabin (#10).
  Other cards keep the kernel they had; that variant's arithmetic is only correct on Turing and newer (a V100 got the
  attention wrong with it), so it is used only where the other one doesn't fit. A V100 gives the same tokens as
  before.
- **Prefill for 4-bit (Q4_K) weights:** they are converted for the tensor cores the fast way, as 5- and 6-bit ones
  already were - the same values. A test quant with 4-bit attention, 1x V100: 224 / 291 / 285 ->
  268 / 368 / 358 tokens/s at 2k / 8k / 16k, the same tokens. Maya-S and Maya-M are unchanged.

## v1.0.9 - 2026-10-08

Switching between conversations no longer re-reads them: Maya keeps the last few on the SSD.

- **Conversation slots:** when a request doesn't continue the conversation the engine holds - another chat, or an
  agent tool's side request (a title, a sub-task) - that conversation is first set aside in a file on the SSD (its
  attention caches and recurrent state, about 0.15 GB plus 21 KB a token: 0.2 GB at 3K tokens, 0.8 GB at 30K), and a
  later request that continues it takes it back instead of reading its whole prompt again. On 1x Tesla V100 with
  Maya-S, going back to a 3,500-token conversation after another one: prefill (reading the prompt) 10.2 s -> 2.2 s;
  setting it aside 0.09 s, taking it back 0.06 s. A conversation taken back from its file continues token for token as
  it would from memory, and each one still recalls its own details after others ran in between (one GPU, and the
  two-GPU split with the MTP block). Requests still run one at a time. Up to 4 conversations of 1,024 tokens or more, 16 GB on disk, never
  below 8 GB free; `STRATA_GLM_SLOTS=0` turns it off (README > Tuning).
- **Prefill:** the disk read-ahead buffer grows to 3% of free RAM, up to 96 experts (was 2%, up to 64): on two GPUs
  the second one no longer waits on the SSD between layers (2x Tesla V100 with 30 GB RAM: +1% prefill; with 64 GB RAM,
  which reads the SSD less, unchanged).
- README: a table of speeds measured by users (`--bench`), starting with 2x TITAN RTX.
- `--bench` / `--report`: a prompt-only request's engine line no longer shows a decode speed in every case it has
  none.

## v1.0.8 - 2026-10-08

`--bench` warms up before it measures prefill, so speed reports compare fairly.

- **`--bench`:** one unmeasured prompt is read before the 2k and 8k prefill measurements. The 2k figure used to be
  the first prompt after start-up, with the caches still cold, and could read lower than the 8k one (152 vs 238
  tokens/s on a Titan RTX pair). Reported by @dummerjindabin (#8).
- **`--bench` and `--report`:** a request that only read a prompt shows just its prefill time in the engine lines,
  not a meaningless decode speed (it read "96,000 tokens/s").

## v1.0.7 - 2026-10-08

RTX 20-series cards (Turing) no longer crash on long prompts.

- **Fix (RTX 20-series, Titan RTX, Quadro RTX):** any prompt longer than about a thousand tokens stopped the engine, and
  the server restarted it with the conversation lost. The prefill attention asked for 66 KB of shared memory, more
  than the 64 KB Turing GPUs have, and the failure went unnoticed until the engine crashed. Both attention kernels
  now keep the cached rows in shared memory in their 16-bit form - the same values and arithmetic in half the space
  (34 KB, which every NVIDIA card gives without asking). On Turing, decode at long context also gets the faster
  attention it was silently skipping. Other cards: the same answers token for token, the same speed. Found and
  diagnosed by @dummerjindabin (#8).
- **AMD groundwork (#2, by @boxwrench):** the signals the GPU sends the CPU (the expert requests the CPU lane answers,
  the doorbells) are published past AMD's GPU cache, as in Strata #697, and a new HIP test replays the real routing
  handoff. The Linux AMD setup itself is in review (#7). NVIDIA: unchanged.

## v1.0.6 - 2026-10-08

A standard speed test: `./maya.sh --bench` (Windows: `START-MAYA.bat --bench`).

- **`--bench`** measures the installed model on your machine in a few minutes, with Maya stopped: decode on the same
  three questions everywhere (after a warm-up answer) and prefill at 2k and 8k tokens, through the engine the way the
  dashboard starts it. It writes `maya-bench.txt` with the results and the engine's per-token breakdown; `--report`
  includes it - so speed reports from different machines can be compared.
- README: single-GPU speeds (1x Tesla V100 32 GB, 64 GB RAM: decode up to 19 tokens/s, prefill up to 370 tokens/s).

## v1.0.5 - 2026-10-08

Maya-M is out: the larger quant (116 GB), closer to the full model token by token.

- **Maya-M** on Hugging Face (`Maya-M/`): IQ2_S gate/up experts with error-feedback rounding, IQ3_XXS down
  projections, IQ3_S in the most sensitive layers, from Z.ai's FP8 release with the FP8 model's own statistics,
  calibrated toward tool calls and front-end code. Against the FP8 model: 23% lower KL divergence than Maya-S
  (0.329 vs 0.428), the same next token 86.2% of the time (Maya-S 83.3%), and 97.9% of its zero-shot accuracy - the
  same as Maya-S (multiple-choice tasks do not separate the two). Set it up with
  `./setup.sh --setup --model Maya-M` (Windows: `START-MAYA.bat --setup --model Maya-M`); downloads are checked
  against their published sha256. Maya-S stays the default. Results: `bench/results/MAYA-M.md`.
- **Decode:** the dense matrix-vector products run in kernels compiled for their weight type (Q6_K, Q8_0, Q4_K,
  Q5_K) - 10% faster per product, bit-identical results; it shows on cards that hold most experts in VRAM.
- `--model` now takes that download even when an earlier setup used `--gguf-dir`.

## v1.0.4 - 2026-10-08

Faster prefill again (how fast Maya reads your prompt), and more room for experts at long context.

- **Prefill attention on the tensor cores:** the prompt's attention (the absorbed MLA over each token's selected
  positions) now runs on the GPU's tensor cores, with the next positions loaded while the current ones compute - FP16
  operands with F32 accumulation, as flash attention (within ~1e-3 of before). RTX 20-series cards keep the previous
  kernel automatically. Prefill on 2x Tesla V100 32 GB, prompts of 2k / 8k / 16k / 30k tokens: 273 / 428 / 487 / 506
  -> 286 / 469 / 538 / 561 tokens/s (since v1.0.1: +19% / +42% / +56%). On one of those GPUs: 8k-token prompt 226 ->
  243 tokens/s.
- **The attention cache in FP16:** half the memory, so more of the GPU holds experts - at the default 32K context
  0.66 -> 0.47 GB a GPU, at 128K about 0.8 GB more for experts on each GPU (faster decode at long context).
- Quality: the same long texts scored before and after (6,000 tokens read, the next 400 scored) differ by +0.8% in
  likelihood, less than two runs of the same engine differ from each other (+1.4%) - no measurable change.

## v1.0.3 - 2026-10-07

A one-command report for problems and speeds: `./maya.sh --report` (Windows: `START-MAYA.bat --report`).

- **`--report`** writes `maya-report.txt` in the Maya folder: your GPUs (VRAM, driver, PCIe link), CPU, RAM, disks,
  your Maya setup (model, context, GPUs) and the engine log's speed lines - how the model is split across VRAM, RAM and
  the SSD, and where each token's time goes. Attach it when you report a problem or a speed, so the engine can be
  tuned for your machine. Nothing is sent anywhere; your home folder shows as `~` and no API key is included.

## v1.0.2 - 2026-10-07

Faster prefill (how fast Maya reads your prompt): up to 46% on two GPUs and up to 2x on one.

- **Prefill speed:** the experts a prompt needs that are neither in VRAM nor in RAM are read from the SSD ahead of
  time into a deeper buffer (the reader was keeping the NVMe at about a quarter of its speed), the next layer's
  experts are read while the current one computes, and the prompt is cut into bigger pieces on bigger cards (fewer
  times every expert is fetched). Prefill measured on 2x Tesla V100 32 GB with 30 GB RAM, prompts of 2k / 8k / 16k /
  30k tokens: 240 / 331 / 345 / - -> 273 / 428 / 487 / 506 tokens/s. On one of those GPUs: prefill of an 8k-token
  prompt 115 -> 226 tokens/s. Answers are unchanged in quality (the same text, up to rounding).
- **Support Project Maya:** [buymeacoffee.com/peasantsmith](https://buymeacoffee.com/peasantsmith) (README, and the
  Sponsor button on GitHub).
- README: how Maya grew out of Strata; exported chats are named `maya-chat-*.md`.

## v1.0.1 - 2026-10-07

- **Windows (experimental):** `START-MAYA.bat` sets Maya up the way `./maya.sh` does on Linux - Python, the
  engine and the image encoder compiled with Visual Studio 2022 Build Tools and CUDA 12.8, the model download, the
  dashboard. The engine reads the model's experts with unbuffered parallel reads and sizes its pinned RAM to what
  Windows allows (RAM + page file). It compiles on Windows; it has not been run on a Windows PC with an NVIDIA GPU
  yet - tell us how it runs. See README > Windows.
- **Fix:** a second GPU big enough to hold all of its experts (e.g. 64 GB cards) stopped the start with "the pinned
  RAM tier did not allocate".
- **Fix:** temperature 0 is greedy and deterministic again.

## v1.0.0 - 2026-10-07

The first release.

- **Maya-S** (96.5 GB): Project Maya's compact quant of GLM-5.3-Flash, made from Z.ai's FP8 release. It keeps
  97.9% of the FP8 model's zero-shot accuracy (ARC-Easy, ARC-Challenge, HellaSwag, WinoGrande, PIQA).
- The engine: the model's experts tiered across VRAM, pinned RAM and the SSD, one GPU or two that share the layers,
  MTP speculative decoding, a thinking budget, images on demand.
- The installer (`./setup.sh`), the dashboard and the OpenAI / Anthropic compatible API.
