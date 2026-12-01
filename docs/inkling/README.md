# Inkling 2 Small (beta)

[日本語](README.ja.md)

Thinking Machines' [Inkling-2-Small](https://huggingface.co/thinkingmachines/Inkling-2-Small) (Apache-2.0): 594B
parameters, ~17B active a token - 48 layers (40 sliding-window, 8 full), hidden 4,608, GQA 48 / 8 heads, 384 experts
top 8 a layer. Abyss runs [peasantsmith's IQ2_XXS-mix GGUF](https://huggingface.co/peasantsmith/Inkling-2-Small-GGUF)
(150.0 GB, 4 shards; IQ2_XXS gate / up, IQ1_S / IQ1_M / IQ2_XXS / IQ2_XS down, attention Q8_0) on one NVIDIA GPU:
the experts that do not fit VRAM + the RAM tier are read from the SSD. Text only; no drafter yet.

```sh
./setup-deepseek.sh --model inkling2small --download-model   # Inkling-2-Small-IQ2_XXS-mix-0000{1..4}-of-00004.gguf (150.0 GB)
```

Setup takes the files at the commit they were measured with (`929dc580`, SHA-256 checked), writes a 64K-context
config with the RAM tier at RAM - 34 GB (`STRATA_GLM_RAM_GB`, as V4.1 / Hy4: 89 on a 123 GB PC) and the model's
sampling (temperature 1.0, top_p 1.0). Keep the files on a fast NVMe: 2-5 of a token's 384 expert lookups are read from it.

## The file

The GGUF is llama.cpp PR #32187's `inkling2` layout, not the one llama.cpp's master reads (the Mini files'):
other tensor and key names, the short convolutions' residual and output scale folded into their taps, the full
layers' dynamic taps pre-scaled, the relative projection stored `[d_rel][extent]`, gate and up as two tensors.
`tools/iq_pack.py` writes the F32 tensors in master's names and form, so the engine's Inkling kernels read them
as they read the Mini's: the convolutions are unfolded back to the checkpoint's BF16 taps (each one checked: the
fold of the written value gives the file's bytes, bit for bit), the dynamic taps times 3, the projection transposed.
The pack is 0.4 GB (the F32 tensors; the rest is read from the shards). The engine reads the PR's hparam names and
takes the head's first 200,058 rows (the file lists the padded vocabulary).

## Correctness

No llama.cpp build with PR #32187 is used here. The check is a float64 reference written from the model's
definition (`bench/ink2s/ref_ink2s.py` in Abyss-tools: it reads the GGUF itself in the PR's form, the weights
dequantized by gguf-py), teacher-forced over a 17-token English text: against the engine's token path
(`STRATA_DETERMINISTIC=1`), the same top-1 token at 16 of 16 positions, KL mean 0.010, max 0.038 (the engine's FP16
KV and q8_1 activations against float64). Greedy answers are sensible in English and Japanese.

## Speed

RTX 5090 (PCIe Gen4 x4, 32 GB), 123 GB RAM, the model on the root NVMe, iGPU off, `--prefill auto`, 512 tokens,
median of 3 (each run its own start):

| prompt | context | RAM tier | decode | prompt |
|---|---|---|---:|---:|
| 4K (4,030 tokens) | 8K | 89 GB | 34.2 tok/s | 426 tok/s |
| 4K | 64K | 89 GB | 31.2 tok/s | 409 tok/s |
| 4K | 64K | 80 GB | 28.9 tok/s | 381 tok/s |
| 8K (8,024) | 64K | 89 GB | 30.8 tok/s | 636 tok/s |
| 32K (32,024) | 64K | 89 GB | 28.8 tok/s | 1,539 tok/s |

Decode is bound by the CPU lane (~160-178 RAM-tier experts a token, 16-19 ms of the 31-36 ms) and the SSD
(2-5 reads a token); 52-59% of the expert lookups hit VRAM. Hidden 4,608 takes the fused token path and the token
graph (they took n_embd <= 4,096 before): 32.4 -> 34.2 tok/s against `STRATA_INK_FUSE=0` (4K, 8K context), the
same tokens (md5 under `STRATA_DETERMINISTIC=1`). Outputs vary from run to run with the CPU lane on, as on the other
models that use it.

## Serving

`serve/server.py` reads the Small's chat template (the PR's: tools in OpenAI's form only, an `effort_text` macro) as
an Inkling template. At effort 0 (thinking off) the Small writes no thinking message - its answer opens with
`<|content_text|>` at once (the Mini writes a short one): the server sends the engine `think_skip=` with those
tokens, so the end guard and the thinking budget leave such an answer alone (before, the guard read its end as "no
answer" and the answer came twice, and the budget closed a code answer midway). Checked through the server: English,
Japanese, code and a tool call, thinking on and off; the Mini's answers unchanged.

With thinking off, Inkling can write a short note as one text message and then answer in a second one. Since v1.3.231
the server holds the turn's first text message until a newline, 1,024 characters or the end of the turn; if a second
text message starts first (no tool call between), the held text goes out as reasoning (OpenAI `reasoning_content`,
Anthropic thinking block) instead of being glued to the answer. A one-message answer is the same bytes as before; when
streaming, its first line can arrive a little later.

## Not yet

- The drafter: the repo's `Inkling-2-Small-MTP-BF16.gguf` (arch `inkling2-mtp`, 3.4 GB) is a different block from
  the Mini's DSpark (5 dense layers with RoPE and context projections over 8 target taps, a recurrent Markov head);
  not read yet.
- Images (`mmproj`), AMD GPUs, a layer split across GPUs, `--parallel`.
