# FITQ 2.0 quants on Abyss (Ling-3.3-flash, experimental)

Abyss reads **FITQ 2.0** checkpoints of inclusionAI's **Ling-3.3-flash**
on the same fast path as its GGUF files: the sentence model, the 63 KDA + 9 MLA/CSA layers and
the 68 x 512 routed experts run through Abyss's Ling path, with the FITQ weights kept in their
packed form on the GPU, in the pinned RAM tier and on disk.

FITQ 2.0 is the rotated trellis format of the TensorFold project (Apache-2.0; the FITQ 2.0
specification is CC BY 4.0). Abyss ports the dense and routed-expert codecs to its CUDA
and CPU lanes; the format and reference kernels are TensorFold's, the Abyss integration, CPU
lane and prompt kernel tuning are Abyss's.

## The model that was tested

The only FITQ 2.0 checkpoint Abyss has been run with is:

- **`BobClawblaw/Ling-3.3-flash-FITQ2-2.5bpw-dense4bpw`**
  (<https://huggingface.co/BobClawblaw/Ling-3.3-flash-FITQ2-2.5bpw-dense4bpw>),
  snapshot `de9b009509b873cd9b6adf829a2f2c4d599c4897`, 142 safetensors shards, **171.82 GiB**
  (experts **160.27 GiB**).
- Dense part (4 bpw): 579 `fq4` matrices, 42 `plain8` matrices, plus exact F32/BF16 tensors
  (routers, norms, embeddings/head, MLA projections, Qwen3-ViT). The pack's `pack/` directory
  carries `dense.bin` (793 MiB), `fitq.txt` (4.7 MiB), `index.txt`, `native_experts.txt`,
  `slots/` and `tokenizer/`; the snapshot root carries `fitq-ling.gguf` (3.9 GiB, exact
  BF16/F32 tensors including 334 Qwen3-ViT vision tensors).
- Routed experts: layers 4..71, 512 experts a layer (34,816 experts), all code 7 (`fq2p5`,
  2.5 bpw), rotations 128 in / 128 out, blob 4,942,656 bytes (4.71 MiB) in the
  `[gate | up | down]` layout, each part `[weights | s_row | out_signs]` 16-byte aligned.
- No MTP/NextN weights: `config.json` has `num_nextn_predict_layers = 0` and neither
  `pack/index.txt` nor `pack/fitq.txt` has `blk.72` / nextn entries. There is no learned
  drafter in this checkpoint; adaptive n-gram/copy drafts still work by default.

Tested on 31.12.2026 on an **RTX 5090 32 GB** (sm_120a), i9-14900K (AVX2 + AVX-VNNI, no
AVX-512), 183.7 GiB RAM, CUDA 13.4, context 262,144 tokens, engine `v1.3.330` with the FITQ
2.0 changes.

## What works

- **Dense FITQ 2.0:** `fq4` (code 7 dense decoder), `plain8` and exact BF16/F32 projections on
  the Ling path, including KDA/MLA/CSA, dense FFN layers 0..3, shared experts, router/indexer
  and embeddings; `kTypeFITQ = 201` in the Abyss weight slot (`src/kernels/cuda/ling_fitq2_dense.cu`,
  `include/strata/kernels/ling_fitq2_dense.hpp`).
- **Routed experts in the MoE tiers:** VRAM slots, pinned RAM tier and disk streaming; CUDA
  decode kernels (`fitq_moe_gu_kernel`, `fitq_moe_dn_kernel`, SwiGLU limits, input/output
  rotations, BF16-rounded weighted combine + shared expert).
- **CPU lane:** AVX-VNNI (`vpdpbusd`) int8 activation dots with an AVX2 code-7 decoder for
  RAM-tier experts (`src/kernels/cpu/fitq_cpu.cpp`); enabled automatically on a CPU with
  AVX-VNNI when the layer is uniform code 7 / rot 128. On the tested host one expert costs
  ~0.24 ms on the CPU against ~0.17-0.21 ms over PCIe, and the adaptive split sends roughly
  2-4 of the 8 RAM-tier experts a route to the CPU.
- **Prompt path:** grouped BF16 MMA over the expert rows in `glm_prefill.cu` (`run_set_fitq` ->
  `fitq::prompt_expert`), with the rows split across blocks (`m_chunk = 32` by default;
  `STRATA_FITQ_PROMPT_M` overrides with 16, 32, 64 or 128).
- **Speculative n-gram/copy drafts:** enabled for Ling, including this FITQ pack:
  adaptive repeat/continuation windows draft up to 5 tokens (6 columns, so the FITQ dense verify
  rows stay on the exact stage-1 path). Verify runs on the token path: Ling CSA layers replay
  `fast_ling_csa` column by column instead of the prompt mixer. With the decode CPU lane off
  the greedy answer is bit-for-bit the same with and without drafts (367-token copy and
  193-token prose); see the copy-draft measurement below.
- **Vision:** works on demand through `abyss-vision`, using the standard
  `mmproj-Ling-3.3-flash-F16.gguf` from the IQ2_M snapshot (`"prep": "ling3vl"`, on-demand
  VRAM lending). `fitq-ling.gguf` holds the exact BF16 vision tensors, but it is not an mmproj
  file (no `clip.projector_type` / `clip.vision.*` metadata, and `ling3vl` reads F16 weights).
  A 900x220 PNG "QODER 7 * 6 = 42" was transcribed exactly in 4.6-5.0 s; `/health` reports
  `images: true`.
- **No new engine flags:** the pack is selected with the existing `--glm-pack <snapshot>/pack`
  argument (dense rows are read from `pack/fitq.txt`, experts from the safetensors files).

## Measured on the tested model

Host: RTX 5090 + 183.7 GiB RAM, port 8097, `--max-context 262144 --prefill auto`, vision
enabled on demand, `STRATA_GLM_RAM_GB=176`, `STRATA_GLM_RAM_RESIDENT=1`,
`STRATA_GLM_POOL_GB=18.0`, `STRATA_GLM_PIN_PIECE_MB=1024`, `STRATA_GLM_SLOTS=2`,
`STRATA_GLM_RESERVE_MB=1024`.

| Metric | This FITQ 2.0 checkpoint | Xylolabs IQ2_M (same host/port) |
| --- | ---: | ---: |
| Expert residency | VRAM pool 19.09 GiB / 4,148 slots (61/layer) + pinned RAM 157.87 GiB / 34,288 slots; **all 34,816 experts in VRAM or pinned RAM**, `disk evictions are OFF` | RAM tier 155.99 GiB, `POOL_GB=10.0` |
| Disk reads | `disk 0.00 reads/tok` (also after 32K prompt + vision) | `disk 0.00 reads/tok` |
| Decode, 512-token context (ABBA median) | **34.84 tok/s** | 32.30 tok/s |
| Decode, 2K-token context (ABBA median) | **20.09 tok/s** | 22.63 tok/s |
| Decode, 9 quality probes median | 22.7 tok/s (range 19.3-39.4) | 25.4 tok/s |
| Prefill 4K / 16K / 32K (wall tok/s, split-M) | **651 / 1143 / 1268** | 1016 / 2055 / 2297 |
| Quality probes | **8/9**, same as IQ2_M; both miss only the formal `fibo_code` check (the check requires the literal `6765`, the model writes `print(fib(20))`) | 8/9 |
| Vision probe | 900x220 text image: exact transcription, 4.6-5.0 s | works |

**Copy drafts (2026-12-31).** A 397-token prompt asking to repeat 20 lines verbatim
generated 367 tokens: **14.7 s = 25.0 tok/s** with drafts against **16.9 s = 21.7 tok/s**
without (`STRATA_DS4_SPEC=0 STRATA_Q35_COPY_K=0`), with 218 of 225 drafts accepted (96.9%).
The greedy answer is identical with the CPU lane off (367-token copy and 193-token prose).
Math (`1788 * 42 + 999` -> `76095`) and normal prose stay coherent; prose decode is within
noise of the no-draft run (~17-18 tok/s).

Notes on the numbers: the ABBA run used the engine before the split-M prompt patch; the split-M
prompt patch raised prefill to the values in the table (from 424 / 527 / 548 tok/s for 4K /
16K / 32K). Decode and quality were unchanged
by that patch. No KL/perplexity number against llama.cpp or a float64 forward has been
measured for this FITQ pack; the 9-probe task set is the only quality comparison here.

## Limitations

- **Only uniform code-7 (`fq2p5`) experts with rot 128 are implemented.** The loader is
  fail-closed: a layer with another code, mixed codes, another rotation or a non-uniform blob
  layout is rejected. Dense FITQ codes other than those in this pack are covered by the
  dense stage-0 kernels but have not been run in a full model.
- **CUDA only** for FITQ kernels; the HIP build has stubs that return false (Ling itself runs
  on CUDA here). The CPU lane needs AVX-VNNI (without it the CPU lane stays off; the GPU path
  still works).
- **No MTP/NextN weights or learned drafter** in this checkpoint. Adaptive n-gram/copy drafts
  are enabled by default.
- **Prompt CPU share is off for FITQ.** Staged prompt experts are computed on the GPU (split-M
  MMA); the CPU lane is used by decode only.
- **No `setup-deepseek.sh --model` entry yet.** Use the prebuilt `pack/` from the checkpoint;
  Abyss does not ship a FITQ packer in `tools/` (the packer used to build it lives with the
  port plan, not in this engine tree).
- Vision uses the IQ2_M F16 mmproj because `fitq-ling.gguf` is not an mmproj and its vision
  tensors are BF16; `abyss-vision`'s `ling3vl` path expects F16 weights and clip metadata.
- A `fitq-ling.gguf` is in the snapshot root for the exact tensors; it is not an mmproj and is
  not passed to the engine as `--glm-pack`.

## Running by hand

Abyss's `serve/server.py` takes a JSON config with `--glm-pack`; the FITQ pack does not need
a setup step. A minimal text + vision config (put the real per-slot API key in `api_key`):

```json
{
  "exe": "/path/to/Abyss/build-linux/abyss",
  "args": ["--glm-pack", "/path/to/Ling-3.3-flash-FITQ2-2.5bpw-dense4bpw/snapshots/de9b009509b873cd9b6adf829a2f2c4d599c4897/pack",
           "--max-context", "262144", "--prefill", "auto"],
  "cwd": "/path/to/Abyss",
  "tokenizer": "/path/to/Ling-3.3-flash-FITQ2-2.5bpw-dense4bpw/snapshots/de9b009509b873cd9b6adf829a2f2c4d599c4897/pack/tokenizer",
  "model_name": "ling-3.3-flash-fitq2",
  "gpu": 0,
  "host": "0.0.0.0",
  "port": 8097,
  "env": {
    "STRATA_GLM_RAM_GB": "176",
    "STRATA_GLM_RAM_RESIDENT": "1",
    "STRATA_GLM_POOL_GB": "18.0",
    "STRATA_GLM_PIN_PIECE_MB": "1024",
    "STRATA_GLM_SLOTS": "2",
    "STRATA_GLM_RESERVE_MB": "1024"
  },
  "vision": {
    "exe": "/path/to/Abyss/build-linux/abyss-vision",
    "mmproj": "/path/to/Xylolabs--Ling-3.3-flash-GGUF/snapshots/<rev>/mmproj-Ling-3.3-flash-F16.gguf",
    "model": "/path/to/Ling-3.3-flash-FITQ2-2.5bpw-dense4bpw/snapshots/de9b009509b873cd9b6adf829a2f2c4d599c4897/fitq-ling.gguf",
    "gpu": true,
    "prep": "ling3vl"
  }
}
```

Start with `python serve/server.py --engine strata --config <file.json> --port 8097`, or run
`build-linux/abyss --glm-pack <snapshot>/pack --max-context 262144 --prefill auto` for a
text-only engine.

### Tunables

| Variable | Default | Meaning |
| --- | --- | --- |
| `STRATA_GLM_RAM_GB` | derived | RAM-tier budget (this pack uses 176 on the 184 GiB host: 157.87 GiB / 34,288 slots with resident mode) |
| `STRATA_GLM_RAM_RESIDENT` | off | `1`: every non-VRAM expert gets a RAM slot (+16 slack/layer), disk evictions are OFF; the engine verifies all experts are in VRAM or pinned RAM |
| `STRATA_FITQ_PROMPT_M` | 32 | rows per `fitq_prompt_mma_kernel` block (16, 32, 64 or 128); 32 measured fastest, 16 and 64 slower |
| `STRATA_GLM_CPU_LANE` | on | `0` disables the CPU lane (and its share of RAM experts) |
| `STRATA_GLM_PREFILL_CPU` | on | has no effect on FITQ layers (their prompt path is GPU MMA only) |

## Diagnostics

The engine logs at start:

```
fitq2 dense: 621 projections (fq4=579, plain8=42, exact=841)
glm pack: CUDA0 FITQ experts: 68 layers, 34816 experts, 4.71 MB a blob (160.27 GB)
```

`glm stat` reports `disk 0.00 reads/tok`, `vram hit`, `ram fetches`, `cpu lane .../tok` and
`prompt ... ms/tok` as for other MoE models. The tested slot kept `disk 0.00` in decode and
after a 32K prompt; `RAM-resident verified: all 34816 experts are in VRAM or pinned RAM`
confirms full residency.

## Source layout and attribution

- Format/table reader: `src/core/glm_fitq_table.hpp`, `include/strata/kernels/ling_fitq2_moe.hpp`.
- CUDA dense/decode/prompt kernels: `src/kernels/cuda/ling_fitq2_dense.cu`,
  `src/kernels/cuda/ling_fitq2_codes.cuh`, `include/strata/kernels/ling_fitq2_dense.hpp`.
- CPU lane: `src/kernels/cpu/fitq_cpu.cpp`, `include/strata/kernels/cpu/fitq_cpu.hpp`.
- Integration: `src/core/glm_model.cu` (pack loader), `src/core/glm_fast_path.cu` (MoE tiers,
  CPU lane), `src/core/glm_prefill.cu` (`run_set_fitq`).
- Attribution: TensorFold is Apache-2.0; the FITQ 2.0 specification is CC BY 4.0. The ported
  codec tables/kernels follow TensorFold's `ling_fitq2_*.cuh` and `ling_fitq2.zig`.
