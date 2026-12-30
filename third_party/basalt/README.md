Basalt (MIT, Copyright (c) 2026 Jesús Gulfo). Adapted in Abyss, changed as each file's header says:

- `src/kernels/cuda/qsa_row_attn.cu` from `src/models/qwen4exp/kernels/qsa_prompt_attn_body_warp.inc` (itself adapted from Infernix: `../infernix`)
- `src/kernels/cuda/hc4_gate_mix.cu`: the tile layout of `src/models/qwen4exp/prefill/kernels_body_hc.inc`
- `src/kernels/cuda/gdn_prompt.cu` from `src/kernels/cuda/gdn_prompt.cu` (itself adapted from Infernix and ninfer: `../infernix`, `../ninfer`)
- `src/prefill/i8_tile.cu` from `src/prefill/i8_gemm.cu` (itself adapted from ninfer: `../ninfer`)
- `src/core/hy4_dfly.cu`: the DFly2.1 forward follows `src/models/hy4flash/dfly.cpp`
- `src/kernels/cuda/nemochonk_gdp_tc.cu` from `src/models/mistral5/kernels/gdp_scan_tc.cu`
- `src/kernels/cuda/fp4_sparse_down.cu` from `src/kernels/cuda/mxfp4_down_sparse.cuh`
