Basalt (MIT, Copyright (c) 2026 Jesús Gulfo). Adapted in Abyss, changed as each file's header says:

- `src/kernels/cuda/qsa_row_attn.cu` from `src/models/qwen4exp/kernels/qsa_prompt_attn_body_warp.inc` (itself adapted from Infernix: `../infernix`)
- `src/kernels/cuda/hc4_gate_mix.cu`: the tile layout of `src/models/qwen4exp/prefill/kernels_body_hc.inc`
- `src/kernels/cuda/gdn_prompt.cu` from `src/kernels/cuda/gdn_prompt.cu` (itself adapted from Infernix and ninfer: `../infernix`, `../ninfer`)
- `src/prefill/i8_tile.cu` from `src/prefill/i8_gemm.cu` (itself adapted from ninfer: `../ninfer`)
- `src/core/hy4_dfly.cu`: the DFly2.1 forward follows `src/models/hy4flash/dfly.cpp`
- `src/kernels/cuda/nemochonk_gdp_tc.cu` from `src/models/mistral5/kernels/gdp_scan_tc.cu`
- `src/kernels/cuda/fp4_sparse_down.cu` from `src/kernels/cuda/mxfp4_down_sparse.cuh`
- `src/kernels/cpu/fp4_colmajor.cpp`: the column-major layout and the idea of `src/kernels/cpu/mxfp4_avx512.cpp`
- `src/kernels/cuda/glm_fast.cu` (the 2-bit head): the copy's fit and tile layout from `include/basalt/kernels/head_proxy.cuh`, the histogram's cutoff from `src/kernels/cuda/mx_vhead.cu`
- `src/core/nemochonk_fast_path.cu`: the order of work of the MoE on a second stream follows Basalt's mistral5 session
- `src/kernels/cuda/gdn_chain.cu` from `src/models/qwen4exp/kernels/mid_chain.cu` with the `attn_chain_*`, `dense_tc*` and `gdn_*` headers it includes
- `src/kernels/cuda/hc_chain.cu` from `src/models/qwen4exp/kernels/hc_fused_a3b.cu` with the `hc_fused*` headers it includes
