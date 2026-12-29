ninfer (https://github.com/Neroued/ninfer, Apache-2.0, by Neroued and the ninfer contributors).

- `src/kernels/cuda/gdn_prompt.cu`: the recurrence's pipeline (a producer warp and a ring of stages), its warp-local state and the
  stripe cost model, from `src/ops/linear_attention/gated_delta_net/recurrence/rtx5090/{chunk_recurrence.cuh,plan.cpp}`, by way of
  Basalt (`../basalt`). Changed: FP32 rows in and out, see the file's header.
- `src/prefill/i8_tile.cu`: the row-scaled int8 GEMM (the ring of bulk-copied stages, the fragments), from `src/ops/linear/kernels/fp8/`, by way of
  Basalt. Changed: a scale a 128 activation values, packed tiles in place of tensor maps, no producer warp, a gated pair in one launch.
