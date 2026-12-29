ninfer (https://github.com/Neroued/ninfer, Apache-2.0, by Neroued and the ninfer contributors).

- `src/kernels/cuda/gdn_prompt.cu`: the recurrence's pipeline (a producer warp and a ring of stages), its warp-local state and the
  stripe cost model, from `src/ops/linear_attention/gated_delta_net/recurrence/rtx5090/{chunk_recurrence.cuh,plan.cpp}`, by way of
  Basalt (`../basalt`). Changed: FP32 rows in and out, see the file's header.
