Infernix (https://github.com/Wallawalla47/Infernix, Apache-2.0, by Ian Ranson and the Infernix contributors).

- `src/kernels/cuda/qsa_row_attn.cu`: the per-warp tiles of 16 cells with one merge, from `src/ops/qsa/qsa_prompt.cu`, by way of Basalt
  (`../basalt`). Changed: FP16 caches only, one flat K / V array in place of the paged pools, no output gate.
- `src/kernels/cuda/gdn_prompt.cu`: the chunked delta rule, from `src/ops/linear_attention/gated_delta_net/chunked/`, by way of Basalt. Changed: see the
  file's header.
