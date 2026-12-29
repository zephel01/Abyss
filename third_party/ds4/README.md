ds4 / DwarfStar (https://github.com/antirez/ds4, MIT, the ds4.c authors). Adapted in Abyss:

- `src/kernels/cuda/dsv41_fast.cu`, `include/strata/kernels/dsv41_fast.hpp`: DeepSeek V4.1's attention pooling, candidates and engram kernels,
  from `ds4.c` and `ds4_deepseek41_cuda.cuh`, without ds4's BF16 / FP8 / FP4 rounding emulation
- `src/core/dspark.cu`: the DSpark drafter's arithmetic (also after llama.cpp's dflash)
