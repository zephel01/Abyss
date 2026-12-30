// include/strata/kernels/nemochonk_gdp_tc.hpp - NemoChonk's GDP recurrence over a prompt's rows on the tensor cores (BF16
// products, sm_90+; adapted from Basalt, MIT: src/kernels/cuda/nemochonk_gdp_tc.cu).
#pragma once

#include "strata/kernels/nemochonk_fast.hpp"

#include <cstddef>

namespace strata::kernels::nc {
/// This device and shape (3 steps) run it.
bool gdp_tc_ok(int heads, int steps);
/// The scratch of T rows at once (fewer: strips).
inline size_t gdp_tc_bytes(int heads, int T) { return (size_t) heads * ((size_t) (T + 15) / 16) * 21264u; }
/// gdp_scan's arguments and result, its products rounded to BF16.  conv, scratch, state and y 16-byte aligned.
/// false: nothing usable ran.
bool gdp_tc(const float* conv, int C, const float* beta_raw, const float* alpha_raw, const float* dt_bias, const float* ssm_a,
            float decay_min, const float* gate_raw, const float* norm_w, float eps, int heads, int steps, int T,
            void* scratch, size_t scratch_bytes, float* state, float* y, cudaStream_t s);
}  // namespace strata::kernels::nc
