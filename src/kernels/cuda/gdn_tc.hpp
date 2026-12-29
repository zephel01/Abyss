// gdn_scan's recurrence for a prompt's rows on tensor / matrix cores (gdn_tc.cu)
#pragma once
#include <cuda_runtime.h>
namespace strata::kernels::q35 {
// false: nothing launched (an older card than sm_80 / gfx12, another shape, no room for the scratch, STRATA_Q35_GDN_TC=0)
bool gdn_scan_tc(float* state, const float* h, int T, int C, const float* gate, const float* beta, int S, int h_k, int h_v,
                 float* o, cudaStream_t s);
}
