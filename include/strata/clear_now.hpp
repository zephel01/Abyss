// A device clear that is finished when it returns.
//
// cudaMemset on device memory does not wait, and it runs on the default stream: the engine's own streams are made with
// cudaStreamNonBlocking, so nothing orders a kernel launched on one of them after the clear - a late clear can wipe what
// the kernel wrote (seen on an R9700: the MoE models' prompt attention, another answer at each start). For memory that a
// kernel on another stream uses next, outside the load: this one.
#pragma once
#include <cuda_runtime.h>
#include <cstddef>

namespace strata {
inline cudaError_t clear_now(void* p, int value, size_t bytes) {
    const cudaError_t e = cudaMemset(p, value, bytes);
    return e != cudaSuccess ? e : cudaStreamSynchronize(nullptr);
}
}  // namespace strata
