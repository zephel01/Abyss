// include/strata/kernels/nemochonk_gdp_chunk.hpp - NemoChonk's GDP recurrence over a prompt's rows in chunks: the
// kernels of nemochonk_fast.hpp with the batched GEMMs between them (FP32, cuBLAS).  The math is at the kernels
// (src/kernels/cuda/nemochonk_fast.cu); the result is gdp_scan's up to the sums' order (FP32 throughout).
#pragma once

#include "strata/kernels/nemochonk_fast.hpp"

#include <cublas_v2.h>

#include <algorithm>
#include <cstddef>

namespace strata::kernels::nc {

/// The scratch's floats for groups of at most Tg rows in chunks of c.
inline size_t gdp_chunk_floats(int heads, int steps, int c, int Tg) {
    const size_t nB = (size_t) ((Tg + c - 1) / c) * heads, C = (size_t) c * steps, D = kGdpD, V = kGdpV, NX = D + V;
    const auto pad = [](size_t n) { return (n + 63) & ~(size_t) 63; };
    return pad(nB * (C + c) * D) + pad(nB * 2 * C) + pad(nB * C * NX) + pad(nB * (C + c) * C) + pad(nB * NX * D) +
           pad(nB * c * NX) + pad(nB * V * D);
}

/// gdp_scan's arguments; the rows go in groups of Tg (the scratch: gdp_chunk_floats(heads, steps, c, Tg) floats, 256-byte
/// aligned), each group's chunks at once.  The handle's stream must be s.  false: a GEMM failed / the shape is not taken.
inline bool gdp_chunked(cublasHandle_t blas, const float* mixed, int Cc, const float* beta_raw, const float* alpha_raw,
                        const float* dt_bias, const float* ssm_a, float decay_min, const float* gate_raw,
                        const float* norm_w, float eps, int heads, int steps, int T, int c, int Tg, float* scratch,
                        float* state, float* y, cudaStream_t s) {
    if (T <= 0) return true;
    if (!gdp_chunk_ok(heads, steps, c) || Tg < c) return false;
    constexpr int D = kGdpD, V = kGdpV, NX = D + V;
    const int C = c * steps;
    const auto pad = [](size_t n) { return (n + 63) & ~(size_t) 63; };
    GdpChunk B;
    {
        const size_t nB = (size_t) ((Tg + c - 1) / c) * heads;
        float* p = scratch;
        B.xq = p; p += pad(nB * (C + c) * D);
        B.coef = p; p += pad(nB * 2 * C);
        B.x = p; p += pad(nB * C * NX);
        B.kq = p; p += pad(nB * (size_t) (C + c) * C);
        B.z = p; p += pad(nB * NX * D);
        B.mx = p; p += pad(nB * c * NX);
        B.sj = p;
    }
    const float one = 1.0f, zero = 0.0f;
    bool ok = true;
    for (int t0 = 0; t0 < T; t0 += Tg) {
        const int tn = std::min(Tg, T - t0), nB = (tn + c - 1) / c * heads;
        gdp_chunk_prep(mixed + (size_t) t0 * Cc, Cc, beta_raw + (size_t) t0 * heads * steps,
                       alpha_raw + (size_t) t0 * heads, dt_bias, ssm_a, decay_min, heads, steps, tn, c, B, s);
        // the Gram rows [K ; Q] K^T
        ok = cublasSgemmStridedBatched(blas, CUBLAS_OP_T, CUBLAS_OP_N, C, C + c, D, &one, B.xq, D, (long long) (C + c) * D,
                                       B.xq, D, (long long) (C + c) * D, &zero, B.kq, C, (long long) (C + c) * C,
                                       nB) == CUBLAS_STATUS_SUCCESS && ok;
        gdp_chunk_solve(heads, steps, tn, c, B, s);
        // Z = [W | Kt]^T Dk = [N ; Kt^T Dk]
        ok = cublasSgemmStridedBatched(blas, CUBLAS_OP_N, CUBLAS_OP_T, D, NX, C, &one, B.xq, D, (long long) (C + c) * D,
                                       B.x, NX, (long long) C * NX, &zero, B.z, D, (long long) NX * D,
                                       nB) == CUBLAS_STATUS_SUCCESS && ok;
        // M [W | Kt]
        ok = cublasSgemmStridedBatched(blas, CUBLAS_OP_N, CUBLAS_OP_N, NX, c, C, &one, B.x, NX, (long long) C * NX,
                                       B.kq + (size_t) C * C, C, (long long) (C + c) * C, &zero, B.mx, NX,
                                       (long long) c * NX, nB) == CUBLAS_STATUS_SUCCESS && ok;
        gdp_chunk_states(heads, steps, tn, c, B, state, s);
        // the reads: Qt S0^T + M W (into M W's columns)
        ok = cublasSgemmStridedBatched(blas, CUBLAS_OP_T, CUBLAS_OP_N, V, c, D, &one, B.sj, D, (long long) V * D,
                                       B.mx + V, NX, (long long) c * NX, &one, B.mx, NX, (long long) c * NX,
                                       nB) == CUBLAS_STATUS_SUCCESS && ok;
        gdp_chunk_out(gate_raw + (size_t) t0 * heads * V, norm_w, eps, heads, tn, c, B, y + (size_t) t0 * heads * V, s);
    }
    return ok && launch_errors() == 0;
}

}  // namespace strata::kernels::nc
