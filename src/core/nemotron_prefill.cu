// src/core/nemotron_prefill.cu - NVIDIA Nemotron-H MoE (GGUF arch nemotron_h_moe): the batched prompt path's half that
// is its own (Glm5Model members; prefill_half in glm_prefill.cu calls them - the residual's read is qwen35's
// add_rms_rows on R's first stream, the router and the routed experts the shared prompt code).
// nemotron_fast_path.cu's layers over a sub-batch's rows (row t = position p0 + t), a layer's output rows in ffn:
//   Mamba-2    ssm_in as an FP16 GEMM; the conv + SiLU and the scan over the rows in order (nemotron_fast's rows
//              kernels: the conv rows and the scan state carried across the sub-batches, the state in registers
//              between the rows); the group norm; ssm_out
//   attention  q / k / v as GEMMs; every row's K / V cache row first, then the causal attention on tensor cores
//              (prompt_flash_attn: head_dim 128, no RoPE) in slices of kLagSlice rows; attn_output
//   MoE        before the experts: the shared expert (ReLU^2) into its own rows, which start the routed sum
// What differs from the token path is the rounding: FP16 activations into the projections (q8_1 there), FP16 queries
// and probabilities in the tensor-core attention, the sums' order.  The state left behind is the token path's.
#include "glm_fast_state.hpp"
#include "strata/core/glm_model.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/glm_batch.hpp"
#include "strata/kernels/glm_fast.hpp"
#include "strata/kernels/laguna_fast.hpp"
#include "strata/kernels/nemotron_fast.hpp"
#include "strata/kernels/prompt_flash_attn.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace strata::core {

namespace gb = strata::kernels::glmb;
namespace gf = strata::kernels::glmf;
namespace hk = strata::kernels::nh;

namespace {
struct Carve {
    uint8_t* base = nullptr;
    size_t off = 0;
    template <class Tp>
    Tp* take(size_t n) {
        Tp* p = base ? (Tp*) (base + off) : nullptr;
        off += (n * sizeof(Tp) + 255u) & ~(size_t) 255u;
        return p;
    }
};
// a Mamba-2 layer over T rows: ssm_in's rows (z | xBC | dt), the conv's, y (and its FP16)
struct MambaBufs {
    float *zx, *cv, *y;
    uint16_t* y16;
};
MambaBufs carve_mamba(Carve& c, size_t T, const Glm5Geometry& g) {
    MambaBufs b{};
    b.zx = c.take<float>(T * (size_t) g.nh_in_proj());
    b.cv = c.take<float>(T * (size_t) g.nh_conv_ch());
    b.y = c.take<float>(T * (size_t) g.nh_inner);
    b.y16 = c.take<uint16_t>(T * (size_t) g.nh_inner);
    return b;
}
// an attention layer over T rows: q, k, v, the heads' outputs (and their FP16)
struct AttnBufs {
    float *q, *k, *v, *ao;
    uint16_t* ao16;
};
AttnBufs carve_attn(Carve& c, size_t T, const Glm5Geometry& g) {
    AttnBufs b{};
    const size_t HD = (size_t) g.n_head * g.head_dim, KV = (size_t) g.attn_head_kv * g.head_dim;
    b.q = c.take<float>(T * HD);
    b.k = c.take<float>(T * KV);
    b.v = c.take<float>(T * KV);
    b.ao = c.take<float>(T * HD);
    b.ao16 = c.take<uint16_t>(T * HD);
    return b;
}
// the shared expert over T rows: its hidden (and FP16)
struct ShBufs {
    float* h;
    uint16_t* h16;
};
ShBufs carve_sh(Carve& c, size_t T, const Glm5Geometry& g) {
    ShBufs b{};
    b.h = c.take<float>(T * (size_t) g.n_ff_shexp);
    b.h16 = c.take<uint16_t>(T * (size_t) g.n_ff_shexp);
    return b;
}
bool f16_ok(const WSlot& w) {
    return w.q != nullptr &&
           (w.type == gf::kTypeBF16 || w.type == gf::kTypeF32 || strata::kernels::dequant_bf16_supported(w.type));
}
// Y[t][N] (row stride ldy) = X16[t][Kd] . deq(W)[N][Kd]^T (tensor cores, F32 sums), the weight decoded to FP16 in
// slices (nemochonk_prefill.cu's)
struct Hgemm {
    cublasHandle_t blas;
    uint16_t* w16;
    int64_t w16_elems;
    cudaStream_t s;
    bool ok = true;
    void operator()(const WSlot& w, int N, int Kd, const uint16_t* X16, int ldx, float* Y, int ldy, int Tn) {
        const float one = 1.0f, zero = 0.0f;
        const int rows = (int) std::max<int64_t>(1, std::min<int64_t>(N, w16_elems / Kd));
        for (int r0 = 0; r0 < N; r0 += rows) {
            const int n = std::min(rows, N - r0);
            if (w.type == gf::kTypeBF16)
                gb::bf16_to_f16((const uint16_t*) w.q + (size_t) r0 * Kd, w16, (int64_t) n * Kd, s);
            else if (w.type == gf::kTypeF32)
                gb::f32_to_f16((const float*) w.q + (size_t) r0 * Kd, w16, (int64_t) n * Kd, s);
            else
                strata::kernels::dequant_f16(w.type, w.q, r0, n, Kd, w16, s);
            ok = cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, Tn, Kd, &one, w16, CUDA_R_16F, Kd, X16, CUDA_R_16F, ldx,
                              &zero, Y + r0, CUDA_R_32F, ldy, CUBLAS_COMPUTE_32F,
                              CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS && ok;
        }
    }
};
}  // namespace

size_t nh_prompt_bytes(const Glm5Geometry& g, size_t T) {
    Carve a, b, c;
    carve_mamba(a, T, g);
    carve_attn(b, T, g);
    carve_sh(c, T, g);
    return std::max(a.off, std::max(b.off, c.off));
}

bool Glm5Model::nh_prompt_ok(std::string& why) {
    const FastState* F = fast_;
    const Glm5Geometry& g = g_;
    if (nh_buf_ == nullptr) {
        why = "the token path's scratch is not allocated";
        return false;
    }
    if (g.head_dim != 128) {
        why = "the attention's heads of " + std::to_string(g.head_dim) + " are not covered";
        return false;
    }
    const auto ck = [&](const WSlot& w, const char* nm, int il) {
        if (!f16_ok(w)) why += "blk." + std::to_string(il) + "." + nm + " (type " + std::to_string(w.type) + ") ";
    };
    for (int il = l0_; il < l1_; ++il) {
        const auto& Ly = F->L[(size_t) il];
        if (Ly.nh_kind == 0) {
            ck(Ly.q, "ssm_in", il);
            ck(Ly.out, "ssm_out", il);
        } else if (Ly.nh_kind == 1) {
            ck(Ly.aq, "attn_q", il);
            ck(Ly.ak, "attn_k", il);
            ck(Ly.av, "attn_v", il);
            ck(Ly.out, "attn_output", il);
        } else {
            ck(Ly.nc_sh_up, "ffn_up_shexp", il);
            ck(Ly.nc_sh_down, "ffn_down_shexp", il);
            if (Ly.router_type != gf::kTypeF32 || Ly.router == nullptr)
                why += "blk." + std::to_string(il) + ".ffn_gate_inp (type " + std::to_string(Ly.router_type) + ") ";
        }
    }
    return why.empty();
}

void Glm5Model::prompt_blas_warm(void* blas) {
    // cuBLAS's first FP16 GEMM of a process took 172 ms (its own set-up; a prompt's every later one of ssm_in's size
    // 0.5 ms): paid here, at load, on a product of zeros, so the first prompt does not wait for it.
    // The first FP32 one the same again (Qwen3.8-Flash-Next, RTX 5090: 151 + 157 ms of a 4K prompt's 1.14 s)
    const int n = 256;
    uint16_t* a = nullptr;
    float* c = nullptr;
    if (cudaMalloc((void**) &a, (size_t) 2 * n * n * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**) &c, (size_t) n * n * sizeof(float)) != cudaSuccess) {
        cudaGetLastError();
        if (a != nullptr) cudaFree(a);
        return;
    }
    cudaMemsetAsync(a, 0, (size_t) 2 * n * n * sizeof(float), fast_->cs);
    const float one = 1.0f, zero = 0.0f;
    cublasGemmEx((cublasHandle_t) blas, CUBLAS_OP_T, CUBLAS_OP_N, n, n, n, &one, a, CUDA_R_16F, n, a + (size_t) n * n,
                 CUDA_R_16F, n, &zero, c, CUDA_R_32F, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    const float* f = reinterpret_cast<const float*>(a);
    cublasSgemm((cublasHandle_t) blas, CUBLAS_OP_T, CUBLAS_OP_N, n, n, n, &one, f, n, f + (size_t) n * n, n, &zero, c, n);
    cudaStreamSynchronize(fast_->cs);
    cudaFree(a);
    cudaFree(c);
}

bool Glm5Model::nh_prompt_mixer(int il, int64_t p0, int tn, const uint16_t* x16, float* out, bool skip_output,
                                const Hy4PromptIo& io, std::string& err) {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    const cudaStream_t s = F->cs;
    const auto& Ly = F->L[(size_t) il];
    const int E = g.n_embd;
    Hgemm hgemm{(cublasHandle_t) io.blas, io.w16, io.w16_elems, s};
    const auto mark = [&](const char* nm) {
        if (io.mark != nullptr) io.mark(io.mark_ctx, nm, (void*) s);
    };
    if (nh_prompt_bytes(g, (size_t) tn) > io.uni_bytes) {
        err = "nemotron_h: the prompt's sub-batch does not fit its scratch";
        return false;
    }
    Carve c{io.uni};
    if (Ly.nh_kind == 0) {
        const int DI = g.nh_inner, C = g.nh_conv_ch(), DP = g.nh_in_proj();
        MambaBufs B = carve_mamba(c, (size_t) tn, g);
        hgemm(Ly.q, DP, E, x16, E, B.zx, DP, tn);
        mark("nh_ssm_in");
        // z = zx[0, DI), xBC = zx[DI, DI + C), dt = zx[DI + C, DP) of a row
        hk::conv_silu_rows(B.zx + DI, DP, Ly.gdn_conv, Ly.conv[0], Ly.conv[1], C, g.d_conv, tn, B.cv, s);
        hk::conv_state_rows(B.zx + DI, DP, C, g.d_conv, tn, Ly.gdn_conv, s);
        mark("nh_conv");
        hk::scan_rows(B.cv, C, B.zx, DP, Ly.dt_bias, Ly.ssm_a, Ly.nh_d, DI, g.nh_heads, g.nh_groups, tn, Ly.gdn_state,
                      B.y, s);
        mark("nh_scan");
        if (!skip_output) {
            hk::group_norm_rows(B.y, Ly.ssm_norm, g.norm_eps, DI, g.nh_groups, tn, B.y, s);
            gb::f32_to_f16(B.y, B.y16, (int64_t) tn * DI, s);
            hgemm(Ly.out, E, DI, B.y16, DI, out, E, tn);
            mark("nh_ssm_out");
        }
    } else if (Ly.nh_kind == 1) {
        namespace lk = strata::kernels::lag;
        const int NH = g.n_head, D = g.head_dim, HD = NH * D, KV = g.attn_head_kv * D;
        AttnBufs B = carve_attn(c, (size_t) tn, g);
        hgemm(Ly.aq, HD, E, x16, E, B.q, HD, tn);
        hgemm(Ly.ak, KV, E, x16, E, B.k, KV, tn);
        hgemm(Ly.av, KV, E, x16, E, B.v, KV, tn);
        mark("nh_attn_proj");
        // every row's cache rows (FP16, the token path's kv_store), then the rows' attention up to their own position
        gb::f32_to_f16(B.k, Ly.kc + (size_t) p0 * KV, (int64_t) tn * KV, s);
        gb::f32_to_f16(B.v, Ly.vc + (size_t) p0 * KV, (int64_t) tn * KV, s);
        if (!skip_output) {
            const float scale = 1.0f / std::sqrt((float) D);
            for (int a = 0; a < tn; a += Glm5Geometry::kLagSlice) {
                const int an = std::min(Glm5Geometry::kLagSlice, tn - a);
                if (!strata::kernels::fpa::attn(B.q + (size_t) a * HD, Ly.kc, Ly.vc, max_ctx_, NH, g.attn_head_kv, D,
                                                p0 + a, an, 0, scale, B.ao + (size_t) a * HD, s, 0) &&
                    !strata::kernels::fpa::attn_amd(B.q + (size_t) a * HD, Ly.kc, Ly.vc, max_ctx_, NH, g.attn_head_kv, D,
                                                    p0 + a, an, 0, scale, B.ao + (size_t) a * HD, s, 0))
                    lk::attn(B.q + (size_t) a * HD, Ly.kc, Ly.vc, (int) max_ctx_, NH, g.attn_head_kv, p0 + a, an, 0,
                             scale, nullptr, 1, B.ao + (size_t) a * HD, s, 0);
            }
            mark("nh_attn");
            gb::f32_to_f16(B.ao, B.ao16, (int64_t) tn * HD, s);
            hgemm(Ly.out, E, HD, B.ao16, HD, out, E, tn);
            mark("nh_attn_out");
        }
    } else {
        err = "nemotron_h: a MoE layer has no mixer";
        return false;
    }
    if (!hgemm.ok || hk::launch_errors() != 0) {
        err = "nemotron_h: a prompt GEMM or kernel failed (layer " + std::to_string(il) + ")";
        return false;
    }
    return true;
}

bool Glm5Model::nh_prompt_shared(int il, int T, int sub, float* sh, const Hy4PromptIo& io, std::string& err) {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    const cudaStream_t s = F->cs;
    const auto& Ly = F->L[(size_t) il];
    const int E = g.n_embd, FS = g.n_ff_shexp;
    Hgemm hgemm{(cublasHandle_t) io.blas, io.w16, io.w16_elems, s};
    sub = std::max(1, std::min(sub, T));
    if (nh_prompt_bytes(g, (size_t) sub) > io.uni_bytes) {
        err = "nemotron_h: the prompt's sub-batch does not fit its scratch";
        return false;
    }
    Carve c{io.uni};
    ShBufs B = carve_sh(c, (size_t) sub, g);
    for (int t0 = 0; t0 < T; t0 += sub) {
        const int tn = std::min(sub, T - t0);
        hgemm(Ly.nc_sh_up, FS, E, io.x16 + (size_t) t0 * E, E, B.h, FS, tn);
        gb::swiglu_f16(B.h, B.h, B.h16, (int64_t) tn * FS, Glm5Geometry::kRelu2PlainLimit, s);   // (ReLU^2 of up alone)
        hgemm(Ly.nc_sh_down, E, FS, B.h16, FS, sh + (size_t) t0 * E, E, tn);
    }
    if (!hgemm.ok) {
        err = "nemotron_h: a prompt GEMM failed (the shared expert)";
        return false;
    }
    return true;
}

}  // namespace strata::core
