// src/core/ds32_prefill.cu - XingChen-AGI Xing4.1-Preview (GGUF arch deepseek32): the batched prompt path's MLA layer
// (a Glm5Model member; prefill_half in glm_prefill.cu calls it, the norms - plain RMS on a plain residual - and the FFNs
// - the dense ones, the MoE - are the shared qwen35moe prompt code).  ds32_fast_path.cu's layer over a sub-batch's rows
// (row t = position p0 + t):
//   projections  q_a / kv_a / the indexer's key (and head weights) as FP16 GEMMs; the two latent norms (plain RMS at
//                ds32_lat_eps), q_b (and the indexer's query)
//   cache        every row's cache row (FP16 [512 latent | 64 roped key], interleaved rope) and indexer key (LayerNorm
//                + bias, half-split rope) written first - the token path's rows
//   DSA          a row at a position past the indexer's k: its query heads roped, the scores of every position up to
//                its own on tensor cores, the top k (giga_fast's prompt kernels: the same indexer arithmetic); rows up
//                to k attend every position
//   attention    q_abs = k_b . q_nope per head (one batched product), the causal attention on tensor cores (giga_fast's
//                mla_prompt_attn, the chosen rows past k), o = v_b . ctx per head (ungated), attn_output
// What differs from the token path is the rounding: FP16 activations into the projections (q8_1 there), FP16 queries in
// the attention and the indexer's scores, the sums' order.  The state left behind is the token path's: the cache rows
// and the indexer keys of every position.
#include "glm_fast_state.hpp"
#include "strata/core/glm_model.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/ds32_fast.hpp"
#include "strata/kernels/giga_fast.hpp"
#include "strata/kernels/glm_batch.hpp"
#include "strata/kernels/glm_fast.hpp"
#include "strata/kernels/raon_fast.hpp"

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
namespace gk = strata::kernels::giga;
namespace dk = strata::kernels::ds32;
namespace rk = strata::kernels::raon;

namespace {
// the indexer's score rows (rows x positions floats): 64 MB, or one row of the longest context
constexpr size_t kScoreFloats = (size_t) 16 << 20;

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
// an MLA layer over T rows: the q latent (and FP16), the kv rows, the normed latent, q, q_abs (then the heads: o), the
// contexts, the heads' FP16; the indexer's raw keys, head weights, queries, chosen positions
struct Bufs {
    float *qa, *kv, *lat, *q, *qabs, *ctx, *o, *kraw, *iw, *iq;
    uint16_t *qa16, *o16;
    int* sel;
};
Bufs carve(Carve& c, size_t T, const Glm5Geometry& g, int top_k) {
    Bufs b{};
    const size_t H = (size_t) g.n_head, QL = (size_t) g.q_lora;
    b.qa = c.take<float>(T * QL);
    b.qa16 = c.take<uint16_t>(T * QL);
    b.kv = c.take<float>(T * gk::kRow);
    b.lat = c.take<float>(T * gk::kLat);
    b.q = c.take<float>(T * H * gk::kQHead);
    b.qabs = c.take<float>(T * H * gk::kLat);
    b.o = b.qabs;   // (q_abs is read by the attention alone; the v_b product writes the heads there)
    b.ctx = c.take<float>(T * H * gk::kLat);
    b.o16 = c.take<uint16_t>(T * H * dk::kV);
    b.kraw = c.take<float>(T * dk::kIdxKey);
    b.iw = c.take<float>(T * (size_t) g.idx_heads);
    b.iq = c.take<float>(T * (size_t) g.idx_heads * dk::kIdxKey);
    b.sel = c.take<int>(T * (size_t) std::max(top_k, 1));
    return b;
}
float yarn_mscale(const Glm5Geometry& g) {
    return g.yarn_factor > 1.0f ? g.yarn_log_mul * std::log(g.yarn_factor) + 1.0f : 1.0f;
}
bool f16_ok(const WSlot& w) {
    return w.q != nullptr &&
           (w.type == gf::kTypeBF16 || w.type == gf::kTypeF32 || strata::kernels::dequant_bf16_supported(w.type));
}
int env_top_k(const Glm5Geometry& g) {
    const char* e = getenv("STRATA_DS32_TOPK");
    return e != nullptr && std::atoi(e) > 0 ? std::atoi(e) : g.idx_top_k;
}
}  // namespace

size_t ds32_prompt_bytes(const Glm5Geometry& g, size_t T) {
    Carve c;
    carve(c, T, g, env_top_k(g));
    return c.off;
}

bool Glm5Model::ds32_prompt_ok(std::string& why) {
    const FastState* F = fast_;
    const Glm5Geometry& g = g_;
    if (!gk::prompt_attn_ok() || g.n_head < 32 || g.idx_heads != 64) {
        why = "the tensor-core attention / indexer scores do not run here";
        return false;
    }
    if (ds32_buf_ == nullptr) {
        why = "the token path's scratch is not allocated";
        return false;
    }
    const auto ck = [&](const WSlot& w, const char* nm, int il) {
        if (!f16_ok(w)) why += "blk." + std::to_string(il) + "." + nm + " (type " + std::to_string(w.type) + ") ";
    };
    for (int il = l0_; il < l1_; ++il) {
        const auto& Ly = F->L[(size_t) il];
        ck(Ly.rn_qa, "attn_q_a", il);
        ck(Ly.rn_qb, "attn_q_b", il);
        ck(Ly.lg_kva, "attn_kv_a_mqa", il);
        ck(Ly.out, "attn_output", il);
        ck(Ly.gi_iqb, "indexer.attn_q_b", il);
        ck(Ly.gi_ik, "indexer.attn_k", il);
        ck(Ly.gi_iproj, "indexer.proj", il);
    }
    return why.empty();
}

bool Glm5Model::ds32_prompt_mixer(int il, int64_t p0, int tn, const uint16_t* x16, float* mixer, bool skip_output,
                                  const Hy4PromptIo& io, std::string& err) {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    const cudaStream_t s = F->cs;
    const auto& Ly = F->L[(size_t) il];
    const int E = g.n_embd;
    const cublasHandle_t blas = (cublasHandle_t) io.blas;
    const float one = 1.0f, zero = 0.0f;
    bool blas_ok = true;
    // Y[t][N] = X16[t][Kd] . deq(W)[N][Kd]^T (tensor cores, F32 sums), the weight decoded to FP16 in slices
    const auto hgemm = [&](const WSlot& w, int N, int Kd, const uint16_t* X16, int ldx, float* Y, int ldy, int Tn) {
        const int rows = (int) std::max<int64_t>(1, std::min<int64_t>(N, io.w16_elems / Kd));
        for (int r0 = 0; r0 < N; r0 += rows) {
            const int n = std::min(rows, N - r0);
            if (w.type == gf::kTypeBF16)
                gb::bf16_to_f16((const uint16_t*) w.q + (size_t) r0 * Kd, io.w16, (int64_t) n * Kd, s);
            else if (w.type == gf::kTypeF32)
                gb::f32_to_f16((const float*) w.q + (size_t) r0 * Kd, io.w16, (int64_t) n * Kd, s);
            else
                strata::kernels::dequant_f16(w.type, w.q, r0, n, Kd, io.w16, s);
            blas_ok = cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, Tn, Kd, &one, io.w16, CUDA_R_16F, Kd, X16, CUDA_R_16F,
                                   ldx, &zero, Y + r0, CUDA_R_32F, ldy, CUBLAS_COMPUTE_32F,
                                   CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS && blas_ok;
        }
    };
    const auto mark = [&](const char* nm) {
        if (io.mark != nullptr) io.mark(io.mark_ctx, nm, (void*) s);
    };
    if (ds32_prompt_bytes(g, (size_t) tn) > io.uni_bytes) {
        err = "deepseek32: the prompt's sub-batch does not fit its scratch";
        return false;
    }
    static const bool dense = getenv("STRATA_DS32_DENSE") != nullptr;
    const int H = g.n_head, QL = g.q_lora, QD = H * gk::kQHead, HV = H * dk::kV, IH = g.idx_heads, K = ds32_top_k_;
    const int IQ = IH * dk::kIdxKey;
    Carve c{io.uni};
    Bufs B = carve(c, (size_t) tn, g, K);
    uint16_t* keys = ds32_keys(il);
    const double* freq = ds32_freq();
    // rows [r_sel, tn) sit past K positions: the indexer picks what they attend (the token path's p + 1 > K)
    const int r_sel = dense ? tn : (int) std::clamp<int64_t>((int64_t) K - p0, 0, (int64_t) tn), n_sel = tn - r_sel;
    hgemm(Ly.rn_qa, QL, E, x16, E, B.qa, QL, tn);
    hgemm(Ly.lg_kva, gk::kRow, E, x16, E, B.kv, gk::kRow, tn);
    hgemm(Ly.gi_ik, dk::kIdxKey, E, x16, E, B.kraw, dk::kIdxKey, tn);
    if (n_sel > 0) hgemm(Ly.gi_iproj, IH, E, x16 + (size_t) r_sel * E, E, B.iw, IH, n_sel);
    // the q latent: plain RMS, then q_b (and the indexer's query)
    rk::rms_rows_any(B.qa, Ly.rn_qan, g.ds32_lat_eps, tn, QL, B.qa, B.qa16, s);
    hgemm(Ly.rn_qb, QD, QL, B.qa16, QL, B.q, QD, tn);
    if (n_sel > 0) hgemm(Ly.gi_iqb, IQ, QL, B.qa16 + (size_t) r_sel * QL, QL, B.iq, IQ, n_sel);
    // the kv latent: plain RMS over the rows' first 512; the cache rows and q's rope; the indexer's keys
    dk::lat_rows(B.kv, gk::kRow, Ly.lg_kvn, g.ds32_lat_eps, tn, B.lat, s);
    gk::mla_prep_rows(B.q, QD, H, B.lat, B.kv, freq, p0, tn, Ly.kc + (size_t) p0 * gk::kRow, s);
    dk::idx_keys_rows(B.kraw, Ly.gi_ikn, Ly.gi_iknb, g.ds32_idx_eps, freq, p0, tn, keys + (size_t) p0 * dk::kIdxKey, s);
    mark("ds32_mla_proj");
    if (n_sel > 0) {
        if (ds32_psc_ == nullptr) {
            const size_t want = std::max<size_t>((size_t) std::max<int64_t>(max_ctx_, 1), kScoreFloats);
            void* d = nullptr;
            if (cudaMalloc(&d, want * sizeof(float)) != cudaSuccess) {
                cudaGetLastError();
                err = "deepseek32: the prompt's indexer scores (" + std::to_string(want * 4 >> 20) + " MB) did not allocate";
                return false;
            }
            ds32_owned_.push_back(d);
            ds32_psc_ = (float*) d;
            ds32_psc_floats_ = want;
        }
        gk::idx_q_rope_rows(B.iq, IH, freq, p0 + r_sel, n_sel, s);
        const int64_t ld = p0 + tn;   // (the last row's positions)
        const int grp = (int) std::max<int64_t>(1, std::min<int64_t>(n_sel, (int64_t) ds32_psc_floats_ / ld));
        for (int a = 0; a < n_sel; a += grp) {
            const int gn = std::min(grp, n_sel - a);
            const int64_t pa = p0 + r_sel + a;
            gk::idx_score_rows(B.iq + (size_t) a * IQ, B.iw + (size_t) a * IH, keys, pa, gn, ds32_psc_, ld, s);
            gk::idx_topk_rows(ds32_psc_, ld, pa, gn, K, B.sel + (size_t) a * K, s);
        }
        mark("ds32_dsa");
    }
    // q_abs = k_b . q_nope per head (one batched product), the attention, o = v_b . ctx per head
    blas_ok = cublasSgemmStridedBatched(blas, CUBLAS_OP_T, CUBLAS_OP_N, gk::kLat, tn, gk::kNope, &one, Ly.lg_kb,
                                        gk::kNope, (long long) gk::kLat * gk::kNope, B.q, QD, gk::kQHead, &zero,
                                        B.qabs, H * gk::kLat, gk::kLat, H) == CUBLAS_STATUS_SUCCESS && blas_ok;
    const float ms = yarn_mscale(g);
    gk::mla_prompt_attn(B.qabs, B.ctx, B.q, QD, Ly.kc, p0, tn, H, ms * ms / std::sqrt((float) gk::kQHead),
                        n_sel > 0 ? B.sel : nullptr, K, r_sel, s);
    blas_ok = cublasSgemmStridedBatched(blas, CUBLAS_OP_T, CUBLAS_OP_N, dk::kV, tn, gk::kLat, &one, Ly.lg_vb, gk::kLat,
                                        (long long) dk::kV * gk::kLat, B.ctx, H * gk::kLat, gk::kLat, &zero, B.o, HV,
                                        dk::kV, H) == CUBLAS_STATUS_SUCCESS && blas_ok;
    mark("ds32_mla_attend");
    if (!skip_output) {
        gb::f32_to_f16(B.o, B.o16, (int64_t) tn * HV, s);
        hgemm(Ly.out, E, HV, B.o16, HV, mixer, E, tn);
        mark("ds32_mla_out");
    }
    if (!blas_ok) {
        err = "deepseek32: a prompt GEMM failed";
        return false;
    }
    if (gk::launch_errors() != 0 || rk::launch_errors() != 0 || dk::launch_errors() != 0) {
        err = "deepseek32: a prompt kernel launch failed";
        return false;
    }
    return true;
}

}  // namespace strata::core
