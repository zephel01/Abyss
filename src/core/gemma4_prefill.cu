// src/core/gemma4_prefill.cu - Google Gemma 4 (GGUF arch gemma4): the batched prompt path's half that is its own
// (Glm5Model members; prefill_half in glm_prefill.cu calls them, the route and the experts are the shared code).
// gemma4_fast_path.cu's layer over a chunk's rows (row t = position p0 + t; R's rows 4 n_embd apart, the first n_embd
// the residual, the last n_embd's bytes the router's input):
//   site 0     x = rms(R) * attn_norm (the embedding rows come scaled by sqrt(n_embd))
//   the mixer  q / k / v as FP16 GEMMs, the head prep over rows, the attention on tensor cores (prompt_flash_attn) and
//              attn_output.  A full layer reads and writes its cache.  A window layer's ring holds n_swa rows, fewer
//              than a sub-batch: the rows before it are copied out in position order, its own appended behind them, and
//              the last n_swa go back into the ring as the token path leaves them
//   site 1     R += rms(mixer) * post_attention_norm; the dense GELU GLU of ffn_norm's rows, post_ffw_norm_1 -> d1; the
//              router's input; x = rms(R) * pre_ffw_norm_2 (the experts' input)
//   after the MoE  d2 = rms(routed sum) * post_ffw_norm_2, R = (R + rms(d1 + d2) * post_ffw_norm) * layer_output_scale
// What differs from the token path is the rounding: FP16 activations into the projections (q8_1 there), FP16 queries in
// the attention, the sums' order.  An image's rows stay on the token path (Glm5Model::prefill).
#include "glm_fast_state.hpp"
#include "gemma4_state.hpp"
#include "strata/core/glm_model.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/gemma4_fast.hpp"
#include "strata/kernels/glm_batch.hpp"
#include "strata/kernels/glm_fast.hpp"
#include "strata/kernels/prompt_flash_attn.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string>

namespace strata::core {

namespace gb = strata::kernels::glmb;
namespace gf = strata::kernels::glmf;
namespace gk = strata::kernels::gem4;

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
// a sub-batch's attention: the projections, q after its prep (then the heads' output: q is read before), the turning
// pairs' (cos, sin), a window layer's K / V rows in position order
struct AttnBufs {
    float *q, *k, *v, *qr, *ao;
    uint16_t* ao16;
    float2* cs;
    uint16_t *sk, *sv;
};
AttnBufs carve_attn(Carve& c, size_t T, const Glm5Geometry& g) {
    AttnBufs b{};
    const size_t HDm = (size_t) std::max(g.head_dim, g.gem_hd_swa), HD = (size_t) g.n_head * HDm,
                 KV = (size_t) std::max(g.attn_head_kv * g.head_dim, g.gem_kv_swa * g.gem_hd_swa),
                 win = ((size_t) g.n_swa + T) * (size_t) g.gem_kv_swa * g.gem_hd_swa;
    b.q = c.take<float>(T * HD);
    b.k = c.take<float>(T * KV);
    b.v = c.take<float>(T * KV);
    b.qr = c.take<float>(T * HD);
    b.ao = b.q;   // (the raw q is read by the head prep alone)
    b.ao16 = reinterpret_cast<uint16_t*>(b.qr);   // (the prepared q by the attention alone)
    b.cs = c.take<float2>(T * HDm / 2);
    b.sk = c.take<uint16_t>(win);
    b.sv = c.take<uint16_t>(win);
    return b;
}
struct DenseBufs {
    float *dg, *du;
    uint16_t* dh;
};
DenseBufs carve_ffn(Carve& c, size_t T, const Glm5Geometry& g) {
    DenseBufs b{};
    b.dg = c.take<float>(T * (size_t) g.n_ff_dense);
    b.du = c.take<float>(T * (size_t) g.n_ff_dense);
    b.dh = c.take<uint16_t>(T * (size_t) g.n_ff_dense);
    return b;
}
bool f16_ok(const WSlot& w) {
    return w.q != nullptr &&
           (w.type == gf::kTypeBF16 || w.type == gf::kTypeF32 || strata::kernels::dequant_bf16_supported(w.type));
}
// Y[t][N] = X16[t][Kd] . deq(W)[N][Kd]^T (tensor cores, F32 sums), the weight decoded to FP16 in slices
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
// the router's input rows: FP16 in the last slot of R's row (n_embd floats: twice the room they take)
uint16_t* router_x16(float* R, int E) { return reinterpret_cast<uint16_t*>(R + (size_t) 3 * E); }
}  // namespace

size_t gem4_prompt_bytes(const Glm5Geometry& g, size_t T) {
    Carve a, b;
    carve_attn(a, T, g);
    carve_ffn(b, T, g);
    return std::max(a.off, b.off);
}

bool Glm5Model::gem4_prompt_ok(std::string& why) {
    const FastState* F = fast_;
    if (F->gem4 == nullptr || F->gem4->att == nullptr) {
        why = "the token path's scratch is not allocated";
        return false;
    }
    const auto ck = [&](const WSlot& w, const char* nm, int il) {
        if (!f16_ok(w)) why += "blk." + std::to_string(il) + "." + nm + " (type " + std::to_string(w.type) + ") ";
    };
    for (int il = l0_; il < l1_; ++il) {
        const auto& Ly = F->L[(size_t) il];
        ck(Ly.aq, "attn_q", il);
        ck(Ly.ak, "attn_k", il);
        if (!F->gem4->l[(size_t) il].v_is_k) ck(Ly.av, "attn_v", il);
        ck(Ly.out, "attn_output", il);
        ck(Ly.ffn_gate, "ffn_gate", il);
        ck(Ly.ffn_up, "ffn_up", il);
        ck(Ly.ffn_down, "ffn_down", il);
        WSlot r;
        r.q = decltype(r.q)(Ly.router);
        r.type = Ly.router_type;
        ck(r, "ffn_gate_inp", il);
    }
    return why.empty();
}

bool Glm5Model::gem4_prompt_mixer(int il, int64_t p0, int tn, const uint16_t* x16, float* mixer, bool skip_output,
                                  const Hy4PromptIo& io, std::string& err) {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    const cudaStream_t s = F->cs;
    const auto& Ly = F->L[(size_t) il];
    Gem4& G = *F->gem4;
    const auto& L = G.l[(size_t) il];
    const bool swa = Ly.lag_swa;
    const int E = g.n_embd, H = g.n_head, D = L.hd, KV = L.kv, HD = H * D, KD = KV * D;
    const auto mark = [&](const char* nm) {
        if (io.mark != nullptr) io.mark(io.mark_ctx, nm, (void*) s);
    };
    if (gem4_prompt_bytes(g, (size_t) tn) > io.uni_bytes) {
        err = "gemma4: the prompt's sub-batch does not fit its scratch";
        return false;
    }
    Hgemm hgemm{(cublasHandle_t) io.blas, io.w16, io.w16_elems, s};
    Carve c{io.uni};
    AttnBufs B = carve_attn(c, (size_t) tn, g);
    hgemm(Ly.aq, HD, E, x16, E, B.q, HD, tn);
    hgemm(Ly.ak, KD, E, x16, E, B.k, KD, tn);
    if (!L.v_is_k) hgemm(Ly.av, KD, E, x16, E, B.v, KD, tn);
    mark("gem4_proj");
    // the rows' cache: a full layer's own, a window layer's scratch with row 0 = position a
    const int64_t ring = Ly.lag_ring, a = swa ? std::max<int64_t>(0, p0 - (g.n_swa - 1)) : 0;
    uint16_t *kb = swa ? B.sk : Ly.kc, *vb = swa ? B.sv : Ly.vc;
    const auto copy = [&](uint16_t* dst, const uint16_t* src, int64_t rows) {
        cudaMemcpyAsync(dst, src, (size_t) rows * KD * 2, cudaMemcpyDeviceToDevice, s);
    };
    if (swa)
        for (int64_t j = a; j < p0;) {
            const int64_t r = j % ring, n = std::min(p0 - j, ring - r);
            copy(kb + (size_t) (j - a) * KD, Ly.kc + (size_t) r * KD, n);
            copy(vb + (size_t) (j - a) * KD, Ly.vc + (size_t) r * KD, n);
            j += n;
        }
    gk::rope_cols(p0, tn, swa ? G.freq_swa : G.freq, D / 2, B.cs, s);
    gk::head_prep_cols(B.q, B.k, L.v_is_k ? B.k : B.v, Ly.q_norm, Ly.k_norm, g.norm_eps, H, KV, D, B.cs, B.qr, kb, vb,
                       p0 - a, INT64_MAX, tn, s);
    if (swa)
        for (int64_t j = std::max(p0, p0 + tn - ring); j < p0 + tn;) {
            const int64_t r = j % ring, n = std::min(p0 + tn - j, ring - r);
            copy(Ly.kc + (size_t) r * KD, kb + (size_t) (j - a) * KD, n);
            copy(Ly.vc + (size_t) r * KD, vb + (size_t) (j - a) * KD, n);
            j += n;
        }
    mark("gem4_prep");
    if (!skip_output) {
        const int win = swa ? g.n_swa : 0;
        if (!strata::kernels::fpa::attn(B.qr, kb, vb, 0, H, KV, D, p0 - a, tn, win, 1.0f, B.ao, s, 0) &&
            !strata::kernels::fpa::attn_amd(B.qr, kb, vb, 0, H, KV, D, p0 - a, tn, win, 1.0f, B.ao, s, 0))
            // (a device under sm_80, STRATA_AMD_PATTN=0: the token path's kernels a row at a time)
            for (int t = 0; t < tn; ++t) {
                const int64_t p = p0 - a + t, lo = swa ? std::max<int64_t>(0, p - win + 1) : 0;
                gk::attend(B.qr + (size_t) t * HD, kb + (size_t) lo * KD, vb + (size_t) lo * KD, p - lo + 1, H, KV, D, 1.0f,
                           G.att, B.ao + (size_t) t * HD, s);
            }
        mark(swa ? "gem4_attn_window" : "gem4_attn_full");
        gb::f32_to_f16(B.ao, B.ao16, (int64_t) tn * HD, s);
        hgemm(Ly.out, E, HD, B.ao16, HD, mixer, E, tn);
        mark("gem4_attn_out");
    }
    if (!hgemm.ok || gk::launch_errors() != 0) {
        err = "gemma4: a prompt GEMM or kernel failed (layer " + std::to_string(il) + ")";
        return false;
    }
    return true;
}

bool Glm5Model::gem4_prompt_read(int il, int site, int T, int sub, float* R, float* mixer, float* x, uint16_t* x16,
                                 const Hy4PromptIo& io, std::string& err) {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    const cudaStream_t s = F->cs;
    const auto& Ly = F->L[(size_t) il];
    const auto& L = F->gem4->l[(size_t) il];
    const int E = g.n_embd, FF = g.n_ff_dense;
    if (site == 0) {
        gk::norm_rows(R, 4 * E, Ly.attn_norm, 1.0f, g.norm_eps, E, T, x, s);
        gb::f32_to_f16(x, x16, (int64_t) T * E, s);
        return true;
    }
    gk::add_norm_rows(R, 4 * E, mixer, nullptr, Ly.post_norm, g.norm_eps, E, T, nullptr, s);
    gk::norm_rows(R, 4 * E, Ly.ffn_norm, 1.0f, g.norm_eps, E, T, x, s);
    gb::f32_to_f16(x, x16, (int64_t) T * E, s);
    // the dense FFN, its rows in place of the mixer's
    sub = std::max(1, std::min(sub, T));
    if (gem4_prompt_bytes(g, (size_t) sub) > io.uni_bytes) {
        err = "gemma4: the prompt's sub-batch does not fit its scratch";
        return false;
    }
    Hgemm hgemm{(cublasHandle_t) io.blas, io.w16, io.w16_elems, s};
    Carve c{io.uni};
    DenseBufs B = carve_ffn(c, (size_t) sub, g);
    for (int t0 = 0; t0 < T; t0 += sub) {
        const int tn = std::min(sub, T - t0);
        hgemm(Ly.ffn_gate, FF, E, x16 + (size_t) t0 * E, E, B.dg, FF, tn);
        hgemm(Ly.ffn_up, FF, E, x16 + (size_t) t0 * E, E, B.du, FF, tn);
        gb::swiglu_f16(B.dg, B.du, B.dh, (int64_t) tn * FF, Glm5Geometry::kGeluLimit, s);
        hgemm(Ly.ffn_down, E, FF, B.dh, FF, mixer + (size_t) t0 * E, E, tn);
    }
    gk::norm_rows(mixer, E, L.post1, 1.0f, g.norm_eps, E, T, mixer, s);
    // the router's input, then the experts'
    gk::norm_rows(R, 4 * E, L.rsc, 1.0f / std::sqrt((float) E), g.norm_eps, E, T, x, s);
    gk::rows_f16(x, E, T, router_x16(R, E), 8 * E, s);
    gk::norm_rows(R, 4 * E, L.pre2, 1.0f, g.norm_eps, E, T, x, s);
    gb::f32_to_f16(x, x16, (int64_t) T * E, s);
    if (!hgemm.ok || gk::launch_errors() != 0) {
        err = "gemma4: a prompt GEMM or kernel failed (layer " + std::to_string(il) + "'s dense FFN)";
        return false;
    }
    return true;
}

bool Glm5Model::gem4_prompt_router(int il, int T, float* R, float* logits, const Hy4PromptIo& io, std::string& err) {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    const auto& Ly = F->L[(size_t) il];
    Hgemm hgemm{(cublasHandle_t) io.blas, io.w16, io.w16_elems, F->cs};
    WSlot r;
    r.q = decltype(r.q)(Ly.router);
    r.type = Ly.router_type;
    hgemm(r, g.n_expert, g.n_embd, router_x16(R, g.n_embd), 8 * g.n_embd, logits, g.n_expert, T);
    if (!hgemm.ok) err = "gemma4: the prompt's router GEMM failed (layer " + std::to_string(il) + ")";
    return hgemm.ok;
}

bool Glm5Model::gem4_prompt_ffn_out(int il, int T, float* R, const float* d1, float* ffn, std::string& err) {
    const Glm5Geometry& g = g_;
    const cudaStream_t s = fast_->cs;
    const auto& L = fast_->gem4->l[(size_t) il];
    const int E = g.n_embd;
    gk::norm_rows(ffn, E, L.post2, 1.0f, g.norm_eps, E, T, ffn, s);
    gk::add_norm_rows(R, 4 * E, d1, ffn, L.postf, g.norm_eps, E, T, L.lsc, s);
    if (gk::launch_errors() != 0) {
        err = "gemma4: a prompt kernel failed (layer " + std::to_string(il) + "'s output)";
        return false;
    }
    return true;
}

}  // namespace strata::core
