// src/core/nemochonk_prefill.cu - Mistral NemoChonk-Nano (GGUF arch nemochonk): the batched prompt path's half that is
// its own (Glm5Model members; prefill_half in glm_prefill.cu calls them - the routed experts are the shared prompt
// code at the latent's width, as ERNIE-5.5's).  nemochonk_fast_path.cu's layers over a chunk's rows (row t = position
// p0 + t; R [T][4][n_embd]: the hc (3) streams, the 4th slot a MoE layer's shortcut read):
//   reads / writes  a row a block (the token path's kernels with row strides): x = rms(sum_s w[s] R[s]) * norm and its
//                   FP16 (the projections' input); R'[i] = sum_k M[i][k] R[k] + w[i] u
//   GDP layer       the six projections as FP16 GEMMs; the conv + SiLU qwen35's prompt kernel (the conv rows carried
//                   across the sub-batches); the recurrence a block a head over the sub-batch's rows in order (the
//                   state in registers between the rows; a row's arithmetic is the token kernel's); attn_output
//   MQA layer       q / k / v / the indexer's key as GEMMs; every row's K / V cache row and indexer key first, then
//                   the causal attention on tensor cores (prompt_flash_attn: 16 q heads over the one KV head); a row
//                   past idx_top_k positions: its indexer query (LayerNorm, indexer.attn_q_b), head weights, the
//                   scores of every position up to its own, the top idx_top_k (giga_fast's select) and the attention
//                   over those cache rows (qwen35_fast's rows kernel); attn_output
//   dense FFN       up, ReLU^2 (FP16), down
//   MoE layer       before the experts: the latent rows (ffn_latent_down of the shortcut read) into x, the shared
//                   expert (ReLU^2) into its own rows; after them: the routed sum's RMS norm, ffn_latent_up added onto
//                   the shared expert's rows
// What differs from the token path is the rounding: FP16 activations into the projections (floats / q8_1 there), FP16
// queries and probabilities in the tensor-core attention, the sums' order.  The state left behind is the token path's:
// the GDP state / conv rows, the K / V cache rows, the indexer keys of every position.
#include "glm_fast_state.hpp"
#include "strata/core/glm_model.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/exl3.hpp"
#include "strata/kernels/giga_fast.hpp"
#include "strata/kernels/glm_batch.hpp"
#include "strata/kernels/glm_fast.hpp"
#include "strata/kernels/nemochonk_fast.hpp"
#include "strata/kernels/nemochonk_gdp_tc.hpp"
#include "strata/kernels/qsa_row_attn.hpp"
#include "strata/kernels/nemochonk_gdp_chunk.hpp"
#include "strata/kernels/prompt_flash_attn.hpp"
#include "strata/kernels/qwen35_fast.hpp"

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
namespace nk = strata::kernels::nc;
namespace q35 = strata::kernels::q35;

namespace {
// the indexer's score rows (rows x positions floats): 64 MB, or one row of the longest context
constexpr size_t kScoreFloats = (size_t) 16 << 20;
// the rows of a selected-attention launch (its partial sums: rows x heads x chunks x (head_dim + 2) floats)
constexpr int kSelRows = 128;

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
// a GDP layer over T rows: the projections [q | k x steps | v x steps], the conv's rows, beta / alpha / the gate's
// logits, the recurrence's normed output (and its FP16)
struct GdpBufs {
    float *proj, *conv, *beta, *alpha, *gate, *y, *chunk;
    uint16_t* y16;
};
// STRATA_NC_GDP_CHUNK=<c> (default 32; 4-64, a multiple of 4): the GDP recurrence of a prompt's rows in chunks of c tokens, each chunk in
// closed form (batched FP32 GEMMs; the chunks' states in order) - nemochonk_gdp_chunk.hpp.  0: the scan, a row at a time
// in one block a head (the token kernel's arithmetic; what the chunks are checked against).
// STRATA_NC_GDP_GROUP=<rows> (default 1024): the rows whose chunks are computed at once (the scratch's size).
int gdp_chunk_env() {
    static const int c = [] {
        const char* v = getenv("STRATA_NC_GDP_CHUNK");
        return v != nullptr && v[0] ? std::clamp(std::atoi(v), 0, nk::kGdpChunkMax) / 4 * 4 : 32;
    }();
    return c;
}
int gdp_group_env() {
    static const int n = [] {
        const char* v = getenv("STRATA_NC_GDP_GROUP");
        return v != nullptr && v[0] ? std::clamp(std::atoi(v), 64, 8192) : 1024;
    }();
    return n;
}
// (a sub-batch under 2 chunks: the scan)
bool gdp_chunk_rows(const Glm5Geometry& g, size_t T) {
    const int c = gdp_chunk_env();
    return c > 0 && T >= (size_t) 2 * c && nk::gdp_chunk_ok(g.nc_gdp_heads, g.nc_gdp_steps, c) &&
           g.ssm_state == nk::kGdpD && g.nc_gdp_v == nk::kGdpV;
}
GdpBufs carve_gdp(Carve& c, size_t T, const Glm5Geometry& g) {
    GdpBufs b{};
    const size_t C = (size_t) g.nc_conv_ch(), H = (size_t) g.nc_gdp_heads, DI = H * (size_t) g.nc_gdp_v;
    b.proj = c.take<float>(T * C);
    b.conv = c.take<float>(T * C);
    b.beta = c.take<float>(T * H * (size_t) g.nc_gdp_steps);
    b.alpha = c.take<float>(T * H);
    b.gate = c.take<float>(T * DI);
    b.y = c.take<float>(T * DI);
    b.y16 = c.take<uint16_t>(T * DI);
    b.chunk = gdp_chunk_rows(g, T) ? c.take<float>(nk::gdp_chunk_floats(g.nc_gdp_heads, g.nc_gdp_steps, gdp_chunk_env(),
                                                                         (int) std::min<size_t>(T, (size_t) gdp_group_env())))
                                   : nullptr;
    return b;
}
// an MQA layer over T rows: q, k, v, the heads' outputs (and FP16); the indexer's raw keys, head weights, queries,
// the query input's FP16, the chosen positions, the selected attention's step records' partial sums
struct MqaBufs {
    float *q, *k, *v, *ao, *kraw, *iw, *iq, *part;
    uint16_t *ao16, *qn16, *iq16;
    int* sel;
};
MqaBufs carve_mqa(Carve& c, size_t T, const Glm5Geometry& g) {
    MqaBufs b{};
    const size_t HD = (size_t) g.n_head * g.head_dim, KV = (size_t) g.attn_head_kv * g.head_dim;
    const size_t IK = (size_t) g.idx_key, IH = (size_t) g.idx_heads, K = (size_t) g.idx_top_k;
    b.q = c.take<float>(T * HD);
    b.k = c.take<float>(T * KV);
    b.v = c.take<float>(T * KV);
    b.ao = c.take<float>(T * HD);
    b.ao16 = c.take<uint16_t>(T * HD);
    b.kraw = c.take<float>(T * IK);
    b.iw = c.take<float>(T * IH);
    b.iq = c.take<float>(T * IH * IK);
    b.qn16 = c.take<uint16_t>(T * (size_t) g.n_embd);
    b.iq16 = c.take<uint16_t>(T * IH * IK);
    b.sel = c.take<int>(T * K);
    b.part = c.take<float>(q35::attn_rows_part_floats((int) std::min<size_t>(T, kSelRows), g.n_head, g.head_dim, (int) K));
    return b;
}
// a dense FFN over T rows: up's output, the ReLU^2 as FP16
struct DenseBufs {
    float* up;
    uint16_t* h16;
};
DenseBufs carve_dense(Carve& c, size_t T, const Glm5Geometry& g) {
    DenseBufs b{};
    b.up = c.take<float>(T * (size_t) g.n_ff_dense);
    b.h16 = c.take<uint16_t>(T * (size_t) g.n_ff_dense);
    return b;
}
// a MoE layer's rows around the experts, T rows: the shortcut read's FP16, the shared expert's hidden (and FP16)
struct MoeBufs {
    uint16_t *sc16, *h16;
    float* h;
};
MoeBufs carve_moe(Carve& c, size_t T, const Glm5Geometry& g) {
    MoeBufs b{};
    b.sc16 = c.take<uint16_t>(T * (size_t) g.n_embd);
    b.h = c.take<float>(T * (size_t) g.n_ff_shexp);
    b.h16 = c.take<uint16_t>(T * (size_t) g.n_ff_shexp);
    return b;
}
bool f16_ok(const WSlot& w) {
    return w.q != nullptr &&
           (w.type == gf::kTypeBF16 || w.type == gf::kTypeF32 || strata::kernels::dequant_bf16_supported(w.type));
}
}  // namespace

size_t nc_prompt_bytes(const Glm5Geometry& g, size_t T) {
    Carve a, b, c, d;
    carve_gdp(a, T, g);
    carve_mqa(b, T, g);
    carve_dense(c, T, g);
    carve_moe(d, T, g);
    return std::max(std::max(a.off, b.off), std::max(c.off, d.off));
}

bool Glm5Model::nc_prompt_ok(std::string& why) {
    const FastState* F = fast_;
    const Glm5Geometry& g = g_;
    if (nc_buf_ == nullptr || nc_head_read_ == nullptr) {
        why = "the token path's scratch is not allocated";
        return false;
    }
    if (g.head_dim != 256 || g.attn_head_kv != 1 || g.hc > 3) {
        why = "the attention's shape (" + std::to_string(g.n_head) + " heads of " + std::to_string(g.head_dim) + ", " +
              std::to_string(g.hc) + " streams) is not covered";
        return false;
    }
    const auto ck = [&](const WSlot& w, const char* nm, int il) {
        if (!f16_ok(w)) why += "blk." + std::to_string(il) + "." + nm + " (type " + std::to_string(w.type) + ") ";
    };
    for (int il = l0_; il < l1_; ++il) {
        const auto& Ly = F->L[(size_t) il];
        if (Ly.recr) {
            ck(Ly.q, "attn_q", il);
            ck(Ly.k, "attn_k", il);
            ck(Ly.v, "attn_v", il);
            ck(Ly.nc_gate, "attn_gate", il);
            ck(Ly.nc_beta, "ssm_beta", il);
            ck(Ly.nc_alpha, "ssm_alpha", il);
        } else {
            ck(Ly.aq, "attn_q", il);
            ck(Ly.ak, "attn_k", il);
            ck(Ly.av, "attn_v", il);
            ck(Ly.nc_ik, "indexer.attn_k", il);
            ck(Ly.nc_iqb, "indexer.attn_q_b", il);
            ck(Ly.nc_iproj, "indexer.proj", il);
        }
        ck(Ly.out, "attn_output", il);
        if (Ly.nc_ffn == 1) {
            ck(Ly.ffn_up, "ffn_up", il);
            ck(Ly.ffn_down, "ffn_down", il);
        } else if (Ly.nc_ffn == 2) {
            ck(Ly.nc_lat_down, "ffn_latent_down", il);
            ck(Ly.nc_lat_up, "ffn_latent_up", il);
            ck(Ly.nc_sh_up, "ffn_up_shexp", il);
            ck(Ly.nc_sh_down, "ffn_down_shexp", il);
            if (Ly.router_type != gf::kTypeF32 || Ly.router == nullptr)
                why += "blk." + std::to_string(il) + ".ffn_gate_inp (type " + std::to_string(Ly.router_type) + ") ";
        }
    }
    return why.empty();
}

void Glm5Model::nc_prompt_read(int il, int site, int T, float* R, const float* u, float* x, uint16_t* x16,
                               cudaStream_t s) {
    const FastState* F = fast_;
    const Glm5Geometry& g = g_;
    const int E = g.n_embd, hc = g.hc, ld = 4 * E;
    const auto& Ly = F->L[(size_t) il];
    // STRATA_NC_FUSE (default 1): the write and the reads behind it in one launch, the same bits (nk::hc_step)
    static const bool fuse = [] { const char* v = getenv("STRATA_NC_FUSE"); return v == nullptr || std::atoi(v) != 0; }();
    if (fuse && (site == 0 || (site == 1 && Ly.nc_ffn != 0))) {
        const auto* Lp = site == 0 && u != nullptr ? &F->L[(size_t) il - 1] : nullptr;
        const float* M = site == 1 ? Ly.nc_mix[0] : Lp != nullptr ? Lp->nc_mix[1] : nullptr;
        const float* w = site == 1 ? Ly.nc_wr[0] : Lp != nullptr ? Lp->nc_wr[1] : nullptr;
        nk::HcRead a{}, b{};
        if (site == 0 && Ly.nc_ffn == 2) {
            a.w = Ly.nc_rd[2];
            a.norm_w = Ly.nc_pre_norm;
            a.x = R + (size_t) 3 * E;
            a.ldx = ld;
        }
        b.w = Ly.nc_rd[site];
        b.norm_w = site == 0 ? Ly.attn_norm : Ly.post_norm;
        b.x = x;
        b.x16 = x16;
        if (hc <= 3 && nk::hc_step(R, ld, M, w, M != nullptr ? u : R, E, a, b, g.norm_eps, hc, E, T, s)) return;
    }
    if (site == 0) {
        // the layer before's FFN into the streams (u: its rows; null - the first layer, or a layer without an FFN),
        // a MoE layer's shortcut read (before the mixer's write) into R's 4th slot, the attention's read
        if (u != nullptr) {
            const auto& Lp = F->L[(size_t) il - 1];
            nk::hc_write_rows(R, ld, Lp.nc_mix[1], Lp.nc_wr[1], u, E, hc, E, T, s);
        }
        if (Ly.nc_ffn == 2)
            nk::hc_read_rows(R, ld, Ly.nc_rd[2], Ly.nc_pre_norm, g.norm_eps, hc, E, T, R + (size_t) 3 * E, ld, nullptr, s);
        nk::hc_read_rows(R, ld, Ly.nc_rd[0], Ly.attn_norm, g.norm_eps, hc, E, T, x, E, x16, s);
    } else if (site == 1) {
        nk::hc_write_rows(R, ld, Ly.nc_mix[0], Ly.nc_wr[0], u, E, hc, E, T, s);
        if (Ly.nc_ffn != 0) nk::hc_read_rows(R, ld, Ly.nc_rd[1], Ly.post_norm, g.norm_eps, hc, E, T, x, E, x16, s);
    } else if (Ly.nc_ffn != 0) {
        nk::hc_write_rows(R, ld, Ly.nc_mix[1], Ly.nc_wr[1], u, E, hc, E, T, s);
    }
}

void Glm5Model::nc_prompt_head(const float* R_row, cudaStream_t s) {
    const Glm5Geometry& g = g_;
    FastState* F = fast_;
    nk::hc_read(R_row, nc_head_read_, w_.at("output_norm.weight"), g.norm_eps, g.hc, g.n_embd, F->head_x, s);
    const auto ow = ws_map_.find("output.weight");
    if (ow == ws_map_.end() || (ow->second.type != gf::kTypeBF16 && ow->second.type != gf::kTypeF32))
        gf::quantize_q8_1(F->head_x, F->head_xq, g.n_embd, s);
}

namespace {
// Y[t][N] (row stride ldy) = X16[t][Kd] . deq(W)[N][Kd]^T + beta Y (tensor cores, F32 sums), the weight decoded to
// FP16 in slices
struct Hgemm {
    cublasHandle_t blas;
    uint16_t* w16;
    int64_t w16_elems;
    cudaStream_t s;
    bool ok = true;
    void operator()(const WSlot& w, int N, int Kd, const uint16_t* X16, int ldx, float* Y, int ldy, int Tn,
                    float beta = 0.0f) {
        const float one = 1.0f;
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
                              &beta, Y + r0, CUDA_R_32F, ldy, CUBLAS_COMPUTE_32F,
                              CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS && ok;
        }
    }
};
}  // namespace

bool Glm5Model::nc_prompt_mixer(int il, int64_t p0, int tn, const float* xs, const uint16_t* x16, float* mixer,
                                bool skip_output, const Hy4PromptIo& io, std::string& err) {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    const cudaStream_t s = F->cs;
    const auto& Ly = F->L[(size_t) il];
    const int E = g.n_embd;
    Hgemm fgemm{(cublasHandle_t) io.blas, io.w16, io.w16_elems, s};
    const auto hgemm = [&](const WSlot& w, int N, int Kd, const uint16_t* X16, int ldx, float* Y, int ldy, int Tn) {
        if (!io.i8 || !io.i8(w, N, Kd, X16, ldx, Y, ldy, Tn)) fgemm(w, N, Kd, X16, ldx, Y, ldy, Tn);
    };
    const auto mark = [&](const char* nm) {
        if (io.mark != nullptr) io.mark(io.mark_ctx, nm, (void*) s);
    };
    if (nc_prompt_bytes(g, (size_t) tn) > io.uni_bytes) {
        err = "nemochonk: the prompt's sub-batch does not fit its scratch";
        return false;
    }
    Carve c{io.uni};
    if (Ly.recr) {
        const int H = g.nc_gdp_heads, R = g.nc_gdp_steps, D = g.ssm_state, V = g.nc_gdp_v, DI = H * V;
        const int C = g.nc_conv_ch();
        GdpBufs B = carve_gdp(c, (size_t) tn, g);
        hgemm(Ly.q, H * D, E, x16, E, B.proj, C, tn);
        hgemm(Ly.k, H * D * R, E, x16, E, B.proj + (size_t) H * D, C, tn);
        hgemm(Ly.v, H * V * R, E, x16, E, B.proj + (size_t) H * D * (1 + R), C, tn);
        hgemm(Ly.nc_gate, DI, E, x16, E, B.gate, DI, tn);
        hgemm(Ly.nc_beta, H * R, E, x16, E, B.beta, H * R, tn);
        hgemm(Ly.nc_alpha, H, E, x16, E, B.alpha, H, tn);
        mark("nc_gdp_proj");
        q35::conv_rows(B.proj, tn, C, Ly.conv[0], g.d_conv, Ly.gdn_conv, B.conv, s);
        mark("nc_gdp_conv");
        // STRATA_NC_GDP_TC (default 1, sm_90+): the recurrence's products in BF16 on the tensor cores, in the chunks' scratch
        static const bool tc_on = [] { const char* v = getenv("STRATA_NC_GDP_TC"); return v == nullptr || std::atoi(v) != 0; }();
        const size_t cb = B.chunk == nullptr ? 0 : 4 * nk::gdp_chunk_floats(H, R, gdp_chunk_env(), std::min(tn, gdp_group_env()));
        if (tc_on && B.chunk != nullptr &&
            nk::gdp_tc(B.conv, C, B.beta, B.alpha, Ly.dt_bias, Ly.ssm_a, g.nc_decay_min, B.gate, Ly.ssm_norm, g.norm_eps, H, R,
                       tn, B.chunk, cb, Ly.gdn_state, B.y, s)) {
        } else if (B.chunk != nullptr) {
            if (!nk::gdp_chunked((cublasHandle_t) io.blas, B.conv, C, B.beta, B.alpha, Ly.dt_bias, Ly.ssm_a, g.nc_decay_min,
                                 B.gate, Ly.ssm_norm, g.norm_eps, H, R, tn, gdp_chunk_env(),
                                 std::min(tn, gdp_group_env()), B.chunk, Ly.gdn_state, B.y, s)) {
                err = "nemochonk: the prompt's chunked GDP failed (STRATA_NC_GDP_CHUNK=0: the scan)";
                return false;
            }
        } else {
            nk::gdp_scan(B.conv, C, B.beta, B.alpha, Ly.dt_bias, Ly.ssm_a, g.nc_decay_min, B.gate, Ly.ssm_norm,
                         g.norm_eps, H, R, tn, Ly.gdn_state, B.y, s);
        }
        mark("nc_gdp_rec");
        if (!skip_output) {
            gb::f32_to_f16(B.y, B.y16, (int64_t) tn * DI, s);
            hgemm(Ly.out, E, DI, B.y16, DI, mixer, E, tn);
            mark("nc_gdp_out");
        }
    } else {
        const int NH = g.n_head, HDm = g.head_dim, HD = NH * HDm, KV = g.attn_head_kv * HDm;
        const int IK = g.idx_key, IH = g.idx_heads, K = g.idx_top_k, IQ = IH * IK;
        const float scale = 1.0f / std::sqrt((float) HDm);
        MqaBufs B = carve_mqa(c, (size_t) tn, g);
        // rows [r_sel, tn) see more than idx_top_k positions: the indexer picks what they attend
        // (STRATA_NC_DSA=0, a check: no selection - every row attends every position before it)
        static const bool dsa = [] { const char* v = getenv("STRATA_NC_DSA"); return v == nullptr || std::atoi(v) != 0; }();
        const int r_sel = dsa ? (int) std::clamp<int64_t>((int64_t) K - p0, 0, (int64_t) tn) : tn, n_sel = tn - r_sel;
        hgemm(Ly.aq, HD, E, x16, E, B.q, HD, tn);
        hgemm(Ly.ak, KV, E, x16, E, B.k, KV, tn);
        hgemm(Ly.av, KV, E, x16, E, B.v, KV, tn);
        hgemm(Ly.nc_ik, IK, E, x16, E, B.kraw, IK, tn);
        nk::kv_store(B.k, B.v, tn * KV, Ly.kc + (size_t) p0 * KV, Ly.vc + (size_t) p0 * KV, s);
        nk::idx_key_rows(B.kraw, Ly.nc_ikn_w, Ly.nc_ikn_b, g.nc_ln_eps, IK, tn, Ly.nc_keys + (size_t) p0 * IK, s);
        mark("nc_mqa_proj");
        if (r_sel > 0 &&
            !strata::kernels::fpa::attn(B.q, Ly.kc, Ly.vc, 0, NH, g.attn_head_kv, HDm, p0, r_sel, 0, scale, B.ao, s) &&
            !strata::kernels::fpa::attn_amd(B.q, Ly.kc, Ly.vc, 0, NH, g.attn_head_kv, HDm, p0, r_sel, 0, scale, B.ao, s)) {
            // (no tensor-core kernel here: the token path's attention a row at a time)
            for (int t = 0; t < r_sel; ++t)
                q35::attn_decode(B.q + (size_t) t * HD, Ly.kc, Ly.vc, NH, g.attn_head_kv, HDm, (int) (p0 + t) + 1, scale,
                                 F->q35_part, B.ao + (size_t) t * HD, s);
        }
        mark("nc_mqa_attend");
        if (n_sel > 0) {
            const int64_t ld = p0 + tn;   // (the last row's positions)
            // STRATA_NC_DSA_GEMM=0: the scores' dots in the CUDA-core kernel (F32 queries), a block a row's 256 positions;
            // default: one FP16 GEMM a group of rows (its query heads against every key so far, F32 sums), then the
            // heads' weighted ReLU sum - the buffer holds a group's dots (heads rows a row) beside its scores
            static const bool dsa_gemm = [] { const char* v = getenv("STRATA_NC_DSA_GEMM"); return v == nullptr || std::atoi(v) != 0; }();
            const size_t row_f = (size_t) ld * (size_t) (dsa_gemm ? IH + 1 : 1);   // (a row's floats in the buffer)
            if (nc_psc_ == nullptr || nc_psc_floats_ < row_f) {
                if (nc_psc_ != nullptr) { cudaStreamSynchronize(s); cudaFree(nc_psc_); nc_psc_ = nullptr; }
                const size_t want = std::max<size_t>((size_t) std::max<int64_t>(max_ctx_, ld) * (size_t) (IH + 1), kScoreFloats);
                if (cudaMalloc((void**) &nc_psc_, want * sizeof(float)) != cudaSuccess) {
                    cudaGetLastError();
                    nc_psc_ = nullptr;
                    nc_psc_floats_ = 0;
                    err = "nemochonk: the prompt's indexer scores (" + std::to_string(want * 4 >> 20) + " MB) did not allocate";
                    return false;
                }
                nc_psc_floats_ = want;
            }
            if (nc_psteps_ == nullptr) {
                if (cudaMalloc((void**) &nc_psteps_, (size_t) kSelRows * 4 * sizeof(int)) != cudaSuccess) {
                    cudaGetLastError();
                    nc_psteps_ = nullptr;
                    err = "nemochonk: the prompt's selection records did not allocate";
                    return false;
                }
                nk::fill_steps(nc_psteps_, kSelRows, K, s);
            }
            // the indexer's query of the rows past the dense range: LayerNorm(x; q_norm) -> indexer.attn_q_b; the head
            // weights indexer.proj x (scaled in the score)
            nk::layer_norm_rows(xs + (size_t) r_sel * E, Ly.nc_iqn_w, Ly.nc_iqn_b, g.nc_ln_eps, E, n_sel, nullptr, B.qn16, s);
            hgemm(Ly.nc_iqb, IQ, E, B.qn16, E, B.iq, IQ, n_sel);
            hgemm(Ly.nc_iproj, IH, E, x16 + (size_t) r_sel * E, E, B.iw, IH, n_sel);
            const float isc = 1.0f / std::sqrt((float) (IK * IH));
            const int grp = (int) std::max<int64_t>(1, std::min<int64_t>(n_sel, (int64_t) (nc_psc_floats_ / row_f)));
            float* raw = nc_psc_ + (size_t) grp * (size_t) ld;   // (the dots, after the group's scores)
            if (dsa_gemm) gb::f32_to_f16(B.iq, B.iq16, (int64_t) n_sel * IQ, s);
            for (int a = 0; a < n_sel; a += grp) {
                const int gn = std::min(grp, n_sel - a);
                const int64_t pa = p0 + r_sel + a;
                if (dsa_gemm) {
                    const float one = 1.0f, zero = 0.0f;
                    fgemm.ok = cublasGemmEx((cublasHandle_t) io.blas, CUBLAS_OP_T, CUBLAS_OP_N, (int) (pa + gn), gn * IH, IK,
                                            &one, Ly.nc_keys, CUDA_R_16F, IK, B.iq16 + (size_t) a * IQ, CUDA_R_16F, IK,
                                            &zero, raw, CUDA_R_32F, (int) ld, CUBLAS_COMPUTE_32F,
                                            CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS && fgemm.ok;
                    nk::idx_combine_rows(raw, ld, B.iw + (size_t) a * IH, isc, IH, pa, gn, nc_psc_, ld, s);
                } else {
                    nk::idx_score_rows(B.iq + (size_t) a * IQ, B.iw + (size_t) a * IH, isc, Ly.nc_keys, IH, IK, pa, gn,
                                       nc_psc_, ld, s);
                }
                mark("nc_dsa_score");
                gk::idx_topk_rows(nc_psc_, ld, pa, gn, K, B.sel + (size_t) a * K, s);
                mark("nc_dsa");
            }
            for (int a = 0; a < n_sel; a += kSelRows) {
                const int gn = std::min(kSelRows, n_sel - a);
                const size_t r = (size_t) (r_sel + a);
                // STRATA_NC_DSA_ROW (default 1): FP16 products on the tensor cores (qsa_row_attn.hpp)
                static const bool row_tc = [] { const char* v = getenv("STRATA_NC_DSA_ROW"); return v == nullptr || std::atoi(v) != 0; }();
                if (row_tc && strata::kernels::qsa_row_attn16(B.q + r * HD, Ly.kc, Ly.vc, B.sel + (size_t) a * K, nc_psteps_, K, gn, NH,
                                                              g.attn_head_kv, HDm, scale, B.ao + r * HD, s))
                    continue;
                if (!q35::attn_decode_rows(B.q + r * HD, Ly.kc, Ly.vc, B.sel + (size_t) a * K, K, nc_psteps_, gn, K, NH,
                                           g.attn_head_kv, HDm, scale, B.part, B.ao + r * HD, s, 0, 0, true)) {
                    err = "nemochonk: the prompt's selected attention does not run this shape";
                    return false;
                }
            }
            mark("nc_dsa_attend");
        }
        if (!skip_output) {
            gb::f32_to_f16(B.ao, B.ao16, (int64_t) tn * HD, s);
            hgemm(Ly.out, E, HD, B.ao16, HD, mixer, E, tn);
            mark("nc_mqa_out");
        }
    }
    if (!fgemm.ok) {
        err = "nemochonk: a prompt GEMM failed";
        return false;
    }
    if (nk::launch_errors() != 0 || gk::launch_errors() != 0) {
        err = "nemochonk: a prompt kernel launch failed";
        return false;
    }
    return true;
}

bool Glm5Model::nc_prompt_dense(int il, int tn, const uint16_t* x16, float* ffn, const Hy4PromptIo& io,
                                std::string& err) {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    const cudaStream_t s = F->cs;
    const auto& Ly = F->L[(size_t) il];
    const int E = g.n_embd, FF = g.n_ff_dense;
    Hgemm fgemm{(cublasHandle_t) io.blas, io.w16, io.w16_elems, s};
    const auto hgemm = [&](const WSlot& w, int N, int Kd, const uint16_t* X16, int ldx, float* Y, int ldy, int Tn) {
        if (!io.i8 || !io.i8(w, N, Kd, X16, ldx, Y, ldy, Tn)) fgemm(w, N, Kd, X16, ldx, Y, ldy, Tn);
    };
    if (nc_prompt_bytes(g, (size_t) tn) > io.uni_bytes) {
        err = "nemochonk: the prompt's sub-batch does not fit its scratch";
        return false;
    }
    Carve c{io.uni};
    DenseBufs B = carve_dense(c, (size_t) tn, g);
    hgemm(Ly.ffn_up, FF, E, x16, E, B.up, FF, tn);
    gb::swiglu_f16(B.up, B.up, B.h16, (int64_t) tn * FF, Glm5Geometry::kRelu2Limit, s);   // (ReLU^2 of up alone)
    hgemm(Ly.ffn_down, E, FF, B.h16, FF, ffn, E, tn);
    if (!fgemm.ok) {
        err = "nemochonk: a prompt GEMM failed (the dense FFN)";
        return false;
    }
    return true;
}

bool Glm5Model::nc_prompt_moe_pre(int il, int T, int sub, const float* R, float* sh, const Hy4PromptIo& io,
                                  std::string& err) {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    const cudaStream_t s = F->cs;
    const auto& Ly = F->L[(size_t) il];
    const int E = g.n_embd, X = g.exp_dim(), FS = g.n_ff_shexp;
    Hgemm fgemm{(cublasHandle_t) io.blas, io.w16, io.w16_elems, s};
    const auto hgemm = [&](const WSlot& w, int N, int Kd, const uint16_t* X16, int ldx, float* Y, int ldy, int Tn) {
        if (!io.i8 || !io.i8(w, N, Kd, X16, ldx, Y, ldy, Tn)) fgemm(w, N, Kd, X16, ldx, Y, ldy, Tn);
    };
    sub = std::max(1, std::min(sub, T));
    if (nc_prompt_bytes(g, (size_t) sub) > io.uni_bytes) {
        err = "nemochonk: the prompt's sub-batch does not fit its scratch";
        return false;
    }
    Carve c{io.uni};
    MoeBufs B = carve_moe(c, (size_t) sub, g);
    for (int t0 = 0; t0 < T; t0 += sub) {
        const int tn = std::min(sub, T - t0);
        // the latent rows: ffn_latent_down of the shortcut read (R's 4th slot) -> x, packed at the latent's width (x's
        // rows are the FFN read's floats until here: their FP16 in x16 is what the shared expert reads)
        strata::kernels::exl3::rows_f16(R + (size_t) t0 * 4 * E + (size_t) 3 * E, 4 * E, nullptr, tn, E, B.sc16, s);
        hgemm(Ly.nc_lat_down, X, E, B.sc16, E, io.x + (size_t) t0 * X, X, tn);
        // the shared expert on the FFN read: ReLU^2(up) -> down
        hgemm(Ly.nc_sh_up, FS, E, io.x16 + (size_t) t0 * E, E, B.h, FS, tn);
        gb::swiglu_f16(B.h, B.h, B.h16, (int64_t) tn * FS, Glm5Geometry::kRelu2Limit, s);
        hgemm(Ly.nc_sh_down, E, FS, B.h16, FS, sh + (size_t) t0 * E, E, tn);
    }
    if (!fgemm.ok) {
        err = "nemochonk: a prompt GEMM failed (the latent / shared expert)";
        return false;
    }
    return true;
}

bool Glm5Model::nc_prompt_moe_post(int il, int T, const float* sh, const Hy4PromptIo& io, std::string& err) {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    const cudaStream_t s = F->cs;
    const auto& Ly = F->L[(size_t) il];
    const int E = g.n_embd, X = g.exp_dim();
    Hgemm hgemm{(cublasHandle_t) io.blas, io.w16, io.w16_elems, s};
    // the routed sum (ffn, rows of the latent's width) through its RMS norm -> x / x16, ffn_latent_up added onto the
    // shared expert's rows, which become the FFN's output
    q35::add_rms_rows(io.ffn, X, nullptr, Ly.nc_routed_norm, g.norm_eps, T, X, io.x, io.x16, s);
    hgemm(Ly.nc_lat_up, E, X, io.x16, X, const_cast<float*>(sh), E, T, 1.0f);
    cudaMemcpyAsync(io.ffn, sh, (size_t) T * E * sizeof(float), cudaMemcpyDeviceToDevice, s);
    if (!hgemm.ok) {
        err = "nemochonk: a prompt GEMM failed (latent_up)";
        return false;
    }
    return true;
}

}  // namespace strata::core
