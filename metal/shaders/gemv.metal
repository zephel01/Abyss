// gemv.metal - y = W . x for one token, one kernel per weight type (v0: plain; step 2: Q6_K).
// A simdgroup owns GEMV_NR rows; its lanes walk the row in units of 32 elements (a Q8_0 / IQ4_NL block, an eighth
// of a K-quant super-block) and the row's sum is one simd_sum: a fixed order, so the result is deterministic.
#include "common.h"
#include "iq.h"

static inline float sum4(float4 v) { return (v.x + v.y) + (v.z + v.w); }

struct DqF32 {
    static float dot32(device const uchar *row, uint u, thread const float4 *xv, float) {
        device const float4 *w = (device const float4 *) row + u * 8;
        float s = 0.f;
        for (int i = 0; i < 8; ++i) s += dot(w[i], xv[i]);
        return s;
    }
};

struct DqF16 {
    static float dot32(device const uchar *row, uint u, thread const float4 *xv, float) {
        device const half4 *w = (device const half4 *) row + u * 8;
        float s = 0.f;
        for (int i = 0; i < 8; ++i) s += dot(float4(w[i]), xv[i]);
        return s;
    }
};

struct DqBF16 {
    static float dot32(device const uchar *row, uint u, thread const float4 *xv, float) {
        device const ushort4 *w = (device const ushort4 *) row + u * 8;
        float s = 0.f;
        for (int i = 0; i < 8; ++i) {
            const uint4 b = uint4(w[i]) << 16;
            s += dot(as_type<float4>(b), xv[i]);
        }
        return s;
    }
};

struct DqQ8_0 {
    static float dot32(device const uchar *row, uint u, thread const float4 *xv, float) {
        device const uchar *b = row + u * 34;
        const float d = (float) *(device const half *) b;
        device const char *q = (device const char *) (b + 2);
        float s = 0.f;
        for (int i = 0; i < 8; ++i) s += dot(float4(q[4 * i], q[4 * i + 1], q[4 * i + 2], q[4 * i + 3]), xv[i]);
        return d * s;
    }
};

struct DqIQ4_NL {
    static float dot32(device const uchar *row, uint u, thread const float4 *xv, float) {
        device const uchar *b = row + u * 18;
        const float d = (float) *(device const half *) b;
        device const uchar *q = b + 2;
        float s = 0.f;
        for (int i = 0; i < 4; ++i)
            s += dot(float4(kvalues_iq4nl[q[4 * i] & 15], kvalues_iq4nl[q[4 * i + 1] & 15],
                            kvalues_iq4nl[q[4 * i + 2] & 15], kvalues_iq4nl[q[4 * i + 3] & 15]), xv[i]);
        for (int i = 0; i < 4; ++i)
            s += dot(float4(kvalues_iq4nl[q[4 * i] >> 4], kvalues_iq4nl[q[4 * i + 1] >> 4],
                            kvalues_iq4nl[q[4 * i + 2] >> 4], kvalues_iq4nl[q[4 * i + 3] >> 4]), xv[4 + i]);
        return d * s;
    }
};

// ggml's get_scale_min_k4
static inline void scale_min_k4(uint j, device const uchar *q, thread float &sc, thread float &m) {
    if (j < 4) {
        sc = (float) (q[j] & 63);
        m = (float) (q[j + 4] & 63);
    } else {
        sc = (float) ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        m = (float) ((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

struct DqQ4_K {
    static float dot32(device const uchar *row, uint u, thread const float4 *xv, float sx) {
        const uint j = u & 7;
        device const uchar *b = row + (u >> 3) * 144;
        const float d = (float) *(device const half *) b, dmin = (float) *(device const half *) (b + 2);
        float sc, m;
        scale_min_k4(j, b + 4, sc, m);
        device const uchar *q = b + 16 + (j >> 1) * 32;
        const uint sh = (j & 1) * 4;
        float s = 0.f;
        for (int i = 0; i < 8; ++i)
            s += dot(float4((q[4 * i] >> sh) & 15, (q[4 * i + 1] >> sh) & 15, (q[4 * i + 2] >> sh) & 15,
                            (q[4 * i + 3] >> sh) & 15), xv[i]);
        return d * sc * s - dmin * m * sx;
    }
};

struct DqQ5_K {
    static float dot32(device const uchar *row, uint u, thread const float4 *xv, float sx) {
        const uint j = u & 7;
        device const uchar *b = row + (u >> 3) * 176;
        const float d = (float) *(device const half *) b, dmin = (float) *(device const half *) (b + 2);
        float sc, m;
        scale_min_k4(j, b + 4, sc, m);
        device const uchar *qh = b + 16;
        device const uchar *q = b + 48 + (j >> 1) * 32;
        const uint sh = (j & 1) * 4;
        float s = 0.f;
        for (int i = 0; i < 8; ++i) {
            float4 v;
            for (int k = 0; k < 4; ++k) {
                const uint l = 4 * i + k;
                v[k] = (float) (((q[l] >> sh) & 15) + (((qh[l] >> j) & 1) << 4));
            }
            s += dot(v, xv[i]);
        }
        return d * sc * s - dmin * m * sx;
    }
};

// ggml's IQ quants (iq.h): a unit's 4 groups of 8, each scale x (its 8 values . x)
template <typename I>
struct DqIQ {
    static float dot32(device const uchar *row, uint u, thread const float4 *xv, float) {
        device const uchar *b = row + (u >> 3) * I::BYTES;
        float s = 0.f;
        for (uint l = 0; l < 4; ++l) {
            float4 lo, hi;
            const float sc = I::g8(b, u & 7, l, lo, hi);
            s += sc * (dot(lo, xv[2 * l]) + dot(hi, xv[2 * l + 1]));
        }
        return s;
    }
};
typedef DqIQ<IqXXS2> DqIQ2_XXS;
typedef DqIQ<IqXS2> DqIQ2_XS;
typedef DqIQ<IqS2> DqIQ2_S;
typedef DqIQ<IqXXS3> DqIQ3_XXS;
typedef DqIQ<IqS3> DqIQ3_S;

// MLX affine (docs/metal/MLX.ja.md): w = scale q + bias over groups of G elements, q BITS bits, the low bits first.
// model_mlx.mm repacks a row into blocks {ushort scale (bf16), ushort bias (bf16), uint q[G BITS / 32]}
// (4 + G BITS / 8 bytes); a unit of 32 elements sits in one group (G >= 32) and is BITS whole words.
template <int BITS, int G>
struct DqA {
    static float dot32(device const uchar *row, uint u, thread const float4 *xv, float sx) {
        device const uchar *b = row + (u * 32 / G) * (4 + G * BITS / 8);
        const float sc = bf16f(*(device const ushort *) b), bi = bf16f(*(device const ushort *) (b + 2));
        device const uint *q = (device const uint *) (b + 4) + (u * 32 % G) * BITS / 32;
        float s = 0.f;
        if (BITS == 4) {
            for (int i = 0; i < 4; ++i) {
                const uint w = q[i];
                s += dot(float4(w & 15, (w >> 4) & 15, (w >> 8) & 15, (w >> 12) & 15), xv[2 * i]);
                s += dot(float4((w >> 16) & 15, (w >> 20) & 15, (w >> 24) & 15, w >> 28), xv[2 * i + 1]);
            }
        } else if (BITS == 8) {
            for (int i = 0; i < 8; ++i) {
                const uint w = q[i];
                s += dot(float4(w & 255, (w >> 8) & 255, (w >> 16) & 255, w >> 24), xv[i]);
            }
        } else {   // 6: 16 values in 3 words, twice
            for (int h = 0; h < 2; ++h) {
                const uint w0 = q[3 * h], w1 = q[3 * h + 1], w2 = q[3 * h + 2];
                s += dot(float4(w0 & 63, (w0 >> 6) & 63, (w0 >> 12) & 63, (w0 >> 18) & 63), xv[4 * h]);
                s += dot(float4((w0 >> 24) & 63, (w0 >> 30) | ((w1 & 15) << 2), (w1 >> 4) & 63, (w1 >> 10) & 63),
                         xv[4 * h + 1]);
                s += dot(float4((w1 >> 16) & 63, (w1 >> 22) & 63, (w1 >> 28) | ((w2 & 3) << 4), (w2 >> 2) & 63),
                         xv[4 * h + 2]);
                s += dot(float4((w2 >> 8) & 63, (w2 >> 14) & 63, (w2 >> 20) & 63, w2 >> 26), xv[4 * h + 3]);
            }
        }
        return sc * s + bi * sx;
    }
};

typedef DqA<4, 64> DqA4G64;
typedef DqA<6, 64> DqA6G64;
typedef DqA<8, 64> DqA8G64;
typedef DqA<8, 128> DqA8G128;
typedef DqA<4, 32> DqA4G32;

template <typename Q>
kernel void gemv_t(device const uchar *W [[buffer(0)]], device const float *x [[buffer(1)]],
                   device float *y [[buffer(2)]], constant GemvArgs &a [[buffer(3)]],
                   device const int *ids [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
                   ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint b = tg.y;
    const uint e = a.use_ids ? (uint) ids[b] : b;
    W += (uint64_t) e * a.w_bstride;
    x += b * a.x_bstride;
    y += b * a.y_bstride;
    const uint r0 = (tg.x * GEMV_NSG + sg) * GEMV_NR;
    const uint nu = a.K / 32;
    float acc[GEMV_NR];
    for (int r = 0; r < GEMV_NR; ++r) acc[r] = 0.f;
    for (uint u = lane; u < nu; u += 32) {
        float4 xv[8];
        device const float4 *xp = (device const float4 *) (x + u * 32);
        float sx = 0.f;
        for (int i = 0; i < 8; ++i) {
            xv[i] = xp[i];
            sx += sum4(xv[i]);
        }
        for (int r = 0; r < GEMV_NR; ++r)
            if (r0 + r < a.M) acc[r] += Q::dot32(W + (uint64_t) (r0 + r) * a.row_bytes, u, xv, sx);
    }
    for (int r = 0; r < GEMV_NR; ++r) {
        const float s = simd_sum(acc[r]);
        if (lane == 0 && r0 + r < a.M) y[r0 + r] = s;
    }
}

// ---- step 3e: the router (rows 0..M-1, W, y) and the shared expert's gate (row M, W2 at buffer 5, y2 at buffer 6)
//      in one dispatch.  Each row is gemv_t's row: the same lanes, units and simd_sum.
//      Strata の router + shared gate を 1 本にまとめる考え方を参考.
template <typename Q>
kernel void gemv_rg_t(device const uchar *W [[buffer(0)]], device const float *x [[buffer(1)]],
                      device float *y [[buffer(2)]], constant GemvArgs &a [[buffer(3)]],
                      device const uchar *W2 [[buffer(5)]], device float *y2 [[buffer(6)]],
                      uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                      ushort lane [[thread_index_in_simdgroup]]) {
    const uint r0 = (tg.x * GEMV_NSG + sg) * GEMV_NR;
    const uint nu = a.K / 32;
    float acc[GEMV_NR];
    for (int r = 0; r < GEMV_NR; ++r) acc[r] = 0.f;
    for (uint u = lane; u < nu; u += 32) {
        float4 xv[8];
        device const float4 *xp = (device const float4 *) (x + u * 32);
        float sx = 0.f;
        for (int i = 0; i < 8; ++i) {
            xv[i] = xp[i];
            sx += sum4(xv[i]);
        }
        for (int r = 0; r < GEMV_NR; ++r) {
            const uint row = r0 + r;
            if (row < a.M) acc[r] += Q::dot32(W + (uint64_t) row * a.row_bytes, u, xv, sx);
            else if (row == a.M) acc[r] += Q::dot32(W2, u, xv, sx);
        }
    }
    for (int r = 0; r < GEMV_NR; ++r) {
        const float s = simd_sum(acc[r]);
        const uint row = r0 + r;
        if (lane == 0 && row < a.M) y[row] = s;
        else if (lane == 0 && row == a.M) y2[0] = s;
    }
}
#define GEMV_RG_INST(name, Q)                                                                                     \
    template [[host_name(name)]] kernel void gemv_rg_t<Q>(                                                        \
        device const uchar *W [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]], \
        constant GemvArgs &a [[buffer(3)]], device const uchar *W2 [[buffer(5)]], device float *y2 [[buffer(6)]], \
        uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],                  \
        ushort lane [[thread_index_in_simdgroup]]);
GEMV_RG_INST("gemv_rg_f32", DqF32)
GEMV_RG_INST("gemv_rg_f16", DqF16)
GEMV_RG_INST("gemv_rg_bf16", DqBF16)
GEMV_RG_INST("gemv_rg_q8_0", DqQ8_0)
GEMV_RG_INST("gemv_rg_a4g64", DqA4G64)
GEMV_RG_INST("gemv_rg_a6g64", DqA6G64)
GEMV_RG_INST("gemv_rg_a8g64", DqA8G64)
GEMV_RG_INST("gemv_rg_a8g128", DqA8G128)
GEMV_RG_INST("gemv_rg_a4g32", DqA4G32)

#define GEMV_INST(name, Q)                                                                                        \
    template [[host_name(name)]] kernel void gemv_t<Q>(                                                           \
        device const uchar *W [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]], \
        constant GemvArgs &a [[buffer(3)]], device const int *ids [[buffer(4)]],                                  \
        uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],                  \
        ushort lane [[thread_index_in_simdgroup]]);

GEMV_INST("gemv_f32", DqF32)
GEMV_INST("gemv_f16", DqF16)
GEMV_INST("gemv_bf16", DqBF16)
GEMV_INST("gemv_q8_0", DqQ8_0)
GEMV_INST("gemv_iq4_nl", DqIQ4_NL)
GEMV_INST("gemv_q4_k", DqQ4_K)
GEMV_INST("gemv_q5_k", DqQ5_K)
GEMV_INST("gemv_a4g64", DqA4G64)
GEMV_INST("gemv_a6g64", DqA6G64)
GEMV_INST("gemv_a8g64", DqA8G64)
GEMV_INST("gemv_a8g128", DqA8G128)
GEMV_INST("gemv_a4g32", DqA4G32)
GEMV_INST("gemv_iq2_xxs", DqIQ2_XXS)
GEMV_INST("gemv_iq2_xs", DqIQ2_XS)
GEMV_INST("gemv_iq2_s", DqIQ2_S)
GEMV_INST("gemv_iq3_xxs", DqIQ3_XXS)
GEMV_INST("gemv_iq3_s", DqIQ3_S)

// ---- step 3c: an expert's gate and up rows and SwiGLU in one dispatch: a simdgroup computes the same NR gate rows and
//      NR up rows (each row as gemv_t does it, sharing the x loads) and writes act = silu(g) u.  The same bits as
//      gemv gate, gemv up, swiglu.  Strata の moe_gu / gemv_pair（gate と up を 1 本で）を参考.
template <typename Q>
kernel void gemv_gu_t(device const uchar *Wg [[buffer(0)]], device const float *x [[buffer(1)]],
                      device float *act [[buffer(2)]], constant GemvArgs &a [[buffer(3)]],
                      device const int *ids [[buffer(4)]], device const uchar *Wu [[buffer(5)]],
                      uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                      ushort lane [[thread_index_in_simdgroup]]) {
    const uint b = tg.y;
    const uint e = a.use_ids ? (uint) ids[b] : b;
    Wg += (uint64_t) e * a.w_bstride;
    Wu += (uint64_t) e * a.w_bstride;
    x += b * a.x_bstride;
    act += b * a.y_bstride;
    const uint r0 = (tg.x * GEMV_NSG + sg) * GEMV_NR;
    const uint nu = a.K / 32;
    float ag[GEMV_NR], au[GEMV_NR];
    for (int r = 0; r < GEMV_NR; ++r) ag[r] = au[r] = 0.f;
    for (uint u = lane; u < nu; u += 32) {
        float4 xv[8];
        device const float4 *xp = (device const float4 *) (x + u * 32);
        float sx = 0.f;
        for (int i = 0; i < 8; ++i) {
            xv[i] = xp[i];
            sx += sum4(xv[i]);
        }
        for (int r = 0; r < GEMV_NR; ++r)
            if (r0 + r < a.M) {
                ag[r] += Q::dot32(Wg + (uint64_t) (r0 + r) * a.row_bytes, u, xv, sx);
                au[r] += Q::dot32(Wu + (uint64_t) (r0 + r) * a.row_bytes, u, xv, sx);
            }
    }
    for (int r = 0; r < GEMV_NR; ++r) {
        const float g = simd_sum(ag[r]), v = simd_sum(au[r]);
        if (lane == 0 && r0 + r < a.M) act[r0 + r] = silu_f(g) * v;
    }
}
#define GU_INST(name, Q)                                                                                         \
    template [[host_name(name)]] kernel void gemv_gu_t<Q>(                                                       \
        device const uchar *Wg [[buffer(0)]], device const float *x [[buffer(1)]], device float *act [[buffer(2)]], \
        constant GemvArgs &a [[buffer(3)]], device const int *ids [[buffer(4)]], device const uchar *Wu [[buffer(5)]], \
        uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],                 \
        ushort lane [[thread_index_in_simdgroup]]);
GU_INST("gemv_gu_q8_0", DqQ8_0)
GU_INST("gemv_gu_q4_k", DqQ4_K)
GU_INST("gemv_gu_q5_k", DqQ5_K)
GU_INST("gemv_gu_a4g64", DqA4G64)
GU_INST("gemv_gu_a6g64", DqA6G64)
GU_INST("gemv_gu_a8g64", DqA8G64)
GU_INST("gemv_gu_a8g128", DqA8G128)
GU_INST("gemv_gu_a4g32", DqA4G32)
GU_INST("gemv_gu_iq2_xxs", DqIQ2_XXS)
GU_INST("gemv_gu_iq2_xs", DqIQ2_XS)
GU_INST("gemv_gu_iq2_s", DqIQ2_S)
GU_INST("gemv_gu_iq3_xxs", DqIQ3_XXS)
GU_INST("gemv_gu_iq3_s", DqIQ3_S)

// ---- step 3b: hc_lo + the up GEMV + hc_combine in one dispatch.  A threadgroup makes lo = silu(t / hc) in threadgroup
//      memory (and inj = 2 sigmoid(t_inject / hc)); a simdgroup computes the hc rows c E + i of one i, each row as
//      gemv_t does it (lane u takes unit u, one simd_sum), then x_i = mean_c sigmoid(u_c) xn_c.  The same bits.
//      Strata の gr_up（lo と up と結合を 1 本に）を参考.
template <typename Q>
kernel void hc_up_t(device const uchar *W [[buffer(0)]], device const float *t [[buffer(1)]],
                    device const float *xn [[buffer(2)]], device float *x [[buffer(3)]], device float *inj [[buffer(4)]],
                    constant HcUpArgs &a [[buffer(5)]], uint tg [[threadgroup_position_in_grid]],
                    ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                    ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float lo[HC_NLO_MAX];
    const float hc = (float) a.hc;
    for (uint j = tid; j < a.nlo; j += 32 * GEMV_NSG) lo[j] = silu_f(t[j] / hc);
    if (tg == 0 && a.has_inject && tid < a.hc) inj[tid] = 2.0f * sigm(t[a.nlo + tid] / hc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint i = tg * GEMV_NSG + sg;
    if (i >= a.E) return;
    const uint nu = a.nlo / 32;
    float acc[HC_MAX];
    for (int c = 0; c < HC_MAX; ++c) acc[c] = 0.f;
    for (uint u = lane; u < nu; u += 32) {
        float4 xv[8];
        threadgroup const float4 *xp = (threadgroup const float4 *) (lo + u * 32);
        float sx = 0.f;
        for (int k = 0; k < 8; ++k) {
            xv[k] = xp[k];
            sx += sum4(xv[k]);
        }
        for (uint c = 0; c < a.hc; ++c) acc[c] += Q::dot32(W + (uint64_t) (c * a.E + i) * a.row_bytes, u, xv, sx);
    }
    float s = 0.f;
    for (uint c = 0; c < a.hc; ++c) {
        const float uc = simd_sum(acc[c]);
        s += sigm(uc) * xn[c * a.E + i];
    }
    if (lane == 0) x[i] = s / hc;
}
template [[host_name("hc_up_q8_0")]] kernel void hc_up_t<DqQ8_0>(
    device const uchar *W [[buffer(0)]], device const float *t [[buffer(1)]], device const float *xn [[buffer(2)]],
    device float *x [[buffer(3)]], device float *inj [[buffer(4)]], constant HcUpArgs &a [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]);

// ---- the hc GEMVs (STAGE1 GDN の後の 3 段目).  Each row's sum is gemv_t's: lane u takes units u, u + 32, ... in order,
//      the unit's dot as DqQ8_0::dot32 (the bytes read as ushorts, the same values), one simd_sum; so the same bits.
//      gemv_q8w<NR, NSG>: NR rows a simdgroup, NSG simdgroups a threadgroup (more, smaller threadgroups for the
//      8192 -> 260 GEMV, which gemv_t spreads over 33 threadgroups).
static inline float dot32_q8w(device const uchar *row, uint u, thread const float4 *xv) {
    device const uchar *b = row + u * 34;
    const float d = (float) *(device const half *) b;
    device const ushort *q = (device const ushort *) (b + 2);
    float s = 0.f;
    for (int i = 0; i < 8; ++i) {
        const char4 c = as_type<char4>((uint) q[2 * i] | ((uint) q[2 * i + 1] << 16));
        s += dot(float4((float) c.x, (float) c.y, (float) c.z, (float) c.w), xv[i]);
    }
    return d * s;
}
template <int NR, int NSG>
kernel void gemv_q8w(device const uchar *W [[buffer(0)]], device const float *x [[buffer(1)]],
                     device float *y [[buffer(2)]], constant GemvArgs &a [[buffer(3)]],
                     uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                     ushort lane [[thread_index_in_simdgroup]]) {
    const uint r0 = (tg.x * NSG + sg) * NR;
    const uint nu = a.K / 32;
    float acc[NR];
    for (int r = 0; r < NR; ++r) acc[r] = 0.f;
    for (uint u = lane; u < nu; u += 32) {
        float4 xv[8];
        device const float4 *xp = (device const float4 *) (x + u * 32);
        for (int i = 0; i < 8; ++i) xv[i] = xp[i];
        for (int r = 0; r < NR; ++r)
            if (r0 + r < a.M) acc[r] += dot32_q8w(W + (uint64_t) (r0 + r) * a.row_bytes, u, xv);
    }
    for (int r = 0; r < NR; ++r) {
        const float s = simd_sum(acc[r]);
        if (lane == 0 && r0 + r < a.M) y[r0 + r] = s;
    }
}
#define GEMV_Q8W_INST(name, NR, NSG)                                                                              \
    template [[host_name(name)]] kernel void gemv_q8w<NR, NSG>(                                                   \
        device const uchar *W [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]], \
        constant GemvArgs &a [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]],                            \
        ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]);
GEMV_Q8W_INST("gemv_q8w_r2s4", 2, 4)
GEMV_Q8W_INST("gemv_q8w_r1s4", 1, 4)
GEMV_Q8W_INST("gemv_q8w_r1s2", 1, 2)
GEMV_Q8W_INST("gemv_q8w_r1s1", 1, 1)

// ---- the experts' down GEMV, Q5_K (STAGE1 GDN の後の 4 段目): gemv_t<DqQ5_K>'s lanes, units and sums, the unit's
//      32 bytes of q and of qh read as 2 uint4 each (16-byte aligned: the caller checks) and unpacked 4 at a time;
//      the same integers, so the same bits.
static inline float dot32_q5w(device const uchar *row, uint u, thread const float4 *xv, float sx) {
    const uint j = u & 7;
    device const uchar *b = row + (u >> 3) * 176;
    const float d = (float) *(device const half *) b, dmin = (float) *(device const half *) (b + 2);
    float sc, m;
    scale_min_k4(j, b + 4, sc, m);
    device const uint4 *qh4 = (device const uint4 *) (b + 16);
    device const uint4 *q4 = (device const uint4 *) (b + 48 + (j >> 1) * 32);
    const uint4 qa = q4[0], qb = q4[1], ha = qh4[0], hb = qh4[1];
    const uint qw[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
    const uint hw[8] = {ha.x, ha.y, ha.z, ha.w, hb.x, hb.y, hb.z, hb.w};
    const uint sh = (j & 1) * 4;
    float s = 0.f;
    for (int i = 0; i < 8; ++i) {
        const uint v = ((qw[i] >> sh) & 0x0F0F0F0Fu) | (((hw[i] >> j) & 0x01010101u) << 4);
        s += dot(float4(as_type<uchar4>(v)), xv[i]);
    }
    return d * sc * s - dmin * m * sx;
}
// dot32_q5w as a Q (the union kernels' gemv_q5w / gemv_guq5w rows)
struct DqQ5W {
    static float dot32(device const uchar *row, uint u, thread const float4 *xv, float sx) {
        return dot32_q5w(row, u, xv, sx);
    }
};
// ---- MTP 段 6: the multi-column kernels dequantize a unit once and use it for every column.  Ld<Q>::load reads and
//      unpacks the unit's 32 weights (and its scales); Ld<Q>::dotw(w, xv, sx) is the rest of Q::dot32, op for op (the
//      same integers as float, the same dot order, the same scale expression), so each column's bits are dot32's.
// ...only up to DQ_SHARE_NC columns: at nc = 2 (the MTP verify) the iteration is 0.58 ms less, at nc = 8 (prefill) the
//    p4k prefill was 5% slower (8 columns of sums, the unit and the column's x live at once), so 8 keeps the old order
//    (a column's x once, dot32 a row).  Q6_K keeps the old order at every NC: the head (248320 rows, NR rows sharing
//    the x loads) was 1.0 ms slower with the unit shared.
#define DQ_SHARE_NC 4
struct U32 {
    float4 w[8];
    float d, sc, dmin, m;
};
template <typename Q> struct Ld;
template <> struct Ld<DqF32> {
    static U32 load(device const uchar *row, uint u) {
        U32 r;
        device const float4 *w = (device const float4 *) row + u * 8;
        for (int i = 0; i < 8; ++i) r.w[i] = w[i];
        return r;
    }
    static float dotw(thread const U32 &w, thread const float4 *xv, float) {
        float s = 0.f;
        for (int i = 0; i < 8; ++i) s += dot(w.w[i], xv[i]);
        return s;
    }
};
template <> struct Ld<DqF16> {
    static U32 load(device const uchar *row, uint u) {
        U32 r;
        device const half4 *w = (device const half4 *) row + u * 8;
        for (int i = 0; i < 8; ++i) r.w[i] = float4(w[i]);
        return r;
    }
    static float dotw(thread const U32 &w, thread const float4 *xv, float) {
        float s = 0.f;
        for (int i = 0; i < 8; ++i) s += dot(w.w[i], xv[i]);
        return s;
    }
};
template <> struct Ld<DqBF16> {
    static U32 load(device const uchar *row, uint u) {
        U32 r;
        device const ushort4 *w = (device const ushort4 *) row + u * 8;
        for (int i = 0; i < 8; ++i) r.w[i] = as_type<float4>(uint4(w[i]) << 16);
        return r;
    }
    static float dotw(thread const U32 &w, thread const float4 *xv, float) {
        float s = 0.f;
        for (int i = 0; i < 8; ++i) s += dot(w.w[i], xv[i]);
        return s;
    }
};
template <> struct Ld<DqQ8_0> {
    static U32 load(device const uchar *row, uint u) {
        U32 r;
        device const uchar *b = row + u * 34;
        r.d = (float) *(device const half *) b;
        device const char *q = (device const char *) (b + 2);
        for (int i = 0; i < 8; ++i) r.w[i] = float4(q[4 * i], q[4 * i + 1], q[4 * i + 2], q[4 * i + 3]);
        return r;
    }
    static float dotw(thread const U32 &w, thread const float4 *xv, float) {
        float s = 0.f;
        for (int i = 0; i < 8; ++i) s += dot(w.w[i], xv[i]);
        return w.d * s;
    }
};
// the K-quants' tail: d sc s - dmin m sx
static inline float dotw_k(thread const U32 &w, thread const float4 *xv, float sx) {
    float s = 0.f;
    for (int i = 0; i < 8; ++i) s += dot(w.w[i], xv[i]);
    return w.d * w.sc * s - w.dmin * w.m * sx;
}
template <> struct Ld<DqQ4_K> {
    static U32 load(device const uchar *row, uint u) {
        U32 r;
        const uint j = u & 7;
        device const uchar *b = row + (u >> 3) * 144;
        r.d = (float) *(device const half *) b;
        r.dmin = (float) *(device const half *) (b + 2);
        scale_min_k4(j, b + 4, r.sc, r.m);
        device const uchar *q = b + 16 + (j >> 1) * 32;
        const uint sh = (j & 1) * 4;
        for (int i = 0; i < 8; ++i)
            r.w[i] = float4((q[4 * i] >> sh) & 15, (q[4 * i + 1] >> sh) & 15, (q[4 * i + 2] >> sh) & 15,
                            (q[4 * i + 3] >> sh) & 15);
        return r;
    }
    static float dotw(thread const U32 &w, thread const float4 *xv, float sx) { return dotw_k(w, xv, sx); }
};
template <> struct Ld<DqQ5_K> {
    static U32 load(device const uchar *row, uint u) {
        U32 r;
        const uint j = u & 7;
        device const uchar *b = row + (u >> 3) * 176;
        r.d = (float) *(device const half *) b;
        r.dmin = (float) *(device const half *) (b + 2);
        scale_min_k4(j, b + 4, r.sc, r.m);
        device const uchar *qh = b + 16;
        device const uchar *q = b + 48 + (j >> 1) * 32;
        const uint sh = (j & 1) * 4;
        for (int i = 0; i < 8; ++i) {
            float4 v;
            for (int k = 0; k < 4; ++k) {
                const uint l = 4 * i + k;
                v[k] = (float) (((q[l] >> sh) & 15) + (((qh[l] >> j) & 1) << 4));
            }
            r.w[i] = v;
        }
        return r;
    }
    static float dotw(thread const U32 &w, thread const float4 *xv, float sx) { return dotw_k(w, xv, sx); }
};
template <> struct Ld<DqQ5W> {
    static U32 load(device const uchar *row, uint u) {
        U32 r;
        const uint j = u & 7;
        device const uchar *b = row + (u >> 3) * 176;
        r.d = (float) *(device const half *) b;
        r.dmin = (float) *(device const half *) (b + 2);
        scale_min_k4(j, b + 4, r.sc, r.m);
        device const uint4 *qh4 = (device const uint4 *) (b + 16);
        device const uint4 *q4 = (device const uint4 *) (b + 48 + (j >> 1) * 32);
        const uint4 qa = q4[0], qb = q4[1], ha = qh4[0], hb = qh4[1];
        const uint qw[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
        const uint hw[8] = {ha.x, ha.y, ha.z, ha.w, hb.x, hb.y, hb.z, hb.w};
        const uint sh = (j & 1) * 4;
        for (int i = 0; i < 8; ++i) {
            const uint v = ((qw[i] >> sh) & 0x0F0F0F0Fu) | (((hw[i] >> j) & 0x01010101u) << 4);
            r.w[i] = float4(as_type<uchar4>(v));
        }
        return r;
    }
    static float dotw(thread const U32 &w, thread const float4 *xv, float sx) { return dotw_k(w, xv, sx); }
};
// MLX affine: the unit's 32 integers as float in DqA::dot32's order (4 bit: a word's low then high 4 values; 8 bit: a
// word's 4; 6 bit: 16 values in 3 words, twice), sc and bias in d and m; dotw: the same 8 dots in order, sc s + bi sx
template <int BITS, int G> struct Ld<DqA<BITS, G>> {
    static U32 load(device const uchar *row, uint u) {
        U32 r;
        device const uchar *b = row + (u * 32 / G) * (4 + G * BITS / 8);
        r.d = bf16f(*(device const ushort *) b);
        r.m = bf16f(*(device const ushort *) (b + 2));
        device const uint *q = (device const uint *) (b + 4) + (u * 32 % G) * BITS / 32;
        if (BITS == 4) {
            for (int i = 0; i < 4; ++i) {
                const uint w = q[i];
                r.w[2 * i] = float4(w & 15, (w >> 4) & 15, (w >> 8) & 15, (w >> 12) & 15);
                r.w[2 * i + 1] = float4((w >> 16) & 15, (w >> 20) & 15, (w >> 24) & 15, w >> 28);
            }
        } else if (BITS == 8) {
            for (int i = 0; i < 8; ++i) {
                const uint w = q[i];
                r.w[i] = float4(w & 255, (w >> 8) & 255, (w >> 16) & 255, w >> 24);
            }
        } else {
            for (int h = 0; h < 2; ++h) {
                const uint w0 = q[3 * h], w1 = q[3 * h + 1], w2 = q[3 * h + 2];
                r.w[4 * h] = float4(w0 & 63, (w0 >> 6) & 63, (w0 >> 12) & 63, (w0 >> 18) & 63);
                r.w[4 * h + 1] = float4((w0 >> 24) & 63, (w0 >> 30) | ((w1 & 15) << 2), (w1 >> 4) & 63, (w1 >> 10) & 63);
                r.w[4 * h + 2] = float4((w1 >> 16) & 63, (w1 >> 22) & 63, (w1 >> 28) | ((w2 & 3) << 4), (w2 >> 2) & 63);
                r.w[4 * h + 3] = float4((w2 >> 8) & 63, (w2 >> 14) & 63, (w2 >> 20) & 63, w2 >> 26);
            }
        }
        return r;
    }
    static float dotw(thread const U32 &w, thread const float4 *xv, float sx) {
        float s = 0.f;
        for (int i = 0; i < 8; ++i) s += dot(w.w[i], xv[i]);
        return w.d * s + w.m * sx;
    }
};
// dot32_q8w's unit (the hc GEMVs)
static inline U32 load_q8w(device const uchar *row, uint u) {
    U32 r;
    device const uchar *b = row + u * 34;
    r.d = (float) *(device const half *) b;
    device const ushort *q = (device const ushort *) (b + 2);
    for (int i = 0; i < 8; ++i) {
        const char4 c = as_type<char4>((uint) q[2 * i] | ((uint) q[2 * i + 1] << 16));
        r.w[i] = float4((float) c.x, (float) c.y, (float) c.z, (float) c.w);
    }
    return r;
}
static inline float dotw_q8w(thread const U32 &w, thread const float4 *xv) {
    float s = 0.f;
    for (int i = 0; i < 8; ++i) s += dot(w.w[i], xv[i]);
    return w.d * s;
}
// a column's unit of x and its sum (the one-column kernels' xv / sx)
static inline float load_x(device const float *x, thread float4 *xv) {
    device const float4 *xp = (device const float4 *) x;
    float sx = 0.f;
    for (int i = 0; i < 8; ++i) {
        xv[i] = xp[i];
        sx += sum4(xv[i]);
    }
    return sx;
}
static inline uint ld4(device const uchar *p) {      // 2-byte aligned (blocks are 210 bytes)
    device const ushort *s = (device const ushort *) p;
    return (uint) s[0] | ((uint) s[1] << 16);
}

template <int NR, int NSG>
kernel void gemv_q5w(device const uchar *W [[buffer(0)]], device const float *x [[buffer(1)]],
                     device float *y [[buffer(2)]], constant GemvArgs &a [[buffer(3)]],
                     device const int *ids [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
                     ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint b = tg.y;
    const uint e = a.use_ids ? (uint) ids[b] : b;
    W += (uint64_t) e * a.w_bstride;
    x += b * a.x_bstride;
    y += b * a.y_bstride;
    const uint r0 = (tg.x * NSG + sg) * NR;
    const uint nu = a.K / 32;
    float acc[NR];
    for (int r = 0; r < NR; ++r) acc[r] = 0.f;
    for (uint u = lane; u < nu; u += 32) {
        float4 xv[8];
        device const float4 *xp = (device const float4 *) (x + u * 32);
        float sx = 0.f;
        for (int i = 0; i < 8; ++i) {
            xv[i] = xp[i];
            sx += sum4(xv[i]);
        }
        for (int r = 0; r < NR; ++r)
            if (r0 + r < a.M) acc[r] += dot32_q5w(W + (uint64_t) (r0 + r) * a.row_bytes, u, xv, sx);
    }
    for (int r = 0; r < NR; ++r) {
        const float s = simd_sum(acc[r]);
        if (lane == 0 && r0 + r < a.M) y[r0 + r] = s;
    }
}
#define GEMV_Q5W_INST(name, NR, NSG)                                                                              \
    template [[host_name(name)]] kernel void gemv_q5w<NR, NSG>(                                                   \
        device const uchar *W [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]], \
        constant GemvArgs &a [[buffer(3)]], device const int *ids [[buffer(4)]],                                  \
        uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],                  \
        ushort lane [[thread_index_in_simdgroup]]);
GEMV_Q5W_INST("gemv_q5w_r2s4", 2, 4)
GEMV_Q5W_INST("gemv_q5w_r4s4", 4, 4)
GEMV_Q5W_INST("gemv_q5w_r1s4", 1, 4)

// ---- the experts' gate and up for Q5_K (gemv_gu_q5_k's rows and sums, the blocks read by dot32_q5w): NR gate rows and
//      NR up rows a simdgroup, act = silu(g) u
template <int NR, int NSG>
kernel void gemv_guq5w(device const uchar *Wg [[buffer(0)]], device const float *x [[buffer(1)]],
                       device float *act [[buffer(2)]], constant GemvArgs &a [[buffer(3)]],
                       device const int *ids [[buffer(4)]], device const uchar *Wu [[buffer(5)]],
                       uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]]) {
    const uint b = tg.y;
    const uint e = a.use_ids ? (uint) ids[b] : b;
    Wg += (uint64_t) e * a.w_bstride;
    Wu += (uint64_t) e * a.w_bstride;
    x += b * a.x_bstride;
    act += b * a.y_bstride;
    const uint r0 = (tg.x * NSG + sg) * NR;
    const uint nu = a.K / 32;
    float ag[NR], au[NR];
    for (int r = 0; r < NR; ++r) ag[r] = au[r] = 0.f;
    for (uint u = lane; u < nu; u += 32) {
        float4 xv[8];
        device const float4 *xp = (device const float4 *) (x + u * 32);
        float sx = 0.f;
        for (int i = 0; i < 8; ++i) {
            xv[i] = xp[i];
            sx += sum4(xv[i]);
        }
        for (int r = 0; r < NR; ++r)
            if (r0 + r < a.M) {
                ag[r] += dot32_q5w(Wg + (uint64_t) (r0 + r) * a.row_bytes, u, xv, sx);
                au[r] += dot32_q5w(Wu + (uint64_t) (r0 + r) * a.row_bytes, u, xv, sx);
            }
    }
    for (int r = 0; r < NR; ++r) {
        const float g = simd_sum(ag[r]), v = simd_sum(au[r]);
        if (lane == 0 && r0 + r < a.M) act[r0 + r] = silu_f(g) * v;
    }
}
#define GUQ5W_INST(name, NR, NSG)                                                                                 \
    template [[host_name(name)]] kernel void gemv_guq5w<NR, NSG>(                                                 \
        device const uchar *Wg [[buffer(0)]], device const float *x [[buffer(1)]], device float *act [[buffer(2)]], \
        constant GemvArgs &a [[buffer(3)]], device const int *ids [[buffer(4)]], device const uchar *Wu [[buffer(5)]], \
        uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],                  \
        ushort lane [[thread_index_in_simdgroup]]);
GUQ5W_INST("gemv_guq5w_r2s4", 2, 4)
GUQ5W_INST("gemv_guq5w_r1s4", 1, 4)
GUQ5W_INST("gemv_guq5w_r4s4", 4, 4)
GUQ5W_INST("gemv_guq5w_r1s2", 1, 2)


// ---- hc_up with 8 lanes an i: K = nlo <= 256 is at most 8 units, so hc_up_t leaves 24 lanes of 32 empty.  Here a
//      simdgroup takes 4 i (lanes 8q..8q+7 for i_q), lane 8q + u the unit u; the 8 sums are added in the order
//      simd_sum adds them when the other 24 lanes are 0: xor 1, 2, 4 (the unit test hc_up8 checks the bits against
//      hc_up_q8_0; the order xor 4, 2, 1 does not match).  NSG simdgroups a threadgroup.
template <int NSG>
kernel void hc_up8(device const uchar *W [[buffer(0)]], device const float *t [[buffer(1)]],
                   device const float *xn [[buffer(2)]], device float *x [[buffer(3)]], device float *inj [[buffer(4)]],
                   constant HcUpArgs &a [[buffer(5)]], uint tg [[threadgroup_position_in_grid]],
                   ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                   ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float lo[256];
    const float hc = (float) a.hc;
    for (uint j = tid; j < a.nlo; j += 32 * NSG) lo[j] = silu_f(t[j] / hc);
    if (tg == 0 && a.has_inject && tid < a.hc) inj[tid] = 2.0f * sigm(t[a.nlo + tid] / hc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint q = lane / 8, u = lane % 8;
    const uint i = (tg * NSG + sg) * 4 + q;
    const uint nu = a.nlo / 32;
    float acc[HC_MAX];
    for (int c = 0; c < HC_MAX; ++c) acc[c] = 0.f;
    if (u < nu && i < a.E) {
        float4 xv[8];
        threadgroup const float4 *xp = (threadgroup const float4 *) (lo + u * 32);
        for (int k = 0; k < 8; ++k) xv[k] = xp[k];
        for (uint c = 0; c < a.hc; ++c) acc[c] = 0.f + dot32_q8w(W + (uint64_t) (c * a.E + i) * a.row_bytes, u, xv);
    }
    float s = 0.f;
    for (uint c = 0; c < a.hc; ++c) {
        float v = acc[c];
        v += simd_shuffle_xor(v, 1);
        v += simd_shuffle_xor(v, 2);
        v += simd_shuffle_xor(v, 4);
        if (i < a.E) s += sigm(v) * xn[c * a.E + i];
    }
    if (u == 0 && i < a.E) x[i] = s / hc;
}
#define HC_UP8_INST(name, NSG)                                                                                     \
    template [[host_name(name)]] kernel void hc_up8<NSG>(                                                     \
        device const uchar *W [[buffer(0)]], device const float *t [[buffer(1)]], device const float *xn [[buffer(2)]], \
        device float *x [[buffer(3)]], device float *inj [[buffer(4)]], constant HcUpArgs &a [[buffer(5)]],        \
        uint tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],                       \
        ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]);
HC_UP8_INST("hc_up8_a4", 4)
HC_UP8_INST("hc_up8_a2", 2)

// ---- the hc GEMVs of an MLX model (affine Q): gemv_q8w's and hc_up8's spread of the work with gemv_t's row sums.
//      gemv_r1_t: one row a 32-thread threadgroup (8192 -> 260: 260 threadgroups instead of 33); the row's sum is
//      gemv_t<Q>'s (lane u takes units u, u + 32, ..., Q::dot32 with the same sx, one simd_sum), so the same bits.
//      hc_up8_t: hc_up8 with Q::dot32 (and its sx): the same bits as hc_lo + gemv_t<Q> + hc_combine.
template <typename Q>
kernel void gemv_r1_t(device const uchar *W [[buffer(0)]], device const float *x [[buffer(1)]],
                      device float *y [[buffer(2)]], constant GemvArgs &a [[buffer(3)]],
                      uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint r = tg.x;
    const uint nu = a.K / 32;
    device const uchar *row = W + (uint64_t) r * a.row_bytes;
    float acc = 0.f;
    for (uint u = lane; u < nu; u += 32) {
        float4 xv[8];
        device const float4 *xp = (device const float4 *) (x + u * 32);
        float sx = 0.f;
        for (int i = 0; i < 8; ++i) {
            xv[i] = xp[i];
            sx += sum4(xv[i]);
        }
        acc += Q::dot32(row, u, xv, sx);
    }
    const float s = simd_sum(acc);
    if (lane == 0 && r < a.M) y[r] = s;
}
template <typename Q, int NSG>
kernel void hc_up8_t(device const uchar *W [[buffer(0)]], device const float *t [[buffer(1)]],
                     device const float *xn [[buffer(2)]], device float *x [[buffer(3)]], device float *inj [[buffer(4)]],
                     constant HcUpArgs &a [[buffer(5)]], uint tg [[threadgroup_position_in_grid]],
                     ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                     ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float lo[256];
    const float hc = (float) a.hc;
    for (uint j = tid; j < a.nlo; j += 32 * NSG) lo[j] = silu_f(t[j] / hc);
    if (tg == 0 && a.has_inject && tid < a.hc) inj[tid] = 2.0f * sigm(t[a.nlo + tid] / hc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint q = lane / 8, u = lane % 8;
    const uint i = (tg * NSG + sg) * 4 + q;
    const uint nu = a.nlo / 32;
    float acc[HC_MAX];
    for (int c = 0; c < HC_MAX; ++c) acc[c] = 0.f;
    if (u < nu && i < a.E) {
        float4 xv[8];
        threadgroup const float4 *xp = (threadgroup const float4 *) (lo + u * 32);
        float sx = 0.f;
        for (int k = 0; k < 8; ++k) {
            xv[k] = xp[k];
            sx += sum4(xv[k]);
        }
        for (uint c = 0; c < a.hc; ++c) acc[c] = 0.f + Q::dot32(W + (uint64_t) (c * a.E + i) * a.row_bytes, u, xv, sx);
    }
    float s = 0.f;
    for (uint c = 0; c < a.hc; ++c) {
        float v = acc[c];
        v += simd_shuffle_xor(v, 1);
        v += simd_shuffle_xor(v, 2);
        v += simd_shuffle_xor(v, 4);
        if (i < a.E) s += sigm(v) * xn[c * a.E + i];
    }
    if (u == 0 && i < a.E) x[i] = s / hc;
}
#define HC_AFF_INST(nm, Q)                                                                                          \
    template [[host_name("gemv_r1_" nm)]] kernel void gemv_r1_t<Q>(                                                 \
        device const uchar *W [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]],   \
        constant GemvArgs &a [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]],                              \
        ushort lane [[thread_index_in_simdgroup]]);                                                                 \
    template [[host_name("hc_up8_" nm)]] kernel void hc_up8_t<Q, 4>(                                                \
        device const uchar *W [[buffer(0)]], device const float *t [[buffer(1)]], device const float *xn [[buffer(2)]], \
        device float *x [[buffer(3)]], device float *inj [[buffer(4)]], constant HcUpArgs &a [[buffer(5)]],        \
        uint tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],                       \
        ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]);
HC_AFF_INST("a4g64", DqA4G64)
HC_AFF_INST("a6g64", DqA6G64)
HC_AFF_INST("a8g64", DqA8G64)
HC_AFF_INST("a8g128", DqA8G128)
HC_AFF_INST("a4g32", DqA4G32)

// ---- Q6_K, step 2: ggml's layout of the work.  16 lanes a super-block (lane pair ix takes every other super-block),
//      a lane 4 consecutive bytes of ql / ql+32 / qh = 16 weights at x[128 ip + l0 + {0, 32, 64, 96} + 0..3],
//      unpacked 4 at a time (SWAR); the -32 folded into the x sums.  NR rows a simdgroup share the x loads.

template <int NR, int NSG>
kernel void gemv_q6k_t(device const uchar *W [[buffer(0)]], device const float *x [[buffer(1)]],
                       device float *y [[buffer(2)]], constant GemvArgs &a [[buffer(3)]],
                       device const int *ids [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
                       ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint b = tg.y;
    const uint e = a.use_ids ? (uint) ids[b] : b;
    W += (uint64_t) e * a.w_bstride;
    x += b * a.x_bstride;
    y += b * a.y_bstride;
    const uint r0 = (tg.x * NSG + sg) * NR;
    const uint nb = a.K / 256;
    const uint tid = lane / 2, ix = lane % 2, ip = tid / 8, l0 = 4 * (tid % 8);
    const uint is = 8 * ip + l0 / 16;
    float acc[NR];
    for (int r = 0; r < NR; ++r) acc[r] = 0.f;
    device const uchar *rows[NR];
    for (int r = 0; r < NR; ++r) rows[r] = W + (uint64_t) min(r0 + r, a.M - 1) * a.row_bytes;
    for (uint i = ix; i < nb; i += 2) {
        device const float4 *xp = (device const float4 *) (x + i * 256 + 128 * ip + l0);
        const float4 y0 = xp[0], y1 = xp[8], y2 = xp[16], y3 = xp[24];
        const float s0 = sum4(y0), s1 = sum4(y1), s2 = sum4(y2), s3 = sum4(y3);
        for (int r = 0; r < NR; ++r) {
            device const uchar *blk = rows[r] + i * 210;
            const uint q1 = ld4(blk + 64 * ip + l0), q2 = ld4(blk + 64 * ip + l0 + 32);
            const uint qh = ld4(blk + 128 + 32 * ip + l0);
            device const char *sc = (device const char *) (blk + 192 + is);
            const float d = (float) *(device const half *) (blk + 208);
            const uint A = (q1 & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4);
            const uint B = (q2 & 0x0F0F0F0Fu) | ((qh & 0x0C0C0C0Cu) << 2);
            const uint C = ((q1 >> 4) & 0x0F0F0F0Fu) | (qh & 0x30303030u);
            const uint D = ((q2 >> 4) & 0x0F0F0F0Fu) | ((qh & 0xC0C0C0C0u) >> 2);
            const float t0 = dot(y0, float4(as_type<uchar4>(A))) - 32.f * s0;
            const float t1 = dot(y1, float4(as_type<uchar4>(B))) - 32.f * s1;
            const float t2 = dot(y2, float4(as_type<uchar4>(C))) - 32.f * s2;
            const float t3 = dot(y3, float4(as_type<uchar4>(D))) - 32.f * s3;
            acc[r] += d * (((float) sc[0] * t0 + (float) sc[2] * t1) + ((float) sc[4] * t2 + (float) sc[6] * t3));
        }
    }
    for (int r = 0; r < NR; ++r) {
        const float s = simd_sum(acc[r]);
        if (lane == 0 && r0 + r < a.M) y[r0 + r] = s;
    }
}

// NR 2 x NSG 4 (= GEMV_NR x GEMV_NSG: the dispatch is the generic one).  Output 2048 -> 248320 on M3 Max:
// 1.04 ms, 403 GB/s (v0 1.31 ms, 318 GB/s; r1s2 355, r2s2 399, r4s2 397, r4s4 394, r1s8 390, r2s8 402)
template [[host_name("gemv_q6_k")]] kernel void gemv_q6k_t<GEMV_NR, GEMV_NSG>(
    device const uchar *W [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]],
    constant GemvArgs &a [[buffer(3)]], device const int *ids [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]);

// ---- MTP 段 4: NC columns (tokens) through one weight read.  Each column's row sum is the one-column kernel's: the
//      same lanes, units, unit dots (the same dot32 on the column's x) and simd_sum, so each column's bits equal the
//      one-column kernel's; the weight bytes come from memory once (a column after the first reads them from cache).
//      Columns: x + c x_bstride, y + c y_bstride (floats).  NC is a template parameter (instantiated 2, 3, 4, 8).
template <typename Q, int NC>
kernel void gemv_nc(device const uchar *W [[buffer(0)]], device const float *x [[buffer(1)]],
                    device float *y [[buffer(2)]], constant GemvArgs &a [[buffer(3)]],
                    uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                    ushort lane [[thread_index_in_simdgroup]]) {
    const uint r0 = (tg.x * GEMV_NSG + sg) * GEMV_NR;
    const uint nu = a.K / 32;
    float acc[NC][GEMV_NR];
    for (int c = 0; c < NC; ++c)
        for (int r = 0; r < GEMV_NR; ++r) acc[c][r] = 0.f;
    // 段 4: a6g64 (the MLX head, 2048x248320) takes the old order at every NC: c2 1285 us vs 1658 us with the shared
    // unpack (M3 Max microbench); a 6-bit unit unpacked once and held for the columns costs more registers than it saves
    if (NC <= DQ_SHARE_NC && !metal::is_same_v<Q, DqA6G64>) {
        for (uint u = lane; u < nu; u += 32)
            for (int r = 0; r < GEMV_NR; ++r) {
                if (r0 + r >= a.M) continue;
                const U32 w = Ld<Q>::load(W + (uint64_t) (r0 + r) * a.row_bytes, u);
                for (int c = 0; c < NC; ++c) {
                    float4 xv[8];
                    const float sx = load_x(x + c * a.x_bstride + u * 32, xv);
                    acc[c][r] += Ld<Q>::dotw(w, xv, sx);
                }
            }
    } else {
        for (uint u = lane; u < nu; u += 32) {
            for (int c = 0; c < NC; ++c) {
                float4 xv[8];
                device const float4 *xp = (device const float4 *) (x + c * a.x_bstride + u * 32);
                float sx = 0.f;
                for (int i = 0; i < 8; ++i) {
                    xv[i] = xp[i];
                    sx += sum4(xv[i]);
                }
                for (int r = 0; r < GEMV_NR; ++r)
                    if (r0 + r < a.M) acc[c][r] += Q::dot32(W + (uint64_t) (r0 + r) * a.row_bytes, u, xv, sx);
            }
        }
    }
    for (int c = 0; c < NC; ++c)
        for (int r = 0; r < GEMV_NR; ++r) {
            const float s = simd_sum(acc[c][r]);
            if (lane == 0 && r0 + r < a.M) y[c * a.y_bstride + r0 + r] = s;
        }
}
#define GEMV_NC_INST(name, Q, NC)                                                                                 \
    template [[host_name(name)]] kernel void gemv_nc<Q, NC>(                                                      \
        device const uchar *W [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]], \
        constant GemvArgs &a [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]],                            \
        ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]);
#define GEMV_NC_ALL(t, Q)                                                                                         \
    GEMV_NC_INST("gemv_" t "_c2", Q, 2) GEMV_NC_INST("gemv_" t "_c3", Q, 3) GEMV_NC_INST("gemv_" t "_c4", Q, 4)  \
    GEMV_NC_INST("gemv_" t "_c8", Q, 8)
GEMV_NC_ALL("f32", DqF32)
GEMV_NC_ALL("f16", DqF16)
GEMV_NC_ALL("bf16", DqBF16)
GEMV_NC_ALL("q8_0", DqQ8_0)
GEMV_NC_ALL("a4g64", DqA4G64)
GEMV_NC_ALL("a6g64", DqA6G64)
GEMV_NC_ALL("a8g64", DqA8G64)
GEMV_NC_ALL("a8g128", DqA8G128)
GEMV_NC_ALL("a4g32", DqA4G32)

// the router and the shared expert's gate (gemv_rg_t's rows), NC columns; y2 + c a.pad
template <typename Q, int NC>
kernel void gemv_rg_nc(device const uchar *W [[buffer(0)]], device const float *x [[buffer(1)]],
                       device float *y [[buffer(2)]], constant GemvArgs &a [[buffer(3)]],
                       device const uchar *W2 [[buffer(5)]], device float *y2 [[buffer(6)]],
                       uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]]) {
    const uint r0 = (tg.x * GEMV_NSG + sg) * GEMV_NR;
    const uint nu = a.K / 32;
    float acc[NC][GEMV_NR];
    for (int c = 0; c < NC; ++c)
        for (int r = 0; r < GEMV_NR; ++r) acc[c][r] = 0.f;
    if (NC <= DQ_SHARE_NC) {
        for (uint u = lane; u < nu; u += 32)
            for (int r = 0; r < GEMV_NR; ++r) {
                const uint row = r0 + r;
                if (row > a.M) continue;
                const U32 w = Ld<Q>::load(row < a.M ? W + (uint64_t) row * a.row_bytes : W2, u);
                for (int c = 0; c < NC; ++c) {
                    float4 xv[8];
                    const float sx = load_x(x + c * a.x_bstride + u * 32, xv);
                    acc[c][r] += Ld<Q>::dotw(w, xv, sx);
                }
            }
    } else {
        for (uint u = lane; u < nu; u += 32) {
            for (int c = 0; c < NC; ++c) {
                float4 xv[8];
                device const float4 *xp = (device const float4 *) (x + c * a.x_bstride + u * 32);
                float sx = 0.f;
                for (int i = 0; i < 8; ++i) {
                    xv[i] = xp[i];
                    sx += sum4(xv[i]);
                }
                for (int r = 0; r < GEMV_NR; ++r) {
                    const uint row = r0 + r;
                    if (row < a.M) acc[c][r] += Q::dot32(W + (uint64_t) row * a.row_bytes, u, xv, sx);
                    else if (row == a.M) acc[c][r] += Q::dot32(W2, u, xv, sx);
                }
            }
        }
    }
    for (int c = 0; c < NC; ++c)
        for (int r = 0; r < GEMV_NR; ++r) {
            const float s = simd_sum(acc[c][r]);
            const uint row = r0 + r;
            if (lane == 0 && row < a.M) y[c * a.y_bstride + row] = s;
            else if (lane == 0 && row == a.M) y2[c * a.pad] = s;
        }
}
#define GEMV_RG_NC_INST(name, Q, NC)                                                                              \
    template [[host_name(name)]] kernel void gemv_rg_nc<Q, NC>(                                                   \
        device const uchar *W [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]], \
        constant GemvArgs &a [[buffer(3)]], device const uchar *W2 [[buffer(5)]], device float *y2 [[buffer(6)]], \
        uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],                  \
        ushort lane [[thread_index_in_simdgroup]]);
#define GEMV_RG_NC_ALL(t, Q)                                                                                      \
    GEMV_RG_NC_INST("gemv_rg_" t "_c2", Q, 2) GEMV_RG_NC_INST("gemv_rg_" t "_c3", Q, 3)                         \
    GEMV_RG_NC_INST("gemv_rg_" t "_c4", Q, 4) GEMV_RG_NC_INST("gemv_rg_" t "_c8", Q, 8)
GEMV_RG_NC_ALL("f32", DqF32)
GEMV_RG_NC_ALL("f16", DqF16)
GEMV_RG_NC_ALL("bf16", DqBF16)
GEMV_RG_NC_ALL("q8_0", DqQ8_0)
GEMV_RG_NC_ALL("a4g64", DqA4G64)
GEMV_RG_NC_ALL("a6g64", DqA6G64)
GEMV_RG_NC_ALL("a8g64", DqA8G64)
GEMV_RG_NC_ALL("a8g128", DqA8G128)
GEMV_RG_NC_ALL("a4g32", DqA4G32)

// gate + up + SwiGLU (gemv_gu_t's rows, one matrix: the shared expert), NC columns
template <typename Q, int NC>
kernel void gemv_gu_nc(device const uchar *Wg [[buffer(0)]], device const float *x [[buffer(1)]],
                       device float *act [[buffer(2)]], constant GemvArgs &a [[buffer(3)]],
                       device const uchar *Wu [[buffer(5)]], uint3 tg [[threadgroup_position_in_grid]],
                       ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint r0 = (tg.x * GEMV_NSG + sg) * GEMV_NR;
    const uint nu = a.K / 32;
    float ag[NC][GEMV_NR], au[NC][GEMV_NR];
    for (int c = 0; c < NC; ++c)
        for (int r = 0; r < GEMV_NR; ++r) ag[c][r] = au[c][r] = 0.f;
    if (NC <= DQ_SHARE_NC) {
        for (uint u = lane; u < nu; u += 32)
            for (int r = 0; r < GEMV_NR; ++r) {
                if (r0 + r >= a.M) continue;
                const U32 wg = Ld<Q>::load(Wg + (uint64_t) (r0 + r) * a.row_bytes, u);
                for (int c = 0; c < NC; ++c) {
                    float4 xv[8];
                    const float sx = load_x(x + c * a.x_bstride + u * 32, xv);
                    ag[c][r] += Ld<Q>::dotw(wg, xv, sx);
                }
                const U32 wu = Ld<Q>::load(Wu + (uint64_t) (r0 + r) * a.row_bytes, u);
                for (int c = 0; c < NC; ++c) {
                    float4 xv[8];
                    const float sx = load_x(x + c * a.x_bstride + u * 32, xv);
                    au[c][r] += Ld<Q>::dotw(wu, xv, sx);
                }
            }
    } else {
        for (uint u = lane; u < nu; u += 32) {
            for (int c = 0; c < NC; ++c) {
                float4 xv[8];
                device const float4 *xp = (device const float4 *) (x + c * a.x_bstride + u * 32);
                float sx = 0.f;
                for (int i = 0; i < 8; ++i) {
                    xv[i] = xp[i];
                    sx += sum4(xv[i]);
                }
                for (int r = 0; r < GEMV_NR; ++r)
                    if (r0 + r < a.M) {
                        ag[c][r] += Q::dot32(Wg + (uint64_t) (r0 + r) * a.row_bytes, u, xv, sx);
                        au[c][r] += Q::dot32(Wu + (uint64_t) (r0 + r) * a.row_bytes, u, xv, sx);
                    }
            }
        }
    }
    for (int c = 0; c < NC; ++c)
        for (int r = 0; r < GEMV_NR; ++r) {
            const float g = simd_sum(ag[c][r]), v = simd_sum(au[c][r]);
            if (lane == 0 && r0 + r < a.M) act[c * a.y_bstride + r0 + r] = silu_f(g) * v;
        }
}
#define GU_NC_INST(name, Q, NC)                                                                                   \
    template [[host_name(name)]] kernel void gemv_gu_nc<Q, NC>(                                                   \
        device const uchar *Wg [[buffer(0)]], device const float *x [[buffer(1)]], device float *act [[buffer(2)]], \
        constant GemvArgs &a [[buffer(3)]], device const uchar *Wu [[buffer(5)]],                                 \
        uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],                  \
        ushort lane [[thread_index_in_simdgroup]]);
#define GU_NC_ALL(t, Q)                                                                                           \
    GU_NC_INST("gemv_gu_" t "_c2", Q, 2) GU_NC_INST("gemv_gu_" t "_c3", Q, 3) GU_NC_INST("gemv_gu_" t "_c4", Q, 4) \
    GU_NC_INST("gemv_gu_" t "_c8", Q, 8)
GU_NC_ALL("q8_0", DqQ8_0)
GU_NC_ALL("q4_k", DqQ4_K)
GU_NC_ALL("q5_k", DqQ5_K)
GU_NC_ALL("a4g64", DqA4G64)
GU_NC_ALL("a6g64", DqA6G64)
GU_NC_ALL("a8g64", DqA8G64)
GU_NC_ALL("a8g128", DqA8G128)
GU_NC_ALL("a4g32", DqA4G32)

// the hc down GEMV (gemv_q8w's rows: a row a 32-thread threadgroup), NC columns
template <int NC>
kernel void gemv_q8w1_nc(device const uchar *W [[buffer(0)]], device const float *x [[buffer(1)]],
                         device float *y [[buffer(2)]], constant GemvArgs &a [[buffer(3)]],
                         uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint r0 = tg.x;
    const uint nu = a.K / 32;
    float acc[NC];
    for (int c = 0; c < NC; ++c) acc[c] = 0.f;
    if (NC <= DQ_SHARE_NC) {
        if (r0 < a.M)
            for (uint u = lane; u < nu; u += 32) {
                const U32 w = load_q8w(W + (uint64_t) r0 * a.row_bytes, u);
                for (int c = 0; c < NC; ++c) {
                    float4 xv[8];
                    device const float4 *xp = (device const float4 *) (x + c * a.x_bstride + u * 32);
                    for (int i = 0; i < 8; ++i) xv[i] = xp[i];
                    acc[c] += dotw_q8w(w, xv);
                }
            }
    } else {
        for (uint u = lane; u < nu; u += 32)
            for (int c = 0; c < NC; ++c) {
                float4 xv[8];
                device const float4 *xp = (device const float4 *) (x + c * a.x_bstride + u * 32);
                for (int i = 0; i < 8; ++i) xv[i] = xp[i];
                if (r0 < a.M) acc[c] += dot32_q8w(W + (uint64_t) r0 * a.row_bytes, u, xv);
            }
    }
    for (int c = 0; c < NC; ++c) {
        const float s = simd_sum(acc[c]);
        if (lane == 0 && r0 < a.M) y[c * a.y_bstride + r0] = s;
    }
}
#define Q8W1_NC_INST(name, NC)                                                                                    \
    template [[host_name(name)]] kernel void gemv_q8w1_nc<NC>(                                                    \
        device const uchar *W [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]], \
        constant GemvArgs &a [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]],                            \
        ushort lane [[thread_index_in_simdgroup]]);
Q8W1_NC_INST("gemv_q8w_r1s1_c2", 2)
Q8W1_NC_INST("gemv_q8w_r1s1_c3", 3)
Q8W1_NC_INST("gemv_q8w_r1s1_c4", 4)
Q8W1_NC_INST("gemv_q8w_r1s1_c8", 8)

// hc_up8, NC columns: t, xn, x, inj of column c at c a.ts, c a.xns, c a.xs, c a.is (floats)
template <int NSG, int NC>
kernel void hc_up8_nc(device const uchar *W [[buffer(0)]], device const float *t [[buffer(1)]],
                      device const float *xn [[buffer(2)]], device float *x [[buffer(3)]], device float *inj [[buffer(4)]],
                      constant HcUpNArgs &a [[buffer(5)]], uint tg [[threadgroup_position_in_grid]],
                      ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                      ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float lo[NC][256];
    const float hc = (float) a.hc;
    for (int c = 0; c < NC; ++c) {
        for (uint j = tid; j < a.nlo; j += 32 * NSG) lo[c][j] = silu_f(t[c * a.ts + j] / hc);
        if (tg == 0 && a.has_inject && tid < a.hc) inj[c * a.is + tid] = 2.0f * sigm(t[c * a.ts + a.nlo + tid] / hc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint q = lane / 8, u = lane % 8;
    const uint i = (tg * NSG + sg) * 4 + q;
    const uint nu = a.nlo / 32;
    for (int c = 0; c < NC; ++c) {
        float acc[HC_MAX];
        for (int s = 0; s < HC_MAX; ++s) acc[s] = 0.f;
        if (u < nu && i < a.E) {
            float4 xv[8];
            threadgroup const float4 *xp = (threadgroup const float4 *) (lo[c] + u * 32);
            for (int k = 0; k < 8; ++k) xv[k] = xp[k];
            for (uint s = 0; s < a.hc; ++s) acc[s] = 0.f + dot32_q8w(W + (uint64_t) (s * a.E + i) * a.row_bytes, u, xv);
        }
        float o = 0.f;
        for (uint s = 0; s < a.hc; ++s) {
            float v = acc[s];
            v += simd_shuffle_xor(v, 1);
            v += simd_shuffle_xor(v, 2);
            v += simd_shuffle_xor(v, 4);
            if (i < a.E) o += sigm(v) * xn[c * a.xns + s * a.E + i];
        }
        if (u == 0 && i < a.E) x[c * a.xs + i] = o / hc;
    }
}
#define HC_UP8_NC_INST(name, NSG, NC)                                                                             \
    template [[host_name(name)]] kernel void hc_up8_nc<NSG, NC>(                                                  \
        device const uchar *W [[buffer(0)]], device const float *t [[buffer(1)]], device const float *xn [[buffer(2)]], \
        device float *x [[buffer(3)]], device float *inj [[buffer(4)]], constant HcUpNArgs &a [[buffer(5)]],       \
        uint tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],                       \
        ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]);
HC_UP8_NC_INST("hc_up8_a4_c2", 4, 2)
HC_UP8_NC_INST("hc_up8_a4_c3", 4, 3)
HC_UP8_NC_INST("hc_up8_a4_c4", 4, 4)
HC_UP8_NC_INST("hc_up8_a4_c8", 4, 8)

// the hc GEMVs of an MLX model (affine Q), NC columns: gemv_r1_t's and hc_up8_t's rows and sums (the same lanes, units,
// unit dots with the column's sx, simd_sum / shuffles), so each column's bits are the one-column kernel's.  Up to
// DQ_SHARE_NC columns a unit is unpacked once (Ld<Q>) and used for every column; above, the old order (Q::dot32).
template <typename Q, int NC>
kernel void gemv_r1_nc(device const uchar *W [[buffer(0)]], device const float *x [[buffer(1)]],
                       device float *y [[buffer(2)]], constant GemvArgs &a [[buffer(3)]],
                       uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint r = tg.x;
    const uint nu = a.K / 32;
    device const uchar *row = W + (uint64_t) r * a.row_bytes;
    float acc[NC];
    for (int c = 0; c < NC; ++c) acc[c] = 0.f;
    for (uint u = lane; u < nu; u += 32) {
        if (NC <= DQ_SHARE_NC) {
            const U32 w = Ld<Q>::load(row, u);
            for (int c = 0; c < NC; ++c) {
                float4 xv[8];
                const float sx = load_x(x + c * a.x_bstride + u * 32, xv);
                acc[c] += Ld<Q>::dotw(w, xv, sx);
            }
        } else {
            for (int c = 0; c < NC; ++c) {
                float4 xv[8];
                const float sx = load_x(x + c * a.x_bstride + u * 32, xv);
                acc[c] += Q::dot32(row, u, xv, sx);
            }
        }
    }
    for (int c = 0; c < NC; ++c) {
        const float s = simd_sum(acc[c]);
        if (lane == 0 && r < a.M) y[c * a.y_bstride + r] = s;
    }
}
template <typename Q, int NSG, int NC>
kernel void hc_up8_aff_nc(device const uchar *W [[buffer(0)]], device const float *t [[buffer(1)]],
                          device const float *xn [[buffer(2)]], device float *x [[buffer(3)]],
                          device float *inj [[buffer(4)]], constant HcUpNArgs &a [[buffer(5)]],
                          uint tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                          ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float lo[NC][256];
    const float hc = (float) a.hc;
    for (int c = 0; c < NC; ++c) {
        for (uint j = tid; j < a.nlo; j += 32 * NSG) lo[c][j] = silu_f(t[c * a.ts + j] / hc);
        if (tg == 0 && a.has_inject && tid < a.hc) inj[c * a.is + tid] = 2.0f * sigm(t[c * a.ts + a.nlo + tid] / hc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint q = lane / 8, u = lane % 8;
    const uint i = (tg * NSG + sg) * 4 + q;
    const uint nu = a.nlo / 32;
    float acc[NC][HC_MAX];
    for (int c = 0; c < NC; ++c)
        for (int s = 0; s < HC_MAX; ++s) acc[c][s] = 0.f;
    if (u < nu && i < a.E) {
        if (NC <= DQ_SHARE_NC) {
            for (uint s = 0; s < a.hc; ++s) {
                const U32 w = Ld<Q>::load(W + (uint64_t) (s * a.E + i) * a.row_bytes, u);
                for (int c = 0; c < NC; ++c) {
                    float4 xv[8];
                    threadgroup const float4 *xp = (threadgroup const float4 *) (lo[c] + u * 32);
                    float sx = 0.f;
                    for (int k = 0; k < 8; ++k) {
                        xv[k] = xp[k];
                        sx += sum4(xv[k]);
                    }
                    acc[c][s] = 0.f + Ld<Q>::dotw(w, xv, sx);
                }
            }
        } else {
            for (int c = 0; c < NC; ++c) {
                float4 xv[8];
                threadgroup const float4 *xp = (threadgroup const float4 *) (lo[c] + u * 32);
                float sx = 0.f;
                for (int k = 0; k < 8; ++k) {
                    xv[k] = xp[k];
                    sx += sum4(xv[k]);
                }
                for (uint s = 0; s < a.hc; ++s)
                    acc[c][s] = 0.f + Q::dot32(W + (uint64_t) (s * a.E + i) * a.row_bytes, u, xv, sx);
            }
        }
    }
    for (int c = 0; c < NC; ++c) {
        float o = 0.f;
        for (uint s = 0; s < a.hc; ++s) {
            float v = acc[c][s];
            v += simd_shuffle_xor(v, 1);
            v += simd_shuffle_xor(v, 2);
            v += simd_shuffle_xor(v, 4);
            if (i < a.E) o += sigm(v) * xn[c * a.xns + s * a.E + i];
        }
        if (u == 0 && i < a.E) x[c * a.xs + i] = o / hc;
    }
}
#define HC_AFF_NC_INST(nm, Q, NC)                                                                                   \
    template [[host_name("gemv_r1_" nm "_c" #NC)]] kernel void gemv_r1_nc<Q, NC>(                                   \
        device const uchar *W [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]],   \
        constant GemvArgs &a [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]],                              \
        ushort lane [[thread_index_in_simdgroup]]);                                                                 \
    template [[host_name("hc_up8_" nm "_c" #NC)]] kernel void hc_up8_aff_nc<Q, 4, NC>(                              \
        device const uchar *W [[buffer(0)]], device const float *t [[buffer(1)]], device const float *xn [[buffer(2)]], \
        device float *x [[buffer(3)]], device float *inj [[buffer(4)]], constant HcUpNArgs &a [[buffer(5)]],       \
        uint tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],                       \
        ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]);
#define HC_AFF_NC_ALL(nm, Q)                                                                                        \
    HC_AFF_NC_INST(nm, Q, 2) HC_AFF_NC_INST(nm, Q, 3) HC_AFF_NC_INST(nm, Q, 4) HC_AFF_NC_INST(nm, Q, 8)
HC_AFF_NC_ALL("a4g64", DqA4G64)
HC_AFF_NC_ALL("a6g64", DqA6G64)
HC_AFF_NC_ALL("a8g64", DqA8G64)
HC_AFF_NC_ALL("a8g128", DqA8G128)
HC_AFF_NC_ALL("a4g32", DqA4G32)

// Q6_K (gemv_q6k_t's work layout and sums), NC columns
template <int NR, int NSG, int NC>
kernel void gemv_q6k_nc(device const uchar *W [[buffer(0)]], device const float *x [[buffer(1)]],
                        device float *y [[buffer(2)]], constant GemvArgs &a [[buffer(3)]],
                        uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]]) {
    const uint r0 = (tg.x * NSG + sg) * NR;
    const uint nb = a.K / 256;
    const uint tid = lane / 2, ix = lane % 2, ip = tid / 8, l0 = 4 * (tid % 8);
    const uint is = 8 * ip + l0 / 16;
    float acc[NC][NR];
    for (int c = 0; c < NC; ++c)
        for (int r = 0; r < NR; ++r) acc[c][r] = 0.f;
    device const uchar *rows[NR];
    for (int r = 0; r < NR; ++r) rows[r] = W + (uint64_t) min(r0 + r, a.M - 1) * a.row_bytes;
    for (uint i = ix; i < nb; i += 2) {
        for (int c = 0; c < NC; ++c) {
            device const float4 *xp = (device const float4 *) (x + c * a.x_bstride + i * 256 + 128 * ip + l0);
            const float4 y0 = xp[0], y1 = xp[8], y2 = xp[16], y3 = xp[24];
            const float s0 = sum4(y0), s1 = sum4(y1), s2 = sum4(y2), s3 = sum4(y3);
            for (int r = 0; r < NR; ++r) {
                device const uchar *blk = rows[r] + i * 210;
                const uint q1 = ld4(blk + 64 * ip + l0), q2 = ld4(blk + 64 * ip + l0 + 32);
                const uint qh = ld4(blk + 128 + 32 * ip + l0);
                device const char *sc = (device const char *) (blk + 192 + is);
                const float d = (float) *(device const half *) (blk + 208);
                const uint A = (q1 & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4);
                const uint B = (q2 & 0x0F0F0F0Fu) | ((qh & 0x0C0C0C0Cu) << 2);
                const uint C = ((q1 >> 4) & 0x0F0F0F0Fu) | (qh & 0x30303030u);
                const uint D = ((q2 >> 4) & 0x0F0F0F0Fu) | ((qh & 0xC0C0C0C0u) >> 2);
                const float t0 = dot(y0, float4(as_type<uchar4>(A))) - 32.f * s0;
                const float t1 = dot(y1, float4(as_type<uchar4>(B))) - 32.f * s1;
                const float t2 = dot(y2, float4(as_type<uchar4>(C))) - 32.f * s2;
                const float t3 = dot(y3, float4(as_type<uchar4>(D))) - 32.f * s3;
                acc[c][r] += d * (((float) sc[0] * t0 + (float) sc[2] * t1) + ((float) sc[4] * t2 + (float) sc[6] * t3));
            }
        }
    }
    for (int c = 0; c < NC; ++c)
        for (int r = 0; r < NR; ++r) {
            const float s = simd_sum(acc[c][r]);
            if (lane == 0 && r0 + r < a.M) y[c * a.y_bstride + r0 + r] = s;
        }
}
#define Q6K_NC_INST(name, NC)                                                                                     \
    template [[host_name(name)]] kernel void gemv_q6k_nc<GEMV_NR, GEMV_NSG, NC>(                                  \
        device const uchar *W [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]], \
        constant GemvArgs &a [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]],                            \
        ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]);
Q6K_NC_INST("gemv_q6_k_c2", 2)
Q6K_NC_INST("gemv_q6_k_c3", 3)
Q6K_NC_INST("gemv_q6_k_c4", 4)
Q6K_NC_INST("gemv_q6_k_c8", 8)

// ---- MTP 段 5: the routed experts of NC columns as their union (un: moe_union's table).  Threadgroup row tg.y takes
//      union expert tg.y (none past un[0]) and computes its rows for every column that chose it: column c, slot j reads
//      x + c xcs + j xss and writes y + c ycs + j yss.  A column's sums are the one-column kernel's (gemv_t / gemv_q5w /
//      gemv_gu_t / gemv_guq5w / gemv_q6k_t with GEMV_NR x GEMV_NSG: the same lanes, units, dot32 and simd_sum), so its
//      bits are the same; the expert's bytes come from memory once.
template <typename Q, int NC>
kernel void gemv_un(device const uchar *W [[buffer(0)]], device const float *x [[buffer(1)]],
                    device float *y [[buffer(2)]], constant UnArgs &a [[buffer(3)]],
                    device const uint *un [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
                    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    if (tg.y >= un[0]) return;
    const uint e = un[1 + tg.y], sl = un[1 + MOE_UMAX + tg.y];
    W += (uint64_t) e * a.w_bstride;
    const uint r0 = (tg.x * GEMV_NSG + sg) * GEMV_NR;
    const uint nu = a.K / 32;
    float acc[NC][GEMV_NR];
    for (int c = 0; c < NC; ++c)
        for (int r = 0; r < GEMV_NR; ++r) acc[c][r] = 0.f;
    if (NC <= DQ_SHARE_NC) {
        for (uint u = lane; u < nu; u += 32)
            for (int r = 0; r < GEMV_NR; ++r) {
                if (r0 + r >= a.M) continue;
                const U32 w = Ld<Q>::load(W + (uint64_t) (r0 + r) * a.row_bytes, u);
                for (int c = 0; c < NC; ++c) {
                    const uint j = (sl >> (4 * c)) & 15;
                    if (j == 15) continue;
                    float4 xv[8];
                    const float sx = load_x(x + c * a.xcs + j * a.xss + u * 32, xv);
                    acc[c][r] += Ld<Q>::dotw(w, xv, sx);
                }
            }
    } else {
        for (uint u = lane; u < nu; u += 32) {
            for (int c = 0; c < NC; ++c) {
                const uint j = (sl >> (4 * c)) & 15;
                if (j == 15) continue;
                float4 xv[8];
                device const float4 *xp = (device const float4 *) (x + c * a.xcs + j * a.xss + u * 32);
                float sx = 0.f;
                for (int i = 0; i < 8; ++i) {
                    xv[i] = xp[i];
                    sx += sum4(xv[i]);
                }
                for (int r = 0; r < GEMV_NR; ++r)
                    if (r0 + r < a.M) acc[c][r] += Q::dot32(W + (uint64_t) (r0 + r) * a.row_bytes, u, xv, sx);
            }
        }
    }
    for (int c = 0; c < NC; ++c) {
        const uint j = (sl >> (4 * c)) & 15;
        if (j == 15) continue;
        for (int r = 0; r < GEMV_NR; ++r) {
            const float s = simd_sum(acc[c][r]);
            if (lane == 0 && r0 + r < a.M) y[c * a.ycs + j * a.yss + r0 + r] = s;
        }
    }
}
#define GEMV_UN_INST(name, Q, NC)                                                                                 \
    template [[host_name(name)]] kernel void gemv_un<Q, NC>(                                                      \
        device const uchar *W [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]], \
        constant UnArgs &a [[buffer(3)]], device const uint *un [[buffer(4)]],                                    \
        uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],                  \
        ushort lane [[thread_index_in_simdgroup]]);
#define GEMV_UN_ALL(t, Q)                                                                                         \
    GEMV_UN_INST("gemv_un_" t "_c2", Q, 2) GEMV_UN_INST("gemv_un_" t "_c3", Q, 3)                                 \
    GEMV_UN_INST("gemv_un_" t "_c4", Q, 4) GEMV_UN_INST("gemv_un_" t "_c8", Q, 8)
GEMV_UN_ALL("q8_0", DqQ8_0)
GEMV_UN_ALL("q4_k", DqQ4_K)
GEMV_UN_ALL("q5_k", DqQ5_K)
GEMV_UN_ALL("q5w", DqQ5W)

// gate + up + SwiGLU of the union's experts (gemv_gu_t / gemv_guq5w's rows)
template <typename Q, int NC>
kernel void gemv_gu_un(device const uchar *Wg [[buffer(0)]], device const float *x [[buffer(1)]],
                       device float *act [[buffer(2)]], constant UnArgs &a [[buffer(3)]],
                       device const uint *un [[buffer(4)]], device const uchar *Wu [[buffer(5)]],
                       uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]]) {
    if (tg.y >= un[0]) return;
    const uint e = un[1 + tg.y], sl = un[1 + MOE_UMAX + tg.y];
    Wg += (uint64_t) e * a.w_bstride;
    Wu += (uint64_t) e * a.w_bstride;
    const uint r0 = (tg.x * GEMV_NSG + sg) * GEMV_NR;
    const uint nu = a.K / 32;
    float ag[NC][GEMV_NR], au[NC][GEMV_NR];
    for (int c = 0; c < NC; ++c)
        for (int r = 0; r < GEMV_NR; ++r) ag[c][r] = au[c][r] = 0.f;
    if (NC <= DQ_SHARE_NC) {
        for (uint u = lane; u < nu; u += 32)
            for (int r = 0; r < GEMV_NR; ++r) {
                if (r0 + r >= a.M) continue;
                const U32 wg = Ld<Q>::load(Wg + (uint64_t) (r0 + r) * a.row_bytes, u);
                for (int c = 0; c < NC; ++c) {
                    const uint j = (sl >> (4 * c)) & 15;
                    if (j == 15) continue;
                    float4 xv[8];
                    const float sx = load_x(x + c * a.xcs + j * a.xss + u * 32, xv);
                    ag[c][r] += Ld<Q>::dotw(wg, xv, sx);
                }
                const U32 wu = Ld<Q>::load(Wu + (uint64_t) (r0 + r) * a.row_bytes, u);
                for (int c = 0; c < NC; ++c) {
                    const uint j = (sl >> (4 * c)) & 15;
                    if (j == 15) continue;
                    float4 xv[8];
                    const float sx = load_x(x + c * a.xcs + j * a.xss + u * 32, xv);
                    au[c][r] += Ld<Q>::dotw(wu, xv, sx);
                }
            }
    } else {
        for (uint u = lane; u < nu; u += 32) {
            for (int c = 0; c < NC; ++c) {
                const uint j = (sl >> (4 * c)) & 15;
                if (j == 15) continue;
                float4 xv[8];
                device const float4 *xp = (device const float4 *) (x + c * a.xcs + j * a.xss + u * 32);
                float sx = 0.f;
                for (int i = 0; i < 8; ++i) {
                    xv[i] = xp[i];
                    sx += sum4(xv[i]);
                }
                for (int r = 0; r < GEMV_NR; ++r)
                    if (r0 + r < a.M) {
                        ag[c][r] += Q::dot32(Wg + (uint64_t) (r0 + r) * a.row_bytes, u, xv, sx);
                        au[c][r] += Q::dot32(Wu + (uint64_t) (r0 + r) * a.row_bytes, u, xv, sx);
                    }
            }
        }
    }
    for (int c = 0; c < NC; ++c) {
        const uint j = (sl >> (4 * c)) & 15;
        if (j == 15) continue;
        for (int r = 0; r < GEMV_NR; ++r) {
            const float g = simd_sum(ag[c][r]), v = simd_sum(au[c][r]);
            if (lane == 0 && r0 + r < a.M) act[c * a.ycs + j * a.yss + r0 + r] = silu_f(g) * v;
        }
    }
}
#define GU_UN_INST(name, Q, NC)                                                                                   \
    template [[host_name(name)]] kernel void gemv_gu_un<Q, NC>(                                                   \
        device const uchar *Wg [[buffer(0)]], device const float *x [[buffer(1)]], device float *act [[buffer(2)]], \
        constant UnArgs &a [[buffer(3)]], device const uint *un [[buffer(4)]], device const uchar *Wu [[buffer(5)]], \
        uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],                  \
        ushort lane [[thread_index_in_simdgroup]]);
#define GU_UN_ALL(t, Q)                                                                                           \
    GU_UN_INST("gemv_gu_un_" t "_c2", Q, 2) GU_UN_INST("gemv_gu_un_" t "_c3", Q, 3)                               \
    GU_UN_INST("gemv_gu_un_" t "_c4", Q, 4) GU_UN_INST("gemv_gu_un_" t "_c8", Q, 8)
GU_UN_ALL("q8_0", DqQ8_0)
GU_UN_ALL("q4_k", DqQ4_K)
GU_UN_ALL("q5_k", DqQ5_K)
GU_UN_ALL("q5w", DqQ5W)

// Q6_K of the union's experts (gemv_q6k_t's work layout and sums)
template <int NC>
kernel void gemv_q6k_un(device const uchar *W [[buffer(0)]], device const float *x [[buffer(1)]],
                        device float *y [[buffer(2)]], constant UnArgs &a [[buffer(3)]],
                        device const uint *un [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
                        ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    if (tg.y >= un[0]) return;
    const uint e = un[1 + tg.y], sl = un[1 + MOE_UMAX + tg.y];
    W += (uint64_t) e * a.w_bstride;
    const uint r0 = (tg.x * GEMV_NSG + sg) * GEMV_NR;
    const uint nb = a.K / 256;
    const uint tid = lane / 2, ix = lane % 2, ip = tid / 8, l0 = 4 * (tid % 8);
    const uint is = 8 * ip + l0 / 16;
    float acc[NC][GEMV_NR];
    for (int c = 0; c < NC; ++c)
        for (int r = 0; r < GEMV_NR; ++r) acc[c][r] = 0.f;
    device const uchar *rows[GEMV_NR];
    for (int r = 0; r < GEMV_NR; ++r) rows[r] = W + (uint64_t) min(r0 + r, a.M - 1) * a.row_bytes;
    for (uint i = ix; i < nb; i += 2) {
        for (int c = 0; c < NC; ++c) {
            const uint jj = (sl >> (4 * c)) & 15;
            if (jj == 15) continue;
            device const float4 *xp = (device const float4 *) (x + c * a.xcs + jj * a.xss + i * 256 + 128 * ip + l0);
            const float4 y0 = xp[0], y1 = xp[8], y2 = xp[16], y3 = xp[24];
            const float s0 = sum4(y0), s1 = sum4(y1), s2 = sum4(y2), s3 = sum4(y3);
            for (int r = 0; r < GEMV_NR; ++r) {
                device const uchar *blk = rows[r] + i * 210;
                const uint q1 = ld4(blk + 64 * ip + l0), q2 = ld4(blk + 64 * ip + l0 + 32);
                const uint qh = ld4(blk + 128 + 32 * ip + l0);
                device const char *sc = (device const char *) (blk + 192 + is);
                const float d = (float) *(device const half *) (blk + 208);
                const uint A = (q1 & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4);
                const uint B = (q2 & 0x0F0F0F0Fu) | ((qh & 0x0C0C0C0Cu) << 2);
                const uint C = ((q1 >> 4) & 0x0F0F0F0Fu) | (qh & 0x30303030u);
                const uint D = ((q2 >> 4) & 0x0F0F0F0Fu) | ((qh & 0xC0C0C0C0u) >> 2);
                const float t0 = dot(y0, float4(as_type<uchar4>(A))) - 32.f * s0;
                const float t1 = dot(y1, float4(as_type<uchar4>(B))) - 32.f * s1;
                const float t2 = dot(y2, float4(as_type<uchar4>(C))) - 32.f * s2;
                const float t3 = dot(y3, float4(as_type<uchar4>(D))) - 32.f * s3;
                acc[c][r] += d * (((float) sc[0] * t0 + (float) sc[2] * t1) + ((float) sc[4] * t2 + (float) sc[6] * t3));
            }
        }
    }
    for (int c = 0; c < NC; ++c) {
        const uint jj = (sl >> (4 * c)) & 15;
        if (jj == 15) continue;
        for (int r = 0; r < GEMV_NR; ++r) {
            const float s = simd_sum(acc[c][r]);
            if (lane == 0 && r0 + r < a.M) y[c * a.ycs + jj * a.yss + r0 + r] = s;
        }
    }
}
#define Q6K_UN_INST(name, NC)                                                                                     \
    template [[host_name(name)]] kernel void gemv_q6k_un<NC>(                                                     \
        device const uchar *W [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]], \
        constant UnArgs &a [[buffer(3)]], device const uint *un [[buffer(4)]],                                    \
        uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],                  \
        ushort lane [[thread_index_in_simdgroup]]);
Q6K_UN_INST("gemv_un_q6_k_c2", 2)
Q6K_UN_INST("gemv_un_q6_k_c3", 3)
Q6K_UN_INST("gemv_un_q6_k_c4", 4)
Q6K_UN_INST("gemv_un_q6_k_c8", 8)
