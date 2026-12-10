// gemv.metal - y = W . x for one token, one kernel per weight type (v0: plain; step 2: Q6_K).
// A simdgroup owns GEMV_NR rows; its lanes walk the row in units of 32 elements (a Q8_0 / IQ4_NL block, an eighth
// of a K-quant super-block) and the row's sum is one simd_sum: a fixed order, so the result is deterministic.
#include "common.h"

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

// ---- Q6_K, step 2: ggml's layout of the work.  16 lanes a super-block (lane pair ix takes every other super-block),
//      a lane 4 consecutive bytes of ql / ql+32 / qh = 16 weights at x[128 ip + l0 + {0, 32, 64, 96} + 0..3],
//      unpacked 4 at a time (SWAR); the -32 folded into the x sums.  NR rows a simdgroup share the x loads.
static inline uint ld4(device const uchar *p) {      // 2-byte aligned (blocks are 210 bytes)
    device const ushort *s = (device const ushort *) p;
    return (uint) s[0] | ((uint) s[1] << 16);
}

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
