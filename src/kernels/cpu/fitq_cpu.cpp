// src/kernels/cpu/fitq_cpu.cpp - CPU lane kernels for FITQ 2.0 routed experts (code 7 fq2p5, rot 128x128).
//
// Same arithmetic as the CUDA decode kernels: gate/up code-7 dot -> scale + FWHT128 + out_signs -> BF16-rounded
// clamped SwiGLU -> down input rotation -> down code-7 dot -> scale + FWHT128 + out_signs -> BF16-rounded expert
// output -> weighted sum.  The dots quantize the activation to int8 (one scale per vector) and use AVX-VNNI
// vpdpbusd on the unsigned code-7 bytes; code 7 with rot 128 only, the caller enables the lane for such layers.
#include "strata/kernels/cpu/fitq_cpu.hpp"

#include <cmath>
#include <cstddef>
#include <cstring>

#if defined(__AVXVNNI__) && defined(__AVX2__) && defined(__x86_64__)
#include <immintrin.h>
#define FITQ_CPU_VNNI 1
#else
#define FITQ_CPU_VNNI 0
#endif

namespace strata::kernels::cpu {
namespace {

constexpr uint32_t kK0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
constexpr uint32_t kK1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
constexpr float kInv128 = 0.08838834764831845f;

inline uint32_t nib(uint32_t u) { return (u & 0x0F0F0F0Fu) + ((u >> 4) & 0x0F0F0F0Fu); }
inline uint32_t fshl(uint32_t lo, uint32_t hi, uint32_t s) {
    s &= 31u;
    return s == 0 ? lo : ((lo >> (32u - s)) | (hi << s));
}
inline float rbf(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    u &= 0xFFFF0000u;
    std::memcpy(&x, &u, 4);
    return x;
}
inline uint32_t sign_bit(const uint32_t* s, uint32_t i) { return (s[i >> 5] >> (i & 31u)) & 1u; }

void fwht128(float* v) {
    for (int h = 1; h < 128; h <<= 1)
        for (int i = 0; i < 128; i += 2 * h)
            for (int j = 0; j < h; ++j) {
                const float a = v[i + j], c = v[i + j + h];
                v[i + j] = a + c;
                v[i + j + h] = a - c;
            }
    for (int i = 0; i < 128; ++i) v[i] *= kInv128;
}

#if FITQ_CPU_VNNI

struct Tab {
    uint32_t j0[16], j1[16], j2[16];
    __m256i r0v[2], r0inv[2];
    Tab() {
        for (uint32_t r = 0; r < 16; ++r) {
            const uint32_t b0 = r == 0u ? 618u : (40u * r - 22u);
            const uint32_t j = b0 >> 5;
            j0[r] = j;
            j1[r] = (j == 19u) ? 0u : (j + 1u);
            j2[r] = (j1[r] == 19u) ? 0u : (j1[r] + 1u);
        }
        for (int g = 0; g < 2; ++g) {
            alignas(32) uint32_t r0[8], r0i[8];
            for (int i = 0; i < 8; ++i) {
                const uint32_t r = (uint32_t) (g * 8 + i);
                const uint32_t b0 = r == 0u ? 618u : (40u * r - 22u);
                r0[i] = b0 & 31u;
                r0i[i] = (32u - (b0 & 31u)) & 31u;
            }
            r0v[g] = _mm256_load_si256(reinterpret_cast<const __m256i*>(r0));
            r0inv[g] = _mm256_load_si256(reinterpret_cast<const __m256i*>(r0i));
        }
    }
};
const Tab kTab;

inline void decode_group(const uint32_t* tile, int g, uint8_t out[8][16]) {
    const __m256i m0f = _mm256_set1_epi32(0x0F0F0F0F);
    alignas(32) uint32_t w0a[8], w1a[8], w2a[8];
    for (int i = 0; i < 8; ++i) {
        const int r = g * 8 + i;
        w0a[i] = tile[kTab.j0[r]];
        w1a[i] = tile[kTab.j1[r]];
        w2a[i] = tile[kTab.j2[r]];
    }
    const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(w0a));
    const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(w1a));
    const __m256i w2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(w2a));
    const __m256i v0 = _mm256_or_si256(_mm256_srlv_epi32(w1, kTab.r0inv[g]), _mm256_sllv_epi32(w0, kTab.r0v[g]));
    const __m256i v1 = _mm256_or_si256(_mm256_srlv_epi32(w2, kTab.r0inv[g]), _mm256_sllv_epi32(w1, kTab.r0v[g]));
    const __m256i xs[4] = {
        v0,
        _mm256_or_si256(_mm256_srli_epi32(v1, 22), _mm256_slli_epi32(v0, 10)),
        _mm256_or_si256(_mm256_srli_epi32(v1, 12), _mm256_slli_epi32(v0, 20)),
        _mm256_or_si256(_mm256_srli_epi32(v1, 2), _mm256_slli_epi32(v0, 30)),
    };
    alignas(32) uint32_t qa[4][8];
    for (int wi = 0; wi < 4; ++wi) {
        const __m256i xw = xs[wi];
        const __m256i p0 = _mm256_mullo_epi32(xw, _mm256_set1_epi32((int) kK0[wi]));
        const __m256i ni = _mm256_add_epi32(_mm256_and_si256(p0, m0f),
                                            _mm256_and_si256(_mm256_srli_epi32(p0, 4), m0f));
        const __m256i p1 = _mm256_mullo_epi32(xw, _mm256_set1_epi32((int) kK1[wi]));
        _mm256_store_si256(reinterpret_cast<__m256i*>(qa[wi]), _mm256_add_epi32(ni, _mm256_and_si256(p1, m0f)));
    }
    for (int i = 0; i < 8; ++i) {
        uint32_t* dst = reinterpret_cast<uint32_t*>(&out[i][0]);
        dst[0] = qa[0][i];
        dst[1] = qa[1][i];
        dst[2] = qa[2][i];
        dst[3] = qa[3][i];
    }
}

inline int hsum4(__m128i v) {
    v = _mm_hadd_epi32(v, v);
    v = _mm_hadd_epi32(v, v);
    return _mm_cvtsi128_si32(v);
}

// out[row[tile*16 + half*8 + r]] for r=0..7
inline void mat_tile8(const uint8_t* w, const int8_t* x8, FitqAct8 act, float* out, int n_rows, int k, int tile,
                      int half) {
    const int nt = n_rows / 16, kt = k / 16;
    __m256i acc[4] = {_mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(),
                      _mm256_setzero_si256()};
    alignas(32) uint8_t qb[8][16];
    for (int k_tile = 0; k_tile < kt; ++k_tile) {
        const uint32_t* tp = reinterpret_cast<const uint32_t*>(w) + ((size_t) k_tile * nt + tile) * 20u;
        decode_group(tp, half, qb);
        const __m256i xv = _mm256_broadcastsi128_si256(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(x8 + (size_t) k_tile * 16u)));
        for (int p = 0; p < 4; ++p) {
            const __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qb[2 * p]));
            const __m128i hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qb[2 * p + 1]));
            const __m256i wv = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
            acc[p] = _mm256_dpbusd_epi32(acc[p], wv, xv);
        }
    }
    const float base = 22.5f * (float) act.sum;
    const int row0 = tile * 16 + half * 8;
    for (int p = 0; p < 4; ++p) {
        const __m128i lo = _mm256_castsi256_si128(acc[p]);
        const __m128i hi = _mm256_extracti128_si256(acc[p], 1);
        out[row0 + 2 * p] = act.scale * ((float) hsum4(lo) - base);
        out[row0 + 2 * p + 1] = act.scale * ((float) hsum4(hi) - base);
    }
}

#else  // portable fallback (the lane is not enabled without AVX-VNNI)

inline void mat_tile8(const uint8_t*, const int8_t*, FitqAct8, float*, int, int, int, int) {}

#endif

}  // namespace

bool fitq_cpu_available() {
#if FITQ_CPU_VNNI
    return __builtin_cpu_supports("avxvnni") != 0;
#else
    return false;
#endif
}

void fitq_rot_in(const float* x, const uint32_t* sign, float* out, int k) {
    for (int b = 0; b < k; b += 128) {
        float v[128];
        for (int i = 0; i < 128; ++i) {
            float a = rbf(x[b + i]);
            if (sign_bit(sign, (uint32_t) (b + i))) a = -a;
            v[i] = a;
        }
        fwht128(v);
        for (int i = 0; i < 128; ++i) out[b + i] = v[i];
    }
}

FitqAct8 fitq_quant_act8(const float* x, int k, int8_t* out) {
    float mx = 0.0f;
    for (int i = 0; i < k; ++i) mx = std::fmax(mx, std::fabs(x[i]));
    FitqAct8 a;
    a.scale = mx > 0.0f ? mx / 127.0f : 1.0f;
    int sum = 0;
    const float inv = 1.0f / a.scale;
    for (int i = 0; i < k; ++i) {
        int v = (int) std::lrint(x[i] * inv);
        if (v > 127) v = 127;
        else if (v < -127) v = -127;
        out[i] = (int8_t) v;
        sum += v;
    }
    a.sum = sum;
    return a;
}

void fitq_gu_tile8(const FitqCpuExpert& e, const int8_t* x8, FitqAct8 act, float* pg, float* pu, int n_ff, int n_embd,
                   int tile, int half) {
    mat_tile8(e.w[0], x8, act, pg, n_ff, n_embd, tile, half);
    mat_tile8(e.w[1], x8, act, pu, n_ff, n_embd, tile, half);
}

void fitq_gu_epilogue_block(const FitqCpuExpert& e, const float* pg, const float* pu, const uint32_t* dn_sign,
                            int n_ff, int block, float unit, float limit, float* act) {
    const int off = block * 128;
    if (off + 128 > n_ff) return;
    float vg[128], vu[128], d[128];
    for (int i = 0; i < 128; ++i) {
        const int row = off + i;
        vg[i] = (pg[row] * unit) * e.s[0][row];
        vu[i] = (pu[row] * unit) * e.s[1][row];
    }
    fwht128(vg);
    fwht128(vu);
    for (int i = 0; i < 128; ++i) {
        const int row = off + i;
        if (e.os[0] != nullptr && sign_bit(e.os[0], (uint32_t) row)) vg[i] = -vg[i];
        if (e.os[1] != nullptr && sign_bit(e.os[1], (uint32_t) row)) vu[i] = -vu[i];
        const float gv = rbf(vg[i]);
        float uv = rbf(vu[i]);
        const float ex = std::exp(-std::fabs(gv));
        float silu = rbf((gv < 0.0f ? gv * ex : gv) / (1.0f + ex));
        if (limit > 0.0f) {
            if (silu > limit) silu = limit;
            if (uv > limit) uv = limit;
            else if (uv < -limit) uv = -limit;
        }
        const float a = rbf(silu * uv);
        d[i] = (dn_sign != nullptr && sign_bit(dn_sign, (uint32_t) row)) ? -a : a;
    }
    fwht128(d);
    for (int i = 0; i < 128; ++i) act[off + i] = d[i];
}

void fitq_dn_tile8(const FitqCpuExpert& e, const int8_t* act8, FitqAct8 act, float* pd, int n_embd, int n_ff, int tile,
                   int half) {
    mat_tile8(e.w[2], act8, act, pd, n_embd, n_ff, tile, half);
}

void fitq_dn_combine_block(const FitqCpuExpert* e, const float* const* pd, const float* weights, int ne, int n_embd,
                           int block, float unit, float* out) {
    const int off = block * 128;
    if (off + 128 > n_embd) return;
    float acc[128];
    for (int j = 0; j < 128; ++j) acc[j] = 0.0f;
    for (int i = 0; i < ne; ++i) {
        float v[128];
        for (int j = 0; j < 128; ++j) {
            const int col = off + j;
            v[j] = (pd[i][col] * unit) * e[i].s[2][col];
        }
        fwht128(v);
        const float wi = weights[i];
        for (int j = 0; j < 128; ++j) {
            const int col = off + j;
            const float x = (e[i].os[2] != nullptr && sign_bit(e[i].os[2], (uint32_t) col)) ? -v[j] : v[j];
            acc[j] += wi * rbf(x);
        }
    }
    for (int j = 0; j < 128; ++j) out[off + j] = acc[j];
}

}  // namespace strata::kernels::cpu
