// src/kernels/cpu/fp4_colmajor.cpp - MXFP4 down matrices in 32-column groups (layout: strata/kernels/fp4_sparse_down.hpp):
// the reorder, and the product over the columns whose code is not zero with the device kernel's integer sums and float order.
// The layout and the idea are Basalt's (MIT, third_party/basalt; src/kernels/cpu/mxfp4_avx512.cpp); the product here is
// q8_1 (vpdpbusd, four columns at a time), not float.
#include "strata/kernels/cpu/lane_q81.hpp"

#include "lane_q81_impl.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <vector>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
// (MSVC's /arch:AVX512 defines no __AVX512VNNI__, its intrinsics compile all the same; the caller asks cpu_avx512_ok())
#if defined(__AVX512BW__) && (defined(__AVX512VNNI__) || (defined(_MSC_VER) && !defined(__clang__)))
#define FP4_COL_VNNI 1
#endif

namespace strata::kernels::cpu {
namespace {
constexpr int8_t kVal[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
inline float e8m0_half(uint8_t e) { return e <= 1 ? q81::bits_f(e == 0 ? 0x00200000u : 0x00400000u) : q81::bits_f((uint32_t) (e - 1) << 23); }
}  // namespace

void fp4_colmajor(uint8_t* down, int n_embd, int n_ff) {
    const int ng = n_ff / 32;
    const size_t rb = (size_t) ng * 17, gb = (size_t) n_embd * 17, cs = (size_t) n_embd / 2;
    static thread_local std::vector<uint8_t> tmp;
    tmp.assign(rb * n_embd, 0);
    for (int r = 0; r < n_embd; ++r) {
        const int at = (r >> 6) * 32 + (r & 31), sh = (r & 32) ? 4 : 0;
        for (int g = 0; g < ng; ++g) {
            const uint8_t* b = down + (size_t) r * rb + (size_t) g * 17;
            uint8_t* d = tmp.data() + (size_t) g * gb;
            d[r] = b[0];
            uint8_t* c = d + n_embd + at;
            for (int i = 0; i < 16; ++i) {
                c[(size_t) i * cs] |= (uint8_t) ((b[1 + i] & 15) << sh);
                c[(size_t) (i + 16) * cs] |= (uint8_t) ((b[1 + i] >> 4) << sh);
            }
        }
    }
    std::memcpy(down, tmp.data(), tmp.size());
}

// rows [r0, r1), whole chunks of 64 rows
void fp4_colmajor_rows(const uint8_t* w, int n_embd, int n, const void* const* act, int nt, float* const* out, int r0, int r1) {
    const int ng = n / 32;
    const size_t gb = (size_t) n_embd * 17, cs = (size_t) n_embd / 2;
    for (int t = 0; t < nt; ++t) {
        const q81::View v = q81::view(act[t], n);
        uint32_t mask[512];
        for (int g = 0; g < ng; ++g) {
#if defined(__AVX2__)
            mask[g] = ~(uint32_t) _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i*) (v.q + 32 * g)), _mm256_setzero_si256()));
#else
            mask[g] = 0;
            for (int i = 0; i < 32; ++i) mask[g] |= (uint32_t) (v.q[32 * g + i] != 0) << i;
#endif
        }
        for (int c0 = r0 & ~63; c0 < r1; c0 += 64) {
            alignas(64) float sum[64] = {};
            for (int part = 0; part < 8; ++part) {
                alignas(64) float acc[64] = {};
#if defined(FP4_COL_VNNI)
                __m512 A[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
                const __m512i tab = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*) kVal)), lo4 = _mm512_set1_epi8(15);
#endif
                for (int g = part * ng / 8; g < (part + 1) * ng / 8; ++g) {
                    uint32_t m = mask[g];
                    if (m == 0) continue;
                    const uint8_t* G = w + (size_t) g * gb;
                    const uint8_t* C = G + n_embd + (c0 >> 1);
                    const float d = v.d[g];
#if defined(FP4_COL_VNNI)
                    __m512i I[4] = {_mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512()};
                    if (g + 2 < ng)
                        for (uint32_t pm = mask[g + 2]; pm; pm &= pm - 1)
                            _mm_prefetch((const char*) (C + 2 * gb + (size_t) std::countr_zero(pm) * cs), _MM_HINT_T0);
                    while (m) {
                        __m512i b[4];
                        uint32_t q = 0;
                        for (int i = 0; i < 4; ++i) {
                            if (m == 0) { b[i] = _mm512_setzero_si512(); continue; }
                            const int j = std::countr_zero(m);
                            m &= m - 1;
                            q |= (uint32_t) (uint8_t) v.q[32 * g + j] << (8 * i);   // (relu^2: codes 0..127)
                            const __m256i x = _mm256_loadu_si256((const __m256i*) (C + (size_t) j * cs));
                            const __m512i y = _mm512_inserti64x4(_mm512_castsi256_si512(x), _mm256_srli_epi16(x, 4), 1);
                            b[i] = _mm512_shuffle_epi8(tab, _mm512_and_si512(y, lo4));
                        }
                        const __m512i p = _mm512_unpacklo_epi8(b[0], b[1]), P = _mm512_unpackhi_epi8(b[0], b[1]);
                        const __m512i s = _mm512_unpacklo_epi8(b[2], b[3]), S = _mm512_unpackhi_epi8(b[2], b[3]);
                        const __m512i Q = _mm512_set1_epi32((int) q);
                        I[0] = _mm512_dpbusd_epi32(I[0], Q, _mm512_unpacklo_epi16(p, s));
                        I[1] = _mm512_dpbusd_epi32(I[1], Q, _mm512_unpackhi_epi16(p, s));
                        I[2] = _mm512_dpbusd_epi32(I[2], Q, _mm512_unpacklo_epi16(P, S));
                        I[3] = _mm512_dpbusd_epi32(I[3], Q, _mm512_unpackhi_epi16(P, S));
                    }
                    // I[k] lane l holds rows 16 l + 4 k .. + 3; the scales in the same order
                    alignas(64) float sc[64];
                    for (int i = 0; i < 64; i += 16) {
                        const __m512i e = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*) (G + c0 + i)));
                        const __mmask16 sub = _mm512_cmplt_epu32_mask(e, _mm512_set1_epi32(2));
                        const __m512i nrm = _mm512_slli_epi32(_mm512_sub_epi32(e, _mm512_set1_epi32(1)), 23);
                        _mm512_store_ps(sc + i, _mm512_mul_ps(_mm512_castsi512_ps(_mm512_mask_sllv_epi32(nrm, sub, _mm512_set1_epi32(0x00200000), e)), _mm512_set1_ps(d)));
                    }
                    for (int k = 0; k < 4; ++k) {
                        __m512 sk = _mm512_castps128_ps512(_mm_load_ps(sc + 4 * k));
                        sk = _mm512_insertf32x4(sk, _mm_load_ps(sc + 16 + 4 * k), 1);
                        sk = _mm512_insertf32x4(sk, _mm_load_ps(sc + 32 + 4 * k), 2);
                        sk = _mm512_insertf32x4(sk, _mm_load_ps(sc + 48 + 4 * k), 3);
                        A[k] = _mm512_fmadd_ps(sk, _mm512_cvtepi32_ps(I[k]), A[k]);
                    }
#else
                    int I[64] = {};
                    for (; m; m &= m - 1) {
                        int j = 0;
                        while (!((m >> j) & 1u)) ++j;
                        for (int i = 0; i < 32; ++i) {
                            const uint8_t x = C[(size_t) j * cs + i];
                            I[i] += v.q[32 * g + j] * kVal[x & 15];
                            I[32 + i] += v.q[32 * g + j] * kVal[x >> 4];
                        }
                    }
                    for (int i = 0; i < 64; ++i) acc[i] = std::fma(e8m0_half(G[c0 + i]) * d, (float) I[i], acc[i]);
#endif
                }
#if defined(FP4_COL_VNNI)
                alignas(64) float a4[4][16];
                for (int k = 0; k < 4; ++k) _mm512_store_ps(a4[k], A[k]);
                for (int l = 0; l < 4; ++l)
                    for (int k = 0; k < 4; ++k) std::memcpy(acc + 16 * l + 4 * k, a4[k] + 4 * l, 16);
#endif
                for (int i = 0; i < 64; ++i) sum[i] += acc[i];
            }
            for (int i = std::max(r0 - c0, 0); i < std::min(64, r1 - c0); ++i) out[t][c0 + i] = sum[i];
        }
    }
}
}  // namespace strata::kernels::cpu
