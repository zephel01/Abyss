// mm.metal - prefill GEMM: Y[t][m] = sum_k W[m][k] X[t][k] for T tokens at once (docs/metal/PREFILL_GEMM.ja.md).
// llama.cpp の kernel_mul_mm を参考: a threadgroup owns 64 rows of W x 32 tokens, 4 simdgroups each own 32 rows x
// 16 tokens as 8x8 simdgroup matrices; K goes by 32: the 64x32 piece of W is dequantized into threadgroup memory, the
// 32x32 piece of X is converted there, then 4 steps of 8 multiply-accumulate into float.  (Our own code; the tiling
// is the idea taken.)  The K order is fixed, so a result is the same run to run.
// The tile's W (TA) and X (TB) types: half / half (mm_<t>), half / float (mm_<t>_xf: X kept float, the 2 decision),
// float / float (mm_<t>_xf32: the ABYSS_MM_XF32 diagnostic).  The sums are float; no bfloat (M1 is in range).
#include "common.h"
#include "iq.h"

#define MM_NR 64     // rows of W a threadgroup
#define MM_NT 32     // tokens a threadgroup
#define MM_NK 32     // K a step

// ---- 16 weights of a row: unit u (32 weights) of the row, half h (0: weights 0..15, 1: 16..31), as float
static inline void mm_kscale(uint j, device const uchar *q, thread float &sc, thread float &m) {   // ggml's get_scale_min_k4
    if (j < 4) {
        sc = (float) (q[j] & 63);
        m = (float) (q[j + 4] & 63);
    } else {
        sc = (float) ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        m = (float) ((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}
struct MqF32 {
    static void deq16(device const uchar *row, uint u, uint h, thread float *o) {
        device const float4 *w = (device const float4 *) row + u * 8 + h * 4;
        for (int i = 0; i < 4; ++i) {
            const float4 v = w[i];
            o[4 * i] = v.x; o[4 * i + 1] = v.y; o[4 * i + 2] = v.z; o[4 * i + 3] = v.w;
        }
    }
};
struct MqF16 {
    static void deq16(device const uchar *row, uint u, uint h, thread float *o) {
        device const half4 *w = (device const half4 *) row + u * 8 + h * 4;
        for (int i = 0; i < 4; ++i) {
            const float4 v = float4(w[i]);
            o[4 * i] = v.x; o[4 * i + 1] = v.y; o[4 * i + 2] = v.z; o[4 * i + 3] = v.w;
        }
    }
};
struct MqBF16 {
    static void deq16(device const uchar *row, uint u, uint h, thread float *o) {
        device const ushort4 *w = (device const ushort4 *) row + u * 8 + h * 4;
        for (int i = 0; i < 4; ++i) {
            const float4 v = as_type<float4>(uint4(w[i]) << 16);
            o[4 * i] = v.x; o[4 * i + 1] = v.y; o[4 * i + 2] = v.z; o[4 * i + 3] = v.w;
        }
    }
};
struct MqQ8_0 {
    static void deq16(device const uchar *row, uint u, uint h, thread float *o) {
        device const uchar *b = row + u * 34;
        const float d = (float) *(device const half *) b;
        device const char *q = (device const char *) (b + 2) + h * 16;
        for (int i = 0; i < 16; ++i) o[i] = d * (float) q[i];
    }
};
struct MqQ4_K {
    static void deq16(device const uchar *row, uint u, uint h, thread float *o) {
        const uint j = u & 7;
        device const uchar *b = row + (u >> 3) * 144;
        const float d = (float) *(device const half *) b, dmin = (float) *(device const half *) (b + 2);
        float sc, m;
        mm_kscale(j, b + 4, sc, m);
        const float a = d * sc, c = dmin * m;
        device const uchar *q = b + 16 + (j >> 1) * 32 + h * 16;
        const uint sh = (j & 1) * 4;
        for (int i = 0; i < 16; ++i) o[i] = a * (float) ((q[i] >> sh) & 15) - c;
    }
};
// Q5_K and the repacked Q5W (the same bytes, 16-byte aligned)
struct MqQ5_K {
    static void deq16(device const uchar *row, uint u, uint h, thread float *o) {
        const uint j = u & 7;
        device const uchar *b = row + (u >> 3) * 176;
        const float d = (float) *(device const half *) b, dmin = (float) *(device const half *) (b + 2);
        float sc, m;
        mm_kscale(j, b + 4, sc, m);
        const float a = d * sc, c = dmin * m;
        device const uchar *qh = b + 16 + h * 16;
        device const uchar *q = b + 48 + (j >> 1) * 32 + h * 16;
        const uint sh = (j & 1) * 4;
        for (int i = 0; i < 16; ++i) o[i] = a * (float) (((q[i] >> sh) & 15) | (((qh[i] >> j) & 1) << 4)) - c;
    }
};
// Q6_K: element e of a 256 block: half n = e / 128, r = e % 128; low 4 bits ql[64 n + r % 64] >> 4 (r / 64), high 2
// bits qh[32 n + r % 32] >> 2 (r / 32), scale sc[e / 16].  16 weights share one scale and both shifts.
struct MqQ6_K {
    static void deq16(device const uchar *row, uint u, uint h, thread float *o) {
        device const uchar *b = row + (u >> 3) * 210;
        const uint e = (u & 7) * 32 + h * 16, n = e / 128, r = e % 128;
        device const uchar *ql = b + 64 * n + r % 64;
        device const uchar *qh = b + 128 + 32 * n + r % 32;
        const uint s1 = 4 * (r / 64), s2 = 2 * (r / 32);
        const float a = (float) *(device const half *) (b + 208) * (float) ((device const char *) b)[192 + e / 16];
        for (int i = 0; i < 16; ++i) o[i] = a * (float) ((int) (((ql[i] >> s1) & 15) | (((qh[i] >> s2) & 3) << 4)) - 32);
    }
};

// an MLX affine row (model_mlx.mm): blocks {ushort scale (bf16), ushort bias (bf16), uint q[G BITS / 32]}; a unit
// of 32 weights sits in one group (G >= 32), its half h is 16 BITS / 32 whole words (4: 2, 6: 3, 8: 4)
template <int BITS, int G>
struct MqA {
    static void deq16(device const uchar *row, uint u, uint h, thread float *o) {
        device const uchar *b = row + (u * 32 / G) * (4 + G * BITS / 8);
        const float sc = bf16f(*(device const ushort *) b), bi = bf16f(*(device const ushort *) (b + 2));
        device const uint *q = (device const uint *) (b + 4) + ((u * 32 % G) + h * 16) * BITS / 32;
        if (BITS == 4) {
            for (int w = 0; w < 2; ++w)
                for (int i = 0; i < 8; ++i) o[8 * w + i] = sc * (float) ((q[w] >> (4 * i)) & 15) + bi;
        } else if (BITS == 8) {
            for (int w = 0; w < 4; ++w)
                for (int i = 0; i < 4; ++i) o[4 * w + i] = sc * (float) ((q[w] >> (8 * i)) & 255) + bi;
        } else {   // 6: 16 values in 3 words as a 96-bit little-endian stream
            const ulong lo = (ulong) q[0] | ((ulong) q[1] << 32);
            for (int i = 0; i < 10; ++i) o[i] = sc * (float) ((lo >> (6 * i)) & 63) + bi;
            o[10] = sc * (float) ((q[1] >> 28) | ((q[2] & 3) << 4)) + bi;
            for (int i = 11; i < 16; ++i) o[i] = sc * (float) ((q[2] >> (6 * i - 64)) & 63) + bi;
        }
    }
};
typedef MqA<4, 64> MqA4G64;
typedef MqA<6, 64> MqA6G64;
typedef MqA<8, 64> MqA8G64;
typedef MqA<8, 128> MqA8G128;
typedef MqA<4, 32> MqA4G32;

// ggml's IQ quants (iq.h): half h of a unit is its groups 2h and 2h + 1
template <typename I>
struct MqIQ {
    static void deq16(device const uchar *row, uint u, uint h, thread float *o) {
        device const uchar *b = row + (u >> 3) * I::BYTES;
        for (uint g = 0; g < 2; ++g) {
            float4 lo, hi;
            const float sc = I::g8(b, u & 7, 2 * h + g, lo, hi);
            for (int i = 0; i < 4; ++i) {
                o[8 * g + i] = sc * lo[i];
                o[8 * g + 4 + i] = sc * hi[i];
            }
        }
    }
};
typedef MqIQ<IqXXS2> MqIQ2_XXS;
typedef MqIQ<IqXS2> MqIQ2_XS;
typedef MqIQ<IqS2> MqIQ2_S;
typedef MqIQ<IqXXS3> MqIQ3_XXS;
typedef MqIQ<IqS3> MqIQ3_S;

// the K loop of a 64-row x 32-token tile: W rows from wrow (this thread's row; wok false: zeros), X rows from xrow
// (this thread's token; xok false: zeros); acc[i][j] = tokens st + 8 i, rows sm + 8 j of the tile
template <typename Q, typename TA, typename TB>
static inline void mm_tile(device const uchar *wrow, bool wok, device const float *xrow, bool xok, uint K,
                           threadgroup TA *sa, threadgroup TB *sb, ushort tid, ushort sg,
                           thread simdgroup_float8x8 (&acc)[2][4]) {
    const uint wr = tid >> 1, wh = tid & 1, xt = tid >> 2, xk = (tid & 3) * 8;
    const uint st = (sg >> 1) * 16, sm = (sg & 1) * 32;
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8>(0.f);
    for (uint k0 = 0; k0 < K; k0 += MM_NK) {
        float wv[16];
        if (wok) Q::deq16(wrow, k0 / 32, wh, wv);
        else
            for (int i = 0; i < 16; ++i) wv[i] = 0.f;
        threadgroup TA *pa = sa + wr * MM_NK + wh * 16;
        for (int i = 0; i < 16; ++i) pa[i] = (TA) wv[i];
        threadgroup TB *pb = sb + xt * MM_NK + xk;
        if (xok) {
            device const float4 *xp = (device const float4 *) (xrow + k0);
            const float4 v0 = xp[0], v1 = xp[1];
            for (int i = 0; i < 4; ++i) { pb[i] = (TB) v0[i]; pb[4 + i] = (TB) v1[i]; }
        } else
            for (int i = 0; i < 8; ++i) pb[i] = (TB) 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < MM_NK; kk += 8) {
            simdgroup_matrix<TB, 8, 8> ma[2];
            simdgroup_matrix<TA, 8, 8> mb[4];
            for (int i = 0; i < 2; ++i) simdgroup_load(ma[i], sb + (st + 8 * i) * MM_NK + kk, MM_NK);
            for (int j = 0; j < 4; ++j) simdgroup_load(mb[j], sa + (sm + 8 * j) * MM_NK + kk, MM_NK, ulong2(0, 0), true);
            for (int i = 0; i < 2; ++i)
                for (int j = 0; j < 4; ++j) simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// grid (ceil(M / 64), ceil(T / 32)), 128 threads.  K a multiple of 32.
template <typename Q, typename TA, typename TB>
kernel void mm_t(device const uchar *W [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]],
                 constant MmArgs &a [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]],
                 ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint SA = MM_NR * MM_NK, SB = MM_NT * MM_NK;
    constexpr uint SAB = SA * sizeof(TA) + SB * sizeof(TB);
    constexpr uint SMEM = SAB > MM_NT * MM_NR * 4 ? SAB : MM_NT * MM_NR * 4;
    threadgroup char smem[SMEM];
    threadgroup TA *sa = (threadgroup TA *) smem;          // W piece [64 rows][32 k]
    threadgroup TB *sb = (threadgroup TB *) (smem + SA * sizeof(TA));   // X piece [32 tokens][32 k]
    const uint m0 = tg.x * MM_NR, t0 = tg.y * MM_NT;

    // this thread's share of the fills: W row tid / 2, half tid % 2; X token tid / 4, k 8 (tid % 4)
    const uint wr = tid >> 1, xt = tid >> 2, xk = (tid & 3) * 8;
    const bool wok = m0 + wr < a.M, xok = t0 + xt < a.T;
    device const uchar *wrow = W + (uint64_t) (wok ? m0 + wr : 0) * a.row_bytes;
    device const float *xrow = x + (uint64_t) (xok ? t0 + xt : 0) * a.x_stride + xk;

    // simdgroup sg: tokens 16 (sg >> 1) .., rows 32 (sg & 1) ..; C'[t][m] = X . W^T
    const uint st = (sg >> 1) * 16, sm = (sg & 1) * 32;
    simdgroup_float8x8 acc[2][4];
    mm_tile<Q, TA, TB>(wrow, wok, xrow, xok, a.K, sa, sb, tid, sg, acc);

    if (m0 + MM_NR <= a.M && t0 + MM_NT <= a.T) {
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 4; ++j)
                simdgroup_store(acc[i][j], y + (uint64_t) (t0 + st + 8 * i) * a.y_stride + m0 + sm + 8 * j, a.y_stride);
        return;
    }
    // an edge tile: through threadgroup memory, the rows and tokens past the end dropped
    threadgroup float *so = (threadgroup float *) smem;     // [32 tokens][64 rows]
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 4; ++j) simdgroup_store(acc[i][j], so + (st + 8 * i) * MM_NR + sm + 8 * j, MM_NR);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < MM_NT * MM_NR; i += 128) {
        const uint t = i / MM_NR, m = i % MM_NR;
        if (t0 + t < a.T && m0 + m < a.M) y[(uint64_t) (t0 + t) * a.y_stride + m0 + m] = so[i];
    }
}
#define MM_INST(name, Q, TA, TB)                                                                                   \
    template [[host_name(name)]] kernel void mm_t<Q, TA, TB>(                                                          \
        device const uchar *W [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]],  \
        constant MmArgs &a [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]],                               \
        ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]);
#define MM_ALL(t, Q) MM_INST("mm_" t, Q, half, half) MM_INST("mm_" t "_xf", Q, half, float) MM_INST("mm_" t "_xf32", Q, float, float)
MM_ALL("f32", MqF32)
MM_ALL("f16", MqF16)
MM_ALL("bf16", MqBF16)
MM_ALL("q8_0", MqQ8_0)
MM_ALL("q4_k", MqQ4_K)
MM_ALL("q5_k", MqQ5_K)
MM_ALL("q6_k", MqQ6_K)
MM_ALL("a4g64", MqA4G64)
MM_ALL("a6g64", MqA6G64)
MM_ALL("a8g64", MqA8G64)
MM_ALL("a8g128", MqA8G128)
MM_ALL("a4g32", MqA4G32)
MM_ALL("iq2_xxs", MqIQ2_XXS)
MM_ALL("iq2_xs", MqIQ2_XS)
MM_ALL("iq2_s", MqIQ2_S)
MM_ALL("iq3_xxs", MqIQ3_XXS)
MM_ALL("iq3_s", MqIQ3_S)

// ---- G2: the routed experts as GEMMs (llama.cpp の kernel_mul_mm_id を参考: the (token, slot) rows sorted per expert,
// a list of 32-row pieces of work, a GEMM per piece).  Our own code.
// moe_map: one threadgroup of 256 threads, thread e = expert e.  The ids of T tokens x k slots go to threadgroup
// memory; each thread counts its rows, thread 0 makes the prefix sums (rows and pieces), then each thread writes its
// pieces and, scanning in token order, its rows.  No atomics: the order is the token order, the same every run.
// map: [0] the number of pieces; from word 4, wmax pieces (uint4: expert, first row in the list, rows, 0); after them
// the list (row r = token k + slot).
kernel void moe_map(device const int *eid [[buffer(0)]], device uint *map [[buffer(1)]],
                    constant MoeMapArgs &a [[buffer(2)]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup uchar se[MOE_MAP_ROWS];
    threadgroup uint sc[256], sw[256];
    const uint n = a.T * a.k;
    for (uint i = tid; i < n; i += 256) se[i] = (uchar) eid[(i / a.k) * a.eid_stride + i % a.k];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint c = 0;
    if (tid < a.n_exp)
        for (uint i = 0; i < n; ++i) c += se[i] == tid;
    sc[tid] = c;
    sw[tid] = (c + MM_NT - 1) / MM_NT;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint o = 0, w = 0;
        for (uint e = 0; e < 256; ++e) {
            const uint ce = sc[e], we = sw[e];
            sc[e] = o; sw[e] = w;
            o += ce; w += we;
        }
        map[0] = w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (c == 0) return;
    device uint4 *work = (device uint4 *) (map + 4);
    device uint *list = map + 4 + 4 * a.wmax;
    const uint o = sc[tid], w = sw[tid];
    for (uint j = 0; j * MM_NT < c; ++j) work[w + j] = uint4(tid, o + j * MM_NT, min((uint) MM_NT, c - j * MM_NT), 0);
    uint r = o;
    for (uint i = 0; i < n; ++i)
        if (se[i] == tid) list[r++] = i;
}

// mm_id: grid (ceil(M / 64), wmax), 128 threads; piece tg.y (none past map[0]): expert e's W (W + e w_bstride) times
// the piece's rows of X (token t, slot s: x + t x_ts + s x_ss), written to y + t y_ts + s y_ss.  The tile is mm_t's.
template <typename Q, typename TA, typename TB>
kernel void mm_id_t(device const uchar *W [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]],
                    constant MmIdArgs &a [[buffer(3)]], device const uint *map [[buffer(4)]],
                    uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                    ushort sg [[simdgroup_index_in_threadgroup]]) {
    if (tg.y >= map[0]) return;
    constexpr uint SA = MM_NR * MM_NK, SB = MM_NT * MM_NK;
    constexpr uint SAB = SA * sizeof(TA) + SB * sizeof(TB);
    constexpr uint SMEM = SAB > MM_NT * MM_NR * 4 ? SAB : MM_NT * MM_NR * 4;
    threadgroup char smem[SMEM];
    threadgroup TA *sa = (threadgroup TA *) smem;
    threadgroup TB *sb = (threadgroup TB *) (smem + SA * sizeof(TA));
    const uint4 wk = ((device const uint4 *) (map + 4))[tg.y];
    device const uint *rows = map + 4 + 4 * a.wmax + wk.y;
    const uint nr = wk.z, m0 = tg.x * MM_NR;

    const uint wr = tid >> 1, xt = tid >> 2, xk = (tid & 3) * 8;
    const bool wok = m0 + wr < a.M, xok = xt < nr;
    device const uchar *wrow = W + (uint64_t) wk.x * a.w_bstride + (uint64_t) (wok ? m0 + wr : 0) * a.row_bytes;
    const uint xr = xok ? rows[xt] : 0;
    device const float *xrow = x + (uint64_t) (xr / a.k) * a.x_ts + (uint64_t) (xr % a.k) * a.x_ss + xk;

    const uint st = (sg >> 1) * 16, sm = (sg & 1) * 32;
    simdgroup_float8x8 acc[2][4];
    mm_tile<Q, TA, TB>(wrow, wok, xrow, xok, a.K, sa, sb, tid, sg, acc);

    // the rows are scattered: always through threadgroup memory
    threadgroup float *so = (threadgroup float *) smem;     // [32 rows][64 outputs]
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 4; ++j) simdgroup_store(acc[i][j], so + (st + 8 * i) * MM_NR + sm + 8 * j, MM_NR);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < MM_NT * MM_NR; i += 128) {
        const uint t = i / MM_NR, m = i % MM_NR;
        if (t < nr && m0 + m < a.M) {
            const uint r = rows[t];
            y[(uint64_t) (r / a.k) * a.y_ts + (uint64_t) (r % a.k) * a.y_ss + m0 + m] = so[i];
        }
    }
}
#define MMID_INST(name, Q, TA, TB)                                                                                 \
    template [[host_name(name)]] kernel void mm_id_t<Q, TA, TB>(                                                       \
        device const uchar *W [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]],  \
        constant MmIdArgs &a [[buffer(3)]], device const uint *map [[buffer(4)]],                                  \
        uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],                    \
        ushort sg [[simdgroup_index_in_threadgroup]]);
#define MMID_ALL(t, Q) MMID_INST("mm_id_" t, Q, half, half) MMID_INST("mm_id_" t "_xf", Q, half, float) \
    MMID_INST("mm_id_" t "_xf32", Q, float, float)
MMID_ALL("q8_0", MqQ8_0)
MMID_ALL("q4_k", MqQ4_K)
MMID_ALL("q5_k", MqQ5_K)
MMID_ALL("q6_k", MqQ6_K)
MMID_ALL("a4g64", MqA4G64)
MMID_ALL("a6g64", MqA6G64)
MMID_ALL("a8g64", MqA8G64)
MMID_ALL("a8g128", MqA8G128)
MMID_ALL("a4g32", MqA4G32)
MMID_ALL("iq2_xxs", MqIQ2_XXS)
MMID_ALL("iq2_xs", MqIQ2_XS)
MMID_ALL("iq2_s", MqIQ2_S)
MMID_ALL("iq3_xxs", MqIQ3_XXS)
MMID_ALL("iq3_s", MqIQ3_S)

// ---- step 4 (tests): rows of W dequantized to float through deq16, the bytes the GEMMs read; a thread a (row, unit)
template <typename Q>
kernel void dq_t(device const uchar *W [[buffer(0)]], device float *y [[buffer(1)]], constant MmArgs &a [[buffer(2)]],
                 uint2 gid [[thread_position_in_grid]]) {
    const uint u = gid.x, m = gid.y;
    if (u >= a.K / 32 || m >= a.M) return;
    float o[16];
    for (uint h = 0; h < 2; ++h) {
        Q::deq16(W + (uint64_t) m * a.row_bytes, u, h, o);
        for (int i = 0; i < 16; ++i) y[(uint64_t) m * a.K + u * 32 + h * 16 + i] = o[i];
    }
}
#define DQ_INST(name, Q)                                                                                           \
    template [[host_name(name)]] kernel void dq_t<Q>(device const uchar *W [[buffer(0)]], device float *y [[buffer(1)]], \
                                                     constant MmArgs &a [[buffer(2)]], uint2 gid [[thread_position_in_grid]]);
DQ_INST("dq_iq2_xxs", MqIQ2_XXS)
DQ_INST("dq_iq2_xs", MqIQ2_XS)
DQ_INST("dq_iq2_s", MqIQ2_S)
DQ_INST("dq_iq3_xxs", MqIQ3_XXS)
DQ_INST("dq_iq3_s", MqIQ3_S)
