// src/kernels/cuda/qsa_group_attn.cu - see include/strata/kernels/qsa_group_attn.hpp.
#include "strata/kernels/qsa_group_attn.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

constexpr int D = 256, GH = 8, GR = kQsaGroupRows, NH = GR * GH;   // NH: the group's query heads of one KV head
constexpr int CH = 32;                                            // cells a chunk
constexpr int NW = 8, DW = D / NW;                                // warps a block, dims a warp

#if defined(__HIPCC__)
#define STRATA_GA_SM80 0
#elif !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#define STRATA_GA_SM80 1
#else
#define STRATA_GA_SM80 0
#endif

__device__ __forceinline__ void mma(float* c, const uint32_t* a, const uint32_t* b) {   // m16n8k16, FP16 -> FP32
#if STRATA_GA_SM80
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}
__device__ __forceinline__ uint32_t h2bits(__half2 h) { return *reinterpret_cast<uint32_t*>(&h); }

// ---- the union: windows of WIN cells, a byte of row bits a cell
constexpr int WIN = 8192, UT = 256;
struct USmem {
    uint8_t m[WIN];
    int cnt[UT];
    int warp[UT / 32];
};
// uid [cells of the union, ascending], um their row masks, un the count
__global__ void __launch_bounds__(UT) qsa_union_kernel(const int32_t* __restrict__ ids, const int32_t* __restrict__ steps,
                                                       int cap, int rows, int cells, int32_t* __restrict__ uid,
                                                       uint8_t* __restrict__ um, int32_t* __restrict__ un) {
    __shared__ __align__(16) USmem S;
    const int g = blockIdx.x, t = threadIdx.x, lane = t & 31, w = t >> 5;
    uid += (size_t) g * GR * cap;
    um += (size_t) g * GR * cap;
    const int nr = min(GR, rows - g * GR);
    int cur[GR];   // this thread's next id of each row: t, t + UT, ..
#pragma unroll
    for (int r = 0; r < GR; ++r) cur[r] = t;
    int total = 0;
    for (int c0 = 0; c0 < cells; c0 += WIN) {
        for (int i = t; i < WIN / 4; i += UT) reinterpret_cast<uint32_t*>(S.m)[i] = 0;
        __syncthreads();
        for (int r = 0; r < nr; ++r) {   // (a row's ids are distinct cells: no two threads write one byte)
            const int n = steps[(size_t) (g * GR + r) * 4 + 3];
            const int32_t* id = ids + (size_t) (g * GR + r) * cap;
            int k = cur[r];
            for (; k < n; k += UT) {
                const int c = id[k];
                if (c >= c0 + WIN) break;
                S.m[c - c0] |= (uint8_t) (1u << r);
            }
            cur[r] = k;
            __syncthreads();
        }
        // thread t compacts cells [t * WIN / UT, + WIN / UT)
        constexpr int PER = WIN / UT;
        const uint32_t* mw = reinterpret_cast<const uint32_t*>(S.m + t * PER);
        int mine = 0;
#pragma unroll
        for (int i = 0; i < PER / 4; ++i) {
            const uint32_t x = mw[i];
            const uint32_t nz = ((x & 0x7f7f7f7fu) + 0x7f7f7f7fu | x) & 0x80808080u;
            mine += __popc(nz);
        }
        int pre = mine;   // (inclusive scan in the warp)
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, pre, o);
            if (lane >= o) pre += y;
        }
        if (lane == 31) S.warp[w] = pre;
        __syncthreads();
        int at = total + pre - mine, all = 0;
#pragma unroll
        for (int i = 0; i < UT / 32; ++i) {
            const int x = S.warp[i];
            if (i < w) at += x;
            all += x;
        }
        if (mine != 0)
            for (int i = 0; i < PER; ++i) {
                const uint8_t x = S.m[t * PER + i];
                if (x != 0) {
                    uid[at] = c0 + t * PER + i;
                    um[at] = x;
                    ++at;
                }
            }
        total += all;
        __syncthreads();
    }
    if (t == 0) un[g] = total;
}

// ---- the attention
constexpr int PS = CH + 4;   // floats a head row: lanes (cell gid, head 2 tig) on 32 banks
struct ASmem {
    float part[NW][NH][PS];   // q.k over a warp's dims
    __half p[NH][CH + 8];     // (80 B a row: 16-byte stores, 8 rows on distinct banks)
    float alpha[NH];
    float qmax[NW];
};
template <bool QLO>
__global__ void __launch_bounds__(NW * 32, 1)
qsa_group_attn_kernel(const float* __restrict__ q, const uint16_t* __restrict__ kc, const uint16_t* __restrict__ vc,
                      const int32_t* __restrict__ uid, const uint8_t* __restrict__ um, const int32_t* __restrict__ un,
                      int cap, int rows, int n_head_kv, float scale_log2, float* __restrict__ part_out, int nsp) {
#if STRATA_GA_SM80
    extern __shared__ __align__(16) unsigned char raw[];
    ASmem& S = *reinterpret_cast<ASmem*>(raw);
    const int sp = blockIdx.x, kvh = blockIdx.y, g = blockIdx.z;
    const int t = threadIdx.x, lane = t & 31, w = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int n_head = n_head_kv * GH, nr = min(GR, rows - g * GR);
    uid += (size_t) g * GR * cap;
    um += (size_t) g * GR * cap;
    const int U = un[g], seg = ((U + nsp - 1) / nsp + CH - 1) / CH * CH;
    const int u0 = min(U, sp * seg), u1 = min(U, u0 + seg);
    // head h of the group: row h / GH, its head kvh * GH + h % GH
    const auto qrow = [&](int h) { return q + ((size_t) (g * GR + h / GH) * n_head + kvh * GH + h % GH) * D; };

    // q times a power of two: its largest value near 2^12 in FP16 (B fragments: k = dims, n = heads)
    float qm = 0.0f;
    for (int i = t; i < nr * GH * D; i += NW * 32) qm = fmaxf(qm, fabsf(qrow(i / D)[i % D]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
    if (lane == 0) S.qmax[w] = qm;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < NW; ++i) qm = fmaxf(qm, S.qmax[i]);
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);
    const float qup = ldexpf(1.0f, 12 - qe), qdown = ldexpf(scale_log2, qe - 12);
    uint32_t qb[NH / 8][DW / 16][2], ql[QLO ? NH / 8 : 1][DW / 16][2];
#pragma unroll
    for (int nt = 0; nt < NH / 8; ++nt) {
        const int h = nt * 8 + gid;
#pragma unroll
        for (int ks = 0; ks < DW / 16; ++ks)
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                float2 x = make_float2(0.0f, 0.0f);
                if (h < nr * GH) x = *reinterpret_cast<const float2*>(qrow(h) + w * DW + ks * 16 + i * 8 + 2 * tig);
                x.x *= qup;
                x.y *= qup;
                const __half2 hi = __floats2half2_rn(x.x, x.y);
                qb[nt][ks][i] = h2bits(hi);
                if constexpr (QLO) {
                    const float2 f = __half22float2(hi);
                    ql[nt][ks][i] = h2bits(__floats2half2_rn(x.x - f.x, x.y - f.y));
                }
            }
    }

    // a chunk's K (A: m = cells, k = dims) and V^T (A: m = dims, k = cells) fragments, read straight from the cache
    struct KV { uint32_t k[2][DW / 16][4], v[DW / 16][2][4]; };
    const auto load = [&](int c0, KV& f) {
        const auto row = [&](const uint16_t* p, int i) -> const uint16_t* {   // union entry c0 + i (past the end: the last)
            const int e = min(c0 + i, u1 - 1);
            return p + ((size_t) uid[e] * n_head_kv + kvh) * D + w * DW;
        };
#pragma unroll
        for (int m = 0; m < 2; ++m)
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const uint16_t* p = row(kc, m * 16 + r * 8 + gid);
#pragma unroll
                for (int ks = 0; ks < DW / 16; ++ks) {
                    f.k[m][ks][r] = *reinterpret_cast<const uint32_t*>(p + ks * 16 + 2 * tig);
                    f.k[m][ks][r + 2] = *reinterpret_cast<const uint32_t*>(p + ks * 16 + 8 + 2 * tig);
                }
            }
#pragma unroll
        for (int ks = 0; ks < 2; ++ks)
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint16_t *a = row(vc, ks * 16 + i * 8 + 2 * tig), *b = row(vc, ks * 16 + i * 8 + 2 * tig + 1);
#pragma unroll
                for (int m = 0; m < DW / 16; ++m)
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        const int d = m * 16 + r * 8 + gid;
                        f.v[m][ks][r + 2 * i] = (uint32_t) a[d] | ((uint32_t) b[d] << 16);
                    }
            }
    };
    float acc[NH / 8][DW / 16][4];
#pragma unroll
    for (int nt = 0; nt < NH / 8; ++nt)
#pragma unroll
        for (int m = 0; m < DW / 16; ++m) acc[nt][m][0] = acc[nt][m][1] = acc[nt][m][2] = acc[nt][m][3] = 0.0f;
    // softmax rows: 4 threads a head (t / 4), 8 cells each; the running maximum and sum in all four
    const int hs = t >> 2, sub = t & 3;
    float M = -INFINITY, L = 0.0f;
    KV f[2];
    if (u0 < u1) load(u0, f[0]);
    int b = 0;
    for (int c0 = u0; c0 < u1; c0 += CH, b ^= 1) {
        if (c0 + CH < u1) load(c0 + CH, f[b ^ 1]);   // (the next chunk's, under this one's products)
        const KV& F = f[b];
#pragma unroll
        for (int nt = 0; nt < NH / 8; ++nt)
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int ks = 0; ks < DW / 16; ++ks) {
                    mma(c, F.k[m][ks], qb[nt][ks]);
                    if constexpr (QLO) mma(c, F.k[m][ks], ql[nt][ks]);
                }
                float* o = &S.part[w][nt * 8 + 2 * tig][m * 16 + gid];
                o[0] = c[0];
                o[PS] = c[1];
                o[8] = c[2];
                o[PS + 8] = c[3];
            }
        uint32_t mask[2];   // (the row bits of this thread's 8 cells, a byte a cell)
        {
            mask[0] = mask[1] = 0u;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int e = c0 + sub * 8 + i;
                if (e < u1) mask[i >> 2] |= (uint32_t) um[e] << ((i & 3) * 8);
            }
        }
        __syncthreads();
        {
            float x[8];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                float4 a = *reinterpret_cast<const float4*>(&S.part[0][hs][sub * 8 + j * 4]);
#pragma unroll
                for (int i = 1; i < NW; ++i) {
                    const float4 y = *reinterpret_cast<const float4*>(&S.part[i][hs][sub * 8 + j * 4]);
                    a.x += y.x; a.y += y.y; a.z += y.z; a.w += y.w;
                }
                x[j * 4] = a.x; x[j * 4 + 1] = a.y; x[j * 4 + 2] = a.z; x[j * 4 + 3] = a.w;
            }
            const int row = hs / GH;
            float mx = M;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                x[i] = (mask[i >> 2] >> ((i & 3) * 8 + row)) & 1u ? x[i] * qdown : -INFINITY;
                mx = fmaxf(mx, x[i]);
            }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            const float a = M == -INFINITY ? 0.0f : exp2f(M - mx);
            float sum = 0.0f;
            uint32_t ph[4];
#pragma unroll
            for (int i = 0; i < 8; i += 2) {
                const float e0 = x[i] == -INFINITY ? 0.0f : exp2f(x[i] - mx);
                const float e1 = x[i + 1] == -INFINITY ? 0.0f : exp2f(x[i + 1] - mx);
                sum += e0 + e1;
                ph[i >> 1] = h2bits(__floats2half2_rn(e0 * 16384.0f, e1 * 16384.0f));   // (small weights stay normal)
            }
            sum += __shfl_xor_sync(0xffffffffu, sum, 1);
            sum += __shfl_xor_sync(0xffffffffu, sum, 2);
            *reinterpret_cast<uint4*>(&S.p[hs][sub * 8]) = make_uint4(ph[0], ph[1], ph[2], ph[3]);
            if (sub == 0) S.alpha[hs] = a;
            L = L * a + sum;
            M = mx;
        }
        __syncthreads();
#pragma unroll
        for (int nt = 0; nt < NH / 8; ++nt) {
            uint32_t pb[2][2];
#pragma unroll
            for (int ks = 0; ks < 2; ++ks)
#pragma unroll
                for (int i = 0; i < 2; ++i)
                    pb[ks][i] = *reinterpret_cast<const uint32_t*>(&S.p[nt * 8 + gid][ks * 16 + i * 8 + 2 * tig]);
            const float a0 = S.alpha[nt * 8 + 2 * tig], a1 = S.alpha[nt * 8 + 2 * tig + 1];
#pragma unroll
            for (int m = 0; m < DW / 16; ++m) {
                float* c = acc[nt][m];
                c[0] *= a0; c[1] *= a1; c[2] *= a0; c[3] *= a1;
                mma(c, F.v[m][0], pb[0]);
                mma(c, F.v[m][1], pb[1]);
            }
        }
        __syncthreads();
    }
    // the split's partials, attn_merge_kernel's format: [row * n_head + head][split][D + 2], the maximum in nats
    const auto out = [&](int h) {
        return part_out + (((size_t) (g * GR + h / GH) * n_head + kvh * GH + h % GH) * nsp + sp) * (D + 2);
    };
#pragma unroll
    for (int nt = 0; nt < NH / 8; ++nt) {
        if (nt >= nr) break;   // (GH == 8: a tile of heads a row)
#pragma unroll
        for (int m = 0; m < DW / 16; ++m)
#pragma unroll
            for (int i = 0; i < 4; ++i)
                out(nt * 8 + 2 * tig + (i & 1))[w * DW + m * 16 + (i >> 1) * 8 + gid] = acc[nt][m][i] * (1.0f / 16384.0f);
    }
    if (sub == 0 && hs < nr * GH) {
        float* o = out(hs);
        o[D] = M == -INFINITY ? M : M * 0.6931471805599453f;
        o[D + 1] = L;
    }
#endif
}

bool device_ok(int bytes) {
#if defined(__HIPCC__)
    (void) bytes;
    return false;
#else
    static int state[64] = {};   // 0 unknown, 1 yes, 2 no
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (state[dev] == 0) {
        int major = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        const bool ok = major >= 8 &&
            cudaFuncSetAttribute(qsa_group_attn_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) == cudaSuccess &&
            cudaFuncSetAttribute(qsa_group_attn_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) == cudaSuccess;
        if (!ok) cudaGetLastError();
        state[dev] = ok ? 1 : 2;
    }
    return state[dev] == 1;
#endif
}
}  // namespace

static size_t groups_of(int rows) { return (size_t) (rows + GR - 1) / GR; }
size_t qsa_group_scratch_bytes(int rows, int cap) {
    const size_t g = groups_of(rows);
    return g * GR * cap * 5 + g * 4 + 64;
}
size_t qsa_group_part_floats(int rows, int n_head) { return (size_t) rows * n_head * kQsaGroupSplit * (D + 2); }
int qsa_group_splits(int rows, int n_head_kv) {
    static const int env = [] { const char* v = std::getenv("STRATA_Q4X_QSA_SPLIT"); return v != nullptr ? std::atoi(v) : 0; }();
    if (env > 0) return std::min(env, kQsaGroupSplit);
    static int sms[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return kQsaGroupSplit; }
    if (sms[dev] == 0 && cudaDeviceGetAttribute(&sms[dev], cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) sms[dev] = 128;
    // a block fills an SM: the split whose waves of blocks times a block's share is the least (256 rows, 2 KV heads on
    // 170 SMs: 5 splits are 2 waves of a fifth, 8 are 4 waves of an eighth)
    const int per = (int) groups_of(rows) * n_head_kv;
    int best = kQsaGroupSplit;
    double cost = 1e30;
    for (int n = 1; n <= kQsaGroupSplit; ++n) {
        const double c = ((per * n + sms[dev] - 1) / sms[dev] + 0.15) / n;
        if (c < cost) { cost = c; best = n; }
    }
    return best;
}

bool qsa_group_attn(const float* q, const uint16_t* kc, const uint16_t* vc, const int32_t* ids, const int32_t* steps,
                    int cap, int rows, int cells, int n_head, int n_head_kv, int head_dim, float scale, void* scratch,
                    float* part, int splits, cudaStream_t s) {
    if (rows <= 0) return true;
    if (head_dim != D || n_head != GH * n_head_kv || cap <= 0 || !device_ok((int) sizeof(ASmem))) return false;
    const size_t g = groups_of(rows);
    int32_t* un = (int32_t*) scratch;
    int32_t* uid = un + (g + 3) / 4 * 4;
    uint8_t* um = (uint8_t*) (uid + g * GR * cap);
    static const bool qlo = [] { const char* v = std::getenv("STRATA_Q4X_QSA_QLO"); return v != nullptr && std::atoi(v) != 0; }();
    qsa_union_kernel<<<(unsigned) g, UT, 0, s>>>(ids, steps, cap, rows, cells, uid, um, un);
    const dim3 grid((unsigned) splits, (unsigned) n_head_kv, (unsigned) g);
    const float sl2 = scale * 1.4426950408889634f;
    if (qlo) qsa_group_attn_kernel<true><<<grid, NW * 32, sizeof(ASmem), s>>>(q, kc, vc, uid, um, un, cap, rows, n_head_kv, sl2, part, splits);
    else qsa_group_attn_kernel<false><<<grid, NW * 32, sizeof(ASmem), s>>>(q, kc, vc, uid, um, un, cap, rows, n_head_kv, sl2, part, splits);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) std::fprintf(stderr, "qsa_group_attn: %s\n", cudaGetErrorString(e));
    return e == cudaSuccess;
}

}  // namespace strata::kernels
