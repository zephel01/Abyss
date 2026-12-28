// src/kernels/cuda/qsa_group_attn.cu - see include/strata/kernels/qsa_group_attn.hpp.
#include "strata/kernels/qsa_group_attn.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

constexpr int D = 256, GH = 8, GR = kQsaGroupRows;
constexpr int CH = 32;                                            // cells a chunk
constexpr int NW = 8;                                             // warps a block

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
// A warp takes one row of the group (its 8 heads of this KV head) over whole cells: k = all 256 dims, so no sums between
// warps. A chunk's cells come whole - 512 B of K, 512 B of V a copy instruction - into one of two shared-memory buffers.
// (v1.3.307 and before: a warp 32 dims of all 64 heads, 4 bytes a thread from eight cells a load: 2-3x slower.)
constexpr int CW = 33;    // 16-byte words a cell's row: 32 and one of padding (eight rows on distinct banks)
struct ASmem {
    uint4 k[2][CH][CW], v[2][CH][CW];
    __half p[NW][GH][CH + 8];   // (80 B a head: 16-byte steps)
};
__device__ __forceinline__ void cp16(void* sm, const void* gm) {
#if STRATA_GA_SM80
    const unsigned s = (unsigned) __cvta_generic_to_shared(sm);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gm));
#endif
}
template <bool QLO>
__global__ void __launch_bounds__(NW * 32, 1)
qsa_group_attn_kernel(const float* __restrict__ q, const uint16_t* __restrict__ kc, const uint16_t* __restrict__ vc,
                      const int32_t* __restrict__ uid, const uint8_t* __restrict__ um, const int32_t* __restrict__ un,
                      int cap, int rows, int n_head_kv, float scale_log2, float* __restrict__ part_out, int nsp) {
#if STRATA_GA_SM80
    static_assert(NW == GR && GH == 8);
    extern __shared__ __align__(16) unsigned char raw[];
    ASmem& S = *reinterpret_cast<ASmem*>(raw);
    const int sp = blockIdx.x, kvh = blockIdx.y, g = blockIdx.z;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, gid = lane >> 2, tig = lane & 3;
    const int n_head = n_head_kv * GH, row = g * GR + w;
    const bool live = row < rows;   // (a short last group: the other warps only copy)
    uid += (size_t) g * GR * cap;
    um += (size_t) g * GR * cap;
    const int U = un[g], seg = ((U + nsp - 1) / nsp + CH - 1) / CH * CH;
    const int u0 = min(U, sp * seg), u1 = min(U, u0 + seg);

    // q (B fragments: n = head gid, k = the dims of words tig * 8 .. + 7 of a cell's row) times a power of two: the
    // row's largest value near 2^12 in FP16
    float qf[8][4][2];   // [word][pair][2]
    const float* qp = q + ((size_t) (live ? row : 0) * n_head + kvh * GH + gid) * D + tig * 64;
    float qm = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int i = 0; i < 4; i += 2) {
            const float4 x = *reinterpret_cast<const float4*>(qp + j * 8 + i * 2);
            qf[j][i][0] = x.x; qf[j][i][1] = x.y; qf[j][i + 1][0] = x.z; qf[j][i + 1][1] = x.w;
            qm = fmaxf(qm, fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w))));
        }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);
    const float qup = ldexpf(1.0f, 12 - qe), qdown = ldexpf(scale_log2, qe - 12);
    uint32_t qb[8][4], ql[QLO ? 8 : 1][4];
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float x = qf[j][i][0] * qup, y = qf[j][i][1] * qup;
            const __half2 hi = __floats2half2_rn(x, y);
            qb[j][i] = h2bits(hi);
            if constexpr (QLO) {
                const float2 f = __half22float2(hi);
                ql[j][i] = h2bits(__floats2half2_rn(x - f.x, y - f.y));
            }
        }

    // a chunk's cell ids (this warp's CH / NW copies) and the row bits of this thread's four cells gid + 8 i, read one
    // chunk ahead of their use: the copies must not wait for the ids' own trip to memory
    struct Ids { int c[CH / NW]; uint32_t mask; };
    const auto ids_of = [&](int c0, Ids& d) {
#pragma unroll
        for (int i = 0; i < CH / NW; ++i) d.c[i] = uid[min(c0 + w * (CH / NW) + i, u1 - 1)];   // (past the end: the last cell again, its weight is zero)
        d.mask = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int e = c0 + i * 8 + gid;
            if (e < u1) d.mask |= (uint32_t) um[e] << (i * 8);
        }
    };
    const auto issue = [&](const Ids& d, int b) {
#pragma unroll
        for (int i = 0; i < CH / NW; ++i) {
            const size_t at = ((size_t) d.c[i] * n_head_kv + kvh) * D + lane * 8;
            cp16(&S.k[b][w * (CH / NW) + i][lane], kc + at);
            cp16(&S.v[b][w * (CH / NW) + i][lane], vc + at);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    float acc[16][4];   // V^T p: rows = dims (word gid + 8 k, value j: [k * 4 + j / 2][j & 1]), columns = heads 2 tig, + 1
#pragma unroll
    for (int m = 0; m < 16; ++m) acc[m][0] = acc[m][1] = acc[m][2] = acc[m][3] = 0.0f;
    float M[2] = {-INFINITY, -INFINITY}, L[2] = {0.0f, 0.0f};   // heads 2 tig, + 1: the running maximum and sum
    Ids cur, next;
    if (u0 < u1) {
        ids_of(u0, cur);
        ids_of(u0 + CH, next);
        issue(cur, 0);
    }
    int b = 0;
    for (int c0 = u0; c0 < u1; c0 += CH, b ^= 1) {
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        const uint32_t mask = cur.mask;
        if (c0 + CH < u1) {   // (the next chunk's copies, under this one's products)
            issue(next, b ^ 1);
            cur = next;
            ids_of(c0 + 2 * CH, next);
        }
        if (live) {
            float c[2][4];
#pragma unroll
            for (int m = 0; m < 2; ++m) c[m][0] = c[m][1] = c[m][2] = c[m][3] = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j)
#pragma unroll
                for (int m = 0; m < 2; ++m) {
                    const uint4 x = S.k[b][m * 16 + gid][tig * 8 + j], y = S.k[b][m * 16 + gid + 8][tig * 8 + j];
                    const uint32_t a0[4] = {x.x, y.x, x.y, y.y}, a1[4] = {x.z, y.z, x.w, y.w};
                    mma(c[m], a0, qb[j]);
                    mma(c[m], a1, qb[j] + 2);
                    if constexpr (QLO) {
                        mma(c[m], a0, ql[j]);
                        mma(c[m], a1, ql[j] + 2);
                    }
                }
            // the softmax over the row's cells of this chunk
            float al[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                float x[4], mx = M[h];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    x[i] = (mask >> (i * 8 + w)) & 1u ? c[i >> 1][(i & 1) * 2 + h] * qdown : -INFINITY;
                    mx = fmaxf(mx, x[i]);
                }
#pragma unroll
                for (int o = 4; o < 32; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                al[h] = M[h] == -INFINITY ? 0.0f : exp2f(M[h] - mx);
                float sum = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float e = x[i] == -INFINITY ? 0.0f : exp2f(x[i] - mx);
                    sum += e;
                    S.p[w][2 * tig + h][i * 8 + gid] = __float2half_rn(e * 16384.0f);   // (small weights stay normal)
                }
#pragma unroll
                for (int o = 4; o < 32; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                L[h] = L[h] * al[h] + sum;
                M[h] = mx;
            }
            __syncwarp();
            uint32_t pb[2][2];
#pragma unroll
            for (int ks = 0; ks < 2; ++ks)
#pragma unroll
                for (int i = 0; i < 2; ++i)
                    pb[ks][i] = *reinterpret_cast<const uint32_t*>(&S.p[w][gid][ks * 16 + i * 8 + 2 * tig]);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t a[4][2][4];   // [fragment][16 cells]
#pragma unroll
                for (int ks = 0; ks < 2; ++ks)
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const uint4 x = S.v[b][ks * 16 + i * 8 + 2 * tig][gid + 8 * k], y = S.v[b][ks * 16 + i * 8 + 2 * tig + 1][gid + 8 * k];
                        const uint32_t xs[4] = {x.x, x.y, x.z, x.w}, ys[4] = {y.x, y.y, y.z, y.w};
#pragma unroll
                        for (int m = 0; m < 4; ++m) {
                            a[m][ks][2 * i] = (xs[m] & 0xffffu) | ys[m] << 16;
                            a[m][ks][2 * i + 1] = xs[m] >> 16 | (ys[m] & 0xffff0000u);
                        }
                    }
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    float* o = acc[k * 4 + m];
                    o[0] *= al[0]; o[1] *= al[1]; o[2] *= al[0]; o[3] *= al[1];
                    mma(o, a[m][0], pb[0]);
                    mma(o, a[m][1], pb[1]);
                }
            }
        }
        __syncthreads();
    }
    if (!live) return;
    // the split's partials, attn_merge_kernel's format: [row * n_head + head][split][D + 2], the maximum in nats
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        float* o = part_out + (((size_t) row * n_head + kvh * GH + 2 * tig + h) * nsp + sp) * (D + 2);
#pragma unroll
        for (int k = 0; k < 4; ++k)
#pragma unroll
            for (int j = 0; j < 4; ++j)   // (a row's D + 2 floats: 8-byte stores)
                *reinterpret_cast<float2*>(o + (gid + 8 * k) * 8 + j * 2) =
                    make_float2(acc[k * 4 + j][h] * (1.0f / 16384.0f), acc[k * 4 + j][2 + h] * (1.0f / 16384.0f));
        if (gid == 0) {
            o[D] = M[h] == -INFINITY ? M[h] : M[h] * 0.6931471805599453f;
            o[D + 1] = L[h];
        }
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
