// common.h - argument structs shared by the host (C++) and the kernels (Metal), and kernel-side helpers.
#pragma once
#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#else
#include <cstdint>
#endif

#define GEMV_NSG 4      // simdgroups a threadgroup
#define GEMV_NR 2       // rows a simdgroup

struct GemvArgs {
    uint32_t K, M;            // y[M] = W[M, K] . x[K]
    uint32_t use_ids;         // batch b reads matrix ids[b] (routed experts), else matrix b
    uint32_t x_bstride;       // floats between the batch's inputs (0: one shared x)
    uint32_t y_bstride;       // floats between the batch's outputs
    uint32_t pad;
    uint64_t row_bytes;       // bytes of one row of W
    uint64_t w_bstride;       // bytes between the matrices of a stacked tensor
};

// mm_<type> (prefill GEMM): Y[t][m] = sum_k W[m][k] X[t][k] for t < T, m < M (x + t x_stride, y + t y_stride, floats)
struct MmArgs {
    uint32_t K, M, T;
    uint32_t x_stride, y_stride;
    uint32_t pad;
    uint64_t row_bytes;
};

// G2: moe_map / mm_id_<type> (mm.metal)
#define MOE_MAP_ROWS 16384   // T x k at most (2048 x 8); moe_map keeps a byte a row in threadgroup memory
struct MoeMapArgs { uint32_t T, k, n_exp, eid_stride, wmax, pad[3]; };
struct MmIdArgs {
    uint32_t K, M, k, wmax;
    uint32_t x_ts, x_ss, y_ts, y_ss;   // floats a token and a slot apart
    uint64_t row_bytes, w_bstride;
};

struct EmbedArgs { uint32_t p, E, hc, pad; uint64_t row_bytes; };
struct RmsArgs { uint32_t n, w_stride; float eps; uint32_t pad; };
struct HcArgs { uint32_t E, hc, nlo, has_inject; };
struct GdnArgs { uint32_t C, HK, HV, S; uint32_t first; float eps; uint32_t pad0, pad1; };
struct AttnPrepArgs {
    uint32_t p, H, KV, D;        // position, q heads, kv heads, head dim
    uint32_t IH, ID, n_rot, G;   // indexer heads, indexer dim, rope dims, compress ratio
    float eps; uint32_t rows, pad1, pad2;   // rows: attn_prep only the kv and ik groups (an MTP row in a prefill)
};
struct QsaArgs { uint32_t nblk, budget, ID, IH; };
struct AttnArgs { uint32_t n, complete, use_sel, H; uint32_t KV, D, G; float scale; };
// split-K attention (step 2.5): the kept cells cut into nseg segments, one threadgroup a (segment, head), then merged
// in segment order.  nseg is fixed (ATTN_NSEG) so the sums do not depend on anything but the position.
#define ATTN_NSEG 8
struct AttnSplitArgs {
    uint32_t n, complete, use_sel, H;    // cells so far, complete blocks, a block list is used, q heads
    uint32_t KV, D, G, nseg;             // kv heads, head dim, block size, segments
    uint32_t nsel; float scale; uint32_t pad0, pad1;   // blocks in the list
};
struct TopkArgs { uint32_t n, k, norm, pad; };
// MTP 段 5: the experts NC columns chose, as their union.  un[0] = the union's size n, un[1 + i] = its expert i,
// un[1 + MOE_UMAX + i] = the slots: bits 4c..4c+3 the expert's place in column c's top-k (15: column c did not choose
// it).  The union GEMVs read an expert's rows once for every column that chose it.
#define MOE_UMAX 64
struct UnionArgs { uint32_t nc, k, cs, n_exp; };
// xcs / ycs: floats between the columns of x / y; xss / yss: floats between the slots of a column (0: one x)
struct UnArgs { uint32_t K, M, xcs, ycs, xss, yss, pad0, pad1; uint64_t row_bytes, w_bstride; };
struct CombineArgs { uint32_t E, hc, k, pad; };
// step 3b: hc_pre (pend: 0 none, 1 R_c += inj_c y, 2 the same with y = sum_r wt_r d_r + sigmoid(sg) d_shared)
struct HcPreArgs { uint32_t E, hc, pend, k; float eps; uint32_t pad0, pad1, pad2; };
struct HcUpArgs { uint32_t E, hc, nlo, has_inject; uint64_t row_bytes; };
// MTP 段 4: hc_up8 with NC columns (column strides of t, xn, x, inj in floats)
struct HcUpNArgs { uint32_t E, hc, nlo, has_inject; uint64_t row_bytes; uint32_t ts, xns, xs, is; };
#define HC_MAX 4          // hc_up: streams a simdgroup combines
#define HC_NLO_MAX 512    // hc_up: lo in threadgroup memory
struct PleGatherArgs {
    uint32_t p, eos, hpn, ngram;
    uint64_t row_bytes;
    uint64_t mult[4];
    uint64_t size[16];
    uint64_t off[16];
};
// ABYSS_PLE=host (docs/metal/SMALL_MAC.ja.md 3.3): the rows the host copied into the staging ring, position p at slot
// p % ring (slot: the dispatch's first position's), nh rows of row_bytes a position
struct PleStagedArgs { uint32_t slot, ring, nh, pad; uint64_t row_bytes; };
struct PleMlxArgs { uint32_t shard_rows, nshard; float wscale; uint32_t pad; };
struct PleMixArgs { uint32_t p, E, hc, ring; uint32_t kconv, dil; float eps; uint32_t pad; };
// G1 (prefill as GEMM): the _t kernels take T token columns, token tok = the grid's y (or z); s[i]: the column stride
// (elements) of the kernel's i-th column buffer, as each kernel's comment lists them; p0: the first token's position
struct TokArgs { uint32_t p0, T, n, pad; uint32_t s[8]; };
struct ArgmaxArgs { uint32_t n, chunk, nparts, p; uint32_t write_hist, pad0, pad1, pad2; };

#ifdef __METAL_VERSION__

static inline float sigm(float x) { return 1.0f / (1.0f + exp(-x)); }
static inline float silu_f(float x) { return x * sigm(x); }
// bf16 is the top half of an f32: shift it into place (no bfloat type, so M1 stays supported).
static inline float bf16f(ushort v) { return as_type<float>((uint) v << 16); }

// the sum of v over the threadgroup, the same on every thread (fixed order: deterministic)
static inline float tg_sum(float v, threadgroup float *sh, ushort tid, ushort ntg) {
    float s = simd_sum(v);
    const ushort sg = tid / 32, lane = tid % 32, nsg = (ntg + 31) / 32;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) sh[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t = 0.0f;
    for (ushort i = 0; i < nsg; ++i) t += sh[i];
    return t;
}
static inline float tg_max(float v, threadgroup float *sh, ushort tid, ushort ntg) {
    float s = simd_max(v);
    const ushort sg = tid / 32, lane = tid % 32, nsg = (ntg + 31) / 32;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) sh[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t = sh[0];
    for (ushort i = 1; i < nsg; ++i) t = max(t, sh[i]);
    return t;
}

constant float kvalues_iq4nl[16] = {-127.f, -104.f, -83.f, -65.f, -49.f, -35.f, -22.f, -10.f,
                                    1.f,    13.f,   25.f,  38.f,  53.f,  69.f,  89.f,  113.f};

// element i of an IQ4_NL row
static inline float dq_iq4nl(device const uchar *row, uint i) {
    device const uchar *b = row + (i / 32) * 18;
    const float d = (float) *(device const half *) b;
    const uint j = i % 32;
    const uchar q = b[2 + (j & 15)];
    return d * kvalues_iq4nl[j < 16 ? (q & 15) : (q >> 4)];
}

#endif
