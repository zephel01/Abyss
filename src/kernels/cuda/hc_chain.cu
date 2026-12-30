// src/kernels/cuda/hc_chain.cu - see include/strata/kernels/qwen35_fast.hpp: Qwen4-35B-A3B's hyper-connection read in one
// launch.
//
// Adapted from Basalt (MIT, third_party/basalt): src/models/qwen4exp/kernels/hc_fused_a3b.cu and what it includes
// (hc_fused*.cuh, include/basalt/kernels/*.hpp), at the 2048-wide shape and the 8-bit copy form only.  Changed: the
// copies are made from the pack's Q8_0 rows (q8_split_kernel: the same values), the launch goes through pdl_launch.
#include "strata/kernels/qwen35_fast.hpp"

#if !defined(STRATA_USE_HIP)
#include "strata/kernels/pdl.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cooperative_groups.h>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cuda_runtime_api.h>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#define HC_FUSED_N 2048
#define HC_FUSED_LR 256
// src/models/qwen4exp/kernels/hc_fused.cu - see include/basalt/models/qwen4exp/kernels/hc_fused.hpp.
//
// Built WITHOUT fast math, like fused_gr.cu, so the hc arithmetic below is fused_gr.cu's expressions compiled the
// same way.  The router part reproduces kernels built WITH fast math (the MMVF GEMV and the native top-10): those
// operations are spelled out as the flush-to-zero PTX instructions that build emits.
// include/basalt/core/cuda_cc.hpp - the one compute capability this build's kernels are compiled for.
//
// 12.0 is a discrete Blackwell card; 12.1 is the integrated Blackwell GPU of a system-on-chip. The
// build sets CHAIN_CUDA_CC (cmake/target_arch.cmake) from CMAKE_CUDA_ARCHITECTURES; every "is this card ours" check
// reads these names, so no file spells the number.
#define CHAIN_CUDA_CC 120
namespace basalt_hc::core {
inline constexpr int kCudaCC = CHAIN_CUDA_CC;
///< 120 or 121
inline constexpr int kCudaCCMajor = kCudaCC / 10;
inline constexpr int kCudaCCMinor = kCudaCC % 10;
/// Whether a card of compute capability major.minor runs this build's main kernels.
inline constexpr bool cuda_cc_is_ours(int major, int minor) { return major == kCudaCCMajor && minor == kCudaCCMinor; }
/// Whether any CUDA device of this process is an integrated GPU (cudaDevAttrIntegrated), asked once.
inline bool any_integrated_device() {
    static const bool any = [] {
        int n = 0;
        if (cudaGetDeviceCount(&n) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        for (int d = 0; d < n; ++d) {
            int integrated = 0;
            if (cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, d) == cudaSuccess && integrated != 0) return true;
            (void) cudaGetLastError();
        }
        return false;
    }();
    return any;
}
/// cudaMemcpy, whose host-to-device copy has landed when this returns.
///
/// cudaMemcpy from pageable host memory may return once the bytes are staged, before they reach the device (the runtime's
/// documentation says so). On a discrete card nothing in the engine has been seen to notice. On the integrated GPU it
/// does, on Windows and on Linux alike: a pageable copy of a table, then a kernel launched on a non-blocking stream,
/// then a copy of one word of that table on the same stream, then that stream synchronized, leaves the OLD word in
/// some 190 of 200 tries - the first copy lands after the last. Synchronizing the default stream after the pageable
/// copy makes it land (0 of 200); so does a copy through a stream of its own. A discrete card takes cudaMemcpy alone,
/// as before; with an integrated GPU in the machine every copy towards a device is followed by that synchronize, which
/// waits for no non-blocking stream.
inline cudaError_t device_copy(void* dst, const void* src, size_t count, cudaMemcpyKind kind) {
    const cudaError_t e = cudaMemcpy(dst, src, count, kind);
    if (e != cudaSuccess || kind == cudaMemcpyDeviceToHost || kind == cudaMemcpyDeviceToDevice || !any_integrated_device())
        return e;
    return cudaStreamSynchronize(nullptr);   // the default stream: the staged bytes have reached the device
}
}  // namespace basalt_hc::core
namespace basalt_hc::kernels {
struct HcFusedArgs {
    int T = 0;                          ///< tokens, 1..8; token t's rows at the fixed strides below
    int n_embd = 2560;                  ///< the width: Flash-Next's, or 2048 (hc_lr 256, no router)
    const float* R = nullptr;           ///< [T][hc * n_embd]
    float* R_out = nullptr;             ///< == R for the in-place update
    bool apply = false;                 ///< fold the previous half's write
    const float* bo_prev = nullptr;     ///< [T][n_embd]
    /// Or (when c_parts): bo_prev formed here as the routed experts' combine, native_moe_combine_multi's arithmetic
    /// and order: sum of c_w[t][j] * c_parts[t][j] over the c_k picks, plus c_shared[t] (null: none)
    const float* c_parts = nullptr;     ///< [T][c_k][n_embd]
    const float* c_w = nullptr;         ///< [T][c_k]
    const float* c_shared = nullptr;    ///< [T][n_embd]
    int c_k = 0;
    const float* inj_prev = nullptr;    ///< [T][hc]
    const float* w_norm = nullptr;      ///< [hc * n_embd] f32
    const uint16_t* w_down = nullptr;   ///< bf16 [hc_lr][hc * n_embd]
    const uint16_t* w_up = nullptr;     ///< bf16 [hc * n_embd][hc_lr]
    const uint16_t* w_inject = nullptr; ///< bf16 [hc][hc * n_embd], or null
    float eps = 1e-6f;
    float* lo = nullptr;                ///< [T][hc_lr]
    float* rs = nullptr;                ///< [T][hc]
    float* inject_out = nullptr;        ///< [T][hc] (when w_inject)
    float* mixed = nullptr;             ///< [T][n_embd]
    float* xn = nullptr;                ///< scratch [T][hc * n_embd]
    const uint16_t* w_router = nullptr; ///< bf16 [512][n_embd], or null (no router)
    float* logits = nullptr;            ///< [T][512]
    int32_t* ids = nullptr;             ///< [T][10]
    float* weights = nullptr;           ///< [T][10]
    /// mixed's q8_1 rows (36-byte blocks, [T][n_embd / 32]), or null: written by the router items, or without a
    /// router by the up slices
    void* xq = nullptr;
    /// With a router: the shared expert's gate-input row (bf16 [n_embd], 16-byte aligned), or null.  The router items
    /// dot it with mixed as a router row (the MMVF's arithmetic) and write sigmoid of the dot per token to gate_sh, as
    /// shared_expert_multi's gate kernel does.
    const uint16_t* w_gate_sh = nullptr;
    float* gate_sh = nullptr;           ///< [T]
    /// With a router: mixed's q8_1 rows as native_quantize_q8_1 writes them ([T][n_embd / 32]), or null
    void* xq_sh = nullptr;
    const void* pf[4] = {nullptr, nullptr, nullptr, nullptr};
    size_t pf_bytes[4] = {0, 0, 0, 0};
    /// let the next kernel in at the start (its blocks take the SMs this read's blocks leave)
    bool next_early = false;
    /// A read with a router and xq may also count its progress for a kernel that starts before it ends (device, three
    /// words): each router item adds one to pub_ctr[0] once its share of xq is written (hc_fused_pub_arrivals() in
    /// all), the top-10 adds one to pub_ctr[1] once the ids and weights are, and the last up slice adds one to
    /// pub_ctr[2] once mixed is complete.  Null: no counts.
    unsigned* pub_ctr = nullptr;
    /// 8-bit copies of w_down / w_up / w_inject (int8, one f16 scale per 32 consecutive values of a row); null: found
    /// from the copies hc8_prepare / hc8_register registered for the bf16 matrices (every read needs them).
    const int8_t* q_down = nullptr;
    const uint16_t* s_down = nullptr;   ///< f16 [hc_lr][hc * n_embd / 32]
    const int8_t* q_up = nullptr;
    const uint16_t* s_up = nullptr;     ///< f16 [hc * n_embd][16] (hc_lr / 32 used)
    const int8_t* q_inject = nullptr;
    const uint16_t* s_inject = nullptr; ///< f16 [hc][hc * n_embd / 32]
    /// The int8-row copies of w_down and w_up (the pack's dense_i8: int8 codes, then one FP32 scale a row), or null.
    /// Set (both), the down and up products take Q8_1 activations (x = R' * w_norm per half-stream, lo) in the int8-row
    /// form's chain (native_mmvq.hpp's planes chain: each 32-value block's exact integer dot times s_row * d_x, four
    /// chains over the blocks, (c0 + c1) + (c2 + c3)); a window of more than a tile's tokens then runs as int8 tensor-core
    /// products over the whole window (xn its up logits), the same bits. Without a router.
    const int8_t* i8_down = nullptr;    ///< [hc_lr][hc * n_embd], scales [hc_lr] right after
    const int8_t* i8_up = nullptr;      ///< [hc * n_embd][hc_lr], scales [hc * n_embd] right after
    /// Optional BF16 tap output ([T][tap_ld], written at offset 0 of each row) fused into the mixed epilogue.
    uint16_t* tap_bf16 = nullptr;
    int64_t tap_ld = 0;
};
}  // namespace basalt_hc::kernels
#if defined(__CUDACC__)
namespace basalt_hc::kernels {
__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
/// Lets the next kernel on the stream (launched as a programmatic dependent) start once every block of this grid has
/// called it or exited.  Scheduling only: the dependent still reads this grid's results after its pdl_wait().
__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
}  // namespace basalt_hc::kernels
#endif
namespace basalt_hc::kernels {
inline constexpr bool kKernelStamps = false;
}  // namespace basalt_hc::kernels
// include/basalt/kernels/q8_1_finite.hpp - the q8_1 activation block's scale and sum, kept finite.
//
// A q8_1 block stores its scale d = amax / 127 and the sum of its 32 raw activations as fp16. A sum past 65504 (one
// massive-activation dimension among 32 values is enough) rounds to inf, and d does past amax = 8.3M; the dot
// products then read inf * 0 = NaN, and a NaN in the residual ends as one token repeated.
// Clamped to the largest finite half, such a block gives an approximate product instead of NaN, and the values are held to the int8 range they then exceed. Every block that was finite before is stored bit for
// bit as before: values in (65504, 65520) round to 65504 anyway, and a finite block's |x / d| is at most 127. A NaN
// stays NaN (the comparisons are false for it), so DBG_NAN still sees one.
// include/basalt/kernels/f16_bits.hpp - the fp16 conversions, written out, as bits.
//
// WHY THIS IS NOT `__float2half`.  `__float2half` has been seen producing wrong bits (not a rounding difference)
// for some values, and the cause was never isolated (it is either `__float2half` itself or `__half_as_ushort`), so
// the kernels use the version below.  A converter whose failure mode is silent wrong bits lives in one copy, and
// the kernels and their TESTS include it, the test checking it against vectors generated by numpy's float16 (an
// oracle that shares no code with this).
//
// The rounding is ROUND-TO-NEAREST-EVEN, which is what numpy's `.astype(np.float16)` does and what IEEE-754
// specifies for the default mode.  The three interesting regimes are all handled explicitly and all three are
// covered by the test's oracle vectors:
//
//   * normal      - exponent fits, mantissa is rounded from 13 surviving bits with a sticky remainder
//   * subnormal    - the implicit 1 is restored and the result is shifted right, so the rounding point MOVES
//   * overflow     - exp >= 31 saturates to inf (0x7C00) and keeps the sign; a NaN input stays a NaN
//
// `f32_from_f16` deliberately does NOT round: it is for comparing against a reference that holds the same
// bits, so it only has to be exact.
namespace basalt_hc::kernels {
constexpr float kHalfMax = 65504.0f;
__device__ __forceinline__ float q8_1_finite(const float v) {
    return fabsf(v) > kHalfMax ? copysignf(kHalfMax, v) : v;
}
/// The block's quantized value of `xi` for the (finite) scale `d`; `amax` = 0 is an all-zero block.
__device__ __forceinline__ int8_t q8_1_quant(const float xi, const float d, const float amax) {
    if (amax == 0.0f) return 0;
    const float q = roundf(xi / d);
    return (int8_t) (q > 127.0f ? 127.0f : q < -127.0f ? -127.0f : q);
}
__device__ __forceinline__ half2 q8_1_ds(const float d, const float sum) {
    return make_half2(__float2half(q8_1_finite(d)), __float2half(q8_1_finite(sum)));
}
namespace {
// the widths: Flash-Next's, or another shape's where a translation unit defines them before including this file
// (hc_fused_a3b.cu); the router part stays Flash-Next's (512 experts, top-10) and runs for that shape only
constexpr int N = HC_FUSED_N;
// n_embd
constexpr int HC = 4;
// streams
constexpr int D = N * HC;
// 10240 at Flash-Next's width
constexpr int LR = HC_FUSED_LR;
// hc_lr
constexpr int NE = 512;
// experts
constexpr int KT = 10;
// routed per token
constexpr int MAXT = 8;
// tokens of one read (a tile)
constexpr int kHcMaxWindow = 256;
// tokens of a window the read tiles
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
constexpr int NRT = 81;
// router items: the experts split over this many CTAs
constexpr int SMEM = 98 * 1024;
// dynamic shared memory per CTA
constexpr int RT_MAX_ROWS = (NE + NRT - 1) / NRT;
// router rows per router item
static_assert(NE / NRT < RT_MAX_ROWS, "router item 0 has a spare row");
// down items over half-streams (no norm tasks)
constexpr int CN_HS = 2 * HC;
// half-streams
constexpr int CN_W = N / 2;
// elements per half-stream
constexpr int CN_RG = 32;
// w_down rows per item
constexpr int CN_G = LR / CN_RG;
// row groups
constexpr int CN_ND = CN_G * CN_HS + CN_HS;
// items: w_down's, then w_inject's (one per half-stream)
constexpr int CN_ROWS = LR + HC;
// dot products per (token, half-stream): w_down's rows, then w_inject's
constexpr int CN_SB = CN_W / 32 * 2;
// scale bytes per row and half-stream
constexpr int CN_WB = CN_RG * CN_W;
// weight bytes in shared memory
constexpr int CN_SWB = 4 * CN_SB;
// scale bytes per warp's four rows
constexpr int CN_SWT = 384;
// tensor copies: a warp's scales on their own 128-byte aligned run
constexpr int CN_XOFF = CN_WB + WARPS * CN_SWT;
// x after the weights and scales
constexpr int CN_MIN_NU = N / 32;
// up slices of 32 columns at most
constexpr int CN_PART = MAXT * CN_HS * CN_ROWS;
// floats of the dot products
constexpr int CN_SSN = MAXT * CN_HS;
// floats of the sums of squares
static_assert(LR % CN_RG == 0 && CN_W % 256 == 0 && CN_XOFF % 16 == 0 && CN_SWT >= CN_SWB && CN_SWT % 128 == 0 &&
              CN_WB % 128 == 0 && (4 * CN_W) % 128 == 0, "cn geometry");
static_assert(CN_XOFF + MAXT * CN_W * 4 <= SMEM, "cn item fits");
static_assert(32 * (4 * LR + 16) + 128 + 4 * 32 * 16 * 2 + (MAXT * (LR + 8) + 3 * MAXT * 4 * 32) * 4 + 10240 + 3 * (2 * 512 + 20) * 4 <= SMEM,
              "an 8-bit mma up slice of 32 columns with its B fragments and the top-10's dry run");
// One q8_1 block (block_q8_1) and its q8_1_store (iq_kernels_quant.cuh): lane i holds value i of block ib.
struct HcQ81 {
    half2 ds;
    int8_t qs[32];
};
__device__ __forceinline__ void hc_q8_1_store(float xi, HcQ81* __restrict__ y, int ib, int lane) {
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float d = q8_1_finite(amax / 127.0f);
    y[ib].qs[lane] = q8_1_quant(xi, d, amax);
    if (lane == 0) y[ib].ds = q8_1_ds(d, sum);
}
// The int8-row form's q8_1 blocks (x and lo, in a tile and in a wide window alike): d as q8_1_store's, each code
// round(x * (1 / d)) with the block's one correctly rounded reciprocal
__device__ __forceinline__ float hc_q8_inv(float d) { return d != 0.0f ? __frcp_rn(d) : 0.0f; }
__device__ __forceinline__ int8_t hc_q8_code(float xi, float inv) {
    const float q = roundf(xi * inv);
    return (int8_t) (q > 127.0f ? 127.0f : q < -127.0f ? -127.0f : q);
}
__device__ __forceinline__ void hc_q8_1_store_i8(float xi, HcQ81* __restrict__ y, int ib, int lane) {
    float amax = fabsf(xi);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = q8_1_finite(amax / 127.0f);
    y[ib].qs[lane] = hc_q8_code(xi, hc_q8_inv(d));
    if (lane == 0) y[ib].ds = q8_1_ds(d, 0.0f);   // (the sum: no reader)
}
// native_quantize_q8_1's arithmetic (its file is built with --use_fast_math: approximate flush-to-zero divisions)
__device__ __forceinline__ float div_approx_ftz(float a, float b) {
    float r;
    asm("div.approx.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
__device__ __forceinline__ void hc_q8_1_store_native(float xi, HcQ81* __restrict__ y, int ib, int lane) {
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float d = q8_1_finite(div_approx_ftz(amax, 127.0f));
    int8_t q = 0;
    if (amax != 0.0f) {
        const float v = roundf(div_approx_ftz(xi, d));
        q = (int8_t) (v > 127.0f ? 127.0f : v < -127.0f ? -127.0f : v);
    }
    y[ib].qs[lane] = q;
    if (lane == 0) y[ib].ds = q8_1_ds(d, sum);
}
// With no router, give each up slice a whole Q8_1 block for its warp to store.
__host__ __device__ __forceinline__ bool up_q8_inline(const HcFusedArgs& a) {
    return a.xq != nullptr && a.w_router == nullptr;
}
constexpr int NSLOT = kHcMaxWindow / MAXT;
// each counter in its own 256-byte block: the CTAs polling one do not queue behind the atomics on another
struct alignas(256) HcCtr {
    unsigned v;
};
struct HcSync {
    HcCtr q, down, up, exit, epoch;
};
__device__ HcSync g_hc_sync[NSLOT];
// A tensor map as a kernel argument. The descriptor type is aligned more strictly than the hardware needs on newer
// toolkits, and a by-value argument with that alignment is not representable on every host compiler, so the argument
// carries the bytes at the boundary the hardware requires and the kernel reads them as descriptors.
struct alignas(64) TmaDesc {
    unsigned long long w[16];
};
static_assert(sizeof(TmaDesc) == sizeof(CUtensorMap), "a descriptor argument is the descriptor's size");
struct HcLaunch {
    HcFusedArgs a;
    int nb;          // CTAs (one per SM)
    int slot;        // counter set
    int nu;          // up slices (0: every CTA past the down items)
    unsigned long long* dbg;   // bench only: per-CTA phase times [nb][16]
    int early;       // 1: the next kernel let in at the start; 2: once the previous kernel is done
    int chain;       // a later tile of a wide window: no wait at the start (the first tile's wait covers the kernel
                     // before the read), the previous tile awaited at the end instead
    float* cnp;      // [MAXT][CN_HS][CN_ROWS] the down items' dot products
    float* cns;      // [MAXT][CN_HS] the half-streams' sums of squares
    float* t10_dummy;                      // [NE] fixed logits for the top-10's dry run
    float* t10_scratch;                    // [nb][2 * KT] its outputs
    unsigned long long* lg64;              // [MAXT][NE] logits tagged with the read's epoch (tag << 32 | f32 bits)
    TmaDesc tm[6];   // q_down, s_down, q_inject, s_inject by four rows; q_up, s_up
};
// cuda.h gives the descriptor its alignas only when the compiler reports a C++11 __cplusplus, which MSVC does not
// unless the build passes /Zc:__cplusplus. A descriptor off the boundary faults when the kernel reads it, so the build
// says so at compile time rather than at launch. The boundary is named here rather than taken from the header, whose
// spelling of it changed between toolkit versions; 64 is what the hardware requires, and the newer toolkits align
// the type more strictly, which satisfies it.
static_assert(alignof(CUtensorMap) >= 64, "CUtensorMap lost its alignas: the build needs /Zc:__cplusplus");
static_assert(offsetof(HcLaunch, tm) % 64 == 0, "the TMA descriptors must sit on the map boundary");
// ---------------------------------------------------------------- primitives
__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init_nofence(uint64_t* bar, unsigned count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_init_fence() {
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__device__ __forceinline__ void mbar_init(uint64_t* bar, unsigned count) {
    mbar_init_nofence(bar, count);
    mbar_init_fence();
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, unsigned ph) {
    unsigned done = 0;
    while (!done) {
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                     : "=r"(done) : "r"(smem_u32(bar)), "r"(ph) : "memory");
    }
}
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, unsigned bytes, uint64_t* bar) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
// A 2D tensor copy (box of the map) at element coordinates (x, y) into shared memory, completing on bar.
__device__ __forceinline__ void tma_2d(void* dst, const CUtensorMap* map, int x, int y, uint64_t* bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 ::"r"(smem_u32(dst)), "l"(reinterpret_cast<uint64_t>(map)), "r"(x), "r"(y), "r"(smem_u32(bar))
                 : "memory");
}
__device__ __forceinline__ void tma_3d(void* dst, const CUtensorMap* map, int x, int y, int z, uint64_t* bar) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
                 ::"r"(smem_u32(dst)), "l"(reinterpret_cast<uint64_t>(map)), "r"(x), "r"(y), "r"(z), "r"(smem_u32(bar))
                 : "memory");
}
__device__ __forceinline__ void tma_4d(void* dst, const CUtensorMap* map, int x, int y, int z, int w, uint64_t* bar) {
    asm volatile("cp.async.bulk.tensor.4d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4, %5}], [%6];"
                 ::"r"(smem_u32(dst)), "l"(reinterpret_cast<uint64_t>(map)), "r"(x), "r"(y), "r"(z), "r"(w), "r"(smem_u32(bar))
                 : "memory");
}
__device__ __forceinline__ void prefetch_l2(const void* p, size_t bytes) {   // 16-byte aligned, multiple of 16
    const char* c = (const char*) p;
    for (size_t o = 0; o < bytes; o += 65536) {
        const unsigned sz = (unsigned) (bytes - o < 65536 ? bytes - o : 65536);
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(c + o), "r"(sz) : "memory");
    }
}
// DBG: the bench's phase times (a separate instantiation of the kernel); otherwise no code at all
template <bool DBG>
__device__ __forceinline__ void stamp(unsigned long long* dbg, int b, int i, int tid) {
    if constexpr (DBG) {
        if (dbg != nullptr && tid == 0) {
            unsigned long long t;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
            dbg[b * 16 + i] = t;
        }
    }
}
__device__ __forceinline__ unsigned ld_acquire(const unsigned* p) {
    unsigned v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
// A value carried with the read's tag in one 64-bit access: a reader that sees the tag sees the value.
__device__ __forceinline__ unsigned long long ld_tagged_raw(const unsigned long long* p) {
    unsigned long long v;
    asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void st_tagged(unsigned long long* p, float v, unsigned tag) {
    const unsigned long long x = ((unsigned long long) tag << 32) | __float_as_uint(v);
    asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" ::"l"(p), "l"(x) : "memory");
}
// Reads again, all together, every value of w whose tag is not `tag` (addr(i): its address), until none is missing.
template <int M, class F>
__device__ __forceinline__ void tagged_settle(unsigned long long (&w)[M], unsigned tag, const F& addr) {
    bool bad;
    do {
        bad = false;
#pragma unroll
        for (int i = 0; i < M; ++i)
            if ((unsigned) (w[i] >> 32) != tag) {
                w[i] = ld_tagged_raw(addr(i));
                bad = true;
            }
    } while (bad);
}
// every thread's writes so far (ordered before the increment by the barrier), then one release increment
__device__ __forceinline__ void cta_signal(unsigned* ctr, int tid) {
    __syncthreads();
    if (tid == 0) asm volatile("red.release.gpu.global.add.u32 [%0], 1;" ::"l"(ctr) : "memory");
}
// fence false: the acquire load and the barrier order the CTA's later accesses (no full fence)
__device__ __forceinline__ void cta_wait(const unsigned* ctr, unsigned target, int tid, bool fence = true) {
    if (tid == 0) {
        while (ld_acquire(ctr) < target) {}
        if (fence) __threadfence();
    }
    __syncthreads();
}
// the flush-to-zero single-precision operations of a fast-math build
__device__ __forceinline__ float fma_ftz(float a, float b, float c) {
    float d;
    asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(d) : "f"(a), "f"(b), "f"(c));
    return d;
}
__device__ __forceinline__ float add_ftz(float a, float b) {
    float d;
    asm("add.ftz.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}
__device__ __forceinline__ float sub_ftz(float a, float b) {
    float d;
    asm("sub.ftz.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}
__device__ __forceinline__ float mul_ftz(float a, float b) {
    float d;
    asm("mul.ftz.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}
__device__ __forceinline__ float max_ftz(float a, float b) {
    float d;
    asm("max.ftz.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}
__device__ __forceinline__ float ex2_ftz(float a) {
    float d;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(d) : "f"(a));
    return d;
}
__device__ __forceinline__ float rcp_ftz(float a) {
    float d;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(d) : "f"(a));
    return d;
}
__device__ __forceinline__ float expf_fast(float x) { return ex2_ftz(mul_ftz(x, 1.4426950216293335f)); }
__device__ __forceinline__ float warp_sum_ftz(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = add_ftz(v, __shfl_xor_sync(0xffffffffu, v, o, 32));
    return v;
}
__device__ __forceinline__ float warp_max_ftz(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = max_ftz(v, __shfl_xor_sync(0xffffffffu, v, o, 32));
    return v;
}
// fused_gr.cu's operations
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
// The 32-lane xor tree of `warp_sum`, for 16 values at once: four halving steps (offsets 16, 8, 4, 2) each send half
// of the values to the partner lane and add the other half, then one butterfly step (offset 1).  Every value is summed
// over exactly the pairs, in exactly the tree, of warp_sum (and a + b == b + a), so each total has warp_sum's bits;
// lanes 2m and 2m + 1 end with value m.
__device__ __forceinline__ float warp_sum16(float (&v)[16], int lane) {
#pragma unroll
    for (int o = 16, n = 8; o >= 2; o >>= 1, n >>= 1) {
        const bool h = (lane & o) != 0;
#pragma unroll
        for (int j = 0; j < n; ++j) {
            const float keep = h ? v[j + n] : v[j], send = h ? v[j] : v[j + n];
            v[j] = keep + __shfl_xor_sync(0xffffffffu, send, o);
        }
    }
    return v[0] + __shfl_xor_sync(0xffffffffu, v[0], 1);
}
__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }
// the combine's operations as its fast-math build emits them (flush-to-zero, each rounded)
__device__ __forceinline__ float cb_mul(float a, float b) { float d; asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b)); return d; }
__device__ __forceinline__ float cb_fma(float a, float b, float c) { float d; asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(d) : "f"(a), "f"(b), "f"(c)); return d; }
__device__ __forceinline__ float cb_add(float a, float b) { float d; asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b)); return d; }
// token k's previous write at element e (of n_embd): bo_prev, or the routed experts' combine formed here
// (CB: a one-token read, the only one the combine is left to; a wider read's code carries no combine)
template <bool CB>
__device__ __forceinline__ float bo_at(const HcFusedArgs& a, int k, int e) {
    if (!CB || a.c_parts == nullptr) return a.bo_prev[(size_t) k * N + e];
    const float* p = a.c_parts + (size_t) k * a.c_k * N + e;
    const float* w = a.c_w + k * a.c_k;
    float s = cb_mul(p[0], w[0]);
    for (int j = 1; j < a.c_k; ++j) s = cb_fma(p[(size_t) j * N], w[j], s);
    if (a.c_shared != nullptr) s = cb_add(s, a.c_shared[(size_t) k * N + e]);
    return s;
}
template <bool CB>
__device__ __forceinline__ float4 bo_at4(const HcFusedArgs& a, int k, int e) {
    if (!CB || a.c_parts == nullptr) return *reinterpret_cast<const float4*>(a.bo_prev + (size_t) k * N + e);
    const float* p = a.c_parts + (size_t) k * a.c_k * N + e;
    const float* w = a.c_w + k * a.c_k;
    float4 v = *reinterpret_cast<const float4*>(p);
    float w0 = w[0];
    float4 s = make_float4(cb_mul(v.x, w0), cb_mul(v.y, w0), cb_mul(v.z, w0), cb_mul(v.w, w0));
    for (int j = 1; j < a.c_k; ++j) {
        v = *reinterpret_cast<const float4*>(p + (size_t) j * N);
        const float wj = w[j];
        s = make_float4(cb_fma(v.x, wj, s.x), cb_fma(v.y, wj, s.y), cb_fma(v.z, wj, s.z), cb_fma(v.w, wj, s.w));
    }
    if (a.c_shared != nullptr) {
        v = *reinterpret_cast<const float4*>(a.c_shared + (size_t) k * N + e);
        s = make_float4(cb_add(s.x, v.x), cb_add(s.y, v.y), cb_add(s.z, v.z), cb_add(s.w, v.w));
    }
    return s;
}
// 8-bit weights: int8 with one f16 scale per G8 consecutive values of a row
constexpr int G8 = 32;
__device__ __forceinline__ float h2f(uint16_t h) { return __half2float(__ushort_as_half(h)); }
// four int8 as floats, exactly: q + 128 as the low byte of 2^23 + (q + 128), less 2^23 + 128
__device__ __forceinline__ float4 i8x4_f(uint32_t q) {
    const uint32_t u = q ^ 0x80808080u;
    return make_float4(__uint_as_float(__byte_perm(u, 0x4B000000u, 0x7650u)) - 8388736.0f,
                       __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7651u)) - 8388736.0f,
                       __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7652u)) - 8388736.0f,
                       __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7653u)) - 8388736.0f);
}
// bytes 0, 1 (HI: 2, 3) of four int8 as an f16 pair, exactly: 1024 + (q + 128), less 1152
template <bool HI>
__device__ __forceinline__ uint32_t i8x2_h2(uint32_t q) {
    const uint32_t v = __byte_perm(q ^ 0x80808080u, 0x64646464u, HI ? 0x7362u : 0x5140u);
    const __half2 h = __hsub2(*reinterpret_cast<const __half2*>(&v), __halves2half2(__ushort_as_half(0x6480), __ushort_as_half(0x6480)));
    return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ float dot8ff(const float4 w0, const float4 w1, const float4 x0, const float4 x1) {
    float acc = 0.0f;
    acc = fmaf(w0.x, x0.x, acc);
    acc = fmaf(w0.y, x0.y, acc);
    acc = fmaf(w0.z, x0.z, acc);
    acc = fmaf(w0.w, x0.w, acc);
    acc = fmaf(w1.x, x1.x, acc);
    acc = fmaf(w1.y, x1.y, acc);
    acc = fmaf(w1.z, x1.z, acc);
    acc = fmaf(w1.w, x1.w, acc);
    return acc;
}
// ---------------------------------------------------------------- the stages (block index passed in)
// ---- cn down items: item d < CN_G * CN_HS takes rows [CN_RG (d / CN_HS), +CN_RG) of the 8-bit w_down over half-stream
// h = d % CN_HS (elements [CN_W h, +CN_W)), the later items w_inject's rows over half-stream d - CN_G * CN_HS.  The item
// forms R' = R + bo * gate and x = R' * w_norm of its half-stream itself, so it waits on no other item; it writes the
// dot products with x (rs not applied) and, for the first row group, the half-stream's sum of R'^2.  The up items then
// form lo = silu(sum_c rs_c (dot_2c + dot_2c+1) / hc) (cn_lo).
struct CnRows {
    const int8_t* q;
    const uint16_t* s;
    int row0, nrows, hs;
};
__device__ __forceinline__ CnRows cn_rows(const HcFusedArgs& a, int d) {
    if (d < CN_G * CN_HS) {
        const int g = d / CN_HS;
        if (a.i8_down != nullptr) return {a.i8_down + (size_t) g * CN_RG * D, nullptr, g * CN_RG, CN_RG, d % CN_HS};
        return {a.q_down + (size_t) g * CN_RG * D, a.s_down + (size_t) g * CN_RG * (D / G8), g * CN_RG, CN_RG, d % CN_HS};
    }
    return {a.q_inject, a.s_inject, LR, HC, d - CN_G * CN_HS};
}
// Warp w's rows [4 w, 4 w + 4) (weights and scales of the half-stream) by two tensor copies into shared memory on
// bars[w], its scales at CN_SWT per warp.  False: no rows for this warp (no w_inject, or 4 * warp >= w.nrows), leaving
// the warp's barrier untouched.
// dw (non-null, the int8-row form's w_down rows): the rows' scales into dw[0..nrows), read before the dependency wait
__device__ bool cn_issue(const HcFusedArgs& a, int d, int tid, char* smem, uint64_t* bars, const CUtensorMap* tm,
                         float* dw = nullptr) {
    const CnRows w = cn_rows(a, d);
    if (w.q == nullptr) return false;
    if (dw != nullptr && a.i8_down != nullptr && w.row0 < LR && tid < w.nrows)
        dw[tid] = __ldg(reinterpret_cast<const float*>(a.i8_down + (size_t) LR * D) + w.row0 + tid);
    const int warp = tid >> 5, lane = tid & 31;
    if (4 * warp >= w.nrows) return false;
    if (lane == 0) {
        const CUtensorMap* m = w.row0 < LR ? &tm[0] : &tm[2];
        const int y = (w.row0 < LR ? w.row0 : 0) + 4 * warp;
        uint64_t* bar = &bars[warp];
        const bool i8 = w.row0 < LR && a.i8_down != nullptr;   // int8-row codes: their scales are read from global memory
        mbar_expect_tx(bar, 4 * (CN_W + (i8 ? 0 : CN_SB)));
        tma_2d(smem + 4 * warp * CN_W, m, w.hs * (CN_W / 8), y, bar);
        if (!i8) tma_2d(smem + CN_WB + warp * CN_SWT, m + 1, w.hs * (CN_W / G8), y, bar);
    }
    return true;
}
// x of the half-stream for every token into shared memory as two planes per token ([T][2][CN_W / 8] float4: floats 0-3,
// then 4-7 of each chunk of eight); with `ss`, the half-stream's sum of R'^2 per token (thread order, then the warps in
// order) into cns.
constexpr int CN_XB = CN_W / 32;
// q8_1 blocks of a half-stream
constexpr int CN_XQOFF = CN_XOFF + MAXT * CN_W * 4;
// the down item's q8_1 x after its float x: codes [T][CN_W], then
constexpr int CN_XDOFF = CN_XQOFF + MAXT * CN_W;
// each block's d as the q8_1 block holds it (f16), in f32 [T][CN_XB]
constexpr int CN_DWOFF = CN_XDOFF + MAXT * CN_XB * 4;
// then the int8-row scales of the item's rows
static_assert(CN_DWOFF + CN_RG * 4 <= SMEM, "the q8_1 x and the row scales fit");
// QM: 1 = int8-row q8_1 split in shared memory, 2 = int8-row q8_1 blocks at xq.qg, 3 = float x stored to a.xn.
struct CnXq {
    HcQ81* qg = nullptr;
    int qstride = 0;
};
template <int T, int QM = 0>
__device__ void cn_x(const HcFusedArgs& a, int hs, int tid, char* smem, float* part, float* cns, bool ss, CnXq xq = {}) {
    constexpr int NV = CN_W / 4 / THREADS + 1;   // float4 per thread and token: tid, then THREADS + tid when in range
    const int c = hs >> 1, lane = tid & 31, warp = tid >> 5;
    float4 r[T][NV], bb[T][NV], g[NV];
    float ip[T];   // every token's gate input first: no load waits inside the token loop
#pragma unroll
    for (int k = 0; k < T; ++k) ip[k] = a.apply ? a.inj_prev[k * HC + c] : 0.0f;
#pragma unroll
    for (int j = 0; j < NV; ++j) {
        const int e = 4 * (tid + THREADS * j);
        const bool in = e < CN_W;
        g[j] = in ? *reinterpret_cast<const float4*>(a.w_norm + hs * CN_W + e) : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int k = 0; k < T; ++k) {
            r[k][j] = in ? *reinterpret_cast<const float4*>(a.R + (size_t) k * D + hs * CN_W + e) : make_float4(0.f, 0.f, 0.f, 0.f);
            bb[k][j] = in && a.apply ? bo_at4<T == 1>(a, k, (hs & 1) * CN_W + e) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    }
    float4* X = reinterpret_cast<float4*>(smem + CN_XOFF);
#pragma unroll
    for (int k = 0; k < T; ++k) {
        const float gw = a.apply ? 2.0f * sigmoidf_(ip[k] / (float) HC) : 0.0f;
        float sq = 0.0f;
#pragma unroll
        for (int j = 0; j < NV; ++j) {
            const int e4 = tid + THREADS * j;
            const bool in = 4 * e4 < CN_W;
            float4 xv = make_float4(0.f, 0.f, 0.f, 0.f);
            if (in) {
                float4 v = r[k][j];
                if (a.apply) {
                    v.x = fmaf(bb[k][j].x, gw, v.x); v.y = fmaf(bb[k][j].y, gw, v.y);
                    v.z = fmaf(bb[k][j].z, gw, v.z); v.w = fmaf(bb[k][j].w, gw, v.w);
                }
                sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
                xv = make_float4(v.x * g[j].x, v.y * g[j].y, v.z * g[j].z, v.w * g[j].w);
                X[k * (CN_W / 4) + (e4 & 1) * (CN_W / 8) + (e4 >> 1)] = xv;
                if constexpr (QM == 3)
                    *reinterpret_cast<float4*>(a.xn + (size_t) k * D + hs * CN_W + 4 * e4) = xv;
            }
            if constexpr (QM == 1 || QM == 2) {   // block e4 / 8: lanes 8 m .. 8 m + 7 (whole blocks a warp: CN_W / 4 a multiple of 8)
                if (THREADS * j < CN_W / 4) {   // a warp-uniform test: the warps past the half-stream's float4 skip it
                    float amax = fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w)));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                    const float d = q8_1_finite(amax / 127.0f), inv = hc_q8_inv(d);
                    const uint32_t q = (uint32_t) (uint8_t) hc_q8_code(xv.x, inv) | (uint32_t) (uint8_t) hc_q8_code(xv.y, inv) << 8 |
                                       (uint32_t) (uint8_t) hc_q8_code(xv.z, inv) << 16 | (uint32_t) (uint8_t) hc_q8_code(xv.w, inv) << 24;
                    const int blk = e4 >> 3, sub = e4 & 7;
                    if (in) {
                        if constexpr (QM == 1) {
                            *reinterpret_cast<uint32_t*>(smem + CN_XQOFF + k * CN_W + 4 * e4) = q;
                            if (sub == 0) reinterpret_cast<float*>(smem + CN_XDOFF)[k * CN_XB + blk] = __low2float(q8_1_ds(d, 0.0f));
                        } else {
                            HcQ81& o = xq.qg[k * xq.qstride + blk];
                            *reinterpret_cast<uint32_t*>(o.qs + 4 * sub) = q;
                            if (sub == 0) o.ds = q8_1_ds(d, 0.0f);   // (the sum: no reader)
                        }
                    }
                }
            }
        }
        if (ss) {
            const float s = warp_sum(sq);
            if (lane == 0) part[k * WARPS + warp] = s;
        }
    }
    __syncthreads();
    if (ss && tid < T) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += part[tid * WARPS + w];
        cns[tid * CN_HS + hs] = s;
    }
}
// Warp w: rows 4 w .. 4 w + 3 against every token, lane L taking chunks L + 32 q, q ascending (one scale per chunk's dot
// product); the sums of all (row, token) pairs reduced 16 at a time.
template <int T>
__device__ void cn_dot(const CnRows& w, int tid, const char* smem, uint64_t* bars, unsigned ph, float* cnp) {
    const int warp = tid >> 5, lane = tid & 31;
    if (4 * warp >= w.nrows) return;
    mbar_wait(&bars[warp], ph);
    const int soff = CN_WB + warp * CN_SWT;
    const float4* X = reinterpret_cast<const float4*>(smem + CN_XOFF);
    float acc[4 * T];
#pragma unroll
    for (int i = 0; i < 4 * T; ++i) acc[i] = 0.0f;
#pragma unroll
    for (int q = 0; q < CN_W / 256; ++q) {
        const int j = lane + 32 * q;
        float4 x0[T], x1[T];
#pragma unroll
        for (int k = 0; k < T; ++k) {
            x0[k] = X[k * (CN_W / 4) + j];
            x1[k] = X[k * (CN_W / 4) + CN_W / 8 + j];
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = 4 * warp + r;
            const uint2 wq = *reinterpret_cast<const uint2*>(smem + row * CN_W + j * 8);
            const float4 w0 = i8x4_f(wq.x), w1 = i8x4_f(wq.y);
            const float sc = h2f(reinterpret_cast<const uint16_t*>(smem + soff + r * CN_SB)[j >> 2]);
#pragma unroll
            for (int k = 0; k < T; ++k) acc[r * T + k] = fmaf(sc, dot8ff(w0, w1, x0[k], x1[k]), acc[r * T + k]);
        }
    }
    constexpr int ROUNDS = (4 * T + 15) / 16;
#pragma unroll
    for (int rd = 0; rd < ROUNDS; ++rd) {
        float v[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) v[i] = rd * 16 + i < 4 * T ? acc[rd * 16 + i] : 0.0f;
        const float s = warp_sum16(v, lane);
        const int m = rd * 16 + (lane >> 1);
        if ((lane & 1) == 0 && m < 4 * T) {
            const int r = m / T, k = m - r * T;
            cnp[((size_t) k * CN_HS + w.hs) * CN_ROWS + w.row0 + 4 * warp + r] = s;
        }
    }
}
// ---- the int8-row form (HcFusedArgs::i8_down / i8_up)
// cn_dot in the int8-row form: warp w's rows 4 w .. 4 w + 3 (codes in shared memory, row scales from global memory)
// against every token's q8_1 x. Lane (h, r, c) = (lane / 16, lane / 4 % 4, lane % 4) runs chain c (blocks c, c + 4, ..)
// of row 4 w + r for tokens h, h + 2, ..: each block's exact integer dot, then acc = fmaf(d_x, dot, acc); the
// chains end as ((c0 + c1) + (c2 + c3)) times the row's scale (native_mmvq's int8-row chain).
template <int T>
__device__ void cn_dot_i8(const HcFusedArgs& a, const CnRows& w, int tid, const char* smem, uint64_t* bars, unsigned ph,
                          float* cnp, const float* s_dw) {
    constexpr int TH = (T + 1) / 2;
    const int warp = tid >> 5, lane = tid & 31, c = lane & 3, r = (lane >> 2) & 3, h = lane >> 4;
    if (4 * warp >= w.nrows) return;
    const int row = w.row0 + 4 * warp + r;
    const float dw = s_dw != nullptr ? s_dw[row - w.row0] : __ldg(reinterpret_cast<const float*>(a.i8_down + (size_t) LR * D) + row);
    mbar_wait(&bars[warp], ph);
    const int8_t* qs = reinterpret_cast<const int8_t*>(smem + CN_XQOFF);
    const float* xd = reinterpret_cast<const float*>(smem + CN_XDOFF);
    const char* wr = smem + (4 * warp + r) * CN_W;
    float acc[TH];
#pragma unroll
    for (int i = 0; i < TH; ++i) acc[i] = 0.0f;
#pragma unroll 2
    for (int b = 0; b < CN_XB / 4; ++b) {
        const int kb = 4 * b + c;
        const int4 w0 = *reinterpret_cast<const int4*>(wr + 32 * kb), w1 = *reinterpret_cast<const int4*>(wr + 32 * kb + 16);
#pragma unroll
        for (int i = 0; i < TH; ++i) {
            const int k = 2 * i + h;
            if (k >= T) continue;
            const int4 x0 = *reinterpret_cast<const int4*>(qs + k * CN_W + 32 * kb);
            const int4 x1 = *reinterpret_cast<const int4*>(qs + k * CN_W + 32 * kb + 16);
            int v = __dp4a(w0.x, x0.x, 0);
            v = __dp4a(w0.y, x0.y, v); v = __dp4a(w0.z, x0.z, v); v = __dp4a(w0.w, x0.w, v);
            v = __dp4a(w1.x, x1.x, v); v = __dp4a(w1.y, x1.y, v); v = __dp4a(w1.z, x1.z, v); v = __dp4a(w1.w, x1.w, v);
            acc[i] = fmaf(xd[k * CN_XB + kb], float(v), acc[i]);
        }
    }
#pragma unroll
    for (int i = 0; i < TH; ++i) {
        const float s01 = __fadd_rn(acc[i], __shfl_xor_sync(0xffffffffu, acc[i], 1));   // c0 + c1 at c = 0, c2 + c3 at c = 2
        const float tot = __fadd_rn(s01, __shfl_xor_sync(0xffffffffu, s01, 2));
        const int k = 2 * i + h;
        if (c == 0 && k < T) cnp[((size_t) k * CN_HS + w.hs) * CN_ROWS + row] = __fmul_rn(tot, dw);
    }
}
// An up item's lo (into lo_s, row stride ls) and rs (into rs_s) from the down items' sums, read once every down item
// has stored them (the read's down count); `out`: also the read's lo, rs and inject outputs.  lbar non-null: cnp and
// cns are a copy in shared memory that completes on lbar (phase lph).
template <int T, bool DBG>
__device__ void cn_lo(const HcFusedArgs& a, const float* cnp, const float* cns, int tid, float* lo_s, int ls,
                      float* rs_s, bool out, unsigned long long* dbg, int b, uint64_t* lbar, unsigned lph) {
    constexpr int NI = (T * LR + THREADS - 1) / THREADS;
    const bool sm = lbar != nullptr;
    const auto ld = [sm](const float* q) { return sm ? *q : __ldcg(q); };
    if (sm) mbar_wait(lbar, lph);
    float p[NI][CN_HS];
#pragma unroll
    for (int i = 0; i < NI; ++i) {
        const int idx = tid + THREADS * i, k = idx / LR, row = idx - k * LR;
#pragma unroll
        for (int h = 0; h < CN_HS; ++h)
            p[i][h] = idx < T * LR ? ld(cnp + ((size_t) k * CN_HS + h) * CN_ROWS + row) : 0.0f;
    }
    if (tid < T * HC) {
        const int k = tid / HC, c = tid - k * HC;
        const float s = ld(cns + k * CN_HS + 2 * c) + ld(cns + k * CN_HS + 2 * c + 1);
        rs_s[tid] = rsqrtf(s / (float) N + a.eps);
    }
    stamp<DBG>(dbg, b, 11, tid);
    __syncthreads();
    stamp<DBG>(dbg, b, 12, tid);
#pragma unroll
    for (int i = 0; i < NI; ++i) {
        const int idx = tid + THREADS * i, k = idx / LR, row = idx - k * LR;
        if (idx >= T * LR) continue;
        float v = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c)
            v = fmaf(rs_s[k * HC + c], p[i][2 * c] + p[i][2 * c + 1], v);
        const float x = v / (float) HC;
        const float l = x / (1.0f + __expf(-x));
        lo_s[k * ls + row] = l;
        if (out) a.lo[idx] = l;
    }
    stamp<DBG>(dbg, b, 14, tid);
    if (out && tid < T * HC) {
        a.rs[tid] = rs_s[tid];
        if (a.inject_out != nullptr && a.q_inject != nullptr) {
            const int k = tid / HC, r = tid - k * HC;
            float v = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c)
                v = fmaf(rs_s[k * HC + c], ld(cnp + ((size_t) k * CN_HS + 2 * c) * CN_ROWS + LR + r) +
                                               ld(cnp + ((size_t) k * CN_HS + 2 * c + 1) * CN_ROWS + LR + r), v);
            a.inject_out[tid] = v;
        }
    }
}
// The up CTA u of nu: columns [c0, c0 + nc) of every stream (nc <= UPCM_SL); its slice of w_up as 8-bit rows in
// shared memory.
struct UpSlice {
    int c0, nc;
};
__device__ __forceinline__ UpSlice up_slice(int u, int nu) {
    const int c0 = u * N / nu, c1 = (u + 1) * N / nu;
    return {c0, c1 - c0};
}
constexpr int SU8 = (LR / G8 + 7) & ~7;
// f16 per up row's scales (LR / G8 padded, as hc8_make pads: a 16-byte aligned run)
constexpr int UPG = 4;
constexpr int UPGB8 = UPG * LR + 16;
// 8-bit rows in groups of UPG, 16 bytes after each group
constexpr int LOS = LR + 8;
// the eight tokens' rows of one k-step on distinct banks per half-warp
constexpr int NG8 = LR / G8;
// scale groups per up row
// Shared memory of an up CTA: [the slice (UPCM bytes, or the grouped rows when larger)][lo T x LOS][rp T x 4 x nc: R']
// [px T x 4 x nc: R' * w_norm][g T x 4 x nc][the rows' scales 4 UPCM_SL x SU8 f16, 128-byte aligned]
struct UpSmem {
    float *lo, *rp, *px, *g;
    uint16_t* sc;
};
// The slice as one tensor copy (hc_up_tma): 16-byte k-chunk c of row slot r = 32 stream + col at c * UPCM_CH + 16 r
// (eight consecutive slots are one conflict-free ldmatrix matrix); scales at slot * SU8.
constexpr int UPCM_SL = 32;
// row slots per stream
constexpr int UPCM_CH = HC * UPCM_SL * 16;
// bytes per k-chunk
constexpr int UPCM = LR / 16 * UPCM_CH;
// the slice's bytes
__device__ __forceinline__ int up_w8_bytes(int nc) { return nc * UPGB8 > UPCM ? nc * UPGB8 : UPCM; }
__device__ __forceinline__ UpSmem up_smem(char* smem, int nc, int T) {
    UpSmem u;
    u.lo = reinterpret_cast<float*>(smem + (size_t) up_w8_bytes(nc));
    u.rp = u.lo + T * LOS;
    u.px = u.rp + T * HC * nc;
    u.g = u.px + T * HC * nc;
    u.sc = reinterpret_cast<uint16_t*>((reinterpret_cast<uintptr_t>(u.g + T * HC * nc) + 127) & ~(uintptr_t) 127);
    return u;
}
// An up item's shared memory at the widest slice and tile: the slice's area, UpSmem, then the scales' area (the 8-bit
// rows' f16 scales, or in the int8-row form lo's q8_1 blocks) after its 128-byte alignment
constexpr int UPSC_B = 4 * UPCM_SL * SU8 * 2 > MAXT * (LR / 32) * 36 ? 4 * UPCM_SL * SU8 * 2 : MAXT * (LR / 32) * 36;
static_assert(128 + UPSC_B + HC * UPCM_SL * 4 + (UPCM_SL * UPGB8 > UPCM ? UPCM_SL * UPGB8 : UPCM) +
                  (MAXT * LOS + 3 * MAXT * HC * UPCM_SL) * 4 <= SMEM,
              "an up item fits, with its row slots' int8-row scales after the scales' area");
// Thread 0: the slice's 8-bit rows (32 slots per stream from column c0; slots past the slice hold other columns or
// zeros) and their scales in up_smem's chunk layout, completing on bar.
__device__ void hc_up_tma(UpSlice sl, char* smem, uint16_t* sc, const CUtensorMap* tm, uint64_t* bar, bool i8) {
    mbar_expect_tx(bar, UPCM + (i8 ? 0 : HC * UPCM_SL * SU8 * 2));
    tma_4d(smem, &tm[0], 0, sl.c0, 0, 0, bar);
    if (!i8) tma_3d(sc, &tm[1], 0, sl.c0, 0, bar);
}
// Before the down items are done: R' for the slice and R' * w_norm.
template <int T>
__device__ void hc_up_pre(const HcFusedArgs& a, UpSlice sl, int tid, char* smem) {
    const int nc = sl.nc;
    const UpSmem u = up_smem(smem, nc, T);
    for (int idx = tid; idx < T * HC * nc; idx += THREADS) {
        const int k = idx / (HC * nc), rem = idx - k * HC * nc, c = rem / nc, dd = rem - c * nc;
        const int i = c * N + sl.c0 + dd;
        float rv = a.R[(size_t) k * D + i];
        if (a.apply) rv = fmaf(bo_at<T == 1>(a, k, sl.c0 + dd), 2.0f * sigmoidf_(a.inj_prev[k * HC + c] / (float) HC), rv);
        u.rp[idx] = rv;
        u.px[idx] = rv * a.w_norm[i];
    }
}
// R' of the slice to the read's R.
template <int T>
__device__ void hc_up_rout(const HcFusedArgs& a, UpSlice sl, int tid, char* smem) {
    const int nc = sl.nc, c0 = sl.c0;
    const UpSmem u = up_smem(smem, nc, T);
    for (int idx = tid; idx < T * HC * nc; idx += THREADS) {
        const int k = idx / (HC * nc), rem = idx - k * HC * nc, c = rem / nc, dd = rem - c * nc;
        a.R_out[(size_t) k * D + c * N + c0 + dd] = u.rp[idx];
    }
}
// The 8-bit up rows on tensor cores: one ldmatrix.x4 of int8 rows covers a whole scale group (32 values) of the tile's
// 16 rows, thread (g, t4) holding bytes 4 t4..4 t4 + 3 of each 16-value half.  Those become f16 pairs (exact), the
// mma's k order permuted alike in A and B: the pair (4 t4, 4 t4 + 1) as k (2 t4, 2 t4 + 1), (4 t4 + 2, 4 t4 + 3) as
// (2 t4 + 8, 2 t4 + 9), so a token's lo loads as one float4 per half.  lo is split into f16 hi + lo parts; each
// group's sums are scaled by their row's scale into the fp32 total.
__device__ __forceinline__ void mma_f16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void split_f16(float a, float b, uint32_t& hi, uint32_t& lo) {
    const __half2 h = __floats2half2_rn(a, b);
    const float2 hf = __half22float2(h);
    const __half2 l = __floats2half2_rn(a - hf.x, b - hf.y);
    hi = *reinterpret_cast<const uint32_t*>(&h);
    lo = *reinterpret_cast<const uint32_t*>(&l);
}
// The up rows on tensor cores: lo and rs come from the down items' sums (cn_lo; `out`: this item writes the read's lo,
// rs and inject), the slice from up_smem's chunk layout with warp w on slots 16 w .. 16 w + 15.  I8: the int8-row form.
template <int T, bool DBG, bool I8>
__device__ void hc_up_main_mma8(const HcFusedArgs& a, UpSlice sl, int tid, char* smem, unsigned long long* dbg, int b,
                                const float* cnp, const float* cns, bool out, uint64_t* lbar, unsigned lph,
                                uint64_t* wbar, unsigned wph, const float* s_udw) {
    static_assert(T <= 8, "one mma column per token");
    const int lane = tid & 31, warp = tid >> 5, nc = sl.nc, c0 = sl.c0, g = lane >> 2, t4 = lane & 3;
    const UpSmem u = up_smem(smem, nc, T);
    __shared__ float s_rsv8[MAXT * HC];
    cn_lo<T, DBG>(a, cnp, cns, tid, u.lo, LOS, s_rsv8, out, dbg, b, lbar, lph);
    if (a.apply) hc_up_rout<T>(a, sl, tid, smem);   // every down item has read R (the down count is complete)
    mbar_wait(wbar, wph);   // the slice's 8-bit rows
    __syncthreads();
    float rsr[2][HC];
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int c = 0; c < HC; ++c) rsr[j][c] = 2 * t4 + j < T ? s_rsv8[(2 * t4 + j) * HC + c] : 0.0f;
    stamp<DBG>(dbg, b, 9, tid);
    constexpr int ks = 2 * UPCM_CH;   // bytes per k-step
    const unsigned addr = smem_u32(smem + (lane >> 4) * UPCM_CH + (16 * warp + (lane & 15)) * 16);
    const float* lb = u.lo + (g < T ? g : 0) * LOS + 4 * t4;
    const uint16_t* sc0 = u.sc + (16 * warp + g) * SU8;
    const uint16_t* sc1 = u.sc + (16 * warp + g + 8) * SU8;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    if constexpr (I8) {
        // lo as q8_1 blocks (cn_lo wrote it), then the int8-row chain on int8 tensor cores: block s's exact integer
        // dots of the tile's 16 rows x 8 tokens, chain s % 4 adding d_x times each in order, the sum
        // times the row's scale
        HcQ81* loq = reinterpret_cast<HcQ81*>(u.sc);
        for (int w = warp; w < T * (LR / 32); w += WARPS) {
            const int k = w / (LR / 32), j = w - k * (LR / 32);
            hc_q8_1_store_i8(u.lo[k * LOS + 32 * j + lane], loq, w, lane);
        }
        __syncthreads();
        const float* srow = reinterpret_cast<const float*>(a.i8_up + (size_t) D * LR);
        float dw[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int slot = 16 * warp + g + 8 * h, c = slot / UPCM_SL, dd = slot - c * UPCM_SL;
            dw[h] = s_udw != nullptr ? s_udw[slot] : dd < nc ? __ldg(srow + c * N + c0 + dd) : 0.0f;
        }
        float ch[4][4] = {};
#pragma unroll
        for (int s = 0; s < LR / 32; ++s) {
            uint32_t q[4];
            asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                : "=r"(q[0]), "=r"(q[1]), "=r"(q[2]), "=r"(q[3]) : "r"(addr + s * ks));
            const HcQ81& xb = loq[(g < T ? g : 0) * (LR / 32) + s];
            const uint32_t b0 = g < T ? *reinterpret_cast<const uint32_t*>(xb.qs + 4 * t4) : 0u;
            const uint32_t b1 = g < T ? *reinterpret_cast<const uint32_t*>(xb.qs + 16 + 4 * t4) : 0u;
            int d[4];
            asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                : "r"(q[0]), "r"(q[1]), "r"(q[2]), "r"(q[3]), "r"(b0), "r"(b1), "r"(0));
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
                const int k = 2 * t4 + (jj & 1);
                const float dx = k < T ? __low2float(loq[k * (LR / 32) + s].ds) : 0.0f;
                ch[s & 3][jj] = fmaf(dx, float(d[jj]), ch[s & 3][jj]);
            }
        }
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) acc[jj] = __fmul_rn(__fadd_rn(__fadd_rn(ch[0][jj], ch[1][jj]), __fadd_rn(ch[2][jj], ch[3][jj])), dw[jj >> 1]);
    } else {
#pragma unroll
    for (int s = 0; s < NG8; ++s) {
        uint32_t q[4];
        asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(q[0]), "=r"(q[1]), "=r"(q[2]), "=r"(q[3]) : "r"(addr + s * ks));
        float gh[4] = {0.f, 0.f, 0.f, 0.f}, gl[4] = {0.f, 0.f, 0.f, 0.f};   // the group's hi and lo chains
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t af[4] = {i8x2_h2<false>(q[2 * h]), i8x2_h2<false>(q[2 * h + 1]), i8x2_h2<true>(q[2 * h]),
                                    i8x2_h2<true>(q[2 * h + 1])};
            float4 x = *reinterpret_cast<const float4*>(lb + 32 * s + 16 * h);
            if (g >= T) x = make_float4(0.f, 0.f, 0.f, 0.f);
            uint32_t h0, l0, h1, l1;
            split_f16(x.x, x.y, h0, l0);
            split_f16(x.z, x.w, h1, l1);
            mma_f16(gh, af, h0, h1);
            mma_f16(gl, af, l0, l1);
        }
        const float s0 = h2f(sc0[s]), s1 = h2f(sc1[s]);
        acc[0] = fmaf(s0, gh[0] + gl[0], acc[0]);
        acc[1] = fmaf(s0, gh[1] + gl[1], acc[1]);
        acc[2] = fmaf(s1, gh[2] + gl[2], acc[2]);
        acc[3] = fmaf(s1, gh[3] + gl[3], acc[3]);
    }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int k = 2 * t4 + (j & 1);
        const int slot = 16 * warp + g + 8 * (j >> 1), c = slot / UPCM_SL, dd = slot - c * UPCM_SL;
        if (dd >= nc || k >= T) continue;
        const int idx = (k * HC + c) * nc + dd;
        float rsc = rsr[j & 1][0];
#pragma unroll
        for (int cc = 1; cc < HC; ++cc) rsc = c == cc ? rsr[j & 1][cc] : rsc;
        const float x = u.px[idx] * rsc;
        u.g[idx] = x * sigmoidf_(acc[j]);
    }
    __syncthreads();
    stamp<DBG>(dbg, b, 4, tid);
    const bool q8i = up_q8_inline(a);
    for (int i = tid; i < T * nc; i += THREADS) {
        const int k = i / nc, col = i - k * nc;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += u.g[(k * HC + c) * nc + col];
        a.mixed[(size_t) k * N + c0 + col] = s / (float) HC;
        if (q8i) hc_q8_1_store_native(s / (float) HC, static_cast<HcQ81*>(a.xq), k * (N / 32) + c0 / 32, tid & 31);
    }
    stamp<DBG>(dbg, b, 5, tid);
}
// warp_sum16 with the flush-to-zero adds of a fast-math build (mmvf_warp_sum)
__device__ __forceinline__ float warp_sum16_ftz(float (&v)[16], int lane) {
#pragma unroll
    for (int o = 16, n = 8; o >= 2; o >>= 1, n >>= 1) {
        const bool h = (lane & o) != 0;
#pragma unroll
        for (int j = 0; j < n; ++j) {
            const float keep = h ? v[j + n] : v[j], send = h ? v[j] : v[j + n];
            v[j] = add_ftz(keep, __shfl_xor_sync(0xffffffffu, send, o));
        }
    }
    return add_ftz(v[0], __shfl_xor_sync(0xffffffffu, v[0], 1));
}
// Router rows [e0, e1) (at most RT_MAX_ROWS, their weights at wsm): bf16_f32_mmvf_multi_kernel<256, *>'s per-row
// order - thread t's pairs t + 256 j, two ordered FMAs each, the warp's xor tree, then the tree over the 8 warp sums
// and 24 zeros - for every row and token at once; the xor trees run 16 values at a time (warp_sum16_ftz).
// `sh`: one row more at wsm, the shared expert's gate input, whose dot gives gate_sh (shared_expert_multi's sigmoid).
template <int T, int RMAX = RT_MAX_ROWS>
__device__ void hc_router_rows(const HcFusedArgs& a, const uint16_t* wsm, int e0, int e1, int tid,
                               float* partials /* [RMAX * T][WARPS] */, unsigned long long* lg64, unsigned tag,
                               bool sh) {
    const int lane = tid & 31, warp = tid >> 5, ne = e1 - e0, nr = ne + (sh ? 1 : 0);
    constexpr int PAIRS = N / 2 / THREADS;   // 5
    constexpr int TG = T < 4 ? T : 4;        // tokens per pass
    constexpr int NV = RMAX * TG;            // values per lane per pass (28 at most: two rounds of 16)
    constexpr int ROUNDS = (NV + 15) / 16;
    static_assert(NV <= 32, "two rounds at most");
    constexpr int TP = (T + TG - 1) / TG * TG;   // the passes' tokens, padded
    float2 xa[TP][PAIRS];   // every pass's mixed loaded up front: later passes do not wait on loads
#pragma unroll
    for (int q = 0; q < TP; ++q)
#pragma unroll
        for (int j = 0; j < PAIRS; ++j)
            xa[q][j] = q < T ? __ldcg(reinterpret_cast<const float2*>(a.mixed + (size_t) q * N) + tid + THREADS * j)
                             : make_float2(0.f, 0.f);
#pragma unroll
    for (int k0 = 0; k0 < T; k0 += TG) {
        float acc[32];
#pragma unroll
        for (int e = 0; e < RMAX; ++e) {
            uint32_t wr[PAIRS];
#pragma unroll
            for (int j = 0; j < PAIRS; ++j)
                wr[j] = e < nr ? reinterpret_cast<const uint32_t*>(wsm + (size_t) e * N)[tid + THREADS * j] : 0u;
#pragma unroll
            for (int q = 0; q < TG; ++q) {
                float s = 0.0f;
#pragma unroll
                for (int j = 0; j < PAIRS; ++j) {
                    const float w0 = __uint_as_float(wr[j] << 16), w1 = __uint_as_float(wr[j] & 0xffff0000u);
                    s = fma_ftz(w0, xa[k0 + q][j].x, s);
                    s = fma_ftz(w1, xa[k0 + q][j].y, s);
                }
                acc[e * TG + q] = s;
            }
        }
#pragma unroll
        for (int i = NV; i < 32; ++i) acc[i] = 0.0f;
        // the warp trees: value m of round r lands on lanes 2m, 2m + 1
#pragma unroll
        for (int r = 0; r < ROUNDS; ++r) {
            float v[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) v[i] = acc[r * 16 + i];
            const float sum = warp_sum16_ftz(v, lane);
            const int m = r * 16 + (lane >> 1);
            if ((lane & 1) == 0 && m < NV) partials[m * WARPS + warp] = sum;
        }
        __syncthreads();
        // the tree over the warps: warp 0, lane l < 8 holds warp l's sum, the rest zeros
        if (warp == 0) {
#pragma unroll
            for (int r = 0; r < ROUNDS; ++r) {
                float v[16];
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const int m = r * 16 + i;
                    v[i] = lane < WARPS && m < NV ? partials[m * WARPS + lane] : 0.0f;
                }
                const float sum = warp_sum16_ftz(v, lane);
                const int m = r * 16 + (lane >> 1), e = m / TG, q = m - e * TG;
                if ((lane & 1) == 0 && m < NV && e < ne && k0 + q < T) {
                    a.logits[(size_t) (k0 + q) * NE + e0 + e] = sum;
                    if (lg64 != nullptr) st_tagged(lg64 + (size_t) (k0 + q) * NE + e0 + e, sum, tag);
                } else if ((lane & 1) == 0 && m < NV && e == ne && sh && k0 + q < T) {
                    a.gate_sh[k0 + q] = __fdividef(1.0f, 1.0f + __expf(-sum));
                }
            }
        }
        __syncthreads();
    }
}
// native_router.cu `route` for token k, on one warp, selecting by candidates instead of ten argmax passes.  The ten
// passes pick, in order, the largest p with ties to the lower expert - a total order - so the same ten come out of:
// theta = the 10th largest of the 32 lane maxima (every expert of the top ten is at least theta), then every expert
// at least theta ranked by counting.  `cand` is shared memory for 2 * 512 + 2 * 10 words.
// `tg` non-null: the logits come as tagged data (settled on `tag`) instead of plain floats from `logits`.
template <bool DBG>
__device__ void hc_top10(const float* logits, int32_t* ids, float* weights, int lane, uint32_t* cand,
                         unsigned long long* dbg, int b, const unsigned long long* tg, unsigned tag) {
    float values[16];
    if (tg != nullptr) {
        unsigned long long w[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) w[i] = ld_tagged_raw(tg + lane + i * 32);
        tagged_settle(w, tag, [&](int i) { return tg + lane + i * 32; });
#pragma unroll
        for (int i = 0; i < 16; ++i) values[i] = __uint_as_float((unsigned) w[i]);
    } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) values[i] = __ldcg(logits + lane + i * 32);
    }
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < 16; ++i) maximum = max_ftz(maximum, values[i]);
    maximum = warp_max_ftz(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] = expf_fast(sub_ftz(values[i], maximum));
        sum = add_ftz(sum, values[i]);
    }
    const float reciprocal = rcp_ftz(warp_sum_ftz(sum));
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] = mul_ftz(values[i], reciprocal);
        if (isnan(values[i])) values[i] = -FLT_MAX;
    }
    stamp<DBG>(dbg, b, 12, lane);
    // (v, e) before (v', e') when v > v' or (v == v' and e < e')
    auto before = [](float v, int e, float v2, int e2) { return v > v2 || (v == v2 && e < e2); };
    // the lane's maximum
    float bv = values[0];
    int be = lane;
#pragma unroll
    for (int i = 1; i < 16; ++i)
        if (values[i] > bv) { bv = values[i]; be = lane + 32 * i; }
    // theta: the lane maximum with exactly nine lane maxima before it
    int rank = 0;
#pragma unroll
    for (int m = 0; m < 32; ++m) {
        const float ov = __shfl_sync(0xffffffffu, bv, m);
        const int oe = __shfl_sync(0xffffffffu, be, m);
        rank += before(ov, oe, bv, be) ? 1 : 0;
    }
    const unsigned at9 = __ballot_sync(0xffffffffu, rank == KT - 1);
    const int src = __ffs(at9) - 1;
    const float tv = __shfl_sync(0xffffffffu, bv, src);
    const int te = __shfl_sync(0xffffffffu, be, src);
    // the candidates (not before theta is false), compacted into shared memory as (value bits, expert)
    unsigned mine = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i)
        if (!before(tv, te, values[i], lane + 32 * i)) mine |= 1u << i;
    const int cnt = __popc(mine);
    int off = cnt;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, off, o);
        if (lane >= o) off += y;
    }
    const int total = __shfl_sync(0xffffffffu, off, 31);
    off -= cnt;
#pragma unroll
    for (int i = 0; i < 16; ++i)
        if (mine >> i & 1u) {
            cand[2 * off] = __float_as_uint(values[i]);
            cand[2 * off + 1] = (uint32_t) (lane + 32 * i);
            ++off;
        }
    __syncwarp();
    stamp<DBG>(dbg, b, 13, lane);
    // rank every candidate; ranks 0..9 are the selection in order
    float* top_v = reinterpret_cast<float*>(cand + 2 * NE);
    int* top_e = reinterpret_cast<int*>(cand + 2 * NE + KT);
    for (int c = lane; c < total; c += 32) {
        const float v = __uint_as_float(cand[2 * c]);
        const int e = (int) cand[2 * c + 1];
        int r = 0;
        for (int d = 0; d < total; ++d) r += before(__uint_as_float(cand[2 * d]), (int) cand[2 * d + 1], v, e) ? 1 : 0;
        if (r < KT) { top_v[r] = v; top_e[r] = e; }
    }
    __syncwarp();
    stamp<DBG>(dbg, b, 14, lane);
    // route's sums: lane L adds, in rank order, the selected values of its experts (expert & 31 == L)
    float selected_sum = 0.0f;
#pragma unroll
    for (int r = 0; r < KT; ++r)
        if ((top_e[r] & 31) == lane) selected_sum = add_ftz(selected_sum, top_v[r]);
    const float selected = lane < KT ? top_v[lane] : 0.0f;
    const int sel_e = lane < KT ? top_e[lane] : 0;
    selected_sum = max_ftz(warp_sum_ftz(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = rcp_ftz(selected_sum);
    if (lane < KT) {
        ids[lane] = sel_e;
        weights[lane] = mul_ftz(selected, inverse_selected_sum);
    }
}
// One copy of the top-10's code for the item and its dry run, so the dry run loads the code the item runs.
template <bool DBG>
__device__ __noinline__ void hc_top10_item(const float* logits, int32_t* ids, float* weights, int lane, uint32_t* cand,
                                           unsigned long long* dbg, int b, const unsigned long long* tg,
                                           unsigned tag) {
    hc_top10<DBG>(logits, ids, weights, lane, cand, dbg, b, tg, tag);
}
// ---------------------------------------------------------------- the kernel
// The read is a queue of work items in dependency order: the down items, the up slices, the router rows, the top-10.
// A CTA claims one item at a time (in claim order) and waits only on items before its own, all of them claimed by
// running CTAs, so the read finishes however few of its CTAs are resident.  The down items form R' and x of their
// half-stream themselves and wait on nothing; the up slices wait on the down items, the router rows on the up slices,
// and the top-10 item reads the tagged logits as they land.
struct Items {
    int nu, up, rt, t10, end;
    __device__ Items(int nb, int nu_, bool router) {
        nu = nu_ > 0 ? nu_ : (nb - CN_ND > CN_MIN_NU ? nb - CN_ND : CN_MIN_NU);   // CTAs claim several items when the grid is smaller
        up = CN_ND;
        rt = up + nu;
        t10 = rt + (router ? NRT : 0);
        end = t10 + (router ? 1 : 0);
    }
};
constexpr int CAND_WORDS = 2 * NE + 2 * KT;
// hc_top10's shared memory per warp
// I8: the int8-row form (HcFusedArgs::i8_down and i8_up), else the 8-bit copies: a kernel per form, so neither form's
// code takes registers from the other's
template <int T, bool DBG, bool I8>
__global__ void __launch_bounds__(THREADS, 1) hc_fused_kernel(const __grid_constant__ HcLaunch L) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900   // (hc_chain_ready: compute capability 12 only)
    extern __shared__ __align__(128) char smem[];
    __shared__ __align__(8) uint64_t bars[2];   // the up slice's copy, the router rows
    __shared__ __align__(8) uint64_t dbars[WARPS];   // the down items' rows, per warp
    __shared__ __align__(8) uint64_t lbar;   // an up item's copy of the down items' sums
    __shared__ float s_ssp[MAXT * WARPS];   // the sums of squares per (token, warp)
    __shared__ int s_item;
    __shared__ unsigned s_tag;
    float* const s_dw = reinterpret_cast<float*>(smem + CN_DWOFF);   // a down item's int8-row scales (read early)
    const HcFusedArgs& a = L.a;
    const int b = blockIdx.x, tid = threadIdx.x, nb = L.nb;
    unsigned long long* dbg = L.dbg;
    HcSync* sy = &g_hc_sync[L.slot];
    const Items it(nb, L.nu, a.w_router != nullptr);
    stamp<DBG>(dbg, b, 0, tid);
    if (tid == 0) {
        mbar_init(&bars[0], 1);
        mbar_init(&bars[1], 1);
        for (int p = 0; p < WARPS; ++p) mbar_init(&dbars[p], 1);
        mbar_init(&lbar, 1);
        s_item = (int) atomicAdd(&sy->q.v, 1u);
        s_tag = *reinterpret_cast<const volatile unsigned*>(&sy->epoch.v) + 1u;   // the read's tag: its counter set's use count
    }
    __syncthreads();
    int item = s_item;
    const unsigned tag = s_tag;
    bool staged = false;   // the first down item's rows were requested before the wait
    bool cn_bars = false;  // the staged item uses dbars
    unsigned qpeek = 0;    // an up item: the queue's claim count seen while it runs
    const CUtensorMap* const tms = reinterpret_cast<const CUtensorMap*>(L.tm);
    if (item < it.up) {    // the item's weights do not depend on the previous kernel
        cn_bars = cn_issue(a, item, tid, smem, dbars, tms, s_dw);
        staged = true;
    }
    if (L.early == 1) pdl_launch_dependents();
    if (!L.chain) pdl_wait();
    if (L.early == 2) pdl_launch_dependents();
    stamp<DBG>(dbg, b, 1, tid);
    unsigned up_ph = 0, rt_ph = 0, dn_ph = 0, lo_ph = 0;
    while (item < it.end) {
        if (item < it.up) {
            const int d = item;
            if constexpr (DBG) if (tid == 0) dbg[b * 16 + 15] = 1;
            if (!staged) cn_bars = cn_issue(a, d, tid, smem, dbars, tms, s_dw);
            const CnRows w = cn_rows(a, d);
            if (w.q != nullptr) {
                if (I8 && w.row0 < LR) {   // x and its q8_1 blocks (cn_x ends on a barrier)
                    cn_x<T, 1>(a, w.hs, tid, smem, s_ssp, L.cns, d < CN_HS);
                    stamp<DBG>(dbg, b, 2, tid);
                    cn_dot_i8<T>(a, w, tid, smem, dbars, dn_ph, L.cnp, s_dw);
                } else {
                    cn_x<T>(a, w.hs, tid, smem, s_ssp, L.cns, d < CN_HS);
                    stamp<DBG>(dbg, b, 2, tid);
                    cn_dot<T>(w, tid, smem, dbars, dn_ph, L.cnp);
                }
            }
            if (cn_bars) dn_ph ^= 1u;
            cta_signal(&sy->down.v, tid);
            stamp<DBG>(dbg, b, 3, tid);
        } else if (item < it.rt) {
            const int u = item - it.up;
            const UpSlice sl = it.nu == CN_MIN_NU ? UpSlice{32 * u, 32} : up_slice(u, it.nu);
            if constexpr (DBG) if (tid == 0) dbg[b * 16 + 15] = 2;
            uint16_t* const sc8 = up_smem(smem, sl.nc, T).sc;
            float* const s_udw = reinterpret_cast<float*>(reinterpret_cast<char*>(sc8) + UPSC_B);   // the slots' row scales
            if (tid == 0) hc_up_tma(sl, smem, sc8, &tms[4], &bars[0], I8);   // ahead of R'
            if (I8 && tid < HC * UPCM_SL) {   // the slots' row scales, ahead of the wait
                const int c = tid / UPCM_SL, dd = tid - c * UPCM_SL;
                s_udw[tid] = dd < sl.nc ? __ldg(reinterpret_cast<const float*>(a.i8_up + (size_t) D * LR) + c * N + sl.c0 + dd) : 0.0f;
            }
            hc_up_pre<T>(a, sl, tid, smem);
            // the down items' sums by two bulk copies once they are all stored (past the item's shared memory), where
            // they fit; else read from global memory
            const int lst_off = (int) (((reinterpret_cast<char*>(s_udw + HC * UPCM_SL) - smem) + 127) & ~127);
            const unsigned lst_p = (unsigned) (T * CN_HS * CN_ROWS * 4), lst_s = (unsigned) (T * CN_HS * 4);
            const bool lst = lst_off + (int) (lst_p + lst_s) <= SMEM;
            float* const lsm = reinterpret_cast<float*>(smem + lst_off);
            if (tid == 0) {
                qpeek = __nv_atomic_load_n(&sy->q.v, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
                while (ld_acquire(&sy->down.v) < (unsigned) CN_ND) {}
                if (lst) {
                    asm volatile("fence.proxy.async;" ::: "memory");
                    mbar_expect_tx(&lbar, lst_p + lst_s);
                    bulk_g2s(lsm, L.cnp, lst_p, &lbar);
                    bulk_g2s(lsm + T * CN_HS * CN_ROWS, L.cns, lst_s, &lbar);
                }
            }
            __syncthreads();
            stamp<DBG>(dbg, b, 2, tid);
            hc_up_main_mma8<T, DBG, I8>(a, sl, tid, smem, dbg, b, lst ? lsm : L.cnp, lst ? lsm + T * CN_HS * CN_ROWS : L.cns,
                                    item == it.up, lst ? &lbar : nullptr, lo_ph, &bars[0], up_ph,
                                    I8 ? s_udw : nullptr);
            up_ph ^= 1u;
            if (lst) lo_ph ^= 1u;
            if (a.w_router != nullptr) {   // nothing waits on it without a router
                __syncthreads();
                if (tid == 0) {
                    __threadfence();
                    if (atomicAdd(&sy->up.v, 1u) == (unsigned) it.nu - 1u && a.pub_ctr != nullptr) {
                        __threadfence();   // the last slice: mixed is complete
                        atomicAdd(a.pub_ctr + 2, 1u);
                    }
                }
            }
            stamp<DBG>(dbg, b, 3, tid);
        } else if (item >= it.t10) {
            // the top-10 once every router row has stored its logits: warp k takes token k
            if constexpr (DBG) if (tid == 0) dbg[b * 16 + 15] = 3;
            {   // a down CTA may claim the item: its code once on fixed logits while the router runs
                const int warp = tid >> 5;
                if (warp >= 1 && warp <= 3)
                    hc_top10_item<DBG>(L.t10_dummy, reinterpret_cast<int32_t*>(L.t10_scratch + (size_t) b * 2 * KT),
                                       L.t10_scratch + (size_t) b * 2 * KT + KT, tid & 31,
                                       reinterpret_cast<uint32_t*>(smem) + (warp - 1) * CAND_WORDS, nullptr, b, nullptr, 0);
                __syncthreads();
            }
            stamp<DBG>(dbg, b, 8, tid);
            const int k = tid >> 5;
            uint32_t* cand = reinterpret_cast<uint32_t*>(smem) + k * CAND_WORDS;
            if (k < T)
                hc_top10_item<DBG>(a.logits + (size_t) k * NE, a.ids + (size_t) k * KT, a.weights + (size_t) k * KT, tid & 31,
                                   cand, tid < 32 ? dbg : nullptr, b, L.lg64 + (size_t) k * NE, tag);
            if (a.pub_ctr != nullptr) cta_signal(a.pub_ctr + 1, tid);   // the ids are out
            __syncthreads();
            stamp<DBG>(dbg, b, 6, tid);
        } else {
            const int r = item - it.rt, e0 = r * NE / NRT, e1 = (r + 1) * NE / NRT;
            const bool sh = r == 0 && a.w_gate_sh != nullptr;   // item 0's spare row: the shared expert's gate input
            char* const rt_p = smem + RT_MAX_ROWS * N * 2;
            if (tid == 0) {   // the rows into shared memory while the up slices run
                const unsigned bytes = (unsigned) (e1 - e0) * N * 2;
                mbar_expect_tx(&bars[1], bytes + (sh ? N * 2 : 0));
                bulk_g2s(smem, a.w_router + (size_t) e0 * N, bytes, &bars[1]);
                if (sh) bulk_g2s(smem + bytes, a.w_gate_sh, N * 2, &bars[1]);
            }
            cta_wait(&sy->up.v, (unsigned) it.nu, tid, false);
            mbar_wait(&bars[1], rt_ph);
            rt_ph ^= 1u;
            stamp<DBG>(dbg, b, 4, tid);
            hc_router_rows<T>(a, reinterpret_cast<const uint16_t*>(smem), e0, e1, tid, reinterpret_cast<float*>(rt_p), L.lg64,
                              tag, sh);
            stamp<DBG>(dbg, b, 5, tid);
            const int nq = T * (N / 32), q0 = r * nq / NRT, q1 = (r + 1) * nq / NRT;
            if (a.xq != nullptr) {   // the item's share of mixed's q8_1 blocks, while the top-10 runs
                for (int q = q0 + (tid >> 5); q < q1; q += WARPS)
                    hc_q8_1_store(__ldcg(a.mixed + (size_t) q * 32 + (tid & 31)), static_cast<HcQ81*>(a.xq), q, tid & 31);
                if (a.pub_ctr != nullptr) cta_signal(a.pub_ctr, tid);   // its share is out
            }
            if (a.xq_sh != nullptr)   // the same blocks for the shared expert, after the count
                for (int q = q0 + (tid >> 5); q < q1; q += WARPS)
                    hc_q8_1_store_native(__ldcg(a.mixed + (size_t) q * 32 + (tid & 31)), static_cast<HcQ81*>(a.xq_sh), q,
                                         tid & 31);
        }
        staged = false;
        __syncthreads();
        // every item already claimed (an up item saw as many claims as items): the next claim could only return past the end
        if (tid == 0) s_item = item >= it.up && item < it.rt && qpeek >= (unsigned) it.end ? it.end : (int) atomicAdd(&sy->q.v, 1u);
        __syncthreads();
        item = s_item;
    }

    // the next read's weights into L2, then the counters back to zero once every CTA is through
    if (tid == 0) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (a.pf[r] == nullptr || a.pf_bytes[r] < 16) continue;
            const size_t n16 = a.pf_bytes[r] / 16, lo16 = (size_t) b * n16 / nb, hi16 = (size_t) (b + 1) * n16 / nb;
            if (hi16 > lo16) prefetch_l2((const char*) a.pf[r] + lo16 * 16, (hi16 - lo16) * 16);
        }
    }
    if (L.chain) pdl_wait();   // done only once the tiles before it are (the read's end is its last tile's)
    stamp<DBG>(dbg, b, 7, tid);
    if (tid == 0) {
        __threadfence();
        // Wrap the exit count atomically. Acquire all claims and stage updates
        // before advancing the tag or recycling this slot's other counters.
        if (atomicInc(&sy->exit.v, (unsigned) nb - 1) == (unsigned) nb - 1) {
            __threadfence();
            sy->epoch.v += 1u; sy->q.v = 0; sy->down.v = 0; sy->up.v = 0;
        }
    }
#endif
}
using KernelFn = void (*)(HcLaunch);
template <int T, bool DBG>
KernelFn read_kernel_of(bool) { return hc_fused_kernel<T, DBG, false>; }
// a window's kernel by its rows and form (the 8-bit copies, the int8-row form)
template <bool DBG>
KernelFn read_kernel_by(int T, bool i8) {
    static_assert(MAXT == 8, "a case per window width");
    switch (T) {
#define X(T) case T: return read_kernel_of<T, DBG>(i8);
        X(1) X(2) X(3) X(4) X(5) X(6) X(7)
#undef X
        default: return read_kernel_of<MAXT, DBG>(i8);
    }
}
// dbg: the bench's stamping instances (stamps.hpp)
template <bool STAMPS = kKernelStamps>
KernelFn read_kernel(bool dbg, bool i8, int T) {
    if constexpr (STAMPS) {
        if (dbg) return read_kernel_by<true>(T, i8);
    }
    return read_kernel_by<false>(T, i8);
}
unsigned long long* g_dbg = nullptr;
struct DevInfo {
    std::atomic<bool> checked{false};
    bool ok = false;
    int sms = 0;
    float* t10 = nullptr;                 // [NE] fixed logits for the top-10's dry run, then [sms][2 * KT] float scratch
    unsigned long long* lg = nullptr;     // [NSLOT][MAXT][NE] tagged router logits (zero: no tag)
    float* cn = nullptr;                  // [NSLOT][MAXT * CN_HS * CN_ROWS + MAXT * CN_HS] (HcLaunch::cnp)
};
constexpr size_t CN_SLOT = (size_t) CN_PART + CN_SSN;
DevInfo g_dev[16];
std::mutex g_dev_mu;
const DevInfo& dev_info() {
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16) {
        static DevInfo none;
        return none;
    }
    DevInfo& d = g_dev[dev];
    if (!d.checked.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(g_dev_mu);
        if (!d.checked.load(std::memory_order_relaxed)) {
            int major = 0, minor = 0, sms = 0, optin = 0;
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
            cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
            const char* cap = std::getenv("STRATA_Q4X_CHAIN_SMS");   // (debug: as on a card with fewer SMs)
            if (cap != nullptr) sms = std::max(64, std::min(sms, std::atoi(cap)));
            d.sms = sms;
            d.ok = basalt_hc::core::cuda_cc_is_ours(major, minor) && optin >= SMEM + 1024 &&
                   cudaMalloc((void**) &d.t10, ((size_t) NE + (size_t) sms * 2 * KT) * 4) == cudaSuccess &&
                   cudaMalloc((void**) &d.cn, (size_t) NSLOT * CN_SLOT * 4) == cudaSuccess &&
                   cudaMalloc((void**) &d.lg, (size_t) NSLOT * MAXT * NE * 8) == cudaSuccess &&
                   cudaMemset(d.lg, 0, (size_t) NSLOT * MAXT * NE * 8) == cudaSuccess;
            if (d.ok) {   // distinct logits with a few ties, so the dry run takes the usual path
                std::vector<float> f(NE);
                for (int e = 0; e < NE; ++e) f[e] = (float) (((e * 389) % NE) / 64.0 - 4.0 + (e % 97 == 0 ? 0.0 : 0.001));
                d.ok = basalt_hc::core::device_copy(d.t10, f.data(), NE * 4, cudaMemcpyHostToDevice) == cudaSuccess;
            }
            for (int t = 0; t < MAXT && d.ok; ++t) {
                {
                    d.ok = cudaFuncSetAttribute(read_kernel(false, false, t + 1), cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) == cudaSuccess;
                }
            }
            cudaGetLastError();
            d.checked.store(true, std::memory_order_release);
        }
    }
    return d;
}
}  // namespace 
bool hc_fused_supported_a3b() { return dev_info().ok; }
namespace {
// cuTensorMapEncodeTiled from the driver.
using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                              const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                              CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
EncodeFn encode_fn() {
    static const EncodeFn f = [] {
        void* p = nullptr;
        cudaDriverEntryPointQueryResult q{};
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q) != cudaSuccess ||
            q != cudaDriverEntryPointSuccess) {
            cudaGetLastError();
            return (EncodeFn) nullptr;
        }
        return reinterpret_cast<EncodeFn>(p);
    }();
    return f;
}
// dims[0] elements of the type, innermost; strides (bytes) of dims 1.. ; box per dim.
bool tmap(CUtensorMap* m, const void* base, CUtensorMapDataType ty, int rank, const cuuint64_t* dims,
          const cuuint64_t* strides, const cuuint32_t* box) {
    const EncodeFn f = encode_fn();
    if (f == nullptr || base == nullptr) return false;
    const cuuint32_t es[5] = {1, 1, 1, 1, 1};
    return f(m, ty, (cuuint32_t) rank, const_cast<void*>(base), dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
             CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}
// A row-major [rows][cols] matrix (row stride `stride` bytes), box [box_r][box_c].
bool tmap_2d(CUtensorMap* m, const void* base, CUtensorMapDataType ty, uint64_t cols, uint64_t rows, uint64_t stride,
             uint32_t box_c, uint32_t box_r) {
    const cuuint64_t dim[2] = {cols, rows}, str[1] = {stride};
    const cuuint32_t box[2] = {box_c, box_r};
    return tmap(m, base, ty, 2, dim, str, box);
}
struct CnMaps {
    CUtensorMap tm[6];
    bool ok;
    std::array<const void*, 5> other_addresses;
};
// The tensor maps of a read's 8-bit matrices; false when one failed.
bool cn_maps(const HcFusedArgs& h, CUtensorMap* tm) {
    static std::mutex mu;
    static std::unordered_multimap<const void*, CnMaps> cache;
    std::lock_guard<std::mutex> lk(mu);
    // the int8-row form: its codes in place of the 8-bit copies' (their scales are read from global memory)
    const void* qdown = h.i8_down != nullptr ? (const void*) h.i8_down : (const void*) h.q_down;
    const void* qup = h.i8_up != nullptr ? (const void*) h.i8_up : (const void*) h.q_up;
    const std::array<const void*, 5> other_addresses = {h.i8_down ? nullptr : h.s_down, h.q_inject,
                                                        h.q_inject ? h.s_inject : nullptr, qup,
                                                        h.i8_up ? nullptr : h.s_up};
    const auto [first, last] = cache.equal_range(qdown);
    auto it = std::find_if(first, last, [&](const auto& entry) { return entry.second.other_addresses == other_addresses; });
    if (it == last) {
        CnMaps c{};
        c.other_addresses = other_addresses;
        constexpr auto U64 = CU_TENSOR_MAP_DATA_TYPE_UINT64, U16 = CU_TENSOR_MAP_DATA_TYPE_UINT16;
        c.ok = tmap_2d(&c.tm[0], qdown, U64, D / 8, LR, D, CN_W / 8, 4) &&
               (h.i8_down != nullptr || tmap_2d(&c.tm[1], h.s_down, U16, D / G8, LR, D / G8 * 2, CN_W / G8, 4)) &&
               (h.q_inject == nullptr || (tmap_2d(&c.tm[2], h.q_inject, U64, D / 8, HC, D, CN_W / 8, 4) &&
                                          tmap_2d(&c.tm[3], h.s_inject, U16, D / G8, HC, D / G8 * 2, CN_W / G8, 4)));
        // q_up [HC][N][LR] as (16 bytes, column, stream, k-chunk) -> hc_up_tma's chunk layout; s_up [HC][N][SU8]
        const cuuint64_t qd[4] = {2, N, HC, LR / 16}, qs[3] = {LR, (cuuint64_t) N * LR, 16};
        const cuuint32_t qb[4] = {2, UPCM_SL, HC, LR / 16};
        const cuuint64_t sd[3] = {SU8, N, HC}, ss[2] = {SU8 * 2, (cuuint64_t) N * SU8 * 2};
        const cuuint32_t sb[3] = {SU8, UPCM_SL, HC};
        c.ok = c.ok && tmap(&c.tm[4], qup, U64, 4, qd, qs, qb) && (h.i8_up != nullptr || tmap(&c.tm[5], h.s_up, U16, 3, sd, ss, sb));
        it = cache.emplace(qdown, c);
    }
    std::copy(it->second.tm, it->second.tm + 6, tm);
    return it->second.ok;
}
// Q8_0 rows (34-byte blocks: f16 scale, 32 codes) as codes [rows][cols] and scales [rows][srow]: the same values
__global__ void q8_split_kernel(const uint8_t* w, int8_t* q, uint16_t* s, int nb, int srow, long long blocks) {
    const long long k = (long long) blockIdx.x * (blockDim.x / 8) + threadIdx.x / 8;
    if (k >= blocks) return;
    const int i = threadIdx.x % 8;
    const uint16_t* b = reinterpret_cast<const uint16_t*>(w + k * 34);
    const unsigned v = (unsigned) b[1 + 2 * i] | (unsigned) b[2 + 2 * i] << 16;
    reinterpret_cast<unsigned*>(q + k * 32)[i] = v;
    if (i == 0) s[k / nb * srow + k % nb] = b[0];
}
}  // namespace 
bool hc_chain_launch(const HcFusedArgs& a, int slot, cudaStream_t s) {
    const DevInfo& d = dev_info();
    if (!d.ok) return false;
    HcLaunch L{};
    L.a = a; L.nb = d.sms; L.slot = slot % NSLOT; L.t10_dummy = d.t10; L.t10_scratch = d.t10 + NE; L.early = a.next_early ? 1 : 0;
    L.cnp = d.cn + (size_t) L.slot * CN_SLOT; L.cns = L.cnp + CN_PART; L.lg64 = d.lg + (size_t) L.slot * MAXT * NE;
    CUtensorMap maps[6];
    if (!cn_maps(L.a, maps)) return false;
    std::memcpy(L.tm, maps, sizeof L.tm);
    L.nu = up_q8_inline(a) ? CN_MIN_NU : 0;
    strata::kernels::pdl_launch(read_kernel(false, false, a.T), dim3((unsigned) L.nb), dim3(THREADS), (size_t) SMEM, s, L);
    return cudaGetLastError() == cudaSuccess;
}
}  // namespace basalt_hc::kernels
namespace strata::kernels::q35 {
namespace bk = basalt_hc::kernels;
bool hc_chain_ready() { return bk::hc_fused_supported_a3b(); }
size_t hc_chain_bytes(int rows, int cols) { return ((size_t) rows * cols + (size_t) rows * ((cols / 32 + 7) / 8 * 8) * 2 + 511) / 256 * 256; }
HcCopy hc_chain_copy(const void* w, int rows, int cols, void* at, cudaStream_t s) {
    HcCopy c;
    c.q = (const int8_t*) at;
    const size_t nq = (size_t) rows * cols;
    c.s = (const uint16_t*) ((char*) at + (nq + 255) / 256 * 256);
    const long long n = (long long) nq / 32;
    bk::q8_split_kernel<<<(unsigned) ((n + 31) / 32), 256, 0, s>>>((const uint8_t*) w, (int8_t*) at, (uint16_t*) c.s, cols / 32, (cols / 32 + 7) / 8 * 8, n);
    return c;
}
bool hc_chain(const HcChain& a, cudaStream_t s) {
    bk::HcFusedArgs h;
    h.T = a.T; h.n_embd = 2048; h.R = a.R; h.R_out = a.R; h.apply = a.add != nullptr; h.bo_prev = a.add; h.inj_prev = a.inj_prev;
    h.w_norm = a.norm; h.w_down = (const uint16_t*) a.down.q; h.w_up = (const uint16_t*) a.up.q;
    h.w_inject = (const uint16_t*) a.inject.q; h.eps = a.eps; h.lo = a.lo; h.rs = a.rs; h.inject_out = a.inj_out;
    h.mixed = a.x; h.xn = a.xn; h.xq = a.xq; h.next_early = a.next_early;
    h.q_down = a.down.q; h.s_down = a.down.s; h.q_up = a.up.q; h.s_up = a.up.s; h.q_inject = a.inject.q; h.s_inject = a.inject.s;
    return bk::hc_chain_launch(h, a.slot, s);
}
}  // namespace strata::kernels::q35
#else   // (NVIDIA tensor cores and tensor maps: the AMD build keeps the separate launches)
namespace strata::kernels::q35 {
bool hc_chain_ready() { return false; }
size_t hc_chain_bytes(int, int) { return 0; }
HcCopy hc_chain_copy(const void*, int, int, void*, cudaStream_t) { return {}; }
bool hc_chain(const HcChain&, cudaStream_t) { return false; }
}  // namespace strata::kernels::q35
#endif
