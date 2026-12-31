// src/core/glm_fast_state.hpp - the fast path's private state (Glm5Model::FastState) and host helpers, shared by
// src/core/glm_fast_path.cu (the one-token decode path) and src/core/glm_prefill.cu (the batched prompt path).
// Not a public header: glm_model.cu also uses it to reset request-local routing errors.
#pragma once

#include "strata/core/glm_model.hpp"
#include "strata/igpu/igpu_lane.h"
#include "strata/kernels/glm_fast.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "glm_memory.hpp"
#include "glm_expert_helper.hpp"
#include "glm_layer_graphs.hpp"

#include "strata/qtypes.hpp"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>   // (pin_thread's SetThreadAffinityMask)
#include <malloc.h>    // (host_staging_alloc: _aligned_malloc)
#endif

#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include "strata/kernels/qwen35_fast.hpp"
#include <memory>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <vector>
#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#endif

namespace strata::core {
namespace glmfast {
// unified memory: MemAvailable less the headroom (glm_memory.hpp's uma_budget), bytes, now - what an integrated
// device's pool can grow to (glm_fast_path.cu; the prompt path's estimate of the pool to come reads it too)
size_t uma_room_now();
// the RAM free now (MemAvailable; Windows: the smaller of the free RAM and commit), the machine's RAM (MemTotal, Linux;
// 0 when unknown) and the headroom the RAM tier leaves (STRATA_GLM_RAM_HEADROOM_GB), bytes / GB - glm_fast_path.cu's,
// for the q4x PLE table's RAM rule (qwen35_fast_path.cu q4x_ple_setup)
int64_t ram_avail_bytes();
int64_t ram_total_bytes();
double ram_tier_headroom_gb(bool unified);
inline bool cuda_ok(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}
// a host buffer the GPU copies from, grown to `want` floats: pinned when the driver gives it, else ordinary memory
// (#61: on Windows HIP the RAM tier can use up the driver's pinned limit; a copy from ordinary memory is slower, the
// output the same)
inline bool host_rows_grow(float*& p, size_t& n, bool& pageable, size_t want, const char* what, std::string& err) {
    if (n >= want) return true;
    if (p != nullptr) {
        if (pageable) std::free(p);
        else cudaFreeHost(p);
    }
    p = nullptr;
    n = 0;
    pageable = false;
    // (STRATA_TEST_NO_PIN=1: skip the pinned try - the tests' way to reach the fallback on a box with room)
    static const bool no_pin = [] { const char* v = std::getenv("STRATA_TEST_NO_PIN"); return v != nullptr && v[0] == '1'; }();
    if (no_pin || cudaHostAlloc((void**) &p, want * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
        if (!no_pin) (void) cudaGetLastError();
        p = (float*) std::malloc(want * sizeof(float));
        if (p == nullptr) {
            err = std::string(what) + " did not allocate";
            return false;
        }
        pageable = true;
        static std::atomic<bool> said{false};
        if (!said.exchange(true))
            std::fprintf(stderr, "glm fast: %s: no pinned memory left (the GPU driver's limit) - using ordinary memory "
                                 "(%.1f MB; the same output)\n", what, (double) (want * sizeof(float)) / 1e6);
    }
    n = want;
    return true;
}
// a host staging buffer the GPU reads with cudaMemcpyAsync only (never mapped, never read by a kernel): pinned when the
// driver gives it, else ordinary memory, 4 KiB aligned (#61's other half: the prompt path's embedding rows and disk
// landing ring).  An async copy from ordinary memory is staged by the driver before the call returns, so the buffer
// may be written again as soon as it would be with pinned memory - the copy is slower, the output the same.
// pageable = true when it is ordinary memory (host_staging_free must be told).  STRATA_TEST_NO_PIN=1 skips the pinned
// try (as host_rows_grow).
inline bool test_no_pin() {   // STRATA_TEST_NO_PIN=1 (tests only): the prompt staging's pinned tries are skipped
    static const bool v = [] { const char* e = std::getenv("STRATA_TEST_NO_PIN"); return e != nullptr && e[0] == '1'; }();
    return v;
}
inline void* host_staging_alloc(size_t bytes, bool& pageable, const char* what) {
    pageable = false;
    void* p = nullptr;
    const bool no_pin = test_no_pin();
    if (!no_pin && cudaHostAlloc(&p, bytes, cudaHostAllocDefault) == cudaSuccess) return p;
    if (!no_pin) (void) cudaGetLastError();
    p = nullptr;
    const size_t n = (bytes + 4095) / 4096 * 4096;
#ifdef _WIN32
    p = _aligned_malloc(n, 4096);
#else
    if (posix_memalign(&p, 4096, n) != 0) p = nullptr;
#endif
    if (p == nullptr) return nullptr;
    pageable = true;
    std::fprintf(stderr, "glm fast: %s: no pinned memory left (the GPU driver's limit) - using ordinary memory "
                         "(%.1f MB; the same output, slower copies)\n", what, (double) bytes / 1e6);
    return p;
}
inline void host_staging_free(void* p, bool pageable) {
    if (p == nullptr) return;
    if (!pageable) {
        cudaFreeHost(p);
        return;
    }
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}
// the next token from the device: outside [0, n_vocab) is the argmax's "no pick" (0x7fffffff) - every logit was NaN
// (or -inf), the forward is broken.  An error (the caller reports it once and stops) rather than a token that reads
// past the embedding table or prints garbage
inline bool token_ok(int64_t tok, int64_t n_vocab, int64_t pos, std::string& err) {
    if (tok >= 0 && tok < n_vocab) return true;
    err = "the logits at position " + std::to_string(pos) + " are NaN (no finite value for the next token: got id " +
          std::to_string(tok) + ") - stopping";
    return false;
}
inline bool wait_event(cudaEvent_t ev, const char* what, std::string& err) {
    cudaError_t e;
    while ((e = cudaEventQuery(ev)) == cudaErrorNotReady) std::this_thread::yield();
    return cuda_ok(e, what, err);
}

namespace gf = strata::kernels::glmf;

inline void cpu_relax() {
#if defined(__x86_64__) && !defined(_WIN32)
    asm volatile("pause" ::: "memory");
#elif defined(__aarch64__) && !defined(_WIN32)
    asm volatile("yield" ::: "memory");
#endif
}

// a thread's CPUs: `cpus` (empty: left to the OS).  Linux, and Windows within its first processor group (CPUs 0-63:
// SetThreadAffinityMask - issue #4, a single-GPU i7-14700K on Windows 11); elsewhere a no-op.
inline void pin_thread(std::thread::native_handle_type h, const std::vector<int>& cpus) {
#ifdef __linux__
    if (cpus.empty()) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int c : cpus)
        if (c >= 0 && c < CPU_SETSIZE) CPU_SET(c, &set);
    pthread_setaffinity_np(h, sizeof set, &set);
#elif defined(_WIN32)
    if (cpus.empty()) return;
    DWORD_PTR mask = 0;
    for (int c : cpus)
        if (c >= 0 && c < 64) mask |= (DWORD_PTR) 1 << c;
    if (mask != 0) {
        SetThreadAffinityMask((HANDLE) h, mask);
        THREAD_POWER_THROTTLING_STATE throttling{};
        throttling.Version = THREAD_POWER_THROTTLING_CURRENT_VERSION;
        throttling.ControlMask = THREAD_POWER_THROTTLING_EXECUTION_SPEED;
        throttling.StateMask = 0;
        SetThreadInformation((HANDLE) h, ThreadPowerThrottling, &throttling, sizeof(throttling));
        SetThreadPriority((HANDLE) h, THREAD_PRIORITY_ABOVE_NORMAL);
    }
#else
    (void) h;
    (void) cpus;
#endif
}

// a fixed pool of worker threads: run(n, fn) calls fn(0..n-1) across the workers AND the caller and returns
// when all finished.  Jobs are claimed lock-free; a worker spins ~300 us for the next batch before it sleeps,
// because one miss request runs its batches back to back (reads, gate/up, down) and a futex wake per batch
// was most of the CPU path's latency.
class Workers {
public:
    // spin_us: how long an idle worker spins for the next batch before it sleeps; cpus: the CPUs the workers run on
    // (empty: any)
    explicit Workers(int n, int spin_us = 300, const std::vector<int>& cpus = {}) : spin_us_(spin_us), active_(n + 1) {
        for (int i = 0; i < n; ++i) {
            th_.emplace_back([this, i] { loop(i); });
            pin_thread(th_.back().native_handle(), cpus);
        }
    }
    ~Workers() {
        quit_.store(true);
        {
            std::lock_guard<std::mutex> lk(mu_);
        }
        cv_.notify_all();
        for (auto& t : th_) t.join();
    }
    void run(int n, const std::function<void(int)>& fn) {
        if (n <= 0) return;
        std::lock_guard<std::mutex> one(run_mu_);   // a pool a split's parts share: one batch at a time
        const uint64_t g = (gen_.load(std::memory_order_relaxed) + 1) & 0xffffffffu;
        // the ticket packs (generation, next index): a straggler of an older batch can never claim (or burn)
        // an index of this one - its CAS fails on the generation.  The old batch's ticket is CLOSED before total_
        // changes: a straggler that read the spent ticket (old generation, index n_old) and then this batch's larger
        // total_ would otherwise claim index n_old of the old batch - and run this batch's job with it, done_ counting
        // it too, so run() could return while a job still ran (a crash once the caller's frame was gone)
        ticket_.store((g << 32) | 0x7fffffffu, std::memory_order_seq_cst);   // (an index no batch reaches)
        fn_ = &fn;
        total_.store(n, std::memory_order_release);
        done_.store(0, std::memory_order_relaxed);
        ticket_.store(g << 32, std::memory_order_release);
        gen_.store(g, std::memory_order_release);
        if (sleeping_.load(std::memory_order_acquire) > 0) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_all();
        }
        work(g);
        while (done_.load(std::memory_order_acquire) < n) cpu_relax();
    }
    int size() const { return (int) th_.size() + 1; }
    // only the caller and the first n - 1 workers take jobs (fewer threads without a restart: setup's calibration);
    // a batch's job count should be active() for one job a thread
    void set_active(int n) { active_.store(std::max(1, std::min(n, size())), std::memory_order_release); }
    int active() const { return active_.load(std::memory_order_acquire); }

private:
    void work(uint64_t g) {
        for (;;) {
            uint64_t t = ticket_.load(std::memory_order_acquire);
            if ((t >> 32) != g) return;
            const int n = total_.load(std::memory_order_acquire);
            if ((int) (t & 0xffffffffu) >= n) return;
            if (!ticket_.compare_exchange_weak(t, t + 1, std::memory_order_acq_rel)) continue;
            (*fn_)((int) (t & 0xffffffffu));
            done_.fetch_add(1, std::memory_order_acq_rel);
        }
    }
    void loop(int id) {
        uint64_t seen = gen_.load();
        for (;;) {
            const auto t0 = std::chrono::steady_clock::now();
            int spins = 0;
            // a worker set_active left out sleeps at once: spinning, it held a CPU the active ones and the disk
            // readers wanted, so the setup's calibration timed fewer threads on a CPU still full of spinners
            // (24-core Ultra 9 275HX, no SMT, Windows: a decode's disk wait 16.8 ms with 24 threads, 8.1 ms with 16)
            const bool idle = id + 1 >= active_.load(std::memory_order_acquire);
            while (gen_.load(std::memory_order_acquire) == seen) {
                if (quit_.load(std::memory_order_relaxed)) return;
                cpu_relax();
                if (idle || ((++spins & 255) == 0 &&
                             std::chrono::steady_clock::now() - t0 > std::chrono::microseconds(spin_us_))) {
                    std::unique_lock<std::mutex> lk(mu_);
                    sleeping_.fetch_add(1);
                    cv_.wait(lk, [&] { return quit_.load() || gen_.load() != seen; });
                    sleeping_.fetch_sub(1);
                    break;
                }
            }
            if (quit_.load()) return;
            seen = gen_.load(std::memory_order_acquire);
            if (id + 1 < active_.load(std::memory_order_acquire)) work(seen);
        }
    }
    int spin_us_;
    std::vector<std::thread> th_;
    std::mutex mu_, run_mu_;
    std::condition_variable cv_;
    const std::function<void(int)>* volatile fn_ = nullptr;
    std::atomic<int> total_{0}, done_{0}, sleeping_{0}, active_;
    std::atomic<uint64_t> ticket_{0}, gen_{0};
    std::atomic<bool> quit_{false};
};

// [off, off + len) of a shard into dst (O_DIRECT when the shard has a direct fd; see glm_fast_path.cu)
void read_slice(const Glm5Model::Shard& sh, uint64_t off, size_t len, uint8_t* dst);

// The bytes the prompt MMQ reads past a down matrix's last row: it reads K in whole tiles (256 values, FP4 512 -
// counted as 512 for every type), so with n_ff not a multiple of 512 (qwen4exp's 640) the last row's last tile runs
// past the matrix.  The prompt path zeroes those bytes in the slot's padding (glm_prefill.cu, zero_tails).
inline size_t mmq_down_over(int d_type, int64_t n_ff) {
    if (n_ff <= 0 || n_ff % 512 == 0 ||
        d_type == strata::kernels::exl3::kTypeEXL3 || d_type == strata::kernels::fitq::kTypeFITQ)
        return 0;
    const int64_t qk = strata::qt::blck_size((strata::qt::Type) d_type);
    if (qk <= 0) return 0;
    return (size_t) ((512 - n_ff % 512) / qk) * strata::qt::type_size((strata::qt::Type) d_type);
}

// A layer's VRAM slot stride: the expert blob ([gate | up | down]) rounded up so that both matrices' block sizes and
// 16 bytes divide it - llama.cpp's MMQ addresses expert e of a pool partition as base + e * stride in WHOLE blocks,
// so the prompt path multiplies the resident experts where they lie.  The padding also holds the down MMQ's
// over-read (mmq_down_over, n_ff the experts' width): a blob the rounding leaves too little room after (Qwen3.8's
// Q8_0 down behind IQ4_XS gate/up: 0 bytes) gets one more block-aligned step - other strides stay as they were.
inline size_t expert_stride(size_t blob, int gu_type, int d_type, int64_t n_ff, int up_type = -1) {
    // an EXL3 blob: every piece is a multiple of 256 bytes, no ggml blocks to keep whole (the prompt path does not
    // multiply these with MMQ)
    if (gu_type == strata::kernels::exl3::kTypeEXL3 || d_type == strata::kernels::exl3::kTypeEXL3)
        return (blob + 255) / 256 * 256;
    // a FITQ 2.0 blob: [gate | up | down] pieces 16-byte aligned; 256-byte slot stride keeps every blob base aligned
    if (gu_type == strata::kernels::fitq::kTypeFITQ || d_type == strata::kernels::fitq::kTypeFITQ ||
        up_type == strata::kernels::fitq::kTypeFITQ)
        return (blob + 255) / 256 * 256;
    size_t a = 16;
    const size_t b1 = strata::qt::type_size((strata::qt::Type) gu_type), b2 = strata::qt::type_size((strata::qt::Type) d_type);
    if (b1 > 0) a = std::lcm(a, b1);
    if (b2 > 0) a = std::lcm(a, b2);
    if (up_type >= 0 && up_type != gu_type) {   // a mixed layer: up's blocks whole too
        const size_t b3 = strata::qt::type_size((strata::qt::Type) up_type);
        if (b3 > 0) a = std::lcm(a, b3);
    }
    const size_t s = (blob + a - 1) / a * a, over = mmq_down_over(d_type, n_ff);
    return s - blob >= over ? s : (blob + over + a - 1) / a * a;
}

}  // namespace glmfast

namespace gf = strata::kernels::glmf;

// the zeroed guard after an NVFP4 model's expert allocations (the prompt MMQ's over-read: two 36-byte blocks; a page)
inline constexpr size_t kNvGuard = 4096;

struct Glm5Model::FastState {
    bool unified_memory = false;   // an integrated device on Linux (HIP APUs, CUDA's GB10; STRATA_GLM_UMA=0: off);
                                   // Windows keeps the discrete policy (an APU's memory there is a fixed carve-out)
    bool integrated = false;       // cudaDevAttrIntegrated (any OS)
    size_t uma_budget = 0;         // unified memory: MemAvailable less the headroom when the pool was priced ...
    double uma_avail_gb = 0.0, uma_head_gb = 0.0;   // ... and its two parts (the start line)
    std::atomic<uint64_t> direct_reads{0};   // STRATA_GLM_UMA_DIRECT: RAM-tier experts read in place
    cudaStream_t cs = nullptr, copy = nullptr, ps = nullptr;   // ps: the prefetch side stream
    cudaEvent_t ev_hop = nullptr, ev_done = nullptr, ev_pred = nullptr, ev_pf = nullptr, ev_pf_prev = nullptr;
    // ROUTE TAIL SKIP (STRATA_GLM_TAIL_SKIP=<r>): a trunk route's experts at rank >= r that are not in VRAM are left out
    // (no PCIe pull, no CPU lane, no disk wait); the others keep the router's weights.  8: off.  tail_skips counts them.
    // STRATA_GLM_TAIL_SKIP_W=<share>: also (or instead) those whose share of the route's probability is below it.
    int tail_skip = gf::kMaxK;   // (glmf::kMaxK: off)
    float tail_skip_w = 0.0f;
    bool tail_skip_disk = false;   // STRATA_GLM_TAIL_SKIP_DISK=1: ... only the disk-only ones
    std::atomic<uint64_t> tail_skips{0};
    // EXPERT DEFERRAL (STRATA_GLM_DEFER=1, lossy, off by default): the CPU lane's part of a trunk layer's MoE is not
    // waited for at the layer's end; after the NEXT layer's attention it is written into the residual streams with
    // its own layer's write weights (hc_defer_add).  The device never idles for the lane but at the last trunk
    // layer (its own part, once a token); the draft layer and the verify window keep the in-order sum
    bool defer = false;
    float* post_defer = nullptr;   // device, 8 floats: the FFN write weights of the layer whose part is deferred
    int max_pf = 0;   // STRATA_GLM_PREFETCH_N: measured a net LOSS on Mercury (the window between routes is shorter than one fetch)
    std::atomic<uint64_t> prefetches{0};
    unsigned long long* pf_buf[2] = {nullptr, nullptr};   // [src 8 | dst 8] per layer parity
    int* pf_n_buf[2] = {nullptr, nullptr};
    void* arena = nullptr;
    size_t arena_bytes = 0;
    // activations (device)
    float *x = nullptr, *mixer = nullptr, *ffn = nullptr, *pre = nullptr, *post = nullptr, *comb = nullptr;
    float* part = nullptr;
    unsigned int* counter = nullptr;
    void* xq = nullptr;
    float* proj[3] = {nullptr, nullptr, nullptr};
    float* conv[3] = {nullptr, nullptr, nullptr};
    float *fa = nullptr, *ga = nullptr, *beta = nullptr, *g1 = nullptr, *g2 = nullptr;
    void* gated_q = nullptr;
    float *qr_raw = nullptr, *qr = nullptr, *kv_raw = nullptr, *ik_raw = nullptr, *ig_raw = nullptr, *iw = nullptr;
    float *q = nullptr, *iq = nullptr, *score = nullptr;
    int* cells = nullptr;
    void *qr_q = nullptr, *attn_q = nullptr;
    float* attn_h = nullptr;   // the MLA output before its q8_1 (the BF16 attn_output's float activation)
    float* gated_h = nullptr;  // the KDA gated output before its q8_1 (the BF16 attn_output's float activation)
    float *rlog = nullptr, *plog = nullptr, *sh_g = nullptr, *sh_u = nullptr;
    float* sh_out = nullptr;   // the shared expert's down (n_embd), computed alongside the routed gate/up
    // prediction quality (the next layer's router on this layer's FFN input)
    std::vector<std::array<int, strata::kernels::glmf::kMaxK>> pred_of;   // per layer: the prediction made one layer earlier
    std::atomic<uint64_t> pred_n{0}, pred_overlap{0}, pred_miss{0}, pred_miss_hit{0};
    // ---- LOOKAHEAD (STRATA_GLM_AHEAD=<n layers>, 0 off): every route also names the top-k of the next n layers' routers
    //      on its FFN input; the disk-only experts among them are read into the RAM tier by the reader threads while
    //      the layers in between compute, so their own route finds them on the host (a short wait or none)
    int n_ahead = 0;
    bool ahead_read = false;                   // STRATA_GLM_AHEAD_READ=0: predict and count only
    // STRATA_GLM_RAM_FILL=<n> (default 2 with the disk tail skip, else 0): a boundary's background reads of the most
    // routed disk-only experts into the RAM tier (issue #8: the tail skip never reads the experts it leaves out, so
    // they never leave the disk); one is read over a colder RAM expert when its count beats that one's by
    // STRATA_GLM_RAM_FILL_MARGIN (4)
    int ram_fill = 0;
    uint32_t ram_fill_margin = 4;
    uint64_t fill_issued = 0, fill_evict = 0, fill_passed = 0;
    bool disk_lane = false;                    // STRATA_GLM_DISK_LANE=1: disk misses computed by the lane in RAM
    bool disk_adapt = false;                   // STRATA_GLM_DISK_ADAPT=1: ... evicting at the miss (arena-adapt)
    bool stream_fetch = true;                  // STRATA_GLM_STREAM_FETCH=0: the fetch after the whole read, as before
    int read_chunks = 8;                       // STRATA_GLM_READ_CHUNKS: a part's O_DIRECT reads (also the stream's bits)
    float* alog = nullptr;                     // kAhead x n_expert logits (device)
    std::vector<std::array<std::array<short, gf::kMaxK>, gf::kAhead>> ah_pred;   // per layer: the predictions d+1 layers early
    struct AheadJob {
        int rclass, rslot, il, e;
        uint64_t tag;
        bool fill = false;                     // a RAM fill: read in chunks, each waiting for the routes' reads to end
    };
    std::atomic<int> disk_busy{0};             // a route's own disk reads in flight (the fills yield to them)
    std::mutex ah_mu;                          // the job queue (never held with mu)
    std::condition_variable ah_cv;
    std::vector<AheadJob> ah_q;
    std::vector<std::thread> ah_th;
    bool ah_quit = false;
    std::atomic<int> ah_inflight{0};
    // per RAM class and slot, for kRLoad slots: tag << 2 | phase (0 queued, 1 reading, 2 landed) - a job reads only while
    // the tag it carries is current (a slot freed and reused under it gets a new tag)
    std::vector<std::unique_ptr<std::atomic<uint64_t>[]>> rload;
    uint64_t ah_tag = 0;
    // stats (the service thread)
    uint64_t ah_routes = 0, ah_ov[gf::kAhead] = {0, 0, 0, 0}, ah_npred[gf::kAhead] = {0, 0, 0, 0};
    uint64_t ah_disk = 0, ah_disk_cov[gf::kAhead] = {0, 0, 0, 0}, ah_disk_any = 0;
    uint64_t ah_issued = 0, ah_used = 0, ah_waited = 0, ah_stolen = 0, ah_full = 0, ah_nofree = 0;
    std::atomic<uint64_t> ah_wait_us{0};
    void *sh_hq = nullptr, *hq = nullptr;
    float *dg = nullptr, *du = nullptr;
    void* dhq = nullptr;
    float* dh = nullptr;       // the dense FFN's swiglu h (n_ff_dense), for a BF16 ffn_down
    float* head_x = nullptr;
    void* head_xq = nullptr;
    float* emb = nullptr;
    int* tok = nullptr;
    // the NextN block (the half that carries it): its residual, eh_proj's q8_1 input, its logits and token
    float* mtp_h = nullptr;
    void* mtp_catq = nullptr;
    void* q35_eh_q8 = nullptr;   // the dense qwen35's BF16 / F32 eh_proj as Q8_0 (the drafter's GEMVs read q8_1 only)
    float* mtp_logits = nullptr;
    int* mtp_tok = nullptr;
    int* mtp_tok_h = nullptr;    // pinned
    cudaEvent_t ev_mtp = nullptr;
    // routing
    gf::MoeDev md;
    unsigned long long* tab = nullptr;
    gf::MoeRequest* ring_h = nullptr;
    gf::MoeResponse* resp_h = nullptr;
    float* emb_h = nullptr;     // pinned
    // ZERO-COPY TOKEN BOUNDARY (STRATA_GLM_ZERO_COPY=0 turns it off): the small copies at a token's start and end
    // (the table edits, the embedding row, the argmax / sampler result) went through the copy engines, behind any
    // 8 MB expert move in flight there (0.5-0.9 ms of GPU idle a token on an RTX 5090 at Gen4 x4 with the default
    // promotions).  Instead the kernels read the host-mapped edit sets and a pinned copy of token_embd, and write
    // the token into host-mapped memory.
    bool zero_copy = false;
    int* tok_hd = nullptr;          // tok_h's device address (then tok_h is host-mapped)
    int* tok_in_h = nullptr;        // the token(s) going in, host-mapped: the embedding kernel reads them
    int* tok_in_d = nullptr;
    uint8_t* emb_tab_h = nullptr;   // pinned copy of token_embd (Q8_0), host-mapped
    uint8_t* emb_tab_d = nullptr;
    uint8_t* emb_q8_h = nullptr;    // Qwen3.5's NextN drafter when token_embd did not pin: a Q8_0 copy, host-mapped
    uint8_t* emb_q8_d = nullptr;
    int* upd_key_hd[2] = {nullptr, nullptr};   // the edit sets' device addresses
    unsigned long long* upd_val_hd[2] = {nullptr, nullptr};
    float* hop_h = nullptr;     // pinned, hc * n_embd
    int* tok_h = nullptr;       // pinned
    // per layer: the resolved weights
    struct Layer {
        bool recr = false, moe = false, mtp = false;
        WSlot eh;                                                   // the NextN block: eh_proj and its norms
        const float *enorm = nullptr, *hnorm = nullptr, *shnorm = nullptr;
        const uint16_t *hc_attn_fn = nullptr, *hc_ffn_fn = nullptr;
        const float *hc_attn_scale = nullptr, *hc_attn_base = nullptr, *hc_ffn_scale = nullptr, *hc_ffn_base = nullptr;
        const float *attn_norm = nullptr, *ffn_norm = nullptr;
        WSlot q, k, v, out;
        const uint16_t *f_a = nullptr, *g_a = nullptr, *f_b = nullptr, *g_b = nullptr, *beta = nullptr;
        const float *conv[3] = {nullptr, nullptr, nullptr};
        const float *dt_bias = nullptr, *ssm_a = nullptr, *ssm_norm = nullptr;
        WSlot q_a, q_b, kv_a;
        const float *q_a_norm = nullptr, *kv_a_norm = nullptr, *k_norm_w = nullptr, *k_norm_b = nullptr, *ape = nullptr;
        const uint16_t *idx_k = nullptr, *idx_gate = nullptr, *idx_q_b = nullptr, *idx_proj = nullptr;
        const uint16_t *k_b = nullptr, *v_b = nullptr;
        // STRATA_GLM_DENSE_Q8 (glm5): the GGUF's Q8_0 blocks of the rows above in place of the pack's BF16 expansion
        // (half the bytes a token reads); a set one's BF16 pointer is null
        const void *hc_attn_fn8 = nullptr, *hc_ffn_fn8 = nullptr, *f_a8 = nullptr, *g_a8 = nullptr, *f_b8 = nullptr,
                   *g_b8 = nullptr, *beta8 = nullptr, *idx_k8 = nullptr, *idx_gate8 = nullptr, *idx_q_b8 = nullptr,
                   *k_b8 = nullptr, *v_b8 = nullptr;
        const uint16_t* router = nullptr;
        int router_type = gf::kTypeBF16;                            // deepseek41: kTypeF32 (router then points at F32)
        const float* router_bias = nullptr;
        const float* router_bias_vl = nullptr;                      // deepseek41: exp_probs_b_vl (an image position's bias)
        WSlot sh_gate, sh_up, sh_down;
        WSlot ffn_gate, ffn_up, ffn_down;
        int gu_type = 0, d_type = 0;
        // gu_type / gu_bytes: the gate role's; up_type / up_bytes: the up role's - the same but in a mixed layer
        // (unsloth's UD-IQ1_S Qwen3.8: IQ2_S gate + IQ2_XXS up), whose blob is [gate | up | down] at their own sizes
        int up_type = 0;
        size_t blob = 0, down_off = 0, gu_bytes = 0, dn_bytes = 0, up_bytes = 0;
        bool mixed() const { return up_type != gu_type; }
        bool dn_col = false;   // MXFP4 down rows held in 32-column groups in both tiers (kernels/fp4_sparse_down.hpp)
        // NVFP4 experts: the second-level scales, [n_expert][2] = (gate = up, down) - device (MoeDev::nv_scale) and
        // host (the CPU lane); empty for every other type
        float* nv_scale = nullptr;
        std::vector<float> nv_host;
        // ---- deepseek4 (dsv4_fast_path.cu): the attention mixer's weights and this layer's caches
        int ratio = 0;                                              // 0 window only, 4 CSA, 128 HCA
        WSlot kv, out_a, out_b, comp_kv, comp_gate, idx_comp_kv, idx_comp_gate, idx_q_b_q;
        const float *sinks = nullptr, *comp_ape = nullptr, *comp_norm = nullptr, *idx_comp_ape = nullptr,
                    *idx_comp_norm = nullptr, *idx_proj_f = nullptr;
        const int* tid2eid = nullptr;                               // hash-routed layers: [vocab][k] expert ids
        uint16_t* raw = nullptr;                                    // the window ring (FP16 rows of head_dim)
        uint16_t* comp_cache = nullptr;                             // compressed rows (CSA / HCA)
        uint16_t* idx_cache = nullptr;                              // the indexer's compressed keys (CSA)
        float *ring_kv = nullptr, *ring_sc = nullptr, *iring_kv = nullptr, *iring_sc = nullptr;
        // ---- deepseek41 (dsv41_fast_path.cu): the KV-source / index-source roles and Engram
        int slot = -1;                                              // the compressed cache read (-1: window only)
        bool kv_src = false, idx_src = false;
        int eng = -1;                                               // Engram table (-1: none)
        WSlot idx_k_w, eng_kv;                                      // indexer.attn_k (BF16), engram_kv (BF16)
        const float *idx_k_norm = nullptr, *eng_qn = nullptr, *eng_kn = nullptr;
        // ---- qwen35moe (qwen35_fast_path.cu)
        WSlot qkv, zg, ssm_o, alpha_w, beta_w;                      // GDN: attn_qkv, attn_gate, ssm_out, ssm_alpha, ssm_beta
        const float* conv1d = nullptr;                              // ssm_conv1d, [C][d_conv] (GGUF: ne0 = d_conv)
        WSlot aq, ak, av;                                           // attention: attn_q (q | gate a head), attn_k, attn_v
        const float *q_norm = nullptr, *k_norm = nullptr, *post_norm = nullptr, *sh_gate_w = nullptr;
        float *gdn_state = nullptr, *gdn_conv = nullptr;            // (S x h_v x S), (C x (d_conv - 1))
        uint16_t *kc = nullptr, *vc = nullptr;                      // the KV cache, FP16 [ctx][attn_head_kv][head_dim]
        // ---- memt (memt_path.cu): the memory layer's index (-1: none), memt_in's rows (q | k | v | b | w | f | g, BF16
        // [rows][n_embd]), f_down / g_down (BF16 [heads x 256][256]), the decay bias / log scales, the read's norm
        int mt = -1;
        const uint16_t *mt_in = nullptr, *mt_fd = nullptr, *mt_gd = nullptr;
        const float *mt_bias = nullptr, *mt_dsl = nullptr, *mt_onorm = nullptr;
        // MemT-1.0-Flash (memt4_*): memt_in (q | k | v | b | w | f | g latents), the expansions, the norms, g's bias
        WSlot mt4_in, mt4_qup, mt4_kup, mt4_vup, mt4_bup, mt4_wup, mt4_fd, mt4_gd;
        const float *mt4_qn = nullptr, *mt4_kn = nullptr, *mt4_vn = nullptr, *mt4_gb = nullptr;
        // ---- laguna (qwen35_fast_path.cu): the q heads, a window layer, the cache's rows (a ring for a window
        // layer: position j in row j % lag_ring), attn_gate (n_embd -> heads)
        int lag_heads = 0, lag_ring = 0;
        bool lag_swa = false;
        WSlot lag_g;
        // ---- muse (Muse-Glimmer, on the laguna layers): the sandwich norms' post norms - post_attention_norm on the
        // attention's output, post_ffw_norm on the FFN's (post_norm is ffn_norm, the FFN's pre-norm); lag_g is the
        // per-channel output gate (n_embd -> n_head x 128)
        const float *mu_post_a = nullptr, *mu_post_f = nullptr;
        // ---- qwen4exp (q4x, qwen35_fast_path.cu): the hyper-connections' mixers, [0] the attention's, [1] the FFN's
        struct Hc4 {
            const float* norm = nullptr;                            // the grouped norm's gamma [hc][n_embd]
            WSlot down, up, inject;                                 // hc*n_embd -> hc_lr, hc_lr -> hc*n_embd, -> hc
        } hc4[2];
        // ---- sensenova_loop: the mHC routers ([0] the attention's, [1] the FFN's): 8 x 2 n_embd weights, 8 biases (F32)
        const float* mhc_w[2] = {nullptr, nullptr};
        const float* mhc_b[2] = {nullptr, nullptr};
        // qwen4exp's QSA indexer (an attention layer): k_proj / q_proj (BF16), their norms, and the block keys -
        // the raw tail, the spare slot's key, the pooled keys (normed, rotated; the old path's indexer_key_append)
        WSlot q4_ik, q4_iq;
        const float *q4_ikn = nullptr, *q4_iqn = nullptr;
        float *q4_tail = nullptr, *q4_dead = nullptr, *q4_pooled = nullptr;
        int32_t* q4_bpos = nullptr;
        // Qwen3.8-27B QSA (qsa27.hpp): the same fields with FP32 k_proj / q_proj, q4_ikn the cell key's norm
        // (k_norm.pre_weight) and this the block key's (k_norm.weight); q4_tail the raw keys of the block being filled
        const float* q27_kbn = nullptr;
        // ---- ling (ling_fast_path.cu): KDA f_a / g_a (n_embd -> d_inner) and ssm_beta (n_embd -> n_head); MLA attn_q
        // (n_embd -> heads x (nope + rope)), attn_kv_a_mqa (n_embd -> kv_lora + rope), attn_gate (n_embd -> heads),
        // attn_kv_a_norm, the absorbed k_b ([head][kv_lora][nope]) / v_b ([head][v][kv_lora]) as F32 rows
        WSlot lg_f, lg_g, lg_beta, lg_wq, lg_kva, lg_gate;
        // Ling-3.3 (ling_csa.cu): q_a / q_b / q_a_norm in rn_qa / rn_qb / rn_qan and the indexer's query, key and head
        // weights in gi_iqb / gi_ik / gi_iproj (gi_ikn / gi_iknb its norm); the members' gate and its position bias; the
        // raw rows' ring (the pooled keys: vc)
        WSlot csa_gate;
        const float* csa_ape = nullptr;
        float* csa_ring = nullptr;
        // ---- raon (raon_fast_path.cu): RDA f_a (n_embd -> 128) / f_b (128 -> d_inner), the write delta ssm_rda (n_embd
        // -> n_head), the output gate ssm_g (n_embd -> d_inner), +exp(A_log) per head (rn_apos); MLA q_a (n_embd ->
        // q_lora), q_a_norm, q_b (q_lora -> heads x 192), the gate per channel (n_embd -> heads x 128) in lg_gate, kv_a /
        // kv_a_norm / k_b / v_b in lg_kva / lg_kvn / lg_kb / lg_vb; the two mHC sites' selectors (BF16 [17][4 n_embd]),
        // bases [17] and scales [4]; the effort steering vector (n_embd, nullptr where the layer has none)
        // ---- nc (nemochonk_fast_path.cu).  GDP: q / k / v / out (the qwen35 slots above: attn_q n_embd -> heads x 128,
        // attn_k -> x steps, attn_v -> heads x 64 x steps, attn_output inner -> n_embd), conv[0] (ssm_conv1d
        // [channels][d_conv]), dt_bias, ssm_a, ssm_norm, nc_beta (n_embd -> heads x steps), nc_alpha (n_embd -> heads),
        // nc_gate (attn_gate: n_embd -> inner).  MQA: aq / ak / av / out.  The hyper-connections: nc_rd[0..2] the
        // attention / FFN / MoE-shortcut read weights [hc] (null: no such read), nc_mix[0..1] / nc_wr[0..1] the
        // attention and FFN writes ([hc][hc] row-major, [hc]).  The FFN (nc_ffn: 0 none, 1 dense, 2 MoE): ffn_up /
        // ffn_down (dense), nc_lat_down / nc_lat_up / nc_sh_up / nc_sh_down, nc_pre_norm (ffn_pre_exp_norm),
        // nc_routed_norm; nc_q8: a quantized weight reads the read's q8_1
        // the DSA indexer of an MQA layer: nc_ik (indexer.attn_k: n_embd -> idx_key), nc_iqb (indexer.attn_q_b: n_embd ->
        // idx_heads x idx_key), nc_iproj (indexer.proj: n_embd -> idx_heads), the two LayerNorms' weight / bias
        // (k_norm over idx_key, q_norm over n_embd), nc_keys the layer's key cache [ctx][idx_key] FP16
        WSlot nc_beta, nc_alpha, nc_gate, nc_lat_down, nc_lat_up, nc_sh_up, nc_sh_down, nc_ik, nc_iqb, nc_iproj;
        const float *nc_ikn_w = nullptr, *nc_ikn_b = nullptr, *nc_iqn_w = nullptr, *nc_iqn_b = nullptr;
        uint16_t* nc_keys = nullptr;
        const float* nc_rd[3] = {nullptr, nullptr, nullptr};
        const float* nc_mix[2] = {nullptr, nullptr};
        const float* nc_wr[2] = {nullptr, nullptr};
        const float *nc_pre_norm = nullptr, *nc_routed_norm = nullptr;
        int nc_ffn = 0;
        // ---- nh (nemotron_fast_path.cu).  nh_kind 0 Mamba-2: q = ssm_in (n_embd -> nh_in_proj), out = ssm_out,
        // conv[0] / conv[1] the conv's taps [channels][d_conv] and bias, dt_bias, ssm_a, nh_d (ssm_d), ssm_norm;
        // 1 attention: aq / ak / av / out; 2 the MoE: nc_sh_up / nc_sh_down (the router and the experts: fast_setup's)
        int nh_kind = 0;
        const float* nh_d = nullptr;
        WSlot rn_fa, rn_fb, rn_rda, rn_qa, rn_qb;
        const float *rn_apos = nullptr, *rn_qan = nullptr, *rn_steer = nullptr;
        const uint16_t* rn_hc_fn[2] = {nullptr, nullptr};
        const float* rn_hc_base[2] = {nullptr, nullptr};
        const float* rn_hc_scale[2] = {nullptr, nullptr};
        const float *lg_kvn = nullptr, *lg_kb = nullptr, *lg_vb = nullptr, *lg_a_neg = nullptr;
        // ---- giga (GigaChat4; giga_bind.cu): each GatedNorm is its RMSNorm weight w [n] plus the gate's two F32 rank-r
        // matrices - up [r][n] (rows of n: the GGUF's *_gate_up, ne0 n, the n -> r projection) and down [n][r] (rows of
        // r: *_gate_down, ne0 r, r -> n); out = y * 2 * sigmoid(down . silu(up . y)), y = rms(x) * w.
        // [0] attn_norm, [1] post_attention_norm, [2] ffn_norm, [3] post_ffw_norm (n_embd); MLA q_a_norm (q_lora) and
        // kv_a_norm (kv_lora).  GDN: qkv / zg / ssm_o / alpha_w / beta_w / conv1d / dt_bias / ssm_a / ssm_norm (qwen35's).
        // MLA: rn_qa / rn_qb (q LoRA), lg_kva, lg_gate (n_embd -> heads x 128), lg_kb / lg_vb (F32 rows, raon's layout:
        // k_b [head][512][128], v_b [head][128][512]), out.  DSA indexer: gi_iqb (q_lora -> idx_heads x idx_key), gi_ik
        // (n_embd -> idx_key), gi_ikn (its k norm weight [idx_key]), gi_iproj (n_embd -> idx_heads)
        struct GatedNorm {
            const float *w = nullptr, *down = nullptr, *up = nullptr;
        };
        GatedNorm gn[4], gn_qa, gn_kva;
        WSlot gi_iqb, gi_ik, gi_iproj;
        const float* gi_ikn = nullptr;
        const float* gi_iknb = nullptr;   // (ds32: the indexer's key LayerNorm bias [idx_key])
        // EXL3 (an exl3.txt pack): the routed experts' blob layout, and the indexer's q_b when it is an EXL3 matrix
        bool exl3 = false;
        strata::kernels::exl3::ExpertLayout xl;
        WSlot idx_q_b_x;
        // FITQ 2.0 (fitq.txt): routed experts' blob layout and the layer-shared input rotation sign masks
        bool fitq = false;
        strata::kernels::fitq::ExpertLayout fq_lay;
        const uint32_t* fq_gu_sign = nullptr;
        const uint32_t* fq_dn_sign = nullptr;
        const uint32_t* fq_gu_sign_h = nullptr;   // host copies for the CPU lane
        const uint32_t* fq_dn_sign_h = nullptr;
    };
    std::vector<Layer> L;
    // ---- deepseek4 activations (dsv4_fast_path.cu)
    float *ds_ckv[2] = {nullptr, nullptr}, *ds_csc[2] = {nullptr, nullptr};   // the compressors' projections
    float *ds_o = nullptr, *ds_oa = nullptr;                    // the attention output (n_head x head_dim), wo_a's
    void *ds_oq = nullptr, *ds_oaq = nullptr;                   // ... their q8_1
    int* ds_sel = nullptr;                                      // the indexer's chosen rows
    // ---- deepseek41 (dsv41_fast_path.cu)
    uint16_t *v41_comp[4] = {}, *v41_idx[4] = {};               // per KV slot: compressed rows (512) and index keys
    // per KV slot (ratio 2): the parked even token (v | g), a ring of kV41PendRing entries by the pair's index (p / 2):
    // a verify window's rejected tokens park theirs in other entries, so the pair a rewind left half done still finds
    // its first half
    static constexpr int kV41PendRing = 8;
    float* v41_pend[4] = {};
    float* v41_pre[2] = {};                                     // the hyper-connections' pre, alternating sublayers
    float *v41_score = nullptr, *v41_bscore = nullptr;          // the index scores (ctx), the block maxima (ctx / 8)
    int* v41_bsel = nullptr;                                    // the selected candidate blocks
    unsigned char* v41_keep = nullptr;                          // the candidate mask of this token (ctx / 8)
    float *v41_eng = nullptr, *v41_eng_h = nullptr;             // Engram rows (2 x 24 x 256 f32, device / pinned)
    unsigned int* v41_eng_flag = nullptr;                        // pinned: a table's rows landed for token v41_eng_seq
    unsigned int v41_eng_seq = 0;
    bool v41_eng_async = false;                                  // this token's rows come from the background reader
    float* v41_eng_kv = nullptr;                                // engram_kv's output (5 x n_embd)
    void* v41_eng_q = nullptr;                                  // the Engram rows as Q8_1 (a quantized engram_kv)
    float *v41_pblk = nullptr, *v41_pblk_h = nullptr;           // the prompt path's block of rows (256 tokens' 24 x 256)
    bool cur_img = false;                                       // the token in flight is an image row (deepseek41)
    int32_t cur_tok = 0;                                        // the token in flight (hash routing)
    // ---- qwen35moe activations (qwen35_fast_path.cu)
    float *q35_qkv = nullptr, *q35_z = nullptr, *q35_h = nullptr, *q35_ab = nullptr, *q35_gate = nullptr,
          *q35_o = nullptr, *q35_y = nullptr, *q35_qf = nullptr, *q35_k = nullptr, *q35_v = nullptr, *q35_q = nullptr,
          *q35_ao = nullptr, *q35_part = nullptr, *q35_shg = nullptr;
    void *q35_yq = nullptr, *q35_aoq = nullptr;
    // laguna: the RoPE pair frequencies (float64, full layers then window layers), the gate's logits
    double *lag_freq = nullptr, *lag_freq_swa = nullptr;
    float lag_mscale = 1.0f, lag_mscale_swa = 1.0f;
    float* lag_gl = nullptr;
    float2 *lag_cs = nullptr, *lag_cs_swa = nullptr;   // a token's RoPE (cos, sin) for the full / window layers
    int lag_first = -1, lag_first_swa = -1;            // ... written at the token's first layer of each kind
    // gemma4 (gemma4_fast_path.cu): the router's input when it differs from the experts' x (fast_moe; null: x), and
    // its scratch
    const float* moe_rx = nullptr;
    struct Gem4* gem4 = nullptr;
    // inkling (inkling_fast_path.cu): its weights, slots (KV + conv state of every layer application) and scratch
    struct Ink* ink = nullptr;
    // memt (memt_path.cu): the memory states and scratch
    struct Memt* memt = nullptr;
    // ernie (ernie_fast_path.cu): ERNIE-5.5's weights beyond deepseek4's, the MLA caches and scratch
    struct Ernie* ernie = nullptr;
    // prism (prism_path.cu): PrismML's Hadamard transform - the signs on the device, a scratch row block
    struct Prism* prism = nullptr;
    // ---- qwen4exp activations: the normed streams, the low rank, the gate, the injections ([0] attention, [1] FFN:
    // each lives until its combine, the FFN's into the next layer)
    float *q4_xn = nullptr, *q4_lo = nullptr, *q4_gate = nullptr, *q4_inj[2] = {nullptr, nullptr};
    void *q4_xnq = nullptr, *q4_loq = nullptr;
    float* q4_sc = nullptr;   // (q35::hc4_fused's stream scales)
    // (Qwen4's one-launch steps, q4x_chain_init: 0 not checked, 1 on, -1 off; the reads' matrices by the down matrix)
    struct HcC { strata::kernels::q35::HcCopy down, up, inject; int slot = 0; };
    std::map<const void*, HcC> hcc;
    int hcc_st = 0, gdn_chain_st = 0;
    // ---- sensenova_loop's decode: the second residual stream, the routers' gates ([0] the attention's, [1] the FFN's:
    // post 2, mix 4 a router)
    float* mhc_s1 = nullptr;
    float* mhc_pk[2] = {nullptr, nullptr};
    const float* q4_head[1] = {nullptr};                         // output_hc_norm
    // qwen4exp's per-layer embedding (layer 1, qwen35_fast_path.cu q4x_ple_*): the table on the SSD, the tokens by
    // position (the n-gram hash reads the two before), the gathered rows (pinned / device / q8_1), the projections,
    // the normalized rows' history (9 rows a channel, row-fastest) and the postops' scratch
    std::unique_ptr<strata::kernels::PleTable> ple;
    strata::kernels::PleConsts ple_c{};   // the hash constants (the GGUF's, else Flash-Next's)
    std::vector<int32_t> ple_toks;
    bool ple_issued = false;
    // STRATA_Q4X_PLE_SPEC: the next token's rows prefetched as soon as this token is known (the greedy guess = it);
    // a token that matches the guess issues its rows only before layer 1, after the prefetch landed (cache hits)
    int32_t ple_spec_tok = -1;
    int64_t ple_spec_p = -1;
    bool ple_deferred = false, ple_spec_live = false;
    uint32_t ple_rows[16] = {};
    // STRATA_Q4X_EARLY_BOUNDARY: the next token's boundary scan run while this token's head computes (ev_body: the
    // layers done); early_b_pos: the position whose boundary already ran (-1: none)
    cudaEvent_t ev_body = nullptr;
    int64_t early_b_pos = -1;
    void* am_scratch = nullptr;    // gf::argmax_mb's (qwen4exp's token head, STRATA_Q4X_ARGMAX_MB)
    float* ple_emb_hd = nullptr;   // ple_emb_h as the device sees it (mapped): a kernel reads it, no copy engine
    int ple_il = -1;                                             // the PLE layer (-1: none on this part)
    float *ple_emb_h = nullptr, *ple_emb = nullptr, *ple_kp = nullptr, *ple_val = nullptr, *ple_hist = nullptr;
    float *ple_key = nullptr, *ple_norm = nullptr, *ple_gated = nullptr, *ple_conv = nullptr, *ple_gate = nullptr;
    void* ple_embq = nullptr;
    uint16_t* ple_conv16 = nullptr;
    WSlot ple_key_w, ple_val_w;
    strata::kernels::PleWeights ple_w;
    // qwen4exp's QSA (sparse attention past 2,051 cells): the RoPE table, the step record (pos, n_kv, n_bid, width)
    // and the rows' positions (device; host-mapped sources), the indexer's raw key / queries, the block scores, the
    // selected cells and their gathered K / V
    float *q4_cos = nullptr, *q4_sin = nullptr, *q4_iraw = nullptr, *q4_iq = nullptr, *q4_scores = nullptr;
    int32_t *q4_step = nullptr, *q4_pos = nullptr, *q4_step_h = nullptr, *q4_pos_h = nullptr, *q4_ids = nullptr;
    uint16_t *q4_ks = nullptr, *q4_vs = nullptr;
    int64_t q4_step_at = -1;                                     // the position the step record holds
    int q4_max_blocks = 0, q4_cap = 0;
    // ... and the prompt path's: kQ4Grp rows' block scores and selections, and the chunk's PLE rows (pinned)
    static constexpr int kQ4Grp = 64;
    int q4_grp = kQ4Grp;                                         // rows a launch: 256 where the shared-read attention runs
    void* q4_pf_union = nullptr;                                 // ... its unions (qsa_group_attn.hpp)
    float* q4_pf_scores = nullptr;
    int32_t* q4_pf_ids = nullptr;
    float* q4_pf_part = nullptr;                                 // ... their attention partials (CUDA)
    int32_t* q27_st2 = nullptr;                                  // Qwen3.8-27B QSA: the records after own_block (kQ4Grp)
    bool q27 = false;                                            // ... the selection is on (q27_qsa_setup)
    float* ple_pf_h = nullptr;
    size_t ple_pf_n = 0;
    bool ple_pf_pageable = false;                                // ... not pinned (host_rows_grow, #61)
    WSlot q4_head_w[2];                                          // output_hc_down, output_hc_up
    // ---- the VRAM tier: per-layer partitions.  A slot is FREE, RESIDENT (in tab), a SPARE (handed to the
    //      device, which may fill it during a token and mark it resident itself) or DRAINING (its old expert
    //      is being demoted to the RAM tier by a D2H; it becomes free when that copy lands).
    // kLanding: a background promotion's copy is on its way into the slot (fast_boundary step 5)
    // kElastic: a main slot whose memory the elastic KV took back (glm_elastic.cu): not part of the pool until mapped again
    // kMemt: a slot whose memory MemT-1.0-Flash's memory holds (memt_path.cu's memt4_take): not part of the pool until given back
    enum : char { kFree = 0, kResident = 1, kSpare = 2, kDraining = 3, kLent = 4, kLanding = 5, kElastic = 6, kMemt = 7 };
    // A layer's slots [0, n_main) are at base, [n_main, n) at xbase: every layer's tail lies in ONE region (xpool),
    // which the prompt path borrows for its buffers while a prompt runs (those slots are kLent then) - and an
    // on-demand vision encoder while it encodes (the region is freed; xbase is null until it comes back).
    struct LayerPool {
        uint8_t* base = nullptr;
        uint8_t* xbase = nullptr;
        size_t stride = 0;
        int n = 0, n_main = 0;
        uint8_t* slot_ptr(int s) const {
            return s < n_main ? base + (size_t) s * stride : xbase + (size_t) (s - n_main) * stride;
        }
        int slot_index(unsigned long long p) const {
            const unsigned long long b0 = (unsigned long long) base, x0 = (unsigned long long) xbase;
            if (p >= b0 && p < b0 + (unsigned long long) n_main * stride) return (int) ((p - b0) / stride);
            if (xbase != nullptr && p >= x0 && p < x0 + (unsigned long long) (n - n_main) * stride)
                return n_main + (int) ((p - x0) / stride);
            return -1;
        }
        std::vector<int> key;        // slot -> expert, -1 none
        std::vector<char> st;
        std::vector<uint64_t> tick;  // recency (LFU tie-break)
        int spare[gf::kSpares] = {-1, -1, -1};   // the device's spare table, mirrored (slot or -1)
        uint64_t evictions = 0;
    };
    std::vector<LayerPool> lp;   // indexed by absolute layer
    // SHARED LAYERS (glm_shared_layers.cu; empty: none): layers whose experts are the same bytes - Agnes-3.1-Pro runs one
    // block of four layers three times, its GGUF holds it three times - keep ONE copy in both tiers.  tier_of(il) is the
    // first of them: every key (il * n_expert + e), pool and RAM class below is that layer's, the routes name it too, and
    // the other layers have no pool and no RAM class of their own (has_tier false)
    std::vector<int> tl;
    int tier_of(int il) const { return tl.empty() ? il : tl[(size_t) il]; }
    bool has_tier(int il) const { return L[(size_t) il].moe && tier_of(il) == il; }
    // how many layers read layer il's copy, and whether il is the last of them in a token (or a prompt's chunk)
    int tier_visits(int il) const {
        if (tl.empty()) return 1;
        int n = 0;
        for (const int t : tl) n += t == il;
        return n;
    }
    bool tier_last(int il) const {
        if (!tl.empty())
            for (size_t k = (size_t) il + 1; k < tl.size(); ++k)
                if (tl[k] == tl[(size_t) il]) return false;
        return true;
    }
    std::vector<int> slot_of;    // il * n_expert + e -> slot in lp[il], -1 absent
    std::vector<uint32_t> cnt;   // il * n_expert + e -> LFU count (aged), over both tiers
    // the background moves' DECAYED counts (STRATA_GLM_BG_DECAY): a route adds bg_inc, which grows by 1 / decay at
    // each boundary (so every count decays by `decay` a boundary without touching them); rescaled when it gets large
    std::vector<float> bgc;
    std::atomic<float> bg_inc{1.0f};
    // ... and the long memory: routes per key across sessions (expert_usage.txt), halved when one passes 2^30 -
    // the warm-up fills the tiers in its order (this user's experts first)
    std::vector<uint32_t> usage;
    uint64_t cnt_events = 0;
    uint8_t* pool = nullptr;
    // the main slots' further allocations, where one did not allocate (each holds whole layers: lp[il].base)
    std::vector<uint8_t*> pool_more;
    size_t pool_bytes = 0;
    int64_t pool_slots = 0;
    // the lendable tail (every layer's slots [n_main, n)) is its own allocation: an on-demand vision encoder can
    // have that memory while it runs (vision_lend frees it, vision_reclaim allocates it again)
    uint8_t* xpool = nullptr;
    size_t xpool_bytes = 0;
    // ---- the RAM tier: pinned host slots per blob size class, holding experts that are NOT in VRAM
    //      (exclusive tiers).  rtab (on the device) points at HOLDING slots only.
    // kRPin: still the expert's live copy, being promoted (never a victim until the copy landed)
    enum : char { kRFree = 0, kRHold = 1, kRRelease = 2, kRDemote = 3, kRNew = 4, kRLoad = 5, kRPin = 6 };
    struct RamClass {
        size_t stride = 0;
        uint8_t* base = nullptr;
        int n = 0;
        bool registered = false;   // numa_pinned's (mmap + cudaHostRegister), not cudaHostAlloc's
        std::vector<int> key;   // slot -> il * n_expert + e, -1 none
        std::vector<uint64_t> tick;   // the route clock when a route last used it (or it arrived): eviction's recency
        std::vector<char> st;   // kRFree / kRHold / kRRelease (promoted: free at the boundary) /
                                // kRDemote (a D2H landing) / kRNew (a disk read this token: rtab at the boundary) /
                                // kRLoad (a LOOKAHEAD read, maybe still in flight: rload says; rtab once it landed)
    };
    std::vector<RamClass> rc;
    std::vector<int> layer_rc;   // layer -> RAM class
    std::vector<int> ram_of;     // key -> slot in its class, -1
    // THE SHADOWS (STRATA_GLM_LEND_SHADOW; nemochonk's default, off elsewhere): a FREE RAM slot that still holds an
    // expert's bytes - the slot a promotion released, or one the warm-up also wrote for an expert of the pool's
    // lendable tail.  The tiers stay exclusive: the slot is kRFree for every rule (any of them may take it), rtab and
    // ram_of do not name it; only its key says whose bytes lie there, as -(key + 2), and shadow_of[key] names the
    // slot.  Whoever takes a free slot writes its own key (>= 0) there, and whoever frees one writes -1, so a mark
    // that is still there means nobody wrote the slot since.  The prompt path's lending (lend_slots' park) then puts
    // an expert that leaves VRAM into the RAM tier by a table edit, not a D2H copy (the weights never change).
    bool shadow_on = false;
    bool ram_full = false;       // STRATA_GLM_RAM_FULL: the tier has a slot for every expert, VRAM's residents' as shadows
    std::vector<int> shadow_of;  // key -> the free RAM slot holding its bytes, -1 (checked against the slot's mark)
    uint64_t shadow_used = 0, shadow_copied = 0, shadow_bad = 0;
    static int shadow_mark(int key) { return -(key + 2); }
    bool shadow_ok(const RamClass& R, int key) const {
        if (!shadow_on) return false;
        const int rs = shadow_of[(size_t) key];
        return rs >= 0 && rs < R.n && R.st[(size_t) rs] == kRFree && R.key[(size_t) rs] == shadow_mark(key);
    }
    // a free slot whose mark still counts (not a second copy, or one of an expert the tier holds in another slot)
    bool shadow_live(const RamClass& R, int rs) const {
        const int k = -R.key[(size_t) rs] - 2;
        return k >= 0 && ram_of[(size_t) k] < 0 && shadow_of[(size_t) k] == rs;
    }
    // a slot that goes free with `key`'s whole bytes in it (the caller frees it: st = kRFree)
    void shadow_keep(RamClass& R, int rs, int key) {
        if (!shadow_on || key < 0) return;
        R.key[(size_t) rs] = shadow_mark(key);
        shadow_of[(size_t) key] = rs;
    }
    // STRATA_GLM_TIER_DIAG=1 (debug): how each expert last left the tiers (0 never held, 1 dropped from VRAM, 2 evicted
    // from RAM, 3 dropped by the prompt path's lending), and the disk reads by that cause
    std::vector<uint8_t> left;
    uint64_t diag_disk[4] = {0, 0, 0, 0}, diag_drop = 0, diag_ram_evict = 0, diag_lend = 0, diag_lend_park = 0, diag_b = 0;
    uint64_t diag_resident_skip = 0;   // RAM-resident mode: spare refills skipped (no free RAM slot, no drop)
    uint64_t diag_dup = 0, diag_adopt = 0;   // the boundary's clean-up: duplicate RAM copies freed, lost ones adopted
    uint64_t diag_stale_drain = 0;   // demotion copies that landed after a newer demotion of their expert (freed)
    uint64_t drain_served = 0;       // route misses on an expert demoted at the last boundary, fetched from its draining VRAM slot (service thread)
    size_t ram_bytes = 0;
    // ---- demotions VRAM -> RAM (copy stream, D2H) of the victims that make room for spares
    struct Drain {
        int il, vslot, key, rclass, rslot;
        cudaEvent_t ev;
    };
    std::vector<Drain> draining;
    // ---- background moves between the tiers (fast_boundary step 5): a promotion (up, RAM -> VRAM) or a demotion
    //      (VRAM -> RAM), both on the copy stream; the expert stays live where it was until its copy landed
    struct BgMove {
        int il, vslot, key, rclass, rslot;
        bool up;
        cudaEvent_t ev;
        bool queued = false;   // a paced promotion whose last piece is not issued yet (its event not recorded)
    };
    std::vector<BgMove> bg;
    bool bg_hold = false;   // lend_tail: no new moves while the pool's tail is lent
    // STRATA_GLM_EXPERT_HELPER_RESYNC (#24): promotions still owed after a helper decode (fast_boundary's step 3b), and
    // how many were made in all
    int resync_left = 0;
    // this resync round's promotions left: a round stops after a few (#24: a whole round - kSpares a layer, ~120 - took
    // ~42 ms over PCIe, and the next request could only stop the resync between rounds)
    int resync_round_left = 0;
    int resync_layer = 0, resync_at = 0;   // the layer the next round starts at, and this one's (relative to l0_)
    // expert_helper_resync's "a next request is waiting" check, asked before every promotion, each copy landed first
    // (#24: a round of 16 queued copies still kept the next request ~7 ms; one copy is ~0.4 ms), and whether it said yes
    const std::function<bool()>* resync_pending = nullptr;
    bool resync_cut = false;
    size_t nv_guard = 0;   // NVFP4 models: the zeroed bytes after each expert allocation (kNvGuard; 0 otherwise)
    bool resync_due = false;   // a helper decode ended: expert_helper_resync has work
    uint64_t resync_n = 0;
    // ---- paced promotions (STRATA_GLM_BG_PACE_KB, default 1024; 0: the boundary issues each whole copy).  The
    //      copies a boundary issued at once (the refill after a prompt: 24 x 7 MB, ~22 ms of a Gen4 x4 link) held
    //      up the next token's first zero-copy reads (the table edits, the embedding row) until all of them had
    //      landed: the GPU idled ~20 ms a token.  Instead each MoE layer, once its CPU-lane answer is in, lets up to
    //      bg_pace bytes go: they cross while the next layer's mixer runs, which reads no host memory
    struct BgPiece {
        uint8_t* dst;
        const uint8_t* src;
        size_t n, done;
        cudaEvent_t ev;   // the move's: recorded after its last piece
        cudaMemcpyKind kind;   // a promotion (H2D) or a swap's demotion (D2H: posted writes, which the GPU's zero-copy
                               // read requests may not pass - they held the token's reads up the same way)
        cudaStream_t own = nullptr;   // the stream its first bytes went on: the rest follow there (its event then
                                      // follows every piece; STRATA_GLM_BG_LANE drains on two streams)
    };
    std::vector<BgPiece> bg_q;   // in issue order
    size_t bg_q_at = 0;          // the first piece not fully issued
    size_t bg_pace = 0;
    cudaEvent_t ev_bgq = nullptr;
    // STRATA_GLM_BG_IDLE (off by default): the link's idle time inside a MoE layer is used too.  The drain after the
    // CPU-lane answer (bg_pace, above) runs beside the next layer's attention; an RTX 5090 + Gen4 x4 nsys trace of V4
    // 0731 (4K + 256) showed that window ~160 us long and the link 96% idle from the route to the answer (~215 us),
    // where the CPU lane computes from RAM.  bg_moe more bytes go right after the route (its request and fence done),
    // of the kinds in bg_moe_mask (1 H2D, 2 D2H); bg_attn_mask the kinds of the drain after the answer
    size_t bg_moe = 0;
    int bg_moe_mask = 3, bg_attn_mask = 3;
    // STRATA_GLM_BG_LANE (off by default): the service thread itself lets queued copies go (on copy2, at once) when a
    // route hands the CPU lane ne experts: bg_lane_per x ne - bg_lane_off bytes (at most bg_lane_max) of the kinds in
    // bg_lane_mask - about what crosses the link while the CPU computes them, so the copy ends before the answer
    size_t bg_lane_per = 0, bg_lane_off = 0, bg_lane_max = 0;
    int bg_lane_mask = 1;
    cudaStream_t copy2 = nullptr;
    std::mutex bg_mu;   // bg_q and the moves' queued flags: the main thread's drains vs the service thread's
    // up to `budget` bytes of the queued copies (of the kinds in `mask`: 1 promotions H2D, 2 demotions D2H) onto the
    // copy stream, in issue order, after the work queued on `s` so far (s null: at once)
    void bg_drain(cudaStream_t s, size_t budget, int mask = 3, cudaStream_t on = nullptr) {
        std::lock_guard<std::mutex> lk(bg_mu);
        if (bg_q_at == bg_q.size()) return;
        cudaStream_t copy = on != nullptr ? on : this->copy;
        bool waited = false;
        for (size_t i = bg_q_at; i < bg_q.size() && budget > 0; ++i) {
            BgPiece& p = bg_q[i];
            if (p.done == p.n || !(mask & (p.kind == cudaMemcpyHostToDevice ? 1 : 2)) ||
                (p.own != nullptr && p.own != copy))
                continue;
            p.own = copy;
            if (!waited && s != nullptr) {
                cudaEventRecord(ev_bgq, s);
                cudaStreamWaitEvent(copy, ev_bgq, 0);
            }
            waited = true;
            const size_t n = p.n - p.done < budget ? p.n - p.done : budget;
            cudaMemcpyAsync(p.dst + p.done, p.src + p.done, n, p.kind, copy);
            p.done += n;
            budget -= n;
            if (p.done < p.n) break;
            cudaEventRecord(p.ev, copy);
            for (auto& m : bg)
                if (m.ev == p.ev) m.queued = false;
        }
        while (bg_q_at < bg_q.size() && bg_q[bg_q_at].done == bg_q[bg_q_at].n) ++bg_q_at;
        if (bg_q_at == bg_q.size()) {
            bg_q.clear();
            bg_q_at = 0;
        }
    }
    volatile int* route_error_h = nullptr;   // in the mapped ring allocation, visible after compute completion
    uint64_t bg_up = 0, bg_down = 0;
    std::vector<cudaEvent_t> ev_free;
    int* upd_key_h[2] = {nullptr, nullptr};            // two sets: a flush records an event on its set and the next
    unsigned long long* upd_val_h[2] = {nullptr, nullptr};   // boundary waits on it before refilling that set (no
    int* upd_key_d[2] = {nullptr, nullptr};            // stream sync after the update kernel)
    unsigned long long* upd_val_d[2] = {nullptr, nullptr};
    cudaEvent_t upd_ev[2] = {nullptr, nullptr};
    int upd_buf = 0;
    static constexpr int kMaxUpd = 8192;
    // a batch holds each table key ONCE (its last value): the update kernel writes the batch in parallel, so a key
    // edited twice in one boundary (made live, then freed as the coldest) had no defined winner
    std::vector<int> upd_at;          // table key -> its index in the current batch, valid when upd_gen[key] == upd_g
    std::vector<uint32_t> upd_gen;
    uint32_t upd_g = 0;
    int n_keys = 0;
    uint8_t* scratch = nullptr;
    std::vector<uint8_t*> stage;   // pinned: disk reads when no RAM slot is free
    std::mutex mu;   // the service thread vs the between-token boundary
    std::unique_ptr<glmfast::Workers> workers;   // parallel disk reads
    // STRATA_GLM_DISK_PAR (off by default): the decode's miss reads get a pool of their own, sized so every chunk of
    // an expert (3 parts x read_chunks) is read at once, instead of 9 threads taking 24 chunks in ~3 rounds.  Only
    // the I/O schedule changes (the same bytes land in the same slots); null = the shared pool above
    std::unique_ptr<glmfast::Workers> disk_pool;
    int disk_par = 0;                            // the miss reads' threads with the switch on (the caller included)
    int shared_readers = 0;                      // ... and the shared pool's (off)
    // ---- the CPU LANE (STRATA_GLM_CPU_LANE=<threads>, 0 off): a route's RAM-tier experts split between the device's
    //      PCIe pulls and this pool, which computes its share from the pinned blobs meanwhile; the device adds the
    //      weighted sum (cpu_ans_h) before its down combine.  cpu_plan: how many of f RAM-tier experts go to the host.
    //      A split of 3+ GPUs shares one pool across its parts (fast_cpu_lane_setup).
    std::unique_ptr<GlmExpertHelper> expert_helper;
    // the expert helper's decode TRIAL (#77, STRATA_GLM_EXPERT_HELPER_TRIAL): window ht_i of kHtWindows + 1 (0: a
    // warm-up; -1: none running) of ht_win decode steps, the helper on or off by helper_trial_on; the windows' median
    // step times summed by side.  ht_declined: the trial declined it - the helper stops at once, its pool is freed at the
    // request's end (expert_helper_decode_end, after the routes drain)
    static constexpr int kHtWindows = 8;
    int ht_win = 16, ht_i = -1, ht_n = 0;
    std::vector<float> ht_dt;
    double ht_sum[2] = {0.0, 0.0};
    int ht_cnt[2] = {0, 0};
    std::chrono::steady_clock::time_point ht_last{};
    bool ht_decoding = false, ht_declined = false;
    std::shared_ptr<glmfast::Workers> cpu_pool;
    // the CPU lane's decode width and the pool's whole size (> 0: the spare-core rule left lane_wide - lane_narrow
    // cores to the service, main and disk threads in a decode; a prompt's CPU share takes them all - LaneWide)
    int lane_narrow = 0, lane_wide = 0;
    int cpu_node = -1;                         // the NUMA node the pool is pinned to (-1: unpinned) ...
    std::vector<int> cpu_pin;                  // ... and its CPUs (the service thread runs there too)
    double cpu_c_ms = 0.0, cpu_p_ms = 0.0;   // the lane's calibration: an expert on the CPU, one over PCIe
    double cpu_pd_ms = 0.0, cpu_over_ms = 0.0;   // ... the split's: the decode's PCIe path, a lane call's overhead
    double cpu_ps_ms = 0.0;                  // ... one in a stream of copies (the prompt's staging)
    unsigned long long cpu_plan = 0;
    bool nc_all_cpu = false;            // nemochonk: every RAM-tier expert on the CPU, the pool refilled at the boundaries
    unsigned long long cpu_plan_start = 0;   // ... the plan the engine started with (set_pcie_share(-1) restores it)
    // STRATA_GLM_PCIE_SHARE_LATE (issue #14): a request starts on cpu_plan_start - its PCIe copies refill the GPU's
    // pool after the prompt - and moves to cpu_plan_late after late_after boundaries (0: off)
    unsigned long long cpu_plan_late = 0;
    int late_after = 0, late_n = 0;
    bool late_done = true;
    // ... or, with ":settle", once per session instead of per request: the VRAM hit rate is measured over windows of
    // settle_win boundaries; the late plan starts when a window gains less than settle_eps on the one before (the
    // pool has settled) and the start plan comes back when one falls settle_drop below that level (a new topic)
    bool settle = false, settle_late = false;
    // THE LEAN armed (fast_cpu_lane_setup): the split plan is a step on the way to every RAM-tier expert on the CPU -
    // the background moves run as under that plan (fast_boundary's bg_on)
    bool lean_armed = false;
    // THE DECODE RE-PLAN (STRATA_GLM_PLAN_ADAPT, issue #66): the split re-derived from the decode's own timings - the
    // lane's routes fitted as a call's overhead + c an expert (ad_*: routes, sum k, sum k^2, sum ns, sum k * ns) and
    // the link re-timed on adapt_blob every adapt_win boundaries; a new plan is taken when two windows in a row agree
    bool adapt = false;
    int adapt_verbose = 0;
    const uint8_t* adapt_blob = nullptr;   // a RAM-tier blob of the calibration layer (host-mapped, persistent)
    size_t adapt_bytes = 0;
    int adapt_win = 128, adapt_n = 0, adapt_agree = 0;
    unsigned long long adapt_cand = 0;
    uint64_t adapt_moves = 0, adapt_s[5] = {0, 0, 0, 0, 0};
    double adapt_lean = 0.0;
    std::atomic<uint64_t> ad_n{0}, ad_k{0}, ad_kk{0}, ad_t{0}, ad_kt{0};
    // THE TRIAL (STRATA_GLM_PLAN_ADAPT_TRIAL, issue #66): a re-plan's split is kept only when the decode is faster
    // on it - the token time (median between boundaries a window) under the new and the old split in the order
    // N O O N N O O N (a drift in the token time hits both alike); else the old split comes back and the new one is
    // not taken again for adapt_reject_win windows.  One card of a split at a time (glm_fast_path.cu's trial owner)
    bool adapt_test = false;
    int adapt_trial = 8, trial_i = -1, adapt_reject_win = 64, reject_left = 0;
    unsigned long long trial_new = 0, trial_old = 0, adapt_rejected = 0;
    double trial_sum[2] = {0.0, 0.0};
    int trial_cnt[2] = {0, 0};
    std::vector<float> ad_dt;   // the window's times between boundaries (ms)
    std::chrono::steady_clock::time_point ad_last{};
    int settle_win = 128, settle_n = 0;
    double settle_eps = 0.01, settle_drop = 0.05, settle_prev = -1.0, settle_level = 0.0;
    uint64_t settle_h0 = 0, settle_t0 = 0, settle_moves = 0;
    gf::CpuAnswer* cpu_ans_h = nullptr;                      // host-mapped
    unsigned int* cpu_seq_d = nullptr;
    // the EXACT COMBINE (STRATA_GLM_LANE_XC, gf::MoeDev::xpart): the token path's fixed-point sum (device memory)
    bool xc = false;
    float* xpart_d = nullptr;
    unsigned int* dcnt_d = nullptr;                          // the device's route counts (the coldest go to the host)
    std::vector<strata::kernels::cpu::NativeFmt> cpu_fmt;   // per layer; n_ff == 0: the lane skips that layer
    std::vector<uint8_t> cpu_exact;                          // per layer: the lane in the device's arithmetic (lane_q81)
    std::vector<uint8_t> cpu_act, cpu_hq;                    // x's activation quant; 8 h quants
    // an h quant's bytes in cpu_hq / cpu_hq_m (fast_cpu_lane_setup: kNativeHBytes, or the widest lane layer's own when
    // that is larger - nemochonk's n_ff 4096: 4352 B as Q8_0, 4672 as Q8_K, 5376 as lane_q81's)
    size_t cpu_hb = strata::kernels::cpu::kNativeHBytes;
    std::vector<float> cpu_ff, cpu_dn;                       // 8 x n_ff; 8 x n_embd
    // fast_cpu_experts_multi's: a window's columns' activations, and its (expert, column) pairs' h, h quants and downs
    std::vector<uint8_t> cpu_act_m, cpu_hq_m;
    std::vector<float> cpu_ff_m, cpu_dn_m;
    std::atomic<uint64_t> cpu_multi_calls{0}, cpu_multi_cols{0}, cpu_multi_uses{0}, cpu_multi_experts{0};
    std::vector<float> cpu_x3;                               // EXL3: per expert gate / up inputs, h, down input, out
    std::atomic<uint64_t> cpu_experts{0}, cpu_routes{0}, cpu_us{0};
    std::atomic<uint64_t> dlane_experts{0}, dlane_us{0};   // the disk lane's experts and its time
    uint64_t dlane_evict = 0;                              // ... and its evictions at the miss (service thread)
    // ---- the iGPU LANE (STRATA_GLM_IGPU=1, src/igpu/igpu_lane.cpp): the lane's calls computed by an APU's integrated
    //      GPU from the registered RAM tier instead of the pool's threads; a call it cannot take stays on the CPU
    void* igpu_lib = nullptr;
    abyss_igpu_experts_fn igpu_experts = nullptr;
    abyss_igpu_experts_q_fn igpu_experts_q = nullptr;   // (optional) x's q8_1 from the request instead of x
    abyss_igpu_experts_start_fn igpu_start = nullptr;   // (optional) the lane call in two halves: a route's lane
    abyss_igpu_experts_finish_fn igpu_finish = nullptr; // experts started before its disk reads
    abyss_igpu_experts_x3_fn igpu_x3 = nullptr;   // an EXL3 layer's (abyss_igpu_experts_x3; absent: the CPU takes them)
    abyss_igpu_x3_start_fn igpu_x3s = nullptr;     // ... in two halves, the CPU threads computing a share between them
    abyss_igpu_x3_finish_fn igpu_x3f = nullptr;
    float x3_frac = 0.0f;                          // the CPU's share of an EXL3 route's lane experts (0: one of the two)
    std::vector<float> x3_gout;                    // the iGPU's share's sum
    abyss_igpu_poke_fn igpu_poke = nullptr;   // the service thread's keep-alive while a decode runs
    // the prompt path's host experts on the iGPU (abyss_igpu_rows; STRATA_GLM_PREFILL_IGPU=0: the CPU threads)
    abyss_igpu_rows_fn igpu_rows = nullptr;
    abyss_igpu_register_fn igpu_reg = nullptr;
    abyss_igpu_unregister_fn igpu_unreg = nullptr;
    std::atomic<uint64_t> igpu_calls{0}, igpu_falls{0}, igpu_early{0};   // (early: started before disk reads)
    abyss_igpu_experts_cols_fn igpu_cols = nullptr;   // (optional) a verify window's columns in one lane call (STRATA_GLM_IGPU_COLS)
    std::atomic<uint64_t> igpu_cols_calls{0}, igpu_cols_cols{0}, igpu_cols_falls{0};
    std::thread svc;
    std::atomic<bool> quit{false};
    uint64_t clock = 0;
    uint64_t expected = 0;               // requests this half's device has issued (one per MoE layer per token)
    std::atomic<uint64_t> processed{0};  // ... and the service thread has consumed
    // stats (written by the service thread, read by anyone)
    std::atomic<uint64_t> hits{0}, misses{0}, miss_layers{0}, ram_hits{0}, disk_reads{0}, promotions{0};
    std::atomic<uint64_t> scratch_uses{0}, demotions{0}, drops{0};
    std::atomic<uint64_t> miss_us{0}, disk_us{0};
    // the decode's disk waits (STRATA_GLM_TIMING=1 prints them): bytes read, and the wait times of the waits that read
    // exactly one expert in 50 us buckets (the last one is everything from 12.75 ms up)
    static constexpr int kDiskHist = 256;
    static constexpr int kDiskHistUs = 50;
    std::atomic<uint64_t> disk_bytes{0}, disk_one_waits{0}, disk_one_us{0};
    std::array<std::atomic<uint32_t>, kDiskHist> disk_one_hist{};
    uint64_t tokens = 0;
    double ms = 0;
    // ---- STRATA_GLM_GAP_PROF=1: where the time between two tokens goes.  Host laps (ms, summed): from a token's
    //      readiness to the next call (sampling, the drafter, emitting), the boundary's stream sync / service-thread
    //      wait / table scan, the embedding row, the spin on the token; the GPU's own idle gap by timing events (the
    //      previous token's last launch -> this token's first); the sampler's round trips.  gap_report() prints them.
    bool gap_on = false, gap_live = false;
    cudaEvent_t ev_gs = nullptr, ev_ge[2] = {nullptr, nullptr}, ev_g0 = nullptr;
    int gap_par = 0;
    std::chrono::steady_clock::time_point t_ready{};
    double gap_ph[7] = {};
    double gap_host = 0, gap_bsync = 0, gap_bwait = 0, gap_bscan = 0, gap_emb = 0, gap_spin = 0, gap_gpu = 0,
           gap_sample = 0, gap_busy = 0, gap_notice = 0;
    bool token_spin = false;   // STRATA_GLM_TOKEN_SPIN=1: the wait for the token polls without yielding (an experiment)
    uint64_t gap_n = 0, gap_gpu_n = 0, gap_sample_n = 0;
    bool timing = false;
    bool ram_resident = false;   // STRATA_GLM_RAM_RESIDENT=1 / --glm-ram-resident: the RAM tier holds EVERY expert
                                 // VRAM does not, nothing ever drops to disk; the start fails if the tier is small
    int ram_slack = 0;           // extra RAM-tier slots per MoE layer (STRATA_GLM_RAM_SLACK; default 16 resident)
    // ---- STRATA_GLM_PROF=1: a cudaEvent after every launch, the gaps summed per kernel name (debug only)
    bool prof_on = false;
    // ---- the refusal-direction edit (src/core/glm_abl.cu; STRATA_GLM_ABL / --uncensor): Q [n_embd][abl_r] on the
    // device, the strengths [layer][2] on the host - ABL1 (an abliteration's edit): [attention, shared expert]; ABL2
    // (abl_full, --abl-build's): [attention, the whole FFN] and abl_emb on the embedding (every residual write)
    float* abl_q = nullptr;
    size_t abl_qcap = 0;        // abl_q's floats
    size_t abl_qstride = 0;     // ABL4 (a direction a layer): the floats from one slot's Q to the next (slot 0 the
                                // embedding's, slot l + 1 layer l's writes); 0: one Q for every write
    int abl_r = 0;
    std::vector<float> abl_s;
    bool abl_full = false;
    float abl_emb = 0.0f;
    int* abl_on = nullptr;      // device int: the per-request switch (1 on), read by the kernel
    float* abl_cap = nullptr;   // --abl-build: [n_layers + 1][n_embd], the residual entering each layer
    bool abl_cap_on = false;
    // qwen35moe's NextN drafter: the pending position's normed hidden, the row kernels' scratch (<= kVerifyMax rows),
    // the chain's tokens and confidences
    float *q35_pend_h = nullptr, *q35_mt_emb = nullptr, *q35_mt_hid = nullptr, *q35_mt_x = nullptr, *q35_mt_k = nullptr,
          *q35_mt_v = nullptr, *q35_mt_conf = nullptr;
    void *q35_mt_cat = nullptr, *q35_mt_xq = nullptr;
    int* q35_mt_tok = nullptr;
    float *q35_mt_conf_h = nullptr, *q35_mt_conf_d = nullptr;   // ... a step's confidence, host-mapped (the chain stops early)
    bool kda_graph_on = false;   // experimental, single-device ordinary decode only
    // the CPU lane's answer of the last MoE, left to the next layer's attention-side hc3 read (fast_moe, HIP:
    // STRATA_GLM_HC_CPU) - with the paced promotion copies, which go out after that read as they did after the wait
    bool hc_cpu_on = false, bg_after_hc = false;
    const unsigned int* hc_cpu_seq = nullptr;
    const void* hc_cpu_ans = nullptr;
    glmfast::LayerGraphs kda_graphs;
    // nemochonk's fork (STRATA_NC_FORK): a layer's routed experts run on nc_side beside the mixer and the shared expert
    cudaStream_t nc_side = nullptr;
    cudaEvent_t nc_ev_fork = nullptr, nc_ev_join = nullptr;
    struct NcGraph {   // nemochonk's runs of GDP layers (STRATA_NC_GRAPH): the graph, the update it leaves for the next read
        CapturedGraph g;
        unsigned long long plan = 0;
        uint64_t requests = 0;
        const float *M = nullptr, *w = nullptr, *u = nullptr;
        bool made = false, bad = false;
    };
    std::map<int, NcGraph> nc_graphs;   // by the run's first layer
#if defined(STRATA_USE_HIP)
    // qwen4exp's token path as graphs (STRATA_HIP_GRAPH, fast_q4x_layers): a run of layers without a position argument
    // (the delta-net layers between two attention layers) one graph, keyed by its first layer; the key's signature (the
    // routes' by-value plans, state_) changing captures it again
    std::vector<cudaGraphExec_t> hg_exec;
    std::vector<uint64_t> hg_sig;
    std::vector<int> hg_end;
    std::vector<uint8_t> hg_n;
    unsigned long long hg_caps = 0, hg_reps = 0, hg_recap = 0, hg_fail = 0;
#endif
    std::vector<cudaEvent_t> pev;
    std::vector<const char*> pname;
    size_t pn = 0;
    std::map<std::string, double> pacc;
    std::map<std::string, uint64_t> pcnt;   // (the calls a name, for ms a call)
    uint64_t ptokens = 0;
    void mark(const char* nm) {
        if (pn >= pev.size()) {
            cudaEvent_t e = nullptr;
            cudaEventCreate(&e);
            pev.push_back(e);
            pname.push_back(nm);
        }
        cudaEventRecord(pev[pn], cs);
        pname[pn] = nm;
        ++pn;
    }
    uint64_t pseen = 0, pskip = 0;   // STRATA_GLM_PROF=<n>: the first n tokens (the cold tiers) are not counted
    void collect() {
        if (pseen++ < pskip) {
            pn = 0;
            return;
        }
        for (size_t i = 1; i < pn; ++i) {
            float ms = 0.0f;
            if (cudaEventElapsedTime(&ms, pev[i - 1], pev[i]) == cudaSuccess) {
                pacc[pname[i]] += ms;
                ++pcnt[pname[i]];
            }
        }
        if (pn > 0) ++ptokens;
        pn = 0;
    }
    size_t tab_key(int key) const { return (size_t) key; }
    size_t rtab_key(int key) const { return (size_t) n_keys + (size_t) key; }
    size_t spare_key(int il, int j) const { return 2 * (size_t) n_keys + (size_t) il * gf::kSpares + (size_t) j; }
    cudaEvent_t get_event() {
        if (!ev_free.empty()) {
            cudaEvent_t e = ev_free.back();
            ev_free.pop_back();
            return e;
        }
        cudaEvent_t e = nullptr;
        cudaEventCreateWithFlags(&e, cudaEventDisableTiming);
        return e;
    }
    double slot_cover = -1.0;   // the expert pool's VRAM slots / the MoE layers' experts (fast_boundary step 5's swap bar)
    bool route_ok(std::string& err) const {
        if (gdn_chain_st > 0) {   // (q35::gdn_chain: blocks of one launch wait for each other, with a bound)
            if (const unsigned long long w = strata::kernels::q35::gdn_chain_abort(); w != 0) {
                char b[128];
                std::snprintf(b, sizeof b, "qwen4exp: a delta-net block's wait timed out (code %llx); STRATA_Q4X_GDN_CHAIN=0 runs it without", w);
                err = b;
                return false;
            }
        }
        const int e = route_error_h ? *route_error_h : 0;
        if (e == 0) return true;
        const char* kind = (e % 4 == 1) ? "decode" : (e % 4 == 2) ? "predicted" : "lookahead";
        err = "glm router: layer " + std::to_string(e / 4) + " " + kind + " invalid expert ID or non-finite score";
        return false;
    }
};


/// STRATA_GLM_EXPERT_HELPER_PROMOTE (#24, glm_fast_path.cu): 0 = a helper-owned expert is never promoted into VRAM
unsigned int expert_helper_promote();
int expert_helper_resync_budget();

}  // namespace strata::core
