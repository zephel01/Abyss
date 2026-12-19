// mtl.h - the Metal device, queue, kernels (abyss.metallib), no-copy wraps of mapped files, the residency set.
#pragma once
#import <Metal/Metal.h>

#include <atomic>
#include <condition_variable>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <vector>

namespace abyss {

class Mtl {
public:
    bool init(std::string &err);
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> lib = nil;
    id<MTLSharedEvent> event = nil;
    // 5a: the decode's buffers' order on the GPU (a buffer waits for the one before it; Engine::iev_wait): a plain
    // MTLEvent, the GPU's own; event (shared) is still signalled with the same values for the host.  ABYSS_CBEV=shared:
    // event for both (before 5a)
    id<MTLEvent> ievent = nil;
    std::string lib_path;   // the metallib init() loaded

    id<MTLComputePipelineState> pso(const std::string &name);   // created on first use, then cached
    // 0.2.7 (#75): build these pipelines in the background (newComputePipelineStateWithFunction:completionHandler:),
    // so that a first use - the NC-column kernels' check in the first request - finds them made; pso() of one still
    // being built waits for it.  Names not in the metallib are left out; returns how many were started
    int warm(const std::vector<std::string> &names);
    bool has_function(const std::string &name) const;
    // the time pso() spent making or waiting for pipelines on the caller's thread, and how many it made (not the
    // background's); warm_*: the background's count, how many are done, and the wall time from warm() to the last
    double pso_ms = 0;
    int pso_n = 0;
    int warm_n = 0;
    std::atomic<int> warm_done{0};
    double warm_ms() const;
    // one line for stderr next to the nc-check's: "pipelines: N made on use (X ms waited), background M of K in Y ms"
    std::string pso_line() const;
    // the same, and stops when the pipeline cannot take a threadgroup of `threads` (its maxTotalThreadsPerThreadgroup
    // depends on the kernel's registers and the GPU: on M1/M2 a 1024-thread kernel can get less, and a dispatch past it
    // does not fail loudly)
    id<MTLComputePipelineState> pso(const std::string &name, uint64_t threads);

    // a no-copy MTLBuffer over [ptr, ptr + len): ptr page-aligned, len a multiple of the page. what: one line for
    // ABYSS_MEM (a weight range: "<file> [lo, hi)"); overlap: the bytes at its start that the previous wrap of the same
    // file also covers (tracked_bytes and ABYSS_MEM count them once)
    id<MTLBuffer> wrap(void *ptr, uint64_t len, std::string &err, const std::string &what = "", uint64_t overlap = 0);
    // the largest buffer a wrap may be: the device's maxBufferLength, or ABYSS_TEST_MAXBUF_MB when it is smaller (to try
    // the weights' split on a large Mac)
    uint64_t max_buf() const;
    // an engine-owned buffer (shared storage: the CPU reads tokens / logits / debug values directly)
    id<MTLBuffer> alloc(uint64_t len, const char *label);
    // 0.2.7 --mem-check: wrap and alloc only count the bytes (tracked_bytes, bytes_by_label as for the real buffers)
    // and return one small placeholder buffer: no weight page is touched (no no-copy buffer over the mapping) and
    // no GPU memory is taken.  Set before Model::load; the engine's writes into its buffers' contents check it
    bool dry = false;
    // a second queue (the residency set's too), for work that must not wait behind the decode's chain: the NC-column
    // kernels' check (Engine::nc_pass), whose buffers are its own
    id<MTLCommandQueue> side_queue();

    // every buffer above goes into one residency set; commit() makes it resident (the weights' page-in)
    void track(id<MTLBuffer> b) { tracked_.push_back(b); }
    bool make_resident(std::string &err);
    uint64_t tracked_bytes() const;
    void print_buffers() const;   // ABYSS_MEM=1: the bytes by label (the weights' no-copy buffers unlabelled)

    // one line for bug reports: chip, memory, macOS, recommendedMaxWorkingSetSize, iogpu.wired_limit_mb (dev may be nil)
    static std::string system_line(id<MTLDevice> dev);
    // sysctl iogpu.wired_limit_mb (0 the macOS default, -1 unreadable) and kern.osproductversion
    static long long wired_limit_mb();
    static std::string macos_version();
    // ABYSS_LOG's log system / memory: the GPU's cores (IOKit AGXAccelerator gpu-core-count; -1 unknown), the highest
    // MTLGPUFamilyApple<N> the device supports (0 none), the tracked bytes by label (the no-copy weights "")
    static int gpu_cores();
    int apple_family() const;
    std::map<std::string, uint64_t> bytes_by_label() const;

private:
    std::map<std::string, id<MTLComputePipelineState>> psos_;
    std::set<std::string> pending_;   // warm(): started, not done (psmu_)
    std::atomic<int> pending_n_{0};
    mutable std::mutex psmu_;
    std::condition_variable pscv_;
    double warm_t0_ = 0;
    std::atomic<double> warm_t1_{0};
    std::set<std::string> fnames_;
    std::map<std::string, uint64_t> dry_by_;   // dry: the bytes by label ("" the weights' wraps)
    id<MTLBuffer> dry_buf_ = nil;
    std::vector<id<MTLBuffer>> tracked_;
    std::vector<std::pair<id<MTLBuffer>, std::string>> wraps_;   // the wraps with their ABYSS_MEM lines
    uint64_t overlap_ = 0;
    id<MTLResidencySet> rset_ = nil;
    id<MTLCommandQueue> side_ = nil;
};

}  // namespace abyss
