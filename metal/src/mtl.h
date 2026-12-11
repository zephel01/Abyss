// mtl.h - the Metal device, queue, kernels (abyss.metallib), no-copy wraps of mapped files, the residency set.
#pragma once
#import <Metal/Metal.h>

#include <map>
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
    std::string lib_path;   // the metallib init() loaded

    id<MTLComputePipelineState> pso(const std::string &name);   // created on first use, then cached
    // the same, and stops when the pipeline cannot take a threadgroup of `threads` (its maxTotalThreadsPerThreadgroup
    // depends on the kernel's registers and the GPU: on M1/M2 a 1024-thread kernel can get less, and a dispatch past it
    // does not fail loudly)
    id<MTLComputePipelineState> pso(const std::string &name, uint64_t threads);

    // a no-copy MTLBuffer over [ptr, ptr + len): ptr page-aligned, len a multiple of the page
    id<MTLBuffer> wrap(void *ptr, uint64_t len, std::string &err);
    // an engine-owned buffer (shared storage: the CPU reads tokens / logits / debug values directly)
    id<MTLBuffer> alloc(uint64_t len, const char *label);

    // every buffer above goes into one residency set; commit() makes it resident (the weights' page-in)
    void track(id<MTLBuffer> b) { tracked_.push_back(b); }
    bool make_resident(std::string &err);
    uint64_t tracked_bytes() const;
    void print_buffers() const;   // ABYSS_MEM=1: the bytes by label (the weights' no-copy buffers unlabelled)

    // one line for bug reports: chip, memory, macOS, recommendedMaxWorkingSetSize, iogpu.wired_limit_mb (dev may be nil)
    static std::string system_line(id<MTLDevice> dev);
    // ABYSS_LOG's log system / memory: the GPU's cores (IOKit AGXAccelerator gpu-core-count; -1 unknown), the highest
    // MTLGPUFamilyApple<N> the device supports (0 none), the tracked bytes by label (the no-copy weights "")
    static int gpu_cores();
    int apple_family() const;
    std::map<std::string, uint64_t> bytes_by_label() const;

private:
    std::map<std::string, id<MTLComputePipelineState>> psos_;
    std::vector<id<MTLBuffer>> tracked_;
    id<MTLResidencySet> rset_ = nil;
};

}  // namespace abyss
