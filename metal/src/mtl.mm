// mtl.mm - see mtl.h.
#include "mtl.h"

#include <algorithm>
#include <map>
#include <vector>

#include <cstdio>
#include <cstdlib>

namespace abyss {

bool Mtl::init(std::string &err) {
    dev = MTLCreateSystemDefaultDevice();
    if (!dev) { err = "no Metal device"; return false; }
    queue = [dev newCommandQueueWithMaxCommandBufferCount:64];
    event = [dev newSharedEvent];
    const char *env = getenv("ABYSS_METALLIB");
    NSString *path = [NSString stringWithUTF8String:env ? env : ABYSS_METALLIB_PATH];
    NSError *e = nil;
    lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:path] error:&e];
    if (!lib) {
        err = std::string("cannot load ") + path.UTF8String + ": " +
              (e ? e.localizedDescription.UTF8String : "?");
        return false;
    }
    return true;
}

id<MTLComputePipelineState> Mtl::pso(const std::string &name) {
    auto it = psos_.find(name);
    if (it != psos_.end()) return it->second;
    id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
    if (!f) {
        fprintf(stderr, "abyss-metal: no kernel %s in the metallib\n", name.c_str());
        exit(2);
    }
    NSError *e = nil;
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:f error:&e];
    if (!p) {
        fprintf(stderr, "abyss-metal: pipeline %s: %s\n", name.c_str(), e.localizedDescription.UTF8String);
        exit(2);
    }
    psos_[name] = p;
    return p;
}

id<MTLBuffer> Mtl::wrap(void *ptr, uint64_t len, std::string &err) {
    if (len > dev.maxBufferLength) {
        err = "mapping of " + std::to_string(len) + " bytes is over maxBufferLength " +
              std::to_string((uint64_t) dev.maxBufferLength);
        return nil;
    }
    id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:ptr
                                             length:len
                                            options:MTLResourceStorageModeShared |
                                                    MTLResourceHazardTrackingModeUntracked
                                        deallocator:nil];
    if (!b) { err = "newBufferWithBytesNoCopy failed"; return nil; }
    track(b);
    return b;
}

id<MTLBuffer> Mtl::alloc(uint64_t len, const char *label) {
    id<MTLBuffer> b = [dev newBufferWithLength:(len ? len : 16)
                                       options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
    if (!b) {
        fprintf(stderr, "abyss-metal: cannot allocate %llu bytes (%s)\n", (unsigned long long) len, label);
        exit(2);
    }
    b.label = [NSString stringWithUTF8String:label];
    track(b);
    return b;
}

void Mtl::print_buffers() const {
    std::map<std::string, std::pair<uint64_t, int>> by;
    for (id<MTLBuffer> b : tracked_) {
        auto &v = by[b.label ? std::string(b.label.UTF8String) : std::string("(weights)")];
        v.first += b.length;
        ++v.second;
    }
    std::vector<std::pair<uint64_t, std::string>> o;
    for (auto &kv : by) o.push_back({kv.second.first, kv.first});
    std::sort(o.rbegin(), o.rend());
    for (auto &x : o) fprintf(stderr, "MEM %-14s %4d buffers %10.2f MB\n", x.second.c_str(), by[x.second].second, x.first / 1e6);
}

uint64_t Mtl::tracked_bytes() const {
    uint64_t s = 0;
    for (id<MTLBuffer> b : tracked_) s += b.length;
    return s;
}

bool Mtl::make_resident(std::string &err) {
    MTLResidencySetDescriptor *d = [MTLResidencySetDescriptor new];
    d.label = @"abyss";
    d.initialCapacity = tracked_.size();
    NSError *e = nil;
    rset_ = [dev newResidencySetWithDescriptor:d error:&e];
    if (!rset_) {
        err = std::string("residency set: ") + (e ? e.localizedDescription.UTF8String : "?");
        return false;
    }
    for (id<MTLBuffer> b : tracked_) [rset_ addAllocation:b];
    [rset_ commit];
    [rset_ requestResidency];
    [queue addResidencySet:rset_];
    return true;
}

}  // namespace abyss
