// mtl.mm - see mtl.h.
#include "mtl.h"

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
