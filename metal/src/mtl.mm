// mtl.mm - see mtl.h.
#include "mtl.h"
#include "log.h"

#include <algorithm>
#include <chrono>
#include <map>
#include <vector>

#include <climits>
#include <cstdio>
#include <cstdlib>

#include <IOKit/IOKitLib.h>
#include <mach-o/dyld.h>
#include <sys/sysctl.h>
#include <unistd.h>

namespace abyss {

static double mono_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static std::string sysctl_str(const char *name) {
    char buf[256] = {0};
    size_t n = sizeof(buf) - 1;
    if (sysctlbyname(name, buf, &n, nullptr, 0) != 0) return "?";
    return buf;
}

static long long sysctl_int(const char *name) {
    long long v = 0;   // the kernel writes 4 or 8 bytes; little-endian, so a zeroed 8-byte value reads both
    size_t n = sizeof(v);
    if (sysctlbyname(name, &v, &n, nullptr, 0) != 0) return -1;
    return v;
}

long long Mtl::wired_limit_mb() { return sysctl_int("iogpu.wired_limit_mb"); }
std::string Mtl::macos_version() { return sysctl_str("kern.osproductversion"); }

std::string Mtl::system_line(id<MTLDevice> dev) {
    char b[512];
    const long long wl = sysctl_int("iogpu.wired_limit_mb");
    snprintf(b, sizeof(b), "chip %s, memory %.0f GB, macOS %s (%s), recommendedMaxWorkingSetSize %s, iogpu.wired_limit_mb %s",
             dev ? dev.name.UTF8String : sysctl_str("machdep.cpu.brand_string").c_str(), sysctl_int("hw.memsize") / 1073741824.0,
             sysctl_str("kern.osproductversion").c_str(), sysctl_str("kern.osversion").c_str(),
             dev ? (std::to_string(dev.recommendedMaxWorkingSetSize / 1048576) + " MB").c_str() : "? (no device)",
             wl < 0 ? "?" : wl == 0 ? "0 (the macOS default)" : std::to_string(wl).c_str());
    return b;
}

int Mtl::gpu_cores() {
    io_iterator_t it = 0;
    if (IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("AGXAccelerator"), &it) != KERN_SUCCESS) return -1;
    int n = -1;
    for (io_object_t s; n < 0 && (s = IOIteratorNext(it));) {
        CFTypeRef v = IORegistryEntryCreateCFProperty(s, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0);
        if (v) {
            if (CFGetTypeID(v) == CFNumberGetTypeID()) CFNumberGetValue((CFNumberRef) v, kCFNumberIntType, &n);
            CFRelease(v);
        }
        IOObjectRelease(s);
    }
    IOObjectRelease(it);
    return n;
}

int Mtl::apple_family() const {
    // MTLGPUFamilyApple1 is 1001, ... (values past the SDK's last name are simply not supported)
    for (int k = 12; k >= 1; --k)
        if (dev && [dev supportsFamily:(MTLGPUFamily) (1000 + k)]) return k;
    return 0;
}

std::map<std::string, uint64_t> Mtl::bytes_by_label() const {
    std::map<std::string, uint64_t> by;
    if (dry) {
        by = dry_by_;
        if (by.count("")) by[""] -= overlap_;
        return by;
    }
    for (id<MTLBuffer> b : tracked_) by[b.label ? std::string(b.label.UTF8String) : std::string()] += b.length;
    if (by.count("")) by[""] -= overlap_;
    return by;
}

bool Mtl::init(std::string &err) {
    // MTLResidencySet (make_resident) needs macOS 15; simdgroup_matrix needs the Apple7 family (M1 and later)
    if (![[NSProcessInfo processInfo] isOperatingSystemAtLeastVersion:(NSOperatingSystemVersion){15, 0, 0}]) {
        err = "macOS 15 or later is needed (MTLResidencySet); this is " +
              std::string([NSProcessInfo processInfo].operatingSystemVersionString.UTF8String);
        return false;
    }
    dev = MTLCreateSystemDefaultDevice();
    if (!dev) { err = "no Metal device (MTLCreateSystemDefaultDevice returned nil)"; return false; }
    if (![dev supportsFamily:MTLGPUFamilyApple7]) {
        err = std::string("the GPU ") + dev.name.UTF8String + " is not Apple7 or later (Apple silicon M1 or later is needed)";
        return false;
    }
    queue = [dev newCommandQueueWithMaxCommandBufferCount:64];
    event = [dev newSharedEvent];
    if (const char *c = getenv("ABYSS_CBEV"); !c || strcmp(c, "shared")) ievent = [dev newEvent];
    // the kernels: ABYSS_METALLIB, else abyss.metallib next to the executable (the prebuilt archive), else the build
    // directory's (ABYSS_METALLIB_PATH, compiled in)
    std::string lib_path = ABYSS_METALLIB_PATH;
    if (const char *env = getenv("ABYSS_METALLIB")) {
        lib_path = env;
    } else {
        char exe[4096];
        uint32_t n = sizeof exe;
        if (_NSGetExecutablePath(exe, &n) == 0) {
            char real[PATH_MAX];
            const char *e = realpath(exe, real) ? real : exe;
            std::string dir(e);
            dir = dir.substr(0, dir.find_last_of('/') + 1);
            if (access((dir + "abyss.metallib").c_str(), R_OK) == 0) lib_path = dir + "abyss.metallib";
        }
    }
    this->lib_path = lib_path;
    NSString *path = [NSString stringWithUTF8String:lib_path.c_str()];
    NSError *e = nil;
    lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:path] error:&e];
    if (!lib) {
        err = std::string("cannot load ") + path.UTF8String + ": " +
              (e ? e.localizedDescription.UTF8String : "?");
        return false;
    }
    for (NSString *n in lib.functionNames) fnames_.insert(n.UTF8String);
    return true;
}

bool Mtl::has_function(const std::string &name) const { return fnames_.count(name) != 0; }

id<MTLComputePipelineState> Mtl::pso(const std::string &name) {
    // nothing building in the background (warm): psos_ is this thread's alone
    if (pending_n_.load(std::memory_order_acquire) == 0) {
        auto it = psos_.find(name);
        if (it != psos_.end()) return it->second;
    }
    const double t0 = mono_ms();
    {
        std::unique_lock<std::mutex> lk(psmu_);
        const bool building = pending_.count(name) != 0;
        pscv_.wait(lk, [&] { return !pending_.count(name); });   // being built by warm(): wait for it
        auto it = psos_.find(name);
        if (it != psos_.end()) {
            if (building) pso_ms += mono_ms() - t0;
            return it->second;
        }
    }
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
    {
        std::lock_guard<std::mutex> lk(psmu_);
        psos_[name] = p;
    }
    const double ms = mono_ms() - t0;
    pso_ms += ms;
    ++pso_n;
    // level 2: each pipeline made on the caller's thread (not warmed ahead), to see which ones a cold start waits for
    if (log_level() >= 2) LogLine("pso").kv("name", name).kv("ms", ms, 2).emit();
    return p;
}

int Mtl::warm(const std::vector<std::string> &names) {
    if (warm_n == 0) warm_t0_ = mono_ms();
    int n = 0;
    for (const std::string &name : names) {
        if (!has_function(name)) continue;
        {
            std::lock_guard<std::mutex> lk(psmu_);
            if (psos_.count(name) || pending_.count(name)) continue;
            pending_.insert(name);
            pending_n_.fetch_add(1, std::memory_order_acq_rel);
        }
        id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
        const std::string key = name;
        // a failure here is left to pso(), which makes it again on the caller's thread and stops with the message
        [dev newComputePipelineStateWithFunction:f
                               completionHandler:^(id<MTLComputePipelineState> p, NSError *) {
                                   {
                                       std::lock_guard<std::mutex> lk(psmu_);
                                       if (p) psos_[key] = p;
                                       pending_.erase(key);
                                       pending_n_.fetch_sub(1, std::memory_order_acq_rel);
                                   }
                                   warm_t1_.store(mono_ms());
                                   warm_done.fetch_add(1);
                                   pscv_.notify_all();
                               }];
        ++n;
    }
    warm_n += n;
    return n;
}

std::string Mtl::pso_line() const {
    char b[200];
    snprintf(b, sizeof b, "abyss-metal: pipelines: %d made on use (%.1f ms waited), background %d of %d in %.1f ms", pso_n,
             pso_ms, warm_done.load(), warm_n, warm_ms());
    return b;
}

double Mtl::warm_ms() const {
    if (!warm_n) return 0;
    return (warm_done.load() == warm_n ? warm_t1_.load() : mono_ms()) - warm_t0_;
}

id<MTLComputePipelineState> Mtl::pso(const std::string &name, uint64_t threads) {
    id<MTLComputePipelineState> p = pso(name);
    if (threads > p.maxTotalThreadsPerThreadgroup) {
        fprintf(stderr, "abyss-metal: pipeline %s takes at most %llu threads a threadgroup, the dispatch uses %llu\n",
                name.c_str(), (unsigned long long) p.maxTotalThreadsPerThreadgroup, (unsigned long long) threads);
        exit(2);
    }
    return p;
}

uint64_t Mtl::max_buf() const {
    uint64_t lim = (uint64_t) dev.maxBufferLength;
    if (const char *v = getenv("ABYSS_TEST_MAXBUF_MB")) {
        const uint64_t t = strtoull(v, nullptr, 10) * 1048576;
        if (t > 0 && t < lim) lim = t;
    }
    return lim;
}

// dry (--mem-check): the one buffer wrap and alloc hand out, over a static page of the program's own (no-copy:
// no GPU memory of its own)
static id<MTLBuffer> dry_placeholder(id<MTLDevice> dev) {
    alignas(16384) static char page[16384];
    return [dev newBufferWithBytesNoCopy:page length:sizeof page options:MTLResourceStorageModeShared deallocator:nil];
}

id<MTLBuffer> Mtl::wrap(void *ptr, uint64_t len, std::string &err, const std::string &what, uint64_t overlap) {
    if (len > dev.maxBufferLength) {
        err = "mapping of " + std::to_string(len) + " bytes is over maxBufferLength " +
              std::to_string((uint64_t) dev.maxBufferLength);
        return nil;
    }
    if (dry) {   // ptr is not read: the mapping's pages stay unread
        if (!dry_buf_) dry_buf_ = dry_placeholder(dev);
        dry_by_[""] += len;
        overlap_ += overlap;
        return dry_buf_;
    }
    id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:ptr
                                             length:len
                                            options:MTLResourceStorageModeShared |
                                                    MTLResourceHazardTrackingModeUntracked
                                        deallocator:nil];
    if (!b) { err = "newBufferWithBytesNoCopy failed"; return nil; }
    track(b);
    wraps_.push_back({b, what});
    overlap_ += overlap;
    return b;
}

id<MTLBuffer> Mtl::alloc(uint64_t len, const char *label) {
    if (dry) {
        if (!dry_buf_) dry_buf_ = dry_placeholder(dev);
        dry_by_[label] += len ? len : 16;
        return dry_buf_;
    }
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

id<MTLCommandQueue> Mtl::side_queue() {
    if (!side_) {
        side_ = [dev newCommandQueue];
        if (rset_) [side_ addResidencySet:rset_];
    }
    return side_;
}

void Mtl::print_buffers() const {
    std::map<std::string, std::pair<uint64_t, int>> by;
    for (id<MTLBuffer> b : tracked_) {
        auto &v = by[b.label ? std::string(b.label.UTF8String) : std::string("(weights)")];
        v.first += b.length;
        ++v.second;
    }
    if (by.count("(weights)")) by["(weights)"].first -= overlap_;   // the split's shared pages once
    std::vector<std::pair<uint64_t, std::string>> o;
    for (auto &kv : by) o.push_back({kv.second.first, kv.first});
    std::sort(o.rbegin(), o.rend());
    for (auto &x : o) fprintf(stderr, "MEM %-14s %4d buffers %10.2f MB\n", x.second.c_str(), by[x.second].second, x.first / 1e6);
    for (auto &w : wraps_)
        if (!w.second.empty()) fprintf(stderr, "MEM   wrap %s %10.2f MB\n", w.second.c_str(), w.first.length / 1e6);
}

uint64_t Mtl::tracked_bytes() const {
    uint64_t s = 0;
    if (dry) {
        for (auto &x : dry_by_) s += x.second;
        return s - overlap_;
    }
    for (id<MTLBuffer> b : tracked_) s += b.length;
    return s - overlap_;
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
