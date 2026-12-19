// memfit.h - 0.2.7 (#75): does the model fit in the GPU's limit, and what limit to suggest when not.  One function for
// the engine's check at every start, --mem-check (start.sh's check on a small Mac) and the unit tests.
#pragma once
#include <cstdint>

namespace abyss {

// the room kept between the need and the limit.  The need is the buffers' bytes (tracked_bytes, the nc-check's
// largest scratch, serve's snapshots); what is not a buffer is not in it: the pipelines, command buffers and the
// residency set (on M3 Max about 1 MB once a request has run: currentAllocatedSize against tracked_bytes), and what
// macOS keeps of the same limit for itself, which is not known and may change with its version.  512 MB is several
// hundred times the measured part, and leaves the #75 report's Mac on the fitting side (11.74 GB resident, 11,196 MB,
// ran under 12,124 MB: 928 MB to spare)
constexpr uint64_t MEM_MARGIN_MB = 512;

struct MemFit {
    uint64_t need_mb = 0;     // the need, rounded up to a MB
    uint64_t lim_mb = 0;      // the limit compared with
    const char *source = "";  // where lim_mb came from: "sysctl" (iogpu.wired_limit_mb set) or "metal"
                              // (recommendedMaxWorkingSetSize: the macOS default when the sysctl is 0)
    bool fits = false;        // need + MEM_MARGIN_MB <= lim
    uint64_t suggest_mb = 0;  // the iogpu.wired_limit_mb to suggest when it does not fit
    bool too_small = false;   // the suggestion would leave under 3 GB for macOS: this Mac is too small
};

// need: bytes; rec_ws: the device's recommendedMaxWorkingSetSize in bytes; wired_mb: sysctl iogpu.wired_limit_mb (0:
// the macOS default, < 0 unknown); mem_mb: the Mac's memory.  When the sysctl is set the device's value follows it
// (the #75 log: 12800 / 12800), so either would do; the sysctl is taken as written
inline MemFit mem_fit(uint64_t need, uint64_t rec_ws, long long wired_mb, uint64_t mem_mb) {
    MemFit f;
    f.need_mb = (need + 1048575) / 1048576;
    if (wired_mb > 0) {
        f.lim_mb = (uint64_t) wired_mb;
        f.source = "sysctl";
    } else {
        f.lim_mb = rec_ws / 1048576;
        f.source = "metal";
    }
    f.fits = f.need_mb + MEM_MARGIN_MB <= f.lim_mb;
    // the limit to suggest: on a 16 GB Mac 12800 (the number SMALL_MAC.ja.md gives) when the need fits it with the
    // margin; else the need + 1.5 GB, rounded up to 256 MB.  too_small when that leaves macOS under 3 GB
    if (mem_mb <= 16384 && f.need_mb + MEM_MARGIN_MB <= 12800)
        f.suggest_mb = 12800;
    else
        f.suggest_mb = (f.need_mb + 1536 + 255) / 256 * 256;
    f.too_small = f.suggest_mb + 3072 > mem_mb;
    return f;
}

}  // namespace abyss
