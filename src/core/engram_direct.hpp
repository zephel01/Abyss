#pragma once
// Engram table rows read with O_DIRECT (STRATA_DS41_ENGRAM_DIRECT=1 for DeepSeek V4.1, STRATA_HY4_ENGRAM_DIRECT=1 for
// Hy4): small rows at random from a table of 60-200 GB, read past the page cache so they do not push out the pages
// the dense tier reads from the model file's mapping (issue #80, PR #82).  POSIX only; the caller keeps its buffered
// fd, and a read that fails or comes back short here is read from that fd instead - counted, and logged once a
// process so "on but no faster" can be told apart from "on and falling back".
#ifndef _WIN32
#include <fcntl.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::core::engram_direct {

// the env knob: set and not 0
inline bool wanted(const char* env) {
    const char* d = std::getenv(env);
    return d != nullptr && std::atoi(d) != 0;
}

// path opened with O_DIRECT (-1: refused, e.g. a file system without it); logs which, naming the knob
inline int open(const char* path, const char* who, int table, const char* env) {
    const int fd = ::open(path, O_RDONLY | O_CLOEXEC | O_DIRECT);
    std::fprintf(stderr, "%s: Engram table %d read with O_DIRECT%s (%s=1)\n", who, table,
                 fd < 0 ? " - refused, buffered as before" : "", env);
    return fd;
}

// the first fallback of the process, once (any table, any model)
inline std::atomic<bool>& logged() {
    static std::atomic<bool> f{false};
    return f;
}

// n bytes at byte `at` of the O_DIRECT fd -> dst, through the 4 KiB blocks around them in an aligned per-thread
// buffer.  false: the read failed or came back short - *fallbacks counted, the first one logged; the caller then
// reads the row from its buffered fd.
inline bool read(int fd, uint64_t at, uint8_t* dst, size_t n, std::atomic<uint64_t>* fallbacks, const char* who,
                 int table) {
    struct Bounce {
        uint8_t* p = nullptr;
        size_t cap = 0;
        ~Bounce() { std::free(p); }
    };
    static thread_local Bounce bb;
    const uint64_t a0 = at & ~(uint64_t) 4095, a1 = (at + n + 4095) & ~(uint64_t) 4095;
    const size_t need = (size_t) (a1 - a0);
    if (bb.cap < need) {
        std::free(bb.p);
        bb.p = (uint8_t*) std::aligned_alloc(4096, need);
        bb.cap = bb.p ? need : 0;
    }
    size_t got = 0;
    int err = 0;
    while (bb.p != nullptr && got < need) {
        const ssize_t r = ::pread(fd, bb.p + got, need - got, (off_t) (a0 + got));
        if (r < 0 && errno == EINTR) continue;
        if (r < 0) err = errno;
        if (r <= 0) break;   // (short at the file's end: the rows are inside it)
        got += (size_t) r;
    }
    const size_t want = (size_t) (at - a0) + n;
    if (got >= want) {
        std::memcpy(dst, bb.p + (at - a0), n);
        return true;
    }
    if (fallbacks != nullptr) fallbacks->fetch_add(1, std::memory_order_relaxed);
    if (!logged().load(std::memory_order_relaxed) && !logged().exchange(true)) {
        char why[96];
        if (bb.p == nullptr)
            std::snprintf(why, sizeof why, "no aligned buffer");
        else if (err != 0)
            std::snprintf(why, sizeof why, "errno %d (%s)", err, std::strerror(err));
        else
            std::snprintf(why, sizeof why, "short: %zu of %zu bytes", got, want);
        std::fprintf(stderr, "%s: Engram table %d: an O_DIRECT read at byte %llu failed (%s) - falling back to the "
                             "buffered read (logged once; later fallbacks only counted)\n",
                     who, table, (unsigned long long) at, why);
    }
    return false;
}

}   // namespace strata::core::engram_direct
#endif
