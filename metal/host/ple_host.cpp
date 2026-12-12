// metal/host/ple_host.cpp - see ple_host.hpp
#include "ple_host.hpp"

#include <algorithm>
#include <cstring>
#include <utility>
#include <vector>
#include <unistd.h>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif

namespace abyss::host {

uint64_t ple_row(const int32_t *hist, const PleHash &a, int p, uint32_t hh) {
    uint64_t sh[4] = {0, 0, 0, 0};
    for (uint32_t s = 0; s < a.ngram && s < 4; ++s) {
        const int src = p - (int) s;
        uint64_t v;
        if (src < 0) {
            v = a.eos;
        } else {
            v = (uint64_t) (uint32_t) hist[src];
            for (int j = src; j < p; ++j)
                if ((uint32_t) hist[j] == a.eos) { v = a.eos; break; }
        }
        sh[s] = v;
    }
    const uint32_t n = hh / a.hpn + 2;
    uint64_t mixed = sh[0] * a.mult[0];
    for (uint32_t j = 1; j < n; ++j) mixed ^= sh[j] * a.mult[j];
    return mixed % a.size[hh] + a.off[hh];
}

void ple_stage(const int32_t *hist, const PleHash &a, const uint8_t *tab, uint64_t row_bytes, int p0, int n,
               uint8_t *stage, uint32_t ring) {
    const uint32_t nh = a.heads();
    for (int p = p0; p < p0 + n; ++p)
        for (uint32_t hh = 0; hh < nh; ++hh)
            std::memcpy(stage + ((uint64_t) ((uint32_t) p % ring) * nh + hh) * row_bytes,
                        tab + ple_row(hist, a, p, hh) * row_bytes, row_bytes);
}

PleRowCache::PleRowCache(uint64_t max_bytes, uint64_t row_bytes) : rb_(row_bytes) {
    n_ = row_bytes ? max_bytes / row_bytes : 0;
    if (n_ > (1u << 30)) n_ = 1u << 30;
    if (n_ == 0) return;
    uint64_t cap = 1;
    uint32_t bits = 0;
    while (cap < 2 * n_) { cap <<= 1; ++bits; }
    mask_ = cap - 1;
    shift_ = 64 - bits;
    key_.assign(n_, ~0ull);
    ref_.assign(n_, 0);
    data_.resize(n_ * rb_);
    idx_.assign(cap, 0);
}

const uint8_t *PleRowCache::find(uint64_t row) {
    if (n_ == 0) return nullptr;
    for (uint64_t i = home(row) & mask_; idx_[i]; i = (i + 1) & mask_) {
        const uint32_t s = idx_[i] - 1;
        if (key_[s] == row) {
            ref_[s] = 1;
            ++hits;
            return data_.data() + (uint64_t) s * rb_;
        }
    }
    ++misses;
    return nullptr;
}

// remove slot s (holding row) from the index: backward-shift deletion (no tombstones), the entries after it that may
// move back do
void PleRowCache::unindex(uint64_t row, uint64_t s) {
    uint64_t i = home(row) & mask_;
    while (idx_[i] && idx_[i] != s + 1) i = (i + 1) & mask_;
    if (!idx_[i]) return;
    for (uint64_t j = (i + 1) & mask_; idx_[j]; j = (j + 1) & mask_) {
        const uint64_t k = home(key_[idx_[j] - 1]) & mask_;
        // j's entry may fill the hole at i unless its home lies cyclically in (i, j]
        const bool stay = i <= j ? (k > i && k <= j) : (k > i || k <= j);
        if (!stay) {
            idx_[i] = idx_[j];
            i = j;
        }
    }
    idx_[i] = 0;
}

void PleRowCache::put(uint64_t row, const uint8_t *src) {
    if (n_ == 0) return;
    for (uint64_t i = home(row) & mask_; idx_[i]; i = (i + 1) & mask_)
        if (key_[idx_[i] - 1] == row) return;   // already held (a row missed twice in one ple_stage)
    while (ref_[hand_]) {
        ref_[hand_] = 0;
        hand_ = hand_ + 1 == n_ ? 0 : hand_ + 1;
    }
    const uint64_t s = hand_;
    hand_ = hand_ + 1 == n_ ? 0 : hand_ + 1;
    if (key_[s] != ~0ull) unindex(key_[s], s);
    key_[s] = row;
    std::memcpy(data_.data() + s * rb_, src, rb_);
    uint64_t i = home(row) & mask_;
    while (idx_[i]) i = (i + 1) & mask_;
    idx_[i] = (uint32_t) s + 1;
}

namespace {
struct Miss {
    uint64_t row;
    uint8_t *dst;
};
struct MissCopy {
    const Miss *m;
    size_t n, chunk;
    const uint8_t *tab;
    uint64_t rb;
    const PleFile *file;
};
// a row read from the file: the aligned page(s) that hold it (a row of 72 bytes crosses a page edge now and then)
void read_row(const PleFile &f, uint64_t row, uint64_t rb, uint8_t *dst) {
    const uint64_t o = f.off + row * rb, a = o / f.page * f.page, len = (o + rb + f.page - 1) / f.page * f.page - a;
    thread_local std::vector<uint8_t> buf;
    if (buf.size() < len) buf.resize(len);
    uint64_t got = 0;
    while (got < len) {
        const ssize_t r = pread(f.fd, buf.data() + got, len - got, (off_t) (a + got));
        if (r <= 0) break;   // the file's end (the last page is short)
        got += (uint64_t) r;
    }
    if (got >= o - a + rb) std::memcpy(dst, buf.data() + (o - a), rb);
    else std::memset(dst, 0, rb);   // cannot happen with the engine's offsets; zeros rather than stale bytes
}
void copy_chunk(void *ctx, size_t c) {
    const MissCopy &mc = *(const MissCopy *) ctx;
    const size_t e = std::min(mc.n, (c + 1) * mc.chunk);
    for (size_t i = c * mc.chunk; i < e; ++i) {
        if (mc.file) read_row(*mc.file, mc.m[i].row, mc.rb, mc.m[i].dst);
        else std::memcpy(mc.m[i].dst, mc.tab + mc.m[i].row * mc.rb, mc.rb);
    }
}
}  // namespace

void ple_stage(const int32_t *hist, const PleHash &a, const uint8_t *tab, uint64_t row_bytes, int p0, int n,
               uint8_t *stage, uint32_t ring, PleRowCache *cache, uint32_t par_min) {
    ple_stage(hist, a, tab, row_bytes, p0, n, stage, ring, cache, par_min, nullptr);
}

void ple_stage(const int32_t *hist, const PleHash &a, const uint8_t *tab, uint64_t row_bytes, int p0, int n,
               uint8_t *stage, uint32_t ring, PleRowCache *cache, uint32_t par_min, const PleFile *file) {
    if (file && file->fd < 0) file = nullptr;
    if (!cache && par_min == 0 && !file) return ple_stage(hist, a, tab, row_bytes, p0, n, stage, ring);
    const uint32_t nh = a.heads();
    thread_local std::vector<Miss> miss;
    miss.clear();
    for (int p = p0; p < p0 + n; ++p)
        for (uint32_t hh = 0; hh < nh; ++hh) {
            const uint64_t r = ple_row(hist, a, p, hh);
            uint8_t *dst = stage + ((uint64_t) ((uint32_t) p % ring) * nh + hh) * row_bytes;
            if (const uint8_t *c = cache ? cache->find(r) : nullptr) std::memcpy(dst, c, row_bytes);
            else miss.push_back({r, dst});
        }
    // a chunk a task: a decode's 16 misses one each, a prefill's thousands in 256 tasks or fewer
    const size_t nm = miss.size(), chunk = std::max<size_t>(1, (nm + 255) / 256);
    MissCopy mc{miss.data(), nm, chunk, tab, row_bytes, file};
    const size_t tasks = (nm + chunk - 1) / chunk;
#ifdef __APPLE__
    if (par_min && nm >= par_min && tasks > 1) dispatch_apply_f(tasks, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &mc, copy_chunk);
    else
#endif
        for (size_t c = 0; c < tasks; ++c) copy_chunk(&mc, c);
    if (cache)
        for (const Miss &m : miss) cache->put(m.row, m.dst);
}

}  // namespace abyss::host
