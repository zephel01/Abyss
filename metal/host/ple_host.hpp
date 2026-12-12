// metal/host/ple_host.hpp - the engram's (PLE's) n-gram hash rows on the CPU, for ABYSS_PLE=host
// (docs/metal/SMALL_MAC.ja.md 3.3, 手順 2).
//
// The GPU's ple_row (metal/shaders/ops.metal) in C++, the same integer math: for head hh at position p, the ngram
// tokens hist[p], hist[p - 1], ... (before the start, or at / before an eos in the window ending before p, the token
// is eos; p's own eos does not cut), mixed as sh[0] mult[0] ^ ... ^ sh[n-1] mult[n-1] with n = hh / hpn + 2, then
// mod the head's size plus its offset.  With ABYSS_PLE=host the engine copies each position's nh rows from the
// table's mmap into a small shared buffer (stage); the GPU dequantizes them exactly as it did from the table, so the
// bits are the same.
//
// Builds on Linux and macOS with any C++17 compiler: metal/host/CMakeLists.txt, target abyss_host_tests.
#pragma once

#include <cstdint>
#include <vector>

namespace abyss::host {

struct PleHash {
    uint32_t eos = 0, hpn = 0, ngram = 0;
    uint64_t mult[4] = {0, 0, 0, 0};
    uint64_t size[16] = {}, off[16] = {};
    uint32_t heads() const { return hpn * (ngram - 1); }   // nh rows a position
};

// head hh's table row at position p (hist[0 .. p] read)
uint64_t ple_row(const int32_t *hist, const PleHash &a, int p, uint32_t hh);

// positions [p0, p0 + n): head hh's row of position p copied from tab (rows of row_bytes) to
// stage + ((p % ring) * nh + hh) * row_bytes (the engine's staging ring of `ring` positions)
void ple_stage(const int32_t *hist, const PleHash &a, const uint8_t *tab, uint64_t row_bytes, int p0, int n,
               uint8_t *stage, uint32_t ring);

// 手順 3: a cache of table rows in ordinary memory (Strata の ngram.hpp の行キャッシュを参考), replaced by CLOCK: a row
// found gets its bit set, the hand clears bits until it finds a row without one and puts the new row there.  A new
// row starts without the bit, so rows read once go first.  With the engram's pages evicted (a small Mac), a row
// found here is a memcpy instead of a read from the SSD.  Not thread-safe: one caller at a time.
class PleRowCache {
public:
    PleRowCache(uint64_t max_bytes, uint64_t row_bytes);
    uint64_t rows() const { return n_; }   // the capacity in rows (0: off)
    const uint8_t *find(uint64_t row);       // nullptr if not held
    void put(uint64_t row, const uint8_t *src);
    uint64_t hits = 0, misses = 0;

private:
    uint64_t home(uint64_t row) const { return (row * 0x9E3779B97F4A7C15ull) >> shift_; }
    void unindex(uint64_t row, uint64_t slot);
    uint64_t n_ = 0, rb_ = 0, hand_ = 0, mask_ = 0;
    uint32_t shift_ = 64;
    std::vector<uint64_t> key_;    // slot -> row (~0: empty)
    std::vector<uint8_t> ref_;     // slot -> CLOCK bit
    std::vector<uint8_t> data_;    // slot -> the row's bytes
    std::vector<uint32_t> idx_;    // open addressing, linear probing: row -> slot + 1 (0: empty)
};

// ple_stage with the cache (nullptr: none) and the rows not found copied in parallel when there are at least
// par_min of them (0: never; macOS only, GCD's dispatch_apply - elsewhere one after another).  The same bytes as
// ple_stage.  Each copy that misses can be a read from the SSD, so in parallel they overlap.
void ple_stage(const int32_t *hist, const PleHash &a, const uint8_t *tab, uint64_t row_bytes, int p0, int n,
               uint8_t *stage, uint32_t ring, PleRowCache *cache, uint32_t par_min);

// 手順 4 C (ABYSS_PLE_NOCACHE=1, a measurement): the rows not found read with pread from fd (opened with F_NOCACHE by
// the engine, so macOS keeps none of it in the page cache: every miss is a read from the SSD), the page(s) of `page`
// bytes holding the row, at file offset off + row * row_bytes.  The same bytes as ple_stage; tab is not read.
struct PleFile {
    int fd = -1;
    uint64_t off = 0;
    uint32_t page = 16384;
};
void ple_stage(const int32_t *hist, const PleHash &a, const uint8_t *tab, uint64_t row_bytes, int p0, int n,
               uint8_t *stage, uint32_t ring, PleRowCache *cache, uint32_t par_min, const PleFile *file);

}  // namespace abyss::host
