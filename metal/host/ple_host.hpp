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

}  // namespace abyss::host
