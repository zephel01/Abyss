// metal/host/ple_host.cpp - see ple_host.hpp
#include "ple_host.hpp"

#include <cstring>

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

}  // namespace abyss::host
