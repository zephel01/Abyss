// include/strata/core/numeric_compare.hpp - host numeric comparison helpers.
#pragma once

#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

namespace strata::core::numeric_compare {

struct CompareResult {
    bool ok = false;
    double max_abs = 0.0;
    size_t worst = 0;
    std::string error;
};

inline CompareResult max_abs_checked(const float* a, const float* b, size_t n) {
    if (n == 0) return {false, 0.0, 0, "empty comparison"};
    double m = 0.0;
    size_t worst = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i]))
            return {false, 0.0, i, "non-finite value at index " + std::to_string(i)};
        const double d = std::fabs((double) a[i] - (double) b[i]);
        if (d > m) { m = d; worst = i; }
    }
    return {true, m, worst, ""};
}

inline CompareResult max_abs_checked(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size())
        return {false, 0.0, 0, "size mismatch: " + std::to_string(a.size()) + " vs " + std::to_string(b.size())};
    return max_abs_checked(a.data(), b.data(), a.size());
}

inline bool all_finite(const std::vector<float>& a) {
    for (float v : a) if (!std::isfinite(v)) return false;
    return true;
}

inline bool has_nonzero(const std::vector<float>& a) {
    bool any = false;
    for (float v : a) {
        if (!std::isfinite(v)) return false;
        if (v != 0.0f) any = true;
    }
    return any;
}

inline bool has_nonzero(const float* a, size_t n) {
    bool any = false;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i])) return false;
        if (a[i] != 0.0f) any = true;
    }
    return any;
}

}  // namespace strata::core::numeric_compare
