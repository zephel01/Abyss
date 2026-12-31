// tests/numeric_compare_test.cpp - host numeric comparison boundary checks.
#include "strata/core/numeric_compare.hpp"

#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

using namespace strata::core::numeric_compare;

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("  %-68s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++failures;
}

int main() {
    std::vector<float> a{1.0f, 2.0f}, b{1.0f, 2.0f};
    auto equal = max_abs_checked(a, b);
    check(equal.ok && equal.max_abs == 0.0, "equal valid vectors compare zero");
    auto diff = max_abs_checked(std::vector<float>{0.0f, 3.0f}, b);
    check(diff.ok && diff.max_abs == 1.0 && diff.worst == 0, "difference locates worst index");
    check(!max_abs_checked(std::vector<float>{1.0f}, b).ok, "unequal lengths are refused");
    check(!max_abs_checked(std::vector<float>{}, std::vector<float>{}).ok, "empty arrays are refused");
    const float nan = std::numeric_limits<float>::quiet_NaN();
    check(!max_abs_checked(std::vector<float>{0.0f, nan, 2.0f}, std::vector<float>{0.0f, 0.0f, 2.0f}).ok,
          "NaN at a non-argmax index is refused");
    check(!max_abs_checked(std::vector<float>{nan}, std::vector<float>{nan}).ok,
          "identical NaN sentinels are refused");
    const float inf = std::numeric_limits<float>::infinity();
    check(!max_abs_checked(std::vector<float>{inf}, std::vector<float>{inf}).ok,
          "infinities are refused");
    check(!all_finite(std::vector<float>{0.0f, nan}), "all_finite rejects NaN");
    check(!has_nonzero(std::vector<float>{0.0f, -0.0f}), "zero-only output is detected as unwritten");
    check(!has_nonzero(std::vector<float>{0.0f, nan}), "NaN is not accepted as nonzero output");
    check(!has_nonzero(std::vector<float>{inf, 1.0f}), "infinity is not accepted as nonzero output");
    check(has_nonzero(std::vector<float>{0.0f, 1.0f}), "nonzero finite output is detected");
    const float bad[2] = {0.0f, nan};
    check(!max_abs_checked(bad, bad, 2).ok, "pointer comparison rejects NaN");
    if (failures) {
        std::printf("numeric_compare_test: %d FAILED\n", failures);
        return 1;
    }
    std::printf("numeric_compare_test: OK\n");
    return 0;
}
