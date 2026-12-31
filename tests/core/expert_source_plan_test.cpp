// tests/core/expert_source_plan_test.cpp - CPU-only checks of the pure expert-source policy seams.
#include "strata/core/expert_source.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

using namespace strata::core::detail;

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("  %-70s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++failures;
}

static void test_cgroup() {
    constexpr uint64_t GiB = 1ull << 30;
    CgroupMemoryStat clean{40 * GiB, 32 * GiB, 0, 0, true};
    uint64_t bytes = 0;
    check(cgroup_available_bytes(56 * GiB, clean, bytes) && bytes == 48 * GiB,
          "clean inactive cache is credited against the cgroup cap");
    CgroupMemoryStat dirty{40 * GiB, 32 * GiB, 4 * GiB, 2 * GiB, true};
    check(cgroup_available_bytes(56 * GiB, dirty, bytes) && bytes == 42 * GiB,
          "dirty/writeback pages are not treated as reclaimable");
    CgroupMemoryStat oversized{10 * GiB, 20 * GiB, 0, 0, true};
    check(cgroup_available_bytes(12 * GiB, oversized, bytes) && bytes == 12 * GiB,
          "inactive-file accounting is bounded by charged usage");
    CgroupMemoryStat large{std::numeric_limits<uint64_t>::max(), std::numeric_limits<uint64_t>::max(), std::numeric_limits<uint64_t>::max() - 1, std::numeric_limits<uint64_t>::max(), true};
    check(cgroup_available_bytes(std::numeric_limits<uint64_t>::max(), large, bytes) && bytes == 0,
          "dirty/writeback subtraction does not overflow or escape the usage cap");
    CgroupMemoryStat over{60 * GiB, 0, 0, 0, true};
    check(cgroup_available_bytes(56 * GiB, over, bytes) && bytes == 0,
          "over-limit usage produces no positive budget");
    CgroupMemoryStat missing{0, 0, 0, 0, false};
    check(!cgroup_available_bytes(56 * GiB, missing, bytes) && bytes == 0,
          "missing memory.stat counters are refused");
}

static void test_complement() {
    std::vector<uint64_t> offsets;
    uint64_t bytes = 0;
    std::string err;
    check(make_cache_complement_plan(2, 3, {3, 5}, {{0, 1}, {1, 2}}, {}, offsets, bytes, err),
          "valid complement plan");
    check(bytes == 16 && offsets == std::vector<uint64_t>{0, kNoCacheComplement, 3, 6, 11, kNoCacheComplement},
          "compact offsets and byte accounting");
    const uint8_t host[16] = {0};
    const uint8_t mapped[16] = {1};
    check(cache_complement_blob_or_fallback(1, offsets, host, mapped) == mapped,
          "omitted blob keeps mapped fallback");
    check(cache_complement_blob_or_fallback(4, offsets, host, mapped) == host + 11,
          "resident blob resolves through complement");
    check(!make_cache_complement_plan(2, 3, {3, 5}, {{0, 1}, {0, 1}}, {}, offsets, bytes, err),
          "duplicate primary pair is refused");
    check(!make_cache_complement_plan(2, 3, {3, 5}, {{0, 1}}, {{0, 1}}, offsets, bytes, err),
          "overlapping primary/additional tiers are refused");
    check(!make_cache_complement_plan(2, 3, {3, 5}, {{2, 0}}, {}, offsets, bytes, err),
          "out-of-range pair is refused");
    check(!make_cache_complement_plan(2, 3, {0, 5}, {}, {}, offsets, bytes, err),
          "zero-size layer blob is refused");
    check(!make_cache_complement_plan(2, 3, {1, std::numeric_limits<uint64_t>::max()}, {}, {}, offsets, bytes, err),
          "overflowing total is refused");
}

static void test_prefetch() {
    std::vector<int64_t> stamp(6, -1);
    std::vector<uint64_t> offsets(3, 0);
    const int32_t ids[] = {2, 2, 5, 0};
    const int64_t n = collect_prefetch_offsets(1, 3, 5, 15, 40, ids, 4, 1, stamp, false, {}, offsets);
    check(n == 2 && offsets[0] == 25 && offsets[1] == 15,
          "prefetch dedupes valid ids and skips out-of-range ids");
    std::vector<uint64_t> complement(6, kNoCacheComplement);
    complement[5] = 25;
    std::vector<int64_t> stamp2(6, -1);
    std::vector<uint64_t> offsets2(2, 0);
    check(collect_prefetch_offsets(1, 3, 5, 15, 40, ids, 4, 1, stamp2, true, complement, offsets2) == 1 &&
          offsets2[0] == 15, "prefetch skips complement-resident blobs");
    std::vector<int64_t> stamp3(6, -1);
    std::vector<uint64_t> offsets3(2, 0);
    check(collect_prefetch_offsets(1, 3, 5, 15, 20, ids, 4, 1, stamp3, false, {}, offsets3) == 1 &&
          offsets3[0] == 15, "prefetch keeps offsets inside mapped bounds");
    check(collect_prefetch_offsets(1, 3, 5, 15, 20, ids, 0, 1, stamp3, false, {}, offsets3) == 0,
          "zero ids queue no prefetch");
}

int main() {
    test_cgroup();
    test_complement();
    test_prefetch();
    if (failures) {
        std::printf("expert_source_plan_test: %d FAILED\n", failures);
        return 1;
    }
    std::printf("expert_source_plan_test: OK\n");
    return 0;
}
