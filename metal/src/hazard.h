// hazard.h - step 3a: which dispatches on a concurrent encoder need a buffer barrier in front of them.
//
// Each dispatch declares the engine buffers it reads and writes (weights are read-only and not declared).  A dispatch
// needs a barrier when it reads or writes a range written since the last barrier (RAW / WAW), or writes a range read
// since the last barrier (WAR: the scratch buffers are reused layer after layer).  After a barrier the record starts
// over with this dispatch's ranges.  Dispatches with no conflict run in the same barrier group, in any order; a
// dispatch's results do not depend on the order (every kernel writes its outputs from its inputs alone), so the
// output is bit-identical to the serial encoder.
// Strata の barrier group（読み書きの重なりで区切る）を参考.  Code is ours.
#pragma once
#import <Metal/Metal.h>

#include <cstdint>
#include <vector>

namespace abyss {

struct Range {
    const void *buf;          // the MTLBuffer (identity only)
    uint64_t lo, hi;          // bytes [lo, hi)
    bool overlaps(const Range &o) const { return buf == o.buf && lo < o.hi && o.lo < hi; }
};

class Hazards {
public:
    // this dispatch's accesses; then need() says whether a barrier goes in front of it, and commit() records them
    void read(const void *b, uint64_t lo, uint64_t hi) { cur_r_.push_back({b, lo, hi}); }
    void write(const void *b, uint64_t lo, uint64_t hi) { cur_w_.push_back({b, lo, hi}); }

    bool need() const {
        for (const Range &r : cur_r_)
            if (hit(r, w_)) return true;
        for (const Range &w : cur_w_)
            if (hit(w, w_) || hit(w, r_)) return true;
        return false;
    }
    // returns true when a barrier went in front of this dispatch
    bool commit() {
        const bool b = need();
        if (b) { r_.clear(); w_.clear(); ++groups_; }
        r_.insert(r_.end(), cur_r_.begin(), cur_r_.end());
        w_.insert(w_.end(), cur_w_.begin(), cur_w_.end());
        cur_r_.clear();
        cur_w_.clear();
        return b;
    }
    void drop() { cur_r_.clear(); cur_w_.clear(); }        // a skipped dispatch
    void barrier() { r_.clear(); w_.clear(); ++groups_; }   // an explicit barrier (ABYSS_BARRIER=1)
    void reset() { r_.clear(); w_.clear(); cur_r_.clear(); cur_w_.clear(); groups_ = 1; }
    void count_from_here() { groups_ = 1; }               // count the groups of one encode() (ABYSS_COUNT)
    int groups() const { return groups_; }

private:
    static bool hit(const Range &a, const std::vector<Range> &v) {
        for (const Range &x : v)
            if (a.overlaps(x)) return true;
        return false;
    }
    std::vector<Range> r_, w_, cur_r_, cur_w_;
    int groups_ = 1;
};

}  // namespace abyss
