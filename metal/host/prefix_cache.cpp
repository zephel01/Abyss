// metal/host/prefix_cache.cpp - see prefix_cache.hpp.
#include "prefix_cache.hpp"

#include <algorithm>

namespace abyss::host {

size_t eviction_victim(const uint64_t* stamps, size_t n, int64_t cap) {
    if (cap < 2 || n < 2) return 0;   // no room for root and leaf: the pin is off, the oldest leaves
    size_t v = 1;                     // the root (0) is pinned; least recent use among the rest
    for (size_t i = 2; i < n; ++i)
        if (stamps[i] < stamps[v]) v = i;
    return v;
}

namespace {
// `pre` (1 <= L <= n - 1) is a prefix of the prompt
bool usable_prefix(const std::vector<int32_t>& pre, const std::vector<int32_t>& prompt) {
    const size_t L = pre.size(), n = prompt.size();
    if (L < 1 || L + 1 > n) return false;
    return std::equal(pre.begin(), pre.end(), prompt.begin());
}
}  // namespace

PrefixCache::Plan PrefixCache::begin(const std::vector<int32_t>& prompt) {
    Plan pl;
    cur_ = prompt;
    const int64_t n = (int64_t) prompt.size();
    pending_.clear();
    if (cfg_.max_checkpoints > 0 && live_ok_ && usable_prefix(live_, prompt)) {
        pl.resume = (int64_t) live_.size();
        pl.from = kLive;
    }
    int idx = -1;
    for (size_t i = 0; i < chain_.size(); ++i)
        if ((int64_t) chain_[i].ids.size() > pl.resume && usable_prefix(chain_[i].ids, prompt)) {
            pl.resume = (int64_t) chain_[i].ids.size();
            idx = (int) i;
        }
    if (idx >= 0) {
        pl.from = chain_[(size_t) idx].handle;
        chain_[(size_t) idx].used = ++clock_;   // mounting through it is a use
    }
    // the cells from `resume` on are rewritten: keep only the prefixes of this prompt no longer than resume
    // (a checkpoint equal to the whole prompt, L = n, is a prefix but past n - 1: its last cell is rewritten too)
    std::vector<Item> keep;
    for (Item& it : chain_) {
        const bool on_path = (int64_t) it.ids.size() <= pl.resume && it.ids.size() <= prompt.size() &&
                             std::equal(it.ids.begin(), it.ids.end(), prompt.begin());
        if (on_path) keep.push_back(std::move(it));
        else dropped_.push_back(it.handle);
    }
    chain_ = std::move(keep);
    live_ok_ = false;   // until finish(): the session is in between

    if (cfg_.max_checkpoints <= 0 || cfg_.turn_token < 0) return pl;
    // turn: the last turn token in (resume, n - 1]
    int64_t turn_at = -1;
    for (int64_t i = n - 1; i > pl.resume; --i)
        if (prompt[(size_t) i] == cfg_.turn_token) { turn_at = i; break; }
    // root: a prompt read from 0, its first turn token in [1, turn_at), at least root_min in
    int64_t root_at = -1;
    if (pl.resume == 0 && cfg_.root_min > 0)
        for (int64_t i = 1; i < turn_at; ++i)
            if (prompt[(size_t) i] == cfg_.turn_token) {
                if (i >= cfg_.root_min) root_at = i;
                break;
            }
    auto have = [&](int64_t L) {
        for (const Item& it : chain_) if ((int64_t) it.ids.size() == L) return true;
        return false;
    };
    for (int64_t L : {root_at, turn_at})
        if (L > pl.resume && !have(L)) pl.save_at.push_back(L);
    pending_ = pl.save_at;
    return pl;
}

int PrefixCache::saved(int64_t L) {
    auto pit = std::find(pending_.begin(), pending_.end(), L);
    if (pit == pending_.end()) return -1;   // not a save point of this plan (or saved already)
    pending_.erase(pit);
    Item it;
    it.ids.assign(cur_.begin(), cur_.begin() + std::min<int64_t>(L, (int64_t) cur_.size()));
    it.used = ++clock_;
    it.handle = next_handle_++;
    const int h = it.handle;
    auto pos = std::lower_bound(chain_.begin(), chain_.end(), it.ids.size(),
                                [](const Item& a, size_t len) { return a.ids.size() < len; });
    chain_.insert(pos, std::move(it));
    while ((int) chain_.size() > std::max(cfg_.max_checkpoints, 0)) {
        std::vector<uint64_t> stamps;
        for (const Item& k : chain_) stamps.push_back(k.used);
        // the chain is sorted by length, so the root is item 0; with no room for root and leaf the OLDEST leaves
        // (conv_cache.hpp keeps its chain in insertion order, where index 0 is the oldest)
        size_t v = eviction_victim(stamps.data(), stamps.size(), cfg_.max_checkpoints);
        if (cfg_.max_checkpoints < 2)
            v = (size_t) (std::min_element(stamps.begin(), stamps.end()) - stamps.begin());
        dropped_.push_back(chain_[v].handle);
        chain_.erase(chain_.begin() + (std::ptrdiff_t) v);
    }
    return h;
}

void PrefixCache::finish(const std::vector<int32_t>& consumed, bool ok) {
    pending_.clear();
    const size_t base = cur_.empty() ? 0 : cur_.size() - 1;   // prompt[0, n - 1): what the read leaves in the state
    live_ok_ = ok && !consumed.empty() && consumed.size() >= base &&
               std::equal(cur_.begin(), cur_.begin() + (std::ptrdiff_t) base, consumed.begin());
    if (live_ok_) live_ = consumed;
    else live_.clear();
}

std::vector<int> PrefixCache::take_dropped() {
    std::vector<int> d;
    d.swap(dropped_);
    return d;
}

void PrefixCache::clear() {
    pending_.clear();
    for (const Item& it : chain_) dropped_.push_back(it.handle);
    chain_.clear();
    live_.clear();
    live_ok_ = false;
}

std::vector<int64_t> PrefixCache::lengths() const {
    std::vector<int64_t> v;
    for (const Item& it : chain_) v.push_back((int64_t) it.ids.size());
    return v;
}

}  // namespace abyss::host
