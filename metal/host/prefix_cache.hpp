// metal/host/prefix_cache.hpp - the conversation cache's bookkeeping for --serve: where a request resumes its
// prompt, which checkpoints to save while reading it, which to drop.  No GPU: the engine owns the saved state
// (by handle) and does the copies; this decides.  A port of the CUDA engine's qwen4exp rules (generate.cpp,
// "the conversation cache"; include/strata/program/conv_cache.hpp).
//
// THE MODEL.  The positional cells (K, V, indexer K, pooled) are one arena holding one branch of history: a request
// rewrites every cell from where it resumes.  The state that does not live at a position - for abyss-metal the
// GDN ssm and conv states and the PLE ring - is what a checkpoint copies.  So:
//   * `live` is what the session consumed in the last request (its prompt and every answer token it fed back).
//     A prompt that starts with all of it continues with no copy at all.
//   * a checkpoint is the non-positional state after tokens [0, L).  A prompt that starts with those L tokens
//     restores it and reads from L.
//   * a request keeps only the checkpoints that are prefixes of its own prompt and no longer than where it resumes
//     (any other one's cells are being overwritten), so the kept ones always form a CHAIN, each a prefix of the next.
//   * resuming is at most n - 1 for a prompt of n tokens: the last prompt token always goes through the head, and
//     the GDN recurrence cannot be stepped back.
//
// WHERE CHECKPOINTS ARE SAVED, while reading the prompt:
//   * turn:  before the prompt's last turn token (<|im_start|>) past the resume point - the next request of the same
//            chat renders this history again (but not always this turn's header or its thinking), so it resumes here
//   * root:  for a prompt read from 0, before its FIRST turn token if that is at least `root_min` tokens in - the
//            end of the system prompt (with tools), which every new chat of the same client shares.  Pinned.
// (The CUDA engine's every-16K points are left out: abyss-metal's context is 8K.)
//
// RETENTION: at most `max_checkpoints`; past that, the root (the shortest) is pinned and the least recently used of
// the rest leaves.  Below 2 slots the pin is off and the oldest leaves (conv_cache.hpp's eviction_victim).
#pragma once

#include <cstdint>
#include <vector>

namespace abyss::host {

struct PrefixCacheConfig {
    int max_checkpoints = 6;      // 0 turns the cache off: every request reads from 0 (live too, as the CUDA engine's
                                  // --prompt-cache 0)
    int32_t turn_token = 248045;  // Qwen's <|im_start|>
    int64_t root_min = 2048;      // a system prompt shorter than this is cheaper to read again than to keep
};

class PrefixCache {
public:
    static constexpr int kFresh = -1;   // Plan::from: zero the state, read from 0
    static constexpr int kLive = -2;    // Plan::from: the session already holds the state after [0, resume)

    struct Plan {
        int64_t resume = 0;             // tokens [0, resume) are reused; read [resume, n - 1), then the head at n - 1
        int from = kFresh;              // kFresh, kLive, or the handle of the checkpoint to restore
        std::vector<int64_t> save_at;   // ascending, each in (resume, n - 1]: save the state after [0, L) there
    };

    explicit PrefixCache(PrefixCacheConfig cfg = PrefixCacheConfig()) : cfg_(cfg) {}

    /// A new request with this prompt (n >= 1 tokens).  Drops the checkpoints that are off its path (collect their
    /// handles with take_dropped() and free them) and invalidates live until finish().
    Plan begin(const std::vector<int32_t>& prompt);

    /// The engine saved the state after prompt[0, L), L one of the last plan's save_at (each once).  Returns the new
    /// handle, or -1 for an L that is not a pending save point (nothing is recorded; free what you saved).  May
    /// evict - the new one too: take_dropped() again afterwards.
    int saved(int64_t L);

    /// The request is over.  `consumed`: EXACTLY the tokens the non-positional state has stepped through, oldest
    /// first - prompt[0, n - 1) after the read, then prompt[n - 1] and each answer token as the model consumes them
    /// (with MTP: the tokens of the committed windows; never a rejected draft, never the last emitted token, which
    /// has not been fed).  It must start with prompt[0, n - 1); anything else, or ok = false (an error, a read
    /// cancelled part way), leaves live invalid.  The checkpoints saved so far stay valid either way.
    /// A request abandoned without finish() also leaves live invalid (begin() turned it off).
    void finish(const std::vector<int32_t>& consumed, bool ok);

    /// Handles the engine should free now (dropped by begin() or evicted by saved()); clears the list.
    std::vector<int> take_dropped();

    /// Forget everything (a model or setting change that makes the saved states wrong).  take_dropped() lists all.
    /// Only between requests (after finish(), before begin()).  If restoring the plan's checkpoint fails, call
    /// clear() and begin() again: the new plan reads from 0.
    void clear();

    // for tests and logs
    int size() const { return (int) chain_.size(); }
    std::vector<int64_t> lengths() const;
    bool live_ok() const { return live_ok_; }

private:
    struct Item { std::vector<int32_t> ids; uint64_t used = 0; int handle = 0; };
    PrefixCacheConfig cfg_;
    std::vector<Item> chain_;            // sorted by length: each a prefix of the next
    std::vector<int32_t> live_, cur_;
    std::vector<int64_t> pending_;      // the last plan's save points not saved yet
    bool live_ok_ = false;
    uint64_t clock_ = 0;
    int next_handle_ = 0;
    std::vector<int> dropped_;
};

/// conv_cache.hpp's eviction_victim: the index in `stamps` (the chain's last-use stamps, root first) to drop once
/// the chain holds more than `cap` items.
size_t eviction_victim(const uint64_t* stamps, size_t n, int64_t cap);

}  // namespace abyss::host
