// metal/host/sampling.hpp - the sampler chain for abyss-metal, on the CPU (no Metal, no Apple headers).
//
//     penalties -> top_k -> top_p -> min_p -> temperature -> pick
//
// A port of the CUDA engine's sampler (include/strata/kernels/sampler.hpp, src/kernels/cuda/sampler.cu) on main,
// rule for rule, with the request rules of the CUDA engine's Qwen4 (qwen4exp) --serve path (src/program/generate.cpp,
// "per-request sampling for the verify window's head"), so a Metal request samples the way a CUDA request does:
//   - top_k 1..64 as given; 0 ("off") or wider means 64 (the CUDA kernel's widest shortlist; serve/server.py caps
//     top_k at 64 for the same reason)
//   - the shortlist is ordered by (penalised logit descending, token id ascending); NaN sorts below everything and
//     -0 ties with +0
//   - top_p cuts the shortlist in double arithmetic, then min_p keeps the prefix with logit >= head + log(min_p),
//     then temperature scales the survivors and ONE Philox 4x32-10 draw picks
//   - greedy (temperature <= 0) is the argmax of the penalised logits, ties to the lowest id
//   - the draw is philox(seed, counter): counter-based, so a token's draw depends on (seed, its index in the
//     answer) and not on how many draws came before.  That is what makes MTP on/off give the same answer.
//
// Builds on Linux and macOS with any C++17 compiler: metal/host/CMakeLists.txt, target abyss_host_tests.
#pragma once

#include <cstdint>
#include <string>

namespace abyss::host {

// The defaults are the qwen4exp request's: no temperature key is greedy, top_k 20, top_p off.
struct SamplingParams {
    float temperature = 0.0f;    // <= 0 means greedy (the argmax; the penalties still apply)
    int top_k = 20;
    float top_p = 1.0f;          // 1.0 disables
    float min_p = 0.0f;          // 0 disables; clamped to [0, 1]
    int min_keep = 1;            // top_p keeps at least this many
    int penalty_last_n = 0;      // 0 disables the penalties; the window is the TAIL of the history (at most
                                 // kPenaltyWindowCap, the CUDA engine's cap)
    float penalty_repeat = 1.0f;
    float penalty_freq = 0.0f;
    float penalty_present = 0.0f;
    uint64_t seed = 0;
};

constexpr int kTopKMax = 64;
constexpr int kPenaltyWindowCap = 4096;

/// True when `sample` takes the argmax path (temperature <= 0; penalties still apply there).
bool is_greedy(const SamplingParams& p);

/// The Philox 4x32-10 uniform in [0,1) the CUDA sampler draws with (24 bits, never 1.0).
float philox_uniform(uint64_t seed, uint64_t counter);

/// One token from one row of logits.
///   counter  the draw index: 0 for the first answer token of a request, +1 per emitted token
///   hist     the tokens before this pick, oldest first (prompt and answer so far); only the last
///            penalty_last_n are counted, ids outside [0, n_vocab) are ignored.  May be null when n_hist == 0.
int32_t sample(const float* logits, int n_vocab, const SamplingParams& p, uint64_t counter, const int32_t* hist,
               int n_hist);

/// MTP verify over a window of n_cols = n_drafts + 1 logits rows.
///   col_logits[i]  the logits after the last confirmed token (i == 0) or after draft i-1 (i >= 1)
///   counter0       the draw index of row 0
///   hist           the history before row 0's pick (it ends with the last confirmed token)
/// Row i is sampled with counter0 + i and the history extended by drafts[0..i).  While the pick equals the draft,
/// the next row is read; the first pick that differs (or the last row's pick) ends the window.
/// Writes the emitted tokens to `out` (room for n_cols) and returns their count, which is accepted drafts + 1.
/// Every emitted token is exactly what `sample` gives token by token for the same answer - so the answer does not
/// depend on whether or how far the engine drafted.
int verify_chain(const float* const* col_logits, int n_cols, int n_vocab, const int32_t* drafts, int n_drafts,
                 const SamplingParams& p, uint64_t counter0, const int32_t* hist, int n_hist, int32_t* out);

/// The sampler keys of one --serve request line (key=value words; other words are ignored), spelled as
/// serve/server.py sends them: temperature top_p top_k min_p penalty_repeat penalty_freq penalty_present
/// penalty_last_n seed (the qwen4exp parser's spelling and number parsing).  Other key=value words are left to
/// the caller.  Starts from the defaults.  seed=0 or no seed means "pick one": `seed_given` reports false and
/// `seed` stays 0 - call `request_seed`.
SamplingParams parse_keys(const std::string& line, bool* seed_given = nullptr);

/// The seed of a request without one.  The qwen4exp path takes a clock reading; this mixes the clock with a
/// per-process count (as the CUDA engine's request_seed does) so two requests in one clock tick differ.  Never 0.
uint64_t request_seed(uint64_t& count, uint64_t now);

}  // namespace abyss::host
