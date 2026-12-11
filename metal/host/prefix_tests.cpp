// metal/host/prefix_tests.cpp - PrefixCache's tests, part of abyss_host_tests.
//
// Two kinds: hand-written scenarios (what a chat client does), and a simulated engine that follows every plan to the
// letter over thousands of random requests and checks the one thing that matters - after reading a prompt, the
// non-positional state is exactly the state of prompt[0, n - 1) and the positional cells hold prompt[0, n - 1) -
// plus that every kept checkpoint still matches the cells under it.
#include "prefix_cache.hpp"

#include <algorithm>
#include <cstdio>
#include <map>
#include <random>
#include <vector>

using namespace abyss::host;

namespace {
int pass_ = 0, fail_ = 0;
#define PCHECK(cond, ...)                                                  \
    do {                                                                   \
        if (cond) ++pass_;                                                 \
        else { ++fail_; std::printf("FAIL %s:%d: ", __FILE__, __LINE__);  \
               std::printf(__VA_ARGS__); std::printf("\n"); }              \
    } while (0)

constexpr int32_t TT = 248045;   // the turn token

std::vector<int32_t> seq(std::mt19937_64& rng, int n) {   // ordinary tokens, never the turn token
    std::vector<int32_t> v(n);
    for (auto& x : v) x = (int32_t) (rng() % 1000);
    return v;
}
void add(std::vector<int32_t>& a, const std::vector<int32_t>& b) { a.insert(a.end(), b.begin(), b.end()); }

// A simulated engine: the positional cells and the non-positional state (the token list it has consumed).
struct Sim {
    PrefixCache pc;
    std::vector<int32_t> cells = std::vector<int32_t>(20000, -1);
    std::vector<int32_t> state;
    std::map<int, std::vector<int32_t>> ck;   // handle -> saved state
    int64_t reused = 0, read = 0;
    explicit Sim(PrefixCacheConfig c) : pc(c) {}
    void free_dropped() {
        for (int h : pc.take_dropped()) {
            PCHECK(ck.count(h) == 1, "dropped handle %d unknown or freed twice", h);
            ck.erase(h);
        }
    }
    // one request; fail_at >= 0: the read stops there (an error); returns the plan
    PrefixCache::Plan run(const std::vector<int32_t>& prompt, const std::vector<int32_t>& answer, std::mt19937_64& rng,
                          int64_t fail_at = -1) {
        const int64_t n = (int64_t) prompt.size();
        PrefixCache::Plan pl = pc.begin(prompt);
        free_dropped();
        PCHECK(pl.resume <= n - 1, "resume %lld past n - 1 (%lld)", (long long) pl.resume, (long long) n - 1);
        if (pl.from == PrefixCache::kFresh) {
            PCHECK(pl.resume == 0, "fresh with resume %lld", (long long) pl.resume);
            state.clear();
        } else if (pl.from == PrefixCache::kLive) {
            PCHECK((int64_t) state.size() == pl.resume, "live: state %zu, resume %lld", state.size(), (long long) pl.resume);
        } else {
            PCHECK(ck.count(pl.from) == 1, "restore from an unknown handle %d", pl.from);
            state = ck[pl.from];
            PCHECK((int64_t) state.size() == pl.resume, "checkpoint size %zu, resume %lld", state.size(), (long long) pl.resume);
        }
        PCHECK(std::is_sorted(pl.save_at.begin(), pl.save_at.end()), "save_at not ascending");
        for (int64_t L : pl.save_at) PCHECK(L > pl.resume && L <= n - 1, "save_at %lld outside (resume, n-1]", (long long) L);
        reused += pl.resume;
        size_t si = 0;
        for (int64_t p = pl.resume; p < n - 1; ++p) {
            if (fail_at >= 0 && p >= fail_at) {   // an error mid-read: cells and state are partial
                pc.finish(state, false);
                return pl;
            }
            cells[(size_t) p] = prompt[(size_t) p];
            state.push_back(prompt[(size_t) p]);
            ++read;
            while (si < pl.save_at.size() && pl.save_at[si] == p + 1) {
                const int h = pc.saved(p + 1);
                PCHECK(ck.count(h) == 0, "handle %d reused", h);
                ck[h] = state;
                free_dropped();
                ++si;
            }
        }
        PCHECK(si == pl.save_at.size(), "a save point was never reached");
        // THE CHECK: the state and the cells are prompt[0, n - 1)
        const std::vector<int32_t> want(prompt.begin(), prompt.end() - 1);
        PCHECK(state == want, "state after the read is not prompt[0, n-1) (resume %lld, from %d)", (long long) pl.resume, pl.from);
        PCHECK(std::equal(want.begin(), want.end(), cells.begin()), "cells after the read are not prompt[0, n-1)");
        // the head at n - 1, then the answer: every token but the last is fed back; MTP may write past the end
        cells[(size_t) n - 1] = prompt[(size_t) n - 1];
        state.push_back(prompt[(size_t) n - 1]);
        for (size_t i = 0; i + 1 < answer.size(); ++i) {
            cells[(size_t) (n + (int64_t) i)] = answer[i];
            state.push_back(answer[i]);
        }
        for (int k = 0; k < 3; ++k) cells[state.size() + (size_t) k] = (int32_t) (5000 + rng() % 100);   // rejected drafts
        pc.finish(state, true);
        // every kept checkpoint still matches the cells under it
        for (auto& [h, st] : ck)
            PCHECK(std::equal(st.begin(), st.end(), cells.begin()), "checkpoint %d no longer matches its cells", h);
        PCHECK((int) ck.size() == pc.size(), "engine holds %zu checkpoints, the cache %d", ck.size(), pc.size());
        return pl;
    }
};

std::vector<int32_t> header(std::mt19937_64& rng) { std::vector<int32_t> h{TT}; add(h, seq(rng, 3)); return h; }

void scenarios() {
    std::mt19937_64 rng(1);
    PrefixCacheConfig cfg;
    Sim s(cfg);
    // a 3000-token system prompt, a user turn, the assistant header
    std::vector<int32_t> sys{TT};
    add(sys, seq(rng, 2999));
    std::vector<int32_t> p1 = sys;
    add(p1, header(rng)); add(p1, seq(rng, 200));
    const int64_t turn1 = (int64_t) p1.size();
    add(p1, header(rng));
    auto ans1 = seq(rng, 100);
    auto pl = s.run(p1, ans1, rng);
    PCHECK(pl.from == PrefixCache::kFresh && pl.save_at == (std::vector<int64_t>{3000, turn1}),
           "first request: save at the system prompt's end and the last turn");
    // turn 2: the client renders turn 1's answer differently (no thinking), so live does not match: the turn checkpoint does
    std::vector<int32_t> p2(p1.begin(), p1.begin() + turn1);
    add(p2, header(rng)); add(p2, seq(rng, 80));   // the assistant's turn as rendered
    add(p2, header(rng)); add(p2, seq(rng, 50));   // the new user turn
    const int64_t turn2 = (int64_t) p2.size();
    add(p2, header(rng));
    pl = s.run(p2, seq(rng, 60), rng);
    PCHECK(pl.resume == turn1 && pl.from >= 0, "turn 2 resumes at turn 1's checkpoint (got %lld)", (long long) pl.resume);
    PCHECK(pl.save_at == (std::vector<int64_t>{turn2}), "turn 2 saves its own turn point only");
    // the same prompt again plus a continuation that starts with everything the session consumed: live, no copy
    std::vector<int32_t> p3 = s.state;
    add(p3, seq(rng, 5));
    pl = s.run(p3, seq(rng, 10), rng);
    PCHECK(pl.from == PrefixCache::kLive && pl.resume == (int64_t) p3.size() - 5, "a prompt extending live continues it");
    // exactly live (n == live.size()): resume must stay <= n - 1, so live is not usable; the turn checkpoint is
    std::vector<int32_t> p4 = s.state;
    pl = s.run(p4, seq(rng, 10), rng);
    PCHECK(pl.from != PrefixCache::kLive && pl.resume <= (int64_t) p4.size() - 1, "a prompt equal to live does not use it");
    // a new chat with the same system prompt: the root
    std::vector<int32_t> p5 = sys;
    add(p5, header(rng)); add(p5, seq(rng, 40)); add(p5, header(rng));
    pl = s.run(p5, seq(rng, 10), rng);
    PCHECK(pl.resume == 3000, "a new chat mounts the system prompt (got %lld)", (long long) pl.resume);
    // a different system prompt: from 0, everything dropped
    std::vector<int32_t> p6{TT};
    add(p6, seq(rng, 2500)); add(p6, header(rng)); add(p6, seq(rng, 10)); add(p6, header(rng));
    pl = s.run(p6, seq(rng, 10), rng);
    PCHECK(pl.from == PrefixCache::kFresh && s.pc.size() == 2, "a new system prompt reads from 0 (kept %d)", s.pc.size());
    // a short system prompt (< root_min): no root
    Sim t(cfg);
    std::vector<int32_t> q{TT};
    add(q, seq(rng, 500)); add(q, header(rng)); add(q, seq(rng, 10));
    const int64_t qt = (int64_t) q.size();
    add(q, header(rng));
    pl = t.run(q, seq(rng, 5), rng);
    PCHECK(pl.save_at == (std::vector<int64_t>{qt}), "a short system prompt gets no root");
    // a failed read: live is off, the next identical prompt restores the checkpoint saved before the failure
    Sim u(cfg);
    u.run(p1, ans1, rng, 3100);   // after the root (3000), before the turn point
    PCHECK(!u.pc.live_ok() && u.pc.size() == 1, "a failed read keeps its checkpoints (%d) and drops live", u.pc.size());
    pl = u.run(p1, ans1, rng);
    PCHECK(pl.resume == 3000, "after a failure the root is used (got %lld)", (long long) pl.resume);
    // the cache off: no saves, live still used
    PrefixCacheConfig off;
    off.max_checkpoints = 0;
    Sim v(off);
    pl = v.run(p1, ans1, rng);
    PCHECK(pl.save_at.empty() && v.pc.size() == 0, "max_checkpoints 0 saves nothing");
}

void retention() {
    // the root is pinned, the rest leaves by least recent use
    std::mt19937_64 rng(2);
    PrefixCacheConfig cfg;
    cfg.max_checkpoints = 3;
    Sim s(cfg);
    std::vector<int32_t> conv{TT};
    add(conv, seq(rng, 2999));
    for (int turn = 0; turn < 8; ++turn) {
        add(conv, header(rng)); add(conv, seq(rng, 30));
        std::vector<int32_t> p = conv;
        add(p, header(rng));
        s.run(p, seq(rng, 10), rng);
        add(conv, header(rng)); add(conv, seq(rng, 9));   // the answer, rendered
    }
    auto L = s.pc.lengths();
    PCHECK(s.pc.size() == 3 && L[0] == 3000, "after 8 turns: 3 kept with the root first (root %lld)", (long long) L[0]);
    const uint64_t st[] = {1, 9, 3, 5};
    PCHECK(eviction_victim(st, 4, 3) == 2, "the least recent non-root leaves");
    PCHECK(eviction_victim(st, 4, 1) == 0, "below 2 slots the pin is off");
}

void contracts() {
    std::mt19937_64 rng(4);
    PrefixCacheConfig cfg;
    cfg.max_checkpoints = 3;
    cfg.root_min = 100;
    // LRU: mounting an older checkpoint is a use, so the NEWER untouched one leaves first
    {
        Sim s(cfg);
        std::vector<int32_t> sys{TT};
        add(sys, seq(rng, 199));
        std::vector<int32_t> a = sys;                  // chat A: root 200, turn point ta
        add(a, header(rng)); add(a, seq(rng, 30));
        const int64_t ta = (int64_t) a.size();
        add(a, header(rng));
        s.run(a, seq(rng, 5), rng);                    // saves 200, ta
        std::vector<int32_t> a2(a.begin(), a.begin() + ta);
        add(a2, header(rng)); add(a2, seq(rng, 20));
        const int64_t tb = (int64_t) a2.size();
        add(a2, header(rng));
        s.run(a2, seq(rng, 5), rng);                   // resumes at ta, saves tb: chain 200, ta, tb (full)
        PCHECK(s.pc.lengths() == (std::vector<int64_t>{200, ta, tb}), "chain before the mount");
        std::vector<int32_t> a3(a.begin(), a.begin() + ta); // back to ta (drops tb: past resume) ...
        add(a3, header(rng)); add(a3, seq(rng, 7));
        const int64_t tc = (int64_t) a3.size();
        add(a3, header(rng));
        auto pl = s.run(a3, seq(rng, 5), rng);
        PCHECK(pl.resume == ta && s.pc.lengths() == (std::vector<int64_t>{200, ta, tc}),
               "mounting ta keeps it; the branch past it is dropped");
    }
    {
        // (Whether a mount counts as a use cannot change an eviction here: the kept items are prefixes of the prompt
        // no longer than resume, so the mounted one is always the longest and newest.  It is kept for parity with the
        // CUDA engine.)  Root and turn from one read:
        PrefixCacheConfig c2 = cfg;
        c2.root_min = 10;
        PrefixCache pc(c2);
        std::vector<int32_t> pr{TT}; add(pr, seq(rng, 19));          // root at 20
        add(pr, {TT}); add(pr, seq(rng, 9));                         // turn at 30
        add(pr, {TT}); add(pr, seq(rng, 3));
        auto pl = pc.begin(pr);
        for (int64_t L : pl.save_at) pc.saved(L);
        pc.finish(std::vector<int32_t>(pr.begin(), pr.end() - 1), true);
        PCHECK(pc.lengths() == (std::vector<int64_t>{20, 30}), "root and turn saved (%d)", pc.size());
    }
    // a request abandoned without finish(): live is off
    {
        PrefixCache pc(cfg);
        std::vector<int32_t> pr = seq(rng, 50);
        pc.begin(pr);
        pc.finish(std::vector<int32_t>(pr.begin(), pr.end() - 1), true);
        PCHECK(pc.live_ok(), "live after a finished request");
        std::vector<int32_t> pr2 = pr; add(pr2, seq(rng, 5));
        auto pl = pc.begin(pr2);
        PCHECK(pl.from == PrefixCache::kLive, "an extending prompt uses live");
        std::vector<int32_t> pr3 = pr2; add(pr3, seq(rng, 5));
        pl = pc.begin(pr3);   // the previous request never called finish()
        PCHECK(pl.from != PrefixCache::kLive, "live must be off after an abandoned request");
        pc.finish({}, false);
    }
    // finish() checks consumed: it must start with prompt[0, n - 1)
    {
        PrefixCache pc(cfg);
        std::vector<int32_t> pr = seq(rng, 40);
        pc.begin(pr);
        std::vector<int32_t> bad(pr.begin(), pr.end() - 2);   // one short: the state would be behind
        pc.finish(bad, true);
        PCHECK(!pc.live_ok(), "consumed shorter than prompt[0, n-1) must not become live");
        pc.begin(pr);
        std::vector<int32_t> wrong(pr.begin(), pr.end());
        wrong[3] ^= 1;
        pc.finish(wrong, true);
        PCHECK(!pc.live_ok(), "consumed that differs from the prompt must not become live");
    }
    // saved() only for the plan's pending save points, each once
    {
        PrefixCache pc(cfg);
        std::vector<int32_t> pr{TT}; add(pr, seq(rng, 150)); add(pr, {TT}); add(pr, seq(rng, 20)); add(pr, {TT}); add(pr, seq(rng, 2));
        auto pl = pc.begin(pr);
        PCHECK(pl.save_at.size() == 2, "two save points (%zu)", pl.save_at.size());
        PCHECK(pc.saved(7) == -1, "an L that is not a save point is refused");
        PCHECK(pc.saved(pl.save_at[0]) >= 0 && pc.saved(pl.save_at[0]) == -1, "a save point is taken once");
        PCHECK(pc.size() == 1, "nothing recorded for refused saves (%d)", pc.size());
        pc.finish(std::vector<int32_t>(pr.begin(), pr.end() - 1), true);
        // clear() between requests: everything dropped, live off
        pc.take_dropped();
        pc.clear();
        PCHECK(pc.size() == 0 && !pc.live_ok() && pc.take_dropped().size() == 1, "clear() drops all and live");
    }
    // the cache off: no saves and no live (as --prompt-cache 0)
    {
        PrefixCacheConfig off;
        off.max_checkpoints = 0;
        PrefixCache pc(off);
        std::vector<int32_t> pr = seq(rng, 30);
        pc.begin(pr);
        pc.finish(std::vector<int32_t>(pr.begin(), pr.end() - 1), true);
        std::vector<int32_t> pr2 = pr; add(pr2, seq(rng, 3));
        auto pl = pc.begin(pr2);
        PCHECK(pl.from == PrefixCache::kFresh && pl.resume == 0, "max_checkpoints 0 reads every prompt from 0");
    }
    // root only for a prompt read from 0
    {
        PrefixCacheConfig c3;
        c3.root_min = 10;
        PrefixCache pc(c3);
        std::vector<int32_t> pr = seq(rng, 30);
        pc.begin(pr);
        pc.finish(std::vector<int32_t>(pr.begin(), pr.end() - 1), true);
        std::vector<int32_t> pr2 = pr;
        add(pr2, {TT}); add(pr2, seq(rng, 20)); add(pr2, {TT}); add(pr2, seq(rng, 20)); add(pr2, {TT}); add(pr2, seq(rng, 2));
        auto pl = pc.begin(pr2);
        PCHECK(pl.from == PrefixCache::kLive && pl.save_at.size() == 1, "resumed past 0: the turn point only, no root (%zu)",
               pl.save_at.size());
    }
}

void random_sim() {
    // thousands of requests: chats that grow, regenerate, branch, restart, share system prompts, fail mid-read
    std::mt19937_64 rng(3);
    for (int cap : {1, 2, 3, 6}) {
        PrefixCacheConfig cfg;
        cfg.max_checkpoints = cap;
        cfg.root_min = 300;
        Sim s(cfg);
        std::vector<std::vector<int32_t>> systems;
        for (int i = 0; i < 3; ++i) { std::vector<int32_t> sp{TT}; add(sp, seq(rng, 100 + (int) (rng() % 600))); systems.push_back(sp); }
        std::vector<int32_t> conv = systems[0];
        for (int it = 0; it < 1500; ++it) {
            const int r = (int) (rng() % 10);
            if (r == 0) conv = systems[rng() % 3];                                    // a new chat
            else if (r == 1 && conv.size() > 50) conv.resize(conv.size() - rng() % 40);   // edit / regenerate
            else { add(conv, header(rng)); add(conv, seq(rng, 1 + (int) (rng() % 60))); }
            if (conv.size() > 9000) conv = systems[rng() % 3];
            std::vector<int32_t> p = conv;
            if (rng() % 3) add(p, header(rng));
            const int64_t fail = (rng() % 20 == 0) ? (int64_t) (rng() % p.size()) : -1;
            s.run(p, seq(rng, 1 + (int) (rng() % 30)), rng, fail);
            if (rng() % 2 == 0 && fail < 0) {   // the next prompt starts with what the session consumed (thinking kept)
                conv = s.state;
            }
        }
        std::printf("  prefix cache sim, cap %d: %lld tokens reused, %lld read\n", cap, (long long) s.reused,
                    (long long) s.read);
        PCHECK(s.reused > 0, "cap %d: nothing was ever reused", cap);
    }
}
}  // namespace

void run_prefix_cache_tests(int& pass, int& fail) {
    scenarios();
    retention();
    contracts();
    random_sim();
    pass += pass_;
    fail += fail_;
}
