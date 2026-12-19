// main.mm - abyss-metal: load, then one of
//   --tensors                                  the tensor table (name type dims bytes), sorted
//   --score --ids F --from C [--ref R] [--out O] [--rows W]   each position from C-1 on, scored against ref/*.top20
//   --gen N --ids F --from C [--runs K] [--toks T] [--sample "k=v ..."] [--seed-step] [--head H]
//                                              from the first C ids: md5 of the tokens, tok/s; greedy unless --sample
//                                              (serve's GEN keys, metal/host/sampling.hpp); --seed-step: run k with seed + k;
//                                              --head H: each run's first H tokens on a HEAD line
//   --serve                                    the server.py wire (READY / GEN / T / DONE / STOP / QUIT)
#include "forward.h"
#include "topk_score.h"
#include "sampling.hpp"
#include "prefix_cache.hpp"
#include "log.h"
#include "memfit.h"
#include "commit.h"

#include <CommonCrypto/CommonDigest.h>
#include <mach/mach_time.h>
#include <poll.h>
#include <sys/sysctl.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <mach/mach.h>
#include <csignal>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <memory>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <sstream>
#include <string>
#include <vector>

// ABYSS_MTP: the MTP drafts are on by default (the output is the same as token by token, and faster); ABYSS_MTP=0
// turns them off.  An MLX directory too since 0.2.6 (0.2.5 had them off there: its NC column kernels and the automatic
// switch, ABYSS_MTP_AUTO, now make them pay off; its MTP weights are loaded either way, so on costs no memory).
// explicit: the variable was set (a GGUF with no MTP block is then an error in --gen, a note otherwise)
static bool mtp_wanted(bool *explicit_ = nullptr) {
    const char *v = getenv("ABYSS_MTP");
    if (explicit_) *explicit_ = v != nullptr;
    return v ? atoi(v) != 0 : true;
}

using namespace abyss;

// ABYSS_PREFIX_MAX (serve's conversation cache): the checkpoints kept; below 1 is not valid (ABYSS_PREFIX=0 turns the
// cache off) - the default then, with a warning (once)
static int prefix_max() {
    const int def = abyss::host::PrefixCacheConfig{}.max_checkpoints;
    if (!getenv("ABYSS_PREFIX_MAX")) return def;
    const int v = atoi(getenv("ABYSS_PREFIX_MAX"));
    if (v >= 1) return v;
    static bool told = false;
    if (!told) fprintf(stderr, "abyss-metal: ABYSS_PREFIX_MAX=%s is not valid (at least 1; ABYSS_PREFIX=0 turns the cache off): %d used\n",
                       getenv("ABYSS_PREFIX_MAX"), def);
    told = true;
    return def;
}
// ABYSS_PREFILL_SMALL (gemm prefill): a read of fewer tokens than this goes through the gemv path; 0 turns it off (the
// gemm path for every read: the GEMM md5s, the gemm promises); below 0 is not valid - the default then (once)
static constexpr int PREFILL_SMALL_DEF = 32;
static int prefill_small() {
    const char *v = getenv("ABYSS_PREFILL_SMALL");
    if (!v) return PREFILL_SMALL_DEF;
    char *end = nullptr;
    const long n = strtol(v, &end, 10);
    if (end != v && *end == 0 && n >= 0) return (int) std::min<long>(n, 1 << 20);
    static bool told = false;
    if (!told) fprintf(stderr, "abyss-metal: ABYSS_PREFILL_SMALL=%s is not valid (a token count, 0: off): %d used\n", v,
                       PREFILL_SMALL_DEF);
    told = true;
    return PREFILL_SMALL_DEF;
}
static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// the host clock in seconds on the time base of MTLCommandBuffer.GPUStartTime (mach_absolute_time)
static double host_s() {
    static mach_timebase_info_data_t tb = [] {
        mach_timebase_info_data_t t;
        mach_timebase_info(&t);
        return t;
    }();
    return (double) mach_absolute_time() * tb.numer / tb.denom / 1e9;
}

static std::string md5_of(const std::vector<int32_t> &t) {
    std::string s;
    for (size_t i = 0; i < t.size(); ++i) s += (i ? "," : "") + std::to_string(t[i]);
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    unsigned char d[CC_MD5_DIGEST_LENGTH];
    CC_MD5(s.data(), (CC_LONG) s.size(), d);
#pragma clang diagnostic pop
    char hex[33];
    for (int i = 0; i < 16; ++i) snprintf(hex + 2 * i, 3, "%02x", d[i]);
    return hex;
}

struct Runner {
    Mtl *m;
    Model *md;
    Engine *e;
    int prefill_chunk = 32;   // positions a command buffer while no logits are needed
    // a short read through the gemv path even with ubatches: a read of fewer than small_n tokens (ABYSS_PREFILL_SMALL,
    // 0: never).  The GEMM's fixed cost - the small-M dense GEMMs, about 90 ms at T = 3 on an M3 Max - is past the
    // gemv's per-position cost below it (docs/metal/PREFILL_GEMM.ja.md)
    int small_n = prefill_small();
    bool small_read = false;   // the last read_prompt() went through the gemv path for it
    // batch prefill: positions through encode() prefill_nc columns at a time (the shared weights read once for the
    // columns, the experts as their union); ABYSS_PREFILL_NC=1 is a position at a time
    int prefill_nc = getenv("ABYSS_PREFILL_NC") ? std::max(1, std::min(8, atoi(getenv("ABYSS_PREFILL_NC")))) : 8;
    // the columns for the next step of the prefill: the widest kernel count (8, 4, 3, 2) not past the rest
    int step_nc(int rest) const {
        const int w = std::min(rest, prefill_nc);
        return w >= 8 ? 8 : w >= 4 ? 4 : w;
    }
    double gpu_dec_ms = 0;    // the last generate()'s GPU time over the decoded tokens after the first
    // MTP 段 4: where the time of a unit (a token, or an MTP iteration) goes, summed over the units after the first
    //   enc   the CPU encoding (and committing) the unit's command buffer(s)
    //   wait  the CPU blocked in waitUntilCompleted
    //   gpu   the GPU busy (GPUEndTime - GPUStartTime, every buffer of the unit)
    //   gap   the GPU idle in front of the unit (its first buffer's start - the last buffer's end)
    //   wake  the last buffer's end -> the CPU running again
    // ABYSS_MTP_CHAIN (measurement): each iteration's q and its chained drafts (for hist[q + 2 ..]), the tokens emitted
    struct ChainIt { int q, d[3]; };
    std::vector<ChainIt> chain_it;
    std::vector<int32_t> chain_out;
    // the drafts against the tokens emitted: draft j's hits given drafts 1 .. j - 1 hit, and the mean accepted length
    // with N drafts (the leading hits, at most N); n0: the prompt's length (chain_out[0] is the token at n0)
    void chain_print(int n0) const {
        if (chain_it.empty()) return;
        int n[3] = {0, 0, 0}, a[3] = {0, 0, 0}, nl = 0;
        double len[3] = {0, 0, 0};
        const int nd = chain_it[0].d[2] >= 0 ? 3 : 2;
        for (const ChainIt &c : chain_it) {
            if (c.q + 1 + nd - n0 >= (int) chain_out.size()) continue;   // drafts past the tokens emitted
            ++nl;
            int lead = 0;
            for (int j = 0; j < nd; ++j) {
                if (lead < j) break;
                ++n[j];
                if (c.d[j] == chain_out[c.q + 2 + j - n0]) {   // draft j: the token at q + 2 + j
                    ++a[j];
                    ++lead;
                }
            }
            for (int k = 0; k < nd; ++k) len[k] += std::min(lead, k + 1);
        }
        printf("CHAIN iters %d", nl);
        for (int j = 0; j < nd; ++j) printf(" d%d %d/%d (%.3f)", j + 1, a[j], n[j], n[j] ? (double) a[j] / n[j] : 0.0);
        printf(" meanlen");
        for (int k = 0; k < nd; ++k) printf(" N%d %.3f", k + 1, nl ? len[k] / nl : 0.0);
        printf("\n");
    }
    // pgate (ABYSS_PLE=host with MTP): the verify buffer's start after the draft's end (pg: each iteration's, for p50 /
    // p99); since 手順 3 the host's rows are waited for at the verify's PLE layer, not here (ple_late)
    // ple_late (ABYSS_PLE=host, 手順 3): the host opening a buffer's PLE gate after the GPU's end of the buffer whose
    // token it needed (ms; the GPU waits only for what the embed and the layers before the PLE layer do not cover)
    struct Tm { int n = 0; double enc = 0, wait = 0, gpu = 0, gap = 0, wake = 0, draft = 0, verify = 0, pgate = 0;
                std::vector<double> pg, pl; };
    Tm tm;
    // ABYSS_PLE=host (手順 3): how the host learns that the buffer giving the next token is done, to write the next
    // buffer's rows and open its PLE gate.  ABYSS_PLE_WAKE=spin (default): poll the event, after 64 polls sleeping
    // ABYSS_PLE_SLEEP_US (default 20) between them; =listener: an MTLSharedEventListener block writes and opens
    // (greedy without MTP; the sampled decode and MTP keep spin, their host work being on this thread anyway)
    int ple_wake = 0, ple_sleep_us = 20;
    // ABYSS_WAIT (5a): how the decode waits for a buffer it needs.  spin (default): poll its event like ple_spin, then
    // waitUntilCompleted (which then returns at once); block: waitUntilCompleted alone, the thread sleeping (it woke late,
    // 1-5 ms, in most MLX runs without host PLE, the GGUF path spinning already).  The GPU's work is the same either way
    // (GGUF without MTP too: block was 3.7% slower there at gen 256 with Chrome open, the PLE gate's wait taking its late
    // wake, OMLX_COMPARE 15.3)
    bool wait_spin = true;
    MTLSharedEventListener *ple_lis = nil;
    void ple_wake_init() {
        if (const char *w = getenv("ABYSS_PLE_WAKE"); w && !strcmp(w, "listener")) ple_wake = 1;
        if (const char *u = getenv("ABYSS_PLE_SLEEP_US"); u && *u) ple_sleep_us = std::max(0, atoi(u));
        if (const char *w = getenv("ABYSS_WAIT"); w && !strcmp(w, "block")) wait_spin = false;
        if (ple_wake == 1 && !ple_lis) {
            dispatch_queue_t q = dispatch_queue_create(
                "abyss.ple", dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0));
            ple_lis = [[MTLSharedEventListener alloc] initWithDispatchQueue:q];
        }
    }
    // spin: until the GPU signalled v (or cb ended, an error)
    void ple_spin(uint64_t v, id<MTLCommandBuffer> cb) {
        for (int k = 0; !e->done(v); ++k) {
            if (cb.status >= MTLCommandBufferStatusCompleted) break;
            if (k > 64) usleep(ple_sleep_us);
        }
    }
    // ABYSS_TIME_TRACE=<file>: generate() appends one line per decoded token n (n >= 1) at the end of each run - the host
    // time, gap, wake, GPU time and step (ms), the process's major and minor page faults and the system's page-ins since
    // the last token, then on mach_absolute_time in seconds: t1 CB n's GPUEndTime, t2 its completed handler called, t3 the
    // host back from the wait, t4 the host opened CB n + 1's gate (sampled: the token's; ABYSS_PLE=host greedy: the PLE layer's; else 0), CB n + 1 committed, t5 CB n + 1's
    // GPUStartTime (0: none).  A stall is t5 - t1 > 50 ms; t2 - t1 long there is the completion's delay in macOS (the
    // GPU done, the handler late), t3 - t2 the host thread waking late, t5 - t4 the next buffer starting late.  Off: no
    // handler is added and nothing is timed; the buffers' work is the same either way
    FILE *trace_f = nullptr;
    long trace_maj = 0, trace_min = 0;
    uint64_t trace_pin = 0;
    struct TraceRow {
        int t;
        double hw, gap, wake, gpu, step;
        long maj, min;
        uint64_t pin;
        double t1, t3, t4, gstart;
    };
    std::vector<TraceRow> trace_rows;
    std::shared_ptr<std::vector<std::atomic<double>>> trace_ch;   // t2 by token, set on Metal's completion thread
    std::vector<double> trace_commit;                              // CB t committed
    static uint64_t sys_pageins() {   // the whole system's page-ins so far (vm_stat's Pageins)
        vm_statistics64_data_t vs{};
        mach_msg_type_number_t n = HOST_VM_INFO64_COUNT;
        return host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t) &vs, &n) == KERN_SUCCESS ? vs.pageins : 0;
    }
    void trace_write() {   // the run's rows; t5 is the next row's GPUStartTime
        for (size_t i = 0; i < trace_rows.size(); ++i) {
            const TraceRow &r = trace_rows[i];
            std::atomic<double> &a = (*trace_ch)[r.t];
            for (int k = 0; k < 200 && a.load() == 0; ++k) usleep(1000);   // the last buffers' handlers may still be running
            const double t5 = i + 1 < trace_rows.size() && trace_rows[i + 1].t == r.t + 1 ? trace_rows[i + 1].gstart : 0;
            fprintf(trace_f, "%d %.6f %.3f %.3f %.3f %.3f %ld %ld %llu %.6f %.6f %.6f %.6f %.6f %.6f\n", r.t, r.hw, r.gap,
                    r.wake, r.gpu, r.step, r.maj, r.min, (unsigned long long) r.pin, r.t1, a.load(), r.t3, r.t4,
                    r.t + 1 < (int) trace_commit.size() ? trace_commit[r.t + 1] : 0, t5);
        }
        fflush(trace_f);
        trace_rows.clear();
    }
    void tm_print(const char *what, double dec_ms) const {
        if (tm.n == 0) return;
        const double k = 1.0 / tm.n;
        printf("TIME %s n %d wall %.3f enc %.3f wait %.3f gpu %.3f gap %.3f wake %.3f", what, tm.n, dec_ms * k, tm.enc * k,
               tm.wait * k, tm.gpu * k, tm.gap * k, tm.wake * k);
        if (tm.draft > 0) printf(" draft %.3f verify %.3f", tm.draft * k, tm.verify * k);
        if (!tm.pl.empty()) {
            std::vector<double> v = tm.pl;
            std::sort(v.begin(), v.end());
            double sum = 0;
            for (double x : v) sum += x;
            printf(" ple_late %.3f p50 %.3f p99 %.3f max %.3f", sum / v.size(), v[v.size() / 2],
                   v[std::min(v.size() - 1, v.size() * 99 / 100)], v.back());
            if (e->pcache_) {
                const double hm = (double) (e->pcache_->hits + e->pcache_->misses);
                printf(" ple_hit %.3f", hm > 0 ? e->pcache_->hits / hm : 0.0);
            }
        }
        if (!tm.pg.empty()) {
            std::vector<double> v = tm.pg;
            std::sort(v.begin(), v.end());
            printf(" pgate %.3f p50 %.3f p99 %.3f", tm.pgate * k, v[v.size() / 2], v[std::min(v.size() - 1, v.size() * 99 / 100)]);
        }
        printf(" ms/unit\n");
    }

    // ABYSS_PROFILE: decode tokens [prof_a, prof_b) summed by key
    int prof_a = 2, prof_b = 18, prof_n = 0;
    struct Agg { double calls = 0, ns = 0, bytes = 0; size_t order = 0; };
    std::map<std::string, Agg> prof;
    double prof_kernel_ns = 0, prof_gap_ns = 0, prof_span_ns = 0, prof_cb_ms = 0;
    void prof_add(int slot, double cb_ms) {
        Engine::ProfOut o;
        if (!e->prof_take(slot, o) || o.t.empty()) return;
        const size_t n = o.recs.size();
        for (size_t i = 0; i < n; ++i) {
            const double ns = (double) (o.t[2 * i + 1] - o.t[2 * i]);
            Agg &a = prof[o.recs[i].key];
            if (a.calls == 0 && a.ns == 0) a.order = prof.size();
            a.calls += 1;
            a.ns += ns;
            a.bytes += o.recs[i].bytes;
            prof_kernel_ns += ns;
            if (i + 1 < n) prof_gap_ns += (double) o.t[2 * i + 2] - (double) o.t[2 * i + 1];
        }
        prof_span_ns += (double) (o.t[2 * n - 1] - o.t[0]);
        prof_cb_ms += cb_ms;
        ++prof_n;
    }
    void prof_print(int run) {
        if (prof_n == 0) return;
        const double k = 1.0 / prof_n;
        std::vector<std::pair<std::string, Agg>> v(prof.begin(), prof.end());
        std::sort(v.begin(), v.end(), [](auto &a, auto &b) { return a.second.ns > b.second.ns; });
        printf("PROF run %d tokens %d (decode %d..%d)\n", run, prof_n, prof_a, prof_b - 1);
        printf("PROF %-28s %8s %10s %9s %10s %8s\n", "key", "calls", "ms/tok", "us/call", "MB/tok", "GB/s");
        for (auto &kv : v) {
            const Agg &a = kv.second;
            char bw[32] = "-", mb[32] = "-";
            if (a.bytes > 0) {
                snprintf(bw, sizeof bw, "%.0f", a.bytes / a.ns);
                snprintf(mb, sizeof mb, "%.2f", a.bytes * k / 1e6);
            }
            printf("PROF %-28s %8.0f %10.4f %9.2f %10s %8s\n", kv.first.c_str(), a.calls * k, a.ns * k / 1e6,
                   a.ns / a.calls / 1e3, mb, bw);
        }
        printf("PROFSUM kernels %.3f ms gaps %.3f ms span %.3f ms cb %.3f ms\n", prof_kernel_ns * k / 1e6,
               prof_gap_ns * k / 1e6, prof_span_ns * k / 1e6, prof_cb_ms * k);
        fflush(stdout);
    }
    void prof_reset() {
        prof.clear();
        prof_n = 0;
        prof_kernel_ns = prof_gap_ns = prof_span_ns = prof_cb_ms = 0;
    }

    // the prefill's command buffers, not waited on: at most PRE_MAX held (the queue has 64), the oldest waited for and
    // checked when full; prefill_ok() waits for the rest.  The first failure is kept (pre_err_).
    static constexpr size_t PRE_MAX = 32;
    std::vector<id<MTLCommandBuffer>> pre_;
    std::string pre_err_;
    double pre_gpu_ms = 0;   // the GPU time of the prefill's command buffers (the last read_prompt's)
    void pre_check(id<MTLCommandBuffer> cb) {
        std::string err;
        if (!wait_ok(cb, err) && pre_err_.empty()) pre_err_ = "prefill: " + err;
        pre_gpu_ms += (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
    }
    void pre_keep(id<MTLCommandBuffer> cb) {
        if (pre_.size() >= PRE_MAX) {
            pre_check(pre_.front());
            pre_.erase(pre_.begin());
        }
        pre_.push_back(cb);
    }
    void pre_reset() {
        pre_.clear();
        pre_err_.clear();
        pre_gpu_ms = 0;
    }
    // ABYSS_LOG=2: each ubatch's command buffers, for its GPU time once they are done (log ub, in prefill_ok)
    int log_n = 0;   // serve's request number (log ub / mtp)
    struct UbRec { int p, T; std::vector<id<MTLCommandBuffer>> cbs; };
    std::vector<UbRec> ub_rec_;
    void ub_log() {
        for (size_t i = 0; i < ub_rec_.size(); ++i) {
            double g = 0;
            for (id<MTLCommandBuffer> cb : ub_rec_[i].cbs) g += (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
            LogLine("ub").kv("n", log_n).kv("i", (int) i).kv("p", ub_rec_[i].p).kv("t", ub_rec_[i].T)
                .kv("cbs", (int) ub_rec_[i].cbs.size()).kv("gpu_ms", g, 2).emit();
        }
        ub_rec_.clear();
    }
    bool prefill_ok(std::string &err) {   // every buffer waited for, even after a failure
        for (id<MTLCommandBuffer> cb : pre_) pre_check(cb);
        pre_.clear();
        if (pre_err_.empty()) ub_log();
        else ub_rec_.clear();
        if (pre_err_.empty()) return true;
        err = pre_err_;
        pre_err_.clear();
        return false;
    }
    // an ubatch [p, p + T) as GEMMs (G1, G2 with mtp_rows), in command buffers of e->ub_split layers
    void prefill_ub(int p, int T, bool mtp_rows) {
        @autoreleasepool {
            std::vector<id<MTLCommandBuffer>> cbs;
            e->encode_ub(p, T, mtp_rows, cbs);
            for (id<MTLCommandBuffer> cb : cbs) pre_keep(cb);
            if (log_level() >= 2) ub_rec_.push_back({p, T, cbs});
        }
    }
    // positions [a, b) without the head, in command buffers of prefill_chunk (ubatches with ABYSS_PREFILL=gemm); no
    // wait.  mtp: MTP's K / V rows too, a position at a time after the trunk's (the trunk's columns save their R in
    // Rsave 0 .. nc - 1; with ubatches, from R_'s columns)
    // force_nc: the encode path below even with ubatches (serve's GEN key prefill=gemv, a test path: the gemv md5s
    // on a gemm serve)
    bool force_nc = false;
    void prefill(int a, int b, bool mtp) {
        if (e->ub > 0 && !force_nc && !small_read) {
            for (int p = a; p < b; p += e->ub) {
                prefill_ub(p, std::min(b - p, e->ub), mtp);
                r_slot = Engine::RLAST_SLOT;   // encode_ub put the last column's R there
                r_col = -1;
            }
            return;
        }
        for (int p = a; p < b;) {
            @autoreleasepool {
                id<MTLComputeCommandEncoder> enc;
                id<MTLCommandBuffer> cb = e->begin(enc);
                const int q = std::min(b, p + prefill_chunk);
                while (p < q) {
                    const int nc = step_nc(q - p);
                    e->encode(enc, p, false, false, 0, mtp ? 0 : -1, nc);
                    if (mtp)
                        for (int c = 0; c < nc; ++c) e->encode_mtp(enc, p + c, c, 0, true, false);
                    r_slot = nc - 1;
                    r_col = -1;
                    p += nc;
                }
                e->end(cb, enc);
                pre_keep(cb);
            }
        }
    }
    // v0.1.2, the conversation cache (--serve, ABYSS_PREFIX=1; metal/host/prefix_cache.hpp): the request's plan.
    // read_from: tokens [0, read_from) are reused (their cells are in place); restore: the snapshot of the state
    // after them (nil: the session holds it already, or read_from is 0); save_at: after [0, L) for each L, a snapshot
    // into on_save(L)'s buffer (nil: none), on_saved(L) once the copy is encoded.  Reset by the caller per request.
    int read_from = 0;
    id<MTLBuffer> restore = nil;
    std::vector<int64_t> save_at;
    std::function<id<MTLBuffer>(int64_t)> on_save;
    std::function<void(int64_t)> on_saved;
    // where the last prefill() with mtp left the trunk's R at its last position (Rsave slot r_slot, or R_'s column
    // r_col): a snapshot saved right after it carries that R, for MTP's row before a resume
    int r_slot = -1, r_col = -1;
    // live: MTP's row fed - 1 as finish() wrote it - from Rsave slot live_rslot and the token live_tok (hist[fed], the
    // last emitted one); live_tok -1: no row (MTP off, or no finish())
    int live_rslot = -1, live_tok = -1;
    // the last read_prompt() rewrote MTP's row read_from - 1 (the resume's token at read_from differs from the one it
    // was made from, or a checkpoint)
    bool row_rewritten = false;
    bool mtp_rows = false;   // serve with MTP on: MTP's rows in every prompt read (a later request may resume on them)
    // after generate*(): hist[0, fed) are the tokens the state has stepped through (prefix_cache.hpp's consumed)
    int64_t fed = 0;
    // the prompt's read [read_from, n0 - 1), in pieces at the save points; no wait
    // ABYSS_PREFIX_CHECK=1 (a debug path): after a resume, the state after [0, read_from) - restored or live -
    // against the same read from 0 (its own cells [0, read_from) rewritten by it), on stderr; then the resumed state
    // back.  With ABYSS_PREFILL=gemv every difference is 0 when nothing is missed
    bool check = false;
    id<MTLBuffer> chk_a = nil, chk_b = nil;
    void check_resume() {
        if (!chk_a) { chk_a = e->snap_alloc(); chk_b = e->snap_alloc(); }
        pre_keep(e->snap_copy(chk_a, read_from, true));
        prefill(0, read_from, false);
        pre_keep(e->snap_copy(chk_b, read_from, true));
        for (id<MTLCommandBuffer> cb : pre_) pre_check(cb);   // pre_err_ kept for prefill_ok
        pre_.clear();
        fprintf(stderr, "abyss-metal: prefix check at %d: %s\n", read_from, e->snap_diff(chk_a, chk_b, read_from).c_str());
        pre_keep(e->snap_copy(chk_a, read_from, false));
    }
    // MTP's row read_from - 1 is made from R(read_from - 1) and hist[read_from]: a resume whose token at read_from is
    // not the one the row was made from rewrites it (the draft's acceptance only: the trunk does not read it).  From a
    // checkpoint, its R rides in the snapshot (always rewritten: the token at save time is not kept); from live, R is
    // still in Rsave slot live_rslot (nothing runs between finish() and the next request)
    void rewrite_row(int rslot) {
        id<MTLComputeCommandEncoder> enc;
        id<MTLCommandBuffer> cb = e->begin(enc);
        e->encode_mtp(enc, read_from - 1, rslot, 0, true, false);
        e->end(cb, enc);
        pre_keep(cb);
        row_rewritten = true;
    }
    void read_prompt(int n0, bool mtp) {
        pre_reset();
        row_rewritten = false;
        if (restore) pre_keep(e->snap_copy(restore, read_from, false));
        if (mtp && read_from > 0 && e->has_mtp()) {
            if (restore) rewrite_row(Engine::SNAP_RSLOT);
            else if (live_tok >= 0 && e->hist()[read_from] != live_tok) rewrite_row(live_rslot);
        }
        live_tok = -1;
        r_slot = r_col = -1;
        small_read = false;
        if (check && read_from > 0) check_resume();
        small_read = e->ub > 0 && !force_nc && n0 - 1 - read_from < small_n;
        int a = read_from;
        for (int64_t L : save_at) {
            if (L <= a || L > n0 - 1) continue;
            prefill(a, (int) L, mtp);
            a = (int) L;
            id<MTLBuffer> buf = on_save ? on_save(L) : nil;
            if (!buf) continue;
            pre_keep(e->snap_copy(buf, (int) L, true, mtp ? r_slot : -1, mtp ? r_col : -1));
            if (on_saved) on_saved(L);
        }
        prefill(a, n0 - 1, mtp);
    }
    void print_state(FILE *f = stdout) {   // --serve: stderr (stdout is server.py's protocol)
        id<MTLComputeCommandEncoder> enc;
        id<MTLCommandBuffer> cb = e->begin(enc);
        e->end(cb, enc);
        [cb waitUntilCompleted];
        fprintf(f, "STATE %s\n", e->state_md5().c_str());
    }
    void print_ustat() {   // ABYSS_UNION_STAT: the prefill's unions, sum un / sum nc k
        id<MTLComputeCommandEncoder> enc;
        id<MTLCommandBuffer> cb = e->begin(enc);
        e->end(cb, enc);
        [cb waitUntilCompleted];
        const uint64_t u = e->union_sum();
        printf("USTAT calls %u union %llu nck %llu ratio %.4f\n", e->ustat_n, (unsigned long long) u,
               (unsigned long long) e->ustat_nk, e->ustat_nk ? (double) u / e->ustat_nk : 0.0);
    }
    // a prompt the engine can take: 1 .. ctx - 1 tokens (one written after it), each a token id of the vocabulary
    bool check_prompt(const std::vector<int32_t> &prompt, std::string &err) const {
        if (prompt.empty() || (int64_t) prompt.size() + 1 > e->ctx()) {
            err = "the prompt is empty or does not fit the context (" + std::to_string(prompt.size()) + " + 1 > " +
                  std::to_string(e->ctx()) + ")";
            return false;
        }
        for (int32_t t : prompt)
            if (t < 0 || t >= md->hp.n_vocab) {
                err = "token id " + std::to_string(t) + " out of the vocabulary";
                return false;
            }
        return true;
    }
    static bool wait_ok(id<MTLCommandBuffer> cb, std::string &err) {
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError) {
            err = "command buffer failed: " + std::string(cb.error ? cb.error.localizedDescription.UTF8String : "?");
            return false;
        }
        return true;
    }
    // the request's sampler keys (metal/host/sampling.hpp).  host_picks(): the token is drawn on the CPU from the
    // logits (unified memory) by abyss::host::sample / verify_chain; otherwise (greedy, no penalty) the GPU's argmax
    // stays, and with it the greedy md5s.  The draw is at the position of the logits row (the CUDA engine's counter:
    // n - 1 for the first answer token of an n-token prompt).  samp_ms: the picks' time, samp_n: their count (the
    // last generate*())
    abyss::host::SamplingParams samp;
    double samp_ms = 0;
    int samp_n = 0;
    bool host_picks() const {
        if (!abyss::host::is_greedy(samp)) return true;
        return samp.penalty_last_n > 0 &&
               (samp.penalty_repeat != 1.0f || samp.penalty_freq != 0.0f || samp.penalty_present != 0.0f);
    }
    // the pick from logits column c that goes to hist[pos + 1] (hist[0 .. pos]: the prompt and the answer so far)
    int pick(int c, int pos) {
        const double t = now_ms();
        const int tok = abyss::host::sample(e->logits(c), md->hp.n_vocab, samp, (uint64_t) pos, e->hist(), pos + 1);
        samp_ms += now_ms() - t;
        ++samp_n;
        return tok;
    }
    // MTP's window (1 draft d = hist[q + 2]'s guess): column 0 follows hist[q + 1], column 1 follows d.  win gets the
    // emitted tokens (column 0's pick; column 1's too when the draft was accepted); returns their count (1 or 2)
    int verify2(int q, int d, int *win) {
        const double t = now_ms();
        const float *cols[2] = {e->logits(0), e->logits(1)};
        const int n = abyss::host::verify_chain(cols, 2, md->hp.n_vocab, &d, 1, samp, (uint64_t) (q + 1), e->hist(), q + 2,
                                                win);
        samp_ms += now_ms() - t;
        samp_n += n;
        return n;
    }
    bool is_stop(int t) const {
        return std::find(md->hp.stop_ids.begin(), md->hp.stop_ids.end(), t) != md->hp.stop_ids.end();
    }

    // greedy: hist = prompt; on_token(t) false stops.  Pipeline depth 2: the next token's buffer is committed before
    // this one's token is read (its input, hist[p + 1], is written by the GPU).
    template <typename F>
    bool generate(const std::vector<int32_t> &prompt, int max_new, F on_token, double &pp_ms, double &dec_ms,
                  int &n_gen, bool &stopped, std::string &err) {
        const int n0 = (int) prompt.size();
        n_gen = 0;
        stopped = false;
        if (!check_prompt(prompt, err)) return false;
        if (max_new < 1 || (int64_t) n0 + max_new > e->ctx()) {   // the last token written is hist[n0 - 1 + max_new]
            err = "prompt + max_new exceeds the context";
            return false;
        }
        memcpy(e->hist(), prompt.data(), n0 * 4);
        fed = 0;
        const double t0 = now_ms();
        read_prompt(n0, mtp_rows);
        if (getenv("ABYSS_STATE_MD5")) print_state();
        if (e->union_stat) print_ustat();
        if (e->act_stat) {   // prefill() does not wait: an empty buffer after it, waited on, before the read
            id<MTLComputeCommandEncoder> enc;
            id<MTLCommandBuffer> cb = e->begin(enc);
            e->end(cb, enc);
            [cb waitUntilCompleted];
            e->print_astat();
        }
        // sampled: the head does not write hist; the next buffer is committed behind a gate (a shared event value)
        // that the host opens once it wrote the picked token to hist, so its encoding still overlaps the GPU
        const bool sm = host_picks();
        samp_ms = 0;
        samp_n = 0;
        uint64_t gate = 0, pgate = 0, lgate = 0;   // lgate: the PLE gate a listener opens (open() opens it too on errors)
        ple_wake_init();
        e->iev_wait = true;   // 5a: the decode only (back off when this returns: a later prefill waits on the shared event)
        struct IevOff {
            Engine *e;
            ~IevOff() { e->iev_wait = false; }
        } iev_off{e};
        int sub_max = -1;   // the last t submitted: its buffer steps through hist[n0 - 1 + t]
        auto submit = [&](int t) {
            sub_max = t;
            id<MTLComputeCommandEncoder> enc;
            id<MTLCommandBuffer> cb = e->begin(enc, t & 1);
            e->ple_late = t > 0 && e->ple_host();   // its token (hist[n0 - 1 + t]) is not known yet
            e->encode(enc, n0 - 1 + t, true, !sm, t & 1);
            e->ple_late = false;
            if (trace_f) {   // ABYSS_TIME_TRACE's t2 (a handler only: the buffer's work is the same)
                auto th = trace_ch;
                [cb addCompletedHandler:^(id<MTLCommandBuffer>) {
                    (*th)[t].store(host_s(), std::memory_order_relaxed);
                }];
            }
            e->end(cb, enc);
            if (trace_f) trace_commit[t] = host_s();
            return cb;
        };
        auto open = [&]() {
            if (gate) e->open_gate(gate);
            gate = 0;
            if (pgate) e->open_gate(pgate);
            if (lgate) e->open_gate(lgate);
            pgate = lgate = 0;
        };
        // ABYSS_PLE=host: when CB t + 1's gate opened (host_s, the listener's thread may set it) and CB t's GPU end
        auto popen = std::make_shared<std::vector<std::atomic<double>>>(e->ple_host() ? max_new : 0);
        for (auto &a : *popen) a.store(0);
        std::vector<double> pend(e->ple_host() ? max_new : 0, 0.0);
        if (const char *tp = getenv("ABYSS_TIME_TRACE"); tp && *tp && !trace_f) trace_f = fopen(tp, "a");
        if (trace_f) {
            trace_rows.clear();
            trace_ch = std::make_shared<std::vector<std::atomic<double>>>(max_new + 1);
            for (auto &a : *trace_ch) a.store(0);
            trace_commit.assign(max_new + 1, 0);
        }
        id<MTLCommandBuffer> cur = submit(0), next = nil;
        uint64_t cur_ev = e->ev();
        double t1 = 0, prev_end = 0, prev_tc = 0;
        gpu_dec_ms = 0;
        tm = Tm{};
        if (trace_f) {
            rusage ru{};
            getrusage(RUSAGE_SELF, &ru);
            trace_maj = ru.ru_majflt;
            trace_min = ru.ru_minflt;
            trace_pin = sys_pageins();
            fprintf(trace_f, "# run n0 %d max_new %d\n", n0, max_new);
        }
        for (int t = 0; t < max_new; ++t) @autoreleasepool {
            const double ta = now_ms();
            if (t + 1 < max_new) {
                if (sm) gate = e->gate();                      // the token, before the embed
                if (e->ple_host()) pgate = e->ple_gate();      // its rows, before the PLE layer
            }
            if (pgate && !sm && ple_wake == 1) {   // the listener writes CB t + 1's rows once CB t is done
                Engine *en = e;
                const uint64_t pg = pgate;
                const int pp = n0 + t, tt = t;
                auto po = popen;
                lgate = pg;
                pgate = 0;
                [e->event() notifyListener:ple_lis atValue:cur_ev block:^(id<MTLSharedEvent>, uint64_t) {
                    en->ple_write(pp, 1);
                    (*po)[tt].store(host_s(), std::memory_order_relaxed);
                    en->open_gate(pg);
                }];
            }
            next = t + 1 < max_new ? submit(t + 1) : nil;
            const uint64_t next_ev = e->ev();
            const double tb = now_ms();
            if (pgate && !sm) {   // spin: CB t's token in hist, CB t + 1's rows, its gate
                ple_spin(cur_ev, cur);
                e->ple_write(n0 + t, 1);
                (*popen)[t].store(host_s(), std::memory_order_relaxed);
                e->open_gate(pgate);
                pgate = 0;
            }
            if (wait_spin) ple_spin(cur_ev, cur);   // 5a: no-op after the PLE spin above
            // t == 0: the prefill's own error first (a failed buffer can make the later ones fail too)
            bool ok = wait_ok(cur, err);
            if (t == 0 && !prefill_ok(err)) ok = false;
            if (!ok) {
                open();
                if (next) [next waitUntilCompleted];
                return false;
            }
            const double tc = now_ms(), hw = host_s();
            double t4 = 0;
            lgate = 0;   // the listener's: CB t is done, so it ran or runs now
            if (sm && t + 1 < max_new) {   // the token the next buffer reads, its gate; then (ABYSS_PLE=host) its rows, their gate
                e->hist()[n0 + t] = pick(0, n0 - 1 + t);
                e->open_gate(gate);
                gate = 0;
                if (trace_f) t4 = host_s();
                if (pgate) {
                    e->ple_write(n0 + t, 1);
                    (*popen)[t].store(host_s(), std::memory_order_relaxed);
                    e->open_gate(pgate);
                    pgate = 0;
                }
            } else if (sm) {
                e->hist()[n0 + t] = pick(0, n0 - 1 + t);
            }
            if (!pend.empty()) pend[t] = cur.GPUEndTime;
            if (trace_f && !sm && t4 == 0 && !popen->empty()) t4 = (*popen)[t].load();
            if (t == 0) {
                t1 = now_ms();
                pp_ms = t1 - t0;
            } else {
                gpu_dec_ms += (cur.GPUEndTime - cur.GPUStartTime) * 1e3;
                ++tm.n;
                tm.enc += tb - ta;
                tm.wait += tc - tb;
                tm.gpu += (cur.GPUEndTime - cur.GPUStartTime) * 1e3;
                tm.gap += (cur.GPUStartTime - prev_end) * 1e3;
                tm.wake += (hw - cur.GPUEndTime) * 1e3;
                if (trace_f) {
                    rusage ru{};
                    getrusage(RUSAGE_SELF, &ru);
                    const uint64_t pin = sys_pageins();
                    trace_rows.push_back({t, hw, (cur.GPUStartTime - prev_end) * 1e3, (hw - cur.GPUEndTime) * 1e3,
                                          (cur.GPUEndTime - cur.GPUStartTime) * 1e3, tc - prev_tc, ru.ru_majflt - trace_maj,
                                          ru.ru_minflt - trace_min, pin - trace_pin, cur.GPUEndTime, hw, t4, cur.GPUStartTime});
                    trace_pin = pin;
                    trace_maj = ru.ru_majflt;
                    trace_min = ru.ru_minflt;
                }
            }
            prev_tc = tc;
            prev_end = cur.GPUEndTime;
            if (e->profile && t >= prof_a && t < prof_b) prof_add(t & 1, (cur.GPUEndTime - cur.GPUStartTime) * 1e3);
            const int tok = sm ? e->hist()[n0 + t] : e->out(t & 1);
            ++n_gen;
            const bool stop = is_stop(tok);
            if (!on_token(tok) || stop) {
                stopped = stop;
                if (next) [next waitUntilCompleted];
                break;
            }
            cur = next;
            cur_ev = next_ev;
        }
        dec_ms = now_ms() - t1;
        // ple_late: t >= 1 as the other timings (CB 0 is the prefill's last); the last listener ran before its buffer ended
        for (int t = 1; t < (int) pend.size(); ++t)
            if (const double o = (*popen)[t].load(); o > 0 && pend[t] > 0) tm.pl.push_back((o - pend[t]) * 1e3);
        fed = n0 + sub_max;   // every buffer submitted is done (the one in flight at a stop was waited for)
        if (trace_f) trace_write();
        return true;
    }

    // MTP (ABYSS_MTP=1, docs/metal/MTP.ja.md 段 1): a draft by blk.L, then the trunk over a window of 2 columns (the
    // last emitted token and the draft), one column at a time, in one command buffer; the trunk's argmax decides
    // every emitted token, so the tokens are greedy's.  State: the trunk has done positions <= q, hist[q + 1] is
    // emitted and the trunk's R at q is in Rsave slot rs; MTP's K / V rows < q are written.
    int mtp_drafts = 0, mtp_accepted = 0, mtp_iters = 0;
    // MTP auto (ABYSS_MTP_AUTO, OMLX_COMPARE 16): the drafts stop while the recent acceptance a is below the break-even
    // a* = (an iteration's wall) / (a token's wall without drafts) - 1 - both walls measured while running (the median
    // of the last 15 host wake-to-wake times: one stall, 100 ms in a run, does not move it), the fixed 0.62 (MLX) / 0.44 (GGUF) only until each was measured once; after `wait`
    // tokens without drafts (64, doubled on a failed trial up to 512) a trial of 16 drafts.  The tokens are the same
    // either way (the trunk's argmax decides every token).  The walls carry over between serve requests
    int auto_off = 0, auto_sw = 0;   // the last generate_spec(): tokens without drafts, times the drafts stopped
    double gpu_off_ms = 0;           // their GPU time (in gpu_dec_ms too)
    double auto_it_ms = 0, auto_tok_ms = 0, auto_thr = 0;   // the walls' medians (0: not measured yet), the last a*
    struct Med {   // the median of the last N samples
        static constexpr int N = 15;
        double v[N] = {};
        int n = 0, i = 0;
        double add(double x) {
            v[i] = x;
            i = (i + 1) % N;
            n = std::min(n + 1, N);
            double s[N];
            std::copy(v, v + n, s);
            std::nth_element(s, s + n / 2, s + n);
            return s[n / 2];
        }
    } auto_it_med, auto_tok_med;
    int mtp_conf_n = 0, mtp_conf_acc = 0;   // ABYSS_MTP_CONF: the drafts with softmax p >= 0.75 (CUDA's MIN), accepted
    // ABYSS_MTP_CONF: drafts and accepted by the draft's softmax p: < 0.3, 0.3-0.5, 0.5-0.75, >= 0.75
    int conf_n[4] = {0, 0, 0, 0}, conf_acc[4] = {0, 0, 0, 0};
    // ABYSS_MTP_EIDS: over the verifies' trunk layers, the experts chosen by column 0, column 1, and their union
    double eid_c0 = 0, eid_c1 = 0, eid_un = 0;
    int eid_layers = 0;
    static double top_prob(const float *l, int n) {
        float mx = l[0];
        for (int i = 1; i < n; ++i) mx = std::max(mx, l[i]);
        double s = 0;
        for (int i = 0; i < n; ++i) s += std::exp((double) l[i] - mx);
        return 1.0 / s;
    }
    template <typename F>
    bool generate_spec(const std::vector<int32_t> &prompt, int max_new, F on_token, double &pp_ms, double &dec_ms,
                       int &n_gen, bool &stopped, std::string &err) {
        const int n0 = (int) prompt.size();
        n_gen = 0;
        stopped = false;
        mtp_drafts = mtp_accepted = mtp_iters = mtp_conf_n = mtp_conf_acc = 0;
        auto_off = auto_sw = 0;
        gpu_off_ms = 0;
        for (int b = 0; b < 4; ++b) conf_n[b] = conf_acc[b] = 0;
        eid_c0 = eid_c1 = eid_un = 0;
        eid_layers = 0;
        tm = Tm{};
        // 段 4: the verify's 2 columns in one encode (nc = 2); ABYSS_MTP_SEQ=1 a column at a time (段 1-3);
        // ABYSS_MTP_SPLIT=1 the draft in a command buffer of its own (its GPU time apart from the verify's)
        const bool seq = getenv("ABYSS_MTP_SEQ") && atoi(getenv("ABYSS_MTP_SEQ")) != 0;
        // ABYSS_PLE=host (SMALL_MAC.ja.md 手順 2, 3): the verify's PLE layer behind a gate that the host opens once the
        // draft is in hist and the window's engram rows are staged (the verify's embed and layer 0 run meanwhile).
        // One buffer: the draft's end signalled inside it (ple_signal); split: the draft's buffer's end.
        // host: split unless ABYSS_MTP_SPLIT=0 (手順 3 の計測で、1 つのバッファは gpu の −3.1〜−4.0%、split は −2.8%)
        const char *msplit = getenv("ABYSS_MTP_SPLIT");
        const bool split = msplit ? atoi(msplit) != 0 : e->ple_host();
        // measurement only (docs/metal/MTP.ja.md, 下書きを 2〜3 個に): ABYSS_MTP_CHAIN=N (2..3) chains N - 1 more draft
        // steps after the draft, each from the step before: the token it drafted (hist) and its own residual R_
        // (column 0, after the final mixer's pending write) as the next step's h - the trunk's R at p is the first
        // step's h, the step's R the next's (CUDA 版 Abyss の q4x_drafter と同じつなぎ方; llama.cpp の draft-mtp も、前の
        // 下書きのトークンと MTP の層の出力の hidden を次の段に渡す).  The extra drafts go to out[8 ..] and
        // hist[q + 3 ..] and are only counted against the tokens emitted (the decode stays the 1-draft one, the same
        // tokens).  ABYSS_MTP_VCOLS=K (3..4), for the verify's GPU time only: the verify runs K columns (the extra ones
        // over the chained drafts), only columns 0 and 1 read.  The output is not the greedy one then: the GDN state
        // is 2 buffers by the position's parity, and column 2 overwrites the one after column 0 that a rejected
        // column 1 goes back to (a real N-draft verify needs a state per column).
        const int chain = getenv("ABYSS_MTP_CHAIN") ? std::clamp(atoi(getenv("ABYSS_MTP_CHAIN")), 1, 3) : 1;
        const int vcols = getenv("ABYSS_MTP_VCOLS") ? std::clamp(atoi(getenv("ABYSS_MTP_VCOLS")), 2, 4) : 2;
        if (vcols > 2 && (chain < vcols - 1 || seq)) {
            err = "ABYSS_MTP_VCOLS=K needs ABYSS_MTP_CHAIN >= K - 1 (and no ABYSS_MTP_SEQ)";
            return false;
        }
        const int wide = std::max(chain + 1, vcols);   // the positions a window reaches past q + 1
        chain_it.clear();
        chain_out.clear();
        double prev_end = 0;
        if (!e->has_mtp()) {
            err = "ABYSS_MTP: the GGUF has no MTP block";
            return false;
        }
        if (!check_prompt(prompt, err)) return false;
        if (max_new < 1 || (int64_t) n0 + max_new + wide > e->ctx()) {   // a window writes up to `wide` past the last emitted
            err = "prompt + max_new exceeds the context";
            return false;
        }
        memcpy(e->hist(), prompt.data(), n0 * 4);
        int32_t *hist = e->hist();
        // sampled: each emitted token is drawn on the CPU from the trunk's logits column at its position (the draw's
        // counter), the draft (MTP's argmax) only tells whether column 1's input was right: column 0's pick a0 is
        // emitted; if a0 == the draft, column 1 followed the right token and its pick a1 is emitted too
        // (abyss::host::verify_chain).  Every token is then the one token-by-token decoding draws with the same seed
        // (the logits are the same bits)
        const bool sm = host_picks();
        if (sm && (seq || vcols > 2)) {   // seq: both columns' logits land in column 0; vcols > 2: measurement only
            err = "sampling needs the 2-column verify (no ABYSS_MTP_SEQ, no ABYSS_MTP_VCOLS)";
            return false;
        }
        samp_ms = 0;
        samp_n = 0;
        const double t0 = now_ms();
        // the prompt: the trunk, then MTP's K / V rows
        fed = 0;
        read_prompt(n0, true);
        int q = n0 - 1, rs = 2, rows_p = -1, rows_rs = 0;
        {
            id<MTLComputeCommandEncoder> enc;
            id<MTLCommandBuffer> cb = e->begin(enc);
            e->encode(enc, q, true, !sm, 3, rs);
            e->end(cb, enc);
            const bool ok = wait_ok(cb, err);
            if (!prefill_ok(err) || !ok) return false;
            if (sm) hist[q + 1] = pick(0, q);
        }
        if (getenv("ABYSS_STATE_MD5")) print_state();
        if (e->union_stat) print_ustat();
        if (e->act_stat) {   // prefill() does not wait: an empty buffer after it, waited on, before the read
            id<MTLComputeCommandEncoder> enc;
            id<MTLCommandBuffer> cb = e->begin(enc);
            e->end(cb, enc);
            [cb waitUntilCompleted];
            e->print_astat();
        }
        const double t1 = now_ms();
        pp_ms = t1 - t0;
        gpu_dec_ms = 0;
        auto emit = [&](int tok) {
            ++n_gen;
            if (chain > 1) chain_out.push_back(tok);
            const bool stop = is_stop(tok);
            if (!on_token(tok) || stop) {
                stopped = stop;
                return false;
            }
            return n_gen < max_new;
        };
        // the end (mtp_rows: serve, where a later request may resume here): MTP's K / V rows up to q - row p from the
        // trunk's R at p and hist[p + 1], the last emitted token for q - so that hist[0 .. q], the tokens the state has
        // stepped through (fed), have all their rows
        auto finish = [&]() {
            dec_ms = now_ms() - t1;
            fed = q + 1;
            if (!mtp_rows) return true;
            live_rslot = rs;
            live_tok = hist[q + 1];
            id<MTLComputeCommandEncoder> enc;
            id<MTLCommandBuffer> cb = e->begin(enc);
            if (rows_p >= 0) e->encode_mtp(enc, rows_p, rows_rs, 0, true, false);
            e->encode_mtp(enc, q, rs, 0, true, false);
            e->end(cb, enc);
            return wait_ok(cb, err);
        };
        ple_wake_init();
        e->iev_wait = true;   // 5a: the decode only (back off when this returns: a later prefill waits on the shared event)
        struct IevOff {
            Engine *e;
            ~IevOff() { e->iev_wait = false; }
        } iev_off{e};
        // 5b (docs/metal/SYNC.ja.md): right after this iteration's buffer is committed, the next iteration's buffer is
        // encoded twice - for the draft accepted and for it rejected - and neither is committed; after the wait the host
        // decides as before and commits the matching one (the other is dropped: nothing runs on a guess). Both wait for
        // the event value this buffer signals and signal the next, so ev_ is put back between them and on a break.
        const char *pre_env = getenv("ABYSS_MTP_PRE");
        const bool pre_on = !split && !sm && !e->ple_host() && !e->profile && !(pre_env && !strcmp(pre_env, "0"));
        id<MTLCommandBuffer> pre_cb[2] = {nil, nil}, pre_next = nil;   // [0] rejected, [1] accepted
        uint64_t pre_ev = 0;
        auto enc_pre = [&](int itn, int qn, int rsn, int rpn, int rrsn) {
            const int c0n = (itn & 1) * (vcols > 2 ? 4 : 2);
            id<MTLComputeCommandEncoder> en;
            id<MTLCommandBuffer> b = e->begin(en);
            if (rpn >= 0) e->encode_mtp(en, rpn, rrsn, 0, true, false);
            e->encode_mtp(en, qn, rsn, 2, false, true);
            for (int j = 1; j < chain; ++j) e->encode_mtp(en, qn + j, 0, 7 + j, false, true, 0);
            if (seq) {
                e->encode(en, qn + 1, true, false, 0, c0n);
                e->encode(en, qn + 2, true, false, 1, c0n + 1);
            } else {
                e->encode(en, qn + 1, true, false, 0, c0n, vcols);
            }
            e->end(b, en, false);
            return b;
        };
        // MTP auto: the paths whose tokens-without-drafts step is the plain decode's (one column, hist written on the
        // GPU): not sampled, not split (host PLE), the 2-column verify.  ABYSS_MTP_AUTO=0 off, =1 on GGUF too (default:
        // MLX only - GGUF's drafts already pay at 0.55); ABYSS_MTP_AUTO_A=x the initial a*
        const char *au_env = getenv("ABYSS_MTP_AUTO");
        const bool au_ok = !sm && !split && !seq && chain == 1 && vcols == 2;
        const bool au_on = au_ok && (au_env ? atoi(au_env) != 0 : e->is_mlx());
        const double au_a0 = getenv("ABYSS_MTP_AUTO_A") ? atof(getenv("ABYSS_MTP_AUTO_A")) : e->is_mlx() ? 0.62 : 0.44;
        constexpr int AU_WIN = 32, AU_TRIAL = 16, AU_WAIT0 = 64, AU_WAIT_MAX = 512;
        constexpr double AU_MARGIN = 0.03;
        bool au_hist[AU_WIN] = {};
        int au_n = 0, au_acc = 0, au_wait = AU_WAIT0;   // the window's drafts (up to AU_WIN) and accepted
        bool au_trial = false;
        double au_prev_tc = 0;   // the last iteration's wake (0: the one before was not an iteration)
        auto au_threshold = [&]() {
            auto_thr = auto_it_ms > 0 && auto_tok_ms > 0 ? auto_it_ms / auto_tok_ms - 1 : au_a0;
            return auto_thr;
        };
        // n steps without drafts, one column each in a buffer of its own (the next one committed before the wait, as
        // generate()), each also writing MTP's K / V row for the position before (so the drafts can start again);
        // the R alternates between Rsave slots 4 and 5 (the verify's are 0-3, the snapshot's 0, RLAST's 7).
        // 0: done (q, rs at the last step), 1: stop (finish()), -1: error
        auto off_run = [&](int n) -> int {
            int qs = q, rss = rs, rps = rows_p, rrs = rows_rs;
            auto spare = [](int r) { return r == 4 ? 5 : 4; };
            auto sub = [&](int k) {
                id<MTLComputeCommandEncoder> en;
                id<MTLCommandBuffer> b = e->begin(en);
                if (rps >= 0) e->encode_mtp(en, rps, rrs, 0, true, false);
                e->encode_mtp(en, qs, rss, 0, true, false);
                e->encode(en, qs + 1, true, true, k & 1, spare(rss));   // hist[qs + 2] on the GPU
                e->end(b, en);
                rps = -1;
                rss = spare(rss);
                ++qs;
                return b;
            };
            id<MTLCommandBuffer> cur = sub(0), nxt = nil;
            uint64_t cur_ev = e->ev();
            double prev_tc = 0;
            for (int k = 0; k < n; ++k) @autoreleasepool {
                // the next only when this step's token is not the last one asked for
                nxt = k + 1 < n && n_gen + 1 < max_new ? sub(k + 1) : nil;
                const uint64_t nxt_ev = e->ev();
                if (wait_spin) ple_spin(cur_ev, cur);
                if (!wait_ok(cur, err)) {
                    if (nxt) [nxt waitUntilCompleted];
                    return -1;
                }
                const double tc = now_ms();
                if (prev_tc > 0) auto_tok_ms = auto_tok_med.add(tc - prev_tc);   // a step's wall with the next one queued
                prev_tc = nxt ? tc : 0;
                const double g = (cur.GPUEndTime - cur.GPUStartTime) * 1e3;
                gpu_dec_ms += g;
                gpu_off_ms += g;
                ++auto_off;
                rows_p = -1;
                rs = spare(rs);
                ++q;
                // a stop with the next step in flight: it stepped q + 1 (the GDN state's other parity, as a rejected
                // column) and wrote R to the slot that is not rs, so q, rs stay as they are
                if (!emit(hist[q + 1])) {
                    if (nxt) [nxt waitUntilCompleted];
                    return 1;
                }
                cur = nxt;
                cur_ev = nxt_ev;
            }
            return 0;
        };
        if (!emit(hist[q + 1])) return finish();
        for (int it = 0;; ++it) @autoreleasepool {
            // the window's Rsave slots (not the ones this buffer reads)
            const int c0 = (it & 1) * (vcols > 2 ? 4 : 2), c1 = c0 + 1;
            const double ta = now_ms();
            id<MTLComputeCommandEncoder> enc;
            id<MTLCommandBuffer> cbd = nil;
            if (split) {
                cbd = e->begin(enc);
                if (rows_p >= 0) e->encode_mtp(enc, rows_p, rows_rs, 0, true, false);
                e->encode_mtp(enc, q, rs, 2, false, true);
                for (int j = 1; j < chain; ++j) e->encode_mtp(enc, q + j, 0, 7 + j, false, true, 0);
                e->end(cbd, enc);
            }
            const uint64_t dev = e->ev();   // the draft's buffer's event value
            const bool prof_it = e->profile && !split && it >= prof_a && it < prof_b;
            const uint64_t pg = e->ple_host() ? e->ple_gate() : 0;
            uint64_t sv = 0;
            id<MTLCommandBuffer> cb = pre_next;
            if (cb) {   // 5b: encoded during the last wait
                [cb commit];
                pre_next = nil;
            } else {
            cb = e->begin(enc, prof_it ? 0 : -1);
            e->ple_late = pg != 0;
            if (!split) {
                if (rows_p >= 0) e->encode_mtp(enc, rows_p, rows_rs, 0, true, false);
                e->encode_mtp(enc, q, rs, 2, false, true);   // the draft d -> hist[q + 2], out[2]
                for (int j = 1; j < chain; ++j) e->encode_mtp(enc, q + j, 0, 7 + j, false, true, 0);
            }
            sv = pg && !split ? e->ple_signal() : 0;
            if (seq) {
                e->encode(enc, q + 1, true, false, 0, c0);   // a0: the trunk's token after hist[q + 1]
                e->encode(enc, q + 2, true, false, 1, c1);   // a1: after d
            } else {
                e->encode(enc, q + 1, true, false, 0, c0, vcols);   // a0 and a1, the 2 columns together
            }
            e->ple_late = false;
            e->end(cb, enc);
            }
            const uint64_t cb_ev = e->ev();
            pre_cb[0] = pre_cb[1] = nil;
            if (pre_on) {   // only a branch whose next iteration runs (n_gen + its tokens < max_new): none past the context
                pre_ev = cb_ev;
                if (n_gen + 2 < max_new) pre_cb[1] = enc_pre(it + 1, q + 2, c1, q + 1, c0);
                e->set_ev(cb_ev);
                if (n_gen + 1 < max_new) pre_cb[0] = enc_pre(it + 1, q + 1, c0, -1, 0);
            }
            double popen = 0;
            if (pg) {   // the draft (and chained drafts) in hist: the window's rows, then the verify's gate
                if (split) {
                    ple_spin(dev, cbd);
                } else {
                    for (int k = 0; !e->signalled(sv); ++k) {
                        if (cb.status >= MTLCommandBufferStatusCompleted) break;
                        if (k > 64) usleep(ple_sleep_us);
                    }
                }
                const bool ok = split ? cbd.status != MTLCommandBufferStatusError : cb.status != MTLCommandBufferStatusError;
                if (ok) e->ple_write(q + 1, seq ? 2 : vcols);
                popen = host_s();
                e->open_gate(pg);
                if (!ok) {
                    [cb waitUntilCompleted];
                    return false;
                }
            }
            const double tb = now_ms();
            if (wait_spin) ple_spin(cb_ev, cb);   // 5a
            if (!wait_ok(cb, err)) return false;
            const double tc = now_ms(), hw = host_s();
            if (cbd && !wait_ok(cbd, err)) return false;
            id<MTLCommandBuffer> first = cbd ? cbd : cb;
            const double g = (cb.GPUEndTime - cb.GPUStartTime) * 1e3, gd = cbd ? (cbd.GPUEndTime - cbd.GPUStartTime) * 1e3 : 0;
            gpu_dec_ms += g + gd;
            if (it > 0) {
                ++tm.n;
                tm.enc += tb - ta;
                tm.wait += tc - tb;
                tm.gpu += g + gd;
                tm.gap += (first.GPUStartTime - prev_end) * 1e3 + (cbd ? (cb.GPUStartTime - cbd.GPUEndTime) * 1e3 : 0);
                tm.wake += (hw - cb.GPUEndTime) * 1e3;
                tm.draft += gd;
                tm.verify += cbd ? g : 0;
                if (pg && cbd) {
                    tm.pgate += (cb.GPUStartTime - cbd.GPUEndTime) * 1e3;
                    tm.pg.push_back((cb.GPUStartTime - cbd.GPUEndTime) * 1e3);
                    if (split) tm.pl.push_back((popen - cbd.GPUEndTime) * 1e3);
                }
            }
            if (prof_it) prof_add(0, g);
            prev_end = cb.GPUEndTime;
            ++mtp_iters;
            ++mtp_drafts;
            if (e->eids() && !seq) {
                const int k = md->hp.n_used;
                for (int il = 0; il < md->hp.L; ++il) {
                    const int32_t *x0 = e->eids() + ((size_t) il * Engine::NCOL + 0) * k, *x1 = x0 + k;
                    int un = k;
                    for (int j = 0; j < k; ++j) {
                        bool in0 = false;
                        for (int i = 0; i < k; ++i) in0 |= x1[j] == x0[i];
                        un += !in0;
                    }
                    eid_c0 += k;
                    eid_c1 += k;
                    eid_un += un;
                    ++eid_layers;
                }
            }
            const int d = e->out(2);
            if (chain > 1) chain_it.push_back({q, {d, e->out(8), chain > 2 ? e->out(9) : -1}});
            // the window's tokens: a0 (column 0) and, when a0 is the draft, a1 (column 1, which followed d)
            int win[2] = {e->out(0), e->out(1)};
            const int n_win = sm ? verify2(q, d, win) : (win[0] == d ? 2 : 1);
            if (log_level() >= 2) {   // one command buffer (no ABYSS_MTP_SPLIT): the draft and the verify together
                LogLine l("mtp");
                l.kv("n", log_n).kv("step", it).kv("gpu_ms", g + gd, 3);
                if (cbd) l.kv("draft_ms", gd, 3).kv("verify_ms", g, 3);
                else l.kv("draft_ms", "-").kv("verify_ms", "-");
                l.kv("acc", n_win - 1).emit();
            }
            const int a0 = win[0];
            if (e->mtp_logits()) {
                const double pr = top_prob(e->mtp_logits(), md->hp.n_vocab);
                if (pr >= 0.75) {
                    ++mtp_conf_n;
                    mtp_conf_acc += a0 == d;
                }
                const int b = pr < 0.3 ? 0 : pr < 0.5 ? 1 : pr < 0.75 ? 2 : 3;
                ++conf_n[b];
                conf_acc[b] += a0 == d;
            }
            if (n_win == 2) {   // a0 == d
                ++mtp_accepted;
                hist[q + 2] = d;
                if (!emit(d)) {
                    if (sm) --samp_n;   // a1 was drawn, not emitted
                    // the state after column 0 (position q + 1, its side of the GDN state) is the one to keep:
                    // column 1 followed d, whose answer is not emitted
                    rows_p = -1;
                    rs = c0;
                    q += 1;
                    break;
                }
                const int a1 = win[1];
                hist[q + 3] = a1;
                rows_p = q + 1;
                rows_rs = c0;
                rs = c1;
                q += 2;
                if (!emit(a1)) break;
            } else {
                hist[q + 2] = a0;
                rows_p = -1;
                rs = c0;
                q += 1;
                if (!emit(a0)) break;
            }
            if (pre_on) {   // the matching buffer (hist written above, before its commit); none: encoded at the top
                pre_next = pre_cb[n_win == 2];
                if (!pre_next) e->set_ev(pre_ev);
            }
            if (!au_on) continue;
            // the iteration's wall: wake to wake (the first after a start or after steps without drafts not counted)
            if (au_prev_tc > 0) auto_it_ms = auto_it_med.add(tc - au_prev_tc);
            au_prev_tc = tc;
            if (au_n == AU_WIN) au_acc -= au_hist[mtp_drafts % AU_WIN];
            else ++au_n;
            au_hist[mtp_drafts % AU_WIN] = n_win == 2;
            au_acc += n_win == 2;
            const double thr = au_threshold() - AU_MARGIN;
            bool off = false;
            if (au_trial && au_n >= AU_TRIAL) {
                off = au_acc < thr * au_n;
                au_wait = off ? std::min(au_wait * 2, AU_WAIT_MAX) : AU_WAIT0;
                au_trial = false;
            } else if (!au_trial && au_n == AU_WIN) {
                off = au_acc < thr * AU_WIN;
            }
            if (!off) continue;
            if (pre_next) {   // 5b's buffer for the next iteration: dropped
                pre_next = nil;
                e->set_ev(pre_ev);
            }
            ++auto_sw;
            const int rc = off_run(au_wait);
            // off_run's buffers moved the event on: the value put back at the end (a stop inside off_run) is this one,
            // not the one before the dropped 5b buffer (that would wind the event back for the next generate_spec)
            pre_ev = e->ev();
            if (rc < 0) return false;
            if (rc > 0) break;
            au_n = au_acc = 0;
            au_trial = true;
            au_prev_tc = 0;
        }
        if (pre_on) e->set_ev(pre_ev);   // the dropped buffers' value: finish()'s buffer waits for the last committed one
        return finish();
    }
};

static int usage() {
    fprintf(stderr,
            "usage: abyss-metal --model M.gguf --ple T.gguf_file [--max-context N (default and limit 8192)]\n"
            "         (--tensors | --score --ids F --from C [--ref R] [--out O] | --gen N --ids F --from C [--runs K]"
            " [--sample \"temperature=0.7 seed=3 ...\"] [--seed-step] [--head H] | --serve | --mem-check)\n"
            "  --mem-check: the GPU memory this model and these settings need against the limit, one MEMCHECK line,\n"
            "  then exit (0 fits, 3 does not); from the GGUF's header and the settings alone: no weight is read and no\n"
            "  GPU memory taken\n");
    return 2;
}

static void print_tensors(const Gguf &g) {
    std::vector<const Tensor *> v;
    for (const Tensor &t : g.tensors()) v.push_back(&t);
    std::sort(v.begin(), v.end(), [](const Tensor *a, const Tensor *b) { return a->name < b->name; });
    for (const Tensor *t : v) {
        std::string dims;
        for (int i = 0; i < t->n_dims; ++i) dims += (i ? "x" : "") + std::to_string(t->ne[i]);
        printf("%s %s %s %llu\n", t->name.c_str(), type_name(t->type), dims.c_str(), (unsigned long long) t->nbytes);
    }
}

// the sampler keys on one line (the stderr log of a sampled request)
static std::string samp_str(const abyss::host::SamplingParams &p) {
    char b[320];
    snprintf(b, sizeof b,
             "temperature=%g top_k=%d top_p=%g min_p=%g penalty_last_n=%d penalty_repeat=%g penalty_freq=%g "
             "penalty_present=%g seed=%llu",
             p.temperature, p.top_k, p.top_p, p.min_p, p.penalty_last_n, p.penalty_repeat, p.penalty_freq,
             p.penalty_present, (unsigned long long) p.seed);
    return b;
}

// the requests without a seed: abyss::host::request_seed mixes the clock with this count
static uint64_t g_seed_count = 0;

extern char **environ;

// ABYSS_LOG=1's startup records (log.h)
static void log_system(Mtl &m) {
    char ver[64] = {0}, build[64] = {0}, chip[128] = {0};
    size_t n = sizeof ver - 1;
    sysctlbyname("kern.osproductversion", ver, &n, nullptr, 0);
    n = sizeof build - 1;
    sysctlbyname("kern.osversion", build, &n, nullptr, 0);
    n = sizeof chip - 1;
    sysctlbyname("machdep.cpu.brand_string", chip, &n, nullptr, 0);
    uint64_t mem = 0;
    n = sizeof mem;
    sysctlbyname("hw.memsize", &mem, &n, nullptr, 0);
    LogLine("system")
        .kv("chip", m.dev ? std::string(m.dev.name.UTF8String) : std::string(chip))
        .kv("gpu_cores", Mtl::gpu_cores())
        .kv("mem_mb", (unsigned long long) (mem >> 20))
        .kv("macos", ver)
        .kv("build", build)
        .kv("rec_ws_mb", (unsigned long long) (m.dev ? m.dev.recommendedMaxWorkingSetSize >> 20 : 0))
        .kv("max_buf_mb", (unsigned long long) (m.dev ? m.dev.maxBufferLength >> 20 : 0))
        .kv("max_tg", (unsigned long long) (m.dev ? m.dev.maxThreadsPerThreadgroup.width : 0))
        .kv("family", "apple" + std::to_string(m.apple_family()))
        .emit();
}

// the first 16 hex digits of the sha256 of the file's first MB (a quick name for "the same file")
static std::string head_sha(const Gguf &g) {
    unsigned char d[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(g.data(), (CC_LONG) std::min<uint64_t>(g.file_size(), 1 << 20), d);
    char x[17];
    for (int i = 0; i < 8; ++i) snprintf(x + 2 * i, 3, "%02x", d[i]);
    return x;
}

static std::string base_name(const std::string &p) {
    const size_t k = p.find_last_of('/');
    return k == std::string::npos ? p : p.substr(k + 1);
}

static void log_error(int n, const std::string &rid, const char *stage, const std::string &reason) {
    LogLine l("error");
    if (n > 0) l.kv("n", n).kv("rid", rid);
    l.kv("stage", stage).kv("reason", reason).emit();
}

int main(int argc, char **argv) {
    @autoreleasepool {
        std::string model, table, ids_path, ref, outp, mode, rows_path, toks_path;
        int ctx = 0, from = 0, gen_n = 0, runs = 1, head = 0;
        std::string ctx_src = "default";   // log engine: --max-context (arg), the ids (ids), or the default
        std::string sample;
        bool seed_step = false;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto nxt = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
            if (a == "--model") model = nxt();
            else if (a == "--ple" || a == "--shard") table = nxt();
            else if (a == "--max-context") { ctx = atoi(nxt().c_str()); ctx_src = "arg"; }
            else if (a == "--ids") ids_path = nxt();
            else if (a == "--from") from = atoi(nxt().c_str());
            else if (a == "--ref") ref = nxt();
            else if (a == "--out") outp = nxt();
            else if (a == "--rows") rows_path = nxt();
            else if (a == "--toks") toks_path = nxt();
            else if (a == "--runs") runs = atoi(nxt().c_str());
            else if (a == "--sample") sample = nxt();
            else if (a == "--seed-step") seed_step = true;
            else if (a == "--head") head = atoi(nxt().c_str());
            else if (a == "--tensors" || a == "--score" || a == "--serve" || a == "--rcmp" || a == "--mem-check") mode = a;
            else if (a == "--gen") { mode = a; gen_n = atoi(nxt().c_str()); }
            else return usage();
        }
        if (model.empty() || mode.empty()) return usage();
        // ABYSS_CTX: the context when there is no --max-context (start.sh's small-Mac setting: 4096; the dashboard's
        // --max-context, saved in metal.json, still wins)
        if (ctx_src == "default" && getenv("ABYSS_CTX") && atoi(getenv("ABYSS_CTX")) > 0) {
            ctx = atoi(getenv("ABYSS_CTX"));
            ctx_src = "env";
        }
        std::vector<int32_t> ids;
        if (mode == "--score" || mode == "--gen" || mode == "--rcmp") {
            ids = read_ids(ids_path);
            if (ids.empty() || from < 1 || from > (int) ids.size()) {
                fprintf(stderr, "abyss-metal: --ids / --from\n");
                return 2;
            }
            if (mode == "--gen" && (gen_n < 1 || gen_n > (1 << 24))) {
                fprintf(stderr, "abyss-metal: --gen N: 1 .. 2^24\n");
                return 2;
            }
            const int need = mode == "--score" ? (int) ids.size() : from + gen_n + 4;   // + 4: MTP's window
            if (need > ctx) ctx_src = "ids";
            ctx = std::max(ctx, need);
        }
        // the preview is checked up to 8192 tokens of context: the default and the limit (ABYSS_CTX_UNCHECKED=1 lifts
        // the limit, for tests)
        const int CTX_CHECKED = 8192;
        if (ctx <= 0) ctx = CTX_CHECKED;
        if (ctx > CTX_CHECKED) {
            if (!(getenv("ABYSS_CTX_UNCHECKED") && atoi(getenv("ABYSS_CTX_UNCHECKED")) != 0)) {
                fprintf(stderr, "abyss-metal: context %d > %d: this preview is checked up to %d tokens "
                                "(ABYSS_CTX_UNCHECKED=1 to run anyway)\n", ctx, CTX_CHECKED, CTX_CHECKED);
                printf("ERR context %d > %d (the checked limit)\n", ctx, CTX_CHECKED);
                return 1;
            }
            fprintf(stderr, "abyss-metal: context %d > %d: not checked (ABYSS_CTX_UNCHECKED)\n", ctx, CTX_CHECKED);
        }

        const double t0 = now_ms();
        std::string err;
        Mtl m;
        Model md;
        const int LOG = log_level();
        if (!m.init(err)) {
            fprintf(stderr, "abyss-metal: system: %s\n", Mtl::system_line(m.dev).c_str());
            fprintf(stderr, "abyss-metal: cannot start Metal: %s\n", err.c_str());
            if (LOG) log_system(m), log_error(0, "", "init", err);
            printf("ERR %s\n", err.c_str());
            return 1;
        }
        fprintf(stderr, "abyss-metal: system: %s\n", Mtl::system_line(m.dev).c_str());
        if (LOG) log_system(m);
        // --mem-check: Mtl counts the buffers' bytes and makes none (Mtl::dry). A GGUF's load then reads its header
        // only (Gguf::open: the metadata and tensor table; the tensors' bytes are not read: no no-copy buffer, no
        // madvise of the weights). An MLX folder copies its weights into its buffers, so it is not taken here
        const bool dry = mode == "--mem-check";
        if (dry) {
            struct stat st;
            if (stat(model.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) {
                fprintf(stderr, "abyss-metal: --mem-check reads a GGUF only (an MLX folder's weights are copied to load it)\n");
                printf("ERR --mem-check: GGUF only\n");
                return 2;
            }
            m.dry = true;
        }
        if (!md.load(m, model, table, err)) {
            fprintf(stderr, "abyss-metal: cannot load the model: %s\n", err.c_str());
            if (LOG) log_error(0, "", "load", err);
            printf("ERR %s\n", err.c_str());
            return 1;
        }
        if (LOG) {
            LogLine l("model");
            if (md.mlx)   // an MLX dir: its weights as copied, and the PLE table's mapped shards
                l.kv("file", base_name(model)).kv("format", "mlx")
                    .kv("size_mb", (unsigned long long) (md.mlx_weight_bytes >> 20))
                    .kv("ple_mb", (unsigned long long) (md.mlx_ple_bytes >> 20)).kv("mtp", md.has_mtp);
            else
                l.kv("file", base_name(model)).kv("size_mb", (unsigned long long) (md.main_file().file_size() >> 20))
                    .kv("sha1m", head_sha(md.main_file())).kv("mtp", md.has_mtp);
            if (md.table_file())
                l.kv("engram", base_name(table)).kv("engram_mb", (unsigned long long) (md.table_file()->file_size() >> 20))
                    .kv("engram_sha1m", head_sha(*md.table_file()));
            else
                l.kv("engram", "-");
            l.emit();
        }
        if (mode == "--tensors") {
            if (md.mlx) {
                fprintf(stderr, "abyss-metal: --tensors reads a GGUF only\n");
                return 1;
            }
            print_tensors(md.main_file());
            if (md.table_file()) print_tensors(*md.table_file());
            return 0;
        }
        Engine e;
        if (!e.init(m, md, ctx, err)) {
            fprintf(stderr, "abyss-metal: cannot set up the engine: %s\n", err.c_str());
            if (LOG) log_error(0, "", "init", err);
            printf("ERR %s\n", err.c_str());
            return 1;
        }
        if (LOG) {   // log engine: every ABYSS_* set, then the values used and where each came from (env / arg / default)
            LogLine l("engine");
            l.kv("commit", ABYSS_COMMIT).kv("metallib", log_path(m.lib_path)).kv("mode", mode.substr(2));
            std::vector<std::string> env;
            for (char **p = environ; *p; ++p)
                if (strncmp(*p, "ABYSS_", 6) == 0) env.push_back(*p);
            std::sort(env.begin(), env.end());
            for (const std::string &x : env) {
                const size_t k = x.find('=');
                l.kv(("env." + x.substr(0, k)).c_str(), log_path(k == std::string::npos ? "" : x.substr(k + 1)));
            }
            auto src = [](const char *v) { return getenv(v) ? "env" : "default"; };
            const bool pon = getenv("ABYSS_PREFIX") && atoi(getenv("ABYSS_PREFIX")) != 0;
            l.kv("ctx", e.ctx()).kv("ctx_src", ctx_src)
                .kv("prefill", e.ub ? "gemm" : "gemv").kv("prefill_src", src("ABYSS_PREFILL"))
                .kv("prefill_small", e.ub ? prefill_small() : 0).kv("prefill_small_src", src("ABYSS_PREFILL_SMALL"))
                .kv("ubatch", e.ub).kv("ubatch_src", src("ABYSS_UBATCH"))
                .kv("ub_split", e.ub_split).kv("ub_split_src", src("ABYSS_UB_SPLIT"))
                .kv("mtp", mtp_wanted() && e.has_mtp()).kv("mtp_src", src("ABYSS_MTP"))
                .kv("prefix", pon).kv("prefix_src", src("ABYSS_PREFIX"))
                .kv("prefix_max", pon ? prefix_max() : 0).kv("prefix_max_src", src("ABYSS_PREFIX_MAX"))
                .kv("prefix_live", !getenv("ABYSS_PREFIX_LIVE") || atoi(getenv("ABYSS_PREFIX_LIVE")) != 0)
                .kv("prefix_live_src", src("ABYSS_PREFIX_LIVE"))
                .kv("ple", md.ple_host ? "host" : "gpu").kv("ple_src", src("ABYSS_PLE"))
                .emit();
        }
        {   // all of the weights and buffers must fit in the GPU's working set, or the page-in thrashes
            uint64_t need = m.tracked_bytes();
            // serve's conversation cache (ABYSS_PREFIX=1): its snapshots, allocated as it goes - at most one more than
            // the checkpoints (a save's buffer is taken before the oldest checkpoint is dropped)
            uint64_t ck = 0;
            if (mode == "--serve" && getenv("ABYSS_PREFIX") && atoi(getenv("ABYSS_PREFIX")) != 0) {
                ck += (uint64_t) (prefix_max() + 1) * e.snap_bytes();
                // ABYSS_PREFIX_CHECK=1: its 2 buffers (check_resume)
                if (getenv("ABYSS_PREFIX_CHECK") && atoi(getenv("ABYSS_PREFIX_CHECK")) != 0) ck += 2 * e.snap_bytes();
            }
            // 0.2.7 (#75): the nc-check's buffers, made after make_resident and freed after each encode (at most this
            // many bytes at once). The KV cache is not here: every layer's K / V / ik / pooled are made in Engine::init
            // for the whole context (tracked)
            const uint64_t ncc = e.nc_check ? e.ncc_bytes_max() : 0;
            need += ck + ncc;
            // the limit: sysctl iogpu.wired_limit_mb when set, else Metal's recommendedMaxWorkingSetSize (macOS's
            // default, which changes with its version: 27.2.1 10922 MB, 27.3 12124 MB on a 16 GB Mac (#75)).
            // ABYSS_TEST_WSET_MB / ABYSS_TEST_WIRED_MB / ABYSS_TEST_MEM_MB pretend the device's value, the sysctl and
            // the Mac's memory (to try this check on a large Mac)
            const uint64_t rec = getenv("ABYSS_TEST_WSET_MB") ? strtoull(getenv("ABYSS_TEST_WSET_MB"), nullptr, 10) * 1048576
                                                              : (uint64_t) m.dev.recommendedMaxWorkingSetSize;
            const long long wired = getenv("ABYSS_TEST_WIRED_MB") ? atoll(getenv("ABYSS_TEST_WIRED_MB")) : Mtl::wired_limit_mb();
            const uint64_t mem_mb = getenv("ABYSS_TEST_MEM_MB") ? strtoull(getenv("ABYSS_TEST_MEM_MB"), nullptr, 10)
                                                                : (uint64_t) [NSProcessInfo processInfo].physicalMemory / 1048576;
            const MemFit f = mem_fit(need, rec, wired, mem_mb);
            const std::string macos = Mtl::macos_version();
            // the estimate and its basis, at every start (the limit's source and the macOS version: the default moves)
            fprintf(stderr,
                    "abyss-metal: memory: need %llu MB (buffers %llu, nc-check %llu, snapshots %llu; ctx %d) + margin %llu MB, "
                    "limit %llu MB from %s (iogpu.wired_limit_mb %lld, recommendedMaxWorkingSetSize %llu MB, macOS %s, "
                    "memory %llu MB): %s\n",
                    (unsigned long long) f.need_mb, (unsigned long long) (m.tracked_bytes() >> 20),
                    (unsigned long long) (ncc >> 20), (unsigned long long) (ck >> 20), e.ctx(),
                    (unsigned long long) MEM_MARGIN_MB, (unsigned long long) f.lim_mb,
                    f.source[0] == 's' ? "the sysctl" : "Metal (the sysctl is 0: the macOS default)", wired,
                    (unsigned long long) (rec >> 20), macos.c_str(), (unsigned long long) mem_mb,
                    f.fits ? "fits" : "does not fit");
            if (LOG) {   // log memory: the check's terms by the buffers' labels (MB)
                std::map<std::string, uint64_t> by = m.bytes_by_label();
                const uint64_t w = md.mlx ? md.mlx_weight_bytes : md.main_file().map_size(),
                               eg = md.mlx ? md.mlx_ple_bytes : md.table_file() && !md.ple_host ? md.table_file()->map_size() : 0;
                uint64_t kv = 0, st = 0, sc = 0;
                for (auto &x : by) {
                    if (x.first.empty() || x.first == "mlx") continue;   // the weights and engram
                    if (x.first == "K" || x.first == "V" || x.first == "ik" || x.first == "pooled") kv += x.second;
                    else if (x.first == "conv_state" || x.first == "ssm_state") st += x.second;
                    else sc += x.second;
                }
                LogLine("memory").kv("weights_mb", w / 1048576.0).kv("engram_mb", eg / 1048576.0).kv("kv_mb", kv / 1048576.0)
                    .kv("state_mb", st / 1048576.0).kv("scratch_mb", sc / 1048576.0).kv("ckpt_mb", ck / 1048576.0)
                    .kv("ncc_mb", ncc / 1048576.0).kv("total_mb", need / 1048576.0).kv("rec_ws_mb", rec / 1048576.0)
                    .kv("wired_mb", wired).kv("lim_mb", (unsigned long long) f.lim_mb).kv("lim_src", f.source)
                    .kv("margin_mb", (unsigned long long) MEM_MARGIN_MB).kv("macos", macos).kv("fits", f.fits).emit();
            }
            if (dry) {   // --mem-check: one line for start.sh, then out
                printf("MEMCHECK need_mb=%llu margin_mb=%llu lim_mb=%llu source=%s wired_mb=%lld rec_mb=%llu mem_mb=%llu "
                       "macos=%s ctx=%d fits=%d suggest_mb=%llu too_small=%d\n",
                       (unsigned long long) f.need_mb, (unsigned long long) MEM_MARGIN_MB, (unsigned long long) f.lim_mb,
                       f.source, wired, (unsigned long long) (rec >> 20), (unsigned long long) mem_mb, macos.c_str(),
                       e.ctx(), f.fits ? 1 : 0, (unsigned long long) f.suggest_mb, f.too_small ? 1 : 0);
                return f.fits ? 0 : 3;
            }
            if (!f.fits) {
                fprintf(stderr,
                        "abyss-metal: need %llu MB of GPU memory (weights + KV + work buffers, ctx %d) and %llu MB to spare, "
                        "but the limit is %llu MB.\n",
                        (unsigned long long) f.need_mb, e.ctx(), (unsigned long long) MEM_MARGIN_MB, (unsigned long long) f.lim_mb);
                if (!f.too_small)
                    fprintf(stderr,
                            "  raise the limit (until the next restart):  sudo sysctl iogpu.wired_limit_mb=%llu\n"
                            "  (this Mac has %llu MB; leave several GB for macOS and other apps)\n",
                            (unsigned long long) f.suggest_mb, (unsigned long long) mem_mb);
                else
                    fprintf(stderr, "  this Mac has %llu MB of memory, which is probably too small for this model.\n",
                            (unsigned long long) mem_mb);
                fprintf(stderr, "  a smaller --max-context or ABYSS_UBATCH=256 needs a little less; with ABYSS_PLE=host, ABYSS_MTP=0 and\n"
                                "  ABYSS_EMBED=host leave the MTP layer out and keep token_embd on the host.\n");
                // v0.2.3: a warning, and it goes on (macOS may still find the room; start.sh stops first, with the
                // same advice, unless --force)
                if (LOG) log_error(0, "", "memory", "need " + std::to_string(f.need_mb) + " MB + margin " +
                                                        std::to_string(MEM_MARGIN_MB) + " MB, limit " +
                                                        std::to_string(f.lim_mb) + " MB from " + f.source + " (going on)");
                fprintf(stderr, "abyss-metal: going on anyway; if loading fails or generation stalls, see the advice above\n");
            }
        }
        // 0.2.7 (#75): the pipelines the first request uses - the prefill's and decode's, then the NC-column kernels'
        // (and their fallbacks') - built in the background from here, so that the request does not wait for the
        // compiler (a cold shader cache: after an install or a macOS update); one not done yet when the request needs
        // it is waited for (Mtl::pso). ABYSS_PSO_WARM=0: made on first use, as before
        if (!(getenv("ABYSS_PSO_WARM") && atoi(getenv("ABYSS_PSO_WARM")) == 0) && mode != "--tensors") {
            const double tw = now_ms();
            const int nr = m.warm(e.run_kernel_names());
            const int nn = m.warm(e.nc_kernel_names());
            // ms: the time warm() itself took on this thread (the load's share; the pipelines are built elsewhere)
            if (LOG) LogLine("warm").kv("pipelines", nr + nn).kv("run", nr).kv("nc", nn).kv("ms", now_ms() - tw, 2).emit();
        }
        if (!m.make_resident(err)) {
            fprintf(stderr, "abyss-metal: cannot make the buffers resident: %s\n", err.c_str());
            if (LOG) log_error(0, "", "resident", err);
            printf("ERR %s\n", err.c_str());
            return 1;
        }
        fprintf(stderr, "abyss-metal: loaded in %.1f s, ctx %d, %.2f GB resident%s\n", (now_ms() - t0) / 1000, e.ctx(),
                m.tracked_bytes() / 1e9, e.barriers ? ", barriers" : "");
        if (e.ub) fprintf(stderr, "abyss-metal: prefill as GEMM, ubatch %d\n", e.ub);
        if (getenv("ABYSS_MEM")) m.print_buffers();
        Runner r{&m, &md, &e};

        if ((e.score_gemm || e.layers_run > 0) && !e.ub) {
            fprintf(stderr, "abyss-metal: ABYSS_SCORE=gemm and ABYSS_LAYERS need ABYSS_PREFILL=gemm\n");
            return 1;
        }
        if (mode == "--rcmp") {   // 1-3: R after ABYSS_LAYERS layers, encode (a position at a time) vs encode_ub
            const int n = from;
            if (!e.ub || n > e.ub || !e.rsave(0)) {
                fprintf(stderr, "abyss-metal: --rcmp needs ABYSS_PREFILL=gemm, --from <= the ubatch and MTP's Rsave\n");
                return 1;
            }
            for (int i = 0; i < n; ++i)
                if (ids[i] < 0 || ids[i] >= md.hp.n_vocab) {
                    fprintf(stderr, "abyss-metal: token id %d out of the vocabulary\n", ids[i]);
                    return 1;
                }
            memcpy(e.hist(), ids.data(), (size_t) n * 4);   // hist holds ctx + 1 (from + 4 here)
            const size_t hcE = (size_t) md.hp.hc * md.hp.E;
            std::vector<float> a((size_t) n * hcE);
            std::vector<uint32_t> ea((size_t) n * md.hp.n_used);   // the last layer's experts, a set per position
            std::vector<float> margin(n);
            for (int p = 0; p < n; ++p) @autoreleasepool {
                id<MTLComputeCommandEncoder> enc;
                id<MTLCommandBuffer> cb = e.begin(enc);
                e.encode(enc, p, false, false, 0, 0);
                e.end(cb, enc);
                if (!Runner::wait_ok(cb, err)) {
                    fprintf(stderr, "abyss-metal: %s\n", err.c_str());
                    return 1;
                }
                memcpy(&a[(size_t) p * hcE], e.rsave(0), hcE * 4);
                for (int j = 0; j < md.hp.n_used; ++j) ea[(size_t) p * md.hp.n_used + j] = e.eids(0)[j];
                {   // the router margin: k-th minus (k+1)-th logit
                    std::vector<float> lg(e.rlogits(0), e.rlogits(0) + md.hp.n_exp);
                    std::nth_element(lg.begin(), lg.begin() + md.hp.n_used, lg.end(), std::greater<float>());
                    const float kp1 = lg[md.hp.n_used];
                    const float kth = *std::min_element(lg.begin(), lg.begin() + md.hp.n_used);
                    margin[p] = kth - kp1;
                }
            }
            e.r_flush = true;
            std::vector<id<MTLCommandBuffer>> cbs;
            e.encode_ub(0, n, false, cbs);
            for (id<MTLCommandBuffer> cb : cbs)
                if (!Runner::wait_ok(cb, err)) {
                    fprintf(stderr, "abyss-metal: %s\n", err.c_str());
                    return 1;
                }
            // per position: |a - b| / |a| (L2), the largest |a - b| and |a|; then over the n positions
            double sd = 0, sa = 0, mx = 0, ma = 0, worst = 0;
            int wp = 0;
            for (int p = 0; p < n; ++p) {
                const float *x = &a[(size_t) p * hcE], *y = e.R(p);
                double d2 = 0, a2 = 0, m1 = 0;
                for (size_t i = 0; i < hcE; ++i) {
                    const double d = (double) x[i] - y[i];
                    d2 += d * d;
                    a2 += (double) x[i] * x[i];
                    m1 = std::max(m1, std::fabs(d));
                    ma = std::max(ma, (double) std::fabs(x[i]));
                }
                sd += d2;
                sa += a2;
                mx = std::max(mx, m1);
                const double rel = std::sqrt(d2 / std::max(a2, 1e-30));
                if (rel > worst) worst = rel, wp = p;
                if (getenv("ABYSS_RCMP_ROWS")) printf("RROW %d rel %.3e maxabs %.3e\n", p, rel, m1);
            }
            {   // routed expert sets of the last layer run, gemv vs gemm
                int nd = 0;
                for (int p = 0; p < n; ++p) {
                    std::vector<uint32_t> x(&ea[(size_t) p * md.hp.n_used], &ea[(size_t) (p + 1) * md.hp.n_used]),
                        y(e.eids(p), e.eids(p) + md.hp.n_used);
                    std::sort(x.begin(), x.end());
                    std::sort(y.begin(), y.end());
                    if (x != y) {
                        ++nd;
                        printf("EIDS differ at %d (gemv margin k-th - (k+1)-th %.3e)\n", p, margin[p]);
                    }
                }
                float mmin = 1e30f;
                int pm = 0;
                for (int p = 0; p < n; ++p) if (margin[p] < mmin) mmin = margin[p], pm = p;
                printf("EIDS %d of %d positions differ; smallest gemv margin %.3e (pos %d)\n", nd, n, mmin, pm);
            }
            printf("RCMP layers %d positions %d rel %.3e worst %.3e (pos %d) maxabs %.3e max|R| %.3e\n",
                   e.layers_run > 0 ? std::min(e.layers_run, md.hp.L) : md.hp.L, n, std::sqrt(sd / std::max(sa, 1e-30)), worst, wp, mx, ma);
            return 0;
        }

        if (mode == "--score") {
            TopkScore sc;
            if (!sc.open(ref.c_str(), outp.c_str(), err)) {
                fprintf(stderr, "abyss-metal: %s\n", err.c_str());
                return 1;
            }
            const int n = (int) ids.size();
            for (int32_t t : ids)
                if (t < 0 || t >= md.hp.n_vocab) {
                    fprintf(stderr, "abyss-metal: token id %d out of the vocabulary\n", t);
                    return 1;
                }
            memcpy(e.hist(), ids.data(), n * 4);
            const double ts = now_ms();
            if (e.score_gemm) {   // 1-1: the whole text as GEMM ubatches, the scored rows' logits from the GEMM path too
                // ABYSS_UB_START: the first ubatch's length (the ubatch edges moved onto the scored rows)
                int t0 = getenv("ABYSS_UB_START") ? atoi(getenv("ABYSS_UB_START")) : e.ub;
                t0 = std::max(1, std::min(t0, e.ub));
                r.pre_reset();
                for (int p = 0, T = t0; p < n - 1; p += T, T = e.ub) @autoreleasepool {
                    T = std::min(T, n - 1 - p);
                    const bool rows = p + T - 1 >= from - 1;   // this ubatch holds scored rows
                    std::vector<id<MTLCommandBuffer>> cbs;
                    e.encode_ub(p, T, false, cbs, rows);
                    for (id<MTLCommandBuffer> cb : cbs) r.pre_keep(cb);
                    if (!rows) continue;
                    // x_ is the next ubatch's too: its logits all taken before that is encoded
                    for (int c0 = std::max(0, from - 1 - p); c0 < T; c0 += Engine::SC) {
                        const int nc = std::min(Engine::SC, T - c0);
                        id<MTLCommandBuffer> cb = e.encode_logits(c0, nc);
                        if (!Runner::wait_ok(cb, err) || !r.prefill_ok(err)) {
                            fprintf(stderr, "abyss-metal: %s\n", err.c_str());
                            return 1;
                        }
                        for (int j = 0; j < nc; ++j) sc.row(e.slogits(j), md.hp.n_vocab, ids[p + c0 + j + 1]);
                    }
                }
                if (!r.prefill_ok(err)) {
                    fprintf(stderr, "abyss-metal: %s\n", err.c_str());
                    return 1;
                }
                sc.close();
                if (!rows_path.empty() && !sc.write_rows(rows_path.c_str())) fprintf(stderr, "abyss-metal: cannot write %s\n", rows_path.c_str());
                printf("%s | %.1f s (gemm, ubatch %d, first %d)\n", sc.summary().c_str(), (now_ms() - ts) / 1000, e.ub, t0);
                return 0;
            }
            r.pre_reset();
            r.prefill(0, from - 1, false);
            if (!r.prefill_ok(err)) {
                fprintf(stderr, "abyss-metal: %s\n", err.c_str());
                return 1;
            }
            for (int p = from - 1; p <= n - 2; ++p) @autoreleasepool {
                id<MTLComputeCommandEncoder> enc;
                id<MTLCommandBuffer> cb = e.begin(enc);
                e.encode(enc, p, true, false, 0);
                e.end(cb, enc);
                if (!Runner::wait_ok(cb, err)) {
                    fprintf(stderr, "abyss-metal: %s\n", err.c_str());
                    return 1;
                }
                sc.row(e.logits(), md.hp.n_vocab, ids[p + 1]);
            }
            sc.close();
            if (!rows_path.empty() && !sc.write_rows(rows_path.c_str())) fprintf(stderr, "abyss-metal: cannot write %s\n", rows_path.c_str());
            printf("%s | %.1f s\n", sc.summary().c_str(), (now_ms() - ts) / 1000);
            return 0;
        }

        if (mode == "--gen") {
            bool mtp_set = false;
            const bool mtp = mtp_wanted(&mtp_set) && (mtp_set || e.has_mtp());
            std::vector<int32_t> prompt(ids.begin(), ids.begin() + from);
            // the GEN line's keys (unknown words are skipped, as serve does); no seed: one from the clock
            bool seed_given = false;
            abyss::host::SamplingParams sp = abyss::host::parse_keys(sample, &seed_given);
            if (!seed_given) sp.seed = abyss::host::request_seed(g_seed_count, mach_absolute_time());
            for (int k = 0; k < runs; ++k) {
                r.samp = sp;
                if (seed_step) r.samp.seed = sp.seed + (uint64_t) k;
                if (r.host_picks()) fprintf(stderr, "abyss-metal: sampling %s\n", samp_str(r.samp).c_str());
                std::vector<int32_t> toks;
                double pp = 0, dec = 0;
                int ng = 0;
                bool stopped = false;
                auto on_t = [&](int t) { toks.push_back(t); return true; };
                const bool ok = mtp ? r.generate_spec(prompt, gen_n, on_t, pp, dec, ng, stopped, err)
                                    : r.generate(prompt, gen_n, on_t, pp, dec, ng, stopped, err);
                if (!ok) {
                    fprintf(stderr, "abyss-metal: %s\n", err.c_str());
                    return 1;
                }
                char extra[512] = "";
                if (mtp)
                    snprintf(extra, sizeof extra,
                             " mtp accepted %d/%d (%.3f) iters %d gpu %.3f ms/iter auto off %d sw %d a* %.3f (%.2f / %.2f ms)",
                             r.mtp_accepted, r.mtp_drafts, r.mtp_drafts ? (double) r.mtp_accepted / r.mtp_drafts : 0.0,
                             r.mtp_iters, r.mtp_iters ? (r.gpu_dec_ms - r.gpu_off_ms) / r.mtp_iters : 0.0, r.auto_off,
                             r.auto_sw, r.auto_thr, r.auto_it_ms, r.auto_tok_ms);
                if (r.host_picks())
                    snprintf(extra + strlen(extra), sizeof extra - strlen(extra), " sample %.4f ms/pick (%d)",
                             r.samp_n ? r.samp_ms / r.samp_n : 0.0, r.samp_n);
                if (mtp && e.mtp_keep_logits)
                    snprintf(extra + strlen(extra), sizeof extra - strlen(extra), " conf>=0.75 %d/%d accepted %d (%.3f)",
                             r.mtp_conf_n, r.mtp_drafts, r.mtp_conf_acc,
                             r.mtp_conf_n ? (double) r.mtp_conf_acc / r.mtp_conf_n : 0.0);
                if (mtp && e.mtp_keep_logits)
                    snprintf(extra + strlen(extra), sizeof extra - strlen(extra),
                             " buckets <0.3 %d/%d 0.3-0.5 %d/%d 0.5-0.75 %d/%d >=0.75 %d/%d", r.conf_acc[0], r.conf_n[0],
                             r.conf_acc[1], r.conf_n[1], r.conf_acc[2], r.conf_n[2], r.conf_acc[3], r.conf_n[3]);
                printf("GEN run %d tokens %d md5 %s prefill %.1f ms (%.1f tok/s) decode %.1f tok/s gpu %.3f ms/tok therm %d%s%s\n",
                       k, ng, md5_of(toks).c_str(), pp, (from - 1) * 1000.0 / std::max(pp, 1e-9),
                       ng > 1 ? (ng - 1) * 1000.0 / dec : 0.0, ng > 1 ? r.gpu_dec_ms / (ng - 1) : 0.0,
                       (int) [[NSProcessInfo processInfo] thermalState], stopped ? " (stop)" : "", extra);
                fprintf(stderr, "%s\n", e.nc_check_line().c_str());   // 0.2.6: the NC kernels' check on this GPU
                fprintf(stderr, "%s\n", m.pso_line().c_str());          // 0.2.7 (#75): the pipelines' time so far
                if (head > 0) {
                    printf("HEAD run %d seed %llu:", k, (unsigned long long) r.samp.seed);
                    for (int i = 0; i < std::min(head, (int) toks.size()); ++i) printf(" %d", toks[i]);
                    printf("\n");
                }
                if (mtp && r.eid_layers) {
                    // the bytes a column reads: the weights of layers 0..L-1 apart from the routed experts, the head, and
                    // the routed experts it chose (n_used an expert-layer); 2 columns: the union of the experts
                    auto nb = [](const WRef &w) { return (double) (w.ok() ? w.nbytes : 0); };
                    double other = 0, expl = 0;
                    for (int il = 0; il < md.hp.L; ++il) {
                        const Layer &l = md.layers[il];
                        for (const WRef *w : {&l.hc_attn_norm, &l.hc_attn_di, &l.hc_attn_up, &l.hc_ffn_norm, &l.hc_ffn_di,
                                              &l.hc_ffn_up, &l.qkvz, &l.ba, &l.ssm_a, &l.dt_bias, &l.ssm_norm, &l.conv1d,
                                              &l.ssm_out, &l.wq, &l.wk, &l.wv, &l.wo, &l.q_norm, &l.k_norm, &l.iq_proj,
                                              &l.ik_proj, &l.iq_norm, &l.ik_norm, &l.router, &l.sh_gate_inp, &l.gate_sh,
                                              &l.up_sh, &l.down_sh, &l.ple_key, &l.ple_value, &l.ple_conv, &l.ple_nk,
                                              &l.ple_nq, &l.ple_nc})
                            other += nb(*w);
                        expl += (nb(l.gate_exps) + nb(l.up_exps) + nb(l.down_exps)) / md.hp.n_exp;
                    }
                    const double head = nb(md.output) + nb(md.out_hc_norm) + nb(md.out_hc_down) + nb(md.out_hc_up);
                    const double ex1 = expl / md.hp.L;   // an expert of a layer (the mean over the layers)
                    const double per_un = r.eid_un / r.eid_layers;
                    printf("BYTES other %.1f MB head %.1f MB expert %.3f MB (x%d x%d layers = %.1f MB) union %.2f/%d "
                           "-> 1 col %.1f MB, 2 col %.1f MB (+%.1f MB)\n",
                           other / 1e6, head / 1e6, ex1 / 1e6, md.hp.n_used, md.hp.L, ex1 * md.hp.n_used * md.hp.L / 1e6,
                           per_un, md.hp.n_used, (other + head + ex1 * md.hp.n_used * md.hp.L) / 1e6,
                           (other + head + ex1 * per_un * md.hp.L) / 1e6, ex1 * (per_un - md.hp.n_used) * md.hp.L / 1e6);
                }
                r.tm_print(mtp ? "iter" : "tok", dec * r.tm.n / std::max(1, mtp ? r.mtp_iters : ng - 1));
                if (mtp) r.chain_print(from);
                fflush(stdout);
                if (k == 0 && !toks_path.empty())
                    if (FILE *f = fopen(toks_path.c_str(), "w")) {
                        for (int32_t t : toks) fprintf(f, "%d\n", t);
                        fclose(f);
                    }
                if (e.profile) {
                    r.prof_print(k);
                    r.prof_reset();
                }
                if (e.count && k == 0) {
                    int tot = 0;
                    for (auto &kv : e.disp_count) {
                        fprintf(stderr, "DISPATCH %-14s %d\n", kv.first.c_str(), kv.second);
                        tot += kv.second;
                    }
                    fprintf(stderr, "DISPATCH total %d groups %d\n", tot, e.groups());
                }
            }
            return 0;
        }

        // --serve
        setvbuf(stdout, nullptr, _IOLBF, 0);
        // server.py ends the engine with QUIT or by closing stdin (EOF): a Ctrl-C in its terminal or a signal to the
        // group must not cut a request in half, nor a write to a closed pipe end it (CUDA 版 Abyss の generate.cpp
        // の serve と同じ)
        signal(SIGINT, SIG_IGN);
        signal(SIGTERM, SIG_IGN);
        signal(SIGPIPE, SIG_IGN);
        int req_n = 0, last_n = 0;          // log req's n: the GEN lines so far
        std::string last_finish = "-", last_rid = "-";
        int ncc_seen = 0;   // the NC kernels' checks reported so far (stderr)
        bool eof_mid = false;               // stdin ended while a request was generating
        const char *exit_reason = "eof";
        // ABYSS_MTP (on by default): the MTP drafts (generate_spec) here as in --gen; a request too near the context's end goes token
        // by token (a verify writes up to 2 positions past the last token it emits)
        bool serve_mtp = mtp_wanted();
        if (serve_mtp && !e.has_mtp()) {
            fprintf(stderr, "abyss-metal: ABYSS_MTP: the GGUF has no MTP block; token by token\n");
            serve_mtp = false;
        }
        // the measurement switches are not for serve: ABYSS_MTP_VCOLS > 2 leaves the extra columns' steps in the state
        // that the next request would continue from (live), ABYSS_MTP_CHAIN >= 2 runs into an ERR near the context's end
        if ((getenv("ABYSS_MTP_VCOLS") && atoi(getenv("ABYSS_MTP_VCOLS")) > 2) ||
            (getenv("ABYSS_MTP_CHAIN") && atoi(getenv("ABYSS_MTP_CHAIN")) >= 2)) {
            fprintf(stderr, "abyss-metal: ABYSS_MTP_VCOLS > 2 and ABYSS_MTP_CHAIN >= 2 are measurement switches, not for --serve\n");
            printf("ERR ABYSS_MTP_VCOLS / ABYSS_MTP_CHAIN are not for --serve\n");
            return 1;
        }
        fprintf(stderr, "abyss-metal: serve, %s\n", serve_mtp ? "MTP on" : "MTP off");
        r.check = getenv("ABYSS_PREFIX_CHECK") && atoi(getenv("ABYSS_PREFIX_CHECK")) != 0;
        // v0.1.2, the conversation cache (metal/host/prefix_cache.hpp; CUDA 版 Abyss の qwen4exp の会話キャッシュと
        // 同じ決まり): ABYSS_PREFIX=1 turns it on (0, the default until checked: every request reads from 0).
        // ABYSS_PREFIX_MAX=N checkpoints (6); ABYSS_PREFIX_LIVE=0: never continue from the last request's state (its
        // answer went through the decode, whose bits are not the GEMM prefill's: with ABYSS_PREFILL=gemm the next
        // turn's tokens may differ from ABYSS_PREFIX=0's), only from checkpoints
        const bool prefix_on = getenv("ABYSS_PREFIX") && atoi(getenv("ABYSS_PREFIX")) != 0;
        const bool prefix_live = !getenv("ABYSS_PREFIX_LIVE") || atoi(getenv("ABYSS_PREFIX_LIVE")) != 0;
        // MTP's rows in every prompt read and at the end of each answer only for the cache (a later request resumes
        // on them); without it, each request writes its own
        r.mtp_rows = serve_mtp && prefix_on;
        abyss::host::PrefixCacheConfig pcfg;
        if (!prefix_on) pcfg.max_checkpoints = 0;
        else pcfg.max_checkpoints = prefix_max();
        abyss::host::PrefixCache cache(pcfg);
        std::map<int, id<MTLBuffer>> snaps;   // the checkpoints' snapshots by handle
        std::vector<id<MTLBuffer>> snap_pool;  // freed ones, for the next save (the GPU's copies are in order)
        int snap_n = 0;                        // snapshots allocated
        auto take_dropped = [&]() {
            for (int h : cache.take_dropped()) {
                auto it = snaps.find(h);
                if (it == snaps.end()) continue;
                snap_pool.push_back(it->second);
                snaps.erase(it);
            }
        };
        if (prefix_on)
            fprintf(stderr, "abyss-metal: prefix cache on, %d checkpoints of %.1f MB%s\n", pcfg.max_checkpoints,
                    e.snap_bytes() / 1e6, prefix_live ? "" : ", no live state");
        id<MTLBuffer> last_snap = nil;   // the buffer on_save gave last (on_saved files it)
        r.on_save = [&](int64_t) -> id<MTLBuffer> {
            if (!snap_pool.empty()) {
                last_snap = snap_pool.back();
                snap_pool.pop_back();
            } else {
                ++snap_n;
                last_snap = e.snap_alloc();
            }
            return last_snap;
        };
        printf("INFO engine=abyss-metal ctx=%d\n", e.ctx());
        printf("READY %d stop\n", e.ctx());
        char *line = nullptr;
        size_t cap = 0;
        while (getline(&line, &cap, stdin) > 0) @autoreleasepool {
            std::string s(line);
            while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
            if (s == "QUIT") {
                exit_reason = "quit";
                break;
            }
            if (s == "STOP" || s.empty()) continue;
            if (s.compare(0, 4, "GEN ") != 0) {
                if (LOG) log_error(0, "", "request", "unknown command");
                printf("ERR unknown command\n");
                continue;
            }
            r.log_n = ++req_n;
            std::istringstream in(s.substr(4));
            int max_new = 0;
            in >> max_new;
            std::string tok, ids_s;
            // k=v words before the ids: the sampler keys (abyss::host::parse_keys, every one server.py sends); the
            // others (think_end, stop_ids, ...) are skipped
            std::string keys;
            while (in >> tok) {
                if (!ids_s.empty()) keys += ids_s + " ";
                ids_s = tok;
            }
            // prefill=gemv (a test key, server.py never sends it): the prompt read by the encode path from 0 even on
            // a gemm serve, without the cache - which is cleared first: the read rewrites the cells [0, n), and a
            // checkpoint left behind would resume over them.  Nothing saved, no live state after it
            bool gemv_read = false;
            std::string rid = "-";   // server.py's request id (rid=<n>), for the log
            {
                std::istringstream ks(keys);
                std::string w;
                bool bad = false;
                while (ks >> w) {
                    if (w.compare(0, 4, "rid=") == 0) rid = w.substr(4);
                    if (w.compare(0, 8, "prefill=") == 0) {
                        if (w == "prefill=gemv") gemv_read = true;
                        else if (w != "prefill=gemm") bad = true;
                    }
                }
                if (bad) {
                    if (LOG) log_error(req_n, rid, "request", "prefill= takes gemv or gemm");
                    printf("ERR prefill= takes gemv or gemm\n");
                    continue;
                }
            }
            bool seed_given = false;
            abyss::host::SamplingParams sp = abyss::host::parse_keys(keys, &seed_given);
            if (!seed_given) sp.seed = abyss::host::request_seed(g_seed_count, mach_absolute_time());
            r.samp = sp;
            if (r.host_picks()) fprintf(stderr, "abyss-metal: sampling %s\n", samp_str(sp).c_str());   // server.py's engine log
            std::vector<int32_t> prompt;
            {
                std::stringstream ss(ids_s);
                std::string x;
                while (std::getline(ss, x, ','))
                    if (!x.empty()) prompt.push_back(atoi(x.c_str()));
            }
            if (max_new <= 0) {
                if (LOG) log_error(req_n, rid, "request", "max_new must be at least 1");
                printf("ERR max_new must be at least 1\n");
                continue;
            }
            if (!r.check_prompt(prompt, err)) {   // also prompt + 1 <= ctx: max_new >= 1 below
                if (LOG) log_error(req_n, rid, "request", err);
                printf("ERR %s\n", err.c_str());
                continue;
            }
            max_new = std::min(max_new, e.ctx() - (int) prompt.size());
            bool stop_req = false, quit_req = false;
            auto on_tok = [&](int t) {
                printf("T %d\n", t);
                struct pollfd pf{0, POLLIN, 0};
                if (poll(&pf, 1, 0) > 0) {   // a STOP line while generating
                    ssize_t k = getline(&line, &cap, stdin);
                    if (k > 0 && strncmp(line, "STOP", 4) == 0) stop_req = true;
                    // QUIT: stop here (generate waits for the buffer in flight), then leave
                    if (k > 0 && strncmp(line, "QUIT", 4) == 0) stop_req = quit_req = true;
                    // EOF (server.py gone): nobody reads the rest; stop here and leave
                    if (k <= 0) eof_mid = stop_req = quit_req = true;
                }
                return !stop_req;
            };
            double pp = 0, dec = 0;
            int ng = 0;
            bool stopped = false;
            abyss::host::PrefixCache::Plan plan;
            if (gemv_read) {
                cache.clear();
                take_dropped();
                plan.resume = 0;
                plan.from = abyss::host::PrefixCache::kFresh;
            } else {
                plan = cache.begin(prompt);
                take_dropped();
            }
            r.force_nc = gemv_read;
            const int reused = (int) plan.resume;
            r.read_from = reused;
            r.restore = plan.from >= 0 ? snaps.at(plan.from) : nil;
            r.save_at = plan.save_at;
            std::vector<int64_t> saved_at;
            r.on_saved = [&](int64_t L) {
                const int h = cache.saved(L);
                saved_at.push_back(L);
                if (h >= 0) snaps[h] = last_snap;
                else snap_pool.push_back(last_snap);
                take_dropped();
            };
            if (prefix_on)
                printf("PP %d %zu 0 0 %d 0\n", reused, prompt.size(), reused);
            else
                printf("PP 0 %zu 0 0\n", prompt.size());
            const bool spec = serve_mtp && (int64_t) prompt.size() + max_new + 2 <= e.ctx();
            const bool ok = spec ? r.generate_spec(prompt, max_new, on_tok, pp, dec, ng, stopped, err)
                                 : r.generate(prompt, max_new, on_tok, pp, dec, ng, stopped, err);
            // the cache: live is what the state stepped through; without MTP's rows for its answer (token by token
            // with MTP on) or with ABYSS_PREFIX_LIVE=0, no live state (the checkpoints stay either way)
            {
                std::vector<int32_t> consumed;
                if (ok) consumed.assign(e.hist(), e.hist() + r.fed);
                if (!gemv_read) cache.finish(consumed, ok && prefix_live && (spec || !serve_mtp));
            }
            r.force_nc = false;
            if (prefix_on) {
                // the prompt's prefixes for a later count of what a cache of several conversations would reuse:
                // FNV-1a 64 of the token ids [0, 256 k) for every k with 256 k <= n (the ids, never the text)
                std::string hs;
                uint64_t hv = 1469598103934665603ull;
                for (size_t i = 0; i < prompt.size(); ++i) {
                    const uint32_t t = (uint32_t) prompt[i];
                    for (int b = 0; b < 4; ++b) hv = (hv ^ ((t >> (8 * b)) & 0xff)) * 1099511628211ull;
                    if ((i + 1) % 256 == 0) {
                        char x[20];
                        snprintf(x, sizeof x, "%s%016llx", hs.empty() ? "" : ",", (unsigned long long) hv);
                        hs += x;
                    }
                }
                fprintf(stderr, "abyss-metal: prompt n %zu h256 %s\n", prompt.size(), hs.empty() ? "-" : hs.c_str());
            }
            if (prefix_on)
                // the Metal allocation (the device's currentAllocatedSize): the snapshots' growth shows here
                fprintf(stderr, "abyss-metal: prefix %s resume %d of %zu%s, saved [%s], prefill gpu %.1f ms (%s), %d checkpoints (%d buffers), metal %.0f MB\n",
                        gemv_read ? "gemv-read" : plan.from == abyss::host::PrefixCache::kFresh ? "fresh" : plan.from == abyss::host::PrefixCache::kLive ? "live" : "checkpoint",
                        reused, prompt.size(), r.row_rewritten ? " (MTP row rewritten)" : "", [&] {
                            std::string t;
                            for (int64_t L : saved_at) t += (t.empty() ? "" : " ") + std::to_string(L);
                            return t;
                        }().c_str(), r.pre_gpu_ms, e.ub && !gemv_read && !r.small_read ? "gemm" : "gemv", cache.size(), snap_n, [m.dev currentAllocatedSize] / 1e6);
            if (!ok) {
                if (LOG) log_error(req_n, rid, err.compare(0, 7, "prefill") == 0 ? "read" : "gen", err);
                last_n = req_n;
                last_rid = rid;
                last_finish = "err";
                printf("ERR %s\n", err.c_str());
                // a failed buffer may have been a snapshot's copy: forget them all
                cache.clear();
                take_dropped();
                continue;
            }
            // ABYSS_STATE_MD5 (a test switch): the state after each request, for gpu/host after every way it stops
            if (getenv("ABYSS_STATE_MD5")) r.print_state(stderr);
            if (prefix_on)
                printf("PP %zu %zu %.1f %.1f %d 0\n", prompt.size(), prompt.size(), pp,
                       (prompt.size() - reused) * 1000.0 / std::max(pp, 1e-9), reused);
            else
                printf("PP %zu %zu %.1f %.1f\n", prompt.size(), prompt.size(), pp, prompt.size() * 1000.0 / std::max(pp, 1e-9));
            const char *fin = stopped ? "eos" : eof_mid ? "eof" : quit_req ? "quit" : stop_req ? "stop" : "length";
            last_n = req_n;
            last_rid = rid;
            last_finish = fin;
            if (e.ncc_pass_n + e.ncc_fail_n != ncc_seen) {   // 0.2.6: new shapes checked in this request
                ncc_seen = e.ncc_pass_n + e.ncc_fail_n;
                fprintf(stderr, "%s\n", e.nc_check_line().c_str());
                fprintf(stderr, "%s\n", m.pso_line().c_str());
            }
            if (LOG) {   // log req (no text: lengths, times, counts)
                LogLine l("req");
                l.kv("n", req_n).kv("rid", rid).kv("prompt", prompt.size())
                    .kv("resume", gemv_read ? "gemv" : plan.from == abyss::host::PrefixCache::kFresh ? "fresh"
                                  : plan.from == abyss::host::PrefixCache::kLive ? "live" : "checkpoint")
                    .kv("at", reused).kv("saves", saved_at.size()).kv("row_rewritten", r.row_rewritten)
                    .kv("pf_path", e.ub && !gemv_read && !r.small_read ? "gemm" : "gemv")
                    .kv("pf_gpu_ms", r.pre_gpu_ms).kv("pf_wall_ms", pp).kv("gen", ng).kv("gen_wall_ms", dec);
                if (ng > 1) l.kv("gen_ms_tok", r.gpu_dec_ms / (ng - 1), 3);
                else l.kv("gen_ms_tok", "-");
                if (spec)
                    l.kv("mtp_acc", r.mtp_accepted).kv("mtp_off", r.mtp_drafts).kv("auto_off", r.auto_off)
                        .kv("auto_sw", r.auto_sw).kv("auto_a", r.auto_thr, 3);
                else l.kv("mtp_acc", "-").kv("mtp_off", "-").kv("auto_off", "-").kv("auto_sw", "-").kv("auto_a", "-");
                l.kv("finish", fin).kv("alloc_mb", (unsigned long long) ([m.dev currentAllocatedSize] >> 20))
                    .kv("thermal", (int) [NSProcessInfo processInfo].thermalState).emit();
            }
            // DONE generated prompt prefill_ms decode_ms finish, then server.py's optional fields: drafts accepted,
            // drafts offered, reused (no cache: 0), hits, lookups (no lookup decoding: 0 0, server.py's hit rate None),
            // verify steps (MTP auto's steps without drafts counted as steps) - its timings' draft_n / draft_n_accepted and
            // the tokens a step (generated / steps)
            if (spec)
                printf("DONE %d %zu %.1f %.1f %s %d %d %d 0 0 %d\n", ng, prompt.size(), pp, dec,
                       stopped ? "stop" : stop_req ? "stopped" : "length", r.mtp_accepted, r.mtp_drafts, reused,
                       r.mtp_iters + r.auto_off);
            else
                printf("DONE %d %zu %.1f %.1f %s 0 0 %d\n", ng, prompt.size(), pp, dec,
                       stopped ? "stop" : stop_req ? "stopped" : "length", reused);
            if (quit_req) {
                if (!eof_mid) exit_reason = "quit";
                break;
            }
        }
        free(line);
        if (LOG) {
            if (eof_mid) log_error(last_n, last_rid, "gen", "eof");
            LogLine("exit").kv("reason", exit_reason).kv("reqs", req_n).kv("last_n", last_n).kv("last_finish", last_finish).emit();
        }
        return 0;
    }
}
