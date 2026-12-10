// main.mm - abyss-metal: load, then one of
//   --tensors                                  the tensor table (name type dims bytes), sorted
//   --score --ids F --from C [--ref R] [--out O] [--rows W]   each position from C-1 on, scored against ref/*.top20
//   --gen N --ids F --from C [--runs K] [--toks T]   greedy from the first C ids: md5 of the tokens, tok/s
//   --serve                                    the server.py wire (READY / GEN / T / DONE / STOP / QUIT)
#include "forward.h"
#include "topk_score.h"

#include <CommonCrypto/CommonDigest.h>
#include <poll.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

using namespace abyss;

static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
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
    double gpu_dec_ms = 0;    // the last generate()'s GPU time over the decoded tokens after the first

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

    // positions [a, b) without the head, in command buffers of prefill_chunk; no wait
    void prefill(int a, int b) {
        for (int p = a; p < b;) {
            id<MTLComputeCommandEncoder> enc;
            id<MTLCommandBuffer> cb = e->begin(enc);
            const int q = std::min(b, p + prefill_chunk);
            for (; p < q; ++p) e->encode(enc, p, false, false, 0);
            e->end(cb, enc);
        }
    }
    static bool wait_ok(id<MTLCommandBuffer> cb, std::string &err) {
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError) {
            err = "command buffer failed: " + std::string(cb.error ? cb.error.localizedDescription.UTF8String : "?");
            return false;
        }
        return true;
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
        if (n0 < 1 || n0 + max_new > e->ctx()) {
            err = "prompt + max_new exceeds the context";
            return false;
        }
        memcpy(e->hist(), prompt.data(), n0 * 4);
        const double t0 = now_ms();
        prefill(0, n0 - 1);
        auto submit = [&](int t) {
            id<MTLComputeCommandEncoder> enc;
            id<MTLCommandBuffer> cb = e->begin(enc, t & 1);
            e->encode(enc, n0 - 1 + t, true, true, t & 1);
            e->end(cb, enc);
            return cb;
        };
        id<MTLCommandBuffer> cur = submit(0), next = nil;
        double t1 = 0;
        gpu_dec_ms = 0;
        for (int t = 0; t < max_new; ++t) {
            next = t + 1 < max_new ? submit(t + 1) : nil;
            if (!wait_ok(cur, err)) return false;
            if (t == 0) {
                t1 = now_ms();
                pp_ms = t1 - t0;
            } else {
                gpu_dec_ms += (cur.GPUEndTime - cur.GPUStartTime) * 1e3;
            }
            if (e->profile && t >= prof_a && t < prof_b) prof_add(t & 1, (cur.GPUEndTime - cur.GPUStartTime) * 1e3);
            const int tok = e->out(t & 1);
            ++n_gen;
            const bool stop = is_stop(tok);
            if (!on_token(tok) || stop) {
                stopped = stop;
                if (next) [next waitUntilCompleted];
                break;
            }
            cur = next;
        }
        dec_ms = now_ms() - t1;
        return true;
    }

    // MTP (ABYSS_MTP=1, docs/metal/MTP.ja.md 段 1): a draft by blk.L, then the trunk over a window of 2 columns (the
    // last emitted token and the draft), one column at a time, in one command buffer; the trunk's argmax decides
    // every emitted token, so the tokens are greedy's.  State: the trunk has done positions <= q, hist[q + 1] is
    // emitted and the trunk's R at q is in Rsave slot rs; MTP's K / V rows < q are written.
    int mtp_drafts = 0, mtp_accepted = 0, mtp_iters = 0;
    int mtp_conf_n = 0, mtp_conf_acc = 0;   // ABYSS_MTP_CONF: the drafts with softmax p >= 0.75 (CUDA's MIN), accepted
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
        if (!e->has_mtp()) {
            err = "ABYSS_MTP: the GGUF has no MTP block";
            return false;
        }
        if (n0 < 1 || n0 + max_new + 2 > e->ctx()) {
            err = "prompt + max_new exceeds the context";
            return false;
        }
        memcpy(e->hist(), prompt.data(), n0 * 4);
        int32_t *hist = e->hist();
        const double t0 = now_ms();
        // the prompt: the trunk, then MTP's K / V row, a position
        for (int p = 0; p < n0 - 1;) {
            id<MTLComputeCommandEncoder> enc;
            id<MTLCommandBuffer> cb = e->begin(enc);
            const int b = std::min(n0 - 1, p + prefill_chunk);
            for (; p < b; ++p) {
                e->encode(enc, p, false, false, 0, 0);
                e->encode_mtp(enc, p, 0, 0, true, false);
            }
            e->end(cb, enc);
        }
        int q = n0 - 1, rs = 2, rows_p = -1, rows_rs = 0;
        {
            id<MTLComputeCommandEncoder> enc;
            id<MTLCommandBuffer> cb = e->begin(enc);
            e->encode(enc, q, true, true, 3, rs);
            e->end(cb, enc);
            if (!wait_ok(cb, err)) return false;
        }
        const double t1 = now_ms();
        pp_ms = t1 - t0;
        gpu_dec_ms = 0;
        auto emit = [&](int tok) {
            ++n_gen;
            const bool stop = is_stop(tok);
            if (!on_token(tok) || stop) {
                stopped = stop;
                return false;
            }
            return n_gen < max_new;
        };
        if (!emit(e->out(3))) {
            dec_ms = now_ms() - t1;
            return true;
        }
        for (int it = 0;; ++it) {
            const int c0 = (it & 1) * 2, c1 = c0 + 1;   // the window's Rsave slots (not the ones this buffer reads)
            id<MTLComputeCommandEncoder> enc;
            id<MTLCommandBuffer> cb = e->begin(enc);
            if (rows_p >= 0) e->encode_mtp(enc, rows_p, rows_rs, 0, true, false);
            e->encode_mtp(enc, q, rs, 2, false, true);   // the draft d -> hist[q + 2], out[2]
            e->encode(enc, q + 1, true, false, 0, c0);   // a0: the trunk's token after hist[q + 1]
            e->encode(enc, q + 2, true, false, 1, c1);   // a1: after d
            e->end(cb, enc);
            if (!wait_ok(cb, err)) return false;
            gpu_dec_ms += (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
            ++mtp_iters;
            ++mtp_drafts;
            const int a0 = e->out(0), a1 = e->out(1), d = e->out(2);
            if (e->mtp_logits() && top_prob(e->mtp_logits(), md->hp.n_vocab) >= 0.75) {
                ++mtp_conf_n;
                mtp_conf_acc += a0 == d;
            }
            if (a0 == d) {
                ++mtp_accepted;
                hist[q + 2] = d;
                hist[q + 3] = a1;
                rows_p = q + 1;
                rows_rs = c0;
                rs = c1;
                q += 2;
                if (!emit(d) || !emit(a1)) break;
            } else {
                hist[q + 2] = a0;
                rows_p = -1;
                rs = c0;
                q += 1;
                if (!emit(a0)) break;
            }
        }
        dec_ms = now_ms() - t1;
        return true;
    }
};

static int usage() {
    fprintf(stderr,
            "usage: abyss-metal --model M.gguf --ple T.gguf_file [--max-context N]\n"
            "         (--tensors | --score --ids F --from C [--ref R] [--out O] | --gen N --ids F --from C [--runs K]"
            " | --serve)\n");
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

int main(int argc, char **argv) {
    @autoreleasepool {
        std::string model, table, ids_path, ref, outp, mode, rows_path, toks_path;
        int ctx = 0, from = 0, gen_n = 0, runs = 1;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto nxt = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
            if (a == "--model") model = nxt();
            else if (a == "--ple" || a == "--shard") table = nxt();
            else if (a == "--max-context") ctx = atoi(nxt().c_str());
            else if (a == "--ids") ids_path = nxt();
            else if (a == "--from") from = atoi(nxt().c_str());
            else if (a == "--ref") ref = nxt();
            else if (a == "--out") outp = nxt();
            else if (a == "--rows") rows_path = nxt();
            else if (a == "--toks") toks_path = nxt();
            else if (a == "--runs") runs = atoi(nxt().c_str());
            else if (a == "--tensors" || a == "--score" || a == "--serve") mode = a;
            else if (a == "--gen") { mode = a; gen_n = atoi(nxt().c_str()); }
            else return usage();
        }
        if (model.empty() || mode.empty()) return usage();
        std::vector<int32_t> ids;
        if (mode == "--score" || mode == "--gen") {
            ids = read_ids(ids_path);
            if (ids.empty() || from < 1 || from > (int) ids.size()) {
                fprintf(stderr, "abyss-metal: --ids / --from\n");
                return 2;
            }
            const int need = mode == "--score" ? (int) ids.size() : from + gen_n + 4;   // + 4: MTP's window
            ctx = std::max(ctx, need);
        }
        if (ctx <= 0) ctx = 32768;

        const double t0 = now_ms();
        std::string err;
        Mtl m;
        Model md;
        if (!m.init(err) || !md.load(m, model, table, err)) {
            printf("ERR %s\n", err.c_str());
            return 1;
        }
        if (mode == "--tensors") {
            print_tensors(md.main_file());
            if (md.table_file()) print_tensors(*md.table_file());
            return 0;
        }
        Engine e;
        if (!e.init(m, md, ctx, err) || !m.make_resident(err)) {
            printf("ERR %s\n", err.c_str());
            return 1;
        }
        fprintf(stderr, "abyss-metal: loaded in %.1f s, ctx %d, %.2f GB resident%s\n", (now_ms() - t0) / 1000, e.ctx(),
                m.tracked_bytes() / 1e9, e.barriers ? ", barriers" : "");
        Runner r{&m, &md, &e};

        if (mode == "--score") {
            TopkScore sc;
            if (!sc.open(ref.c_str(), outp.c_str(), err)) {
                fprintf(stderr, "abyss-metal: %s\n", err.c_str());
                return 1;
            }
            const int n = (int) ids.size();
            memcpy(e.hist(), ids.data(), n * 4);
            const double ts = now_ms();
            r.prefill(0, from - 1);
            for (int p = from - 1; p <= n - 2; ++p) {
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
            const bool mtp = getenv("ABYSS_MTP") && atoi(getenv("ABYSS_MTP")) != 0;
            std::vector<int32_t> prompt(ids.begin(), ids.begin() + from);
            for (int k = 0; k < runs; ++k) {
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
                char extra[256] = "";
                if (mtp)
                    snprintf(extra, sizeof extra, " mtp accepted %d/%d (%.3f) iters %d gpu %.3f ms/iter", r.mtp_accepted,
                             r.mtp_drafts, r.mtp_drafts ? (double) r.mtp_accepted / r.mtp_drafts : 0.0, r.mtp_iters,
                             r.mtp_iters ? r.gpu_dec_ms / r.mtp_iters : 0.0);
                if (mtp && e.mtp_keep_logits)
                    snprintf(extra + strlen(extra), sizeof extra - strlen(extra), " conf>=0.75 %d/%d accepted %d (%.3f)",
                             r.mtp_conf_n, r.mtp_drafts, r.mtp_conf_acc,
                             r.mtp_conf_n ? (double) r.mtp_conf_acc / r.mtp_conf_n : 0.0);
                printf("GEN run %d tokens %d md5 %s prefill %.1f ms (%.1f tok/s) decode %.1f tok/s gpu %.3f ms/tok therm %d%s%s\n",
                       k, ng, md5_of(toks).c_str(), pp, (from - 1) * 1000.0 / std::max(pp, 1e-9),
                       ng > 1 ? (ng - 1) * 1000.0 / dec : 0.0, ng > 1 ? r.gpu_dec_ms / (ng - 1) : 0.0,
                       (int) [[NSProcessInfo processInfo] thermalState], stopped ? " (stop)" : "", extra);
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
        printf("INFO engine=abyss-metal ctx=%d\n", e.ctx());
        printf("READY %d stop\n", e.ctx());
        char *line = nullptr;
        size_t cap = 0;
        while (getline(&line, &cap, stdin) > 0) {
            std::string s(line);
            while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
            if (s == "QUIT") break;
            if (s == "STOP" || s.empty()) continue;
            if (s.compare(0, 4, "GEN ") != 0) {
                printf("ERR unknown command\n");
                continue;
            }
            std::istringstream in(s.substr(4));
            int max_new = 0;
            in >> max_new;
            std::string tok, ids_s;
            while (in >> tok) ids_s = tok;   // k=v options before the ids: v0 is greedy only
            std::vector<int32_t> prompt;
            {
                std::stringstream ss(ids_s);
                std::string x;
                while (std::getline(ss, x, ','))
                    if (!x.empty()) prompt.push_back(atoi(x.c_str()));
            }
            if (prompt.empty() || max_new <= 0) {
                printf("ERR empty prompt\n");
                continue;
            }
            max_new = std::min(max_new, e.ctx() - (int) prompt.size());
            bool stop_req = false;
            auto on_tok = [&](int t) {
                printf("T %d\n", t);
                struct pollfd pf{0, POLLIN, 0};
                if (poll(&pf, 1, 0) > 0) {   // a STOP line while generating
                    ssize_t k = getline(&line, &cap, stdin);
                    if (k > 0 && strncmp(line, "STOP", 4) == 0) stop_req = true;
                    if (k > 0 && strncmp(line, "QUIT", 4) == 0) exit(0);
                }
                return !stop_req;
            };
            double pp = 0, dec = 0;
            int ng = 0;
            bool stopped = false;
            printf("PP 0 %zu 0 0\n", prompt.size());
            if (!r.generate(prompt, max_new, on_tok, pp, dec, ng, stopped, err)) {
                printf("ERR %s\n", err.c_str());
                continue;
            }
            printf("PP %zu %zu %.1f %.1f\n", prompt.size(), prompt.size(), pp, prompt.size() * 1000.0 / std::max(pp, 1e-9));
            printf("DONE %d %zu %.1f %.1f %s 0 0 0\n", ng, prompt.size(), pp, dec,
                   stopped ? "stop" : stop_req ? "stopped" : "length");
        }
        free(line);
        return 0;
    }
}
