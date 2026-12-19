// forward.h - one Qwen4 (qwen4exp) token as Metal dispatches (v0: one op a dispatch), its state and buffers.
#pragma once
#include <functional>
#include <map>
#include <unordered_map>
#include <memory>
#include <set>
#include <string>
#include "model.h"
#include "hazard.h"
#include "ple_host.hpp"

namespace abyss {

// end: the end of the range a binding declares to the hazard tracker (0: the buffer's end)
struct Buf { id<MTLBuffer> b = nil; uint64_t off = 0; uint64_t end = 0; };
// MTP 段 4: a scratch buffer of NCOL columns (tokens), cs floats (4-byte words) apart
struct Scr { id<MTLBuffer> b = nil; uint64_t cs = 0; };

class Engine {
public:
    bool init(Mtl &m, Model &md, int ctx, std::string &err);
    int ctx() const { return ctx_; }

    // the token at position p (its id in hist[p]) through every layer; head: also the output mixer, the logits and
    // the argmax (written to out[slot] and, with write_hist, to hist[p + 1])
    // save_r >= 0: the final residual R (every stream, the pending residual write applied) also copied to Rsave
    // slot save_r (MTP's hidden input)
    // nc > 1 (MTP 段 4): nc columns, positions p .. p + nc - 1, through each layer together (the shared weights' GEMVs
    // as one NC-column dispatch, the rest a column at a time); column c's argmax to out[slot + c], its R to Rsave
    // slot save_r + c.  The bits of each column are those of encode() with nc = 1 at its position.
    void encode(id<MTLComputeCommandEncoder> enc, int p, bool head, bool write_hist, int slot, int save_r = -1,
                int nc = 1);
    static constexpr int NCOL = 8;   // scratch columns
    static constexpr int UB_DEFAULT = 2048;   // the GEMM prefill's ubatch (ABYSS_UBATCH)
    // G1 (docs/metal/PREFILL_GEMM.ja.md): ABYSS_PREFILL=gemm, the prefill ubatch positions [p, p + T) at once, the
    // dense weights as GEMMs over the T columns (mm_<type>); ub is the largest T (ABYSS_UBATCH, 512), 0: off
    int ub = 0;
    // the ubatch in command buffers of ub_split layers (ABYSS_UB_SPLIT, 10; 0: one command buffer): each is begun and
    // committed here and appended to cbs, in order (the shared event orders them).  The GPU watchdog sees a command
    // buffer at a time, and the GPU runs one while the CPU encodes the next.
    int ub_split = 10;
    // mtp_rows (ABYSS_MTP): after the T columns, the pending residual write applied to R_ and MTP's K / V rows a
    // column at a time, each from its column of R_ (encode_mtp with rcol), in a command buffer of their own
    // head (ABYSS_SCORE=gemm, the check of 1-1): after the layers, the pending residual write applied to R_'s T
    // columns; encode_logits() then runs the head (encode()'s kernels) on them
    void encode_ub(int p, int T, bool mtp_rows, std::vector<id<MTLCommandBuffer>> &cbs, bool head = false);
    // ABYSS_SCORE=gemm: the logits of columns c0 .. c0 + n - 1 of R_ (after encode_ub with head), the head a column
    // at a time as encode() runs it (mix, the output GEMV), into slog_ (SC columns), in a command buffer of its own (begun and committed here); slogits(c): column c's logits
    static constexpr int SC = 32;
    // 1-3 (--rcmp): ABYSS_LAYERS=k runs only the first k layers (encode and encode_ub; 0: all), r_flush: encode_ub ends
    // with the pending residual write applied to R_ (as the head's hc_pre would); R(c): column c of R_, rsave(slot)
    int layers_run = 0;
    bool r_flush = false;
    const float *R(int c) const { return (const float *) R_.b.contents + (uint64_t) c * R_.cs; }
    // --rcmp: the last layer run's routed expert ids and router logits of column c
    const uint32_t *eids(int c) const { return (const uint32_t *) eid_.b.contents + (uint64_t) c * eid_.cs; }
    const float *rlogits(int c) const { return (const float *) rl_.b.contents + (uint64_t) c * rl_.cs; }
    const float *rsave(int slot) const;
    bool score_gemm = false;
    id<MTLCommandBuffer> encode_logits(int c0, int n);
    const float *slogits(int c) const { return (const float *) slog_.b.contents + (uint64_t) c * slog_.cs; }
    static constexpr int QCH = 64;   // the per-query attention scratch (sc, sel, list, part_*) columns in encode_ub
    // MTP (blk.L, docs/metal/MTP.ja.md): the draft step at position p from the trunk's R at p (Rsave slot rslot) and the
    // token hist[p + 1]; its argmax to out[slot] and, with write_hist, to hist[p + 2].  rows_only: only the block's
    // K / V row at p (a position whose next token is already known: the prompt, an accepted non-last column)
    // rcol >= 0: the trunk's R from column rcol of R_ (encode_ub's), not Rsave slot rslot
    void encode_mtp(id<MTLComputeCommandEncoder> enc, int p, int rslot, int slot, bool rows_only, bool write_hist,
                    int rcol = -1);
    bool has_mtp() const { return md_ && md_->has_mtp; }
    bool is_mlx() const { return md_ && md_->mlx; }
    // ABYSS_MTP_EIDS=1 (measurement only): the experts each column of the last encode chose, [layer][column][n_used]
    bool eid_log = false;
    // ABYSS_UNION_STAT (measurement only): un[0] of every union, copied into ustat_ (host side: nc k of each)
    bool union_stat = false;
    // ABYSS_ACT_MAX (measurement only, the prefill GEMM's half check): max |x| of every GEMV input, by weight shape
    bool act_stat = false;
    // ABYSS_ATTN_DENSE=1 (measurement only): no indexer selection, every cell read; separates selection flips from
    // wiring errors when gemm and gemv are compared over long contexts
    bool attn_dense = false;
    std::vector<std::string> astat_names;
    void astat(const std::string &what, Buf x, uint32_t n, uint32_t cs, int ncol);
    void print_astat() const;
    uint32_t ustat_n = 0;
    uint64_t ustat_nk = 0;
    static constexpr uint32_t USTAT_MAX = 1u << 16;
    uint64_t union_sum() const {
        uint64_t s = 0;
        const uint32_t *u = ustat_ ? (const uint32_t *) ustat_.contents : nullptr;
        for (uint32_t i = 0; u && i < std::min(ustat_n, USTAT_MAX); ++i) s += u[i];
        return s;
    }
    const int32_t *eids() const { return eidlog_ ? (const int32_t *) eidlog_.contents : nullptr; }
    bool mtp_keep_logits = false;   // ABYSS_MTP_CONF=1: the draft's logits kept (mtp_logits()) for its confidence
    const float *mtp_logits() const { return mtp_logits_ ? (const float *) mtp_logits_.contents : nullptr; }

    // ABYSS_STATE_MD5=1 (checking the batch prefill): md5 of the state that crosses positions, by kind (K, V,
    // indexer K, pooled, GDN ssm, conv, PLE ring), whole buffers; the GPU must be idle
    std::string state_md5() const;
    // v0.1.2, the conversation cache (metal/host/prefix_cache.hpp, --serve with ABYSS_PREFIX=1): the state that does
    // not live at a position, after tokens [0, L) - each GDN layer's ssm and conv state on the side position L - 1
    // wrote ((L - 1) & 1), and the PLE ring's 16 rows - copied into a snapshot buffer (save) or back from one, by a
    // blit in a command buffer chained after the previous one (begun and committed here).  K, V, the indexer's K and
    // pooled rows are cells at positions: kept below L, rewritten from L.
    uint64_t snap_bytes() const;
    id<MTLBuffer> snap_alloc();
    // save with rslot >= 0 or rcol >= 0 (Rsave slot, or R_'s column): the trunk's R at L - 1 too, into the snapshot's
    // tail (MTP's row L - 1 is made from it); a restore puts the tail into Rsave slot SNAP_RSLOT
    id<MTLCommandBuffer> snap_copy(id<MTLBuffer> snap, int L, bool save, int rslot = -1, int rcol = -1);
    static constexpr int SNAP_RSLOT = 0;
    static constexpr int RLAST_SLOT = 7;   // encode_ub with mtp_rows: the last column's R (Rsave's last slot)
    // ABYSS_PREFIX_CHECK: two snapshots (both waited for) compared as floats - per kind (ssm, conv, ple), the elements
    // that differ and the largest difference, after [0, L)
    std::string snap_diff(id<MTLBuffer> a, id<MTLBuffer> b, int L) const;
    int32_t *hist() { return (int32_t *) hist_.contents; }
    const float *logits() const { return (const float *) logits_.b.contents; }
    const float *logits(int c) const { return (const float *) logits_.b.contents + (uint64_t) c * logits_.cs; }
    // the sampled decode: gate() makes the next begin()'s buffer also wait for a value of a second shared event (its
    // own, so the chain's values ev_ stay as they are), which the host signals with open_gate() once it wrote the
    // token that buffer reads.  Every gate taken must be opened, or the queue stops there.
    uint64_t gate() {
        if (!gev_) gev_ = [m_->dev newSharedEvent];
        gwait_ = ++gv_;
        return gv_;
    }
    void open_gate(uint64_t v) { gev_.signaledValue = v; }
    int32_t out(int slot) const { return ((const int32_t *) out_.contents)[slot]; }
    // ABYSS_PLE=host (docs/metal/SMALL_MAC.ja.md 3.3, 手順 2): the PLE layer reads the engram rows the host copied
    // into a staging ring (ple_gather_staged) instead of the table.  An encode writes the rows of its positions from
    // hist as it encodes them, unless ple_late (the caller's, set around the encode): then the caller writes them with ple_write()
    // once hist holds them (the GPU's or the host's token), before it opens the gate the buffer waits for.  A slot
    // still read by a buffer in flight is waited for before it is written (ple_wait_ms: that time).
    bool ple_host() const { return stage_ != nil; }
    bool ple_late = false;
    void ple_write(int p, int n);
    double ple_wait_ms = 0, ple_copy_ms = 0;
    // 手順 3: ple_gate() makes the next encode's PLE layer wait for a value of the gate's event (opened with
    // open_gate, after gate()'s value if both are taken): the encoder is closed just before the layer, the wait put
    // between it and a new one (a fence orders them, the buffers being untracked).  The embed and the layers before
    // run while the host writes the rows.  Every gate taken must be opened.
    uint64_t ple_gate() {
        if (!gev_) gev_ = [m_->dev newSharedEvent];
        pwait_ = ++gv_;
        return gv_;
    }
    // the host's view into a buffer (MTP's draft, 手順 3): ple_signal() closes the encoder (fenced), signals the next
    // value of a shared event once the work so far is done, opens a new encoder; the host waits with signalled()
    uint64_t ple_signal();
    bool signalled(uint64_t v) const { return sev_ && sev_.signaledValue >= v; }
    // the event value of the last command buffer ended (its end signals it), and whether the GPU got there
    uint64_t ev() const { return ev_; }
    // 5a: the next buffers wait for the previous one on the plain MTLEvent (the GPU waits; both events are signalled
    // either way). Only the decode loops set it: a buffer queued behind seconds of others (the GEMV prefill commits
    // all its buffers, then waits) times out waiting on the GPU (kIOGPUCommandBufferCallbackErrorTimeout), where the
    // shared event's wait holds it back before the GPU
    bool iev_wait = false;
    void set_ev(uint64_t v) { ev_ = v; }   // 5b: back to before a buffer that was encoded and dropped
    bool done(uint64_t v) const { return m_->event.signaledValue >= v; }
    id<MTLSharedEvent> event() const { return m_->event; }
    // the row cache (ABYSS_PLE_CACHE_MB, default 64; 0 off) and the misses' parallel copy from ABYSS_PLE_PAR rows
    // (default 8; 0 never)
    std::unique_ptr<abyss::host::PleRowCache> pcache_;
    uint32_t ple_par = 8;
    // ABYSS_PLE_NOCACHE=1 (手順 4 C, a measurement): the rows not in the cache read with pread from the engram opened
    // with F_NOCACHE - every miss a read from the SSD, as on a Mac whose page cache cannot keep the engram
    abyss::host::PleFile pfile_;

    // a command buffer chained after the previous one (event wait / signal: the GPU runs them in order)
    // prof_slot >= 0 (with profile): this buffer is timed into slot prof_slot (0 or 1, the pipeline's two buffers)
    id<MTLCommandBuffer> begin(id<MTLComputeCommandEncoder> __strong &enc, int prof_slot = -1);
    // commit false (5b): the buffer is encoded and signals ev() + 1 but is not committed (the caller commits it, or drops
    // it and set_ev()s back)
    void end(id<MTLCommandBuffer> cb, id<MTLComputeCommandEncoder> enc, bool commit = true);

    // step 2's selection: qsa_rank_sg (every pair, one simdgroup a block) up to this many complete blocks, qsa_select
    // (O(nblk), one threadgroup) above; the same blocks either way.  M3 Max --bench-attn: rank_sg 0.010 / 0.012 / 0.075
    // ms per query and layer at 513 / 2048 / 6144 blocks against select's 0.113 / 0.091 / 0.105, even near 7680.
    // ABYSS_QSA_SG=<n> sets it, 0 always qsa_select
    uint32_t qsa_sg_max = 6144;
    bool attn_v0 = false;    // ABYSS_ATTN_V0=1: v0's attention (qsa_rank, attn_decode) instead of step 2.5's split-K
    std::map<std::string, int> disp_count;  // dispatches of the last encode() by kernel (ABYSS_COUNT=1)
    bool count = false;
    std::vector<std::string> dup;   // ABYSS_DUP=a,b: run those dispatches twice (timing only; for idempotent kernels)
    // ABYSS_SKIP=a,b (timing only, the output is garbage): dispatches whose key starts with a or b run the kernel nop
    // (1 threadgroup, reads and writes nothing) in their place; the barriers stay where they were.  Groups:
    //   @gemv every GEMV (gemv_*, hc_up_q8_0), @hcgemv the hyper-connection's (hc_up_q8_0, gemv_q8_0 8192x*),
    //   @down5 the experts' Q5_K down, @attn the attention (attn_*, qsa_*), @gdn the GDN (gdn_*)
    std::vector<std::string> skip;
    // ABYSS_PROFILE=1: each decode command buffer gets one compute encoder a dispatch (serial, ordered by a fence) with
    // a timestamp at its start and end (MTLCounterSampleBuffer); prof_take() reads a finished buffer's times
    bool profile = false;
    struct ProfRec { std::string key; double bytes; };
    struct ProfOut { std::vector<ProfRec> recs; std::vector<uint64_t> t; };   // t: start, end per dispatch (ns)
    bool prof_take(int slot, ProfOut &o);
    bool barriers = false;   // a buffer barrier after every dispatch (ABYSS_BARRIER=1: a check of the ordering)
    // step 3: each fusion can be turned off, ABYSS_UNFUSE=a,b (STAGE1 手順 3):
    //   conc  3a: the serial encoder (a barrier between every two dispatches) instead of the concurrent one
    bool fuse_conc = true;
    //   hc    3b: rms_rows / hc_lo / up / hc_combine / resid_add / moe_combine instead of hc_pre + hc_up
    bool fuse_hc = true;
    //   gu    3c: gemv gate, gemv up (experts and the shared expert), swiglu instead of gemv_gu
    bool fuse_gu = true;
    //   conv  3d: gdn_conv, gdn_step instead of gdn_conv_step
    bool fuse_conv = true;
    //   router 3e: the router and the shared expert's gate as two GEMVs instead of gemv_rg
    bool fuse_router = true;
    // the kernels after the GDN rebuild, the old one kept (ABYSS_OLD=a,b; the same bits either way):
    //   topk   moe_topk (256 threads) instead of moe_topk4 (1024, the rank count over 4 threads an expert)
    bool wide_topk = true;
    //   hc_pre hc_pre (256 threads a stream) instead of hc_pre2 (1024)
    bool wide_hcpre = true;
    //   hc_gemv the hyper-connection's GEMVs as gemv_q8_0 and hc_up_q8_0 instead of gemv_q8w_r1s1 (a row a simdgroup)
    //          and hc_up8_a4 (8 lanes an output)
    bool wide_hcgemv = true;
    //   down   Q5_K GEMVs as gemv_q5_k instead of gemv_q5w_r2s4 (the q / qh bytes as uint4, gemv_q5_k's sums)
    bool wide_down = true;
    //   gu     the experts' Q5_K gate and up as gemv_gu_q5_k instead of gemv_guq5w_r2s4 (the blocks read as in gemv_q5w)
    bool wide_gu = true;
    //   union  MTP 段 5: nc > 1 columns' routed experts a column at a time instead of as their union (moe_union and the
    //          _un GEMVs: an expert's rows read once for the columns that chose it)
    bool union_exps = true;
    // ABYSS_UNION_MIN: the union only from this many columns.  9 (off) until measured: at nc=2 (MTP verify) no gain,
    // the columns share about 4 of 8 experts but each column still dequantizes the shared ones (gemv_un)
    int union_min = 9;
    // the GDN kernel (ABYSS_GDN): 4 or 8 = gdn_t4 / gdn_t8, the transposed state (columns a simdgroup); 0 = old,
    // the 1b5fed7 kernels (gdn_conv_step, or gdn_conv + gdn_step with UNFUSE=conv) and their state layout
    int gdn_nc = 4;
    int groups() const { return fuse_conc ? hz_.groups() : hz_.groups() - 1; }   // barrier groups of the last encode()
    // 0.2.6, the NC-column kernels' check on this GPU (docs/metal/NC_CHECK.ja.md; oMLX の row_exact_qmv を参考: a
    // shape's first use compares its multi-row tile with the one-row kernel on the device, and falls back when the
    // bits differ).  The first time an NC-column dispatch (gemv_n, gemv_rg_n, mix's r1 / hc_up8, gemv_un) meets a
    // shape - its kernel name with the count, K x M - it is run here, synchronously on a side queue, on random x
    // in buffers of its own, once with the NC kernel and once by the path it falls back to (the same weights);
    // bits differing (or ABYSS_NC_CHECK=fail:<part of the name>): that shape takes its fallback from then on.  A
    // shape's answer is known before its first dispatch is encoded and never changes after.
    // ABYSS_NC_CHECK: 1 (default) on, 0 off (the NC kernels unchecked), log (a line for each shape that passes too)
    int nc_check = 1;
    std::string nc_fail;   // ABYSS_NC_CHECK=fail:<name part>[,<name part>] ("all": every shape)
    int ncc_pass_n = 0, ncc_fail_n = 0;
    double ncc_ms = 0;
    // 0.2.7 (#75): ncc_ms's parts - making (or waiting for) pipelines on this thread, and waiting for the GPU
    double ncc_pso_ms = 0, ncc_gpu_ms = 0;
    // "nc-check <gpu>: N ok / M off / T ms (pipelines P ms, gpu wait G ms)"
    std::string nc_check_line() const;
    // 0.2.7: the pipelines the NC-column dispatches and their fallbacks may make (by the weights' types; those in the
    // metallib), for Mtl::warm at load
    std::vector<std::string> nc_kernel_names() const;
    std::vector<std::string> run_kernel_names() const;   // the prefill's and decode's (Mtl::warm)
    // the most the check's buffers (ncc_scr: freed after the encode, not in tracked_bytes) can hold at once, for the
    // memory check: 7 buffers (mix's check, the most) of NCOL columns of the largest vector a check has
    uint64_t ncc_bytes_max() const;
    void ncc_release();                  // the check's buffers freed (after an encode that made them)
    // tests (kernels.mm "nccheck"): gemv_n's check of one shape on its own, before init (only m and a dummy buffer
    // needed); true: gemv_n takes the NC kernel for it
    bool nc_check_gemv(Mtl &m, const WRef &w, int nc, const WRef *up = nullptr);

private:
    // one check: make() allocates and fills (ncc_scr, ncc_fill), names the outputs to compare (cmp: the NC run's
    // scratch, the fallback's, floats a column) and run(nck): the dispatches, NC kernels (nck) or the fallback
    struct NcCmp { Scr a, b; uint64_t n; };
    struct NcChk { std::vector<NcCmp> cmp; std::function<void(bool)> run; };
    // whether key's NC kernels may run (checked now on first use)
    bool nc_pass(const std::string &key, int nc, const std::function<void(NcChk &)> &make);
    Scr ncc_scr(uint64_t n);   // a check buffer of NCOL columns of n floats (zeroed)
    void ncc_fill(const Scr &s, int nc, uint64_t n, uint32_t seed);   // random x: [-1, 1) and some +-64
    bool gemv_n_pass(const WRef &w, int nc, const WRef *up, const std::string &kn);
    int ncc_force_ = 0;        // inside a check: 1 the NC kernels, 2 the fallbacks
    std::unordered_map<std::string, bool> ncc_;
    std::vector<id<MTLBuffer>> ncc_buf_;
    size_t ncc_used_ = 0;
    std::set<uint32_t> wtypes_;   // the weights' types (init)
    uint64_t wne_max_ = 0;        // the largest ne[0] / ne[1] of a weight
    // mix()'s GEMVs after the norms (xn_ -> t_ -> x_, inj_): nc columns from col_
    void mix_tail(const WRef &down, const WRef &up, bool inject, int nc, bool q8w, bool up8, bool hca);
    void union_build(int nc);
    bool mix_pass(const WRef &down, const WRef &up, bool inject, int nc, bool q8w, bool up8, bool hca);   // moe_union: eid_'s nc columns -> un_
    Buf B(id<MTLBuffer> b, uint64_t off_floats = 0) { return Buf{b, off_floats * 4, 0}; }
    // column col_ of a scratch buffer (its hazard range: that column only)
    Buf B(const Scr &s, uint64_t off_floats = 0) {
        return Buf{s.b, ((uint64_t) col_ * s.cs + off_floats) * 4, ((uint64_t) col_ + 1) * s.cs * 4};
    }
    // columns col_ .. col_ + nc - 1 (an NC-column dispatch's binding)
    Buf Bn(const Scr &s, int nc, uint64_t off_floats = 0) {
        return Buf{s.b, ((uint64_t) col_ * s.cs + off_floats) * 4, ((uint64_t) col_ + nc) * s.cs * 4};
    }
    // the per-query attention scratch: column col_ % qch_ in encode_ub (the hazards order the reuse), else col_
    Buf Bq(const Scr &s) {
        const uint64_t c = qch_ ? (uint64_t) (col_ % qch_) : (uint64_t) col_;
        return Buf{s.b, c * s.cs * 4, (c + 1) * s.cs * 4};
    }
    int qch_ = 0;
    // G1: y (T columns, offset yo) = w . x (offset xo); mm_<type> (xf32: the float-x kernel), else a GEMV a column
    void mm(const WRef &w, const Scr &x, const Scr &y, int T, uint64_t xo = 0, uint64_t yo = 0, bool xf32 = false);
    // G2: the routed experts of T columns as GEMMs over map_ (moe_map): x slot s at x + s x_ss (0: one x a token),
    // y slot s at y + s y_ss
    void mm_id(const WRef &w, const Scr &x, uint32_t x_ss, const Scr &y, uint32_t y_ss, int T);
    uint32_t map_wmax(int T) const;
    id<MTLBuffer> map_ = nil;   // moe_map's pieces and rows (ub > 0)
    bool mmid_ = false;         // ABYSS_MM_ID (default 1 with ub > 0)
    // the GEMM tiles: 0 half W and X; 1 float X (ABYSS_MM_X=float); 2 float W and X (ABYSS_MM_XF32, a diagnostic)
    int mm_tile_ = 0;
    void mix_ub(const WRef &norm, const WRef &down, const WRef &up, int T);
    void flush_ub(int T);
    void gdn_ub(int il, int p, int T);
    void attn_ub(int il, int p, int T);
    void attn_read(int il, int p, int nc, bool dense);   // attn()'s steps after attn_prep, a column at a time
    void moe_ub(int il, int T);
    void ple_ub(int il, int p, int T);
    void ple_mix_cols(int il, int p, int nc);
    void tok(int p, int T, std::initializer_list<uint64_t> s, uint32_t n = 0);   // TokArgs at 20

    void gemv_rg(const WRef &w, const WRef &w2, Buf x, Buf y, Buf y2);
    void gemv(const WRef &w, Buf x, Buf y, int batch = 1, Buf ids = {}, uint32_t x_bs = 0, uint32_t y_bs = 0,
              const WRef *up = nullptr);   // up: 3c, gate and up with SwiGLU (y = act)
    // MTP 段 4: y = W . x for columns col_ .. col_ + nc - 1 (x and y at xo / yo floats in each column); one
    // _c{nc} dispatch where the kernel exists, else gemv() a column at a time (the same bits either way)
    void gemv_n(const WRef &w, const Scr &x, const Scr &y, int nc, uint64_t xo = 0, uint64_t yo = 0,
                const WRef *up = nullptr);
    void gemv_rg_n(const WRef &w, const WRef &w2, const Scr &x, const Scr &y, const Scr &y2, int nc);
    void mix(const WRef &norm, const WRef &down, const WRef &up, bool inject, int nc = 1);   // R -> x_ (and inj_)
    void hc_pre_col(const WRef &norm, int pend);   // 3b: column col_'s pending residual write and the norm
    void gdn(int il, int p, int nc = 1);
    // dense: every cell (MTP's attention)
    void attn(int il, int p, int nc = 1, bool dense = false, bool rows_only = false);
    // the output GEMV and the argmax (to hist[p + c + 1], out[slot + c])
    void head(int p, bool write_hist, int slot, int nc = 1);
    void save_r(int slot);   // column col_'s R -> Rsave slot
    void moe(int il, int nc = 1);
    // MTP 段 5: the routed experts' GEMV over the union un_ for columns col_ .. col_ + nc - 1: column c's slot j reads
    // x at j xss (floats) in its column and writes y at yo + j yss; up: gate + up + SwiGLU
    bool gemv_un(const WRef &w, const Scr &x, uint32_t xss, const Scr &y, uint32_t yss, int nc, const WRef *up = nullptr);
    void ple(int il, int p, int nc = 1);
    void ple_stage(int p, int n);   // ABYSS_PLE=host: the slots of [p, p + n) waited for, claimed, written unless late
    id<MTLBuffer> stage_ = nil;     // the staging ring: ring_ positions of nh rows
    id<MTLBuffer> estage_ = nil, eidx_ = nil;   // ABYSS_EMBED=host: token_embd's ring (ring_ rows) and its index
    uint32_t ring_ = 0;
    std::vector<uint64_t> stage_use_;   // a slot's last reader: the event value its command buffer signals
    void dispatch(const char *k, MTLSize grid_tg, MTLSize tg, const std::string &tag = {});
    // bindings of engine buffers: set = read, setw = written, setrw = both (3a's hazards; the range is [off, end))
    void set(int i, Buf b) { bind(i, b, true, false); }
    void setw(int i, Buf b) { bind(i, b, false, true); }
    void setrw(int i, Buf b) { bind(i, b, true, true); }
    void bind(int i, Buf b, bool r, bool w) {
        [enc_ setBuffer:b.b offset:b.off atIndex:i];
        const uint64_t e = b.end ? b.end : b.b.length;
        if (r) hz_.read((__bridge const void *) b.b, b.off, e);
        if (w) hz_.write((__bridge const void *) b.b, b.off, e);
    }
    template <typename T> void bytes(int i, const T &v) { [enc_ setBytes:&v length:sizeof(T) atIndex:i]; }

    // ABYSS_PROFILE
    id<MTLComputeCommandEncoder> prof_encoder();
    id<MTLCommandBuffer> cb_ = nil;
    int prof_slot_ = -1;
    id<MTLCounterSampleBuffer> psb_[2] = {nil, nil};
    id<MTLFence> pfence_ = nil;
    std::vector<ProfRec> precs_[2];
    double nbytes_ = 0;   // the next dispatch's bytes read and written (GEMVs; 0: not counted)
    static constexpr int PROF_MAX = 2000;   // dispatches a timed buffer

    Mtl *m_ = nullptr;
    Model *md_ = nullptr;
    int ctx_ = 0;
    id<MTLComputeCommandEncoder> enc_ = nil;
    uint64_t ev_ = 0;
    id<MTLSharedEvent> gev_ = nil;   // the host's gate (gate / open_gate), gv_ its last value, gwait_ the next wait
    uint64_t gv_ = 0, gwait_ = 0, pwait_ = 0;
    id<MTLFence> plfence_ = nil;
    id<MTLSharedEvent> sev_ = nil;   // ple_signal's
    uint64_t sv_ = 0;
    bool resplit_ = false;   // enc_ replaced since begin() (ple_split / ple_signal): the callers' enc is closed
    void ple_split();   // ple_gate's split: the encoder before the wait to the one after it
    Hazards hz_;
    int pend_ = 0;   // 3b: the residual write left for the next hc_pre (0 none, 1 attention / GDN y_, 2 the MoE's d_)

    // persistent state
    id<MTLBuffer> hist_, rope_, out_, ple_ring_;
    std::vector<id<MTLBuffer>> kc_, vc_, ikc_, pooled_, conv_st_[2], ssm_st_[2];   // per layer (empty where n/a)
    // MTP: the trunk's final R a verify column (Rsave, RSAVE_N slots) and the draft block's input scratch
    static constexpr int RSAVE_N = 8;   // 4 for the verify windows; 8 for the batch prefill's columns
    static_assert(RLAST_SLOT < RSAVE_N && SNAP_RSLOT < RSAVE_N, "the Rsave slots of the snapshot's R");
    id<MTLBuffer> eidlog_ = nil;
    id<MTLBuffer> ustat_ = nil;
    id<MTLBuffer> astat_ = nil;   // ABYSS_ACT_MAX: ASTAT_MAX uints (float bits)
    static constexpr int ASTAT_MAX = 128;
    id<MTLBuffer> un_ = nil;   // moe_union's table (common.h MOE_UMAX)
    id<MTLBuffer> mtp_logits_ = nil, Rsave_ = nil, mtp_e_ = nil, mtp_en_ = nil, mtp_hn_ = nil, mtp_cat_ = nil;
    // scratch (a token a column, reused by every layer); R_ (the residual streams) is a token's too
    Scr slog_;   // ABYSS_SCORE=gemm: SC columns of logits
    Scr R_, logits_, xn_, t_, lo_, inj_, u_, x_, y_, qkvz_, ba_, h_, gy_, qg_, kraw_, vraw_, iqraw_, ikraw_, qr_, iqr_,
        sc_, sel_, list_, part_o_, part_ml_, og_, rl_, eid_, ewt_, g_, up_, act_, d_, sgr_, emb_, pk_, pv_, apv_, api_;
    id<MTLBuffer> dummy_;
    int col_ = 0;   // the column B(Scr) binds
    uint32_t nparts_ = 0, chunk_ = 4096;
};

}  // namespace abyss
