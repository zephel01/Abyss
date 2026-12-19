#include <CommonCrypto/CommonDigest.h>
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
// forward.mm - see forward.h.  The order of the steps is ref/qwen4.py's forward().
#include "forward.h"

#include "../shaders/common.h"
#include "ple_host.hpp"
#include "log.h"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>

#include <fcntl.h>
#include <unistd.h>

namespace abyss {

static const char *gemv_kernel(uint32_t type) {
    switch (type) {
    case T_F32: return "gemv_f32";
    case T_F16: return "gemv_f16";
    case T_BF16: return "gemv_bf16";
    case T_Q8_0: return "gemv_q8_0";
    case T_IQ4_NL: return "gemv_iq4_nl";
    case T_Q4_K: return "gemv_q4_k";
    case T_Q5_K: return "gemv_q5_k";
    case T_Q6_K: return "gemv_q6_k";
    case T_A4G64: return "gemv_a4g64";
    case T_A6G64: return "gemv_a6g64";
    case T_A8G64: return "gemv_a8g64";
    case T_A8G128: return "gemv_a8g128";
    case T_A4G32: return "gemv_a4g32";
    case T_IQ2_XXS: return "gemv_iq2_xxs";
    case T_IQ2_XS: return "gemv_iq2_xs";
    case T_IQ2_S: return "gemv_iq2_s";
    case T_IQ3_XXS: return "gemv_iq3_xxs";
    case T_IQ3_S: return "gemv_iq3_s";
    default: return nullptr;
    }
}

bool Engine::init(Mtl &m, Model &md, int ctx, std::string &err) {
    m_ = &m;
    md_ = &md;
    const Hparams &h = md.hp;
    ctx_ = (ctx + h.G - 1) / h.G * h.G;
    barriers = getenv("ABYSS_BARRIER") && atoi(getenv("ABYSS_BARRIER")) != 0;
    auto split = [](const char *env, std::vector<std::string> &out) {
        const char *sk = getenv(env);
        if (!sk) return;
        std::string all = sk;
        for (size_t a = 0; a <= all.size();) {
            size_t b = all.find_first_of(",+", a);
            if (b == std::string::npos) b = all.size();
            if (b > a) out.push_back(all.substr(a, b - a));
            a = b + 1;
        }
    };
    split("ABYSS_SKIP", skip);
    split("ABYSS_DUP", dup);
    count = getenv("ABYSS_COUNT") && atoi(getenv("ABYSS_COUNT")) != 0;
    profile = getenv("ABYSS_PROFILE") && atoi(getenv("ABYSS_PROFILE")) != 0;
    if (profile) {
        id<MTLCounterSet> ts = nil;
        for (id<MTLCounterSet> cs in m.dev.counterSets)
            if ([cs.name isEqualToString:MTLCommonCounterSetTimestamp]) ts = cs;
        if (!ts || ![m.dev supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) {
            err = "ABYSS_PROFILE: no timestamps at the stage boundary";
            return false;
        }
        MTLCounterSampleBufferDescriptor *d = [MTLCounterSampleBufferDescriptor new];
        d.counterSet = ts;
        d.storageMode = MTLStorageModeShared;
        d.sampleCount = 2 * PROF_MAX;
        for (int i = 0; i < 2; ++i) {
            NSError *e = nil;
            psb_[i] = [m.dev newCounterSampleBufferWithDescriptor:d error:&e];
            if (!psb_[i]) {
                err = "ABYSS_PROFILE: " + std::string(e ? e.localizedDescription.UTF8String : "no sample buffer");
                return false;
            }
        }
        pfence_ = [m.dev newFence];
    }
    attn_v0 = getenv("ABYSS_ATTN_V0") && atoi(getenv("ABYSS_ATTN_V0")) != 0;
    if (const char *v = getenv("ABYSS_QSA_SG")) qsa_sg_max = (uint32_t) atoi(v);
    std::vector<std::string> unfuse;
    split("ABYSS_UNFUSE", unfuse);
    for (auto &u : unfuse) {
        if (u == "conc") fuse_conc = false;
        else if (u == "hc") fuse_hc = false;
        else if (u == "gu") fuse_gu = false;
        else if (u == "conv") fuse_conv = false;
        else if (u == "router") fuse_router = false;
        else if (err.empty()) err = "ABYSS_UNFUSE: unknown " + u;
    }
    std::vector<std::string> olds;
    split("ABYSS_OLD", olds);
    for (auto &u : olds) {
        if (u == "topk") wide_topk = false;
        else if (u == "hc_pre") wide_hcpre = false;
        else if (u == "hc_gemv") wide_hcgemv = false;
        else if (u == "down") wide_down = false;
        else if (u == "gu") wide_gu = false;
        else if (u == "union") union_exps = false;
        else if (err.empty()) err = "ABYSS_OLD: unknown " + u;
    }
    if (const char *g = getenv("ABYSS_UNION_MIN")) union_min = std::max(2, atoi(g));
    if (const char *g = getenv("ABYSS_NC_CHECK")) {
        const std::string v = g;
        if (v == "0") nc_check = 0;
        else if (v == "1") nc_check = 1;
        else if (v == "log") nc_check = 2;
        else if (v.compare(0, 5, "fail:") == 0 && v.size() > 5) nc_fail = v.substr(5);
        else if (err.empty()) err = "ABYSS_NC_CHECK: 0, 1, log or fail:<kernel name part>";
    }
    if (const char *g = getenv("ABYSS_GDN")) {
        const std::string v = g;
        if (v == "old") gdn_nc = 0;
        else if (v == "t4" || v == "new") gdn_nc = 4;
        else if (v == "t8") gdn_nc = 8;
        else if (err.empty()) err = "ABYSS_GDN: old, new, t4 or t8";
    }
    // every weight's type has a kernel
    auto chk = [&](const WRef &w, const char *what) {
        if (w.ok() && !gemv_kernel(w.type) && err.empty()) err = std::string(what) + ": " + type_name(w.type) + " not handled";
        if (w.ok()) {   // for nc_kernel_names and ncc_bytes_max
            wtypes_.insert(w.type);
            wne_max_ = std::max(wne_max_, (uint64_t) std::max(w.ne[0], w.ne[1]));
        }
    };
    for (const Layer &l : md.layers) {
        chk(l.hc_attn_di, "hc"); chk(l.hc_attn_up, "hc"); chk(l.hc_ffn_di, "hc"); chk(l.hc_ffn_up, "hc");
        chk(l.qkvz, "qkvz"); chk(l.ba, "ba"); chk(l.ssm_out, "ssm_out");
        chk(l.wq, "wq"); chk(l.wk, "wk"); chk(l.wv, "wv"); chk(l.wo, "wo"); chk(l.iq_proj, "iq"); chk(l.ik_proj, "ik");
        chk(l.router, "router"); chk(l.sh_gate_inp, "sh_gate_inp"); chk(l.gate_exps, "gate_exps"); chk(l.up_exps, "up_exps");
        chk(l.down_exps, "down_exps"); chk(l.gate_sh, "gate_sh"); chk(l.up_sh, "up_sh"); chk(l.down_sh, "down_sh");
        chk(l.ple_key, "ple_key"); chk(l.ple_value, "ple_value");
        if (l.gdn && (l.conv1d.type != T_F32 || l.ssm_a.type != T_F32 || l.dt_bias.type != T_F32 || l.ssm_norm.type != T_F32))
            err = "GDN small tensors: F32 expected";
        if (l.ple && l.ple_conv.type != T_F16) err = "ple_conv1d: F16 expected";
    }
    chk(md.output, "output"); chk(md.out_hc_down, "out_hc_down"); chk(md.out_hc_up, "out_hc_up");
    if (md.has_mtp) {
        chk(md.mtp_eh, "mtp eh_proj"); chk(md.mtp_hc_down, "mtp hc_head_down"); chk(md.mtp_hc_up, "mtp hc_head_up");
        if (md.mtp_enorm.type != T_F32 || md.mtp_hnorm.type != T_F32 || md.mtp_hc_norm.type != T_F32 ||
            md.mtp_eh.ne[0] != 2 * h.E || md.mtp_eh.ne[1] != h.E || md.mtp_hnorm.ne[0] != (int64_t) h.hc * h.E)
            err = "MTP: the nextn tensors' types or shapes";
    }
    if (!err.empty()) return false;
    if (h.ff_exp != h.ff_sh) { err = "expert and shared expert widths differ"; return false; }

    const uint64_t E = h.E, hcE = (uint64_t) h.hc * E, F = 4;
    hist_ = m.alloc((ctx_ + 1) * 4, "hist");
    // scratch: NCOL columns, each rounded up to 64 words (MTP 段 4)
    // G1: ABYSS_PREFILL=gemm, ub columns (ABYSS_UBATCH); the concurrent hc path only, no ABYSS_PROFILE
    {
        // the default is gemm (the preview); ABYSS_PREFILL=gemv for the a-position-at-a-time reference
        const char *pf = getenv("ABYSS_PREFILL");
        if (pf && std::string(pf) != "gemm" && std::string(pf) != "gemv")
            fprintf(stderr, "abyss-metal: ABYSS_PREFILL=%s: gemm or gemv; gemm used\n", pf);
        // ABYSS_MLX_GEMM=0 keeps an MLX model's prefill on gemv (a position at a time, the step-1 path)
        const bool mlx_gemv = md.mlx && getenv("ABYSS_MLX_GEMM") && atoi(getenv("ABYSS_MLX_GEMM")) == 0;
        if (!(pf && std::string(pf) == "gemv") && fuse_hc && !profile && !mlx_gemv) {
            ub = getenv("ABYSS_UBATCH") ? atoi(getenv("ABYSS_UBATCH")) : UB_DEFAULT;
            ub = std::max(NCOL, ub);   // no upper bound: encode_ub splits an ubatch into command buffers (ub_split)
            ub = std::min(ub, std::max(NCOL, (ctx_ + 31) / 32 * 32));   // no wider than the context
            if (getenv("ABYSS_UB_SPLIT")) ub_split = std::max(0, atoi(getenv("ABYSS_UB_SPLIT")));
        }
    }
    // the checks of 1-1 / 1-3, read whatever the prefill (main refuses them without ub)
    score_gemm = getenv("ABYSS_SCORE") && std::string(getenv("ABYSS_SCORE")) == "gemm";
    if (getenv("ABYSS_LAYERS")) layers_run = std::max(0, atoi(getenv("ABYSS_LAYERS")));
    if (layers_run > 0) fprintf(stderr, "abyss-metal: ABYSS_LAYERS=%d: only the first layers run (a check)\n", layers_run);
    auto S = [&](uint64_t words, const char *name, int ncol = 0) {
        Scr r;
        r.cs = (words + 63) / 64 * 64;
        r.b = m.alloc(r.cs * (ncol ? ncol : std::max(NCOL, ub)) * 4, name);
        return r;
    };
    const int QN = ub ? std::min(ub, (int) QCH) : NCOL;   // the per-query attention scratch's columns
    R_ = S(hcE, "R");
    {   // the RoPE table: (cos, sin) per position and frequency, in double
        rope_ = m.alloc((uint64_t) ctx_ * (h.n_rot / 2) * 8, "rope");
        float *r = (float *) rope_.contents;
        for (int p = 0; p < (m.dry ? 0 : ctx_); ++p)   // dry (--mem-check): the placeholder, not written
            for (int i = 0; i < h.n_rot / 2; ++i) {
                const double inv = std::pow(h.base, -2.0 * i / h.n_rot), a = p * inv;
                r[((uint64_t) p * (h.n_rot / 2) + i) * 2] = (float) std::cos(a);
                r[((uint64_t) p * (h.n_rot / 2) + i) * 2 + 1] = (float) std::sin(a);
            }
    }
    logits_ = S(h.n_vocab, "logits", NCOL);
    if (score_gemm) slog_ = S(h.n_vocab, "score_logits", SC);
    out_ = m.alloc(64 * 4, "out");
    ple_ring_ = m.alloc(16 * hcE * F, "ple_ring");
    const int L = (int) md.layers.size();   // the trunk's h.L layers and, with MTP, blk.L
    kc_.resize(L); vc_.resize(L); ikc_.resize(L); pooled_.resize(L);
    conv_st_[0].resize(L); conv_st_[1].resize(L); ssm_st_[0].resize(L); ssm_st_[1].resize(L);
    for (int il = 0; il < L; ++il) {
        if (md.layers[il].gdn) {
            for (int f = 0; f < 2; ++f) {
                conv_st_[f][il] = m.alloc((uint64_t) (h.d_conv - 1) * h.C * F, "conv_state");
                ssm_st_[f][il] = m.alloc((uint64_t) h.HV * h.S * h.S * F, "ssm_state");
            }
        } else {
            kc_[il] = m.alloc((uint64_t) ctx_ * h.KV * h.D * 2, "K");
            vc_[il] = m.alloc((uint64_t) ctx_ * h.KV * h.D * 2, "V");
            ikc_[il] = m.alloc((uint64_t) ctx_ * h.ID * F, "ik");
            pooled_[il] = m.alloc((uint64_t) (ctx_ / h.G) * h.ID * F, "pooled");
        }
    }
    const uint64_t k = h.n_used, ff = h.ff_exp;
    xn_ = S(hcE, "xn");
    t_ = S(1024, "t");
    lo_ = S(1024, "lo");
    inj_ = S(16, "inj");
    u_ = S(hcE, "u");
    x_ = S(E, "x");
    y_ = S(E, "y");
    qkvz_ = S((uint64_t) (h.C + h.V), "qkvz");
    ba_ = S((uint64_t) 2 * h.HV, "ba");
    h_ = S((uint64_t) h.C, "h");
    gy_ = S((uint64_t) std::max(h.V, h.H * h.D), "gy");
    qg_ = S((uint64_t) 2 * h.H * h.D, "qg");
    kraw_ = S((uint64_t) h.KV * h.D, "kraw");
    vraw_ = S((uint64_t) h.KV * h.D, "vraw");
    iqraw_ = S((uint64_t) h.IH * h.ID, "iqraw");
    ikraw_ = S((uint64_t) h.ID, "ikraw");
    qr_ = S((uint64_t) h.H * h.D, "qr");
    iqr_ = S((uint64_t) h.IH * h.ID, "iqr");
    sc_ = S((uint64_t) (ctx_ / h.G), "qsa_sc", std::max(QN, NCOL));
    sel_ = S((uint64_t) (ctx_ / h.G), "qsa_sel", std::max(QN, NCOL));
    list_ = S((uint64_t) (ctx_ / h.G + 1), "qsa_list", std::max(QN, NCOL));
    part_o_ = S((uint64_t) h.H * ATTN_NSEG * h.D, "attn_part_o", std::max(QN, NCOL));
    part_ml_ = S((uint64_t) h.H * ATTN_NSEG * 2, "attn_part_ml", std::max(QN, NCOL));
    og_ = S((uint64_t) h.H * h.D, "og");
    rl_ = S((uint64_t) h.n_exp, "router");
    eid_ = S(16, "eid");
    ewt_ = S(16, "ewt");
    g_ = S((k + 1) * ff, "g");
    up_ = S((k + 1) * ff, "up");
    act_ = S((k + 1) * ff, "act");
    d_ = S((k + 1) * E, "d");
    sgr_ = S(4, "sgr");
    emb_ = S(16 * 128, "ple_emb");
    if (md.ple_host && h.ple_layer >= 0) {
        // the ring: 2 ubatches (one encoded while the one before runs), at least 1024 positions (no wait in decode,
        // MTP's windows or a gemv prefill's chunk); never more than the context
        ring_ = (uint32_t) std::min(ctx_ + 1, std::max(2 * ub, 1024));
        const uint64_t nh = (uint64_t) h.ple_hpn * (h.ngram - 1);
        stage_ = m.alloc((uint64_t) ring_ * nh * md.ple_table.row_bytes, "ple_stage");
        stage_use_.assign(ring_, 0);
        plfence_ = [m.dev newFence];
        const char *cm = getenv("ABYSS_PLE_CACHE_MB");
        const uint64_t mb = cm && *cm ? (uint64_t) std::max(0, atoi(cm)) : 64;
        if (mb) pcache_ = std::make_unique<abyss::host::PleRowCache>(mb << 20, md.ple_table.row_bytes);
        if (const char *pp = getenv("ABYSS_PLE_PAR"); pp && *pp) ple_par = (uint32_t) std::max(0, atoi(pp));
        if (const char *nc = getenv("ABYSS_PLE_NOCACHE"); nc && atoi(nc) != 0) {
            if (md.ple_host_path.empty()) {
                fprintf(stderr, "abyss-metal: ABYSS_PLE_NOCACHE=1 needs the engram as its own file (--ple)\n");
                abort();
            }
            pfile_.fd = open(md.ple_host_path.c_str(), O_RDONLY);
            if (pfile_.fd < 0 || fcntl(pfile_.fd, F_NOCACHE, 1) != 0) {
                fprintf(stderr, "abyss-metal: ABYSS_PLE_NOCACHE: cannot open %s without the page cache\n",
                        md.ple_host_path.c_str());
                abort();
            }
            pfile_.off = md.ple_host_off;
            pfile_.page = (uint32_t) getpagesize();   // 16 KB on Apple silicon
            fprintf(stderr, "abyss-metal: ABYSS_PLE_NOCACHE=1: engram rows not in the %llu MB cache read from the SSD "
                            "(F_NOCACHE, %u-byte pages)\n",
                    (unsigned long long) mb, pfile_.page);
        }
        if (md.embd_host) {
            // ABYSS_EMBED=host (手順 4 B): token_embd's rows staged like the engram's, a ring of ring_ rows; the embed
            // kernels read it through eidx_ (eidx_[i] = i % ring_, so T rows from any slot need no wrap of their own)
            estage_ = m.alloc((uint64_t) ring_ * md.token_embd.row_bytes, "embd_stage");
            eidx_ = m.alloc((uint64_t) 2 * ring_ * 4, "embd_idx");
            int32_t *ix = (int32_t *) eidx_.contents;
            for (uint32_t i = 0; i < (m.dry ? 0 : 2 * ring_); ++i) ix[i] = (int32_t) (i % ring_);
        }
    }
    if (md.embd_host && !estage_) {
        fprintf(stderr, "abyss-metal: ABYSS_EMBED=host needs the engram read on the host (a PLE layer)\n");
        abort();
    }
    pk_ = S(hcE, "ple_key");
    pv_ = S(E, "ple_val");
    nparts_ = (uint32_t) ((h.n_vocab + chunk_ - 1) / chunk_);
    apv_ = S(nparts_, "argmax_v", NCOL);
    api_ = S(nparts_, "argmax_i", NCOL);
    dummy_ = m.alloc(256, "dummy");
    if (ub > 0) {
        {
            const char *mx = getenv("ABYSS_MM_X");
            if (mx && std::string(mx) == "float") mm_tile_ = 1;
            else if (mx && std::string(mx) != "half") fprintf(stderr, "abyss-metal: ABYSS_MM_X=%s: half or float; half used\n", mx);
            if (getenv("ABYSS_MM_XF32") && atoi(getenv("ABYSS_MM_XF32")) != 0) mm_tile_ = 2;
        }
        mmid_ = h.n_exp <= 256 && (uint64_t) ub * h.n_used <= MOE_MAP_ROWS &&
                !(getenv("ABYSS_MM_ID") && atoi(getenv("ABYSS_MM_ID")) == 0);
        if (!mmid_ && (uint64_t) ub * h.n_used > MOE_MAP_ROWS)
            fprintf(stderr, "abyss-metal: ubatch %d x %d experts > %d map rows: the routed experts as gemv (G1)\n", ub,
                    h.n_used, MOE_MAP_ROWS);
        if (mmid_) map_ = m.alloc((4 + 4 * (uint64_t) map_wmax(ub) + (uint64_t) ub * h.n_used) * 4, "moe_map");
    }
    un_ = m.alloc((1 + 2 * MOE_UMAX) * 4, "moe_union");
    union_stat = getenv("ABYSS_UNION_STAT") && atoi(getenv("ABYSS_UNION_STAT")) != 0;
    if (union_stat) ustat_ = m.alloc((uint64_t) USTAT_MAX * 4, "ustat");
    act_stat = getenv("ABYSS_ACT_MAX") && atoi(getenv("ABYSS_ACT_MAX")) != 0;
    attn_dense = getenv("ABYSS_ATTN_DENSE") && atoi(getenv("ABYSS_ATTN_DENSE")) != 0;
    if (attn_dense) fprintf(stderr, "ABYSS_ATTN_DENSE: no indexer selection (measurement only)\n");
    if (act_stat) {
        astat_ = m.alloc((uint64_t) ASTAT_MAX * 4, "astat");
        if (!m.dry) memset(astat_.contents, 0, (size_t) ASTAT_MAX * 4);
    }
    if (md.has_mtp) {
        Rsave_ = m.alloc(RSAVE_N * hcE * F, "Rsave");
        mtp_e_ = m.alloc(E * F, "mtp_e");
        mtp_en_ = m.alloc(E * F, "mtp_en");
        mtp_hn_ = m.alloc(hcE * F, "mtp_hn");
        mtp_cat_ = m.alloc(2 * hcE * F, "mtp_cat");
        eid_log = getenv("ABYSS_MTP_EIDS") && atoi(getenv("ABYSS_MTP_EIDS")) != 0;
        if (eid_log) eidlog_ = m.alloc((uint64_t) (h.L + 1) * NCOL * h.n_used * 4, "eidlog");
        mtp_keep_logits = getenv("ABYSS_MTP_CONF") && atoi(getenv("ABYSS_MTP_CONF")) != 0;
        if (mtp_keep_logits) mtp_logits_ = m.alloc((uint64_t) h.n_vocab * F, "mtp_logits");
    }
    return true;
}

id<MTLCommandBuffer> Engine::begin(id<MTLComputeCommandEncoder> __strong &enc, int prof_slot) {
    id<MTLCommandBuffer> cb = [m_->queue commandBufferWithUnretainedReferences];
    [cb encodeWaitForEvent:m_->ievent && iev_wait ? (id<MTLEvent>) m_->ievent : m_->event value:ev_];
    if (gwait_) [cb encodeWaitForEvent:gev_ value:gwait_];   // before any command: the host's token is in hist
    gwait_ = 0;
    if (estage_ && pwait_) {   // ABYSS_EMBED=host: the embed reads the host's rows, so ple_gate's wait comes first
        [cb encodeWaitForEvent:gev_ value:pwait_];
        pwait_ = 0;
    }
    cb_ = cb;
    prof_slot_ = profile && prof_slot >= 0 ? prof_slot : -1;
    if (prof_slot_ >= 0) {
        precs_[prof_slot_].clear();
        enc = prof_encoder();
    } else {
        enc = [cb computeCommandEncoderWithDispatchType:fuse_conc ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial];
    }
    enc_ = enc;
    resplit_ = false;
    hz_.reset();
    return cb;
}

// ABYSS_PROFILE: the encoder for dispatch n = precs_.size(), timed into samples 2n (its start) and 2n + 1 (its end).
// The buffers are untracked, so the fence orders the encoders (each waits for the one before it).
id<MTLComputeCommandEncoder> Engine::prof_encoder() {
    const size_t n = precs_[prof_slot_].size();
    MTLComputePassDescriptor *d = [MTLComputePassDescriptor computePassDescriptor];
    d.dispatchType = MTLDispatchTypeSerial;
    if (n < (size_t) PROF_MAX) {
        MTLComputePassSampleBufferAttachmentDescriptor *a = d.sampleBufferAttachments[0];
        a.sampleBuffer = psb_[prof_slot_];
        a.startOfEncoderSampleIndex = 2 * n;
        a.endOfEncoderSampleIndex = 2 * n + 1;
    }
    id<MTLComputeCommandEncoder> e = [cb_ computeCommandEncoderWithDescriptor:d];
    if (n > 0) [e waitForFence:pfence_];
    return e;
}

bool Engine::prof_take(int slot, ProfOut &o) {
    o.recs = precs_[slot];
    const size_t n = std::min(o.recs.size(), (size_t) PROF_MAX);
    o.recs.resize(n);
    o.t.clear();
    if (n == 0) return true;
    NSData *d = [psb_[slot] resolveCounterRange:NSMakeRange(0, 2 * n)];
    if (!d || d.length < 2 * n * sizeof(MTLCounterResultTimestamp)) return false;
    const MTLCounterResultTimestamp *r = (const MTLCounterResultTimestamp *) d.bytes;
    o.t.resize(2 * n);
    for (size_t i = 0; i < 2 * n; ++i) o.t[i] = r[i].timestamp;
    return true;
}

void Engine::end(id<MTLCommandBuffer> cb, id<MTLComputeCommandEncoder> enc, bool commit) {
    (void) enc;
    pwait_ = 0;   // an encode that stopped before the PLE layer (the caller still opens the gate)
    [enc_ endEncoding];   // with ABYSS_PROFILE the last of the encoders (an empty one)
    if (m_->ievent) [cb encodeSignalEvent:m_->ievent value:ev_ + 1];
    [cb encodeSignalEvent:m_->event value:++ev_];
    if (commit) [cb commit];
}

static bool skip_match(const std::string &key, const std::string &s) {
    auto pre = [&](const char *p) { return key.compare(0, strlen(p), p) == 0; };
    if (s == "@gemv") return pre("gemv") || pre("hc_up");
    if (s == "@hcgemv") return pre("hc_up") || pre("gemv_q8_0 8192x") || pre("gemv_q8w_r1s1 8192x");
    if (s == "@down5") return pre("gemv_q5_k 512x2048 x8") || pre("gemv_q5w_r2s4 512x2048 x8");
    if (s == "@attn") return pre("attn_") || pre("qsa_");
    if (s == "@gdn") return pre("gdn_");
    return key.compare(0, s.size(), s) == 0;
}

void Engine::dispatch(const char *k, MTLSize grid_tg, MTLSize tg, const std::string &tag) {
    int times = 1;
    bool nop = false;
    const double nb = nbytes_;
    nbytes_ = 0;
    std::string key;
    if (count || profile || !skip.empty() || !dup.empty()) {
        key = tag.empty() ? std::string(k) : tag;
        if (count) disp_count[key]++;
        for (auto &s : skip)
            if (skip_match(key, s)) nop = true;
        for (auto &s : dup)
            if (key.compare(0, s.size(), s) == 0) times = 2;
    }
    // 3a: on the concurrent encoder a barrier goes in only in front of a dispatch that touches what the group so far
    // wrote (or writes what it read); the serial encoder orders every dispatch itself.  A skipped dispatch keeps its
    // barrier (ABYSS_SKIP measures the rest as it runs).
    if (!fuse_conc || prof_slot_ >= 0) hz_.drop();
    else if (hz_.commit()) [enc_ memoryBarrierWithScope:MTLBarrierScopeBuffers];
    if (nop) {
        [enc_ setComputePipelineState:m_->pso("nop")];
        [enc_ dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    } else {
        [enc_ setComputePipelineState:m_->pso(k, (uint64_t) tg.width * tg.height * tg.depth)];
        for (int i = 0; i < times; ++i) [enc_ dispatchThreadgroups:grid_tg threadsPerThreadgroup:tg];
    }
    if (prof_slot_ >= 0) {
        // one encoder a dispatch: the next one's bindings go to a new encoder, which waits for this one
        precs_[prof_slot_].push_back({key, nb});
        [enc_ updateFence:pfence_];
        [enc_ endEncoding];
        enc_ = prof_encoder();
        return;
    }
    if (barriers) [enc_ memoryBarrierWithScope:MTLBarrierScopeBuffers];
    if (barriers || !fuse_conc) hz_.barrier();
}

static double now_ms_();
namespace {
struct NccRelease {
    Engine *e;
    ~NccRelease() { e->ncc_release(); }
};
}  // namespace

// ---- 0.2.6: the NC-column kernels' check (forward.h nc_pass; oMLX の row_exact_qmv を参考) ----
Scr Engine::ncc_scr(uint64_t n) {
    const uint64_t cs = (n + 63) & ~(uint64_t) 63;
    const uint64_t len = cs * NCOL * 4;
    if (ncc_used_ == ncc_buf_.size() || ncc_buf_[ncc_used_].length < len) {
        // not tracked (Mtl::alloc): freed by ncc_release once the encode that made it ends
        id<MTLBuffer> b = [m_->dev newBufferWithLength:len
                                               options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
        if (!b) {
            fprintf(stderr, "abyss-metal: nc-check: cannot allocate %llu bytes\n", (unsigned long long) len);
            exit(2);
        }
        b.label = @"nc_check";
        if (ncc_used_ == ncc_buf_.size()) ncc_buf_.push_back(b);
        else ncc_buf_[ncc_used_] = b;
    }
    id<MTLBuffer> b = ncc_buf_[ncc_used_++];
    memset(b.contents, 0, len);
    return Scr{b, cs};
}

void Engine::ncc_fill(const Scr &s, int nc, uint64_t n, uint32_t seed) {
    uint32_t r = 0x2545f491u * seed + 12345u;
    for (int c = 0; c < nc; ++c) {
        float *x = (float *) s.b.contents + (uint64_t) c * s.cs;
        for (uint64_t i = 0; i < n; ++i) {
            r = r * 1664525u + 1013904223u;
            const float u = (float) (r >> 8) * (2.0f / 16777216.0f) - 1.0f;   // [-1, 1)
            x[i] = (r & 0xff) == 0x5a ? (u < 0 ? -64.0f : 64.0f) : u;        // about 1 in 256 large
        }
    }
}

void Engine::ncc_release() {
    if (ncc_buf_.empty()) return;
    ncc_buf_.clear();
    ncc_used_ = 0;
}

std::string Engine::nc_check_line() const {
    char t[256];
    // 0.2.7: the parts after the total (the line's start unchanged: 0.2.6's readers match it)
    snprintf(t, sizeof t, "nc-check %s: %d ok / %d off / %.1f ms%s (pipelines %.1f ms, gpu wait %.1f ms)",
             m_->dev.name.UTF8String, ncc_pass_n, ncc_fail_n, ncc_ms, nc_check ? "" : " (ABYSS_NC_CHECK=0)", ncc_pso_ms,
             ncc_gpu_ms);
    return t;
}

std::vector<std::string> Engine::nc_kernel_names() const {
    // each weight type's kernels by family, the NC counts and one column (the fallback, and decode's); names not in
    // the metallib are dropped by Mtl::warm.  In the order the check asks for them (_c8 first, then _c4, _c3, _c2 and
    // the one column), so that on a slow compiler the first checks' pipelines are the first done
    static const char *fam[] = {"gemv_", "gemv_gu_", "gemv_rg_", "gemv_un_", "gemv_gu_un_", "gemv_r1_", "hc_up8_"};
    std::vector<std::string> toks;
    for (uint32_t t : wtypes_) {
        const char *k = gemv_kernel(t);
        if (!k) continue;
        toks.push_back(k + 5);
        if (t == T_Q5_K) toks.push_back("q5w");   // the wide Q5_K kernels (wide_down / wide_gu)
    }
    toks.push_back("a4");   // hc_up8_a4 (the others are not names)
    std::vector<std::string> v;
    for (const char *suf : {"_c8", "_c4", "_c3", "_c2", ""}) {
        for (const std::string &tok : toks)
            for (const char *f : fam) v.push_back(f + tok + suf);
        v.push_back(std::string("gemv_q8w_r1s1") + suf);   // mix's hyper-connection GEMV (MTP's columns too)
    }
    return v;
}

static const char *mm_kernel(uint32_t type, int tile);   // below

std::vector<std::string> Engine::run_kernel_names() const {
    // 0.2.7 (#75): the prefill's and decode's own kernels (not the NC set), for Mtl::warm.  In a request's order: the
    // gemm prefill's (when ub), then a column's (decode, and a short prompt's prefill), then MTP's.  Where a choice
    // hangs on a value known only at run time (the indexer's rank kernel by the context, the gdn path) both are in;
    // a name missed here is still made on first use (correct, only slower), and a name not in the metallib is dropped
    const Hparams &h = md_->hp;
    const bool mlx = md_->mlx;
    const char *ple_s = stage_ ? "ple_gather_staged" : mlx ? "ple_gather_mlx" : "ple_gather";
    const std::string emb = md_->token_embd.type == T_A8G64 ? "embed_a8g64" : "embed_iq4nl";
    std::vector<std::string> v;
    if (ub > 0) {
        static const char *const sfx[3] = {"", "_xf", "_xf32"};
        v.insert(v.end(), {emb + "_t", "hc_pre2_t", "hc_lo_t", "hc_combine_t", "gdn_seq", "gdn_conv_save",
                           "attn_prep_t", "pool_ub", "moe_topk4_t", "moe_topk", "moe_map", "swiglu_t", "moe_combine_t",
                           std::string(ple_s) + "_t", "ple_mix"});
        for (uint32_t t : wtypes_) {
            const char *k = mm_kernel(t, mm_tile_);
            if (!k) continue;
            v.push_back(k);
            v.push_back(std::string("mm_id_") + (mm_kernel(t, 0) + 3) + sfx[mm_tile_]);
            if (mm_tile_ != 2) v.push_back(mm_kernel(t, 2));   // the float-W tile (mm_f32_xf32 and the like)
        }
    }
    const bool w2 = wide_hcpre && h.E <= 4096, t4 = wide_topk && h.n_exp <= 256;
    v.insert(v.end(), {emb, w2 ? "hc_pre2" : "hc_pre", "rms_rows", "hc_lo", "hc_combine",
                       gdn_nc == 8 ? "gdn_t8" : "gdn_t4", "gdn_conv_step", "gdn_conv", "gdn_step", "attn_prep",
                       "qsa_score", attn_v0 ? "qsa_rank" : "qsa_rank_sg", "qsa_select", "qsa_list",
                       attn_v0 ? "attn_decode" : "attn_split", "attn_merge", t4 ? "moe_topk4" : "moe_topk",
                       "moe_union", "swiglu", "moe_combine", ple_s, "ple_mix", "argmax_part", "argmax_final"});
    if (wtypes_.count(T_Q5_K)) {
        if (wide_down) v.push_back("gemv_q5w_r2s4");
        if (wide_gu) v.push_back("gemv_guq5w_r2s4");
    }
    if (md_->has_mtp) v.insert(v.end(), {"copy_f32", "mtp_cat"});
    return v;
}

uint64_t Engine::ncc_bytes_max() const {
    const Hparams &h = md_->hp;
    const uint64_t n = std::max({wne_max_, (uint64_t) h.hc * h.E, (uint64_t) h.n_used * std::max<uint64_t>(h.ff_exp, h.E) + h.E,
                                 (uint64_t) inj_.cs});
    return 7 * ((n + 63) / 64 * 64) * NCOL * 4;
}

static bool ncc_forced(const std::string &fail, const std::string &key) {
    if (fail.empty()) return false;
    size_t a = 0;
    while (a <= fail.size()) {
        const size_t b = std::min(fail.find(',', a), fail.size());
        const std::string part = fail.substr(a, b - a);
        if (!part.empty() && (part == "all" || key.find(part) != std::string::npos)) return true;
        a = b + 1;
    }
    return false;
}

bool Engine::nc_pass(const std::string &key, int nc, const std::function<void(NcChk &)> &make) {
    if (ncc_force_) return ncc_force_ == 1;
    if (!nc_check) return true;
    if (auto it = ncc_.find(key); it != ncc_.end()) return it->second;
    const double t0 = now_ms_();
    const double pso0 = m_->pso_ms;
    const int pn0 = m_->pso_n;
    const size_t used0 = ncc_used_;
    NcChk c;
    make(c);
    // the encode in progress, put back after: its encoder, hazard record, column, and the switches dispatch() reads
    const Hazards hz = hz_;
    const id<MTLComputeCommandEncoder> enc = enc_;
    const int col = col_, pend = pend_, ps = prof_slot_;
    const bool cnt = count, prof = profile, as = act_stat, bar = barriers, conc = fuse_conc;
    const double nb = nbytes_;
    std::vector<std::string> sk, du;
    sk.swap(skip);
    du.swap(dup);
    count = profile = act_stat = barriers = false;
    fuse_conc = false;   // a serial encoder: no barriers to place
    prof_slot_ = -1;
    nbytes_ = 0;
    id<MTLCommandBuffer> cb = [m_->side_queue() commandBufferWithUnretainedReferences];
    enc_ = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
    hz_.reset();
    col_ = 0;
    ncc_force_ = 1;
    c.run(true);
    ncc_force_ = 2;
    c.run(false);
    ncc_force_ = 0;
    [enc_ endEncoding];
    const double tenc = now_ms_();
    [cb commit];
    [cb waitUntilCompleted];
    const double gwait = now_ms_() - tenc;
    hz_ = hz;
    enc_ = enc;
    col_ = col;
    pend_ = pend;
    prof_slot_ = ps;
    count = cnt;
    profile = prof;
    act_stat = as;
    barriers = bar;
    fuse_conc = conc;
    nbytes_ = nb;
    skip.swap(sk);
    dup.swap(du);
    // the bits: every compared float of the nc columns
    uint64_t ndiff = 0, first = 0, tot = 0;
    float maxd = 0;
    for (const NcCmp &p : c.cmp)
        for (int k = 0; k < nc; ++k) {
            const uint32_t *a = (const uint32_t *) p.a.b.contents + (uint64_t) k * p.a.cs;
            const uint32_t *b = (const uint32_t *) p.b.b.contents + (uint64_t) k * p.b.cs;
            for (uint64_t i = 0; i < p.n; ++i, ++tot)
                if (a[i] != b[i]) {
                    if (!ndiff) first = tot;
                    ++ndiff;
                    float fa, fb;
                    memcpy(&fa, a + i, 4);
                    memcpy(&fb, b + i, 4);
                    const float d = std::fabs(fa - fb);
                    if (!(d <= maxd)) maxd = d;   // NaN too
                }
        }
    const bool err = cb.status != MTLCommandBufferStatusCompleted;
    const bool forced = ncc_forced(nc_fail, key);
    const bool ok = !ndiff && !err && !forced;
    ncc_[key] = ok;
    ncc_used_ = used0;   // the buffers reused by the next check of this encode
    const double ms = now_ms_() - t0, pms = m_->pso_ms - pso0;
    ncc_ms += ms;
    ncc_pso_ms += pms;
    ncc_gpu_ms += gwait;
    (ok ? ncc_pass_n : ncc_fail_n)++;
    // 0.2.7 (#75): where a check's time goes - pipelines (made, or waited for from Mtl::warm, on this thread), the
    // wait for the GPU (the side queue's buffer: behind other work on the GPU too), its own GPU time
    const double gpu_t = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
    if (log_level() >= 1)
        LogLine("ncc").kv("key", key).kv("ok", ok).kv("ms", ms, 2).kv("pso_ms", pms, 2).kv("pso_new", m_->pso_n - pn0)
            .kv("gpu_wait_ms", gwait, 2).kv("gpu_ms", gpu_t, 3).emit();
    if (!ok)
        fprintf(stderr, "[nc-check] %s: %s %s: %llu/%llu floats differ (first %llu, max |d| %.3g)%s -> per-column\n",
                m_->dev.name.UTF8String, key.c_str(), err ? "command buffer failed" : "bits", (unsigned long long) ndiff,
                (unsigned long long) tot, (unsigned long long) first, maxd, forced ? " (forced: ABYSS_NC_CHECK=fail)" : "");
    else if (nc_check == 2)
        fprintf(stderr, "[nc-check] %s: %s ok (%llu floats, %.2f ms: pipelines %.2f ms (%d new), gpu wait %.2f ms, gpu %.3f ms)\n",
                m_->dev.name.UTF8String, key.c_str(), (unsigned long long) tot, ms, pms, m_->pso_n - pn0, gwait, gpu_t);
    return ok;
}

static const char *gu_kernel(uint32_t t) {
    switch (t) {
    case T_Q8_0: return "gemv_gu_q8_0";
    case T_Q4_K: return "gemv_gu_q4_k";
    case T_Q5_K: return "gemv_gu_q5_k";
    case T_A4G64: return "gemv_gu_a4g64";
    case T_A6G64: return "gemv_gu_a6g64";
    case T_A8G64: return "gemv_gu_a8g64";
    case T_A8G128: return "gemv_gu_a8g128";
    case T_A4G32: return "gemv_gu_a4g32";
    case T_IQ2_XXS: return "gemv_gu_iq2_xxs";
    case T_IQ2_XS: return "gemv_gu_iq2_xs";
    case T_IQ2_S: return "gemv_gu_iq2_s";
    case T_IQ3_XXS: return "gemv_gu_iq3_xxs";
    case T_IQ3_S: return "gemv_gu_iq3_s";
    default: return nullptr;
    }
}
static bool gu_ok(const WRef &g, const WRef &u) {
    return gu_kernel(g.type) && g.type == u.type && g.ne[0] == u.ne[0] && g.ne[1] == u.ne[1] && g.ne[2] == u.ne[2] &&
           g.row_bytes == u.row_bytes && g.nbytes == u.nbytes;
}

// ABYSS_ACT_MAX: max |x| of a GEMV's input (ncol columns of n floats, cs apart) into the slot named what
void Engine::astat(const std::string &what, Buf x, uint32_t n, uint32_t cs, int ncol) {
    if (!act_stat) return;
    int slot = -1;
    for (size_t i = 0; i < astat_names.size(); ++i)
        if (astat_names[i] == what) slot = (int) i;
    if (slot < 0) {
        if ((int) astat_names.size() >= ASTAT_MAX) return;
        slot = (int) astat_names.size();
        astat_names.push_back(what);
    }
    hz_.read((__bridge const void *) x.b, x.off, x.off + ((uint64_t) cs * (ncol - 1) + n) * 4);
    set(0, x);
    const uint32_t a[4] = {n, cs, 0, 0};
    [enc_ setBytes:a length:16 atIndex:1];
    setw(2, B(astat_, (uint64_t) slot));
    dispatch("absmax_acc", MTLSizeMake(ncol, 1, 1), MTLSizeMake(256, 1, 1), "astat");
}
void Engine::print_astat() const {
    const uint32_t *u = (const uint32_t *) astat_.contents;
    for (size_t i = 0; i < astat_names.size(); ++i) {
        float f;
        memcpy(&f, &u[i], 4);
        printf("AMAX %-40s %12.4g%s\n", astat_names[i].c_str(), f, f > 65504.f ? "  > half max" : "");
    }
}
static const char *tname(uint32_t t) { return type_name(t); }
void Engine::gemv(const WRef &w, Buf x, Buf y, int batch, Buf ids, uint32_t x_bs, uint32_t y_bs, const WRef *up) {
    if (act_stat) astat(std::string(tname(w.type)) + " " + std::to_string(w.ne[0]) + "x" + std::to_string(w.ne[1]) + (up ? " gu" : ""),
                        x, (uint32_t) w.ne[0], x_bs, x_bs ? batch : 1);
    GemvArgs a{};
    a.K = (uint32_t) w.ne[0];
    a.M = (uint32_t) w.ne[1];
    a.use_ids = ids.b != nil;
    a.x_bstride = x_bs;
    a.y_bstride = y_bs;
    a.row_bytes = w.row_bytes;
    a.w_bstride = w.ne[2] > 1 ? w.nbytes / (uint64_t) w.ne[2] : 0;
    [enc_ setBuffer:w.buf offset:w.off atIndex:0];
    [enc_ setBuffer:x.b offset:x.off atIndex:1];
    [enc_ setBuffer:y.b offset:y.off atIndex:2];
    // exact ranges: the stacked experts' gate / up (and down) and the shared expert's write disjoint parts of g_ / d_
    const uint64_t xn = (uint64_t) (x_bs ? (uint64_t) x_bs * (batch - 1) : 0) + a.K;
    const uint64_t yn = (uint64_t) (y_bs ? (uint64_t) y_bs * (batch - 1) : 0) + a.M;
    hz_.read((__bridge const void *) x.b, x.off, x.off + xn * 4);
    hz_.write((__bridge const void *) y.b, y.off, y.off + yn * 4);
    bytes(3, a);
    set(4, ids.b ? ids : B(dummy_));
    if (up) [enc_ setBuffer:up->buf offset:up->off atIndex:5];
    const char *kn = up ? gu_kernel(w.type) : gemv_kernel(w.type);
    uint32_t rows_tg = GEMV_NSG * GEMV_NR;
    // Q5_K: the uint4 loads need 16-byte aligned blocks (176 bytes each)
    if (!up && wide_down && w.type == T_Q5_K && w.off % 16 == 0 && w.row_bytes % 16 == 0 && a.w_bstride % 16 == 0) {
        kn = "gemv_q5w_r2s4";
        rows_tg = 8;
    }
    if (up && wide_gu && w.type == T_Q5_K && up->type == T_Q5_K && w.off % 16 == 0 && up->off % 16 == 0 &&
        w.row_bytes % 16 == 0 && a.w_bstride % 16 == 0) {
        kn = "gemv_guq5w_r2s4";
        rows_tg = 8;
    }
    std::string tag;
    if (profile) nbytes_ = (double) a.M * w.row_bytes * batch * (up ? 2 : 1) + 4.0 * (xn + yn);
    if (count || profile || !skip.empty() || !dup.empty()) {
        char t[96];
        snprintf(t, sizeof t, "%s %ux%u%s", kn, a.K, a.M, batch > 1 ? " x8" : "");
        tag = t;
    }
    dispatch(kn, MTLSizeMake((a.M + rows_tg - 1) / rows_tg, batch, 1), MTLSizeMake(32 * GEMV_NSG, 1, 1),
             tag);
}

static const char *rg_kernel(uint32_t t) {
    switch (t) {
    case T_F32: return "gemv_rg_f32";
    case T_F16: return "gemv_rg_f16";
    case T_BF16: return "gemv_rg_bf16";
    case T_Q8_0: return "gemv_rg_q8_0";
    case T_A4G64: return "gemv_rg_a4g64";
    case T_A6G64: return "gemv_rg_a6g64";
    case T_A8G64: return "gemv_rg_a8g64";
    case T_A8G128: return "gemv_rg_a8g128";
    case T_A4G32: return "gemv_rg_a4g32";
    default: return nullptr;
    }
}
static bool rg_ok(const WRef &w, const WRef &w2) {
    return rg_kernel(w.type) && w.type == w2.type && w.ne[0] == w2.ne[0] && w2.ne[1] == 1 && w.ne[2] == 1 &&
           w2.ne[2] == 1 && w.row_bytes == w2.row_bytes && w.ne[0] % 32 == 0;
}

// 3e: y[M] = W . x and y2[0] = W2 . x (one row) in one dispatch
void Engine::gemv_rg(const WRef &w, const WRef &w2, Buf x, Buf y, Buf y2) {
    if (act_stat) astat("router " + std::to_string(w.ne[0]) + "x" + std::to_string(w.ne[1]), x, (uint32_t) w.ne[0], 0, 1);
    GemvArgs a{};
    a.K = (uint32_t) w.ne[0];
    a.M = (uint32_t) w.ne[1];
    a.row_bytes = w.row_bytes;
    [enc_ setBuffer:w.buf offset:w.off atIndex:0];
    [enc_ setBuffer:w2.buf offset:w2.off atIndex:5];
    [enc_ setBuffer:x.b offset:x.off atIndex:1];
    [enc_ setBuffer:y.b offset:y.off atIndex:2];
    [enc_ setBuffer:y2.b offset:y2.off atIndex:6];
    hz_.read((__bridge const void *) x.b, x.off, x.off + (uint64_t) a.K * 4);
    hz_.write((__bridge const void *) y.b, y.off, y.off + (uint64_t) a.M * 4);
    hz_.write((__bridge const void *) y2.b, y2.off, y2.off + 4);
    bytes(3, a);
    const uint32_t rows_tg = GEMV_NSG * GEMV_NR;
    if (profile) nbytes_ = (double) (a.M + 1) * w.row_bytes + 4.0 * (a.K + a.M + 1);
    dispatch(rg_kernel(w.type), MTLSizeMake((a.M + 1 + rows_tg - 1) / rows_tg, 1, 1), MTLSizeMake(32 * GEMV_NSG, 1, 1));
}

// MTP 段 4: the NC-column kernels' counts (gemv.metal); scratch holds NCOL columns
static bool nc_kernel(int nc) { return nc == 2 || nc == 3 || nc == 4 || nc == 8; }
// the MLX affine types: Ld<DqA> (gemv.metal) unpacks a unit once for the columns
static bool aff_type(uint32_t t) { return t == T_A4G64 || t == T_A6G64 || t == T_A8G64 || t == T_A8G128 || t == T_A4G32; }
static bool gemv_nc_type(uint32_t t) {
    return t == T_F32 || t == T_F16 || t == T_BF16 || t == T_Q8_0 || t == T_Q6_K || aff_type(t);
}
static bool gu_nc_type(uint32_t t) { return t == T_Q8_0 || t == T_Q4_K || t == T_Q5_K || aff_type(t); }

bool Engine::gemv_n_pass(const WRef &w, int nc, const WRef *up, const std::string &kn) {
    const uint64_t K = (uint64_t) w.ne[0], M = (uint64_t) w.ne[1];
    return nc_pass(kn + " " + std::to_string(K) + "x" + std::to_string(M), nc, [&](NcChk &c) {
        const Scr cx = ncc_scr(K), ya = ncc_scr(M), yb = ncc_scr(M);
        ncc_fill(cx, nc, K, 1);
        c.cmp = {{ya, yb, M}};
        c.run = [this, &w, up, nc, cx, ya, yb](bool nck) { gemv_n(w, cx, nck ? ya : yb, nc, 0, 0, up); };
    });
}

bool Engine::nc_check_gemv(Mtl &m, const WRef &w, int nc, const WRef *up) {
    m_ = &m;
    if (!dummy_) dummy_ = m.alloc(256, "dummy");
    const std::string kn = std::string(up ? gu_kernel(w.type) : gemv_kernel(w.type)) + "_c" + std::to_string(nc);
    const bool ok = gemv_n_pass(w, nc, up, kn);
    ncc_release();
    return ok;
}

void Engine::gemv_n(const WRef &w, const Scr &x, const Scr &y, int nc, uint64_t xo, uint64_t yo, const WRef *up) {
    bool one = !nc_kernel(nc) || w.ne[2] != 1 || (up ? !gu_nc_type(w.type) : !gemv_nc_type(w.type));
    const std::string kn = one ? std::string() : std::string(up ? gu_kernel(w.type) : gemv_kernel(w.type)) + "_c" + std::to_string(nc);
    if (!one) one = !gemv_n_pass(w, nc, up, kn);
    if (nc == 1 || one) {
        const int c0 = col_;
        for (int c = 0; c < nc; ++c) {
            col_ = c0 + c;
            gemv(w, B(x, xo), B(y, yo), 1, {}, 0, 0, up);
        }
        col_ = c0;
        return;
    }
    GemvArgs a{};
    a.K = (uint32_t) w.ne[0];
    a.M = (uint32_t) w.ne[1];
    a.x_bstride = (uint32_t) x.cs;
    a.y_bstride = (uint32_t) y.cs;
    a.row_bytes = w.row_bytes;
    const Buf bx = B(x, xo), by = B(y, yo);
    if (act_stat) astat(std::string(tname(w.type)) + " " + std::to_string(w.ne[0]) + "x" + std::to_string(w.ne[1]) + (up ? " gu" : ""),
                        bx, (uint32_t) w.ne[0], (uint32_t) x.cs, nc);
    [enc_ setBuffer:w.buf offset:w.off atIndex:0];
    [enc_ setBuffer:bx.b offset:bx.off atIndex:1];
    [enc_ setBuffer:by.b offset:by.off atIndex:2];
    for (int c = 0; c < nc; ++c) {   // each column's exact range
        hz_.read((__bridge const void *) x.b, bx.off + c * x.cs * 4, bx.off + c * x.cs * 4 + (uint64_t) a.K * 4);
        hz_.write((__bridge const void *) y.b, by.off + c * y.cs * 4, by.off + c * y.cs * 4 + (uint64_t) a.M * 4);
    }
    bytes(3, a);
    if (up) [enc_ setBuffer:up->buf offset:up->off atIndex:5];
    if (profile) nbytes_ = (double) a.M * w.row_bytes * (up ? 2 : 1) + 4.0 * nc * (a.K + a.M);
    std::string tag;
    if (count || profile || !skip.empty() || !dup.empty()) tag = kn + " " + std::to_string(a.K) + "x" + std::to_string(a.M);
    const uint32_t rows_tg = GEMV_NSG * GEMV_NR;
    dispatch(kn.c_str(), MTLSizeMake((a.M + rows_tg - 1) / rows_tg, 1, 1), MTLSizeMake(32 * GEMV_NSG, 1, 1), tag);
}

void Engine::gemv_rg_n(const WRef &w, const WRef &w2, const Scr &x, const Scr &y, const Scr &y2, int nc) {
    const std::string kn = std::string(rg_kernel(w.type)) + "_c" + std::to_string(nc);
    if (nc == 1 || !nc_kernel(nc) ||
        !nc_pass(kn + " " + std::to_string(w.ne[0]) + "x" + std::to_string(w.ne[1]), nc, [&](NcChk &c) {
            const uint64_t K = (uint64_t) w.ne[0], M = (uint64_t) w.ne[1];
            const Scr cx = ncc_scr(K), ya = ncc_scr(M), yb = ncc_scr(M), ga = ncc_scr(1), gb = ncc_scr(1);
            ncc_fill(cx, nc, K, 2);
            c.cmp = {{ya, yb, M}, {ga, gb, 1}};
            c.run = [this, &w, &w2, nc, cx, ya, yb, ga, gb](bool nck) {
                gemv_rg_n(w, w2, cx, nck ? ya : yb, nck ? ga : gb, nc);
            };
        })) {
        const int c0 = col_;
        for (int c = 0; c < nc; ++c) {
            col_ = c0 + c;
            gemv_rg(w, w2, B(x), B(y), B(y2));
        }
        col_ = c0;
        return;
    }
    GemvArgs a{};
    a.K = (uint32_t) w.ne[0];
    a.M = (uint32_t) w.ne[1];
    a.x_bstride = (uint32_t) x.cs;
    a.y_bstride = (uint32_t) y.cs;
    a.pad = (uint32_t) y2.cs;   // y2's column stride
    a.row_bytes = w.row_bytes;
    const Buf bx = B(x), by = B(y), by2 = B(y2);
    if (act_stat) astat("router " + std::to_string(w.ne[0]) + "x" + std::to_string(w.ne[1]), bx, (uint32_t) w.ne[0], (uint32_t) x.cs, nc);
    [enc_ setBuffer:w.buf offset:w.off atIndex:0];
    [enc_ setBuffer:w2.buf offset:w2.off atIndex:5];
    [enc_ setBuffer:bx.b offset:bx.off atIndex:1];
    [enc_ setBuffer:by.b offset:by.off atIndex:2];
    [enc_ setBuffer:by2.b offset:by2.off atIndex:6];
    for (int c = 0; c < nc; ++c) {
        hz_.read((__bridge const void *) x.b, bx.off + c * x.cs * 4, bx.off + c * x.cs * 4 + (uint64_t) a.K * 4);
        hz_.write((__bridge const void *) y.b, by.off + c * y.cs * 4, by.off + c * y.cs * 4 + (uint64_t) a.M * 4);
        hz_.write((__bridge const void *) y2.b, by2.off + c * y2.cs * 4, by2.off + c * y2.cs * 4 + 4);
    }
    bytes(3, a);
    const uint32_t rows_tg = GEMV_NSG * GEMV_NR;
    if (profile) nbytes_ = (double) (a.M + 1) * w.row_bytes + 4.0 * nc * (a.K + a.M + 1);
    std::string tag;
    if (count || profile || !skip.empty() || !dup.empty()) tag = kn;
    dispatch(kn.c_str(), MTLSizeMake((a.M + 1 + rows_tg - 1) / rows_tg, 1, 1), MTLSizeMake(32 * GEMV_NSG, 1, 1), tag);
}

// 3b: column col_'s pending residual write (pend: 0 none, 1 y_, 2 the MoE's d_), then the norm of each stream
void Engine::hc_pre_col(const WRef &norm, int pend) {
    const Hparams &h = md_->hp;
    HcPreArgs pa{(uint32_t) h.E, (uint32_t) h.hc, (uint32_t) pend, (uint32_t) h.n_used, (float) h.eps, 0, 0, 0};
    setrw(0, B(R_));
    [enc_ setBuffer:norm.buf offset:norm.off atIndex:1];
    setw(2, B(xn_));
    set(3, pend == 1 ? B(y_) : pend == 2 ? B(d_) : B(dummy_));
    set(4, pend ? B(inj_) : B(dummy_));
    set(5, pend == 2 ? B(ewt_) : B(dummy_));
    set(6, pend == 2 ? B(sgr_) : B(dummy_));
    bytes(7, pa);
    const bool w2 = wide_hcpre && h.E <= 4096;
    dispatch(w2 ? "hc_pre2" : "hc_pre", MTLSizeMake(h.hc, 1, 1), MTLSizeMake(w2 ? 1024 : 256, 1, 1));
}

// the hyper-connection mixer: xn = per-stream rms(R) w; t = [down | inject] . xn; lo = silu(t / hc);
// u = up . lo; x = mean_c sigmoid(u_c) xn_c; inj = 2 sigmoid(t_inject / hc)
void Engine::mix(const WRef &norm, const WRef &down, const WRef &up, bool inject, int nc) {
    const Hparams &h = md_->hp;
    const int c0 = col_;
    const bool q8w = wide_hcgemv && down.type == T_Q8_0 && down.ne[2] == 1 && down.ne[0] % 32 == 0 &&
                     down.off % 2 == 0 && down.row_bytes % 2 == 0;
    const bool up8 = fuse_hc && up.type == T_Q8_0 && h.hc <= HC_MAX && h.hc_lr <= HC_NLO_MAX && h.hc_lr % 32 == 0;
    // an MLX model (affine down / up): the same spread of the work (gemv_r1_<a>, hc_up8_<a>), gemv_t's row sums (bits);
    // NC columns: gemv_r1_<a>_cN, hc_up8_<a>_cN.  ABYSS_OLD=hc_gemv: gemv + hc_lo + gemv + hc_combine
    const bool hca = wide_hcgemv && fuse_hc && aff_type(down.type) && aff_type(up.type) && down.ne[2] == 1 &&
                     h.hc <= HC_MAX && h.hc_lr <= 256 && h.hc_lr % 32 == 0;
    if (nc > 1 && !(nc_kernel(nc) && ((q8w && up8) || hca) && wide_hcgemv && h.hc_lr <= 256 && mix_pass(down, up, inject, nc, q8w, up8, hca))) {
        // no NC kernels for this path: a column at a time
        const int pend = pend_;
        for (int c = 0; c < nc; ++c) {
            col_ = c0 + c;
            pend_ = pend;
            mix(norm, down, up, inject, 1);
        }
        col_ = c0;
        return;
    }
    for (int c = 0; c < nc; ++c) {
        col_ = c0 + c;
        if (fuse_hc) {
            hc_pre_col(norm, pend_);   // 3b: the pending residual write, then the norm
        } else {
            RmsArgs ra{(uint32_t) h.E, (uint32_t) h.E, (float) h.eps, 0};
            set(0, B(R_));
            [enc_ setBuffer:norm.buf offset:norm.off atIndex:1];
            setw(2, B(xn_));
            bytes(3, ra);
            dispatch("rms_rows", MTLSizeMake(h.hc, 1, 1), MTLSizeMake(256, 1, 1));
        }
    }
    col_ = c0;
    if (fuse_hc) pend_ = 0;
    if (act_stat) {
        astat("hc down xn 8192", Bn(xn_, nc), (uint32_t) down.ne[0], (uint32_t) xn_.cs, nc);
        astat("hc t (lo = silu(t / hc))", Bn(t_, nc), (uint32_t) down.ne[1], (uint32_t) t_.cs, nc);
    }
    mix_tail(down, up, inject, nc, q8w, up8, hca);
}

// the NC-column check of mix()'s GEMVs: mix_tail with nc columns against it a column at a time (the kernels a
// column's mix() runs: gemv_q8w_r1s1 / gemv_r1_<a>, hc_up8_a4 / hc_up8_<a>); t_, x_ and inj_ compared
bool Engine::mix_pass(const WRef &down, const WRef &up, bool inject, int nc, bool q8w, bool up8, bool hca) {
    const Hparams &h = md_->hp;
    const std::string dk = q8w ? std::string("gemv_q8w_r1s1") : std::string("gemv_r1_") + (gemv_kernel(down.type) + 5);
    const std::string uk = hca ? std::string("hc_up8_") + (gemv_kernel(up.type) + 5) : std::string("hc_up8_a4");
    const std::string key = "mix " + dk + "_c" + std::to_string(nc) + " " + std::to_string(down.ne[0]) + "x" +
                            std::to_string(down.ne[1]) + " " + uk + "_c" + std::to_string(nc) + " " + std::to_string(up.ne[0]) +
                            "x" + std::to_string(up.ne[1]) + (inject ? " inj" : "");
    return nc_pass(key, nc, [&](NcChk &c) {
        const uint64_t nxn = (uint64_t) h.hc * h.E, nt = (uint64_t) down.ne[1], nx = (uint64_t) h.E, ni = inj_.cs;
        const Scr cxn = ncc_scr(nxn), ta = ncc_scr(nt), tb = ncc_scr(nt), xa = ncc_scr(nx), xb = ncc_scr(nx),
                  ia = ncc_scr(ni), ib = ncc_scr(ni);
        ncc_fill(cxn, nc, nxn, 3);
        c.cmp = {{ta, tb, nt}, {xa, xb, nx}, {ia, ib, ni}};
        c.run = [this, &down, &up, inject, nc, q8w, up8, hca, cxn, ta, tb, xa, xb, ia, ib](bool nck) {
            const Scr sxn = xn_, st = t_, sx = x_, si = inj_;
            xn_ = cxn;
            t_ = nck ? ta : tb;
            x_ = nck ? xa : xb;
            inj_ = nck ? ia : ib;
            if (nck) mix_tail(down, up, inject, nc, q8w, up8, hca);
            else
                for (int k = 0; k < nc; ++k) {
                    col_ = k;
                    mix_tail(down, up, inject, 1, q8w, up8, hca);
                }
            col_ = 0;
            xn_ = sxn;
            t_ = st;
            x_ = sx;
            inj_ = si;
        };
    });
}

// mix() after the norms: t = [down | inject] . xn, then x (and inj) from t and xn; nc columns from col_
void Engine::mix_tail(const WRef &down, const WRef &up, bool inject, int nc, bool q8w, bool up8, bool hca) {
    const Hparams &h = md_->hp;
    if (q8w) {
        // the same row sums as gemv_q8_0 (bits equal), one row a 32-thread threadgroup: the 8192 x 260 GEMV
        // spread over 260 threadgroups instead of 33
        GemvArgs a{};
        a.K = (uint32_t) down.ne[0];
        a.M = (uint32_t) down.ne[1];
        a.row_bytes = down.row_bytes;
        a.x_bstride = (uint32_t) xn_.cs;
        a.y_bstride = (uint32_t) t_.cs;
        [enc_ setBuffer:down.buf offset:down.off atIndex:0];
        set(1, Bn(xn_, nc));
        setw(2, Bn(t_, nc));
        bytes(3, a);
        if (profile) nbytes_ = (double) a.M * down.row_bytes + 4.0 * nc * (a.K + a.M);
        const std::string kn = nc == 1 ? std::string("gemv_q8w_r1s1") : "gemv_q8w_r1s1_c" + std::to_string(nc);
        std::string tag;
        if (count || profile || !skip.empty() || !dup.empty()) tag = kn + " " + std::to_string(a.K) + "x" + std::to_string(a.M);
        dispatch(kn.c_str(), MTLSizeMake(a.M, 1, 1), MTLSizeMake(32, 1, 1), tag);
    } else if (hca) {
        GemvArgs a{};
        a.K = (uint32_t) down.ne[0];
        a.M = (uint32_t) down.ne[1];
        a.row_bytes = down.row_bytes;
        a.x_bstride = (uint32_t) xn_.cs;
        a.y_bstride = (uint32_t) t_.cs;
        [enc_ setBuffer:down.buf offset:down.off atIndex:0];
        set(1, Bn(xn_, nc));
        setw(2, Bn(t_, nc));
        bytes(3, a);
        if (profile) nbytes_ = (double) a.M * down.row_bytes + 4.0 * nc * (a.K + a.M);
        const std::string kn = std::string("gemv_r1_") + (gemv_kernel(down.type) + 5) +
                               (nc == 1 ? std::string() : "_c" + std::to_string(nc));
        std::string tag;
        if (count || profile || !skip.empty() || !dup.empty()) tag = kn + " " + std::to_string(a.K) + "x" + std::to_string(a.M);
        dispatch(kn.c_str(), MTLSizeMake(a.M, 1, 1), MTLSizeMake(32, 1, 1), tag);
    } else
        gemv(down, B(xn_), B(t_));   // nc = 1 here
    if (up8 || hca) {
        [enc_ setBuffer:up.buf offset:up.off atIndex:0];
        set(1, Bn(t_, nc));
        set(2, Bn(xn_, nc));
        setw(3, Bn(x_, nc));
        setw(4, Bn(inj_, nc));
        // the up weights, xn (hc x E) and x
        if (profile) nbytes_ = (double) up.nbytes + 4.0 * nc * ((double) h.hc * h.E + h.E);
        if (nc > 1) {
            HcUpNArgs ua{(uint32_t) h.E, (uint32_t) h.hc, (uint32_t) h.hc_lr, inject ? 1u : 0u, up.row_bytes,
                         (uint32_t) t_.cs, (uint32_t) xn_.cs, (uint32_t) x_.cs, (uint32_t) inj_.cs};
            bytes(5, ua);
            const std::string kn = (hca ? std::string("hc_up8_") + (gemv_kernel(up.type) + 5) : std::string("hc_up8_a4")) +
                                   "_c" + std::to_string(nc);
            dispatch(kn.c_str(), MTLSizeMake((h.E + 15) / 16, 1, 1), MTLSizeMake(128, 1, 1));
            return;
        }
        HcUpArgs ua{(uint32_t) h.E, (uint32_t) h.hc, (uint32_t) h.hc_lr, inject ? 1u : 0u, up.row_bytes};
        bytes(5, ua);
        if (hca)
            dispatch((std::string("hc_up8_") + (gemv_kernel(up.type) + 5)).c_str(), MTLSizeMake((h.E + 15) / 16, 1, 1),
                     MTLSizeMake(128, 1, 1));
        else if (wide_hcgemv && h.hc_lr <= 256)   // 8 lanes an output, 16 outputs a threadgroup (bits equal to hc_up_q8_0)
            dispatch("hc_up8_a4", MTLSizeMake((h.E + 15) / 16, 1, 1), MTLSizeMake(128, 1, 1));
        else
            dispatch("hc_up_q8_0", MTLSizeMake((h.E + GEMV_NSG - 1) / GEMV_NSG, 1, 1), MTLSizeMake(32 * GEMV_NSG, 1, 1));
        return;
    }
    HcArgs ha{(uint32_t) h.E, (uint32_t) h.hc, (uint32_t) h.hc_lr, inject ? 1u : 0u};
    set(0, B(t_));
    setw(1, B(lo_));
    setw(2, B(inj_));
    bytes(3, ha);
    dispatch("hc_lo", MTLSizeMake((h.hc_lr + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
    gemv(up, B(lo_), B(u_));
    set(0, B(u_));
    set(1, B(xn_));
    setw(2, B(x_));
    bytes(3, ha);
    dispatch("hc_combine", MTLSizeMake(h.E / 256, 1, 1), MTLSizeMake(256, 1, 1));
}

// nc columns at positions p .. p + nc - 1: column c reads the state of p + c - 1 (buffer (p + c - 1) & 1) and writes
// p + c's (buffer (p + c) & 1); the hazards order the columns
void Engine::gdn(int il, int p, int nc) {
    const Hparams &h = md_->hp;
    const Layer &l = md_->layers[il];
    const int c0 = col_;
    gemv_n(l.qkvz, x_, qkvz_, nc);
    gemv_n(l.ba, x_, ba_, nc);
    const bool conv_in = h.C == (2 * h.HK + h.HV) * h.S && h.HV >= h.HK;
    for (int c = 0; c < nc; ++c) {
        col_ = c0 + c;
        const int pc = p + c, cur = pc & 1, prev = cur ^ 1;
        GdnArgs ga{(uint32_t) h.C, (uint32_t) h.HK, (uint32_t) h.HV, (uint32_t) h.S, pc == 0 ? 1u : 0u, (float) h.eps, 0, 0};
        const bool t4 = gdn_nc && conv_in && h.S == 128;
        if (t4 || (fuse_conv && conv_in)) {
            // t4: the transposed state, gdn_t4 / gdn_t8 (ggml の kernel_gated_delta_net を参考); else 3d, the conv
            // inside the step
            [enc_ setBuffer:l.conv1d.buf offset:l.conv1d.off atIndex:0];
            set(1, B(qkvz_));
            set(2, B(ba_));
            [enc_ setBuffer:l.ssm_a.buf offset:l.ssm_a.off atIndex:3];
            [enc_ setBuffer:l.dt_bias.buf offset:l.dt_bias.off atIndex:4];
            [enc_ setBuffer:l.ssm_norm.buf offset:l.ssm_norm.off atIndex:5];
            set(6, B(ssm_st_[prev][il]));
            setw(7, B(ssm_st_[cur][il]));
            setw(8, B(gy_));
            bytes(9, ga);
            set(10, B(conv_st_[prev][il]));
            setw(11, B(conv_st_[cur][il]));
            if (t4)
                dispatch(gdn_nc == 8 ? "gdn_t8" : "gdn_t4", MTLSizeMake(h.HV, 1, 1), MTLSizeMake(h.S / gdn_nc * 32, 1, 1));
            else
                dispatch("gdn_conv_step", MTLSizeMake(h.HV, 1, 1), MTLSizeMake(h.S, 1, 1));
            continue;
        }
        set(0, B(qkvz_));
        [enc_ setBuffer:l.conv1d.buf offset:l.conv1d.off atIndex:1];
        set(2, B(conv_st_[prev][il]));
        setw(3, B(conv_st_[cur][il]));
        setw(4, B(h_));
        bytes(5, ga);
        dispatch("gdn_conv", MTLSizeMake((h.C + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
        set(0, B(h_));
        set(1, B(qkvz_));
        set(2, B(ba_));
        [enc_ setBuffer:l.ssm_a.buf offset:l.ssm_a.off atIndex:3];
        [enc_ setBuffer:l.dt_bias.buf offset:l.dt_bias.off atIndex:4];
        [enc_ setBuffer:l.ssm_norm.buf offset:l.ssm_norm.off atIndex:5];
        set(6, B(ssm_st_[prev][il]));
        setw(7, B(ssm_st_[cur][il]));
        setw(8, B(gy_));
        bytes(9, ga);
        dispatch("gdn_step", MTLSizeMake(h.HV, 1, 1), MTLSizeMake(h.S, 1, 1));
    }
    col_ = c0;
    gemv_n(l.ssm_out, gy_, y_, nc);
}

// nc columns: each column's K / V (and indexer) row is written before the next column's attention reads the cache
// (the cache is declared whole); the steps after attn_prep go a step at a time over the columns
void Engine::attn(int il, int p, int nc, bool dense, bool rows_only) {
    const Hparams &h = md_->hp;
    const Layer &l = md_->layers[il];
    const int c0 = col_;
    // rows_only (the MTP layer's rows in a prefill): only the cache rows, k / v and the indexer's ik; no wq, no
    // iq_proj, and attn_prep over the kv and ik groups alone
    if (!rows_only) gemv_n(l.wq, x_, qg_, nc);
    gemv_n(l.wk, x_, kraw_, nc);
    gemv_n(l.wv, x_, vraw_, nc);
    if (!rows_only) gemv_n(l.iq_proj, x_, iqraw_, nc);
    gemv_n(l.ik_proj, x_, ikraw_, nc);
    for (int c = 0; c < nc; ++c) {
        col_ = c0 + c;
        AttnPrepArgs pa{(uint32_t) (p + c), (uint32_t) h.H, (uint32_t) h.KV, (uint32_t) h.D, (uint32_t) h.IH,
                        (uint32_t) h.ID, (uint32_t) h.n_rot, (uint32_t) h.G, (float) h.eps, rows_only ? 1u : 0u, 0, 0};
        set(0, B(qg_));
        set(1, B(kraw_));
        set(2, B(vraw_));
        [enc_ setBuffer:l.q_norm.buf offset:l.q_norm.off atIndex:3];
        [enc_ setBuffer:l.k_norm.buf offset:l.k_norm.off atIndex:4];
        set(5, B(rope_));
        setw(6, B(qr_));
        setrw(7, B(kc_[il]));   // one row written; the whole cache declared (attn_split reads it)
        setrw(8, B(vc_[il]));
        set(9, B(iqraw_));
        set(10, B(ikraw_));
        [enc_ setBuffer:l.iq_norm.buf offset:l.iq_norm.off atIndex:11];
        [enc_ setBuffer:l.ik_norm.buf offset:l.ik_norm.off atIndex:12];
        setw(13, B(iqr_));
        setrw(14, B(ikc_[il]));
        setrw(15, B(pooled_[il]));
        bytes(16, pa);
        dispatch("attn_prep", MTLSizeMake(rows_only ? h.KV + 1 : h.H + h.KV + h.IH + 1, 1, 1), MTLSizeMake(h.D, 1, 1));
    }
    col_ = c0;
    if (rows_only) return;
    attn_read(il, p, nc, dense);
    gemv_n(l.wo, og_, y_, nc);
}

// attn()'s steps after attn_prep for nc columns from col_ (positions p ..): the indexer's selection and the
// split-K attention, a step at a time over the columns; the per-query scratch through Bq
void Engine::attn_read(int il, int p, int nc, bool dense) {
    const Hparams &h = md_->hp;
    const int c0 = col_;
    const uint32_t budget = (uint32_t) (h.top_k / h.G);
    auto cells = [&](int c, uint32_t &n, uint32_t &complete, bool &use_sel) {
        n = (uint32_t) (p + c) + 1;
        complete = n / h.G;
        use_sel = !dense && !attn_dense && complete > budget;
    };
    // the indexer's selection, a step at a time over the columns
    for (int stage = 0; stage < 3; ++stage) {
        if (attn_v0 && stage == 2) break;
        for (int c = 0; c < nc; ++c) {
            uint32_t n, complete;
            bool use_sel;
            cells(c, n, complete, use_sel);
            if (!use_sel) continue;
            col_ = c0 + c;
            QsaArgs qa{complete, budget, (uint32_t) h.ID, (uint32_t) h.IH};
            if (stage == 0) {
                set(0, B(iqr_));
                set(1, B(pooled_[il]));
                setw(2, Bq(sc_));
                bytes(3, qa);
                dispatch("qsa_score", MTLSizeMake((complete + 7) / 8, 1, 1), MTLSizeMake(256, 1, 1));
            } else if (stage == 1) {
                set(0, Bq(sc_));
                setw(1, Bq(sel_));
                bytes(2, qa);
                if (attn_v0)
                    dispatch("qsa_rank", MTLSizeMake((complete + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
                else if (complete <= qsa_sg_max)
                    dispatch("qsa_rank_sg", MTLSizeMake((complete + 7) / 8, 1, 1), MTLSizeMake(256, 1, 1));
                else
                    dispatch("qsa_select", MTLSizeMake(1, 1, 1), MTLSizeMake(1024, 1, 1));
            } else {
                set(0, Bq(sel_));
                setw(1, Bq(list_));
                bytes(2, qa);
                dispatch("qsa_list", MTLSizeMake(1, 1, 1), MTLSizeMake(1024, 1, 1));
            }
        }
    }
    const float scale = (float) (1.0 / std::sqrt((double) h.D));
    for (int stage = 0; stage < 2; ++stage) {
        if (attn_v0 && stage == 1) break;
        for (int c = 0; c < nc; ++c) {
            uint32_t n, complete;
            bool use_sel;
            cells(c, n, complete, use_sel);
            col_ = c0 + c;
            if (attn_v0) {
                AttnArgs aa{n, complete, use_sel ? 1u : 0u, (uint32_t) h.H, (uint32_t) h.KV, (uint32_t) h.D,
                            (uint32_t) h.G, scale};
                set(0, B(qr_));
                set(1, B(kc_[il]));
                set(2, B(vc_[il]));
                set(3, Bq(sel_));
                set(4, B(qg_));
                setw(5, B(og_));
                bytes(6, aa);
                dispatch("attn_decode", MTLSizeMake(h.H, 1, 1), MTLSizeMake(256, 1, 1));
                continue;
            }
            // split-K (step 2.5): the kept cells in ATTN_NSEG segments, merged in segment order
            AttnSplitArgs sa{n, complete, use_sel ? 1u : 0u, (uint32_t) h.H, (uint32_t) h.KV, (uint32_t) h.D,
                             (uint32_t) h.G, ATTN_NSEG, budget, scale, 0, 0};
            if (stage == 0) {
                set(0, B(qr_));
                set(1, B(kc_[il]));
                set(2, B(vc_[il]));
                set(3, Bq(list_));
                setw(4, Bq(part_o_));
                setw(5, Bq(part_ml_));
                bytes(6, sa);
                dispatch("attn_split", MTLSizeMake(ATTN_NSEG, h.H, 1), MTLSizeMake(256, 1, 1));
            } else {
                set(0, Bq(part_o_));
                set(1, Bq(part_ml_));
                set(2, B(qg_));
                setw(3, B(og_));
                bytes(4, sa);
                dispatch("attn_merge", MTLSizeMake(h.H, 1, 1), MTLSizeMake(h.D, 1, 1));
            }
        }
    }
    col_ = c0;
}

// MTP 段 5: the kernel a column's expert GEMV would use (gemv / gu_kernel's choice), as its union kernel's stem
static const char *un_stem(const WRef &w, const WRef *up, bool wide_down, bool wide_gu) {
    const bool al = w.off % 16 == 0 && w.row_bytes % 16 == 0 && (w.nbytes / (uint64_t) w.ne[2]) % 16 == 0;
    if (up) {
        if (up->type != w.type) return nullptr;
        switch (w.type) {
        case T_Q8_0: return "gemv_gu_un_q8_0";
        case T_Q4_K: return "gemv_gu_un_q4_k";
        case T_Q5_K: return wide_gu && al && up->off % 16 == 0 ? "gemv_gu_un_q5w" : "gemv_gu_un_q5_k";
        default: return nullptr;
        }
    }
    switch (w.type) {
    case T_Q8_0: return "gemv_un_q8_0";
    case T_Q4_K: return "gemv_un_q4_k";
    case T_Q5_K: return wide_down && al ? "gemv_un_q5w" : "gemv_un_q5_k";
    case T_Q6_K: return "gemv_un_q6_k";
    default: return nullptr;
    }
}

bool Engine::gemv_un(const WRef &w, const Scr &x, uint32_t xss, const Scr &y, uint32_t yss, int nc, const WRef *up) {
    const char *stem = un_stem(w, up, wide_down, wide_gu);
    if (!stem) return false;
    const Hparams &h = md_->hp;
    const std::string kn = std::string(stem) + "_c" + std::to_string(nc);
    // the check: moe_union and this union GEMV against what moe() runs without it, each column's k experts by
    // gemv() with ids (the routed experts have no other NC kernel); the ids random, k distinct a column from 2k
    // experts (columns sharing some)
    if (!nc_pass(kn + " " + std::to_string(w.ne[0]) + "x" + std::to_string(w.ne[1]), nc, [&](NcChk &c) {
            const uint32_t k = (uint32_t) h.n_used;
            const uint64_t K = (uint64_t) w.ne[0], M = (uint64_t) w.ne[1];
            const uint64_t xn = (xss ? (uint64_t) xss * (k - 1) : 0) + K, yn = (uint64_t) yss * (k - 1) + M;
            const Scr cx = ncc_scr(xn), ya = ncc_scr(yn), yb = ncc_scr(yn), ce = ncc_scr(k);
            const id<MTLBuffer> cu = ncc_scr((1 + 2 * MOE_UMAX) / NCOL + 1).b;   // its own union table
            ncc_fill(cx, nc, xn, 4);
            uint32_t r = 0x9e3779b9u;
            const uint32_t pool = std::min<uint32_t>(2 * k, (uint32_t) h.n_exp);
            for (int col = 0; col < nc; ++col) {
                uint32_t *e = (uint32_t *) ce.b.contents + (uint64_t) col * ce.cs;
                for (uint32_t j = 0; j < k; ++j) {
                    uint32_t v;
                    bool dupl;
                    do {
                        r = r * 1664525u + 1013904223u;
                        v = (r >> 8) % pool;
                        dupl = false;
                        for (uint32_t i = 0; i < j; ++i) dupl |= e[i] == v;
                    } while (dupl);
                    e[j] = v;
                }
            }
            c.cmp = {{ya, yb, yn}};
            c.run = [this, &w, up, xss, yss, nc, k, cx, ya, yb, ce, cu](bool nck) {
                const Scr se = eid_;
                const id<MTLBuffer> su = un_;
                eid_ = ce;
                un_ = cu;
                if (nck) {
                    union_build(nc);
                    gemv_un(w, cx, xss, ya, yss, nc, up);
                } else
                    for (int col = 0; col < nc; ++col) {
                        col_ = col;
                        gemv(w, B(cx), B(yb), (int) k, B(eid_), xss, yss, up);
                    }
                col_ = 0;
                eid_ = se;
                un_ = su;
            };
        }))
        return false;
    UnArgs a{};
    a.K = (uint32_t) w.ne[0];
    a.M = (uint32_t) w.ne[1];
    a.xcs = (uint32_t) x.cs;
    a.ycs = (uint32_t) y.cs;
    a.xss = xss;
    a.yss = yss;
    a.row_bytes = w.row_bytes;
    a.w_bstride = w.nbytes / (uint64_t) w.ne[2];
    const uint32_t k = (uint32_t) h.n_used;
    const Buf bx = B(x), by = B(y);
    [enc_ setBuffer:w.buf offset:w.off atIndex:0];
    [enc_ setBuffer:bx.b offset:bx.off atIndex:1];
    [enc_ setBuffer:by.b offset:by.off atIndex:2];
    // each column's exact ranges: its k slots of x (one x: K floats) and of y
    const uint64_t xn = (uint64_t) (xss ? (uint64_t) xss * (k - 1) : 0) + a.K, yn = (uint64_t) yss * (k - 1) + a.M;
    for (int c = 0; c < nc; ++c) {
        hz_.read((__bridge const void *) x.b, bx.off + c * x.cs * 4, bx.off + c * x.cs * 4 + xn * 4);
        hz_.write((__bridge const void *) y.b, by.off + c * y.cs * 4, by.off + c * y.cs * 4 + yn * 4);
    }
    bytes(3, a);
    set(4, B(un_));
    if (up) [enc_ setBuffer:up->buf offset:up->off atIndex:5];
    if (profile) nbytes_ = (double) a.M * w.row_bytes * (up ? 2 : 1) * k * nc + 4.0 * nc * k * (a.K + a.M);
    std::string tag;
    if (count || profile || !skip.empty() || !dup.empty()) tag = kn + " " + std::to_string(a.K) + "x" + std::to_string(a.M);
    const uint32_t rows_tg = GEMV_NSG * GEMV_NR;
    dispatch(kn.c_str(), MTLSizeMake((a.M + rows_tg - 1) / rows_tg, (uint32_t) nc * k, 1),
             MTLSizeMake(32 * GEMV_NSG, 1, 1), tag);
    return true;
}

void Engine::union_build(int nc) {
    const Hparams &h = md_->hp;
    UnionArgs ua{(uint32_t) nc, (uint32_t) h.n_used, (uint32_t) eid_.cs, (uint32_t) h.n_exp};
    set(0, Bn(eid_, nc));
    setw(1, B(un_));
    bytes(2, ua);
    dispatch("moe_union", MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
}

void Engine::moe(int il, int nc) {
    const Hparams &h = md_->hp;
    const Layer &l = md_->layers[il];
    const uint32_t k = (uint32_t) h.n_used, ff = (uint32_t) h.ff_exp, E = (uint32_t) h.E;
    const int c0 = col_;
    const bool rg = fuse_router && rg_ok(l.router, l.sh_gate_inp);
    if (rg) gemv_rg_n(l.router, l.sh_gate_inp, x_, rl_, sgr_, nc);
    else gemv_n(l.router, x_, rl_, nc);
    TopkArgs ta{(uint32_t) h.n_exp, k, h.norm_topk ? 1u : 0u, 0};
    const bool t4 = wide_topk && h.n_exp <= 256;
    for (int c = 0; c < nc; ++c) {
        col_ = c0 + c;
        set(0, B(rl_));
        setw(1, B(eid_));
        setw(2, B(ewt_));
        bytes(3, ta);
        dispatch(t4 ? "moe_topk4" : "moe_topk", MTLSizeMake(1, 1, 1), MTLSizeMake(t4 ? 1024 : 256, 1, 1));
        if (eid_log) {
            set(0, B(eid_));
            setw(1, B(eidlog_, ((uint64_t) il * NCOL + col_) * k));
            bytes(2, k);
            dispatch("copy_u32", MTLSizeMake(1, 1, 1), MTLSizeMake(32, 1, 1), "eids");
        }
    }
    col_ = c0;
    const bool fgu = fuse_gu && gu_ok(l.gate_exps, l.up_exps) && gu_ok(l.gate_sh, l.up_sh) && l.gate_sh.ne[1] == ff;
    // MTP 段 5: the columns' experts as their union (an expert's rows read once for every column that chose it)
    const bool un = union_exps && fgu && nc >= union_min && nc_kernel(nc) && (uint32_t) nc * k <= MOE_UMAX && k < 15 &&
                    h.n_exp <= 256 && un_stem(l.gate_exps, &l.up_exps, wide_down, wide_gu) &&
                    un_stem(l.down_exps, nullptr, wide_down, wide_gu);
    if (un) {
        union_build(nc);
        if (union_stat && ustat_n < USTAT_MAX) {
            set(0, B(un_));
            setw(1, B(ustat_, ustat_n));
            bytes(2, 1u);
            dispatch("copy_u32", MTLSizeMake(1, 1, 1), MTLSizeMake(32, 1, 1), "ustat");
            ++ustat_n;
            ustat_nk += (uint64_t) nc * k;
        }
    }
    if (fgu) {
        // 3c: gate + up + SwiGLU, the routed experts and the shared one
        if (!un || !gemv_un(l.gate_exps, x_, 0, act_, ff, nc, &l.up_exps))
            for (int c = 0; c < nc; ++c) {
                col_ = c0 + c;
                gemv(l.gate_exps, B(x_), B(act_), (int) k, B(eid_), 0, ff, &l.up_exps);
            }
        col_ = c0;
        gemv_n(l.gate_sh, x_, act_, nc, 0, (uint64_t) k * ff, &l.up_sh);
    } else {
        for (int c = 0; c < nc; ++c) {
            col_ = c0 + c;
            gemv(l.gate_exps, B(x_), B(g_), (int) k, B(eid_), 0, ff);
            gemv(l.up_exps, B(x_), B(up_), (int) k, B(eid_), 0, ff);
        }
        col_ = c0;
        gemv_n(l.gate_sh, x_, g_, nc, 0, (uint64_t) k * ff);
        gemv_n(l.up_sh, x_, up_, nc, 0, (uint64_t) k * ff);
        const uint32_t na = (k + 1) * ff;
        for (int c = 0; c < nc; ++c) {
            col_ = c0 + c;
            set(0, B(g_));
            set(1, B(up_));
            setw(2, B(act_));
            bytes(3, na);
            dispatch("swiglu", MTLSizeMake((na + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
        }
        col_ = c0;
    }
    if (!un || !gemv_un(l.down_exps, act_, ff, d_, E, nc))
        for (int c = 0; c < nc; ++c) {
            col_ = c0 + c;
            gemv(l.down_exps, B(act_), B(d_), (int) k, B(eid_), ff, E);
        }
    col_ = c0;
    gemv_n(l.down_sh, act_, d_, nc, (uint64_t) k * ff, (uint64_t) k * E);
    if (!rg) gemv_n(l.sh_gate_inp, x_, sgr_, nc);
    // 3b: the residual write waits for the next hc_pre, except in front of the engram layer (ple_mix reads R)
    if (fuse_hc && !(il + 1 < h.L && md_->layers[il + 1].ple)) {
        pend_ = 2;
        return;
    }
    CombineArgs ca{E, (uint32_t) h.hc, k, 0};
    for (int c = 0; c < nc; ++c) {
        col_ = c0 + c;
        set(0, B(d_));
        set(1, B(ewt_));
        set(2, B(sgr_));
        setrw(3, B(R_));
        set(4, B(inj_));
        bytes(5, ca);
        dispatch("moe_combine", MTLSizeMake(E / 256, 1, 1), MTLSizeMake(256, 1, 1));
    }
    col_ = c0;
}

static const char *embed_kernel(const WRef &w) { return w.type == T_A8G64 ? "embed_a8g64" : "embed_iq4nl"; }

static PleGatherArgs ple_gather_args(const Model &md) {
    const Hparams &h = md.hp;
    PleGatherArgs ga{};
    ga.eos = (uint32_t) h.ple_eos;
    ga.hpn = (uint32_t) h.ple_hpn;
    ga.ngram = (uint32_t) h.ngram;
    ga.row_bytes = md.ple_table.row_bytes;
    for (size_t i = 0; i < 4 && i < h.ple_mult.size(); ++i) ga.mult[i] = (uint64_t) h.ple_mult[i];
    for (size_t i = 0; i < 16 && i < h.ple_size.size(); ++i) {
        ga.size[i] = (uint64_t) h.ple_size[i];
        ga.off[i] = (uint64_t) h.ple_off[i];
    }
    return ga;
}

static double now_ms_() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static abyss::host::PleHash ple_hash(const Model &md) {
    const PleGatherArgs ga = ple_gather_args(md);
    abyss::host::PleHash a;
    a.eos = ga.eos;
    a.hpn = ga.hpn;
    a.ngram = ga.ngram;
    for (int i = 0; i < 4; ++i) a.mult[i] = ga.mult[i];
    for (int i = 0; i < 16; ++i) { a.size[i] = ga.size[i]; a.off[i] = ga.off[i]; }
    return a;
}

void Engine::ple_write(int p, int n) {
    const double t = now_ms_();
    abyss::host::ple_stage(hist(), ple_hash(*md_), md_->ple_host_tab, md_->ple_table.row_bytes, p, n,
                           (uint8_t *) stage_.contents, ring_, pcache_.get(), ple_par, &pfile_);
    if (estage_) {   // ABYSS_EMBED=host: token_embd's rows of the same positions
        const uint64_t rb = md_->token_embd.row_bytes;
        const int32_t *hs = hist();
        for (int i = 0; i < n; ++i) {
            const int32_t id = hs[p + i];
            uint8_t *dst = (uint8_t *) estage_.contents + (uint64_t) ((uint32_t) (p + i) % ring_) * rb;
            if (id < 0 || id >= md_->hp.n_vocab) memset(dst, 0, rb);   // not a token (the GPU's checks report it)
            else memcpy(dst, md_->embd_host_tab + (uint64_t) id * rb, rb);
        }
    }
    ple_copy_ms += now_ms_() - t;
}

void Engine::ple_stage(int p, int n) {
    // a slot's last reader must be done before the host writes it; the buffer being encoded (ev_ + 1) never is
    uint64_t need = 0;
    for (int i = 0; i < n; ++i) need = std::max(need, stage_use_[(uint32_t) (p + i) % ring_]);
    if (need > ev_) {
        fprintf(stderr, "abyss-metal: ABYSS_PLE=host: %d positions in one command buffer exceed the staging ring (%u)\n",
                n, ring_);
        abort();
    }
    if (need > m_->event.signaledValue) {
        const double t = now_ms_();
        for (int k = 0; m_->event.signaledValue < need; ++k)
            if (k > 64) usleep(50);
        ple_wait_ms += now_ms_() - t;
    }
    for (int i = 0; i < n; ++i) stage_use_[(uint32_t) (p + i) % ring_] = ev_ + 1;
    if (!ple_late) ple_write(p, n);
}

// ple_gate's wait, just before the PLE layer: the encoder so far closed (its work fenced), the wait, a new encoder
// that waits for the fence.  With ABYSS_PROFILE enc_ is an empty encoder a dispatch (the fence already set by the
// dispatch before): it is closed and a new one made the same way.
void Engine::ple_split() {
    if (prof_slot_ >= 0) {
        [enc_ endEncoding];
        [cb_ encodeWaitForEvent:gev_ value:pwait_];
        enc_ = prof_encoder();
    } else {
        [enc_ updateFence:plfence_];
        [enc_ endEncoding];
        [cb_ encodeWaitForEvent:gev_ value:pwait_];
        enc_ = [cb_ computeCommandEncoderWithDispatchType:fuse_conc ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial];
        [enc_ waitForFence:plfence_];
    }
    hz_.reset();
    pwait_ = 0;
    resplit_ = true;
}

uint64_t Engine::ple_signal() {
    if (!sev_) sev_ = [m_->dev newSharedEvent];
    if (prof_slot_ >= 0) {
        [enc_ endEncoding];
        [cb_ encodeSignalEvent:sev_ value:++sv_];
        enc_ = prof_encoder();
    } else {
        [enc_ updateFence:plfence_];
        [enc_ endEncoding];
        [cb_ encodeSignalEvent:sev_ value:++sv_];
        enc_ = [cb_ computeCommandEncoderWithDispatchType:fuse_conc ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial];
        [enc_ waitForFence:plfence_];
    }
    hz_.reset();
    resplit_ = true;
    return sv_;
}

void Engine::ple(int il, int p, int nc) {
    const Hparams &h = md_->hp;
    const Layer &l = md_->layers[il];
    const int c0 = col_;
    PleGatherArgs ga = ple_gather_args(*md_);
    const uint32_t nh = (uint32_t) (h.ple_hpn * (h.ngram - 1));
    if (stage_ && !estage_) ple_stage(p, nc);   // ABYSS_EMBED=host: staged before the embed (encode)
    if (pwait_) ple_split();
    for (int c = 0; c < nc; ++c) {
        col_ = c0 + c;
        if (stage_) {
            const PleStagedArgs sa{(uint32_t) (p + c) % ring_, ring_, nh, 0, md_->ple_table.row_bytes};
            set(1, B(stage_));
            setw(2, B(emb_));
            bytes(3, sa);
            dispatch("ple_gather_staged", MTLSizeMake(nh, 1, 1), MTLSizeMake(128, 1, 1));
            continue;
        }
        ga.p = (uint32_t) (p + c);
        set(0, B(hist_));
        setw(2, B(emb_));
        bytes(3, ga);
        if (md_->mlx) {
            const Model &md = *md_;
            for (int i = 0; i < 4; ++i)
                [enc_ setBuffer:md.ple_tabs[std::min<size_t>(i, md.ple_tabs.size() - 1)] offset:0 atIndex:(i ? 3 + i : 1)];
            [enc_ setBuffer:md.ple_shards offset:0 atIndex:7];
            const PleMlxArgs pm{md.ple_shard_rows, md.ple_nshard, md.ple_wscale, 0};
            bytes(8, pm);
            dispatch("ple_gather_mlx", MTLSizeMake(nh, 1, 1), MTLSizeMake(128, 1, 1));
        } else {
            [enc_ setBuffer:md_->ple_table.buf offset:md_->ple_table.off atIndex:1];
            dispatch("ple_gather", MTLSizeMake(nh, 1, 1), MTLSizeMake(128, 1, 1));
        }
    }
    col_ = c0;
    gemv_n(l.ple_key, emb_, pk_, nc);
    gemv_n(l.ple_value, emb_, pv_, nc);
    ple_mix_cols(il, p, nc);
}

void Engine::ple_mix_cols(int il, int p, int nc) {
    const Hparams &h = md_->hp;
    const Layer &l = md_->layers[il];
    const int c0 = col_;
    for (int c = 0; c < nc; ++c) {   // the ring: column c's row is read by the later columns
        col_ = c0 + c;
        PleMixArgs ma{(uint32_t) (p + c), (uint32_t) h.E, (uint32_t) h.hc, 16, (uint32_t) h.ple_k, (uint32_t) h.ngram,
                      (float) h.eps, 0};
        setrw(0, B(R_));
        set(1, B(pk_));
        set(2, B(pv_));
        [enc_ setBuffer:l.ple_nk.buf offset:l.ple_nk.off atIndex:3];
        [enc_ setBuffer:l.ple_nq.buf offset:l.ple_nq.off atIndex:4];
        [enc_ setBuffer:l.ple_nc.buf offset:l.ple_nc.off atIndex:5];
        [enc_ setBuffer:l.ple_conv.buf offset:l.ple_conv.off atIndex:6];
        setrw(7, B(ple_ring_));
        bytes(8, ma);
        dispatch("ple_mix", MTLSizeMake(h.hc, 1, 1), MTLSizeMake(1024, 1, 1));
    }
    col_ = c0;
}

void Engine::encode(id<MTLComputeCommandEncoder> enc, int p, bool head_, bool write_hist, int slot, int save_r_slot,
                    int nc) {
    const NccRelease ncc_rel{this};   // the NC check's buffers, if this encode made any
    // ABYSS_PROFILE: enc_ is the encoder of the moment (one a dispatch), not enc; after ple_split / ple_signal too
    // (enc, begin's, is closed then)
    if (prof_slot_ < 0 && !resplit_) enc_ = enc;
    disp_count.clear();
    hz_.count_from_here();
    col_ = 0;
    const Hparams &h = md_->hp;
    const uint32_t hcE = (uint32_t) (h.hc * h.E);
    if (estage_) ple_stage(p, nc);   // ABYSS_EMBED=host: the rows (engram and token_embd) before the embed
    for (int c = 0; c < nc; ++c) {
        col_ = c;
        EmbedArgs ea{(uint32_t) (p + c), (uint32_t) h.E, (uint32_t) h.hc, 0, md_->token_embd.row_bytes};
        if (estage_) {
            ea.p = (uint32_t) (p + c) % ring_;
            [enc_ setBuffer:estage_ offset:0 atIndex:0];
            set(1, B(eidx_));
        } else {
            [enc_ setBuffer:md_->token_embd.buf offset:md_->token_embd.off atIndex:0];
            set(1, B(hist_));
        }
        setw(2, B(R_));
        bytes(3, ea);
        dispatch(embed_kernel(md_->token_embd), MTLSizeMake(h.E / 256, 1, 1), MTLSizeMake(256, 1, 1));
    }
    col_ = 0;
    pend_ = 0;
    HcArgs ha{(uint32_t) h.E, (uint32_t) h.hc, (uint32_t) h.hc_lr, 1};
    const int nl = layers_run > 0 ? std::min(layers_run, h.L) : h.L;
    for (int il = 0; il < nl; ++il) {
        const Layer &l = md_->layers[il];
        if (l.ple) ple(il, p, nc);
        mix(l.hc_attn_norm, l.hc_attn_di, l.hc_attn_up, true, nc);
        if (l.gdn) gdn(il, p, nc);
        else attn(il, p, nc);
        if (fuse_hc) {
            pend_ = 1;
            mix(l.hc_ffn_norm, l.hc_ffn_di, l.hc_ffn_up, true, nc);
            moe(il, nc);
            continue;
        }
        for (int c = 0; c < nc; ++c) {
            col_ = c;
            setrw(0, B(R_));
            set(1, B(y_));
            set(2, B(inj_));
            bytes(3, ha);
            dispatch("resid_add", MTLSizeMake((hcE + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
        }
        col_ = 0;
        mix(l.hc_ffn_norm, l.hc_ffn_di, l.hc_ffn_up, true, nc);
        moe(il, nc);
    }
    if (!head_) {
        if (save_r_slot < 0) return;
        for (int c = 0; c < nc; ++c) {
            col_ = c;
            // the pending residual write, as the head's hc_pre would do it (xn_ written and not used)
            if (fuse_hc && pend_) hc_pre_col(md_->out_hc_norm, pend_);
            save_r(save_r_slot + c);
        }
        col_ = 0;
        pend_ = 0;
        return;
    }
    mix(md_->out_hc_norm, md_->out_hc_down, md_->out_hc_up, false, nc);
    if (save_r_slot >= 0) {   // R after the head's hc_pre: the pending write applied
        for (int c = 0; c < nc; ++c) {
            col_ = c;
            save_r(save_r_slot + c);
        }
        col_ = 0;
    }
    head(p, write_hist, slot, nc);
}

// v0.1.2: the snapshot's pieces in order - each GDN layer's ssm state, then its conv state, then the PLE ring; with
// MTP, the trunk's R at L - 1 (hc E floats) last
uint64_t Engine::snap_bytes() const {
    uint64_t n = ple_ring_.length + (Rsave_ ? (uint64_t) md_->hp.hc * md_->hp.E * 4 : 0);
    for (size_t il = 0; il < ssm_st_[0].size(); ++il)
        if (ssm_st_[0][il]) n += ssm_st_[0][il].length + conv_st_[0][il].length;
    return n;
}

id<MTLBuffer> Engine::snap_alloc() { return m_->alloc(snap_bytes(), "prefix_snapshot"); }

id<MTLCommandBuffer> Engine::snap_copy(id<MTLBuffer> snap, int L, bool save, int rslot, int rcol) {
    id<MTLCommandBuffer> cb = [m_->queue commandBufferWithUnretainedReferences];
    [cb encodeWaitForEvent:m_->ievent && iev_wait ? (id<MTLEvent>) m_->ievent : m_->event value:ev_];
    if (gwait_) [cb encodeWaitForEvent:gev_ value:gwait_];
    gwait_ = 0;
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    const int par = (L - 1) & 1;   // the side position L - 1 wrote; the read from L reads it (gdn_ub's prev)
    uint64_t off = 0;
    auto one = [&](id<MTLBuffer> b) {
        if (save) [bl copyFromBuffer:b sourceOffset:0 toBuffer:snap destinationOffset:off size:b.length];
        else [bl copyFromBuffer:snap sourceOffset:off toBuffer:b destinationOffset:0 size:b.length];
        off += b.length;
    };
    for (size_t il = 0; il < ssm_st_[0].size(); ++il)
        if (ssm_st_[0][il]) {
            one(ssm_st_[par][il]);
            one(conv_st_[par][il]);
        }
    one(ple_ring_);
    if (Rsave_) {
        const uint64_t rb = (uint64_t) md_->hp.hc * md_->hp.E * 4;
        if (!save) [bl copyFromBuffer:snap sourceOffset:off toBuffer:Rsave_ destinationOffset:(uint64_t) SNAP_RSLOT * rb size:rb];
        else if (rcol >= 0) [bl copyFromBuffer:R_.b sourceOffset:(uint64_t) rcol * R_.cs * 4 toBuffer:snap destinationOffset:off size:rb];
        else if (rslot >= 0) [bl copyFromBuffer:Rsave_ sourceOffset:(uint64_t) rslot * rb toBuffer:snap destinationOffset:off size:rb];
    }
    [bl endEncoding];
    if (m_->ievent) [cb encodeSignalEvent:m_->ievent value:ev_ + 1];
    [cb encodeSignalEvent:m_->event value:++ev_];
    [cb commit];
    return cb;
}

std::string Engine::snap_diff(id<MTLBuffer> a, id<MTLBuffer> b, int L) const {
    struct K { uint64_t n = 0, diff = 0; double mx = 0; } k[3];   // ssm, conv, ple
    const float *x = (const float *) a.contents, *y = (const float *) b.contents;
    uint64_t off = 0;   // in floats, snap_copy's order
    // the ring's slot L % 16 holds position L - 16's row, which no later position reads (ple_mix writes its own
    // row before reading back at most 15): left out, since MTP's rejected draft column may have written it
    const uint64_t row = ple_ring_.length / 4 / 16, dead_lo = (uint64_t) (L % 16) * row;
    auto one = [&](K &c, uint64_t bytes, bool ring = false) {
        for (uint64_t i = off; i < off + bytes / 4; ++i) {
            if (ring && i - off >= dead_lo && i - off < dead_lo + row) continue;
            ++c.n;
            if (memcmp(&x[i], &y[i], 4) != 0) {
                ++c.diff;
                c.mx = std::max(c.mx, (double) std::fabs(x[i] - y[i]));
            }
        }
        off += bytes / 4;
    };
    for (size_t il = 0; il < ssm_st_[0].size(); ++il)
        if (ssm_st_[0][il]) {
            one(k[0], ssm_st_[0][il].length);
            one(k[1], conv_st_[0][il].length);
        }
    one(k[2], ple_ring_.length, true);
    char buf[256];
    snprintf(buf, sizeof buf, "ssm %llu/%llu differ (max %.3g), conv %llu/%llu (max %.3g), ple %llu/%llu (max %.3g)",
             (unsigned long long) k[0].diff, (unsigned long long) k[0].n, k[0].mx, (unsigned long long) k[1].diff,
             (unsigned long long) k[1].n, k[1].mx, (unsigned long long) k[2].diff, (unsigned long long) k[2].n, k[2].mx);
    return buf;
}

std::string Engine::state_md5() const {
    auto one = [](const std::vector<id<MTLBuffer>> &v) {
        CC_MD5_CTX cx;
        CC_MD5_Init(&cx);
        for (id<MTLBuffer> b : v)
            if (b) CC_MD5_Update(&cx, b.contents, (CC_LONG) b.length);
        unsigned char d[CC_MD5_DIGEST_LENGTH];
        CC_MD5_Final(d, &cx);
        char hex[9];
        for (int i = 0; i < 4; ++i) snprintf(hex + 2 * i, 3, "%02x", d[i]);
        return std::string(hex);
    };
    std::vector<id<MTLBuffer>> ssm(ssm_st_[0]), conv(conv_st_[0]);
    ssm.insert(ssm.end(), ssm_st_[1].begin(), ssm_st_[1].end());
    conv.insert(conv.end(), conv_st_[1].begin(), conv_st_[1].end());
    return "k " + one(kc_) + " v " + one(vc_) + " ik " + one(ikc_) + " pooled " + one(pooled_) + " ssm " + one(ssm) +
           " conv " + one(conv) + " ple " + one({ple_ring_});
}

void Engine::save_r(int slot) {
    const Hparams &h = md_->hp;
    const uint32_t hcE = (uint32_t) (h.hc * h.E);
    set(0, B(R_));
    setw(1, B(Rsave_, (uint64_t) slot * hcE));
    bytes(2, hcE);
    dispatch("copy_f32", MTLSizeMake((hcE + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
}

void Engine::head(int p, bool write_hist, int slot, int nc) {
    const Hparams &h = md_->hp;
    const int c0 = col_;
    gemv_n(md_->output, x_, logits_, nc);
    for (int c = 0; c < nc; ++c) {
        col_ = c0 + c;
        ArgmaxArgs aa{(uint32_t) h.n_vocab, chunk_, nparts_, (uint32_t) (p + c), write_hist ? 1u : 0u, 0, 0, 0};
        set(0, B(logits_));
        setw(1, B(apv_));
        setw(2, B(api_));
        bytes(3, aa);
        dispatch("argmax_part", MTLSizeMake(nparts_, 1, 1), MTLSizeMake(1024, 1, 1));
    }
    for (int c = 0; c < nc; ++c) {
        col_ = c0 + c;
        ArgmaxArgs aa{(uint32_t) h.n_vocab, chunk_, nparts_, (uint32_t) (p + c), write_hist ? 1u : 0u, 0, 0, 0};
        set(0, B(apv_));
        set(1, B(api_));
        setrw(2, B(hist_));
        setw(3, B(out_, slot + c));
        bytes(4, aa);
        dispatch("argmax_final", MTLSizeMake(1, 1, 1), MTLSizeMake(32, 1, 1));
    }
    col_ = c0;
}

// MTP: the CUDA build's q4x_mtp_forward_gguf (src/core/q4x_drafter.cu) for one row, on this engine's kernels.
// R = eh_proj [enorm(e) | hnorm(h)_c] a stream c (e: the embedding of hist[p + 1], h: the trunk's R at p as one
// row of hc E), then blk.L as an attention layer with dense attention (no indexer selection; its own K / V cache,
// RoPE at p), its MoE, the nextn hc_head mixer (no inject) and the trunk's output head.
void Engine::encode_mtp(id<MTLComputeCommandEncoder> enc, int p, int rslot, int slot, bool rows_only, bool write_hist,
                        int rcol) {
    const NccRelease ncc_rel{this};
    // ABYSS_PROFILE: enc_ is the encoder of the moment (one a dispatch), not enc; after ple_split / ple_signal too
    // (enc, begin's, is closed then)
    if (prof_slot_ < 0 && !resplit_) enc_ = enc;
    col_ = 0;
    const Hparams &h = md_->hp;
    const int L = h.L;
    const Layer &l = md_->layers[L];
    const uint32_t E = (uint32_t) h.E, hcE = (uint32_t) (h.hc * h.E);
    EmbedArgs ea{(uint32_t) p + 1, E, 1, 0, md_->token_embd.row_bytes};
    [enc_ setBuffer:md_->token_embd.buf offset:md_->token_embd.off atIndex:0];
    set(1, B(hist_));
    setw(2, B(mtp_e_));
    bytes(3, ea);
    dispatch(embed_kernel(md_->token_embd), MTLSizeMake(E / 256, 1, 1), MTLSizeMake(256, 1, 1), "mtp_embed");
    RmsArgs re{E, E, (float) h.eps, 0};
    set(0, B(mtp_e_));
    [enc_ setBuffer:md_->mtp_enorm.buf offset:md_->mtp_enorm.off atIndex:1];
    setw(2, B(mtp_en_));
    bytes(3, re);
    dispatch("rms_rows", MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1), "mtp_enorm");
    RmsArgs rh{hcE, hcE, (float) h.eps, 0};
    if (rcol >= 0) set(0, Buf{R_.b, (uint64_t) rcol * R_.cs * 4, (uint64_t) rcol * R_.cs * 4 + (uint64_t) hcE * 4});
    else set(0, B(Rsave_, (uint64_t) rslot * hcE));
    [enc_ setBuffer:md_->mtp_hnorm.buf offset:md_->mtp_hnorm.off atIndex:1];
    setw(2, B(mtp_hn_));
    bytes(3, rh);
    dispatch("rms_rows", MTLSizeMake(1, 1, 1), MTLSizeMake(1024, 1, 1), "mtp_hnorm");
    HcArgs ha{E, (uint32_t) h.hc, (uint32_t) h.hc_lr, 0};
    set(0, B(mtp_en_));
    set(1, B(mtp_hn_));
    setw(2, B(mtp_cat_));
    bytes(3, ha);
    dispatch("mtp_cat", MTLSizeMake((2 * hcE + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
    gemv(md_->mtp_eh, B(mtp_cat_), B(R_), h.hc, {}, 2 * E, E);
    pend_ = 0;
    mix(l.hc_attn_norm, l.hc_attn_di, l.hc_attn_up, true);
    attn(L, p, 1, true, rows_only);
    if (rows_only) return;
    if (fuse_hc) {
        pend_ = 1;
    } else {
        HcArgs ra{E, (uint32_t) h.hc, (uint32_t) h.hc_lr, 1};
        setrw(0, B(R_));
        set(1, B(y_));
        set(2, B(inj_));
        bytes(3, ra);
        dispatch("resid_add", MTLSizeMake((hcE + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
    }
    mix(l.hc_ffn_norm, l.hc_ffn_di, l.hc_ffn_up, true);
    moe(L);
    mix(md_->mtp_hc_norm, md_->mtp_hc_down, md_->mtp_hc_up, false);
    head(p + 1, write_hist, slot);
    if (mtp_keep_logits) {
        const uint32_t nv = (uint32_t) h.n_vocab;
        set(0, B(logits_));
        setw(1, B(mtp_logits_));
        bytes(2, nv);
        dispatch("copy_f32", MTLSizeMake((nv + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1), "mtp_logits");
    }
}


// ================================================================================================================
// G1: prefill as GEMM (docs/metal/PREFILL_GEMM.ja.md).  encode_ub encodes positions [p, p + T) (T <= ub) without the
// head: the dense weights as GEMMs over the T columns (mm.metal, llama.cpp の kernel_mul_mm を参考), the small steps
// as T-column kernels (ops.metal's _t kernels, the one-token kernels' expressions), GDN as gdn_seq (the T tokens in
// order in one dispatch).  For now the experts are a GEMV a column (G2: mm_id), and so are the attention's reads
// (the indexer's selection, split / merge; G3) and the engram's ring (ple_mix).

// the tile types: 0 half W and X (mm_<t>), 1 float X (mm_<t>_xf), 2 float W and X (mm_<t>_xf32)
static const char *mm_kernel(uint32_t type, int tile) {
    const char *n = nullptr;
    switch (type) {
    case T_F32: n = "f32"; break;
    case T_F16: n = "f16"; break;
    case T_BF16: n = "bf16"; break;
    case T_Q8_0: n = "q8_0"; break;
    case T_Q4_K: n = "q4_k"; break;
    case T_Q5_K: n = "q5_k"; break;
    case T_Q6_K: n = "q6_k"; break;
    case T_A4G64: n = "a4g64"; break;
    case T_A6G64: n = "a6g64"; break;
    case T_A8G64: n = "a8g64"; break;
    case T_A8G128: n = "a8g128"; break;
    case T_A4G32: n = "a4g32"; break;
    case T_IQ2_XXS: n = "iq2_xxs"; break;
    case T_IQ2_XS: n = "iq2_xs"; break;
    case T_IQ2_S: n = "iq2_s"; break;
    case T_IQ3_XXS: n = "iq3_xxs"; break;
    case T_IQ3_S: n = "iq3_s"; break;
    default: return nullptr;
    }
    static std::map<std::string, std::string> names;
    static const char *const sfx[3] = {"", "_xf", "_xf32"};
    std::string &r = names[std::string(n) + sfx[tile]];
    if (r.empty()) r = std::string("mm_") + n + sfx[tile];
    return r.c_str();
}

void Engine::tok(int p, int T, std::initializer_list<uint64_t> s, uint32_t n) {
    TokArgs t{};
    t.p0 = (uint32_t) p;
    t.T = (uint32_t) T;
    t.n = n;
    int i = 0;
    for (uint64_t v : s) t.s[i++] = (uint32_t) v;
    bytes(20, t);
}

void Engine::mm(const WRef &w, const Scr &x, const Scr &y, int T, uint64_t xo, uint64_t yo, bool xf32) {
    const char *kn = mm_kernel(w.type, xf32 ? 2 : mm_tile_);
    if (!kn || w.ne[2] != 1 || w.ne[0] % 32 != 0) {
        const int c0 = col_;
        for (int c = 0; c < T; ++c) {
            col_ = c0 + c;
            gemv(w, B(x, xo), B(y, yo));
        }
        col_ = c0;
        return;
    }
    MmArgs a{};
    a.K = (uint32_t) w.ne[0];
    a.M = (uint32_t) w.ne[1];
    a.T = (uint32_t) T;
    a.x_stride = (uint32_t) x.cs;
    a.y_stride = (uint32_t) y.cs;
    a.row_bytes = w.row_bytes;
    [enc_ setBuffer:w.buf offset:w.off atIndex:0];
    // one range over the T columns (the columns' exact ranges would cost the hazard check T times more)
    const Buf bx = Bn(x, T, xo), by = Bn(y, T, yo);
    [enc_ setBuffer:bx.b offset:bx.off atIndex:1];
    [enc_ setBuffer:by.b offset:by.off atIndex:2];
    hz_.read((__bridge const void *) x.b, bx.off, bx.off + ((uint64_t) (T - 1) * x.cs + a.K) * 4);
    hz_.write((__bridge const void *) y.b, by.off, by.off + ((uint64_t) (T - 1) * y.cs + a.M) * 4);
    bytes(3, a);
    std::string tag;
    if (count || !skip.empty() || !dup.empty()) tag = std::string(kn) + " " + std::to_string(a.K) + "x" + std::to_string(a.M);
    dispatch(kn, MTLSizeMake((a.M + 63) / 64, (T + 31) / 32, 1), MTLSizeMake(128, 1, 1), tag);
}

uint32_t Engine::map_wmax(int T) const {
    const Hparams &h = md_->hp;
    // the tiles of 32 rows: sum over the experts of ceil(rows / 32) <= T * k / 32 + (the experts with a row), and at
    // most T * k experts have one (3 tokens: 24, not 256 - the grid's threadgroups past the map's tiles only return)
    const uint64_t rows = (uint64_t) T * h.n_used;
    return (uint32_t) ((rows + 31) / 32 + std::min<uint64_t>(h.n_exp, rows));
}

void Engine::mm_id(const WRef &w, const Scr &x, uint32_t x_ss, const Scr &y, uint32_t y_ss, int T) {
    const Hparams &h = md_->hp;
    static std::map<uint32_t, std::string> names;
    std::string &kn = names[w.type];
    if (kn.empty()) kn = std::string("mm_id_") + (mm_kernel(w.type, 0) + 3);
    static const char *const sfx[3] = {"", "_xf", "_xf32"};
    const std::string kx = kn + sfx[mm_tile_];
    MmIdArgs a{};
    a.K = (uint32_t) w.ne[0];
    a.M = (uint32_t) w.ne[1];
    a.k = (uint32_t) h.n_used;
    a.wmax = map_wmax(T);
    a.x_ts = (uint32_t) x.cs;
    a.x_ss = x_ss;
    a.y_ts = (uint32_t) y.cs;
    a.y_ss = y_ss;
    a.row_bytes = w.row_bytes;
    a.w_bstride = w.nbytes / (uint64_t) w.ne[2];
    [enc_ setBuffer:w.buf offset:w.off atIndex:0];
    const Buf bx = Bn(x, T), by = Bn(y, T);
    [enc_ setBuffer:bx.b offset:bx.off atIndex:1];
    [enc_ setBuffer:by.b offset:by.off atIndex:2];
    // slots 0..k-1 of the T columns (the shared expert's slot k is apart)
    hz_.read((__bridge const void *) x.b, bx.off, bx.off + ((uint64_t) (T - 1) * x.cs + (uint64_t) x_ss * (a.k - 1) + a.K) * 4);
    hz_.write((__bridge const void *) y.b, by.off, by.off + ((uint64_t) (T - 1) * y.cs + (uint64_t) y_ss * a.k) * 4);
    bytes(3, a);
    set(4, B(map_));
    std::string tag;
    if (count || !skip.empty() || !dup.empty()) tag = kn + " " + std::to_string(a.K) + "x" + std::to_string(a.M);
    dispatch(kx.c_str(), MTLSizeMake((a.M + 63) / 64, a.wmax, 1), MTLSizeMake(128, 1, 1), tag);
}

// the hc mixer (mix()'s maths): hc_pre2_t (the pending residual write, the norms), t = down . xn, hc_lo_t,
// u = up . lo, hc_combine_t
void Engine::mix_ub(const WRef &norm, const WRef &down, const WRef &up, int T) {
    const Hparams &h = md_->hp;
    const int pend = pend_;
    HcPreArgs pa{(uint32_t) h.E, (uint32_t) h.hc, (uint32_t) pend, (uint32_t) h.n_used, (float) h.eps, 0, 0, 0};
    setrw(0, Bn(R_, T));
    [enc_ setBuffer:norm.buf offset:norm.off atIndex:1];
    setw(2, Bn(xn_, T));
    set(3, pend == 1 ? Bn(y_, T) : pend == 2 ? Bn(d_, T) : B(dummy_));
    set(4, pend ? Bn(inj_, T) : B(dummy_));
    set(5, pend == 2 ? Bn(ewt_, T) : B(dummy_));
    set(6, pend == 2 ? Bn(sgr_, T) : B(dummy_));
    bytes(7, pa);
    tok(0, T, {R_.cs, xn_.cs, pend == 1 ? y_.cs : d_.cs, inj_.cs, ewt_.cs, sgr_.cs});
    dispatch("hc_pre2_t", MTLSizeMake(h.hc, T, 1), MTLSizeMake(1024, 1, 1));
    pend_ = 0;
    mm(down, xn_, t_, T);
    HcArgs ha{(uint32_t) h.E, (uint32_t) h.hc, (uint32_t) h.hc_lr, 1u};
    set(0, Bn(t_, T));
    setw(1, Bn(lo_, T));
    setw(2, Bn(inj_, T));
    bytes(3, ha);
    tok(0, T, {t_.cs, lo_.cs, inj_.cs});
    dispatch("hc_lo_t", MTLSizeMake((h.hc_lr + 255) / 256, T, 1), MTLSizeMake(256, 1, 1));
    mm(up, lo_, u_, T);
    set(0, Bn(u_, T));
    set(1, Bn(xn_, T));
    setw(2, Bn(x_, T));
    bytes(3, ha);
    tok(0, T, {u_.cs, xn_.cs, x_.cs});
    dispatch("hc_combine_t", MTLSizeMake(h.E / 256, T, 1), MTLSizeMake(256, 1, 1));
}

void Engine::gdn_ub(int il, int p, int T) {
    const Hparams &h = md_->hp;
    const Layer &l = md_->layers[il];
    if (!(h.C == (2 * h.HK + h.HV) * h.S && h.HV >= h.HK && h.S == 128)) {   // gdn_seq's shape only
        gdn(il, p, T);
        return;
    }
    mm(l.qkvz, x_, qkvz_, T);
    mm(l.ba, x_, ba_, T);
    const int prev = (p - 1) & 1, cur = (p + T - 1) & 1;
    GdnArgs ga{(uint32_t) h.C, (uint32_t) h.HK, (uint32_t) h.HV, (uint32_t) h.S, p == 0 ? 1u : 0u, (float) h.eps, 0, 0};
    [enc_ setBuffer:l.conv1d.buf offset:l.conv1d.off atIndex:0];
    set(1, Bn(qkvz_, T));
    set(2, Bn(ba_, T));
    [enc_ setBuffer:l.ssm_a.buf offset:l.ssm_a.off atIndex:3];
    [enc_ setBuffer:l.dt_bias.buf offset:l.dt_bias.off atIndex:4];
    [enc_ setBuffer:l.ssm_norm.buf offset:l.ssm_norm.off atIndex:5];
    set(6, B(ssm_st_[prev][il]));
    setw(7, B(ssm_st_[cur][il]));
    setw(8, Bn(gy_, T));
    bytes(9, ga);
    set(10, B(conv_st_[prev][il]));
    tok(p, T, {qkvz_.cs, ba_.cs, gy_.cs});
    dispatch("gdn_seq", MTLSizeMake(h.HV, 1, 1), MTLSizeMake(h.S / 4 * 32, 1, 1));
    set(1, Bn(qkvz_, T));
    set(10, B(conv_st_[prev][il]));
    setw(11, B(conv_st_[cur][il]));
    bytes(9, ga);
    tok(p, T, {qkvz_.cs});
    dispatch("gdn_conv_save", MTLSizeMake((h.C + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
    mm(l.ssm_out, gy_, y_, T);
}

void Engine::attn_ub(int il, int p, int T) {
    const Hparams &h = md_->hp;
    const Layer &l = md_->layers[il];
    mm(l.wq, x_, qg_, T);
    mm(l.wk, x_, kraw_, T);
    mm(l.wv, x_, vraw_, T);
    mm(l.iq_proj, x_, iqraw_, T);
    mm(l.ik_proj, x_, ikraw_, T);
    AttnPrepArgs pa{(uint32_t) p, (uint32_t) h.H, (uint32_t) h.KV, (uint32_t) h.D, (uint32_t) h.IH, (uint32_t) h.ID,
                    (uint32_t) h.n_rot, (uint32_t) h.G, (float) h.eps, 0, 0, 0};
    set(0, Bn(qg_, T));
    set(1, Bn(kraw_, T));
    set(2, Bn(vraw_, T));
    [enc_ setBuffer:l.q_norm.buf offset:l.q_norm.off atIndex:3];
    [enc_ setBuffer:l.k_norm.buf offset:l.k_norm.off atIndex:4];
    set(5, B(rope_));
    setw(6, Bn(qr_, T));
    setrw(7, B(kc_[il]));
    setrw(8, B(vc_[il]));
    set(9, Bn(iqraw_, T));
    set(10, Bn(ikraw_, T));
    [enc_ setBuffer:l.iq_norm.buf offset:l.iq_norm.off atIndex:11];
    [enc_ setBuffer:l.ik_norm.buf offset:l.ik_norm.off atIndex:12];
    setw(13, Bn(iqr_, T));
    setrw(14, B(ikc_[il]));
    set(15, B(pooled_[il]));
    bytes(16, pa);
    tok(p, T, {qg_.cs, kraw_.cs, vraw_.cs, qr_.cs, iqraw_.cs, ikraw_.cs, iqr_.cs});
    dispatch("attn_prep_t", MTLSizeMake(h.H + h.KV + h.IH + 1, T, 1), MTLSizeMake(h.D, 1, 1));
    // the blocks that close in [p, p + T): their pooled rows, after every ikc row of the ubatch is written
    const int b_lo = p / h.G, b_hi = (p + T) / h.G;
    if (b_hi > b_lo) {
        set(5, B(rope_));
        [enc_ setBuffer:l.ik_norm.buf offset:l.ik_norm.off atIndex:12];
        set(14, B(ikc_[il]));
        setrw(15, B(pooled_[il]));
        bytes(16, pa);
        tok(p, T, {});
        dispatch("pool_ub", MTLSizeMake(b_hi - b_lo, 1, 1), MTLSizeMake(h.D, 1, 1));
    }
    // the reads in pieces of QCH columns: attn_read goes over its columns a stage at a time, and the per-query
    // scratch (sc_, sel_, list_, part_*) holds QCH columns
    qch_ = QCH;
    for (int c = 0; c < T; c += QCH) {
        col_ = c;
        attn_read(il, p + c, std::min(QCH, T - c), false);
    }
    col_ = 0;
    qch_ = 0;
    mm(l.wo, og_, y_, T);
}

void Engine::moe_ub(int il, int T) {
    const Hparams &h = md_->hp;
    const Layer &l = md_->layers[il];
    const uint32_t k = (uint32_t) h.n_used, ff = (uint32_t) h.ff_exp, E = (uint32_t) h.E;
    const int c0 = col_;
    mm(l.router, x_, rl_, T, 0, 0, true);
    mm(l.sh_gate_inp, x_, sgr_, T, 0, 0, true);
    TopkArgs ta{(uint32_t) h.n_exp, k, h.norm_topk ? 1u : 0u, 0};
    set(0, Bn(rl_, T));
    setw(1, Bn(eid_, T));
    setw(2, Bn(ewt_, T));
    bytes(3, ta);
    if (h.n_exp <= 256) {
        tok(0, T, {rl_.cs, eid_.cs, ewt_.cs});
        dispatch("moe_topk4_t", MTLSizeMake(1, T, 1), MTLSizeMake(1024, 1, 1));
    } else {
        for (int c = 0; c < T; ++c) {
            col_ = c0 + c;
            set(0, B(rl_));
            setw(1, B(eid_));
            setw(2, B(ewt_));
            bytes(3, ta);
            dispatch("moe_topk", MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
        }
        col_ = c0;
    }
    // G2: the routed experts as GEMMs: moe_map sorts the (token, slot) rows per expert, gate and up into g_ / up_
    // (slots 0..k-1), swiglu_t over every slot with the shared expert's, down into d_
    // (mm_id_<type> exists for q8_0 / q4_k / q5_k / q6_k, the MLX affine types and the IQ types of steps 4 and 5; others:
    // the per-column gemv below)
    auto idk = [](uint32_t t) {
        return t == T_Q8_0 || t == T_Q4_K || t == T_Q5_K || t == T_Q6_K || t == T_A4G64 || t == T_A6G64 || t == T_A8G64 ||
               t == T_A8G128 || t == T_A4G32 || t == T_IQ2_XXS || t == T_IQ2_XS || t == T_IQ2_S || t == T_IQ3_XXS ||
               t == T_IQ3_S;
    };
    const bool gid = mmid_ && idk(l.gate_exps.type) && l.gate_exps.type == l.up_exps.type && idk(l.down_exps.type) &&
                     l.gate_exps.ne[0] % 32 == 0 && l.down_exps.ne[0] % 32 == 0;
    if (gid) {
        MoeMapArgs ma{(uint32_t) T, k, (uint32_t) h.n_exp, (uint32_t) eid_.cs, map_wmax(T), {0, 0, 0}};
        set(0, Bn(eid_, T));
        setw(1, B(map_));
        bytes(2, ma);
        dispatch("moe_map", MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
        mm_id(l.gate_exps, x_, 0, g_, ff, T);
        mm_id(l.up_exps, x_, 0, up_, ff, T);
    }
    const bool fgu = !gid && fuse_gu && gu_ok(l.gate_exps, l.up_exps);
    for (int c = 0; c < T && !gid; ++c) {
        col_ = c0 + c;
        if (fgu) {
            gemv(l.gate_exps, B(x_), B(act_), (int) k, B(eid_), 0, ff, &l.up_exps);
        } else {
            gemv(l.gate_exps, B(x_), B(g_), (int) k, B(eid_), 0, ff);
            gemv(l.up_exps, B(x_), B(up_), (int) k, B(eid_), 0, ff);
        }
    }
    col_ = c0;
    // the shared expert: gate and up as GEMMs, then swiglu_t (of the routed part too when it was not fused)
    mm(l.gate_sh, x_, g_, T, 0, (uint64_t) k * ff);
    mm(l.up_sh, x_, up_, T, 0, (uint64_t) k * ff);
    const uint64_t so = fgu ? (uint64_t) k * ff : 0;
    const uint32_t na = fgu ? ff : (k + 1) * ff;
    set(0, Bn(g_, T, so));
    set(1, Bn(up_, T, so));
    setw(2, Bn(act_, T, so));
    tok(0, T, {g_.cs, up_.cs, act_.cs}, na);
    dispatch("swiglu_t", MTLSizeMake((na + 255) / 256, T, 1), MTLSizeMake(256, 1, 1));
    if (gid) mm_id(l.down_exps, act_, ff, d_, E, T);
    for (int c = 0; c < T && !gid; ++c) {
        col_ = c0 + c;
        gemv(l.down_exps, B(act_), B(d_), (int) k, B(eid_), ff, E);
    }
    col_ = c0;
    mm(l.down_sh, act_, d_, T, (uint64_t) k * ff, (uint64_t) k * E);
    if (!(il + 1 < h.L && md_->layers[il + 1].ple)) {
        pend_ = 2;
        return;
    }
    CombineArgs ca{E, (uint32_t) h.hc, k, 0};
    set(0, Bn(d_, T));
    set(1, Bn(ewt_, T));
    set(2, Bn(sgr_, T));
    setrw(3, Bn(R_, T));
    set(4, Bn(inj_, T));
    bytes(5, ca);
    tok(0, T, {d_.cs, ewt_.cs, sgr_.cs, R_.cs, inj_.cs});
    dispatch("moe_combine_t", MTLSizeMake(E / 256, T, 1), MTLSizeMake(256, 1, 1));
}

void Engine::ple_ub(int il, int p, int T) {
    const Hparams &h = md_->hp;
    const Layer &l = md_->layers[il];
    PleGatherArgs ga = ple_gather_args(*md_);
    const uint32_t nh = (uint32_t) (h.ple_hpn * (h.ngram - 1));
    if (stage_) {
        if (!estage_) ple_stage(p, T);   // ABYSS_EMBED=host: staged before the embed (encode_ub)
        if (pwait_) ple_split();
        const PleStagedArgs sa{(uint32_t) p % ring_, ring_, nh, 0, md_->ple_table.row_bytes};
        set(1, B(stage_));
        setw(2, Bn(emb_, T));
        bytes(3, sa);
        tok(p, T, {emb_.cs});
        dispatch("ple_gather_staged_t", MTLSizeMake(nh, T, 1), MTLSizeMake(128, 1, 1));
    } else {
        set(0, B(hist_));
        setw(2, Bn(emb_, T));
        bytes(3, ga);
        tok(p, T, {emb_.cs});
        if (md_->mlx) {
            const Model &md = *md_;
            for (int i = 0; i < 4; ++i)
                [enc_ setBuffer:md.ple_tabs[std::min<size_t>(i, md.ple_tabs.size() - 1)] offset:0 atIndex:(i ? 3 + i : 1)];
            [enc_ setBuffer:md.ple_shards offset:0 atIndex:7];
            const PleMlxArgs pm{md.ple_shard_rows, md.ple_nshard, md.ple_wscale, 0};
            bytes(8, pm);
            dispatch("ple_gather_mlx_t", MTLSizeMake(nh, T, 1), MTLSizeMake(128, 1, 1));
        } else {
            [enc_ setBuffer:md_->ple_table.buf offset:md_->ple_table.off atIndex:1];
            dispatch("ple_gather_t", MTLSizeMake(nh, T, 1), MTLSizeMake(128, 1, 1));
        }
    }
    mm(l.ple_key, emb_, pk_, T);
    mm(l.ple_value, emb_, pv_, T);
    ple_mix_cols(il, p, T);   // the ring: a column at a time for now
}

void Engine::encode_ub(int p, int T, bool mtp_rows, std::vector<id<MTLCommandBuffer>> &cbs, bool head) {
    const NccRelease ncc_rel{this};   // the NC check's buffers, if this encode made any
    id<MTLComputeCommandEncoder> enc;
    cbs.push_back(begin(enc));   // enc_ = enc (no ABYSS_PROFILE with ub)
    // a cut between layers: R_ and the pending residual write (pend_; y_ or d_, inj_, ewt_, sgr_) cross it, in their
    // buffers; the shared event orders the command buffers, and the first dispatch after a cut binds what it uses
    auto cut = [&]() {
        end(cbs.back(), enc_);
        cbs.push_back(begin(enc));
    };
    disp_count.clear();
    hz_.count_from_here();
    col_ = 0;
    const Hparams &h = md_->hp;
    EmbedArgs ea{(uint32_t) p, (uint32_t) h.E, (uint32_t) h.hc, 0, md_->token_embd.row_bytes};
    if (estage_) {   // ABYSS_EMBED=host: the rows (engram and token_embd) staged first; eidx_ from slot p % ring_
        ple_stage(p, T);
        [enc_ setBuffer:estage_ offset:0 atIndex:0];
        set(1, B(eidx_));
    } else {
        [enc_ setBuffer:md_->token_embd.buf offset:md_->token_embd.off atIndex:0];
        set(1, B(hist_));
    }
    setw(2, Bn(R_, T));
    bytes(3, ea);
    tok(estage_ ? (int) ((uint32_t) p % ring_) : p, T, {R_.cs});
    dispatch(md_->token_embd.type == T_A8G64 ? "embed_a8g64_t" : "embed_iq4nl_t", MTLSizeMake(h.E / 256, T, 1),
             MTLSizeMake(256, 1, 1));
    pend_ = 0;
    const int nl = layers_run > 0 ? std::min(layers_run, h.L) : h.L;
    for (int il = 0; il < nl; ++il) {
        const Layer &l = md_->layers[il];
        if (l.ple) ple_ub(il, p, T);
        mix_ub(l.hc_attn_norm, l.hc_attn_di, l.hc_attn_up, T);
        if (l.gdn) gdn_ub(il, p, T);
        else attn_ub(il, p, T);
        pend_ = 1;
        mix_ub(l.hc_ffn_norm, l.hc_ffn_di, l.hc_ffn_up, T);
        moe_ub(il, T);
        if (ub_split > 0 && (il + 1) % ub_split == 0 && il + 1 < nl) cut();
    }
    if (mtp_rows) {
        if (ub_split > 0) cut();
        // the pending residual write, then MTP's rows. encode_mtp works in column 0 of the scratch (R_ too), so column
        // 0 goes first.
        flush_ub(T);
        // the last column's R to Rsave slot RSAVE_N - 1 first (encode_mtp's rows write R_'s column 0): a snapshot
        // saved after this ubatch carries it, for MTP's row p + T - 1 on a resume (main.mm's read_prompt)
        {
            const uint64_t hcE = (uint64_t) md_->hp.hc * md_->hp.E, o = (uint64_t) (T - 1) * R_.cs * 4;
            set(0, Buf{R_.b, o, o + hcE * 4});
            setw(1, B(Rsave_, (uint64_t) RLAST_SLOT * hcE));
            bytes(2, (uint32_t) hcE);
            dispatch("copy_f32", MTLSizeMake((hcE + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1), "mtp_rlast");
        }
        for (int c = 0; c < T; ++c) encode_mtp(enc_, p + c, 0, 0, true, false, c);
    } else if (r_flush || head) {
        flush_ub(T);   // head: encode_logits() then runs the head on encode()'s kernels, from R_
    }
    pend_ = 0;
    end(cbs.back(), enc_);
}

// the pending residual write applied to R_'s T columns, as the head's hc_pre would do it (xn_ written and not used)
void Engine::flush_ub(int T) {
    const Hparams &h = md_->hp;
    const int pend = pend_;
    HcPreArgs pa{(uint32_t) h.E, (uint32_t) h.hc, (uint32_t) pend, (uint32_t) h.n_used, (float) h.eps, 0, 0, 0};
    setrw(0, Bn(R_, T));
    [enc_ setBuffer:md_->out_hc_norm.buf offset:md_->out_hc_norm.off atIndex:1];
    setw(2, Bn(xn_, T));
    set(3, pend == 1 ? Bn(y_, T) : pend == 2 ? Bn(d_, T) : B(dummy_));
    set(4, pend ? Bn(inj_, T) : B(dummy_));
    set(5, pend == 2 ? Bn(ewt_, T) : B(dummy_));
    set(6, pend == 2 ? Bn(sgr_, T) : B(dummy_));
    bytes(7, pa);
    tok(0, T, {R_.cs, xn_.cs, pend == 1 ? y_.cs : d_.cs, inj_.cs, ewt_.cs, sgr_.cs});
    dispatch("hc_pre2_t", MTLSizeMake(h.hc, T, 1), MTLSizeMake(1024, 1, 1));
    pend_ = 0;
}

const float *Engine::rsave(int slot) const {
    const uint64_t hcE = (uint64_t) md_->hp.hc * md_->hp.E;
    return Rsave_ ? (const float *) Rsave_.contents + slot * hcE : nullptr;
}

id<MTLCommandBuffer> Engine::encode_logits(int c0, int n) {
    id<MTLComputeCommandEncoder> enc;
    id<MTLCommandBuffer> cb = begin(enc);
    // the head a column at a time on encode()'s kernels (mix(), the output GEMV): from equal R the same bits as
    // encode()'s head, so the score measures the trunk's GEMMs only (the GEMM prefill computes no head)
    for (int c = 0; c < n; ++c) {
        col_ = c0 + c;
        pend_ = 0;   // applied by flush_ub
        mix(md_->out_hc_norm, md_->out_hc_down, md_->out_hc_up, false, 1);
        gemv(md_->output, B(x_), Buf{slog_.b, (uint64_t) c * slog_.cs * 4, (uint64_t) (c + 1) * slog_.cs * 4});
    }
    col_ = 0;
    end(cb, enc_);
    return cb;
}

}  // namespace abyss
