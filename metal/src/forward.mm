// forward.mm - see forward.h.  The order of the steps is ref/qwen4.py's forward().
#include "forward.h"

#include "../shaders/common.h"

#include <cmath>
#include <cstdlib>
#include <cstring>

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
        else if (err.empty()) err = "ABYSS_OLD: unknown " + u;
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
    R_ = m.alloc(hcE * F, "R");
    {   // the RoPE table: (cos, sin) per position and frequency, in double
        rope_ = m.alloc((uint64_t) ctx_ * (h.n_rot / 2) * 8, "rope");
        float *r = (float *) rope_.contents;
        for (int p = 0; p < ctx_; ++p)
            for (int i = 0; i < h.n_rot / 2; ++i) {
                const double inv = std::pow(h.base, -2.0 * i / h.n_rot), a = p * inv;
                r[((uint64_t) p * (h.n_rot / 2) + i) * 2] = (float) std::cos(a);
                r[((uint64_t) p * (h.n_rot / 2) + i) * 2 + 1] = (float) std::sin(a);
            }
    }
    logits_ = m.alloc((uint64_t) h.n_vocab * F, "logits");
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
    xn_ = m.alloc(hcE * F, "xn");
    t_ = m.alloc(1024 * F, "t");
    lo_ = m.alloc(1024 * F, "lo");
    inj_ = m.alloc(16 * F, "inj");
    u_ = m.alloc(hcE * F, "u");
    x_ = m.alloc(E * F, "x");
    y_ = m.alloc(E * F, "y");
    qkvz_ = m.alloc((uint64_t) (h.C + h.V) * F, "qkvz");
    ba_ = m.alloc((uint64_t) 2 * h.HV * F, "ba");
    h_ = m.alloc((uint64_t) h.C * F, "h");
    gy_ = m.alloc((uint64_t) std::max(h.V, h.H * h.D) * F, "gy");
    qg_ = m.alloc((uint64_t) 2 * h.H * h.D * F, "qg");
    kraw_ = m.alloc((uint64_t) h.KV * h.D * F, "kraw");
    vraw_ = m.alloc((uint64_t) h.KV * h.D * F, "vraw");
    iqraw_ = m.alloc((uint64_t) h.IH * h.ID * F, "iqraw");
    ikraw_ = m.alloc((uint64_t) h.ID * F, "ikraw");
    qr_ = m.alloc((uint64_t) h.H * h.D * F, "qr");
    iqr_ = m.alloc((uint64_t) h.IH * h.ID * F, "iqr");
    sc_ = m.alloc((uint64_t) (ctx_ / h.G) * F, "qsa_sc");
    sel_ = m.alloc((uint64_t) (ctx_ / h.G) * 4, "qsa_sel");
    list_ = m.alloc((uint64_t) (ctx_ / h.G + 1) * 4, "qsa_list");
    part_o_ = m.alloc((uint64_t) h.H * ATTN_NSEG * h.D * F, "attn_part_o");
    part_ml_ = m.alloc((uint64_t) h.H * ATTN_NSEG * 2 * F, "attn_part_ml");
    og_ = m.alloc((uint64_t) h.H * h.D * F, "og");
    rl_ = m.alloc((uint64_t) h.n_exp * F, "router");
    eid_ = m.alloc(16 * 4, "eid");
    ewt_ = m.alloc(16 * F, "ewt");
    g_ = m.alloc((k + 1) * ff * F, "g");
    up_ = m.alloc((k + 1) * ff * F, "up");
    act_ = m.alloc((k + 1) * ff * F, "act");
    d_ = m.alloc((k + 1) * E * F, "d");
    sgr_ = m.alloc(16, "sgr");
    emb_ = m.alloc(16 * 128 * F, "ple_emb");
    pk_ = m.alloc(hcE * F, "ple_key");
    pv_ = m.alloc(E * F, "ple_val");
    nparts_ = (uint32_t) ((h.n_vocab + chunk_ - 1) / chunk_);
    apv_ = m.alloc(nparts_ * F, "argmax_v");
    api_ = m.alloc(nparts_ * 4, "argmax_i");
    dummy_ = m.alloc(256, "dummy");
    if (md.has_mtp) {
        Rsave_ = m.alloc(RSAVE_N * hcE * F, "Rsave");
        mtp_e_ = m.alloc(E * F, "mtp_e");
        mtp_en_ = m.alloc(E * F, "mtp_en");
        mtp_hn_ = m.alloc(hcE * F, "mtp_hn");
        mtp_cat_ = m.alloc(2 * hcE * F, "mtp_cat");
        mtp_keep_logits = getenv("ABYSS_MTP_CONF") && atoi(getenv("ABYSS_MTP_CONF")) != 0;
        if (mtp_keep_logits) mtp_logits_ = m.alloc((uint64_t) h.n_vocab * F, "mtp_logits");
    }
    return true;
}

id<MTLCommandBuffer> Engine::begin(id<MTLComputeCommandEncoder> __strong &enc, int prof_slot) {
    id<MTLCommandBuffer> cb = [m_->queue commandBufferWithUnretainedReferences];
    [cb encodeWaitForEvent:m_->event value:ev_];
    cb_ = cb;
    prof_slot_ = profile && prof_slot >= 0 ? prof_slot : -1;
    if (prof_slot_ >= 0) {
        precs_[prof_slot_].clear();
        enc = prof_encoder();
    } else {
        enc = [cb computeCommandEncoderWithDispatchType:fuse_conc ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial];
    }
    enc_ = enc;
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

void Engine::end(id<MTLCommandBuffer> cb, id<MTLComputeCommandEncoder> enc) {
    (void) enc;
    [enc_ endEncoding];   // with ABYSS_PROFILE the last of the encoders (an empty one)
    [cb encodeSignalEvent:m_->event value:++ev_];
    [cb commit];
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
        [enc_ setComputePipelineState:m_->pso(k)];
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

static const char *gu_kernel(uint32_t t) {
    switch (t) {
    case T_Q8_0: return "gemv_gu_q8_0";
    case T_Q4_K: return "gemv_gu_q4_k";
    case T_Q5_K: return "gemv_gu_q5_k";
    default: return nullptr;
    }
}
static bool gu_ok(const WRef &g, const WRef &u) {
    return gu_kernel(g.type) && g.type == u.type && g.ne[0] == u.ne[0] && g.ne[1] == u.ne[1] && g.ne[2] == u.ne[2] &&
           g.row_bytes == u.row_bytes && g.nbytes == u.nbytes;
}

void Engine::gemv(const WRef &w, Buf x, Buf y, int batch, Buf ids, uint32_t x_bs, uint32_t y_bs, const WRef *up) {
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
    default: return nullptr;
    }
}
static bool rg_ok(const WRef &w, const WRef &w2) {
    return rg_kernel(w.type) && w.type == w2.type && w.ne[0] == w2.ne[0] && w2.ne[1] == 1 && w.ne[2] == 1 &&
           w2.ne[2] == 1 && w.row_bytes == w2.row_bytes && w.ne[0] % 32 == 0;
}

// 3e: y[M] = W . x and y2[0] = W2 . x (one row) in one dispatch
void Engine::gemv_rg(const WRef &w, const WRef &w2, Buf x, Buf y, Buf y2) {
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

// the hyper-connection mixer: xn = per-stream rms(R) w; t = [down | inject] . xn; lo = silu(t / hc);
// u = up . lo; x = mean_c sigmoid(u_c) xn_c; inj = 2 sigmoid(t_inject / hc)
void Engine::mix(const WRef &norm, const WRef &down, const WRef &up, bool inject) {
    const Hparams &h = md_->hp;
    if (fuse_hc) {
        // 3b: the pending residual write, then the norm
        HcPreArgs pa{(uint32_t) h.E, (uint32_t) h.hc, (uint32_t) pend_, (uint32_t) h.n_used, (float) h.eps, 0, 0, 0};
        setrw(0, B(R_));
        [enc_ setBuffer:norm.buf offset:norm.off atIndex:1];
        setw(2, B(xn_));
        set(3, B(pend_ == 1 ? y_ : pend_ == 2 ? d_ : dummy_));
        set(4, B(pend_ ? inj_ : dummy_));
        set(5, B(pend_ == 2 ? ewt_ : dummy_));
        set(6, B(pend_ == 2 ? sgr_ : dummy_));
        bytes(7, pa);
        const bool w2 = wide_hcpre && h.E <= 4096;
        dispatch(w2 ? "hc_pre2" : "hc_pre", MTLSizeMake(h.hc, 1, 1), MTLSizeMake(w2 ? 1024 : 256, 1, 1));
        pend_ = 0;
    } else {
        RmsArgs ra{(uint32_t) h.E, (uint32_t) h.E, (float) h.eps, 0};
        set(0, B(R_));
        [enc_ setBuffer:norm.buf offset:norm.off atIndex:1];
        setw(2, B(xn_));
        bytes(3, ra);
        dispatch("rms_rows", MTLSizeMake(h.hc, 1, 1), MTLSizeMake(256, 1, 1));
    }
    if (wide_hcgemv && down.type == T_Q8_0 && down.ne[2] == 1 && down.ne[0] % 32 == 0 && down.off % 2 == 0 &&
        down.row_bytes % 2 == 0) {
        // the same row sums as gemv_q8_0 (bits equal), one row a 32-thread threadgroup: the 8192 x 260 GEMV
        // spread over 260 threadgroups instead of 33
        GemvArgs a{};
        a.K = (uint32_t) down.ne[0];
        a.M = (uint32_t) down.ne[1];
        a.row_bytes = down.row_bytes;
        [enc_ setBuffer:down.buf offset:down.off atIndex:0];
        set(1, B(xn_));
        setw(2, B(t_));
        bytes(3, a);
        if (profile) nbytes_ = (double) a.M * down.row_bytes + 4.0 * (a.K + a.M);
        std::string tag;
        if (count || profile || !skip.empty() || !dup.empty()) tag = "gemv_q8w_r1s1 " + std::to_string(a.K) + "x" + std::to_string(a.M);
        dispatch("gemv_q8w_r1s1", MTLSizeMake(a.M, 1, 1), MTLSizeMake(32, 1, 1), tag);
    } else
        gemv(down, B(xn_), B(t_));
    if (fuse_hc && up.type == T_Q8_0 && h.hc <= HC_MAX && h.hc_lr <= HC_NLO_MAX && h.hc_lr % 32 == 0) {
        HcUpArgs ua{(uint32_t) h.E, (uint32_t) h.hc, (uint32_t) h.hc_lr, inject ? 1u : 0u, up.row_bytes};
        [enc_ setBuffer:up.buf offset:up.off atIndex:0];
        set(1, B(t_));
        set(2, B(xn_));
        setw(3, B(x_));
        setw(4, B(inj_));
        bytes(5, ua);
        // the up weights, xn (hc x E) and x
        if (profile) nbytes_ = (double) up.nbytes + 4.0 * ((double) h.hc * h.E + h.E);
        if (wide_hcgemv && h.hc_lr <= 256)   // 8 lanes an output, 16 outputs a threadgroup (bits equal to hc_up_q8_0)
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

void Engine::gdn(int il, int p) {
    const Hparams &h = md_->hp;
    const Layer &l = md_->layers[il];
    const int cur = p & 1, prev = cur ^ 1;
    gemv(l.qkvz, B(x_), B(qkvz_));
    gemv(l.ba, B(x_), B(ba_));
    GdnArgs ga{(uint32_t) h.C, (uint32_t) h.HK, (uint32_t) h.HV, (uint32_t) h.S, p == 0 ? 1u : 0u, (float) h.eps, 0, 0};
    const bool conv_in = h.C == (2 * h.HK + h.HV) * h.S && h.HV >= h.HK;
    if (gdn_nc && conv_in && h.S == 128) {
        // the transposed state: gdn_t4 / gdn_t8 (ggml の kernel_gated_delta_net を参考)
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
        dispatch(gdn_nc == 8 ? "gdn_t8" : "gdn_t4", MTLSizeMake(h.HV, 1, 1), MTLSizeMake(h.S / gdn_nc * 32, 1, 1));
        gemv(l.ssm_out, B(gy_), B(y_));
        return;
    }
    if (fuse_conv && conv_in) {
        // 3d: the conv inside the step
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
        dispatch("gdn_conv_step", MTLSizeMake(h.HV, 1, 1), MTLSizeMake(h.S, 1, 1));
        gemv(l.ssm_out, B(gy_), B(y_));
        return;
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
    gemv(l.ssm_out, B(gy_), B(y_));
}

void Engine::attn(int il, int p, bool dense, bool rows_only) {
    const Hparams &h = md_->hp;
    const Layer &l = md_->layers[il];
    gemv(l.wq, B(x_), B(qg_));
    gemv(l.wk, B(x_), B(kraw_));
    gemv(l.wv, B(x_), B(vraw_));
    gemv(l.iq_proj, B(x_), B(iqraw_));
    gemv(l.ik_proj, B(x_), B(ikraw_));
    AttnPrepArgs pa{(uint32_t) p, (uint32_t) h.H, (uint32_t) h.KV, (uint32_t) h.D, (uint32_t) h.IH, (uint32_t) h.ID,
                    (uint32_t) h.n_rot, (uint32_t) h.G, (float) h.eps, 0, 0, 0};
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
    dispatch("attn_prep", MTLSizeMake(h.H + h.KV + h.IH + 1, 1, 1), MTLSizeMake(h.D, 1, 1));
    if (rows_only) return;
    const uint32_t n = (uint32_t) p + 1, complete = n / h.G, budget = (uint32_t) (h.top_k / h.G);
    const bool use_sel = !dense && complete > budget;
    if (use_sel) {
        QsaArgs qa{complete, budget, (uint32_t) h.ID, (uint32_t) h.IH};
        set(0, B(iqr_));
        set(1, B(pooled_[il]));
        setw(2, B(sc_));
        bytes(3, qa);
        dispatch("qsa_score", MTLSizeMake((complete + 7) / 8, 1, 1), MTLSizeMake(256, 1, 1));
        set(0, B(sc_));
        setw(1, B(sel_));
        bytes(2, qa);
        if (attn_v0) {
            dispatch("qsa_rank", MTLSizeMake((complete + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
        } else {
            dispatch("qsa_rank_sg", MTLSizeMake((complete + 7) / 8, 1, 1), MTLSizeMake(256, 1, 1));
            set(0, B(sel_));
            setw(1, B(list_));
            bytes(2, qa);
            dispatch("qsa_list", MTLSizeMake(1, 1, 1), MTLSizeMake(1024, 1, 1));
        }
    }
    const float scale = (float) (1.0 / std::sqrt((double) h.D));
    if (attn_v0) {
        AttnArgs aa{n, complete, use_sel ? 1u : 0u, (uint32_t) h.H, (uint32_t) h.KV, (uint32_t) h.D, (uint32_t) h.G,
                    scale};
        set(0, B(qr_));
        set(1, B(kc_[il]));
        set(2, B(vc_[il]));
        set(3, B(sel_));
        set(4, B(qg_));
        setw(5, B(og_));
        bytes(6, aa);
        dispatch("attn_decode", MTLSizeMake(h.H, 1, 1), MTLSizeMake(256, 1, 1));
    } else {
        // split-K (step 2.5): the kept cells in ATTN_NSEG segments, merged in segment order
        AttnSplitArgs sa{n, complete, use_sel ? 1u : 0u, (uint32_t) h.H, (uint32_t) h.KV, (uint32_t) h.D,
                         (uint32_t) h.G, ATTN_NSEG, budget, scale, 0, 0};
        set(0, B(qr_));
        set(1, B(kc_[il]));
        set(2, B(vc_[il]));
        set(3, B(list_));
        setw(4, B(part_o_));
        setw(5, B(part_ml_));
        bytes(6, sa);
        dispatch("attn_split", MTLSizeMake(ATTN_NSEG, h.H, 1), MTLSizeMake(256, 1, 1));
        set(0, B(part_o_));
        set(1, B(part_ml_));
        set(2, B(qg_));
        setw(3, B(og_));
        bytes(4, sa);
        dispatch("attn_merge", MTLSizeMake(h.H, 1, 1), MTLSizeMake(h.D, 1, 1));
    }
    gemv(l.wo, B(og_), B(y_));
}

void Engine::moe(int il) {
    const Hparams &h = md_->hp;
    const Layer &l = md_->layers[il];
    const uint32_t k = (uint32_t) h.n_used, ff = (uint32_t) h.ff_exp, E = (uint32_t) h.E;
    const bool rg = fuse_router && rg_ok(l.router, l.sh_gate_inp);
    if (rg) gemv_rg(l.router, l.sh_gate_inp, B(x_), B(rl_), B(sgr_));
    else gemv(l.router, B(x_), B(rl_));
    TopkArgs ta{(uint32_t) h.n_exp, k, h.norm_topk ? 1u : 0u, 0};
    set(0, B(rl_));
    setw(1, B(eid_));
    setw(2, B(ewt_));
    bytes(3, ta);
    const bool t4 = wide_topk && h.n_exp <= 256;
    dispatch(t4 ? "moe_topk4" : "moe_topk", MTLSizeMake(1, 1, 1), MTLSizeMake(t4 ? 1024 : 256, 1, 1));
    if (fuse_gu && gu_ok(l.gate_exps, l.up_exps) && gu_ok(l.gate_sh, l.up_sh) && l.gate_sh.ne[1] == ff) {
        // 3c: gate + up + SwiGLU, the routed experts and the shared one
        gemv(l.gate_exps, B(x_), B(act_), (int) k, B(eid_), 0, ff, &l.up_exps);
        gemv(l.gate_sh, B(x_), B(act_, k * ff), 1, {}, 0, 0, &l.up_sh);
    } else {
        gemv(l.gate_exps, B(x_), B(g_), (int) k, B(eid_), 0, ff);
        gemv(l.up_exps, B(x_), B(up_), (int) k, B(eid_), 0, ff);
        gemv(l.gate_sh, B(x_), B(g_, k * ff));
        gemv(l.up_sh, B(x_), B(up_, k * ff));
        const uint32_t na = (k + 1) * ff;
        set(0, B(g_));
        set(1, B(up_));
        setw(2, B(act_));
        bytes(3, na);
        dispatch("swiglu", MTLSizeMake((na + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
    }
    gemv(l.down_exps, B(act_), B(d_), (int) k, B(eid_), ff, E);
    gemv(l.down_sh, B(act_, k * ff), B(d_, (uint64_t) k * E));
    if (!rg) gemv(l.sh_gate_inp, B(x_), B(sgr_));
    // 3b: the residual write waits for the next hc_pre, except in front of the engram layer (ple_mix reads R)
    if (fuse_hc && !(il + 1 < h.L && md_->layers[il + 1].ple)) {
        pend_ = 2;
        return;
    }
    CombineArgs ca{E, (uint32_t) h.hc, k, 0};
    set(0, B(d_));
    set(1, B(ewt_));
    set(2, B(sgr_));
    setrw(3, B(R_));
    set(4, B(inj_));
    bytes(5, ca);
    dispatch("moe_combine", MTLSizeMake(E / 256, 1, 1), MTLSizeMake(256, 1, 1));
}

void Engine::ple(int il, int p) {
    const Hparams &h = md_->hp;
    const Layer &l = md_->layers[il];
    PleGatherArgs ga{};
    ga.p = (uint32_t) p;
    ga.eos = (uint32_t) h.ple_eos;
    ga.hpn = (uint32_t) h.ple_hpn;
    ga.ngram = (uint32_t) h.ngram;
    ga.row_bytes = md_->ple_table.row_bytes;
    for (size_t i = 0; i < 4 && i < h.ple_mult.size(); ++i) ga.mult[i] = (uint64_t) h.ple_mult[i];
    for (size_t i = 0; i < 16 && i < h.ple_size.size(); ++i) {
        ga.size[i] = (uint64_t) h.ple_size[i];
        ga.off[i] = (uint64_t) h.ple_off[i];
    }
    const uint32_t nh = (uint32_t) (h.ple_hpn * (h.ngram - 1));
    set(0, B(hist_));
    [enc_ setBuffer:md_->ple_table.buf offset:md_->ple_table.off atIndex:1];
    setw(2, B(emb_));
    bytes(3, ga);
    dispatch("ple_gather", MTLSizeMake(nh, 1, 1), MTLSizeMake(128, 1, 1));
    gemv(l.ple_key, B(emb_), B(pk_));
    gemv(l.ple_value, B(emb_), B(pv_));
    PleMixArgs ma{(uint32_t) p, (uint32_t) h.E, (uint32_t) h.hc, 16, (uint32_t) h.ple_k, (uint32_t) h.ngram, (float) h.eps, 0};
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

void Engine::encode(id<MTLComputeCommandEncoder> enc, int p, bool head_, bool write_hist, int slot, int save_r_slot) {
    enc_ = enc;
    disp_count.clear();
    hz_.count_from_here();
    const Hparams &h = md_->hp;
    const uint32_t hcE = (uint32_t) (h.hc * h.E);
    EmbedArgs ea{(uint32_t) p, (uint32_t) h.E, (uint32_t) h.hc, 0, md_->token_embd.row_bytes};
    [enc_ setBuffer:md_->token_embd.buf offset:md_->token_embd.off atIndex:0];
    set(1, B(hist_));
    setw(2, B(R_));
    bytes(3, ea);
    dispatch("embed_iq4nl", MTLSizeMake(h.E / 256, 1, 1), MTLSizeMake(256, 1, 1));
    pend_ = 0;
    HcArgs ha{(uint32_t) h.E, (uint32_t) h.hc, (uint32_t) h.hc_lr, 1};
    for (int il = 0; il < h.L; ++il) {
        const Layer &l = md_->layers[il];
        if (l.ple) ple(il, p);
        mix(l.hc_attn_norm, l.hc_attn_di, l.hc_attn_up, true);
        if (l.gdn) gdn(il, p);
        else attn(il, p);
        if (fuse_hc) {
            pend_ = 1;
            mix(l.hc_ffn_norm, l.hc_ffn_di, l.hc_ffn_up, true);
            moe(il);
            continue;
        }
        setrw(0, B(R_));
        set(1, B(y_));
        set(2, B(inj_));
        bytes(3, ha);
        dispatch("resid_add", MTLSizeMake((hcE + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
        mix(l.hc_ffn_norm, l.hc_ffn_di, l.hc_ffn_up, true);
        moe(il);
    }
    if (!head_) {
        if (save_r_slot < 0) return;
        if (fuse_hc && pend_) {
            // the pending residual write, as the head's hc_pre would do it (xn_ written and not used)
            HcPreArgs pa{(uint32_t) h.E, (uint32_t) h.hc, (uint32_t) pend_, (uint32_t) h.n_used, (float) h.eps, 0, 0, 0};
            setrw(0, B(R_));
            [enc_ setBuffer:md_->out_hc_norm.buf offset:md_->out_hc_norm.off atIndex:1];
            setw(2, B(xn_));
            set(3, B(pend_ == 1 ? y_ : d_));
            set(4, B(inj_));
            set(5, B(pend_ == 2 ? ewt_ : dummy_));
            set(6, B(pend_ == 2 ? sgr_ : dummy_));
            bytes(7, pa);
            const bool w2 = wide_hcpre && h.E <= 4096;
            dispatch(w2 ? "hc_pre2" : "hc_pre", MTLSizeMake(h.hc, 1, 1), MTLSizeMake(w2 ? 1024 : 256, 1, 1));
            pend_ = 0;
        }
        save_r(save_r_slot);
        return;
    }
    mix(md_->out_hc_norm, md_->out_hc_down, md_->out_hc_up, false);
    if (save_r_slot >= 0) save_r(save_r_slot);   // R after the head's hc_pre: the pending write applied
    head(p, write_hist, slot);
}

void Engine::save_r(int slot) {
    const Hparams &h = md_->hp;
    const uint32_t hcE = (uint32_t) (h.hc * h.E);
    set(0, B(R_));
    setw(1, B(Rsave_, (uint64_t) slot * hcE));
    bytes(2, hcE);
    dispatch("copy_f32", MTLSizeMake((hcE + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
}

void Engine::head(int p, bool write_hist, int slot) {
    const Hparams &h = md_->hp;
    gemv(md_->output, B(x_), B(logits_));
    ArgmaxArgs aa{(uint32_t) h.n_vocab, chunk_, nparts_, (uint32_t) p, write_hist ? 1u : 0u, 0, 0, 0};
    set(0, B(logits_));
    setw(1, B(apv_));
    setw(2, B(api_));
    bytes(3, aa);
    dispatch("argmax_part", MTLSizeMake(nparts_, 1, 1), MTLSizeMake(1024, 1, 1));
    set(0, B(apv_));
    set(1, B(api_));
    setrw(2, B(hist_));
    setw(3, B(out_, slot));
    bytes(4, aa);
    dispatch("argmax_final", MTLSizeMake(1, 1, 1), MTLSizeMake(32, 1, 1));
}

// MTP: the CUDA build's q4x_mtp_forward_gguf (src/core/q4x_drafter.cu) for one row, on this engine's kernels.
// R = eh_proj [enorm(e) | hnorm(h)_c] a stream c (e: the embedding of hist[p + 1], h: the trunk's R at p as one
// row of hc E), then blk.L as an attention layer with dense attention (no indexer selection; its own K / V cache,
// RoPE at p), its MoE, the nextn hc_head mixer (no inject) and the trunk's output head.
void Engine::encode_mtp(id<MTLComputeCommandEncoder> enc, int p, int rslot, int slot, bool rows_only, bool write_hist) {
    enc_ = enc;
    const Hparams &h = md_->hp;
    const int L = h.L;
    const Layer &l = md_->layers[L];
    const uint32_t E = (uint32_t) h.E, hcE = (uint32_t) (h.hc * h.E);
    EmbedArgs ea{(uint32_t) p + 1, E, 1, 0, md_->token_embd.row_bytes};
    [enc_ setBuffer:md_->token_embd.buf offset:md_->token_embd.off atIndex:0];
    set(1, B(hist_));
    setw(2, B(mtp_e_));
    bytes(3, ea);
    dispatch("embed_iq4nl", MTLSizeMake(E / 256, 1, 1), MTLSizeMake(256, 1, 1), "mtp_embed");
    RmsArgs re{E, E, (float) h.eps, 0};
    set(0, B(mtp_e_));
    [enc_ setBuffer:md_->mtp_enorm.buf offset:md_->mtp_enorm.off atIndex:1];
    setw(2, B(mtp_en_));
    bytes(3, re);
    dispatch("rms_rows", MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1), "mtp_enorm");
    RmsArgs rh{hcE, hcE, (float) h.eps, 0};
    set(0, B(Rsave_, (uint64_t) rslot * hcE));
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
    attn(L, p, true, rows_only);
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

}  // namespace abyss
