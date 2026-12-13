// ops.metal - every non-GEMV step of a Qwen4 (qwen4exp) token, v0: one op a dispatch, no fusion beyond what an op
// is by itself.  Semantics: ref/qwen4.py.  No atomics; every reduction has a fixed order.
#include "common.h"

// ---- the token's embedding (IQ4_NL row hist[p]) copied into the hc streams
kernel void embed_iq4nl(device const uchar *W [[buffer(0)]], device const int *hist [[buffer(1)]],
                        device float *R [[buffer(2)]], constant EmbedArgs &a [[buffer(3)]],
                        uint i [[thread_position_in_grid]]) {
    if (i >= a.E) return;
    const int tok = hist[a.p];
    const float v = dq_iq4nl(W + (uint64_t) tok * a.row_bytes, i);
    for (uint c = 0; c < a.hc; ++c) R[c * a.E + i] = v;
}

// ---- the same from an MLX 8-bit row (groups of 64: bf16 scale, bf16 bias, 64 bytes; model_mlx.mm)
kernel void embed_a8g64(device const uchar *W [[buffer(0)]], device const int *hist [[buffer(1)]],
                        device float *R [[buffer(2)]], constant EmbedArgs &a [[buffer(3)]],
                        uint i [[thread_position_in_grid]]) {
    if (i >= a.E) return;
    device const uchar *b = W + (uint64_t) hist[a.p] * a.row_bytes + (i / 64) * 68;
    const float v = bf16f(*(device const ushort *) b) * (float) b[4 + i % 64] + bf16f(*(device const ushort *) (b + 2));
    for (uint c = 0; c < a.hc; ++c) R[c * a.E + i] = v;
}

// ---- y_row = x_row / rms(x_row) * w_row  (one threadgroup a row)
kernel void rms_rows(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
                     device float *y [[buffer(2)]], constant RmsArgs &a [[buffer(3)]],
                     uint row [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                     ushort ntg [[threads_per_threadgroup]]) {
    threadgroup float sh[32];
    x += row * a.n;
    y += row * a.n;
    w += row * a.w_stride;
    float ss = 0.f;
    for (uint i = tid; i < a.n; i += ntg) ss += x[i] * x[i];
    ss = tg_sum(ss, sh, tid, ntg);
    const float sc = 1.0f / sqrt(ss / (float) a.n + a.eps);
    for (uint i = tid; i < a.n; i += ntg) y[i] = x[i] * sc * w[i];
}

// ---- the hyper-connection mixer's middle: lo = silu(t / hc), inj = 2 sigmoid(t_inject / hc)
kernel void hc_lo(device const float *t [[buffer(0)]], device float *lo [[buffer(1)]], device float *inj [[buffer(2)]],
                  constant HcArgs &a [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    const float hc = (float) a.hc;
    if (i < a.nlo) lo[i] = silu_f(t[i] / hc);
    if (a.has_inject && i < a.hc) inj[i] = 2.0f * sigm(t[a.nlo + i] / hc);
}

// ---- x = mean_c sigmoid(u_c) * xn_c
kernel void hc_combine(device const float *u [[buffer(0)]], device const float *xn [[buffer(1)]],
                       device float *x [[buffer(2)]], constant HcArgs &a [[buffer(3)]],
                       uint i [[thread_position_in_grid]]) {
    if (i >= a.E) return;
    float s = 0.f;
    for (uint c = 0; c < a.hc; ++c) s += sigm(u[c * a.E + i]) * xn[c * a.E + i];
    x[i] = s / (float) a.hc;
}

// ---- R_c += inj_c * y
kernel void resid_add(device float *R [[buffer(0)]], device const float *y [[buffer(1)]],
                      device const float *inj [[buffer(2)]], constant HcArgs &a [[buffer(3)]],
                      uint idx [[thread_position_in_grid]]) {
    if (idx >= a.E * a.hc) return;
    const uint c = idx / a.E, i = idx % a.E;
    R[idx] += inj[c] * y[i];
}

// ---- GDN: the causal depthwise conv (window of 4, oldest first) + silu; the state keeps the last 3 inputs
kernel void gdn_conv(device const float *qkv [[buffer(0)]], device const float *w [[buffer(1)]],
                     device const float *st_prev [[buffer(2)]], device float *st_new [[buffer(3)]],
                     device float *h [[buffer(4)]], constant GdnArgs &a [[buffer(5)]],
                     uint ch [[thread_position_in_grid]]) {
    if (ch >= a.C) return;
    float win[4];
    for (uint t = 0; t < 3; ++t) win[t] = a.first ? 0.f : st_prev[t * a.C + ch];
    win[3] = qkv[ch];
    float s = 0.f;
    for (uint t = 0; t < 4; ++t) s += w[ch * 4 + t] * win[t];
    h[ch] = silu_f(s);
    for (uint t = 0; t < 3; ++t) st_new[t * a.C + ch] = win[t + 1];
}

static inline float softplus_f(float x) { return x > 20.f ? x : log(1.0f + exp(x)); }

// ---- GDN: one value head j a threadgroup, a thread a state column c.  q, k L2-normalized (q also / sqrt(S));
//      S = S exp(g); delta = (v - k.S) beta; S += k (x) delta; o = q.S; y = rms(o) * ssm_norm * sigmoid(z)
// the step after the conv (qv, kv, vv: this thread's q, k, v; the conv's output)
static inline void gdn_core(float qv, float kv, float vv, device const float *qkvz, device const float *ba,
                            device const float *ssm_a, device const float *dt_bias, device const float *ssm_norm,
                            device const float *S_prev, device float *S_new, device float *y, constant GdnArgs &a,
                            uint j, ushort c, ushort ntg, threadgroup float *qs, threadgroup float *ks,
                            threadgroup float *sh) {
    const uint S = a.S;
    const float qss = tg_sum(qv * qv, sh, c, ntg);
    const float kss = tg_sum(kv * kv, sh, c, ntg);
    qv = qv / sqrt(qss + 1e-6f) / sqrt((float) S);
    kv = kv / sqrt(kss + 1e-6f);
    qs[c] = qv;
    ks[c] = kv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float beta = sigm(ba[j]);
    const float g = ssm_a[j] * softplus_f(ba[a.HV + j] + dt_bias[j]);
    const float eg = exp(g);
    device const float *Sp = S_prev + (uint64_t) j * S * S;
    device float *Sn = S_new + (uint64_t) j * S * S;
    float kS = 0.f;
    if (!a.first)
        for (uint i = 0; i < S; ++i) kS += ks[i] * (Sp[i * S + c] * eg);
    const float delta = (vv - kS) * beta;
    float o = 0.f;
    for (uint i = 0; i < S; ++i) {
        const float s = (a.first ? 0.f : Sp[i * S + c] * eg) + ks[i] * delta;
        Sn[i * S + c] = s;
        o += qs[i] * s;
    }
    const float oss = tg_sum(o * o, sh, c, ntg);
    const float z = qkvz[a.C + j * S + c];
    y[j * S + c] = o / sqrt(oss / (float) S + a.eps) * ssm_norm[c] * sigm(z);
}

kernel void gdn_step(device const float *h [[buffer(0)]], device const float *qkvz [[buffer(1)]],
                     device const float *ba [[buffer(2)]], device const float *ssm_a [[buffer(3)]],
                     device const float *dt_bias [[buffer(4)]], device const float *ssm_norm [[buffer(5)]],
                     device const float *S_prev [[buffer(6)]], device float *S_new [[buffer(7)]],
                     device float *y [[buffer(8)]], constant GdnArgs &a [[buffer(9)]],
                     uint j [[threadgroup_position_in_grid]], ushort c [[thread_index_in_threadgroup]],
                     ushort ntg [[threads_per_threadgroup]]) {
    threadgroup float qs[128], ks[128], sh[32];
    const uint S = a.S, kh = j % a.HK;
    gdn_core(h[kh * S + c], h[a.HK * S + kh * S + c], h[2 * a.HK * S + j * S + c], qkvz, ba, ssm_a, dt_bias, ssm_norm,
             S_prev, S_new, y, a, j, c, ntg, qs, ks, sh);
}

// one channel of the conv (gdn_conv's expressions); writes the state when st_new is not null
static inline float gdn_conv1(uint ch, device const float *qkv, device const float *w, device const float *st_prev,
                              device float *st_new, constant GdnArgs &a, bool write) {
    float win[4];
    for (uint t = 0; t < 3; ++t) win[t] = a.first ? 0.f : st_prev[t * a.C + ch];
    win[3] = qkv[ch];
    float s = 0.f;
    for (uint t = 0; t < 4; ++t) s += w[ch * 4 + t] * win[t];
    if (write)
        for (uint t = 0; t < 3; ++t) st_new[t * a.C + ch] = win[t + 1];
    return silu_f(s);
}

// ---- step 3d: gdn_conv inside gdn_step.  Value head j's threadgroup computes the conv of its q, k, v channels;
//      q and k channels are shared by the value heads of a key head, and only value head kh (j < HK) writes their
//      state.  Strata の gdn_step（conv を step の中で）を参考.
kernel void gdn_conv_step(device const float *conv_w [[buffer(0)]], device const float *qkvz [[buffer(1)]],
                          device const float *ba [[buffer(2)]], device const float *ssm_a [[buffer(3)]],
                          device const float *dt_bias [[buffer(4)]], device const float *ssm_norm [[buffer(5)]],
                          device const float *S_prev [[buffer(6)]], device float *S_new [[buffer(7)]],
                          device float *y [[buffer(8)]], constant GdnArgs &a [[buffer(9)]],
                          device const float *cst_prev [[buffer(10)]], device float *cst_new [[buffer(11)]],
                          uint j [[threadgroup_position_in_grid]], ushort c [[thread_index_in_threadgroup]],
                          ushort ntg [[threads_per_threadgroup]]) {
    threadgroup float qs[128], ks[128], sh[32];
    const uint S = a.S, kh = j % a.HK;
    const bool own = j < a.HK;
    const float qv = gdn_conv1(kh * S + c, qkvz, conv_w, cst_prev, cst_new, a, own);
    const float kv = gdn_conv1(a.HK * S + kh * S + c, qkvz, conv_w, cst_prev, cst_new, a, own);
    const float vv = gdn_conv1(2 * a.HK * S + j * S + c, qkvz, conv_w, cst_prev, cst_new, a, true);
    gdn_core(qv, kv, vv, qkvz, ba, ssm_a, dt_bias, ssm_norm, S_prev, S_new, y, a, j, c, ntg, qs, ks, sh);
}

// ---- GDN, the transposed layout (ABYSS_GDN=new, the default).  ggml の kernel_gated_delta_net を参考: the state is
//      stored transposed, M[c][i] = S[i][c] (value column c, key i), so a column is contiguous; a simdgroup owns NC
//      columns and each lane 4 keys of every one of them (a float4), and k.S and q.S are simd_sums over the keys.
//      One threadgroup a value head (S / NC simdgroups), so the output RMS norm over the head's S columns stays a
//      threadgroup reduction.  The conv (gdn_conv1) is computed first, threads 0..3S-1 one channel each (q, k of
//      key head kh, v of value head j; only j < HK writes the q, k conv state, as in gdn_conv_step).
//      Same maths as gdn_core; only the order of the sums differs.  Every sum has a fixed order (simd_sum, then the
//      simdgroup partials in index order), so a run is reproducible.  The state stays fp32.  S must be 128.
template <int NC>
kernel void gdn_t(device const float *conv_w [[buffer(0)]], device const float *qkvz [[buffer(1)]],
                  device const float *ba [[buffer(2)]], device const float *ssm_a [[buffer(3)]],
                  device const float *dt_bias [[buffer(4)]], device const float *ssm_norm [[buffer(5)]],
                  device const float4 *M_prev [[buffer(6)]], device float4 *M_new [[buffer(7)]],
                  device float *y [[buffer(8)]], constant GdnArgs &a [[buffer(9)]],
                  device const float *cst_prev [[buffer(10)]], device float *cst_new [[buffer(11)]],
                  uint j [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                  ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    constexpr uint S = 128, NSG = S / NC;
    threadgroup float4 qs[S / 4], ks[S / 4];
    threadgroup float vs[S], red[NSG];
    const uint kh = j % a.HK;
    // the conv: q (sg 0..3), k (sg 4..7), v (sg 8..11)
    float val = 0.f;
    const uint part = tid / S, cc = tid % S;
    if (part < 3) {
        const uint ch = part == 0 ? kh * S + cc : part == 1 ? a.HK * S + kh * S + cc : 2 * a.HK * S + j * S + cc;
        val = gdn_conv1(ch, qkvz, conv_w, cst_prev, cst_new, a, part == 2 || j < a.HK);
    }
    const float sq = simd_sum(val * val);
    if (lane == 0 && sg < 8) red[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part < 2) {
        const uint b = part * (S / 32);
        float ss = 0.f;
        for (uint s = 0; s < S / 32; ++s) ss += red[b + s];
        const float x = part == 0 ? val / sqrt(ss + 1e-6f) / sqrt((float) S) : val / sqrt(ss + 1e-6f);
        threadgroup float *dst = part == 0 ? (threadgroup float *) qs : (threadgroup float *) ks;
        dst[cc] = x;
    } else if (part == 2) {
        vs[cc] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float beta = sigm(ba[j]);
    const float g = ssm_a[j] * softplus_f(ba[a.HV + j] + dt_bias[j]);
    const float eg = exp(g);
    const float4 q4 = qs[lane], k4 = ks[lane];
    const uint64_t base = (uint64_t) j * S * (S / 4);
    float o[NC];
    float oss = 0.f;
    for (int r = 0; r < NC; ++r) {
        const uint c = sg * NC + r;
        const uint64_t at = base + (uint64_t) c * (S / 4) + lane;
        float4 m = a.first ? float4(0.f) : M_prev[at] * eg;
        const float kS = simd_sum(dot(m, k4));
        const float delta = (vs[c] - kS) * beta;
        m += k4 * delta;
        M_new[at] = m;
        o[r] = simd_sum(dot(m, q4));
        oss += o[r] * o[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);   // red is reused
    if (lane == 0) red[sg] = oss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.f;
    for (uint s = 0; s < NSG; ++s) tot += red[s];
    const float sc = 1.0f / sqrt(tot / (float) S + a.eps);
    if (lane < NC) {
        float ov = o[0];
        for (int r = 1; r < NC; ++r) ov = lane == (ushort) r ? o[r] : ov;
        const uint c = sg * NC + lane;
        y[j * S + c] = ov * sc * ssm_norm[c] * sigm(qkvz[a.C + j * S + c]);
    }
}
template [[host_name("gdn_t4")]] kernel void gdn_t<4>(device const float *, device const float *, device const float *,
    device const float *, device const float *, device const float *, device const float4 *, device float4 *,
    device float *, constant GdnArgs &, device const float *, device float *, uint, ushort, ushort, ushort);
template [[host_name("gdn_t8")]] kernel void gdn_t<8>(device const float *, device const float *, device const float *,
    device const float *, device const float *, device const float *, device const float4 *, device float4 *,
    device float *, constant GdnArgs &, device const float *, device float *, uint, ushort, ushort, ushort);

// NEOX RoPE of element i of a head held in buf (the first n_rot dims rotate; cs: (cos, sin) of the position)
static inline float rope_at(threadgroup const float *buf, uint i, uint n_rot, device const float2 *cs) {
    const uint half_ = n_rot / 2;
    if (i < half_) return buf[i] * cs[i].x - buf[i + half_] * cs[i].y;
    if (i < n_rot) return buf[i] * cs[i - half_].x + buf[i - half_] * cs[i - half_].y;
    return buf[i];
}

// ---- attention layer, before the scores: q / k head norms + RoPE, the K/V cache write, the indexer's q (norm +
//      RoPE) and k (the raw key kept; a block of G completes: mean -> norm -> RoPE at the block's first cell).
//      threadgroups: [0, H) q heads, [H, H+KV) k/v heads, [H+KV, H+KV+IH) indexer q heads, the last the indexer k.
// the indexer's pooled row of block b: (sum of its first G - 1 ikc rows + v, its last) / G -> norm -> RoPE at bG
static inline void pool_body(device const float2 *rope, device const float *ik_norm, device const float *ikc,
                             device float *pooled, constant AttnPrepArgs &a, uint b, float v, ushort tid, ushort ntg,
                             threadgroup float *buf, threadgroup float *sh) {
    const uint ID = a.ID;
    float s = 0.f;
    for (uint j = 0; j + 1 < a.G; ++j) s += tid < ID ? ikc[(uint64_t) (b * a.G + j) * ID + tid] : 0.f;
    s += v;
    const float kb = s / (float) a.G;
    const float ss = tg_sum(kb * kb, sh, tid, ntg);
    if (tid < ID) buf[tid] = kb / sqrt(ss / (float) ID + a.eps) * ik_norm[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < ID)
        pooled[(uint64_t) b * ID + tid] = rope_at(buf, tid, a.n_rot, rope + (uint64_t) (b * a.G) * (a.n_rot / 2));
}
static inline void attn_prep_body(device const float *qg, device const float *kraw, device const float *vraw,
                                  device const float *q_norm, device const float *k_norm, device const float2 *rope,
                                  device float *qr, device half *Kc, device half *Vc, device const float *iqraw,
                                  device const float *ikraw, device const float *iq_norm, device const float *ik_norm,
                                  device float *iqr, device float *ikc, device float *pooled, constant AttnPrepArgs &a,
                                  uint p, bool pool, uint t, ushort tid, ushort ntg, threadgroup float *buf,
                                  threadgroup float *sh) {
    const uint D = a.D, ID = a.ID;
    device const float2 *cs = rope + (uint64_t) p * (a.n_rot / 2);
    if (t < a.H) {
        const float x = qg[t * 2 * D + tid];
        const float ss = tg_sum(x * x, sh, tid, ntg);
        buf[tid] = x / sqrt(ss / (float) D + a.eps) * q_norm[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qr[t * D + tid] = rope_at(buf, tid, a.n_rot, cs);
    } else if (t < a.H + a.KV) {
        const uint kh = t - a.H;
        const float x = kraw[kh * D + tid];
        const float ss = tg_sum(x * x, sh, tid, ntg);
        buf[tid] = x / sqrt(ss / (float) D + a.eps) * k_norm[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint64_t at = ((uint64_t) p * a.KV + kh) * D + tid;
        Kc[at] = (half) rope_at(buf, tid, a.n_rot, cs);
        Vc[at] = (half) vraw[kh * D + tid];
    } else if (t < a.H + a.KV + a.IH) {
        const uint ih = t - a.H - a.KV;
        const float x = tid < ID ? iqraw[ih * ID + tid] : 0.f;
        const float ss = tg_sum(x * x, sh, tid, ntg);
        if (tid < ID) buf[tid] = x / sqrt(ss / (float) ID + a.eps) * iq_norm[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < ID) iqr[ih * ID + tid] = rope_at(buf, tid, a.n_rot, cs);
    } else {
        const float v = tid < ID ? ikraw[tid] : 0.f;
        if (tid < ID) ikc[(uint64_t) p * ID + tid] = v;
        if (pool && (p + 1) % a.G == 0) pool_body(rope, ik_norm, ikc, pooled, a, p / a.G, v, tid, ntg, buf, sh);
    }
}
kernel void attn_prep(device const float *qg [[buffer(0)]], device const float *kraw [[buffer(1)]],
                      device const float *vraw [[buffer(2)]], device const float *q_norm [[buffer(3)]],
                      device const float *k_norm [[buffer(4)]], device const float2 *rope [[buffer(5)]],
                      device float *qr [[buffer(6)]], device half *Kc [[buffer(7)]], device half *Vc [[buffer(8)]],
                      device const float *iqraw [[buffer(9)]], device const float *ikraw [[buffer(10)]],
                      device const float *iq_norm [[buffer(11)]], device const float *ik_norm [[buffer(12)]],
                      device float *iqr [[buffer(13)]], device float *ikc [[buffer(14)]],
                      device float *pooled [[buffer(15)]], constant AttnPrepArgs &a [[buffer(16)]],
                      uint t [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                      ushort ntg [[threads_per_threadgroup]]) {
    threadgroup float buf[256], sh[32];
    // a.rows: a grid of KV + 1 groups, the kv heads and the ik group (the cache rows; no q, no iq)
    const uint g = a.rows ? (t < a.KV ? a.H + t : a.H + a.KV + a.IH) : t;
    attn_prep_body(qg, kraw, vraw, q_norm, k_norm, rope, qr, Kc, Vc, iqraw, ikraw, iq_norm, ik_norm, iqr, ikc, pooled,
                   a, a.p, true, g, tid, ntg, buf, sh);
}

// ---- QSA: a block's score = sum_heads relu(iq_h . pooled_b) / sqrt(ID)   (a simdgroup a block; ID = 128)
kernel void qsa_score(device const float *iqr [[buffer(0)]], device const float *pooled [[buffer(1)]],
                      device float *sc [[buffer(2)]], constant QsaArgs &a [[buffer(3)]],
                      uint gid [[simdgroup_index_in_threadgroup]], uint tgi [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    const uint b = tgi * nsg + gid;
    if (b >= a.nblk) return;
    device const float4 *pk = (device const float4 *) (pooled + (uint64_t) b * a.ID);
    const uint per = a.ID / 4;     // float4s a head
    float tot = 0.f;
    for (uint hh = 0; hh < a.IH; ++hh) {
        device const float4 *q = (device const float4 *) (iqr + hh * a.ID);
        float d = 0.f;
        for (uint i = lane; i < per; i += 32) d += dot(q[i], pk[i]);
        tot += max(simd_sum(d), 0.f);
    }
    if (lane == 0) sc[b] = tot / sqrt((float) a.ID);
}

// ---- QSA: block b is kept when fewer than budget blocks rank before it (higher score; ties: the lower block)
kernel void qsa_rank(device const float *sc [[buffer(0)]], device uint *sel [[buffer(1)]],
                     constant QsaArgs &a [[buffer(2)]], uint b [[thread_position_in_grid]]) {
    if (b >= a.nblk) return;
    const float s = sc[b];
    uint rank = 0;
    for (uint j = 0; j < a.nblk; ++j) {
        const float o = sc[j];
        rank += (o > s || (o == s && j < b)) ? 1u : 0u;
    }
    sel[b] = rank < a.budget ? 1u : 0u;
}

// ---- gated attention over the kept cells, one q head a threadgroup of 8 simdgroups (a simdgroup every 8th cell,
//      online softmax), merged in simdgroup order; out = o * sigmoid(gate).  D = 256: a lane holds 8 dims.
kernel void attn_decode(device const float *qr [[buffer(0)]], device const half *Kc [[buffer(1)]],
                        device const half *Vc [[buffer(2)]], device const uint *sel [[buffer(3)]],
                        device const float *qg [[buffer(4)]], device float *og [[buffer(5)]],
                        constant AttnArgs &a [[buffer(6)]], uint h [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    threadgroup float m_sh[32], l_sh[32];
    threadgroup float o_sh[8][256];
    const uint D = a.D, kvh = h / (a.H / a.KV);
    float q[8], o[8];
    for (int i = 0; i < 8; ++i) {
        q[i] = qr[h * D + lane * 8 + i];
        o[i] = 0.f;
    }
    float m = -INFINITY, l = 0.f;
    const uint sel_end = a.complete * a.G;
    for (uint cell = sg; cell < a.n; cell += nsg) {
        if (a.use_sel && cell < sel_end && sel[cell / a.G] == 0) continue;
        const uint64_t at = ((uint64_t) cell * a.KV + kvh) * D + lane * 8;
        float d = 0.f;
        for (int i = 0; i < 8; ++i) d += q[i] * (float) Kc[at + i];
        const float s = simd_sum(d) * a.scale;
        const float mn = max(m, s);
        const float corr = exp(m - mn), pe = exp(s - mn);
        l = l * corr + pe;
        for (int i = 0; i < 8; ++i) o[i] = o[i] * corr + pe * (float) Vc[at + i];
        m = mn;
    }
    for (int i = 0; i < 8; ++i) o_sh[sg][lane * 8 + i] = o[i];
    if (lane == 0) {
        m_sh[sg] = m;
        l_sh[sg] = l;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float M = -INFINITY;
    for (uint s = 0; s < nsg; ++s) M = max(M, m_sh[s]);
    float L = 0.f, O = 0.f;
    for (uint s = 0; s < nsg; ++s) {
        if (m_sh[s] == -INFINITY) continue;
        const float f = exp(m_sh[s] - M);
        L += l_sh[s] * f;
        O += o_sh[s][tid] * f;
    }
    og[h * D + tid] = O / L * sigm(qg[h * 2 * D + D + tid]);
}

// ---- step 2.5: qsa_rank with a simdgroup a block (the lanes split the other blocks; the count is exact, so the
//      result is qsa_rank's).  O(nblk^2) per query: replaced by qsa_select, kept as its test's reference
kernel void qsa_rank_sg(device const float *sc [[buffer(0)]], device uint *sel [[buffer(1)]],
                        constant QsaArgs &a [[buffer(2)]], uint gid [[simdgroup_index_in_threadgroup]],
                        uint tgi [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                        uint nsg [[simdgroups_per_threadgroup]]) {
    const uint b = tgi * nsg + gid;
    if (b >= a.nblk) return;
    const float s = sc[b];
    uint rank = 0;
    for (uint j = lane; j < a.nblk; j += 32) {
        const float o = sc[j];
        rank += (o > s || (o == s && j < b)) ? 1u : 0u;
    }
    rank = simd_sum(rank);
    if (lane == 0) sel[b] = rank < a.budget ? 1u : 0u;
}

// ---- step 2.5 (0d): qsa_rank's choice in O(nblk) per query, one threadgroup of 1024: the budget-th largest score by
//      its bits (32 passes of a count, from the top bit; the scores as uints in the floats' order, -0 as +0), then the
//      blocks above it and, of the blocks equal to it, the lowest-numbered ones still wanted (a prefix count in block
//      order, each thread a run of blocks).  The same blocks as qsa_rank / qsa_rank_sg (which count every pair).
static inline uint qsa_key(float s) {
    const uint u = as_type<uint>(s == 0.f ? 0.f : s);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
kernel void qsa_select(device const float *sc [[buffer(0)]], device uint *sel [[buffer(1)]],
                       constant QsaArgs &a [[buffer(2)]], uint tid [[thread_index_in_threadgroup]],
                       uint ntg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    threadgroup uint tot[32];
    const uint n = a.nblk;
    if (a.budget == 0 || a.budget >= n) {
        for (uint b = tid; b < n; b += ntg) sel[b] = a.budget ? 1u : 0u;
        return;
    }
    uint pre = 0, mask = 0, k = a.budget;   // k: how many still wanted among the keys with this prefix
    for (int bit = 31; bit >= 0; --bit) {
        const uint m = 1u << bit;
        uint c = 0;
        for (uint b = tid; b < n; b += ntg) {
            const uint key = qsa_key(sc[b]);
            c += ((key & mask) == pre && (key & m)) ? 1u : 0u;
        }
        c = simd_sum(c);
        if (lane == 0) tot[sg] = c;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint cnt = 0;
        for (uint i = 0; i < nsg; ++i) cnt += tot[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (cnt >= k) pre |= m;
        else k -= cnt;
        mask |= m;
    }
    // pre: the budget-th largest key; k (>= 1): the blocks equal to it to keep, the lowest-numbered
    const uint per = (n + ntg - 1) / ntg, b0 = min(tid * per, n), b1 = min(b0 + per, n);
    uint e = 0;
    for (uint b = b0; b < b1; ++b) e += qsa_key(sc[b]) == pre ? 1u : 0u;
    const uint ex = simd_prefix_exclusive_sum(e);
    if (lane == 31) tot[sg] = ex + e;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint at = ex;
    for (uint i = 0; i < sg; ++i) at += tot[i];
    for (uint b = b0; b < b1; ++b) {
        const uint key = qsa_key(sc[b]);
        uint s = key > pre ? 1u : 0u;
        if (key == pre) s = at++ < k ? 1u : 0u;
        sel[b] = s;
    }
}

// ---- step 2.5: the kept blocks in position order (one threadgroup of 1024: each thread a run of blocks, an exclusive
//      prefix count over the threads)
kernel void qsa_list(device const uint *sel [[buffer(0)]], device uint *list [[buffer(1)]],
                     constant QsaArgs &a [[buffer(2)]], uint tid [[thread_index_in_threadgroup]],
                     uint ntg [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint tot[32];
    const uint per = (a.nblk + ntg - 1) / ntg, b0 = min(tid * per, a.nblk), b1 = min(b0 + per, a.nblk);
    uint c = 0;
    for (uint b = b0; b < b1; ++b) c += sel[b];
    const uint ex = simd_prefix_exclusive_sum(c);
    if (lane == 31) tot[sg] = ex + c;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint base = 0;
    for (uint i = 0; i < sg; ++i) base += tot[i];
    uint at = base + ex;
    for (uint b = b0; b < b1; ++b)
        if (sel[b]) list[at++] = b;
}

// ---- step 2.5: split-K attention.  The kept cells in order: the listed blocks' cells, then the tail (the cells past
//      the complete blocks); without a list, cells 0..n-1.  Threadgroup (s, h) takes segment s of them as attn_decode
//      takes all (a simdgroup every 8th cell, merged in simdgroup order) and writes (m, l, o) unnormalized.
kernel void attn_split(device const float *qr [[buffer(0)]], device const half *Kc [[buffer(1)]],
                       device const half *Vc [[buffer(2)]], device const uint *list [[buffer(3)]],
                       device float *part_o [[buffer(4)]], device float *part_ml [[buffer(5)]],
                       constant AttnSplitArgs &a [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    threadgroup float m_sh[32], l_sh[32];
    threadgroup float o_sh[8][256];
    const uint s = tg.x, h = tg.y, D = a.D, kvh = h / (a.H / a.KV);
    const uint listed = a.use_sel ? a.nsel * a.G : 0u, tail0 = a.use_sel ? a.complete * a.G : 0u;
    const uint nc = listed + (a.n - tail0);
    const uint lo = (uint) ((uint64_t) s * nc / a.nseg), hi = (uint) ((uint64_t) (s + 1) * nc / a.nseg);
    float q[8], o[8];
    for (int i = 0; i < 8; ++i) {
        q[i] = qr[h * D + lane * 8 + i];
        o[i] = 0.f;
    }
    float m = -INFINITY, l = 0.f;
    for (uint j = lo + sg; j < hi; j += nsg) {
        const uint cell = j < listed ? list[j / a.G] * a.G + j % a.G : tail0 + (j - listed);
        const uint64_t at = ((uint64_t) cell * a.KV + kvh) * D + lane * 8;
        float d = 0.f;
        for (int i = 0; i < 8; ++i) d += q[i] * (float) Kc[at + i];
        const float sc = simd_sum(d) * a.scale;
        const float mn = max(m, sc);
        const float corr = exp(m - mn), pe = exp(sc - mn);
        l = l * corr + pe;
        for (int i = 0; i < 8; ++i) o[i] = o[i] * corr + pe * (float) Vc[at + i];
        m = mn;
    }
    for (int i = 0; i < 8; ++i) o_sh[sg][lane * 8 + i] = o[i];
    if (lane == 0) {
        m_sh[sg] = m;
        l_sh[sg] = l;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float M = -INFINITY;
    for (uint k = 0; k < nsg; ++k) M = max(M, m_sh[k]);
    float L = 0.f, O = 0.f;
    for (uint k = 0; k < nsg; ++k) {
        if (m_sh[k] == -INFINITY) continue;
        const float f = exp(m_sh[k] - M);
        L += l_sh[k] * f;
        O += o_sh[k][tid] * f;
    }
    const uint at = h * a.nseg + s;
    part_o[(uint64_t) at * D + tid] = O;
    if (tid == 0) {
        part_ml[at * 2] = M;
        part_ml[at * 2 + 1] = L;
    }
}

// ---- step 2.5: the segments merged in order, out = o * sigmoid(gate)  (a threadgroup a head, a thread a dim)
kernel void attn_merge(device const float *part_o [[buffer(0)]], device const float *part_ml [[buffer(1)]],
                       device const float *qg [[buffer(2)]], device float *og [[buffer(3)]],
                       constant AttnSplitArgs &a [[buffer(4)]], uint h [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]]) {
    const uint D = a.D;
    float M = -INFINITY;
    for (uint s = 0; s < a.nseg; ++s) M = max(M, part_ml[(h * a.nseg + s) * 2]);
    float L = 0.f, O = 0.f;
    for (uint s = 0; s < a.nseg; ++s) {
        const uint at = h * a.nseg + s;
        const float ms = part_ml[at * 2];
        if (ms == -INFINITY) continue;
        const float f = exp(ms - M);
        L += part_ml[at * 2 + 1] * f;
        O += part_o[(uint64_t) at * D + tid] * f;
    }
    og[h * D + tid] = O / L * sigm(qg[h * 2 * D + D + tid]);
}

// ---- MoE router: softmax over the experts, the top k (ties: the lower expert), renormalized
kernel void moe_topk(device const float *logits [[buffer(0)]], device int *ids [[buffer(1)]],
                     device float *wt [[buffer(2)]], constant TopkArgs &a [[buffer(3)]],
                     ushort tid [[thread_index_in_threadgroup]], ushort ntg [[threads_per_threadgroup]]) {
    threadgroup float sh[32], p_sh[256], wsel[16];
    threadgroup int isel[16];
    const float l = tid < a.n ? logits[tid] : -INFINITY;
    const float M = tg_max(l, sh, tid, ntg);
    const float e = tid < a.n ? exp(l - M) : 0.f;
    const float S = tg_sum(e, sh, tid, ntg);
    const float pr = e / S;
    if (tid < a.n) p_sh[tid] = pr;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < a.n) {
        uint rank = 0;
        for (uint j = 0; j < a.n; ++j) {
            const float pj = p_sh[j];
            rank += (pj > pr || (pj == pr && j < tid)) ? 1u : 0u;
        }
        if (rank < a.k) {
            isel[rank] = (int) tid;
            wsel[rank] = pr;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float sum = 0.f;
        for (uint r = 0; r < a.k; ++r) sum += wsel[r];
        for (uint r = 0; r < a.k; ++r) {
            ids[r] = isel[r];
            wt[r] = a.norm ? wsel[r] / sum : wsel[r];
        }
    }
}

// ---- moe_topk over 1024 threads: threads < 256 do moe_topk's softmax (the same sums), then 4 threads an expert
//      count the rank over a quarter of the experts each; the 4 counts (integers) are added.  The same bits.
static inline void moe_topk4_body(device const float *logits, device int *ids, device float *wt, constant TopkArgs &a,
                                  ushort tid, threadgroup float *sh, threadgroup float *wsel, threadgroup float4 *p4,
                                  threadgroup uint (*rk)[256], threadgroup int *isel) {
    threadgroup float *p_sh = (threadgroup float *) p4;
    const ushort e = tid & 255, q = tid >> 8;
    const float l = e < a.n ? logits[e] : -INFINITY;
    // tg_max / tg_sum over the first 256 threads (the other simdgroups compute the same values and do not write)
    float m = simd_max(l);
    if (q == 0 && tid % 32 == 0) sh[tid / 32] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float M = sh[0];
    for (ushort i = 1; i < 8; ++i) M = max(M, sh[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float ex = e < a.n ? exp(l - M) : 0.f;
    float s = simd_sum(ex);
    if (q == 0 && tid % 32 == 0) sh[tid / 32] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float S = 0.f;
    for (ushort i = 0; i < 8; ++i) S += sh[i];
    const float pr = ex / S;
    if (q == 0) p_sh[e] = e < a.n ? pr : -INFINITY;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint rank = 0;
    for (uint j = q * 16; j < q * 16 + 16; ++j) {
        const float4 pj = p4[j];
        const uint4 jj = uint4(4 * j) + uint4(0, 1, 2, 3);
        const bool4 gt = pj > pr || (pj == pr && jj < uint4(e));
        rank += (uint) gt.x + (uint) gt.y + (uint) gt.z + (uint) gt.w;
    }
    rk[q][e] = rank;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (q == 0 && e < a.n) {
        rank = rk[0][e] + rk[1][e] + rk[2][e] + rk[3][e];
        if (rank < a.k) {
            isel[rank] = (int) e;
            wsel[rank] = pr;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float sum = 0.f;
        for (uint r = 0; r < a.k; ++r) sum += wsel[r];
        for (uint r = 0; r < a.k; ++r) {
            ids[r] = isel[r];
            wt[r] = a.norm ? wsel[r] / sum : wsel[r];
        }
    }
}
kernel void moe_topk4(device const float *logits [[buffer(0)]], device int *ids [[buffer(1)]],
                      device float *wt [[buffer(2)]], constant TopkArgs &a [[buffer(3)]],
                      ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[8], wsel[16];
    threadgroup float4 p4[64];
    threadgroup uint rk[4][256];
    threadgroup int isel[16];
    moe_topk4_body(logits, ids, wt, a, tid, sh, wsel, p4, rk, isel);
}

// ---- a = silu(g) * u
kernel void swiglu(device const float *g [[buffer(0)]], device const float *u [[buffer(1)]],
                   device float *o [[buffer(2)]], constant uint &n [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i < n) o[i] = silu_f(g[i]) * u[i];
}

// ---- y = sum_r wt_r d_r + sigmoid(sg) d_shared;  R_c += inj_c y
kernel void moe_combine(device const float *d [[buffer(0)]], device const float *wt [[buffer(1)]],
                        device const float *sgr [[buffer(2)]], device float *R [[buffer(3)]],
                        device const float *inj [[buffer(4)]], constant CombineArgs &a [[buffer(5)]],
                        uint i [[thread_position_in_grid]]) {
    if (i >= a.E) return;
    float y = 0.f;
    for (uint r = 0; r < a.k; ++r) y += wt[r] * d[r * a.E + i];
    y += sigm(sgr[0]) * d[a.k * a.E + i];
    for (uint c = 0; c < a.hc; ++c) R[c * a.E + i] += inj[c] * y;
}

// ---- step 3b: the residual write a block leaves pending (R_c += inj_c y), then the per-stream RMSnorm; one
//      threadgroup a stream.  The same expressions as resid_add / moe_combine then rms_rows, so the bits are the same.
//      Strata の gr_norm2（残差への書き込みを次の norm まで遅らせて、そこで適用する）を参考.
kernel void hc_pre(device float *R [[buffer(0)]], device const float *w [[buffer(1)]], device float *xn [[buffer(2)]],
                   device const float *y [[buffer(3)]], device const float *inj [[buffer(4)]],
                   device const float *wt [[buffer(5)]], device const float *sgr [[buffer(6)]],
                   constant HcPreArgs &a [[buffer(7)]], uint c [[threadgroup_position_in_grid]],
                   ushort tid [[thread_index_in_threadgroup]], ushort ntg [[threads_per_threadgroup]]) {
    threadgroup float sh[32];
    device float *x = R + c * a.E;
    xn += c * a.E;
    w += c * a.E;
    float ss = 0.f;
    for (uint i = tid; i < a.E; i += ntg) {
        if (a.pend == 1) {
            x[i] += inj[c] * y[i];
        } else if (a.pend == 2) {
            float v = 0.f;
            for (uint r = 0; r < a.k; ++r) v += wt[r] * y[r * a.E + i];
            v += sigm(sgr[0]) * y[a.k * a.E + i];
            x[i] += inj[c] * v;
        }
        ss += x[i] * x[i];
    }
    ss = tg_sum(ss, sh, tid, ntg);
    const float sc = 1.0f / sqrt(ss / (float) a.E + a.eps);
    for (uint i = tid; i < a.E; i += ntg) xn[i] = x[i] * sc * w[i];
}

// ---- hc_pre with 1024 threads a stream: the pending write and the final scaling spread over 4x the threads, the
//      sum of squares in hc_pre's order (logical thread t < 256 adds i = t, t + 256, ... from threadgroup memory,
//      then the simdgroups 0..7 in order), so the bits are hc_pre's.  E <= 4096, ntg 1024.
static inline void hc_pre2_body(device float *R, device const float *w, device float *xn, device const float *y,
                                device const float *inj, device const float *wt, device const float *sgr,
                                constant HcPreArgs &a, uint c, ushort tid, ushort ntg, threadgroup float *xs,
                                threadgroup float *sh) {
    device float *x = R + c * a.E;
    xn += c * a.E;
    w += c * a.E;
    for (uint i = tid; i < a.E; i += ntg) {
        float xv = x[i];
        if (a.pend == 1) {
            xv += inj[c] * y[i];
            x[i] = xv;
        } else if (a.pend == 2) {
            float v = 0.f;
            for (uint r = 0; r < a.k; ++r) v += wt[r] * y[r * a.E + i];
            v += sigm(sgr[0]) * y[a.k * a.E + i];
            xv += inj[c] * v;
            x[i] = xv;
        }
        xs[i] = xv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 256) {
        float ss = 0.f;
        for (uint i = tid; i < a.E; i += 256) ss += xs[i] * xs[i];
        ss = simd_sum(ss);
        if (tid % 32 == 0) sh[tid / 32] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ss = 0.f;
    for (ushort s = 0; s < 8; ++s) ss += sh[s];
    const float sc = 1.0f / sqrt(ss / (float) a.E + a.eps);
    for (uint i = tid; i < a.E; i += ntg) xn[i] = xs[i] * sc * w[i];
}
kernel void hc_pre2(device float *R [[buffer(0)]], device const float *w [[buffer(1)]], device float *xn [[buffer(2)]],
                    device const float *y [[buffer(3)]], device const float *inj [[buffer(4)]],
                    device const float *wt [[buffer(5)]], device const float *sgr [[buffer(6)]],
                    constant HcPreArgs &a [[buffer(7)]], uint c [[threadgroup_position_in_grid]],
                    ushort tid [[thread_index_in_threadgroup]], ushort ntg [[threads_per_threadgroup]]) {
    threadgroup float xs[4096], sh[8];
    hc_pre2_body(R, w, xn, y, inj, wt, sgr, a, c, tid, ntg, xs, sh);
}

// ---- PLE: the token's n-gram hash rows (history before the start, or before an eos in the window, is eos),
//      dequantized from the IQ4_NL table: one head a threadgroup, a thread an element
// the table row of head hh at position p (integer math only)
static inline uint64_t ple_row(device const int *hist, constant PleGatherArgs &a, int p, uint hh) {
    uint64_t sh[4];
    for (uint s = 0; s < a.ngram; ++s) {
        const int src = p - (int) s;
        uint64_t v;
        if (src < 0) {
            v = a.eos;
        } else {
            v = (uint64_t) (uint) hist[src];
            for (int j = src; j < p; ++j)
                if ((uint) hist[j] == a.eos) { v = a.eos; break; }
        }
        sh[s] = v;
    }
    const uint n = hh / a.hpn + 2;
    uint64_t mixed = sh[0] * a.mult[0];
    for (uint j = 1; j < n; ++j) mixed ^= sh[j] * a.mult[j];
    return mixed % a.size[hh] + a.off[hh];
}
static inline void ple_gather_body(device const int *hist, device const uchar *tab, device float *emb,
                                   constant PleGatherArgs &a, int p, uint hh, ushort tid, ushort ntg) {
    device const uchar *r = tab + ple_row(hist, a, p, hh) * a.row_bytes;
    for (uint i = tid; i < 128; i += ntg) emb[hh * 128 + i] = dq_iq4nl(r, i);
}
// an MLX table (model_mlx.mm): the shards' 4-bit rows, groups of 32 with bf16 scale / bias in their own arrays,
// in up to 4 buffers; shards[s] = {buffer, weight, scales, biases offsets}
static inline void ple_gather_mlx_body(device const int *hist, device const uchar *t0, device float *emb,
                                       constant PleGatherArgs &a, device const uchar *t1, device const uchar *t2,
                                       device const uchar *t3, device const ulong *shards, constant PleMlxArgs &m,
                                       int p, uint hh, ushort tid, ushort ntg) {
    const uint64_t row = ple_row(hist, a, p, hh);
    const uint s = (uint) (row / m.shard_rows);
    const uint64_t lr = row % m.shard_rows;
    device const ulong *d = shards + 4 * s;
    device const uchar *t = d[0] == 0 ? t0 : d[0] == 1 ? t1 : d[0] == 2 ? t2 : t3;
    device const uchar *w = t + d[1] + lr * 64;
    // the scales / biases are bf16, read a byte at a time: a safetensors file's arrays may start at an odd byte
    device const uchar *sc = t + d[2] + lr * 8, *bi = t + d[3] + lr * 8;
    for (uint i = tid; i < 128; i += ntg) {
        const uint q = (w[i / 2] >> (4 * (i % 2))) & 15, g = 2 * (i / 32);
        const float s = bf16f((ushort) (sc[g] | (sc[g + 1] << 8))), b = bf16f((ushort) (bi[g] | (bi[g + 1] << 8)));
        emb[hh * 128 + i] = (s * (float) q + b) * m.wscale;
    }
}
kernel void ple_gather_mlx(device const int *hist [[buffer(0)]], device const uchar *t0 [[buffer(1)]],
                           device float *emb [[buffer(2)]], constant PleGatherArgs &a [[buffer(3)]],
                           device const uchar *t1 [[buffer(4)]], device const uchar *t2 [[buffer(5)]],
                           device const uchar *t3 [[buffer(6)]], device const ulong *shards [[buffer(7)]],
                           constant PleMlxArgs &m [[buffer(8)]], uint hh [[threadgroup_position_in_grid]],
                           ushort tid [[thread_index_in_threadgroup]], ushort ntg [[threads_per_threadgroup]]) {
    ple_gather_mlx_body(hist, t0, emb, a, t1, t2, t3, shards, m, (int) a.p, hh, tid, ntg);
}
kernel void ple_gather(device const int *hist [[buffer(0)]], device const uchar *tab [[buffer(1)]],
                       device float *emb [[buffer(2)]], constant PleGatherArgs &a [[buffer(3)]],
                       uint hh [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                       ushort ntg [[threads_per_threadgroup]]) {
    ple_gather_body(hist, tab, emb, a, (int) a.p, hh, tid, ntg);
}
// ABYSS_PLE=host: the row the host staged (metal/host/ple_host.cpp's ple_row picked it), the same dq_iq4nl
static inline void ple_staged_body(device const uchar *stage, device float *emb, constant PleStagedArgs &a, uint slot,
                                   uint hh, ushort tid, ushort ntg) {
    device const uchar *r = stage + ((uint64_t) slot * a.nh + hh) * a.row_bytes;
    for (uint i = tid; i < 128; i += ntg) emb[hh * 128 + i] = dq_iq4nl(r, i);
}
kernel void ple_gather_staged(device const uchar *stage [[buffer(1)]], device float *emb [[buffer(2)]],
                              constant PleStagedArgs &a [[buffer(3)]], uint hh [[threadgroup_position_in_grid]],
                              ushort tid [[thread_index_in_threadgroup]], ushort ntg [[threads_per_threadgroup]]) {
    ple_staged_body(stage, emb, a, a.slot, hh, tid, ntg);
}
// the tests' check of the host's ple_row (tests/kernels.mm): rows[i] = ple_row(hist, a, ps[i], hs[i]), a thread each
kernel void ple_rows(device const int *hist [[buffer(0)]], device const int *ps [[buffer(1)]],
                     device const uint *hs [[buffer(2)]], constant PleGatherArgs &a [[buffer(3)]],
                     device ulong *rows [[buffer(4)]], constant uint &n [[buffer(5)]],
                     uint i [[thread_position_in_grid]]) {
    if (i < n) rows[i] = ple_row(hist, a, ps[i], hs[i]);
}

// ---- PLE: key / query norms, the per-stream gate, the gated value, its norm into the history ring, the dilated
//      depthwise conv over the ring, R += gated + silu(conv).  One stream a threadgroup.
// the front of ple_mix (stream c): rv = R, gv = the gated value, nm = its norm (the ring's row); E / ntg elements
static inline void ple_mix_front(device const float *R, device const float *key, device const float *val,
                                 device const float *nk, device const float *nq, device const float *nc,
                                 constant PleMixArgs &a, uint c, ushort tid, ushort ntg, threadgroup float *sh,
                                 thread float *rv, thread float *gv, thread float *nm) {
    const uint E = a.E, base = c * E;
    const float invE = 1.0f / (float) E;
    // each thread: elements tid, tid + ntg, ... (E / ntg of them, <= 4)
    float kv[4], qn[4];
    const uint per = E / ntg;
    float kss = 0.f, rss = 0.f;
    for (uint e = 0; e < per; ++e) {
        const uint i = tid + e * ntg;
        kv[e] = key[base + i];
        rv[e] = R[base + i];
        kss += kv[e] * kv[e];
        rss += rv[e] * rv[e];
    }
    kss = tg_sum(kss, sh, tid, ntg);
    rss = tg_sum(rss, sh, tid, ntg);
    const float ks = 1.0f / sqrt(kss * invE + a.eps), rs = 1.0f / sqrt(rss * invE + a.eps);
    float dt = 0.f;
    for (uint e = 0; e < per; ++e) {
        const uint i = tid + e * ntg;
        const float kn = kv[e] * ks * nk[base + i];
        qn[e] = rv[e] * rs * nq[base + i];
        dt += kn * qn[e];
    }
    dt = tg_sum(dt, sh, tid, ntg);
    float gt = dt / sqrt((float) E);
    gt = sign(gt) * sqrt(max(fabs(gt), 1e-6f));
    const float sgt = sigm(gt);
    float gss = 0.f;
    for (uint e = 0; e < per; ++e) {
        gv[e] = sgt * val[tid + e * ntg];
        gss += gv[e] * gv[e];
    }
    gss = tg_sum(gss, sh, tid, ntg);
    const float gs = 1.0f / sqrt(gss * invE + a.eps);
    for (uint e = 0; e < per; ++e) nm[e] = gv[e] * gs * nc[base + tid + e * ntg];
}
kernel void ple_mix(device float *R [[buffer(0)]], device const float *key [[buffer(1)]],
                    device const float *val [[buffer(2)]], device const float *nk [[buffer(3)]],
                    device const float *nq [[buffer(4)]], device const float *nc [[buffer(5)]],
                    device const half *convw [[buffer(6)]], device float *ring [[buffer(7)]],
                    constant PleMixArgs &a [[buffer(8)]], uint c [[threadgroup_position_in_grid]],
                    ushort tid [[thread_index_in_threadgroup]], ushort ntg [[threads_per_threadgroup]]) {
    threadgroup float sh[32];
    const uint E = a.E, HE = a.hc * E, base = c * E, per = E / ntg;
    float rv[4], gv[4], nm[4];
    ple_mix_front(R, key, val, nk, nq, nc, a, c, tid, ntg, sh, rv, gv, nm);
    const uint p = a.p;
    for (uint e = 0; e < per; ++e) {
        const uint i = tid + e * ntg, ch = base + i;
        const float normed = nm[e];
        ring[(uint64_t) (p % a.ring) * HE + ch] = normed;
        float conv = 0.f;
        for (uint k = 0; k < a.kconv; ++k) {
            const uint back = (a.kconv - 1 - k) * a.dil;
            if (p < back) continue;
            const float hv = back == 0 ? normed : ring[(uint64_t) ((p - back) % a.ring) * HE + ch];
            conv += (float) convw[ch * a.kconv + k] * hv;
        }
        R[ch] = rv[e] + gv[e] + silu_f(conv);
    }
}

// ---- argmax over the logits: per-chunk partials, then the final pick (ties: the lower id; NaN never wins).
//      The final writes the token to out[0] and, past the prompt, to hist[p + 1] (the next step's input).
static inline bool better(float v, uint i, float bv, uint bi) { return v > bv || (v == bv && i < bi); }

kernel void argmax_part(device const float *x [[buffer(0)]], device float *pv [[buffer(1)]],
                        device uint *pi [[buffer(2)]], constant ArgmaxArgs &a [[buffer(3)]],
                        uint part [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                        ushort ntg [[threads_per_threadgroup]]) {
    threadgroup float sv[1024];
    threadgroup uint si[1024];
    const uint lo = part * a.chunk, hi = min(lo + a.chunk, a.n);
    float bv = -INFINITY;
    uint bi = 0xffffffffu;
    for (uint i = lo + tid; i < hi; i += ntg) {
        const float v = x[i];
        if (better(v, i, bv, bi)) { bv = v; bi = i; }
    }
    sv[tid] = bv;
    si[tid] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = ntg / 2; s > 0; s >>= 1) {
        if (tid < s && better(sv[tid + s], si[tid + s], sv[tid], si[tid])) {
            sv[tid] = sv[tid + s];
            si[tid] = si[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        pv[part] = sv[0];
        pi[part] = si[0];
    }
}

kernel void argmax_final(device const float *pv [[buffer(0)]], device const uint *pi [[buffer(1)]],
                         device int *hist [[buffer(2)]], device int *out [[buffer(3)]],
                         constant ArgmaxArgs &a [[buffer(4)]], uint tid [[thread_position_in_grid]]) {
    if (tid != 0) return;
    float bv = -INFINITY;
    uint bi = 0xffffffffu;
    for (uint k = 0; k < a.nparts; ++k)
        if (better(pv[k], pi[k], bv, bi)) { bv = pv[k]; bi = pi[k]; }
    if (bi == 0xffffffffu) bi = 0;
    out[0] = (int) bi;
    if (a.write_hist) hist[a.p + 1] = (int) bi;
}

// ABYSS_SKIP (timing only): stands in for a skipped dispatch; reads and writes nothing
kernel void nop() {}

// ---- MTP: y = x (n floats; the trunk's final residual kept for the draft block)
kernel void copy_f32(device const float *x [[buffer(0)]], device float *y [[buffer(1)]], constant uint &n [[buffer(2)]],
                     uint i [[thread_position_in_grid]]) {
    if (i < n) y[i] = x[i];
}

// ---- MTP 段 4 (ABYSS_MTP_EIDS, measurement only): y = x (n uint32, the experts chosen by moe_topk)
// ABYSS_ACT_MAX (measurement only): out = max(out, max |x|) over ncol columns of n floats, cs apart (float bits as
// uint: for x >= 0 the order is the same; a NaN / inf counts as inf).  A threadgroup a column.
kernel void absmax_acc(device const float *x [[buffer(0)]], constant uint3 &a [[buffer(1)]],
                       device atomic_uint *out [[buffer(2)]], uint c [[threadgroup_position_in_grid]],
                       uint t [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    float m = 0.f;
    for (uint i = t; i < a.x; i += 256) {
        const float v = fabs(x[(uint64_t) c * a.y + i]);
        m = isfinite(v) ? max(m, v) : INFINITY;
    }
    m = simd_max(m);
    if (lane == 0) atomic_fetch_max_explicit(out, as_type<uint>(m), memory_order_relaxed);
}

kernel void copy_u32(device const uint *x [[buffer(0)]], device uint *y [[buffer(1)]], constant uint &n [[buffer(2)]],
                     uint i [[thread_position_in_grid]]) {
    if (i < n) y[i] = x[i];
}

// ---- MTP: the eh_proj input, a row a stream c: [en | hn_c] (en: E floats, hn: hc x E; a.E, a.hc)
kernel void mtp_cat(device const float *en [[buffer(0)]], device const float *hn [[buffer(1)]],
                    device float *cat [[buffer(2)]], constant HcArgs &a [[buffer(3)]],
                    uint i [[thread_position_in_grid]]) {
    const uint E = a.E;
    if (i >= a.hc * 2 * E) return;
    const uint c = i / (2 * E), j = i % (2 * E);
    cat[i] = j < E ? en[j] : hn[c * E + (j - E)];
}

// ---- MTP 段 5: the union of the experts nc columns chose (eid: column c's top-k at c a.cs).  A table over the
//      experts holds each one's slots (4 bits a column, 15 = not chosen; a column's experts are distinct, so the
//      atomic AND of each (column, slot) touches its own 4 bits); then the chosen experts, in expert order, by a prefix
//      sum over the simdgroups.  256 threads, n_exp <= 256, nc k <= MOE_UMAX, nc <= 8.
kernel void moe_union(device const int *eid [[buffer(0)]], device uint *un [[buffer(1)]],
                      constant UnionArgs &a [[buffer(2)]], ushort t [[thread_index_in_threadgroup]],
                      ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint tbl[256];
    threadgroup uint ssum[8];
    atomic_store_explicit(&tbl[t], 0xFFFFFFFFu, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < a.nc * a.k) {
        const uint c = t / a.k, j = t % a.k;
        const uint e = (uint) eid[c * a.cs + j];
        atomic_fetch_and_explicit(&tbl[e], ~(0xFu << (4 * c)) | (j << (4 * c)), memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint v = t < a.n_exp ? atomic_load_explicit(&tbl[t], memory_order_relaxed) : 0xFFFFFFFFu;
    const uint f = v != 0xFFFFFFFFu ? 1u : 0u;
    const uint p = simd_prefix_exclusive_sum(f);
    const uint tot = simd_sum(f);
    if (lane == 0) ssum[sg] = tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint off = 0, all = 0;
    for (ushort s = 0; s < 8; ++s) {
        if (s < sg) off += ssum[s];
        all += ssum[s];
    }
    if (f) {
        un[1 + off + p] = t;
        un[1 + MOE_UMAX + off + p] = v;
    }
    if (t == 0) un[0] = all;
}

// bench only (--bench-exp): the routed experts' weight bytes read with uint4 loads and nothing else (the read
// ceiling for the expert GEMVs: the same matrices, ids[tg.y], no dequant).  a.K: uint4s a matrix; a.M: uint4s a
// threadgroup; a.w_bstride: bytes between matrices
kernel void read_ids(device const uint4 *W [[buffer(0)]], device uint *out [[buffer(2)]], constant GemvArgs &a [[buffer(3)]],
                     device const int32_t *ids [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                     uint2 tid [[thread_position_in_threadgroup]], uint2 ntg [[threads_per_threadgroup]]) {
    const uint ti = tid.x, nt = ntg.x;
    device const uint4 *w = W + (uint64_t) ids[tg.y] * (a.w_bstride / 16) + (uint64_t) tg.x * a.M;
    uint4 s = 0;
    for (uint i = ti; i < a.M && tg.x * a.M + i < a.K; i += nt) s ^= w[i];
    const uint r = s.x ^ s.y ^ s.z ^ s.w;
    if (r == 0x12345678u) out[0] = r;
}

// ================================================================================================================
// G1 (prefill as GEMM, docs/metal/PREFILL_GEMM.ja.md): T token columns in one dispatch (grid.y = the token), the
// same expressions as the one-token kernels above, so a column's bits are the one-token kernel's.  TokArgs at 20.

// s: R
kernel void embed_iq4nl_t(device const uchar *W [[buffer(0)]], device const int *hist [[buffer(1)]],
                          device float *R [[buffer(2)]], constant EmbedArgs &a [[buffer(3)]],
                          constant TokArgs &t [[buffer(20)]], uint2 gid [[thread_position_in_grid]]) {
    const uint i = gid.x, tok = gid.y;
    if (i >= a.E) return;
    R += (uint64_t) tok * t.s[0];
    const int id = hist[t.p0 + tok];
    const float v = dq_iq4nl(W + (uint64_t) id * a.row_bytes, i);
    for (uint c = 0; c < a.hc; ++c) R[c * a.E + i] = v;
}

kernel void embed_a8g64_t(device const uchar *W [[buffer(0)]], device const int *hist [[buffer(1)]],
                          device float *R [[buffer(2)]], constant EmbedArgs &a [[buffer(3)]],
                          constant TokArgs &t [[buffer(20)]], uint2 gid [[thread_position_in_grid]]) {
    const uint i = gid.x, tok = gid.y;
    if (i >= a.E) return;
    R += (uint64_t) tok * t.s[0];
    device const uchar *b = W + (uint64_t) hist[t.p0 + tok] * a.row_bytes + (i / 64) * 68;
    const float v = bf16f(*(device const ushort *) b) * (float) b[4 + i % 64] + bf16f(*(device const ushort *) (b + 2));
    for (uint c = 0; c < a.hc; ++c) R[c * a.E + i] = v;
}

// s: t, lo, inj
kernel void hc_lo_t(device const float *tt [[buffer(0)]], device float *lo [[buffer(1)]], device float *inj [[buffer(2)]],
                    constant HcArgs &a [[buffer(3)]], constant TokArgs &t [[buffer(20)]],
                    uint2 gid [[thread_position_in_grid]]) {
    const uint i = gid.x, tok = gid.y;
    tt += (uint64_t) tok * t.s[0];
    lo += (uint64_t) tok * t.s[1];
    inj += (uint64_t) tok * t.s[2];
    const float hc = (float) a.hc;
    if (i < a.nlo) lo[i] = silu_f(tt[i] / hc);
    if (a.has_inject && i < a.hc) inj[i] = 2.0f * sigm(tt[a.nlo + i] / hc);
}

// s: u, xn, x
kernel void hc_combine_t(device const float *u [[buffer(0)]], device const float *xn [[buffer(1)]],
                         device float *x [[buffer(2)]], constant HcArgs &a [[buffer(3)]],
                         constant TokArgs &t [[buffer(20)]], uint2 gid [[thread_position_in_grid]]) {
    const uint i = gid.x, tok = gid.y;
    if (i >= a.E) return;
    u += (uint64_t) tok * t.s[0];
    xn += (uint64_t) tok * t.s[1];
    x += (uint64_t) tok * t.s[2];
    float s = 0.f;
    for (uint c = 0; c < a.hc; ++c) s += sigm(u[c * a.E + i]) * xn[c * a.E + i];
    x[i] = s / (float) a.hc;
}

// s: g, u, o (n elements a column)
kernel void swiglu_t(device const float *g [[buffer(0)]], device const float *u [[buffer(1)]],
                     device float *o [[buffer(2)]], constant TokArgs &t [[buffer(20)]],
                     uint2 gid [[thread_position_in_grid]]) {
    const uint i = gid.x, tok = gid.y;
    if (i < t.n) o[(uint64_t) tok * t.s[2] + i] = silu_f(g[(uint64_t) tok * t.s[0] + i]) * u[(uint64_t) tok * t.s[1] + i];
}

// s: d, wt, sgr, R, inj
kernel void moe_combine_t(device const float *d [[buffer(0)]], device const float *wt [[buffer(1)]],
                          device const float *sgr [[buffer(2)]], device float *R [[buffer(3)]],
                          device const float *inj [[buffer(4)]], constant CombineArgs &a [[buffer(5)]],
                          constant TokArgs &t [[buffer(20)]], uint2 gid [[thread_position_in_grid]]) {
    const uint i = gid.x, tok = gid.y;
    if (i >= a.E) return;
    d += (uint64_t) tok * t.s[0];
    wt += (uint64_t) tok * t.s[1];
    sgr += (uint64_t) tok * t.s[2];
    R += (uint64_t) tok * t.s[3];
    inj += (uint64_t) tok * t.s[4];
    float y = 0.f;
    for (uint r = 0; r < a.k; ++r) y += wt[r] * d[r * a.E + i];
    y += sigm(sgr[0]) * d[a.k * a.E + i];
    for (uint c = 0; c < a.hc; ++c) R[c * a.E + i] += inj[c] * y;
}

// s: R, xn, y, inj, wt, sgr   (threadgroup (stream, token))
kernel void hc_pre2_t(device float *R [[buffer(0)]], device const float *w [[buffer(1)]], device float *xn [[buffer(2)]],
                      device const float *y [[buffer(3)]], device const float *inj [[buffer(4)]],
                      device const float *wt [[buffer(5)]], device const float *sgr [[buffer(6)]],
                      constant HcPreArgs &a [[buffer(7)]], constant TokArgs &t [[buffer(20)]],
                      uint2 tg [[threadgroup_position_in_grid]], uint2 tid2 [[thread_position_in_threadgroup]],
                      uint2 ntg2 [[threads_per_threadgroup]]) {
    const ushort tid = (ushort) tid2.x, ntg = (ushort) ntg2.x;
    threadgroup float xs[4096], sh[8];
    const uint64_t tok = tg.y;
    hc_pre2_body(R + tok * t.s[0], w, xn + tok * t.s[1], y + tok * t.s[2], inj + tok * t.s[3], wt + tok * t.s[4],
                 sgr + tok * t.s[5], a, tg.x, tid, ntg, xs, sh);
}

// s: logits, ids, wt   (moe_topk4's code, a threadgroup a token)
kernel void moe_topk4_t(device const float *logits [[buffer(0)]], device int *ids [[buffer(1)]],
                        device float *wt [[buffer(2)]], constant TopkArgs &a [[buffer(3)]],
                        constant TokArgs &t [[buffer(20)]], uint2 tg [[threadgroup_position_in_grid]],
                        uint2 tid2 [[thread_position_in_threadgroup]]) {
    const ushort tid = (ushort) tid2.x;
    threadgroup float sh[8], wsel[16];
    threadgroup float4 p4[64];
    threadgroup uint rk[4][256];
    threadgroup int isel[16];
    const uint64_t tok = tg.y;
    moe_topk4_body(logits + tok * t.s[0], ids + tok * t.s[1], wt + tok * t.s[2], a, tid, sh, wsel, p4, rk, isel);
}

// s: emb   (threadgroup (head, token); position p0 + token)
kernel void ple_gather_t(device const int *hist [[buffer(0)]], device const uchar *tab [[buffer(1)]],
                         device float *emb [[buffer(2)]], constant PleGatherArgs &a [[buffer(3)]],
                         constant TokArgs &t [[buffer(20)]], uint2 tg [[threadgroup_position_in_grid]],
                         uint2 tid2 [[thread_position_in_threadgroup]], uint2 ntg2 [[threads_per_threadgroup]]) {
    const ushort tid = (ushort) tid2.x, ntg = (ushort) ntg2.x;
    ple_gather_body(hist, tab, emb + (uint64_t) tg.y * t.s[0], a, (int) (t.p0 + tg.y), tg.x, tid, ntg);
}

// s: emb   (threadgroup (head, token); position p0 + token at slot (slot + token) % ring)
kernel void ple_gather_staged_t(device const uchar *stage [[buffer(1)]], device float *emb [[buffer(2)]],
                                constant PleStagedArgs &a [[buffer(3)]], constant TokArgs &t [[buffer(20)]],
                                uint2 tg [[threadgroup_position_in_grid]], uint2 tid2 [[thread_position_in_threadgroup]],
                                uint2 ntg2 [[threads_per_threadgroup]]) {
    const ushort tid = (ushort) tid2.x, ntg = (ushort) ntg2.x;
    ple_staged_body(stage, emb + (uint64_t) tg.y * t.s[0], a, (a.slot + tg.y) % a.ring, tg.x, tid, ntg);
}

kernel void ple_gather_mlx_t(device const int *hist [[buffer(0)]], device const uchar *t0 [[buffer(1)]],
                             device float *emb [[buffer(2)]], constant PleGatherArgs &a [[buffer(3)]],
                             device const uchar *t1 [[buffer(4)]], device const uchar *t2 [[buffer(5)]],
                             device const uchar *t3 [[buffer(6)]], device const ulong *shards [[buffer(7)]],
                             constant PleMlxArgs &m [[buffer(8)]], constant TokArgs &t [[buffer(20)]],
                             uint2 tg [[threadgroup_position_in_grid]], uint2 tid2 [[thread_position_in_threadgroup]],
                             uint2 ntg2 [[threads_per_threadgroup]]) {
    ple_gather_mlx_body(hist, t0, emb + (uint64_t) tg.y * t.s[0], a, t1, t2, t3, shards, m, (int) (t.p0 + tg.y), tg.x,
                        (ushort) tid2.x, (ushort) ntg2.x);
}

// s: qg, kraw, vraw, qr, iqraw, ikraw, iqr   (threadgroup (as attn_prep's, token); position p0 + token).  The
// indexer's pooled rows are not written here: pool_ub writes them after every row of the ubatch is in ikc.
kernel void attn_prep_t(device const float *qg [[buffer(0)]], device const float *kraw [[buffer(1)]],
                        device const float *vraw [[buffer(2)]], device const float *q_norm [[buffer(3)]],
                        device const float *k_norm [[buffer(4)]], device const float2 *rope [[buffer(5)]],
                        device float *qr [[buffer(6)]], device half *Kc [[buffer(7)]], device half *Vc [[buffer(8)]],
                        device const float *iqraw [[buffer(9)]], device const float *ikraw [[buffer(10)]],
                        device const float *iq_norm [[buffer(11)]], device const float *ik_norm [[buffer(12)]],
                        device float *iqr [[buffer(13)]], device float *ikc [[buffer(14)]],
                        device float *pooled [[buffer(15)]], constant AttnPrepArgs &a [[buffer(16)]],
                        constant TokArgs &t [[buffer(20)]], uint2 tg [[threadgroup_position_in_grid]],
                        uint2 tid2 [[thread_position_in_threadgroup]], uint2 ntg2 [[threads_per_threadgroup]]) {
    const ushort tid = (ushort) tid2.x, ntg = (ushort) ntg2.x;
    threadgroup float buf[256], sh[32];
    const uint64_t tok = tg.y;
    attn_prep_body(qg + tok * t.s[0], kraw + tok * t.s[1], vraw + tok * t.s[2], q_norm, k_norm, rope,
                   qr + tok * t.s[3], Kc, Vc, iqraw + tok * t.s[4], ikraw + tok * t.s[5], iq_norm, ik_norm,
                   iqr + tok * t.s[6], ikc, pooled, a, t.p0 + (uint) tok, false, tg.x, tid, ntg, buf, sh);
}

// the indexer's pooled rows of the blocks that close in [p0, p0 + T): block b = p0 / G + threadgroup; the sum in
// attn_prep's order (ikc rows bG .. bG + G - 2, then row bG + G - 1, which attn_prep_t wrote from ikraw's value)
kernel void pool_ub(device const float2 *rope [[buffer(5)]], device const float *ik_norm [[buffer(12)]],
                    device float *ikc [[buffer(14)]], device float *pooled [[buffer(15)]],
                    constant AttnPrepArgs &a [[buffer(16)]], constant TokArgs &t [[buffer(20)]],
                    uint bt [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                    ushort ntg [[threads_per_threadgroup]]) {
    threadgroup float buf[256], sh[32];
    const uint b = t.p0 / a.G + bt;
    const float v = tid < a.ID ? ikc[(uint64_t) (b * a.G + a.G - 1) * a.ID + tid] : 0.f;
    pool_body(rope, ik_norm, ikc, pooled, a, b, v, tid, ntg, buf, sh);
}

// GDN over T tokens in order (gdn_t<4>'s code a token; the state m stays in registers between tokens): the conv
// window from the previous conv state (or zeros at position 0) and the T columns of qkvz.  Reads the states of
// p0 - 1 (M_prev, cst_prev) and writes the ssm state of p0 + T - 1 (M_new; may be M_prev's buffer: a thread reads
// its own float4s once, first, and writes them once, last).  The conv state is gdn_conv_save's.
// s: qkvz, ba, y.  ggml の kernel_gated_delta_net を参考.
kernel void gdn_seq(device const float *conv_w [[buffer(0)]], device const float *qkvz [[buffer(1)]],
                    device const float *ba [[buffer(2)]], device const float *ssm_a [[buffer(3)]],
                    device const float *dt_bias [[buffer(4)]], device const float *ssm_norm [[buffer(5)]],
                    device const float4 *M_prev [[buffer(6)]], device float4 *M_new [[buffer(7)]],
                    device float *y [[buffer(8)]], constant GdnArgs &a [[buffer(9)]],
                    device const float *cst_prev [[buffer(10)]], constant TokArgs &t [[buffer(20)]],
                    uint j [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    constexpr uint S = 128, NC = 4, NSG = S / NC;
    threadgroup float4 qs[S / 4], ks[S / 4];
    threadgroup float vs[S], red[NSG];
    const uint kh = j % a.HK;
    const uint part = tid / S, cc = tid % S;
    const uint ch = part == 0 ? kh * S + cc : part == 1 ? a.HK * S + kh * S + cc : 2 * a.HK * S + j * S + cc;
    float win[4], cw[4];
    if (part < 3) {
        for (uint k = 0; k < 3; ++k) win[k] = a.first ? 0.f : cst_prev[k * a.C + ch];
        for (uint k = 0; k < 4; ++k) cw[k] = conv_w[ch * 4 + k];
    }
    const float ssa = ssm_a[j], dtb = dt_bias[j];
    const uint64_t base = (uint64_t) j * S * (S / 4);
    float4 m[NC];
    for (uint r = 0; r < NC; ++r) {
        const uint64_t at = base + (uint64_t) (sg * NC + r) * (S / 4) + lane;
        m[r] = a.first ? float4(0.f) : M_prev[at];
    }
    for (uint tok = 0; tok < t.T; ++tok) {
        device const float *qz = qkvz + (uint64_t) tok * t.s[0];
        device const float *bt = ba + (uint64_t) tok * t.s[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);   // qs, ks, vs, red of the token before
        float val = 0.f;
        if (part < 3) {   // gdn_conv1's expressions
            win[3] = qz[ch];
            float s = 0.f;
            for (uint k = 0; k < 4; ++k) s += cw[k] * win[k];
            val = silu_f(s);
            for (uint k = 0; k < 3; ++k) win[k] = win[k + 1];
        }
        const float sq = simd_sum(val * val);
        if (lane == 0 && sg < 8) red[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (part < 2) {
            const uint b = part * (S / 32);
            float ss = 0.f;
            for (uint s = 0; s < S / 32; ++s) ss += red[b + s];
            const float x = part == 0 ? val / sqrt(ss + 1e-6f) / sqrt((float) S) : val / sqrt(ss + 1e-6f);
            threadgroup float *dst = part == 0 ? (threadgroup float *) qs : (threadgroup float *) ks;
            dst[cc] = x;
        } else if (part == 2) {
            vs[cc] = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float beta = sigm(bt[j]);
        const float g = ssa * softplus_f(bt[a.HV + j] + dtb);
        const float eg = exp(g);
        const float4 q4 = qs[lane], k4 = ks[lane];
        const bool zero = a.first && tok == 0;
        float o[NC];
        float oss = 0.f;
        for (uint r = 0; r < NC; ++r) {
            const uint c = sg * NC + r;
            float4 mm = zero ? float4(0.f) : m[r] * eg;
            const float kS = simd_sum(dot(mm, k4));
            const float delta = (vs[c] - kS) * beta;
            mm += k4 * delta;
            m[r] = mm;
            o[r] = simd_sum(dot(mm, q4));
            oss += o[r] * o[r];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);   // red is reused
        if (lane == 0) red[sg] = oss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.f;
        for (uint s = 0; s < NSG; ++s) tot += red[s];
        const float sc = 1.0f / sqrt(tot / (float) S + a.eps);
        if (lane < NC) {
            float ov = o[0];
            for (uint r = 1; r < NC; ++r) ov = lane == (ushort) r ? o[r] : ov;
            const uint c = sg * NC + lane;
            y[(uint64_t) tok * t.s[2] + j * S + c] = ov * sc * ssm_norm[c] * sigm(qz[a.C + j * S + c]);
        }
    }
    for (uint r = 0; r < NC; ++r) M_new[base + (uint64_t) (sg * NC + r) * (S / 4) + lane] = m[r];
}

// the conv state after T tokens: the last 3 of (the state of p0 - 1 (zeros at position 0), x_0 .. x_T-1); a thread
// a channel, reading before writing (end may be prev's buffer).  s: qkvz
kernel void gdn_conv_save(device const float *qkvz [[buffer(1)]], device const float *prev [[buffer(10)]],
                          device float *end [[buffer(11)]], constant GdnArgs &a [[buffer(9)]],
                          constant TokArgs &t [[buffer(20)]], uint ch [[thread_position_in_grid]]) {
    if (ch >= a.C) return;
    float v[3];
    for (uint k = 0; k < 3; ++k) {
        const int i = (int) t.T - 3 + (int) k;   // index into x; < 0: the old state's element 3 + i
        v[k] = i >= 0 ? qkvz[(uint64_t) i * t.s[0] + ch] : (a.first ? 0.f : prev[(uint) (3 + i) * a.C + ch]);
    }
    for (uint k = 0; k < 3; ++k) end[k * a.C + ch] = v[k];
}
