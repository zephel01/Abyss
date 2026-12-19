// src/core/nemochonk_carve.hpp - NemoChonk's scratch layouts (nemochonk_fast_path.cu's token path and drafter,
// dsv4_verify.cu's verify window): the offsets, in floats, into Glm5Model::nc_buf_ / nc_mt_.
#pragma once
#include "strata/core/glm_model.hpp"

#include <cstddef>

namespace strata::core::nccarve {

inline size_t al4(size_t floats) { return (floats + 63u) & ~(size_t) 63u; }   // (256-byte steps)
inline size_t q8f(size_t n) { return (n + 31) / 32 * 9; }                     // a q8_1 row of n values, in floats (36 B a block)

// the scratch: the GDP's beta / alpha logits | the MoE shortcut read and its q8_1 | the latent and its q8_1 | the routed
// sum, its norm and that norm's q8_1 | the shared expert's hidden and its q8_1
struct NcCarve {
    size_t beta, alpha, sc, scq, lat, latq, yl, ylr, ylq, sh, shq, kraw, iq, iw, qn, qnq, total;
};
inline NcCarve nc_carve(const Glm5Geometry& g) {
    NcCarve c{};
    size_t at = 0;
    const auto take = [&](size_t f) { const size_t o = at; at += al4(f); return o; };
    const size_t E = (size_t) g.n_embd, X = (size_t) g.exp_dim(), FS = (size_t) g.n_ff_shexp;
    c.beta = take((size_t) g.nc_gdp_heads * g.nc_gdp_steps);
    c.alpha = take((size_t) g.nc_gdp_heads);
    c.sc = take(E);
    c.scq = take(q8f(E));
    c.lat = take(X);
    c.latq = take(q8f(X));
    c.yl = take(X);
    c.ylr = take(X);
    c.ylq = take(q8f(X));
    c.sh = take(FS);
    c.shq = take(q8f(FS));
    // the DSA indexer: the key's raw projection, the query heads, their weights, the query's LayerNorm and its q8_1
    c.kraw = take((size_t) g.idx_key);
    c.iq = take((size_t) g.idx_heads * g.idx_key);
    c.iw = take((size_t) g.idx_heads);
    c.qn = take(E);
    c.qnq = take(q8f(E));
    c.total = at;
    return c;
}

// the drafter's rows / the window's scratch, kVerifyMax columns of each: [rms(e) | rms(h)] and its q8_1 | the indexer
// keys' raw projections | the MoE shortcut reads and their q8_1 | the latents, their q8_1 and the routed sums | the
// shared expert's hidden and its q8_1 | the dense FFN's hidden and its q8_1
struct NcMtCarve {
    size_t cat, catq, kraw, sc, scq, lat, latq, yl, sh, shq, dg, dgq, total;
};
inline NcMtCarve nc_mt_carve(const Glm5Geometry& g, size_t TM) {
    NcMtCarve c{};
    size_t at = 0;
    const auto take = [&](size_t f) { const size_t o = at; at += al4(f); return o; };
    const size_t E = (size_t) g.n_embd, X = (size_t) g.exp_dim(), FS = (size_t) g.n_ff_shexp, FD = (size_t) g.n_ff_dense;
    c.cat = take(TM * 2 * E);
    c.catq = take(TM * q8f(2 * E));
    c.kraw = take(TM * (size_t) g.idx_key);
    c.sc = take(TM * E);
    c.scq = take(TM * q8f(E));
    c.lat = take(TM * X);
    c.latq = take(TM * q8f(X));
    c.yl = take(TM * X);
    c.sh = take(TM * FS);
    c.shq = take(TM * q8f(FS));
    c.dg = take(TM * FD);
    c.dgq = take(TM * q8f(FD));
    c.total = at;
    return c;
}

}  // namespace strata::core::nccarve
