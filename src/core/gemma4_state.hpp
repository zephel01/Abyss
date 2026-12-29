// src/core/gemma4_state.hpp - Gemma 4 26B-A4B's fast-path state (FastState::gem4), shared by the token path
// (gemma4_fast_path.cu), the drafter (gemma4_mtp.cu) and the verify window (dsv4_verify.cu).
#pragma once

#include "strata/core/glm_model.hpp"
#include "strata/kernels/gemma4_fast.hpp"

#include <cstdint>
#include <cuda_runtime.h>
#include <string>
#include <vector>

/// (glm_model.cu) the pack's GGUF shard names, relative to the pack folder's parent
bool pack_shard_names(const std::string& pack_dir, std::vector<std::string>& shard_names, std::string& err);

namespace strata::core {

// gemma4's per-layer weights beyond FastState::Layer's, its scratch and RoPE tables (FastState::gem4)
struct Gem4 {
    struct L {
        const float *post1 = nullptr, *pre2 = nullptr, *post2 = nullptr, *postf = nullptr, *rsc = nullptr, *lsc = nullptr;
        bool v_is_k = false;
        int hd = 0, kv = 0;
    };
    std::vector<L> l;
    std::vector<void*> owned;
    float *qraw = nullptr, *kraw = nullptr, *vraw = nullptr, *qr = nullptr, *ao = nullptr, *d1 = nullptr, *d2 = nullptr,
          *rx = nullptr, *att = nullptr;
    void* aoq = nullptr;
    double *freq = nullptr, *freq_swa = nullptr;
    float2 *cs = nullptr, *cs_swa = nullptr;
    int first = -1, first_swa = -1;   // the token's first layer of each kind (writes its RoPE table)
    size_t att_floats = 0;
    // an image's run [p0, p1] read as one span: its tokens' residuals R [n][E] (final after the span), their rotated
    // queries Q [n][H * hd] of the layer at hand, a window layer's K / V rows in position order (the window before the
    // run, then the run), the attention scratch for that many rows.  next: the position the token path takes next
    struct Span {
        void* base = nullptr;
        float *R = nullptr, *Q = nullptr, *att = nullptr;
        uint16_t *sk = nullptr, *sv = nullptr;
        int64_t cap = 0, p0 = -1, p1 = -1, next = -1;
    } span;
    // the verify window (gem4_win_alloc; dsv4_verify.cu's verify_part_gem4): its columns' scratch, the window layers'
    // cache rows its columns take the place of (gk::ring_rows; the rewind puts the dropped columns' back)
    struct Win {
        void* base = nullptr;
        float *qraw = nullptr, *kraw = nullptr, *vraw = nullptr, *qr = nullptr, *ao = nullptr, *d1 = nullptr,
              *d2 = nullptr, *rx = nullptr, *att = nullptr, *dg = nullptr, *du = nullptr;
        void *aoq = nullptr, *dhq = nullptr;
        float2 *cs = nullptr, *cs_swa = nullptr;
        uint16_t* save = nullptr;                     // [window layer][K, V][kVerifyMax][gem_kv_swa * gem_hd_swa]
        strata::kernels::gem4::RingRef* rings = nullptr;   // [window layer]
        int n_rings = 0, row_w = 0;
        std::vector<int> ri;                          // layer -> its window layer index (-1: a full layer)
    } win;
    struct Gem4Mtp* mtp = nullptr;                    // the drafter (gemma4_mtp.cu; null: none)
};

}  // namespace strata::core
