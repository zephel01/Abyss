// kernels.mm - placeholder: the end-to-end check is --score against ~/abyss-bench/ref (STAGE1.ja.md).
#include "forward.h"
#include <cstdio>
int main() {
    abyss::Mtl m;
    std::string err;
    if (!m.init(err)) { printf("FAIL %s\n", err.c_str()); return 1; }
    const char *ks[] = {"gemv_f32", "gemv_f16", "gemv_bf16", "gemv_q8_0", "gemv_iq4_nl", "gemv_q4_k", "gemv_q5_k",
                        "gemv_q6_k", "embed_iq4nl", "rms_rows", "hc_lo", "hc_combine", "resid_add", "gdn_conv",
                        "gdn_step", "attn_prep", "qsa_score", "qsa_rank", "attn_decode", "moe_topk", "swiglu",
                        "moe_combine", "ple_gather", "ple_mix", "argmax_part", "argmax_final"};
    int bad = 0;
    for (const char *k : ks) if (!m.pso(k)) { printf("FAIL pso %s\n", k); ++bad; }
    printf(bad ? "FAIL\n" : "OK all %zu kernels compile\n", sizeof(ks) / sizeof(ks[0]));
    return bad != 0;
}
