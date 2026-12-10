// llama_score.cpp - llama.cpp's numbers against ~/abyss-bench/ref/*.top20, measured the way the Metal engine's score
// mode measures (topk_score.h): the same token ids, rows c-1 .. n-2 scored.
//
//   llama-score --model A.gguf [--model B.gguf ...] --ids X.ids --from C --ref X.top20 [--out own.top20]
//               [--one] [--ctx N] [--ubatch N]
// --one: every token through a one-token decode (the reference's path); default: the prompt path, 512 at a time.
#include "llama.h"
#include "topk_score.h"

#include <chrono>
#include <cstdlib>
#include <cstring>

int main(int argc, char** argv) {
    std::vector<const char*> models;
    std::string ids_path, ref_path, out_path;
    int from = 16, ctx = 0, ub = 512;
    bool one = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const auto next = [&]() -> const char* { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--model") models.push_back(next());
        else if (a == "--ids") ids_path = next();
        else if (a == "--ref") ref_path = next();
        else if (a == "--out") out_path = next();
        else if (a == "--from") from = std::atoi(next());
        else if (a == "--ctx") ctx = std::atoi(next());
        else if (a == "--ubatch") ub = std::atoi(next());
        else if (a == "--one") one = true;
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    const std::vector<int32_t> ids = abyss::read_ids(ids_path);
    if (models.empty() || ids.size() < 2 || from < 1 || (size_t) from >= ids.size()) {
        std::fprintf(stderr, "usage: llama-score --model M [--model M2] --ids X --from C --ref R [--out O] [--one]\n");
        return 2;
    }
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    llama_model* model = llama_model_load_from_splits(models.data(), models.size(), mp);
    if (!model) { std::fprintf(stderr, "cannot load the model\n"); return 1; }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) (ctx > 0 ? ctx : ((ids.size() + 255) / 256 + 1) * 256);
    cp.n_batch = cp.n_ubatch = (uint32_t) ub;
    cp.n_seq_max = 1;
    cp.no_perf = true;
    llama_context* lc = llama_init_from_model(model, cp);
    if (!lc) { std::fprintf(stderr, "cannot create the context\n"); return 1; }
    const size_t nv = (size_t) llama_vocab_n_tokens(llama_model_get_vocab(model));
    abyss::TopkScore sc;
    std::string err;
    if (!sc.open(ref_path.c_str(), out_path.c_str(), err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    const auto t0 = std::chrono::steady_clock::now();
    const size_t n = ids.size(), step = one ? 1 : (size_t) ub;
    llama_batch b = llama_batch_init((int32_t) step, 0, 1);
    for (size_t s = 0; s + 1 < n; s += step) {
        const size_t e = std::min(n - 1, s + step);   // positions s .. e-1 (the last token is never input)
        b.n_tokens = 0;
        for (size_t p = s; p < e; ++p) {
            const int32_t j = b.n_tokens++;
            b.token[j] = ids[p];
            b.pos[j] = (llama_pos) p;
            b.n_seq_id[j] = 1;
            b.seq_id[j][0] = 0;
            b.logits[j] = p + 1 >= (size_t) from;
        }
        if (llama_decode(lc, b) != 0) { std::fprintf(stderr, "decode failed at %zu\n", s); return 1; }
        for (size_t p = s; p < e; ++p)
            if (p + 1 >= (size_t) from) sc.row(llama_get_logits_ith(lc, (int32_t) (p - s)), nv, ids[p + 1]);
    }
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    sc.close();
    std::printf("%s | %.1f s\n", sc.summary().c_str(), sec);
    llama_batch_free(b);
    llama_free(lc);
    llama_model_free(model);
    return 0;
}
