// src/core/glm_shared_layers.cu - layers whose routed experts are the same bytes keep one copy (FastState::tl).
//
// Agnes-3.1-Pro runs one block of four layers three times (its layers 20-23, 24-27 and 28-31 share their weights); a GGUF
// stores every visit as layers of their own, so the two expert tiers held three copies of each expert - and each copy
// counted as another expert when VRAM ran short.  Here the GGUF's bytes decide, not the model's name: a file whose layers
// were quantized differently (an importance matrix a layer) is left as it is.
//
// The search: layers of one format are compared by a few samples first - nearly every model ends there, after some
// hundred 4 KB reads - and only layers whose samples agree are compared whole.  That result is kept in the pack's folder
// (shared_layers.txt) with the files' sizes and times, so the whole comparison runs once.
//
// STRATA_GLM_SHARE_LAYERS=0: off; =1: on where it is off by default (the AMD build, until it is measured there).
// qwen4exp on one device only.
#include "glm_fast_state.hpp"
#include "glm_pool_pin.hpp"
#include "strata/core/glm_model.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace strata::core {

void Glm5Model::find_shared_layers() {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    F->tl.clear();
#if defined(STRATA_USE_HIP)
    bool on = false;
#else
    bool on = true;
#endif
    if (const char* v = getenv("STRATA_GLM_SHARE_LAYERS"); v != nullptr && v[0] != '\0') on = std::atoi(v) != 0;
    if (!on || !g.q4x || l0_ != 0 || l1_ != g.n_layers || exl3_ || g.n_expert <= 0) return;

    struct Part {
        int shard;
        uint64_t off, len;
    };
    const auto parts = [&](int il) {
        const auto& Ly = F->L[(size_t) il];
        const NativeLayer& nl = pack_layers_[(size_t) il];
        const uint64_t ne = (uint64_t) g.n_expert;
        std::vector<Part> p;
        if (nl.gu_stride != 0) {   // (one tensor of gate and up rows)
            p.push_back({nl.gate_shard, nl.gate_off, ne * nl.gu_stride});
        } else {
            p.push_back({nl.gate_shard, nl.gate_off, ne * Ly.gu_bytes});
            if (Ly.up_bytes > 0) p.push_back({nl.up_shard, nl.up_off, ne * Ly.up_bytes});
        }
        p.push_back({nl.down_shard, nl.down_off, ne * Ly.dn_bytes});
        return p;
    };
    const auto usable = [&](int il) {
        const auto& Ly = F->L[(size_t) il];
        return Ly.moe && !Ly.mtp && !Ly.exl3 && Ly.nv_scale == nullptr && il < (int) pack_layers_.size() &&
               pack_layers_[(size_t) il].layer == il;
    };
    const auto same_format = [&](int a, int b) {
        const auto& A = F->L[(size_t) a];
        const auto& B = F->L[(size_t) b];
        return A.gu_type == B.gu_type && A.up_type == B.up_type && A.d_type == B.d_type && A.blob == B.blob &&
               A.down_off == B.down_off && A.gu_bytes == B.gu_bytes && A.up_bytes == B.up_bytes && A.dn_bytes == B.dn_bytes &&
               A.dn_col == B.dn_col && g.lim_exp(a) == g.lim_exp(b) &&
               pack_layers_[(size_t) a].gu_stride == pack_layers_[(size_t) b].gu_stride;
    };
    std::vector<int> first((size_t) g.n_layers + 1);   // the first layer whose samples agree with il's
    std::iota(first.begin(), first.end(), 0);
    {
        constexpr size_t kProbe = 4096;
        constexpr int kProbes = 4;   // a tensor
        std::vector<std::vector<uint8_t>> smp((size_t) g.n_layers);
        for (int il = 0; il < g.n_layers; ++il) {
            if (!usable(il)) continue;
            bool twin = false;   // (a layer no other matches in format is not read)
            for (int k = 0; k < g.n_layers && !twin; ++k) twin = k != il && usable(k) && same_format(il, k);
            if (!twin) continue;
            auto& s = smp[(size_t) il];
            for (const Part& p : parts(il))
                for (int k = 0; k < kProbes; ++k) {
                    const size_t n = (size_t) std::min<uint64_t>(kProbe, p.len), at = s.size();
                    s.resize(at + n);
                    glmfast::read_slice(pack_shards_[(size_t) p.shard], p.off + (p.len - n) / kProbes * (uint64_t) k, n, s.data() + at);
                }
            for (int k = 0; k < il; ++k)
                if (first[(size_t) k] == k && !smp[(size_t) k].empty() && same_format(k, il) && smp[(size_t) k] == s) {
                    first[(size_t) il] = k;
                    break;
                }
        }
    }
    std::string cand;
    for (int il = 0; il < g.n_layers; ++il)
        if (first[(size_t) il] != il) cand += " " + std::to_string(il) + "=" + std::to_string(first[(size_t) il]);
    if (cand.empty()) return;

    // the kept result: the files as they are now, the candidates and what the comparison found
    std::string id = "v1";
    for (const Shard& sh : pack_shards_) {
        std::error_code ec;
        const auto t = std::filesystem::last_write_time(std::filesystem::u8path(sh.path), ec);
        id += " " + std::to_string(sh.size) + ":" + (ec ? std::string("?") : std::to_string((long long) t.time_since_epoch().count()));
    }
    const std::string file = pack_dir_ + "/shared_layers.txt";
    std::string found;
    bool have = false;
    {
        std::ifstream in(file);
        std::string a, b, c;
        have = id.find('?') == std::string::npos && std::getline(in, a) && std::getline(in, b) && std::getline(in, c) &&
               a == id && b == "like" + cand && c.rfind("same", 0) == 0;
        if (have) found = c.substr(4);
    }
    if (!have) {
        struct Job {
            int il;
            Part a, b;
        };
        constexpr uint64_t kPiece = 8ull << 20;
        std::vector<Job> jobs;
        uint64_t bytes = 0;
        for (int il = 0; il < g.n_layers; ++il) {
            if (first[(size_t) il] == il) continue;
            const auto A = parts(first[(size_t) il]), B = parts(il);
            for (size_t k = 0; k < A.size(); ++k)
                for (uint64_t o = 0; o < A[k].len; o += kPiece) {
                    const uint64_t n = std::min(kPiece, A[k].len - o);
                    jobs.push_back({il, {A[k].shard, A[k].off + o, n}, {B[k].shard, B[k].off + o, n}});
                    bytes += 2 * n;
                }
        }
        std::fprintf(stderr, "glm fast: comparing the experts of layers that look alike (%.1f GB to read, once):%s\n",
                     (double) bytes / 1e9, cand.c_str());
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<std::atomic<bool>> differ((size_t) g.n_layers);
        for (auto& d : differ) d.store(false);
        std::atomic<size_t> next{0};
        std::vector<std::thread> th;
        for (int t = 0; t < 8; ++t)
            th.emplace_back([&] {
                std::vector<uint8_t> a((size_t) kPiece), b((size_t) kPiece);
                for (size_t i; (i = next.fetch_add(1)) < jobs.size();) {
                    const Job& j = jobs[i];
                    if (differ[(size_t) j.il].load(std::memory_order_relaxed)) continue;
                    glmfast::read_slice(pack_shards_[(size_t) j.a.shard], j.a.off, (size_t) j.a.len, a.data());
                    glmfast::read_slice(pack_shards_[(size_t) j.b.shard], j.b.off, (size_t) j.b.len, b.data());
                    if (std::memcmp(a.data(), b.data(), (size_t) j.a.len) != 0) differ[(size_t) j.il].store(true);
                }
            });
        for (auto& t : th) t.join();
        for (int il = 0; il < g.n_layers; ++il)
            if (first[(size_t) il] != il && !differ[(size_t) il].load())
                found += " " + std::to_string(il) + "=" + std::to_string(first[(size_t) il]);
        std::fprintf(stderr, "glm fast: compared in %.1f s\n",
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        const std::string tmp = file + ".tmp";
        bool wrote = false;
        {
            std::ofstream out(tmp, std::ios::trunc);
            out << id << "\nlike" << cand << "\nsame" << found << "\n";
            out.flush();
            wrote = (bool) out;
        }
        if (!wrote || !poolpin::replace_file(tmp, file))   // (a read-only folder: compared again at the next start)
            std::fprintf(stderr, "glm fast: %s could not be written - the layers are compared at every start\n", file.c_str());
    }

    std::vector<int> tl((size_t) g.n_layers + 1);
    std::iota(tl.begin(), tl.end(), 0);
    int n = 0;
    size_t saved = 0;
    std::istringstream ss(found);
    std::string w;
    while (ss >> w) {
        int il = -1, to = -1;
        if (std::sscanf(w.c_str(), "%d=%d", &il, &to) != 2 || il < 0 || il >= g.n_layers || first[(size_t) il] != to) continue;
        tl[(size_t) il] = to;
        saved += F->L[(size_t) il].blob * (size_t) g.n_expert;
        ++n;
    }
    if (n == 0) return;
    F->tl = std::move(tl);
    std::fprintf(stderr, "glm fast: CUDA%d %d layers hold the same experts as an earlier one (layer=first:%s) - one copy in VRAM "
                         "and RAM, %.1f GB less to hold (STRATA_GLM_SHARE_LAYERS=0: a copy each)\n", dev_, n, found.c_str(),
                 (double) saved / 1e9);
}

}  // namespace strata::core
