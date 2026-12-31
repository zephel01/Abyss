// src/core/glm_fitq_table.hpp - reader/validator for tools/fitq_pack.py's pack/fitq.txt (FITQ 2.0 dense + experts).
#pragma once

#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::core {

struct FitqTable {
    static constexpr int kTileWords[15] = {4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 36, 40, 44, 48};

    static uint64_t payload_bytes(int n, int k, int code) {
        if (code == 15) return (uint64_t) n * (uint64_t) k;
        if (code < 0 || code >= 15 || n <= 0 || k <= 0 || n % 16 || k % 16) return 0;
        return (uint64_t) (k / 16) * (uint64_t) (n / 16) * (uint64_t) kTileWords[code] * 4u;
    }
    static uint64_t sign_bytes(int n) { return 4u * ((uint64_t) (n + 31) / 32u); }

    struct Sign {
        std::string name;
        int file = -1;
        uint64_t off = 0, bytes = 0;
        int n = 0;
    };
    struct Mat {
        std::string gguf_name, hf_name;
        int file = -1;
        bool plain8 = false;
        int code = -1;
        double unit = 1.0;
        int n = 0, k = 0, rot_in = 0, rot_out = 0;
        std::string sign_in = "-";
        uint64_t w_off = 0, w_bytes = 0, s_off = 0, s_bytes = 0, os_off = 0, os_bytes = 0;
        std::string sha256;
    };
    struct Expert {
        int file[9] = {-1, -1, -1, -1, -1, -1, -1, -1, -1};
        uint64_t off[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    };
    struct Layer {
        int layer = -1, n_expert = 0;
        int gu_code = -1, dn_code = -1;
        double gu_unit = 0, dn_unit = 0;
        int n_gu = 0, k_gu = 0, n_dn = 0, k_dn = 0;
        int rot_in = 0, rot_out = 0;
        std::string gu_sign_in, dn_sign_in;
        uint64_t gu_w_bytes = 0, gu_s_bytes = 0, gu_os_bytes = 0;
        uint64_t dn_w_bytes = 0, dn_s_bytes = 0, dn_os_bytes = 0;
        int gu_pure_c7 = 0, dn_pure_c7 = 0;
        std::vector<Expert> experts;
        uint64_t piece_bytes(int j) const {
            const bool dn = j / 3 == 2;
            const int which = j % 3;
            return which == 0 ? (dn ? dn_w_bytes : gu_w_bytes)
                              : which == 1 ? (dn ? dn_s_bytes : gu_s_bytes) : (dn ? dn_os_bytes : gu_os_bytes);
        }
    };

    std::vector<std::string> files;
    std::unordered_map<std::string, Sign> signs;
    std::unordered_map<std::string, Mat> mats;
    std::map<int, Layer> layers;
    int n_experts() const {
        int n = 0;
        for (const auto& kv : layers) n += kv.second.n_expert;
        return n;
    }

    bool parse_line(const std::string& line, std::string& err) {
        std::istringstream ss(line);
        std::string what;
        if (!(ss >> what) || what[0] == '#') return true;
        if (what == "file") {
            int i = -1;
            std::string nm;
            if (!(ss >> i >> nm) || i != (int) files.size() || nm.empty()) {
                err = "fitq.txt: bad file line: " + line;
                return false;
            }
            files.push_back(nm);
        } else if (what == "sign") {
            Sign s;
            if (!(ss >> s.name >> s.file >> s.off >> s.bytes >> s.n) || s.file < 0 || s.n <= 0 ||
                s.bytes != sign_bytes(s.n)) {
                err = "fitq.txt: bad sign line: " + line;
                return false;
            }
            signs[s.name] = s;
        } else if (what == "mat") {
            Mat m;
            std::string kind, sigh;
            if (!(ss >> m.gguf_name >> m.hf_name >> m.file >> kind >> m.code >> m.unit >> m.n >> m.k >> m.rot_in >>
                  m.rot_out >> sigh >> m.w_off >> m.w_bytes >> m.s_off >> m.s_bytes >> m.os_off >> m.os_bytes >>
                  m.sha256) ||
                (kind != "packed" && kind != "plain8")) {
                err = "fitq.txt: bad mat line: " + line;
                return false;
            }
            m.plain8 = kind == "plain8";
            m.sign_in = sigh;
            if (m.code < 0 || m.code > 15 || (m.plain8 != (m.code == 15)) || m.n <= 0 || m.k <= 0 ||
                m.n % 128 || m.k % 128 || m.rot_in <= 0 || m.rot_out <= 0 || (m.rot_in & (m.rot_in - 1)) ||
                (m.rot_out & (m.rot_out - 1)) || m.rot_in > 512 || m.rot_out > 512 || m.k % m.rot_in ||
                m.n % m.rot_out || !std::isfinite(m.unit) || m.unit <= 0 ||
                m.w_bytes != payload_bytes(m.n, m.k, m.code) || m.s_bytes != 4ull * (uint64_t) m.n ||
                m.os_bytes != (m.rot_out > 1 ? sign_bytes(m.n) : 0) ||
                ((m.rot_in > 1) != (m.sign_in != "-"))) {
                err = "fitq.txt: invalid mat record: " + line;
                return false;
            }
            if (mats.count(m.gguf_name)) {
                err = "fitq.txt: duplicate mat " + m.gguf_name;
                return false;
            }
            mats[m.gguf_name] = std::move(m);
        } else if (what == "layer") {
            Layer L;
            if (!(ss >> L.layer >> L.n_expert >> L.gu_code >> L.dn_code >> L.gu_unit >> L.dn_unit >> L.n_gu >>
                  L.k_gu >> L.n_dn >> L.k_dn >> L.rot_in >> L.rot_out >> L.gu_sign_in >> L.dn_sign_in >>
                  L.gu_w_bytes >> L.gu_s_bytes >> L.gu_os_bytes >> L.dn_w_bytes >> L.dn_s_bytes >> L.dn_os_bytes >>
                  L.gu_pure_c7 >> L.dn_pure_c7)) {
                err = "fitq.txt: bad layer line: " + line;
                return false;
            }
            if (L.layer < 0 || L.n_expert <= 0 || L.gu_code < 0 || L.gu_code > 15 || L.dn_code < 0 ||
                L.dn_code > 15 || !std::isfinite(L.gu_unit) || L.gu_unit <= 0 || !std::isfinite(L.dn_unit) ||
                L.dn_unit <= 0 || L.rot_in <= 0 || L.rot_out <= 0 || (L.rot_in & (L.rot_in - 1)) ||
                (L.rot_out & (L.rot_out - 1)) || L.rot_in > 512 || L.rot_out > 512 || L.k_gu % L.rot_in ||
                L.k_dn % L.rot_in ||
                L.gu_w_bytes != payload_bytes(L.n_gu, L.k_gu, L.gu_code) ||
                L.gu_s_bytes != 4ull * (uint64_t) L.n_gu ||
                L.gu_os_bytes != (L.rot_out > 1 ? sign_bytes(L.n_gu) : 0) ||
                L.dn_w_bytes != payload_bytes(L.n_dn, L.k_dn, L.dn_code) ||
                L.dn_s_bytes != 4ull * (uint64_t) L.n_dn ||
                L.dn_os_bytes != (L.rot_out > 1 ? sign_bytes(L.n_dn) : 0) ||
                L.gu_pure_c7 != (L.gu_code == 7 ? 1 : 0) ||
                L.dn_pure_c7 != (L.dn_code == 7 ? 1 : 0)) {
                err = "fitq.txt: invalid layer record: " + line;
                return false;
            }
            L.experts.resize((size_t) L.n_expert);
            if (layers.count(L.layer)) {
                err = "fitq.txt: duplicate layer " + std::to_string(L.layer);
                return false;
            }
            layers[L.layer] = std::move(L);
        } else if (what == "e") {
            int il = -1, e = -1;
            if (!(ss >> il >> e)) {
                err = "fitq.txt: bad expert line: " + line;
                return false;
            }
            auto it = layers.find(il);
            if (it == layers.end() || e < 0 || e >= it->second.n_expert) {
                err = "fitq.txt: expert line for an unknown layer/expert: " + line;
                return false;
            }
            Expert& X = it->second.experts[(size_t) e];
            for (int j = 0; j < 9; ++j) {
                int f = -1;
                uint64_t o = 0;
                if (!(ss >> f >> o) || f < 0) {
                    err = "fitq.txt: bad expert piece pair: " + line;
                    return false;
                }
                X.file[j] = f;
                X.off[j] = o;
            }
        } else {
            err = "fitq.txt: unknown record " + what;
            return false;
        }
        return true;
    }

    bool finish(std::string& err) const {
        for (const auto& kv : signs) {
            const Sign& s = kv.second;
            if (s.file < 0 || s.file >= (int) files.size()) {
                err = "fitq.txt: sign " + s.name + " names an unknown file";
                return false;
            }
        }
        for (const auto& kv : mats) {
            const Mat& m = kv.second;
            if (m.file < 0 || m.file >= (int) files.size()) {
                err = "fitq.txt: mat " + m.gguf_name + " names an unknown file";
                return false;
            }
            if (m.rot_in > 1) {
                auto sn = signs.find(m.sign_in);
                if (sn == signs.end() || sn->second.n != m.k) {
                    err = "fitq.txt: mat " + m.gguf_name + " sign_in missing or wrong size";
                    return false;
                }
            }
        }
        for (const auto& kv : layers) {
            const Layer& L = kv.second;
            auto gs = signs.find(L.gu_sign_in), ds = signs.find(L.dn_sign_in);
            if (gs == signs.end() || ds == signs.end() || gs->second.n != L.k_gu || ds->second.n != L.k_dn) {
                err = "fitq.txt: layer " + std::to_string(L.layer) + " sign_in missing or wrong size";
                return false;
            }
            for (const Expert& X : L.experts)
                for (int j = 0; j < 9; ++j)
                    if (X.file[j] < 0 || X.file[j] >= (int) files.size()) {
                        err = "fitq.txt: layer " + std::to_string(L.layer) + " expert lacks piece " +
                              std::to_string(j);
                        return false;
                    }
        }
        return true;
    }

    static bool read(const std::string& pack_dir, FitqTable& t, std::string& err) {
        err.clear();
        std::ifstream f(pack_dir + "/fitq.txt");
        if (!f) return false;
        std::string line;
        while (std::getline(f, line))
            if (!t.parse_line(line, err)) return true;
        if (!t.finish(err)) return true;
        err.clear();
        return true;
    }
};

}  // namespace strata::core
