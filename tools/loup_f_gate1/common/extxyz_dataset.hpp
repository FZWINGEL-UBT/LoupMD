#pragma once
// ============================================================================
// extxyz_dataset.hpp — Full Periodic-Table (Z = 1..89, H..Ac) Multi-Head
// ExtXYZ Dataset Loader, Per-Head E0 Ridge Fitter, Universal C^2 ZBL Core,
// Periodic + Non-Periodic (pbc=0 0 0) CSR Neighbor Builder, and Synthetic
// Multi-Head Test Generator for Loup-F v2 Gate 1.
//
// Conventions aligned with LoupMD (`loupt_host.hpp`, `tc_unimp_s1_kernels.cuh`):
//   - Directed edge (i -> j): d_ij = (r_j + shift) - r_i
//   - Force sign: F_i = -dE/dr_i = +sum_j (dE/dd_ij)
//   - Stress (ASE sign): S_{ab} = (1/V) * dE/d(eps_{ab}) = (1/V) * W_{ab}
// ============================================================================

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <iterator>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include "../facto_core.h"

namespace loup_f_g1 {

static constexpr int MAX_Z = 89; // H(1)..Ac(89)
static constexpr double ZBL_KE = 14.39964547842567;
static constexpr double ZBL_C[4] = {0.18175, 0.50986, 0.28022, 0.02817};
static constexpr double ZBL_D[4] = {3.19980, 0.94229, 0.40290, 0.20162};

// ASE/Pyykko covalent radii (A), Z = 0..89
static const double kCovRad[90] = {
    0.20, 0.31, 0.28, 1.28, 0.96, 0.84, 0.76, 0.71, 0.66, 0.57, 0.58,
    1.66, 1.41, 1.21, 1.11, 1.07, 1.05, 1.02, 1.06, 2.03, 1.76, 1.70,
    1.60, 1.53, 1.39, 1.39, 1.32, 1.26, 1.24, 1.32, 1.22, 1.22, 1.20,
    1.19, 1.20, 1.20, 1.16, 2.20, 1.95, 1.90, 1.75, 1.64, 1.54, 1.47,
    1.46, 1.42, 1.39, 1.45, 1.44, 1.42, 1.39, 1.39, 1.38, 1.39, 1.40,
    2.44, 2.15, 2.07, 2.04, 2.03, 2.01, 1.99, 1.98, 1.98, 1.96, 1.94,
    1.92, 1.92, 1.89, 1.90, 1.87, 1.87, 1.75, 1.70, 1.62, 1.51, 1.44,
    1.41, 1.36, 1.36, 1.32, 1.45, 1.46, 1.48, 1.40, 1.50, 1.50, 2.60,
    2.21, 2.15
};

// Atomic masses (amu), Z = 0..89
static const double kMass[90] = {
    1.000, 1.008, 4.0026, 6.940, 9.0122, 10.810, 12.011, 14.007, 15.999, 18.9984, 20.1797,
    22.9898, 24.305, 26.9815, 28.085, 30.9738, 32.060, 35.450, 39.948, 39.0983, 40.078, 44.9559,
    47.867, 50.9415, 51.9961, 54.9380, 55.845, 58.9332, 58.6934, 63.546, 65.380, 69.723, 72.630,
    74.9216, 78.971, 79.904, 83.798, 85.4678, 87.620, 88.9058, 91.224, 92.9064, 95.950, 97.9072,
    101.070, 102.9055, 106.420, 107.8682, 112.414, 114.818, 118.710, 121.760, 127.600, 126.9045, 131.293,
    132.9055, 137.327, 138.9055, 140.116, 140.9077, 144.242, 144.9128, 150.360, 151.964, 157.250, 158.9254,
    162.500, 164.9303, 167.259, 168.9342, 173.054, 174.9668, 178.490, 180.9479, 183.840, 186.207, 190.230,
    192.217, 195.084, 196.9666, 200.592, 204.380, 207.200, 208.9804, 208.9824, 209.9872, 222.0176, 223.020,
    226.025, 227.028
};

static const char* kSym[90] = {
    "X",  "H",  "He", "Li", "Be", "B",  "C",  "N",  "O",  "F",  "Ne",
    "Na", "Mg", "Al", "Si", "P",  "S",  "Cl", "Ar", "K",  "Ca", "Sc",
    "Ti", "V",  "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge",
    "As", "Se", "Br", "Kr", "Rb", "Sr", "Y",  "Zr", "Nb", "Mo", "Tc",
    "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I",  "Xe",
    "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb",
    "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W",  "Re", "Os",
    "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr",
    "Ra", "Ac"
};

inline int symbol_to_z(const std::string& s) {
    for (int z = 1; z <= MAX_Z; ++z)
        if (s == kSym[z]) return z;
    return -1;
}

// Default periodic-table lmax(Z): light (H,He,Li,Be,Na,K,Rb,Cs,Sr,Ba) -> 2, p-block -> 3, d/f-block -> 4
inline int default_lmax_for_z(int z) {
    if (z == 1 || z == 2 || z == 3 || z == 4 || z == 11 || z == 19 || z == 37 || z == 38 || z == 55 || z == 56)
        return 2;
    if ((z >= 21 && z <= 30) || (z >= 39 && z <= 48) || (z >= 57 && z <= 80) || z >= 89)
        return 4;
    return 3;
}

struct Rng64 {
    uint64_t s;
    explicit Rng64(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double u01() { return (next() >> 11) * (1.0 / 9007199254740992.0); }
    double unif(double a, double b) { return a + (b - a) * u01(); }
    double normal() {
        double u1 = std::max(u01(), 1e-15), u2 = u01();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.2831853071795864769 * u2);
    }
};

inline void shuffle_indices(std::vector<int>& ids, Rng64& rng) {
    for (int i=int(ids.size())-1; i>0; --i)
        std::swap(ids[i], ids[int(rng.next() % uint64_t(i+1))]);
}

struct EdgeList {
    double cutoff = 0.0;
    std::vector<int> row;     // [N + 1]
    std::vector<int> col;     // [E] neighbor j
    std::vector<double> dx;   // [E] r_j + shift - r_i
    std::vector<double> dy;
    std::vector<double> dz;
};

struct Frame {
    int n = 0;
    int head_id = 0;
    std::string head_name = "default";
    std::string source_tag = "teacher"; // teacher / dft / dagger
    double weight = 1.0;

    double cell[9] = {10,0,0, 0,10,0, 0,0,10}; // row-major lattice vectors
    double vol = 1000.0;
    int pbc[3] = {1, 1, 1};

    std::vector<int> Z;      // [n]
    std::vector<int> sp;     // [n] compact species index in [0, S)
    std::vector<double> pos; // [3 * n]
    std::vector<double> F;   // [3 * n] reference forces
    double E = 0.0;          // reference total energy
    double S[9] = {};        // reference ASE stress = (1/V) dE/deps
    bool has_E = false, has_F = false, has_S = false;

    // Universal ZBL baseline contributions (precomputed once per frame)
    double E_zbl = 0.0;
    std::vector<double> F_zbl; // [3 * n]
    double W_zbl[6] = {};      // Voigt-6 virial dE_zbl/deps

    // Neighbor lists
    EdgeList csr1, csr2, csr_tail;
};

inline void append_frames(std::vector<Frame>& out, std::vector<Frame>&& frames) {
    if (out.empty()) out = std::move(frames);
    else out.insert(out.end(), std::make_move_iterator(frames.begin()), std::make_move_iterator(frames.end()));
}

struct Vocab {
    int S = 0;
    std::vector<int> sp_z;       // [S] atomic number
    std::vector<int> sp_lmax;    // [S] lmax in {2, 3, 4}
    int z_to_sp[MAX_Z + 1];      // -1 if absent
    int n_heads = 0;
    std::vector<std::string> head_names;
    std::vector<double> head_weights;
    // Per-head atomic reference energies e0[head * S + sp]
    std::vector<double> e0;
    // Frozen training-atom mean and inverse span (Wu et al., S12), V46 only.
    std::vector<double> mirap_stats;

    Vocab() {
        for (int z = 0; z <= MAX_Z; ++z) z_to_sp[z] = -1;
    }

    int get_or_add_head(const std::string& name, double w = 1.0) {
        for (int h = 0; h < n_heads; ++h)
            if (head_names[h] == name) return h;
        int id = n_heads++;
        head_names.push_back(name);
        head_weights.push_back(w);
        return id;
    }

    int get_or_add_z(int z, int lmax_override = 0) {
        if (z < 1 || z > MAX_Z) {
            std::fprintf(stderr, "extxyz: unsupported atomic number Z=%d\n", z);
            std::exit(1);
        }
        if (z_to_sp[z] >= 0) return z_to_sp[z];
        int s = S++;
        z_to_sp[z] = s;
        sp_z.push_back(z);
        sp_lmax.push_back(lmax_override > 0 ? lmax_override : default_lmax_for_z(z));
        return s;
    }
};

// ---- Linear algebra & parsing helpers ----
inline double det3x3(const double* c) {
    return c[0]*(c[4]*c[8] - c[5]*c[7]) - c[1]*(c[3]*c[8] - c[5]*c[6]) + c[2]*(c[3]*c[7] - c[4]*c[6]);
}

inline bool inv3x3(const double* c, double* o) {
    double d = det3x3(c);
    if (std::fabs(d) < 1e-12) return false;
    double id = 1.0 / d;
    o[0] = (c[4]*c[8] - c[5]*c[7]) * id; o[1] = (c[2]*c[7] - c[1]*c[8]) * id; o[2] = (c[1]*c[5] - c[2]*c[4]) * id;
    o[3] = (c[5]*c[6] - c[3]*c[8]) * id; o[4] = (c[0]*c[8] - c[2]*c[6]) * id; o[5] = (c[2]*c[3] - c[0]*c[5]) * id;
    o[6] = (c[3]*c[7] - c[4]*c[6]) * id; o[7] = (c[1]*c[6] - c[0]*c[7]) * id; o[8] = (c[0]*c[4] - c[1]*c[3]) * id;
    return true;
}

inline bool find_kv(const std::string& line, const char* key, std::string& out) {
    const size_t kl = std::strlen(key);
    size_t p = 0;
    while ((p = line.find(key, p)) != std::string::npos) {
        bool ok_s = (p == 0 || line[p - 1] == ' ' || line[p - 1] == '\t');
        if (ok_s && p + kl < line.size() && line[p + kl] == '=') {
            size_t v = p + kl + 1;
            if (v < line.size() && line[v] == '"') {
                size_t e = line.find('"', v + 1);
                out = line.substr(v + 1, (e == std::string::npos ? line.size() : e) - v - 1);
            } else {
                size_t e = v;
                while (e < line.size() && line[e] != ' ' && line[e] != '\t') ++e;
                out = line.substr(v, e - v);
            }
            return true;
        }
        p += kl;
    }
    return false;
}

inline std::vector<double> parse_nums(const std::string& s) {
    std::vector<double> v;
    const char* p = s.c_str();
    while (*p) {
        if (std::isdigit((unsigned char)*p) ||
            ((*p == '-' || *p == '+' || *p == '.') && (std::isdigit((unsigned char)p[1]) || p[1] == '.'))) {
            char* e = nullptr;
            double x = std::strtod(p, &e);
            if (e == p) { ++p; continue; }
            v.push_back(x);
            p = e;
        } else ++p;
    }
    return v;
}

// Only the atom rows are tokenized in place. Each frame owns disjoint rows
// in the file buffer, which stays alive until every worker has joined.
inline void split_atom_row(char* s, std::vector<const char*>& fields) {
    fields.clear();
    while (*s) {
        s += std::strspn(s, " \t");
        if (!*s) break;
        fields.push_back(s);
        s += std::strcspn(s, " \t");
        if (*s) *s++ = '\0';
    }
}

// One caller thread plus bounded workers. Keep vocabulary construction,
// sampling and reductions serial and report failures in file order.
template<class Work>
inline std::string frame_ranges(size_t count, int threads, Work work) {
    if (threads <= 1 || count <= 1024) return work(0, count);
    const size_t n = std::min<size_t>(threads, (count + 1023) / 1024);
    std::vector<std::future<std::string>> jobs;
    jobs.reserve(n - 1);
    for (size_t t = 1; t < n; ++t)
        jobs.emplace_back(std::async(std::launch::async, work, count*t/n, count*(t+1)/n));
    auto error = work(0, count/n);
    for (auto& job : jobs) {
        auto part = job.get();
        if (error.empty()) error = std::move(part);
    }
    return error;
}

// Parse Properties=species:S:1:pos:R:3:forces:R:3...
inline void parse_properties(const std::string& prop, int& col_sp, int& col_pos, int& col_F) {
    col_sp = 0; col_pos = 1; col_F = -1;
    std::vector<std::string> tok;
    size_t p = 0;
    while (p < prop.size()) {
        size_t q = prop.find(':', p);
        if (q == std::string::npos) q = prop.size();
        tok.emplace_back(prop, p, q - p);
        p = q + 1;
    }
    int cur = 0;
    for (size_t k = 0; k + 2 < tok.size(); k += 3) {
        const std::string& name = tok[k];
        int cnt = std::atoi(tok[k + 2].c_str());
        if (name == "species") col_sp = cur;
        else if (name == "pos") col_pos = cur;
        else if (name == "REF_forces" || name == "forces" || name == "force") col_F = cur;
        cur += cnt;
    }
}

inline bool parse_strict_int(const std::string& s, int& out) {
    if (s.empty()) return false;
    char* end = nullptr;
    long v = std::strtol(s.c_str(), &end, 10);
    if (!end || *end != '\0') return false;
    out = (int)v;
    return true;
}

inline bool parse_finite_field(const char* s, double& out) {
    if (!*s) return false;
    char* end = nullptr;
    double v = std::strtod(s, &end);
    if (!end || *end != '\0' || !std::isfinite(v)) return false;
    out = v;
    return true;
}

inline bool parse_strict_double(const std::string& s, double& out) {
    return parse_finite_field(s.c_str(), out);
}

// Optional TRAIN-only metadata. Do not grow Frame, change the checkpoint,
// or parse evaluation identities. The numeric key is a lossless encoding of
// the canonical nine AGM digits, NOT a hash of the composition or prototype.
struct ParentKey {
    uint32_t agm = UINT32_MAX;
    int sites = 0;
    std::string tag;
};

// Same lineage field as loup_f3r_data/acquire.py TAG. Indices following
// spgNN distinguish source configurations and are not part of this tag.
inline bool valid_parent_tag(std::string_view tag) {
    const auto first = tag.find('_');
    if (!first || first == tag.npos) return false;
    for (size_t i = 0; i < first; ++i)
        if (!(tag[i] >= 'A' && tag[i] <= 'Z') && !(tag[i] >= '0' && tag[i] <= '9')) return false;
    size_t i = first + 1;
    while (i < tag.size() && tag[i] >= '0' && tag[i] <= '9') ++i;
    if (i == first+1 || tag.substr(i,4) != "_spg" || i+4 >= tag.size()) return false;
    for (i += 4; i < tag.size(); ++i)
        if (tag[i] < '0' || tag[i] > '9') return false;
    return true;
}

inline bool parse_parent_sid(std::string_view sid, int sites, ParentKey& key) {
    if (sites <= 0 || sid.size() <= 13 || sid.substr(0,3) != "agm" || sid[12] != '_') return false;
    uint32_t id = 0;
    for (size_t i = 3; i < 12; ++i) {
        if (sid[i] < '0' || sid[i] > '9') return false;
        id = 10*id + unsigned(sid[i]-'0');
    }
    const auto spg = sid.find("_spg",13);
    if (spg == sid.npos) return false;
    const auto end = sid.find('_',spg+4);
    if (end == sid.npos || end+1 == sid.size() || sid.find_first_of(" \t\r\n\"") != sid.npos) return false;
    auto tag = sid.substr(13,end-13);
    if (!valid_parent_tag(tag)) return false;
    key.agm = id;
    key.sites = sites;
    key.tag.assign(tag.data(),tag.size());
    return true;
}

inline bool load_extxyz_checked(
    const std::string& path, std::vector<Frame>& frames_out,
    const std::string& default_head = "default",
    const std::string& default_source = "teacher",
    double head_w = 1.0,
    std::string* err_out = nullptr, int threads = 1, std::vector<ParentKey>* parent_keys = nullptr)
{
    const size_t key_start = parent_keys ? parent_keys->size() : 0;
    auto fail = [&](const std::string& msg) -> bool {
        if (parent_keys) parent_keys->resize(key_start);
        if (err_out) *err_out = msg;
        return false;
    };
    frames_out.clear();
    if (!std::isfinite(head_w) || head_w <= 0.0) return fail("extxyz: invalid head weight");

    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) return fail("extxyz: cannot open " + path);
    std::fseek(fp, 0, SEEK_END);
    long sz = std::ftell(fp);
    if (sz < 0) { std::fclose(fp); return fail("extxyz: ftell failed on " + path); }
    std::fseek(fp, 0, SEEK_SET);
    std::string buf((size_t)sz, '\0');
    if (sz > 0 && std::fread(&buf[0], 1, (size_t)sz, fp) != (size_t)sz) {
        std::fclose(fp);
        return fail("extxyz: read failed on " + path);
    }
    std::fclose(fp);

    std::vector<char*> lines;
    size_t p = 0;
    while (p < buf.size()) {
        size_t e = buf.find('\n', p);
        if (e == std::string::npos) e = buf.size();
        else buf[e] = '\0';
        if (e > p && buf[e - 1] == '\r') buf[e - 1] = '\0';
        lines.push_back(buf.data() + p);
        p = e + 1;
    }

    struct Start { size_t line; int count; };
    std::vector<Start> starts;
    std::vector<const char*> count_fields;
    for (size_t li = 0; li < lines.size();) {
        split_atom_row(lines[li], count_fields);
        if (count_fields.empty()) { ++li; continue; }
        int n = 0;
        if (count_fields.size() != 1 || !parse_strict_int(count_fields[0], n) || n <= 0)
            return fail("extxyz: invalid atom count at line " + std::to_string(li + 1) + " in " + path);
        if (li + 2 + size_t(n) > lines.size())
            return fail("extxyz: truncated frame at line " + std::to_string(li + 1) + " in " + path);
        starts.push_back({li, n});
        li += 2 + size_t(n);
    }
    if (starts.empty()) return fail("extxyz: empty file (0 frames) " + path);
    frames_out.resize(starts.size());
    if (parent_keys) parent_keys->resize(key_start + starts.size());
    auto parse = [&](size_t index, std::vector<const char*>& tk, std::string& error) {
        auto fail = [&](std::string message) { error = std::move(message); return false; };
        const size_t li = starts[index].line;
        const int n = starts[index].count;
        const std::string hdr = lines[li + 1];
        Frame& f = frames_out[index];
        f.n = n;
        f.head_name = default_head;
        f.source_tag = default_source;

        std::string val;
        if (find_kv(hdr, "head", val)) f.head_name = val;
        if (find_kv(hdr, "source", val)) f.source_tag = val;
        if (parent_keys) {
            ParentKey& key = (*parent_keys)[key_start + index];
            key.sites = n;
            if (f.head_name != default_head || (default_head != "matpes" && default_head != "omat24"))
                return fail("extxyz: invalid parent-draw TRAIN head at line " + std::to_string(li+2));
            const bool sid = find_kv(hdr,"sid",val);
            if (default_head == "omat24") {
                if (!sid || hdr.find("sid=",hdr.find("sid=")+4) != hdr.npos || !parse_parent_sid(val,n,key))
                    return fail("extxyz: missing, ambiguous or invalid OMat24 sid at line " + std::to_string(li+2));
            } else if (sid) {
                return fail("extxyz: unexpected sid on MatPES TRAIN frame at line " + std::to_string(li+2));
            }
        }

        double frame_w = 1.0;
        if (find_kv(hdr, "weight", val)) {
            if (!parse_strict_double(val, frame_w) || frame_w <= 0.0)
                return fail("extxyz: invalid frame weight '" + val + "' at line " + std::to_string(li + 2));
        }
        // Apply head_weight * frame_weight EXACTLY ONCE!
        f.weight = head_w * frame_w;

        bool has_lattice = false;
        if (find_kv(hdr, "Lattice", val)) {
            auto c = parse_nums(val);
            if (c.size() != 9)
                return fail("extxyz: Lattice must have 9 numbers at line " + std::to_string(li + 2));
            for (int k = 0; k < 9; ++k) {
                if (!std::isfinite(c[k])) return fail("extxyz: non-finite Lattice at line " + std::to_string(li + 2));
                f.cell[k] = c[k];
            }
            f.vol = std::fabs(det3x3(f.cell));
            has_lattice = true;
        } else {
            f.pbc[0] = f.pbc[1] = f.pbc[2] = 0;
            f.vol = 0.0;
        }
        if (find_kv(hdr, "pbc", val)) {
            int d = 0;
            for (char ch : val) {
                if (ch == 'T' || ch == 't' || ch == '1') { if (d < 3) f.pbc[d++] = 1; }
                else if (ch == 'F' || ch == 'f' || ch == '0') { if (d < 3) f.pbc[d++] = 0; }
            }
            if (d != 3) return fail("extxyz: malformed pbc at line " + std::to_string(li + 2));
        }
        bool has_pbc = (f.pbc[0] || f.pbc[1] || f.pbc[2]);
        if (has_pbc) {
            double tmp_inv[9];
            if (!has_lattice || f.vol <= 1e-9 || !inv3x3(f.cell, tmp_inv))
                return fail("extxyz: invalid/singular periodic cell at line " + std::to_string(li + 2) + " in " + path);
        }

        if (find_kv(hdr, "REF_energy", val) || find_kv(hdr, "energy", val)) {
            if (!parse_strict_double(val, f.E))
                return fail("extxyz: non-finite energy at line " + std::to_string(li + 2));
            f.has_E = true;
        }
        if (find_kv(hdr, "REF_stress", val) || find_kv(hdr, "stress", val)) {
            auto sv = parse_nums(val);
            if (sv.size() == 9) { for (int k = 0; k < 9; ++k) f.S[k] = sv[k]; f.has_S = true; }
            else if (sv.size() == 6) {
                f.S[0]=sv[0]; f.S[4]=sv[1]; f.S[8]=sv[2];
                f.S[5]=f.S[7]=sv[3]; f.S[2]=f.S[6]=sv[4]; f.S[1]=f.S[3]=sv[5];
                f.has_S = true;
            } else {
                return fail("extxyz: stress must have 6 or 9 numbers at line " + std::to_string(li + 2));
            }
        } else if (find_kv(hdr, "REF_virial", val) || find_kv(hdr, "virial", val)) {
            auto sv = parse_nums(val);
            double invV = (f.vol > 1e-9) ? (-1.0 / f.vol) : 0.0;
            if (invV != 0.0 && sv.size() == 9) {
                for (int k = 0; k < 9; ++k) f.S[k] = sv[k] * invV;
                f.has_S = true;
            } else if (invV != 0.0 && sv.size() == 6) {
                f.S[0]=sv[0]*invV; f.S[4]=sv[1]*invV; f.S[8]=sv[2]*invV;
                f.S[5]=f.S[7]=sv[3]*invV; f.S[2]=f.S[6]=sv[4]*invV; f.S[1]=f.S[3]=sv[5]*invV;
                f.has_S = true;
            }
        }

        int col_sp = 0, col_pos = 1, col_F = -1;
        if (find_kv(hdr, "Properties", val)) parse_properties(val, col_sp, col_pos, col_F);
        int req_cols = std::max(col_sp + 1, col_pos + 3);
        if (col_F >= 0) req_cols = std::max(req_cols, col_F + 3);

        f.Z.resize(n);
        f.pos.resize(3 * n);
        if (col_F >= 0) { f.F.resize(3 * n); f.has_F = true; }

        for (int i = 0; i < n; ++i) {
            split_atom_row(lines[li + 2 + i], tk);
            if ((int)tk.size() < req_cols)
                return fail("extxyz: short atom row at line " + std::to_string(li + 3 + i) + " in " + path);
            int z = symbol_to_z(tk[col_sp]);
            if (z < 0) {
                if (!parse_strict_int(tk[col_sp], z) || z < 1 || z > MAX_Z)
                    return fail("extxyz: unknown species '" + std::string(tk[col_sp]) + "' at line " + std::to_string(li + 3 + i));
            }
            f.Z[i] = z;
            for (int d = 0; d < 3; ++d) {
                if (!parse_finite_field(tk[col_pos + d], f.pos[3*i + d]))
                    return fail("extxyz: invalid pos at line " + std::to_string(li + 3 + i));
            }
            if (col_F >= 0) {
                for (int d = 0; d < 3; ++d) {
                    if (!parse_finite_field(tk[col_F + d], f.F[3*i + d]))
                        return fail("extxyz: invalid force at line " + std::to_string(li + 3 + i));
                }
            }
        }
        return true;
    };
    auto error = frame_ranges(starts.size(), threads, [&](size_t begin, size_t end) {
        std::vector<const char*> fields;
        std::string reason;
        for (size_t i = begin; i < end; ++i)
            if (!parse(i, fields, reason)) break;
        return reason;
    });
    if (!error.empty()) {
        frames_out.clear();
        return fail(error);
    }
    return true;
}

inline std::vector<Frame> load_extxyz(
    const std::string& path, const std::string& default_head = "default",
    const std::string& default_source = "teacher", double default_w = 1.0)
{
    std::vector<Frame> frs;
    std::string err;
    if (!load_extxyz_checked(path, frs, default_head, default_source, default_w, &err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        std::exit(1);
    }
    return frs;
}

// ---- Universal C^2 ZBL close-contact cores ----
__host__ __device__ __forceinline__ int g1_sym_pair(int a, int b, int S) {
    int lo = (a < b) ? a : b;
    int hi = (a < b) ? b : a;
    return lo * S - ((lo * (lo - 1)) >> 1) + (hi - lo);
}

// Ziegler, Biersack & Littmark, The Stopping and Range of Ions in Matter
// (1985), universal screening. Mode 2 is our C2 truncation, not part of ZBL.
// The geometric mean keeps unequal-size pairs inside the additive bond scale.
struct ZblPair {
    double rs, zz, au;
    double y[4], weight[4], quad;
};

inline ZblPair make_zbl_pair(int zi, int zj, int mode) {
    ZblPair p{};
    if (mode == 4) {
        p.rs=6; p.zz=zi; p.au=zj;
        return p;
    }
    if (mode == 3) {
        // GPUMD radii (Grimme et al., JCP 132, 154104 (2010), Table I,
        // including k2=4/3), indexed by atomic number on our H..Ac domain.
        // Wu et al. arXiv:2612.16718 S26; constants at mirap v1.0.0
        // mirap/common/constants.py and _zbl_charges in mirap/model.py.
        static constexpr double radius[] = {0,
            .426667,.613333,1.6,1.25333,1.02667,1.,.946667,.84,.853333,.893333,
            1.86667,1.66667,1.50667,1.38667,1.46667,1.36,1.32,1.28,2.34667,2.05333,
            1.77333,1.62667,1.61333,1.46667,1.42667,1.38667,1.33333,1.32,1.34667,1.45333,
            1.49333,1.45333,1.53333,1.46667,1.52,1.56,2.52,2.22667,1.96,1.85333,
            1.76,1.65333,1.53333,1.50667,1.50667,1.44,1.53333,1.64,1.70667,1.68,
            1.68,1.64,1.76,1.74667,2.78667,2.34667,2.16,1.96,2.10667,2.09333,
            2.08,2.06667,2.01333,2.02667,2.01333,2.,1.98667,1.98667,1.97333,2.04,
            1.94667,1.82667,1.74667,1.64,1.57333,1.54667,1.48,1.49333,1.50667,1.76,
            1.73333,1.73333,1.81333,1.74667,1.84,1.89333,2.68,2.41333,2.22667
        };
        static_assert(sizeof(radius)/sizeof(double)==MAX_Z+1);
        p.rs = std::min(2.5, .7*(radius[zi]+radius[zj]));
        const double inv_a = 2.134563*(std::pow(double(zi),.23)+std::pow(double(zj),.23));
        constexpr double w[] = {.18175,.50986,.28022,.02817};
        constexpr double b[] = {3.1998,.94229,.4029,.20162};
        for (int k=0;k<4;++k) {
            p.weight[k] = .5*14.399645*zi*zj*w[k];
            p.y[k] = -b[k]*inv_a;
        }
        return p;
    }
    p.rs = mode == 2 ? 1.8 * std::sqrt(kCovRad[zi]*kCovRad[zj])
                     : 0.65 * (kCovRad[zi]+kCovRad[zj]);
    p.zz = double(zi*zj);
    p.au = 0.8854 * 0.529177210903 / (std::pow(double(zi),0.23) + std::pow(double(zj),0.23));
    if (mode == 2) {
        for (int k=0; k<4; ++k) {
            double y = p.y[k] = ZBL_D[k] * p.rs / p.au;
            p.weight[k] = 0.5 * ZBL_KE * p.zz * ZBL_C[k] * std::exp(-y);
            p.quad += p.weight[k] * (1.0 + y + 0.5*y*y);
        }
    }
    return p;
}

// U(r) - T2[U](r;R) for r<R, zero beyond, directed half energy.
// Write t=(R-r)/R, y=lambda R. Multiplying by r leaves a positive sum of
// exp(yt)-1-yt-(yt)^2/2 + (1+y+y^2/2)t^3. Differentiate this same numerator;
// unlike direct subtraction, both energy and repulsion retain sign at the join.
__host__ __device__ inline void eval_shifted_zbl(const ZblPair& p, double r, double& v, double& dv_dr) {
    if (r >= p.rs) { v = dv_dr = 0.0; return; }
    const double t = (p.rs-r)/p.rs;
    double n = p.quad*t*t*t, dn = 3.0*p.quad*t*t;
    #pragma unroll
    for (int k=0; k<4; ++k) {
        const double x = p.y[k]*t;
        // Through x^8 (relative remainder < 5e-15 for x < 0.025).
        double rem, slope;
        if (x < 0.025) {
            rem = x*x*x/6.0 * (1.0+x/4.0*(1.0+x/5.0*(1.0+x/6.0*(1.0+x/7.0*(1.0+x/8.0)))));
            const double x4 = x*x*x*x;
            slope = 0.5*x*x + rem - x4*x4/40320.0;
        } else {
            slope = exp(x)-1.0-x;
            rem = slope-0.5*x*x;
        }
        n += p.weight[k]*rem;
        dn += p.weight[k]*p.y[k]*slope;
    }
    v = n/r;
    dv_dr = -(dn/p.rs + v)/r;
}

// Directed half energy. S26 switches from r=0, without an S27 takeover
// for OMat24. Derive the force from that same cosine and exponential sum.
__host__ __device__ inline void eval_mirap_zbl(const ZblPair& p,double r,double& v,double& dv) {
    if (r>=p.rs) { v=dv=0; return; }
    double u=0, du=0;
    for (int k=0;k<4;++k) {
        const double a = p.weight[k]*exp(p.y[k]*r);
        u+=a; du+=p.y[k]*a;
    }
    const double t=3.14159265358979323846/p.rs;
    const double f=.5*(1+cos(t*r));
    v=u*f/r;
    dv=(du*f-.5*t*sin(t*r)*u-v)/r;
}

// FACTO's full pair energy is counted on both directed arcs.
__host__ __device__ inline void eval_facto_zbl(const ZblPair& p,double r,double& v,double& dv) {
    v=.5*loup_f::facto::repulsion(int(p.zz),int(p.au),r,dv);
    dv*=.5;
}

struct ZblTable {
    int mode, S;
    std::vector<ZblPair> pairs;
    ZblTable(int mode, const Vocab& vocab) : mode(mode), S(vocab.S), pairs(mode ? S*(S+1)/2 : 0) {
        if (!mode) return;
        for (int i=0; i<S; ++i) for (int j=i; j<S; ++j)
            pairs[g1_sym_pair(i,j,S)] = make_zbl_pair(vocab.sp_z[i],vocab.sp_z[j],mode);
    }
    const ZblPair& operator()(int i, int j) const { return pairs[g1_sym_pair(i,j,S)]; }
};

inline void eval_legacy_zbl(const ZblPair& p, double r, double& v, double& dv_dr) {
    const double rs = p.rs;
    if (r <= 1e-12 || r >= rs) { v = 0.0; dv_dr = 0.0; return; }
    const double inv_rs = 1.0 / rs;
    const double u = r * inv_rs;
    const double u2 = u * u, u5 = u2 * u2 * u, u6 = u5 * u;
    const double tau  = 1.0 - 28.0 * u6 + 48.0 * u6 * u - 21.0 * u6 * u2;
    const double dtau = (-168.0 * u5 + 336.0 * u6 - 168.0 * u6 * u) * inv_rs;
    const double inv_au = 1.0 / p.au;
    const double x = r * inv_au;
    double ph = 0.0, dph = 0.0;
    for (int k = 0; k < 4; ++k) {
        double ex = ZBL_C[k] * std::exp(-ZBL_D[k] * x);
        ph  += ex;
        dph -= (ZBL_D[k] * inv_au) * ex;
    }
    const double invr = 1.0 / r;
    const double c = 0.5 * ZBL_KE * p.zz; // 0.5 for directed edge sum
    v     = c * invr * ph * tau;
    dv_dr = c * (-ph * tau * invr * invr + (dph * tau + ph * dtau) * invr);
}

// ---- Exact Periodic (arbitrary supercell image search) + Non-Periodic CSR Neighbor Builder ----
struct CsrTarget {
    EdgeList& edges;
    double cutoff;
};

// Enumerate the largest image box once. Filtering in (i,j,sx,sy,sz) order
// gives each list the same rows and displacements as a separate traversal.
template<size_t K>
inline void build_frame_csrs(const Frame& f, const CsrTarget (&targets)[K]) {
    const int N = f.n;
    double rc = 0.0, cutoff2[K];
    for (size_t k = 0; k < K; ++k) {
        EdgeList& out = targets[k].edges;
        out.cutoff = targets[k].cutoff;
        out.row.assign(N + 1, 0);
        out.col.clear(); out.dx.clear(); out.dy.clear(); out.dz.clear();
        cutoff2[k] = out.cutoff > 0.0 ? out.cutoff * out.cutoff : 0.0;
        rc = std::max(rc, out.cutoff);
    }
    if (rc <= 0.0 || N == 0) return;

    const double rc2 = rc * rc;
    double cell_inv[9] = {};
    double rc_over_h[3] = {0.0, 0.0, 0.0};
    bool has_pbc = (f.pbc[0] || f.pbc[1] || f.pbc[2]);
    if (has_pbc) {
        if (std::fabs(det3x3(f.cell)) <= 1e-9 || !inv3x3(f.cell, cell_inv)) {
            std::fprintf(stderr, "build_frame_csr: invalid/singular periodic cell (vol=%.3e)\n", f.vol);
            std::exit(1);
        }
        for (int d = 0; d < 3; ++d) {
            if (!f.pbc[d]) continue;
            // Perpendicular height h_d = 1 / ||(cell_inv)[:, d]|| -> rc / h_d = rc * ||(cell_inv)[:, d]||
            double n2 = cell_inv[0*3+d]*cell_inv[0*3+d] + cell_inv[1*3+d]*cell_inv[1*3+d] + cell_inv[2*3+d]*cell_inv[2*3+d];
            rc_over_h[d] = rc * std::sqrt(n2);
        }
    }

    // Exact unwrapped periodic image search: bound lattice shifts per pair using fractional displacement
    // df_d = (r_j - r_i) . (cell_inv)[:, d] -> s_d in [ceil(-df_d - rc/h_d), floor(-df_d + rc/h_d)]
    for (int i = 0; i < N; ++i) {
        const double xi = f.pos[3*i+0], yi = f.pos[3*i+1], zi = f.pos[3*i+2];
        for (int j = 0; j < N; ++j) {
            const double rx = f.pos[3*j+0] - xi;
            const double ry = f.pos[3*j+1] - yi;
            const double rz = f.pos[3*j+2] - zi;
            int slo[3] = {0, 0, 0}, shi[3] = {0, 0, 0};
            if (has_pbc) {
                for (int d = 0; d < 3; ++d) {
                    if (!f.pbc[d]) continue;
                    double df = rx*cell_inv[0*3+d] + ry*cell_inv[1*3+d] + rz*cell_inv[2*3+d];
                    slo[d] = (int)std::ceil(-df - rc_over_h[d] - 1e-9);
                    shi[d] = (int)std::floor(-df + rc_over_h[d] + 1e-9);
                }
            }
            for (int sx = slo[0]; sx <= shi[0]; ++sx) {
                for (int sy = slo[1]; sy <= shi[1]; ++sy) {
                    for (int sz = slo[2]; sz <= shi[2]; ++sz) {
                        if (i == j && sx == 0 && sy == 0 && sz == 0) continue;
                        double shx = sx*f.cell[0] + sy*f.cell[3] + sz*f.cell[6];
                        double shy = sx*f.cell[1] + sy*f.cell[4] + sz*f.cell[7];
                        double shz = sx*f.cell[2] + sy*f.cell[5] + sz*f.cell[8];
                        double dx = rx + shx;
                        double dy = ry + shy;
                        double dz = rz + shz;
                        double r2 = dx*dx + dy*dy + dz*dz;
                        if (!(r2 > 1e-18 && r2 < rc2)) continue;
                        for (size_t k = 0; k < K; ++k) {
                            if (r2 >= cutoff2[k]) continue;
                            EdgeList& out = targets[k].edges;
                            out.col.push_back(j);
                            out.dx.push_back(dx);
                            out.dy.push_back(dy);
                            out.dz.push_back(dz);
                        }
                    }
                }
            }
        }
        for (const auto& target : targets)
            target.edges.row[i+1] = (int)target.edges.col.size();
    }
}

inline void build_frame_csr(const Frame& f, double rc, EdgeList& out) {
    build_frame_csrs(f, {{out, rc}});
}

inline void build_frame_neighbors(Frame& f, double rc1, double rc2, double rc_tail) {
    if (rc_tail > 0.0)
        build_frame_csrs(f, {{f.csr1, rc1}, {f.csr2, rc2}, {f.csr_tail, rc_tail}});
    else
        build_frame_csrs(f, {{f.csr1, rc1}, {f.csr2, rc2}});
}

inline void precompute_frame_zbl(Frame& f, const ZblTable& core) {
    f.E_zbl = 0.0;
    f.F_zbl.assign(3 * f.n, 0.0);
    for (int k = 0; k < 6; ++k) f.W_zbl[k] = 0.0;
    if (!core.mode) return;
    const EdgeList& el = f.csr2.cutoff >= f.csr1.cutoff ? f.csr2 : f.csr1;
    for (int i = 0; i < f.n; ++i) {
        // The largest diagonal radius bounds every mixed pair on this frame.
        int a = f.sp[i];
        if (core.mode == 2 && core(a,a).rs > el.cutoff) {
            std::fprintf(stderr, "ZBL 2: cutoff %.8g truncates core %.8g for active Z=%d\n",
                         el.cutoff, core(a,a).rs, f.Z[i]);
            std::exit(1);
        }
        for (int e = el.row[i]; e < el.row[i + 1]; ++e) {
            int j = el.col[e];
            double dx = el.dx[e], dy = el.dy[e], dz = el.dz[e];
            const auto& p = core(a,f.sp[j]);
            double r2 = dx*dx + dy*dy + dz*dz;
            if (r2 >= p.rs*p.rs) continue;
            double r = std::sqrt(r2), v, dv;
             if (core.mode == 2) eval_shifted_zbl(p,r,v,dv);
            else if (core.mode == 3) eval_mirap_zbl(p,r,v,dv);
            else if (core.mode == 4) eval_facto_zbl(p,r,v,dv);
             else eval_legacy_zbl(p,r,v,dv);
            if (v == 0.0 && dv == 0.0) continue;
            f.E_zbl += v;
            // v already has 0.5 factor -> total pair potential is 2*v, so dE/dd_ij = 2*dv * d/r
            double g = 2.0 * dv / r;
            double gx = g * dx, gy = g * dy, gz = g * dz;
            f.F_zbl[3*i+0] += gx; f.F_zbl[3*i+1] += gy; f.F_zbl[3*i+2] += gz;
            f.W_zbl[0] += 0.5 * gx * dx; f.W_zbl[1] += 0.5 * gy * dy; f.W_zbl[2] += 0.5 * gz * dz;
            f.W_zbl[3] += 0.5 * gx * dy; f.W_zbl[4] += 0.5 * gx * dz; f.W_zbl[5] += 0.5 * gy * dz;
        }
    }
}

// Local-only fits need the longer list solely for the core, e.g. Cs-Cs
// reaches 4.392 A at a learned cutoff of 4.2 A. Never upload that list.
inline void prepare_frame(Frame& f, double rc1, double rc2, double tail, bool packet, const ZblTable& core) {
    if (packet || tail > 0) {
        build_frame_neighbors(f,rc1,rc2,tail);
    } else {
        const bool longer = core.mode && rc2 > rc1 &&
            std::any_of(f.sp.begin(),f.sp.end(),[&](int a){ return core(a,a).rs > rc1; });
        if (longer) build_frame_neighbors(f,rc1,rc2,0);
        else {
            f.csr2 = {};
            build_frame_csr(f,rc1,f.csr1);
        }
    }
    precompute_frame_zbl(f,core);
    if (!packet) f.csr2 = {};
}

// ---- Exact FP64 Dense Symmetric Linear Solver (Gaussian elimination w/ partial pivoting) ----
inline bool solve_linear_f64(int n, std::vector<double> A, std::vector<double> b, std::vector<double>& x) {
    x.assign(n, 0.0);
    if (n <= 0) return true;
    for (int i = 0; i < n; ++i) {
        int piv = i;
        double mx = std::fabs(A[i * n + i]);
        for (int r = i + 1; r < n; ++r) {
            double v = std::fabs(A[r * n + i]);
            if (v > mx) { mx = v; piv = r; }
        }
        if (mx < 1e-18) return false;
        if (piv != i) {
            for (int c = i; c < n; ++c) std::swap(A[i*n + c], A[piv*n + c]);
            std::swap(b[i], b[piv]);
        }
        double inv = 1.0 / A[i * n + i];
        for (int r = i + 1; r < n; ++r) {
            double fac = A[r * n + i] * inv;
            if (fac == 0.0) continue;
            for (int c = i + 1; c < n; ++c) A[r*n + c] -= fac * A[i*n + c];
            b[r] -= fac * b[i];
        }
    }
    for (int i = n - 1; i >= 0; --i) {
        double s = b[i];
        for (int c = i + 1; c < n; ++c) s -= A[i*n + c] * x[c];
        x[i] = s / A[i * n + i];
    }
    return true;
}

// Fit per-head atomic reference energies e0[head][sp] by ridge LSQ on (E - E_zbl)
inline void fit_per_head_e0(const std::vector<Frame>& train_frames, Vocab& vocab, double ridge = 1e-6) {
    const int S = vocab.S;
    const int H = vocab.n_heads;
    vocab.e0.assign((size_t)H * S, 0.0);
    for (int h = 0; h < H; ++h) {
        std::vector<double> ATA((size_t)S * S, 0.0), ATy(S, 0.0);
        int n_fr = 0;
        double fraction[MAX_Z] = {};
        int active[MAX_Z];
        for (const auto& f : train_frames) {
            if (f.head_id != h || !f.has_E) continue;
            int n_active = 0;
            for (int s : f.sp)
                if (fraction[s]++ == 0.0) active[n_active++] = s;
            for (int i = 0; i < n_active; ++i) fraction[active[i]] /= double(f.n);
            double y = (f.E - f.E_zbl) / double(f.n);
            // Keep frame order and the original FP64 operations for each nonzero entry.
            for (int i = 0; i < n_active; ++i) {
                int a = active[i];
                double wa = f.weight * fraction[a];
                ATy[a] += wa * y;
                for (int j = 0; j < n_active; ++j) {
                    int b = active[j];
                    ATA[a * S + b] += wa * fraction[b];
                }
            }
            for (int i = 0; i < n_active; ++i) fraction[active[i]] = 0.0;
            ++n_fr;
        }
        if (n_fr == 0) continue;
        for (int a = 0; a < S; ++a) ATA[a * S + a] += ridge;
        std::vector<double> sol;
        if (solve_linear_f64(S, std::move(ATA), std::move(ATy), sol)) {
            for (int a = 0; a < S; ++a) vocab.e0[(size_t)h * S + a] = sol[a];
        }
    }
}

// Assign vocab indices, head IDs, CSR neighbor lists, and ZBL baselines to frames
inline void prepare_frames(
    std::vector<Frame>& frames, Vocab& vocab,
    double rc1, double rc2, double rc_tail, int zbl_on, bool add_to_vocab)
{
    for (auto& f : frames) {
        if (add_to_vocab) {
            f.head_id = vocab.get_or_add_head(f.head_name, 1.0);
        } else {
            f.head_id = 0;
            for (int h = 0; h < vocab.n_heads; ++h)
                if (vocab.head_names[h] == f.head_name) { f.head_id = h; break; }
        }
        f.sp.resize(f.n);
        for (int i = 0; i < f.n; ++i) {
            if (add_to_vocab) f.sp[i] = vocab.get_or_add_z(f.Z[i]);
            else {
                int s = (f.Z[i] >= 1 && f.Z[i] <= MAX_Z) ? vocab.z_to_sp[f.Z[i]] : -1;
                if (s < 0) {
                    std::fprintf(stderr, "extxyz: unseen Z=%d in validation set\n", f.Z[i]);
                    std::exit(1);
                }
                f.sp[i] = s;
            }
        }
        build_frame_neighbors(f, rc1, rc2, rc_tail);
    }
    const ZblTable core(zbl_on,vocab);
    for (auto& f : frames) precompute_frame_zbl(f,core);
}

// Synthetic multi-head test batch (Head 0: periodic crystal w/ asymmetric lmax={2,3,4} + 0.85 A contact;
// Head 1: non-periodic molecule pbc=0 0 0) for self-contained --gradcheck and smoke tests!
inline std::vector<Frame> make_synthetic_multihead_frames(
    int n_cryst, int n_mol, uint64_t seed)
{
    Rng64 rng(seed);
    std::vector<Frame> out;

    // Head 0: periodic multi-element crystal (Z = {8(O,lmax=3), 22(Ti,lmax=4), 38(Sr,lmax=2), 1(H,lmax=2), 74(W,lmax=4)})
    const int z_cryst[5] = {8, 22, 38, 1, 74};
    for (int fi = 0; fi < n_cryst; ++fi) {
        Frame f;
        f.n = 16;
        f.head_name = "omat_cryst";
        f.source_tag = "teacher";
        f.weight = 1.0;
        double L = 7.4 + rng.unif(-0.2, 0.2);
        f.cell[0]=L; f.cell[1]=0.15; f.cell[2]=0.0;
        f.cell[3]=0.0; f.cell[4]=L; f.cell[5]=0.10;
        f.cell[6]=0.05; f.cell[7]=0.0; f.cell[8]=L;
        f.vol = std::fabs(det3x3(f.cell));
        f.pbc[0] = f.pbc[1] = f.pbc[2] = 1;
        f.Z.resize(f.n); f.pos.resize(3 * f.n); f.F.assign(3 * f.n, 0.0);
        f.has_E = f.has_F = f.has_S = true;

        int idx = 0;
        for (int ix = 0; ix < 2; ++ix)
            for (int iy = 0; iy < 2; ++iy)
                for (int iz = 0; iz < 4 && idx < f.n; ++iz) {
                    f.Z[idx] = z_cryst[(idx + fi) % 5];
                    f.pos[3*idx+0] = (ix + 0.5) * (L * 0.5) + rng.unif(-0.35, 0.35);
                    f.pos[3*idx+1] = (iy + 0.5) * (L * 0.5) + rng.unif(-0.35, 0.35);
                    f.pos[3*idx+2] = (iz + 0.5) * (L * 0.25) + rng.unif(-0.25, 0.25);
                    ++idx;
                }
        // Inject a 0.85 A close-contact pair on frame 0 so ZBL is actively exercised!
        if (fi == 0 && f.n >= 2) {
            f.pos[3*1+0] = f.pos[3*0+0] + 0.55;
            f.pos[3*1+1] = f.pos[3*0+1] + 0.45;
            f.pos[3*1+2] = f.pos[3*0+2] + 0.466;
        }
        out.push_back(std::move(f));
    }

    // Head 1: non-periodic molecule (pbc = 0 0 0, e.g. OMol25 style C-H-O-N-Fe cluster)
    const int z_mol[5] = {6, 1, 8, 7, 26};
    for (int fi = 0; fi < n_mol; ++fi) {
        Frame f;
        f.n = 12;
        f.head_name = "omol_dft";
        f.source_tag = "dft";
        f.weight = 1.0;
        f.pbc[0] = f.pbc[1] = f.pbc[2] = 0;
        f.vol = 1000.0;
        f.Z.resize(f.n); f.pos.resize(3 * f.n); f.F.assign(3 * f.n, 0.0);
        f.has_E = f.has_F = true;
        f.has_S = false;
        for (int i = 0; i < f.n; ++i) {
            f.Z[i] = z_mol[(i + fi) % 5];
            double ang = 6.2831853 * double(i) / double(f.n);
            double rad = 1.8 + 0.6 * (i % 3);
            f.pos[3*i+0] = rad * std::cos(ang) + rng.unif(-0.25, 0.25);
            f.pos[3*i+1] = rad * std::sin(ang) + rng.unif(-0.25, 0.25);
            f.pos[3*i+2] = 0.8 * ((i % 3) - 1) + rng.unif(-0.25, 0.25);
        }
        out.push_back(std::move(f));
    }
    return out;
}

inline bool read_extxyz_checked(
    const std::string& path, Vocab& vocab, const std::string& head_name, double weight,
    bool add_to_vocab, std::vector<Frame>& out_frames, std::string* err_out = nullptr, int threads = 1,
    std::vector<ParentKey>* parent_keys = nullptr)
{
    const size_t key_start = parent_keys ? parent_keys->size() : 0;
    if (!load_extxyz_checked(path, out_frames, head_name, "teacher", weight, err_out, threads, parent_keys))
        return false;
    for (auto& f : out_frames) {
        if (add_to_vocab) {
            f.head_id = vocab.get_or_add_head(f.head_name, weight);
        } else {
            int found_h = -1;
            for (int h = 0; h < vocab.n_heads; ++h)
                if (vocab.head_names[h] == f.head_name) { found_h = h; break; }
            if (found_h < 0) {
                if (err_out) *err_out = "extxyz: unseen head '" + f.head_name + "' in " + path;
                if (parent_keys) parent_keys->resize(key_start);
                return false;
            }
            f.head_id = found_h;
        }
        f.sp.resize(f.n);
        for (int i = 0; i < f.n; ++i) {
            if (add_to_vocab) {
                f.sp[i] = vocab.get_or_add_z(f.Z[i]);
            } else {
                int s = (f.Z[i] >= 1 && f.Z[i] <= MAX_Z) ? vocab.z_to_sp[f.Z[i]] : -1;
                if (s < 0) {
                    if (err_out) *err_out = "extxyz: unseen Z=" + std::to_string(f.Z[i]) + " in " + path;
                    if (parent_keys) parent_keys->resize(key_start);
                    return false;
                }
                f.sp[i] = s;
            }
        }
    }
    return true;
}

inline std::vector<Frame> read_extxyz(
    const std::string& path, Vocab& vocab, const std::string& head_name, double weight = 1.0,
    bool add_to_vocab = true)
{
    std::vector<Frame> frs;
    std::string err;
    if (!read_extxyz_checked(path, vocab, head_name, weight, add_to_vocab, frs, &err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        std::exit(1);
    }
    return frs;
}

inline void apply_lmax_overrides(Vocab& vocab, const std::map<int, int>& ov) {
    for (int s = 0; s < vocab.S; ++s) {
        auto it = ov.find(vocab.sp_z[s]);
        if (it != ov.end()) {
            int l = std::max(2, std::min(4, it->second));
            vocab.sp_lmax[s] = l;
        }
    }
}

inline double compute_train_force_rms(const std::vector<Frame>& frames) {
    double s2 = 0.0;
    size_t cnt = 0;
    for (const auto& f : frames) {
        if (!f.has_F) continue;
        for (int k = 0; k < 3 * f.n; ++k) {
            double fz = ((size_t)k < f.F_zbl.size()) ? f.F_zbl[k] : 0.0;
            double v = f.F[k] - fz;
            s2 += v * v;
            ++cnt;
        }
    }
    if (cnt == 0) return 1.0;
    return std::max(0.05, std::sqrt(s2 / double(cnt)));
}

// Smooth conservative multi-species synthetic teacher PES (species-dependent Morse + long-range tail + ZBL)
// so --smoke and gate1a_ridge --smoke train on physically consistent exact E/F/S!
inline std::vector<Frame> make_synthetic_dataset(Vocab& vocab, int n_cryst, int n_mol, uint64_t seed) {
    auto frs = make_synthetic_multihead_frames(n_cryst, n_mol, seed);
    const double rc_teach = 5.2;
    for (auto& f : frs) {
        f.head_id = vocab.get_or_add_head(f.head_name, f.weight);
        f.sp.resize(f.n);
        for (int i = 0; i < f.n; ++i) f.sp[i] = vocab.get_or_add_z(f.Z[i]);
    }
    const ZblTable core(1,vocab);
    for (auto& f : frs) {
        build_frame_neighbors(f, 4.2, rc_teach, 0.0);
        const EdgeList& el = f.csr2;
        f.E = 0.0;
        f.F.assign(3 * f.n, 0.0);
        double W6[6] = {};
        // Head-dependent e0 offset
        for (int i = 0; i < f.n; ++i) f.E += -1.5 - 0.12 * f.Z[i] + 0.35 * f.head_id;

        for (int i = 0; i < f.n; ++i) {
            for (int e = el.row[i]; e < el.row[i + 1]; ++e) {
                int j = el.col[e];
                double dx = el.dx[e], dy = el.dy[e], dz = el.dz[e];
                double r2 = dx*dx + dy*dy + dz*dz;
                double r = std::sqrt(r2);
                if (r <= 1e-8 || r >= rc_teach) continue;
                double u = r / rc_teach;
                double t = 1.0 - u * u;
                double env = t * t * t;
                double denv_dr = -6.0 * t * t * u / rc_teach;

                double r0 = 1.75 + 0.015 * ((f.Z[i] + f.Z[j]) % 25);
                double D0 = 0.25 + 0.04 * ((f.Z[i] ^ f.Z[j]) % 7);
                double alp = 1.25;
                double ex = std::exp(-alp * (r - r0));
                double vm = D0 * (ex * ex - 2.0 * ex);
                double dvm = D0 * (-2.0 * alp * ex * ex + 2.0 * alp * ex);
                // Add a weak long-range 1/r^3-like tail active between 3.5..5.2 A so Stage 2 improves over Stage 1!
                double vlr = 0.08 * ((f.Z[i] % 3) - 1.0) * ((f.Z[j] % 3) - 1.0) * std::sin(1.4 * r);
                double dvlr = 0.08 * ((f.Z[i] % 3) - 1.0) * ((f.Z[j] % 3) - 1.0) * 1.4 * std::cos(1.4 * r);

                double v = 0.5 * (vm + vlr) * env;
                double dv_dr = 0.5 * ((dvm + dvlr) * env + (vm + vlr) * denv_dr);
                f.E += v;
                // Directed edge (i->j) has 2*dv_dr total contribution (half from i->j, half from j->i)
                double g = 2.0 * dv_dr / r;
                double gx = g * dx, gy = g * dy, gz = g * dz;
                f.F[3*i+0] += gx; f.F[3*i+1] += gy; f.F[3*i+2] += gz;
                W6[0] += 0.5 * gx * dx; W6[1] += 0.5 * gy * dy; W6[2] += 0.5 * gz * dz;
                W6[3] += 0.5 * gx * dy; W6[4] += 0.5 * gx * dz; W6[5] += 0.5 * gy * dz;
            }
        }
        // Add ZBL to synthetic teacher targets so ZBL subtraction recovers smooth residual!
        precompute_frame_zbl(f, core);
        f.E += f.E_zbl;
        for (int k = 0; k < 3 * f.n; ++k) f.F[k] += f.F_zbl[k];
        for (int k = 0; k < 6; ++k) W6[k] += f.W_zbl[k];
        if (f.has_S && f.vol > 1e-9) {
            double invV = 1.0 / f.vol;
            f.S[0] = W6[0]*invV; f.S[4] = W6[1]*invV; f.S[8] = W6[2]*invV;
            f.S[1] = f.S[3] = W6[3]*invV;
            f.S[2] = f.S[6] = W6[4]*invV;
            f.S[5] = f.S[7] = W6[5]*invV;
        }
    }
    return frs;
}

} // namespace loup_f_g1
