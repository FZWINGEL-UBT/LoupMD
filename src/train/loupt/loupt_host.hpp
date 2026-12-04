// Loup-T native trainer: host side (extXYZ frames, neighbour lists, molecular arms, ZBL switch, E0 fit).
// Spec: plans/loup-t-spec.md. Conventions follow FastLR-SK (loupgym/distill/fast_lrsk.py): an edge e = (i <- j)
// has vec_e = x_i - x_j + shift (receiver minus sender image), forces F_j += g_e, F_i -= g_e with g_e = dE/dvec_e.
#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <thread>
#include <vector>

namespace loupt {

// ASE covalent_radii and atomic_masses, Z = 0..86
static const double kCovRad[87] = {
    0.20, 0.31, 0.28, 1.28, 0.96, 0.84, 0.76, 0.71, 0.66, 0.57, 0.58, 1.66, 1.41, 1.21, 1.11, 1.07, 1.05, 1.02,
    1.06, 2.03, 1.76, 1.70, 1.60, 1.53, 1.39, 1.39, 1.32, 1.26, 1.24, 1.32, 1.22, 1.22, 1.20, 1.19, 1.20, 1.20,
    1.16, 2.20, 1.95, 1.90, 1.75, 1.64, 1.54, 1.47, 1.46, 1.42, 1.39, 1.45, 1.44, 1.42, 1.39, 1.39, 1.38, 1.39,
    1.40, 2.44, 2.15, 2.07, 2.04, 2.03, 2.01, 1.99, 1.98, 1.98, 1.96, 1.94, 1.92, 1.92, 1.89, 1.90, 1.87, 1.87,
    1.75, 1.70, 1.62, 1.51, 1.44, 1.41, 1.36, 1.36, 1.32, 1.45, 1.46, 1.48, 1.40, 1.50, 1.50};
static const double kMass[87] = {
    1.000000, 1.008000, 4.002602, 6.940000, 9.012183, 10.810000, 12.011000, 14.007000, 15.999000, 18.998403,
    20.179700, 22.989769, 24.305000, 26.981538, 28.085000, 30.973762, 32.060000, 35.450000, 39.948000, 39.098300,
    40.078000, 44.955908, 47.867000, 50.941500, 51.996100, 54.938044, 55.845000, 58.933194, 58.693400, 63.546000,
    65.380000, 69.723000, 72.630000, 74.921595, 78.971000, 79.904000, 83.798000, 85.467800, 87.620000, 88.905840,
    91.224000, 92.906370, 95.950000, 97.907210, 101.070000, 102.905500, 106.420000, 107.868200, 112.414000,
    114.818000, 118.710000, 121.760000, 127.600000, 126.904470, 131.293000, 132.905452, 137.327000, 138.905470,
    140.116000, 140.907660, 144.242000, 144.912760, 150.360000, 151.964000, 157.250000, 158.925350, 162.500000,
    164.930330, 167.259000, 168.934220, 173.054000, 174.966800, 178.490000, 180.947880, 183.840000, 186.207000,
    190.230000, 192.217000, 195.084000, 196.966569, 200.592000, 204.380000, 207.200000, 208.980400, 208.982430,
    209.987150, 222.017580};
static const char* kSym[87] = {
    "X",  "H",  "He", "Li", "Be", "B",  "C",  "N",  "O",  "F",  "Ne", "Na", "Mg", "Al", "Si", "P",  "S",  "Cl",
    "Ar", "K",  "Ca", "Sc", "Ti", "V",  "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br",
    "Kr", "Rb", "Sr", "Y",  "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I",
    "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu",
    "Hf", "Ta", "W",  "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn"};

inline int symbol_to_z(const char* s, size_t n) {
    for (int z = 1; z < 87; ++z)
        if (std::strlen(kSym[z]) == n && std::memcmp(kSym[z], s, n) == 0) return z;
    return -1;
}

[[noreturn]] inline void die(const char* msg, const std::string& what = "") {
    std::fprintf(stderr, "loupt: %s %s\n", msg, what.c_str());
    std::exit(1);
}

struct Frame {
    int n = 0;
    double cell[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};  // rows = lattice vectors
    double vol = 1.0;
    int pbc[3] = {1, 1, 1};
    std::vector<int> Z;          // atomic numbers
    std::vector<int> sp;         // species index (filled by assign_species)
    std::vector<double> pos;     // [n, 3]
    std::vector<double> F;       // [n, 3] reference forces
    std::vector<double> ei;      // [n] REF_node_energy (optional)
    std::vector<int> mol;        // [n] molecule id (optional)
    double E = 0.0;              // REF_energy
    double S[9] = {};            // REF_stress (ASE sign: dE/deps / V)
    bool has_E = false, has_F = false, has_S = false, has_ei = false, has_mol = false;
    std::string regime;
    double w = 1.0;              // regime weight
};

inline double det3(const double* c) {
    return c[0] * (c[4] * c[8] - c[5] * c[7]) - c[1] * (c[3] * c[8] - c[5] * c[6]) + c[2] * (c[3] * c[7] - c[4] * c[6]);
}
inline void inv3(const double* c, double* o) {  // inverse of row matrix
    const double d = det3(c);
    o[0] = (c[4] * c[8] - c[5] * c[7]) / d; o[1] = (c[2] * c[7] - c[1] * c[8]) / d; o[2] = (c[1] * c[5] - c[2] * c[4]) / d;
    o[3] = (c[5] * c[6] - c[3] * c[8]) / d; o[4] = (c[0] * c[8] - c[2] * c[6]) / d; o[5] = (c[2] * c[3] - c[0] * c[5]) / d;
    o[6] = (c[3] * c[7] - c[4] * c[6]) / d; o[7] = (c[1] * c[6] - c[0] * c[7]) / d; o[8] = (c[0] * c[4] - c[1] * c[3]) / d;
}

// value of key=... in an extXYZ comment line (quoted or bare)
inline bool find_kv(const std::string& line, const char* key, std::string& out) {
    const size_t kl = std::strlen(key);
    size_t p = 0;
    while ((p = line.find(key, p)) != std::string::npos) {
        const bool start_ok = (p == 0 || line[p - 1] == ' ' || line[p - 1] == '\t');
        if (start_ok && p + kl < line.size() && line[p + kl] == '=') {
            size_t v = p + kl + 1;
            if (v < line.size() && line[v] == '"') {
                const size_t e = line.find('"', v + 1);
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

inline std::vector<double> numbers_in(const std::string& s) {
    std::vector<double> v;
    const char* p = s.c_str();
    while (*p) {
        if (std::isdigit((unsigned char)*p) || ((*p == '-' || *p == '+' || *p == '.') && (std::isdigit((unsigned char)p[1]) || p[1] == '.'))) {
            char* e = nullptr;
            const double x = std::strtod(p, &e);
            if (e == p) { ++p; continue; }
            v.push_back(x);
            p = e;
        } else {
            ++p;
        }
    }
    return v;
}

inline std::vector<Frame> load_extxyz(const std::string& path) {
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) die("cannot open", path);
    std::fseek(fp, 0, SEEK_END);
    const long sz = std::ftell(fp);
    std::fseek(fp, 0, SEEK_SET);
    std::string buf((size_t)sz, '\0');
    if (std::fread(&buf[0], 1, (size_t)sz, fp) != (size_t)sz) die("read failed", path);
    std::fclose(fp);
    std::vector<std::string> lines;
    {
        size_t p = 0;
        while (p < buf.size()) {
            size_t e = buf.find('\n', p);
            if (e == std::string::npos) e = buf.size();
            size_t l = e;
            if (l > p && buf[l - 1] == '\r') --l;
            lines.emplace_back(buf, p, l - p);
            p = e + 1;
        }
    }
    std::vector<Frame> frames;
    size_t li = 0;
    while (li < lines.size()) {
        const std::string& cnt = lines[li];
        if (cnt.find_first_not_of(" \t") == std::string::npos) { ++li; continue; }
        const int n = std::atoi(cnt.c_str());
        if (n <= 0 || li + 1 + (size_t)n >= lines.size() + 1) die("bad frame header in", path);
        const std::string& hdr = lines[li + 1];
        Frame f;
        f.n = n;
        std::string val;
        if (find_kv(hdr, "Lattice", val)) {
            auto c = numbers_in(val);
            if (c.size() != 9) die("bad Lattice in", path);
            for (int k = 0; k < 9; ++k) f.cell[k] = c[k];
            f.vol = std::fabs(det3(f.cell));
        } else {
            f.pbc[0] = f.pbc[1] = f.pbc[2] = 0;
        }
        if (find_kv(hdr, "pbc", val)) {
            int k = 0;
            for (char ch : val) {
                if (ch == 'T' || ch == 't') { if (k < 3) f.pbc[k++] = 1; }
                else if (ch == 'F' || ch == 'f') { if (k < 3) f.pbc[k++] = 0; }
            }
        }
        if (find_kv(hdr, "REF_energy", val)) { f.E = std::strtod(val.c_str(), nullptr); f.has_E = true; }
        if (find_kv(hdr, "REF_stress", val)) {
            auto s = numbers_in(val);
            if (s.size() == 9) { for (int k = 0; k < 9; ++k) f.S[k] = s[k]; f.has_S = true; }
            else if (s.size() == 6) {
                f.S[0] = s[0]; f.S[4] = s[1]; f.S[8] = s[2];
                f.S[5] = f.S[7] = s[3]; f.S[2] = f.S[6] = s[4]; f.S[1] = f.S[3] = s[5];
                f.has_S = true;
            }
        }
        if (find_kv(hdr, "regime", val)) f.regime = val;
        int c_sp = 0, c_pos = 1, c_F = -1, c_ei = -1, c_mol = -1, ncol = 4;
        if (find_kv(hdr, "Properties", val)) {
            std::vector<std::string> tok;
            size_t p = 0;
            while (p <= val.size()) {
                size_t e = val.find(':', p);
                if (e == std::string::npos) e = val.size();
                tok.emplace_back(val, p, e - p);
                p = e + 1;
            }
            int col = 0;
            for (size_t t = 0; t + 2 < tok.size(); t += 3) {
                const std::string& nm = tok[t];
                const int w = std::atoi(tok[t + 2].c_str());
                if (nm == "species") c_sp = col;
                else if (nm == "pos") c_pos = col;
                else if (nm == "REF_forces") c_F = col;
                else if (nm == "REF_node_energy") c_ei = col;
                else if (nm == "mol_id") c_mol = col;
                col += w;
            }
            ncol = col;
        }
        f.Z.resize(n); f.pos.resize(3 * n);
        if (c_F >= 0) { f.F.resize(3 * n); f.has_F = true; }
        if (c_ei >= 0) { f.ei.resize(n); f.has_ei = true; }
        if (c_mol >= 0) { f.mol.resize(n); f.has_mol = true; }
        std::vector<const char*> tp(ncol + 1);
        std::vector<size_t> tl(ncol + 1);
        for (int a = 0; a < n; ++a) {
            const std::string& L = lines[li + 2 + a];
            int col = 0;
            size_t p = 0;
            while (p < L.size() && col <= ncol) {
                while (p < L.size() && (L[p] == ' ' || L[p] == '\t')) ++p;
                if (p >= L.size()) break;
                size_t e = p;
                while (e < L.size() && L[e] != ' ' && L[e] != '\t') ++e;
                tp[col] = L.c_str() + p;
                tl[col] = e - p;
                ++col;
                p = e;
            }
            if (col < ncol) die("short atom line in", path);
            const int z = std::isdigit((unsigned char)tp[c_sp][0]) ? std::atoi(tp[c_sp]) : symbol_to_z(tp[c_sp], tl[c_sp]);
            if (z <= 0) die("unknown species in", path);
            f.Z[a] = z;
            for (int k = 0; k < 3; ++k) f.pos[3 * a + k] = std::strtod(tp[c_pos + k], nullptr);
            if (c_F >= 0) for (int k = 0; k < 3; ++k) f.F[3 * a + k] = std::strtod(tp[c_F + k], nullptr);
            if (c_ei >= 0) f.ei[a] = std::strtod(tp[c_ei], nullptr);
            if (c_mol >= 0) f.mol[a] = std::atoi(tp[c_mol]);
        }
        frames.push_back(std::move(f));
        li += 2 + (size_t)n;
    }
    return frames;
}

inline void assign_species(std::vector<Frame>& fs, const std::vector<int>& zs) {
    for (auto& f : fs) {
        f.sp.resize(f.n);
        for (int a = 0; a < f.n; ++a) {
            const auto it = std::find(zs.begin(), zs.end(), f.Z[a]);
            if (it == zs.end()) die("element not in the model's species", std::to_string(f.Z[a]));
            f.sp[a] = (int)(it - zs.begin());
        }
    }
}

// ----------------------------------------------------------------------------------------- neighbour list
struct EdgeList {
    std::vector<int> rcv, snd, rev;  // per edge; sorted by rcv; rev[e] = index of (snd <- rcv, -shift)
    std::vector<double> vec;         // [E, 3] = x_rcv - x_snd_image
    std::vector<int> row;            // [n + 1] CSR by receiver
    std::vector<double> sc;          // --rc-pair: per edge rc / rc_ab (the model sees vec * sc); empty: all 1
};

// --rc-pair (3 Dec 2026): per-species-pair cut-offs rc_ab by atomic numbers (symmetric); pairs not listed use --rc. An edge
// of pair (a, b) exists for r < rc_ab and enters the model as vec rc / rc_ab, so its radial basis, envelope and switches
// stretch to rc_ab; the per-edge gradient is scaled back in k_force_assemble (arXiv 2603.10205's per-pair cut-offs, fixed)
inline std::map<std::pair<int, int>, double>& rc_pair_table() {
    static std::map<std::pair<int, int>, double> t;
    return t;
}
inline double rc_pair(int za, int zb, double rc) {
    const auto& t = rc_pair_table();
    if (t.empty()) return rc;
    const auto it = t.find({std::min(za, zb), std::max(za, zb)});
    return it == t.end() ? rc : it->second;
}
inline double rc_pair_max(double rc) {
    double m = rc;
    for (const auto& kv : rc_pair_table()) m = std::max(m, kv.second);
    return m;
}

inline EdgeList build_edges(const Frame& f, double rc_model) {
    const bool pairs = !rc_pair_table().empty();
    const double rc = rc_pair_max(rc_model);  // search radius
    struct E { int i, j, s0, s1, s2; double r2, v[3]; };
    std::vector<E> es;
    const int n = f.n;
    double inv[9];
    const bool per = f.pbc[0] || f.pbc[1] || f.pbc[2];
    double xr[3] = {0, 0, 0};  // rc / plane spacing: |fractional component of vec| < xr is necessary
    if (per) {
        inv3(f.cell, inv);
        for (int k = 0; k < 3; ++k) {
            if (!f.pbc[k]) continue;
            // plane spacing along k: V / |a_l x a_m|
            const double* a = f.cell + 3 * ((k + 1) % 3);
            const double* b = f.cell + 3 * ((k + 2) % 3);
            const double cx = a[1] * b[2] - a[2] * b[1], cy = a[2] * b[0] - a[0] * b[2], cz = a[0] * b[1] - a[1] * b[0];
            const double d = f.vol / std::sqrt(cx * cx + cy * cy + cz * cz);
            xr[k] = rc / d;
        }
    }
    const double rc2 = rc * rc;
    // fractional coordinates wrapped to [0, 1)
    std::vector<double> fr(3 * (size_t)n, 0.0);
    if (per) {
        for (int a = 0; a < n; ++a)
            for (int k = 0; k < 3; ++k) {
                double s = f.pos[3 * a] * inv[k] + f.pos[3 * a + 1] * inv[3 + k] + f.pos[3 * a + 2] * inv[6 + k];
                fr[3 * a + k] = s;
            }
    }
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            // sender image at x_j + t . cell, vec = x_i - that; its fractional component df - t must be < xr
            int lo[3] = {0, 0, 0}, hi[3] = {0, 0, 0};
            if (per) {
                for (int k = 0; k < 3; ++k) {
                    if (!f.pbc[k]) continue;
                    const double df = fr[3 * i + k] - fr[3 * j + k];
                    lo[k] = (int)std::ceil(df - xr[k]);
                    hi[k] = (int)std::floor(df + xr[k]);
                }
            }
            for (int t0 = lo[0]; t0 <= hi[0]; ++t0)
                for (int t1 = lo[1]; t1 <= hi[1]; ++t1)
                    for (int t2 = lo[2]; t2 <= hi[2]; ++t2) {
                        if (i == j && t0 == 0 && t1 == 0 && t2 == 0) continue;
                        double v[3];
                        for (int k = 0; k < 3; ++k)
                            v[k] = f.pos[3 * i + k] - f.pos[3 * j + k] - (t0 * f.cell[k] + t1 * f.cell[3 + k] + t2 * f.cell[6 + k]);
                        const double r2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
                        double rab2 = rc2, sc_e = 1.0;
                        if (pairs) { const double rab = rc_pair(f.Z[i], f.Z[j], rc_model); rab2 = rab * rab; sc_e = rc_model / rab; }
                        if (r2 < rab2 && r2 > 1e-12) es.push_back(E{i, j, t0, t1, t2, r2 * sc_e * sc_e, {v[0], v[1], v[2]}});
                    }
        }
    }
    // Sort each receiver's row by ascending effective distance^2 so layer kernels can trim to r < rc_layer in O(log deg).
    std::sort(es.begin(), es.end(), [](const E& a, const E& b) {
        if (a.i != b.i) return a.i < b.i;
        if (a.r2 != b.r2) return a.r2 < b.r2;
        if (a.j != b.j) return a.j < b.j;
        if (a.s0 != b.s0) return a.s0 < b.s0;
        if (a.s1 != b.s1) return a.s1 < b.s1;
        return a.s2 < b.s2;
    });
    EdgeList L;
    const size_t ne = es.size();
    L.rcv.resize(ne); L.snd.resize(ne); L.rev.resize(ne); L.vec.resize(3 * ne); L.row.assign(n + 1, 0);
    for (size_t e = 0; e < ne; ++e) {
        L.rcv[e] = es[e].i; L.snd[e] = es[e].j;
        for (int k = 0; k < 3; ++k) L.vec[3 * e + k] = es[e].v[k];
        L.row[es[e].i + 1]++;
    }
    for (int a = 0; a < n; ++a) L.row[a + 1] += L.row[a];
    if (pairs) {
        L.sc.resize(ne);
        for (size_t e = 0; e < ne; ++e) L.sc[e] = rc_model / rc_pair(f.Z[es[e].i], f.Z[es[e].j], rc_model);
    }
    std::vector<int> by_key(ne);
    for (size_t e = 0; e < ne; ++e) by_key[e] = (int)e;
    auto key_less = [&](int a, int b) {
        if (es[a].j != es[b].j) return es[a].j < es[b].j;
        if (es[a].s0 != es[b].s0) return es[a].s0 < es[b].s0;
        if (es[a].s1 != es[b].s1) return es[a].s1 < es[b].s1;
        return es[a].s2 < es[b].s2;
    };
    for (int a = 0; a < n; ++a)
        std::sort(by_key.begin() + L.row[a], by_key.begin() + L.row[a + 1], key_less);
    for (size_t e = 0; e < ne; ++e) {
        const E key{es[e].j, es[e].i, -es[e].s0, -es[e].s1, -es[e].s2, 0.0, {0, 0, 0}};
        auto it = std::lower_bound(by_key.begin() + L.row[key.i], by_key.begin() + L.row[key.i + 1], -1, [&](int idx, int) {
            const E& a = es[idx];
            if (a.j != key.j) return a.j < key.j;
            if (a.s0 != key.s0) return a.s0 < key.s0;
            if (a.s1 != key.s1) return a.s1 < key.s1;
            return a.s2 < key.s2;
        });
        if (it == by_key.begin() + L.row[key.i + 1]) die("neighbour list is not symmetric");
        const E& m = es[*it];
        if (m.i != key.i || m.j != key.j || m.s0 != key.s0 || m.s1 != key.s1 || m.s2 != key.s2)
            die("neighbour list is not symmetric");
        L.rev[e] = *it;
    }
    return L;
}

// ----------------------------------------------------------------------------------------- molecules
// arms = x - COM(molecule), minimum image relative to the molecule's first atom (compact molecules; as
// loupgym/distill/molecular.py grouped_geometry)
// A periodic frame repeated rep[0] x rep[1] x rep[2] times, with its edge list made from the frame's own (the same
// vectors; O(E) instead of build_edges' O(n^2)). Replica c = (c0 c1 c2) holds atoms c * n .. c * n + n - 1 and edges
// c * E .. c * E + E - 1 in the frame's order, so the list stays sorted by receiver; an edge's sender sits in replica
// c + t (mod rep), t its lattice shift, and its reverse is the frame's reverse edge in that replica.
inline void replicate(const Frame& f, const EdgeList& L, const int rep[3], Frame& g, EdgeList& G) {
    const int n = f.n, nc = rep[0] * rep[1] * rep[2];
    const size_t ne = L.rcv.size();
    double inv[9];
    inv3(f.cell, inv);
    std::vector<int> t(3 * ne);
    for (size_t e = 0; e < ne; ++e) {
        const int i = L.rcv[e], j = L.snd[e];
        double d[3];
        for (int k = 0; k < 3; ++k) d[k] = f.pos[3 * i + k] - f.pos[3 * j + k] - L.vec[3 * e + k];
        for (int k = 0; k < 3; ++k) t[3 * e + k] = (int)std::lround(d[0] * inv[k] + d[1] * inv[3 + k] + d[2] * inv[6 + k]);
    }
    g = Frame{};
    g.n = n * nc;
    for (int k = 0; k < 3; ++k)
        for (int c = 0; c < 3; ++c) g.cell[3 * k + c] = f.cell[3 * k + c] * rep[k];
    g.vol = f.vol * nc;
    g.Z.resize(g.n); g.sp.resize(g.n); g.pos.resize(3 * (size_t)g.n);
    G.rcv.resize(ne * nc); G.snd.resize(ne * nc); G.rev.resize(ne * nc); G.vec.resize(3 * ne * nc); G.row.assign(g.n + 1, 0);
    // LOUPT_BENCH_MORTON=1: unit cells in Morton (Z-curve) order instead of row-major, so that a cell's neighbours
    // sit nearby in memory (the large-cell L2 question, plan 9e p47)
    std::vector<int> rank(nc);
    for (int c = 0; c < nc; ++c) rank[c] = c;
    if (const char* mo = std::getenv("LOUPT_BENCH_MORTON"); mo && std::atoi(mo) == 1) {
        auto code = [&](int c) {
            const int c0 = c / (rep[1] * rep[2]), c1 = (c / rep[2]) % rep[1], c2 = c % rep[2];
            unsigned long long m = 0;
            for (int b = 0; b < 20; ++b)
                m |= ((unsigned long long)((c0 >> b) & 1) << (3 * b + 2)) | ((unsigned long long)((c1 >> b) & 1) << (3 * b + 1))
                     | ((unsigned long long)((c2 >> b) & 1) << (3 * b));
            return m;
        };
        std::vector<int> ord(nc);
        for (int c = 0; c < nc; ++c) ord[c] = c;
        std::sort(ord.begin(), ord.end(), [&](int a, int b) { return code(a) < code(b); });
        for (int r = 0; r < nc; ++r) rank[ord[r]] = r;
    }
    auto cid = [&](int c0, int c1, int c2) { return rank[(c0 * rep[1] + c1) * rep[2] + c2]; };
    for (int c0 = 0; c0 < rep[0]; ++c0)
        for (int c1 = 0; c1 < rep[1]; ++c1)
            for (int c2 = 0; c2 < rep[2]; ++c2) {
                const int c = cid(c0, c1, c2);
                const size_t ao = (size_t)c * n, eo = (size_t)c * ne;
                for (int a = 0; a < n; ++a) {
                    g.Z[ao + a] = f.Z[a]; g.sp[ao + a] = f.sp[a];
                    for (int k = 0; k < 3; ++k)
                        g.pos[3 * (ao + a) + k] = f.pos[3 * a + k] + c0 * f.cell[k] + c1 * f.cell[3 + k] + c2 * f.cell[6 + k];
                    G.row[ao + a] = (int)(eo + L.row[a]);
                }
                for (size_t e = 0; e < ne; ++e) {
                    const int s0 = ((c0 + t[3 * e]) % rep[0] + rep[0]) % rep[0];
                    const int s1 = ((c1 + t[3 * e + 1]) % rep[1] + rep[1]) % rep[1];
                    const int s2 = ((c2 + t[3 * e + 2]) % rep[2] + rep[2]) % rep[2];
                    const int cs = cid(s0, s1, s2);
                    G.rcv[eo + e] = (int)(ao + L.rcv[e]);
                    G.snd[eo + e] = (int)((size_t)cs * n + L.snd[e]);
                    G.rev[eo + e] = (int)((size_t)cs * ne + L.rev[e]);
                    for (int k = 0; k < 3; ++k) G.vec[3 * (eo + e) + k] = L.vec[3 * e + k];
                }
            }
    G.row[g.n] = (int)(ne * nc);
}

inline bool mol_arms(const Frame& f, std::vector<double>& arms, std::vector<int>& mol_local, int& n_mol) {
    if (!f.has_mol) return false;
    const int n = f.n;
    std::map<int, int> idmap;
    mol_local.assign(n, -1);
    for (int a = 0; a < n; ++a) {
        auto it = idmap.find(f.mol[a]);
        if (it == idmap.end()) it = idmap.emplace(f.mol[a], (int)idmap.size()).first;
        mol_local[a] = it->second;
    }
    n_mol = (int)idmap.size();
    std::vector<int> first(n_mol, -1);
    for (int a = 0; a < n; ++a) if (first[mol_local[a]] < 0) first[mol_local[a]] = a;
    double inv[9];
    inv3(f.cell, inv);
    std::vector<double> disp(3 * (size_t)n), com(3 * (size_t)n_mol, 0.0), msum(n_mol, 0.0);
    for (int a = 0; a < n; ++a) {
        const int r = first[mol_local[a]];
        double d[3], s[3];
        for (int k = 0; k < 3; ++k) d[k] = f.pos[3 * a + k] - f.pos[3 * r + k];
        for (int k = 0; k < 3; ++k) s[k] = d[0] * inv[k] + d[1] * inv[3 + k] + d[2] * inv[6 + k];
        for (int k = 0; k < 3; ++k) if (f.pbc[k]) s[k] -= std::round(s[k]);
        for (int k = 0; k < 3; ++k) d[k] = s[0] * f.cell[k] + s[1] * f.cell[3 + k] + s[2] * f.cell[6 + k];
        const double m = kMass[f.Z[a]];
        for (int k = 0; k < 3; ++k) { disp[3 * a + k] = d[k]; com[3 * mol_local[a] + k] += m * d[k]; }
        msum[mol_local[a]] += m;
    }
    arms.resize(3 * (size_t)n);
    for (int a = 0; a < n; ++a)
        for (int k = 0; k < 3; ++k) arms[3 * a + k] = disp[3 * a + k] - com[3 * mol_local[a] + k] / msum[mol_local[a]];
    return true;
}

// ----------------------------------------------------------------------------------------- ZBL switch
struct ZblCfg {
    int S = 0;
    std::vector<int> zs;
    std::vector<double> rs;  // [S*S]
    double z_c = 10.0;
    bool on = true;
};
static const double kZC[4] = {0.18175, 0.50986, 0.28022, 0.02817};
static const double kZD[4] = {3.19980, 0.94229, 0.40290, 0.20162};
static const double kKE = 14.39964547842567;

struct FrameZbl {
    std::vector<double> ez, sw;       // per atom
    std::vector<double> F;            // [n, 3] forces of the ZBL energy
    double vir[9] = {};               // its virial sum sym(vec (x) g)
    std::vector<int> edge;            // main-list edge index of each switch edge
    std::vector<double> dsw;          // [nz, 3] d sw_rcv / d vec_e
};

// pair potential v(r) = 0.5 KE zz / r phi(r / a) tau(r / rs) and dv/dr
inline void zbl_pair(double r, double zz, double au, double rs, double& v, double& dv) {
    const double u = r / rs;
    if (u >= 1.0) { v = dv = 0.0; return; }
    const double u6 = std::pow(u, 6);
    const double tau = 1.0 - 28.0 * u6 + 48.0 * u6 * u - 21.0 * u6 * u * u;
    const double dtau = (-168.0 * u6 / u + 336.0 * u6 - 168.0 * u6 * u) / rs;
    const double x = r / au;
    double ph = 0.0, dph = 0.0;
    for (int k = 0; k < 4; ++k) {
        const double ex = kZC[k] * std::exp(-kZD[k] * x);
        ph += ex;
        dph += -kZD[k] / au * ex;
    }
    const double c = 0.5 * kKE * zz;
    v = c / r * ph * tau;
    dv = c * (-ph * tau / (r * r) + (dph * tau + ph * dtau) / r);
}

inline FrameZbl frame_zbl(const Frame& f, const EdgeList& L, const ZblCfg& zc) {
    FrameZbl o;
    const int n = f.n;
    o.ez.assign(n, 0.0); o.sw.assign(n, 1.0); o.F.assign(3 * (size_t)n, 0.0);
    if (!zc.on) return o;
    const size_t ne = L.rcv.size();
    std::vector<double> gz(3 * ne, 0.0);
    std::vector<char> act(ne, 0);
    for (size_t e = 0; e < ne; ++e) {
        const int i = L.rcv[e], j = L.snd[e];
        const int p = f.sp[i] * zc.S + f.sp[j];
        const double* v = &L.vec[3 * e];
        const double r = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        if (r >= zc.rs[p]) continue;
        const double Zi = f.Z[i], Zj = f.Z[j];
        const double au = 0.46850 / (std::pow(Zi, 0.23) + std::pow(Zj, 0.23));
        double vv, dv;
        zbl_pair(r, Zi * Zj, au, zc.rs[p], vv, dv);
        o.ez[i] += vv;
        for (int k = 0; k < 3; ++k) gz[3 * e + k] = dv * v[k] / r;  // d ez_i / d vec_e
        act[e] = 1;
    }
    for (int a = 0; a < n; ++a) {
        const double x = std::min(std::max(o.ez[a] / zc.z_c, 0.0), 1.0);
        o.sw[a] = 1.0 - 10.0 * x * x * x + 15.0 * x * x * x * x - 6.0 * x * x * x * x * x;
    }
    for (size_t e = 0; e < ne; ++e) {
        if (!act[e]) continue;
        const int i = L.rcv[e], j = L.snd[e];
        const double* g = &gz[3 * e];
        for (int k = 0; k < 3; ++k) { o.F[3 * j + k] += g[k]; o.F[3 * i + k] -= g[k]; }
        const double* v = &L.vec[3 * e];
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) o.vir[3 * a + b] += 0.5 * (v[a] * g[b] + v[b] * g[a]);
        const double x = o.ez[i] / zc.z_c;
        if (x > 0.0 && x < 1.0) {
            const double dsw = (-30.0 * x * x + 60.0 * x * x * x - 30.0 * x * x * x * x) / zc.z_c;
            o.edge.push_back((int)e);
            for (int k = 0; k < 3; ++k) o.dsw.push_back(dsw * g[k]);
        }
    }
    return o;
}

// ----------------------------------------------------------------------------------------- E0 (min-norm)
// least squares A e0 = b with A[f, s] = counts, minimum-norm solution by eigen-decomposition of A^T A
inline std::vector<double> fit_e0_minnorm(const std::vector<const Frame*>& fs, int S) {
    std::vector<double> M(S * S, 0.0), r(S, 0.0);
    for (const Frame* f : fs) {
        std::vector<double> c(S, 0.0);
        for (int a = 0; a < f->n; ++a) c[f->sp[a]] += 1.0;
        for (int p = 0; p < S; ++p) {
            r[p] += c[p] * f->E;
            for (int q = 0; q < S; ++q) M[p * S + q] += c[p] * c[q];
        }
    }
    // Jacobi eigen-decomposition of M
    std::vector<double> V(S * S, 0.0), A = M;
    for (int p = 0; p < S; ++p) V[p * S + p] = 1.0;
    for (int sweep = 0; sweep < 100; ++sweep) {
        double off = 0.0;
        for (int p = 0; p < S; ++p) for (int q = p + 1; q < S; ++q) off += A[p * S + q] * A[p * S + q];
        if (off < 1e-30) break;
        for (int p = 0; p < S; ++p)
            for (int q = p + 1; q < S; ++q) {
                const double apq = A[p * S + q];
                if (std::fabs(apq) < 1e-300) continue;
                const double th = 0.5 * std::atan2(2.0 * apq, A[q * S + q] - A[p * S + p]);
                const double c = std::cos(th), s = std::sin(th);
                for (int k = 0; k < S; ++k) {
                    const double akp = A[k * S + p], akq = A[k * S + q];
                    A[k * S + p] = c * akp - s * akq;
                    A[k * S + q] = s * akp + c * akq;
                }
                for (int k = 0; k < S; ++k) {
                    const double apk = A[p * S + k], aqk = A[q * S + k];
                    A[p * S + k] = c * apk - s * aqk;
                    A[q * S + k] = s * apk + c * aqk;
                }
                for (int k = 0; k < S; ++k) {
                    const double vkp = V[k * S + p], vkq = V[k * S + q];
                    V[k * S + p] = c * vkp - s * vkq;
                    V[k * S + q] = s * vkp + c * vkq;
                }
            }
    }
    double lmax = 0.0;
    for (int p = 0; p < S; ++p) lmax = std::max(lmax, std::fabs(A[p * S + p]));
    std::vector<double> e0(S, 0.0);
    for (int p = 0; p < S; ++p) {
        const double lam = A[p * S + p];
        if (std::fabs(lam) <= 1e-10 * lmax) continue;
        double proj = 0.0;
        for (int k = 0; k < S; ++k) proj += V[k * S + p] * r[k];
        for (int k = 0; k < S; ++k) e0[k] += V[k * S + p] * proj / lam;
    }
    return e0;
}

}  // namespace loupt
