// ============================================================================
// tc_unimp_md.cu — Screen-2 Full Pure-CUDA TC-UniMP v2/v3 Whole-MD Engine,
// Trained-Weight Parity Verifier, 10 ps FP64 NVE Conservation & 5,000 K Melt
// Ramp Harness (V21-MD 3-Tier GPU Neighbor Lists + CUDA 13 Conditional Graph).
// ============================================================================

#include "tc_unimp_s2_kernels.cuh"
#include <cub/cub.cuh>
#include <chrono>
#include <fstream>
#include <functional>
#include <random>
#include <sstream>

using namespace tcu_md;

#define CK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(_e), __FILE__, __LINE__); \
        std::exit(1); \
    } \
} while (0)

using Clock = std::chrono::steady_clock;
static double secs(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

template <typename T>
struct DevBuf {
    T* p = nullptr;
    size_t n = 0;
    void alloc(size_t cnt) {
        if (cnt <= n && p) return;
        if (p) CK(cudaFree(p));
        n = std::max<size_t>(cnt, 1);
        CK(cudaMalloc(&p, n * sizeof(T)));
    }
    void up(const std::vector<T>& v, cudaStream_t st = 0) {
        alloc(v.size());
        if (!v.empty()) CK(cudaMemcpyAsync(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice, st));
    }
    void zero(size_t cnt, cudaStream_t st = 0) {
        if (cnt > n) alloc(cnt);
        if (cnt > 0) CK(cudaMemsetAsync(p, 0, cnt * sizeof(T), st));
    }
    ~DevBuf() { if (p) cudaFree(p); }
    DevBuf() = default;
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
};

static constexpr double kMdConv = 9.648533212e-3;  // (eV/A) / amu -> A / fs^2
static constexpr double kMdKb   = 8.617333262e-5;  // eV / K
static double atomic_mass_of_Z(int Z) {
    switch (Z) {
        case 1:  return 1.00794;   case 3:  return 6.941;    case 6:  return 12.0107;
        case 7:  return 14.0067;   case 8:  return 15.9994;  case 9:  return 18.9984;
        case 11: return 22.98977;  case 12: return 24.3050;  case 14: return 28.0855;
        case 17: return 35.453;    case 19: return 39.0983;  case 20: return 40.078;
        case 22: return 47.867;    case 38: return 87.62;    case 41: return 92.9064;
        case 42: return 95.95;     case 73: return 180.9479; case 74: return 183.84;
        default: return 16.0;
    }
}
static int symbol_to_Z(const std::string& s) {
    if (s == "H")  return 1;  if (s == "Li") return 3;  if (s == "C")  return 6;
    if (s == "N")  return 7;  if (s == "O")  return 8;  if (s == "F")  return 9;
    if (s == "Na") return 11; if (s == "Mg") return 12; if (s == "Si") return 14;
    if (s == "Cl") return 17; if (s == "K")  return 19; if (s == "Ca") return 20;
    if (s == "Ti") return 22; if (s == "Sr") return 38; if (s == "Nb") return 41;
    if (s == "Mo") return 42; if (s == "Ta") return 73; if (s == "W")  return 74;
    return std::atoi(s.c_str());
}

// ============================================================================
// ExtXYZ Loader & Cell Math
// ============================================================================
struct MdCell { double c[9], inv[9]; };
static double inv3_cell(const double a[9], double inv[9]) {
    double det = a[0]*(a[4]*a[8] - a[5]*a[7]) - a[1]*(a[3]*a[8] - a[5]*a[6]) + a[2]*(a[3]*a[7] - a[4]*a[6]);
    double id = 1.0 / det;
    inv[0] = (a[4]*a[8] - a[5]*a[7]) * id; inv[1] = (a[2]*a[7] - a[1]*a[8]) * id; inv[2] = (a[1]*a[5] - a[2]*a[4]) * id;
    inv[3] = (a[5]*a[6] - a[3]*a[8]) * id; inv[4] = (a[0]*a[8] - a[2]*a[6]) * id; inv[5] = (a[2]*a[3] - a[0]*a[5]) * id;
    inv[6] = (a[3]*a[7] - a[4]*a[6]) * id; inv[7] = (a[1]*a[6] - a[0]*a[7]) * id; inv[8] = (a[0]*a[4] - a[1]*a[3]) * id;
    return std::fabs(det);
}

struct XyzFrame {
    int N = 0;
    double cell[9] = {};
    double vol = 0.0;
    double energy = 0.0;
    bool has_energy = false, has_forces = false, has_stress = false;
    double stress[6] = {}; // xx, yy, zz, xy, xz, yz (eV/A^3, -virial/V or +virial/V matched)
    std::vector<int> Z, sp;
    std::vector<double> pos, forces;
};

static std::vector<XyzFrame> load_extxyz(const std::string& path, const TcuModelConfig& cfg, int max_frames = -1) {
    std::ifstream in(path);
    if (!in) { fprintf(stderr, "Cannot open xyz: %s\n", path.c_str()); std::exit(1); }
    std::vector<XyzFrame> frames;
    std::string line;
    while (std::getline(in, line)) {
        while (!line.empty() && std::isspace((unsigned char)line.back())) line.pop_back();
        if (line.empty()) continue;
        int N = std::atoi(line.c_str());
        if (N <= 0) break;
        std::string hdr;
        if (!std::getline(in, hdr)) break;
        XyzFrame fr; fr.N = N;
        fr.Z.resize(N); fr.sp.resize(N); fr.pos.resize(3 * N); fr.forces.assign(3 * N, 0.0);

        auto parse_key_vals = [&](const std::string& key, std::vector<double>& out) -> bool {
            size_t pos = hdr.find(key + "=");
            if (pos == std::string::npos) return false;
            pos += key.size() + 1;
            std::string sub;
            if (pos < hdr.size() && hdr[pos] == '"') {
                size_t end = hdr.find('"', pos + 1);
                sub = hdr.substr(pos + 1, end - pos - 1);
            } else {
                size_t end = hdr.find(' ', pos);
                sub = hdr.substr(pos, end - pos);
            }
            if (sub.rfind("_JSON", 0) == 0) sub = sub.substr(5);
            for (char& ch : sub) if (ch == '[' || ch == ']' || ch == ',') ch = ' ';
            std::istringstream ss(sub);
            double v; out.clear();
            while (ss >> v) out.push_back(v);
            return !out.empty();
        };
        std::vector<double> vals;
        if (parse_key_vals("Lattice", vals) && vals.size() == 9)
            for (int k = 0; k < 9; ++k) fr.cell[k] = vals[k];
        if (parse_key_vals("energy", vals) || parse_key_vals("REF_energy", vals) || parse_key_vals("dft_energy", vals)) {
            fr.energy = vals[0]; fr.has_energy = true;
        }
        double dummy[9]; fr.vol = inv3_cell(fr.cell, dummy);
        if ((parse_key_vals("virial", vals) || parse_key_vals("REF_virial", vals)) && vals.size() == 9 && fr.vol > 0.0) {
            fr.has_stress = true;
            // ASE stress = -virial / V (wait: check sign vs W/V: W = +0.5*sum dx*dE/dr_ij = +dE/deps = ASE stress * V!)
            fr.stress[0] = -vals[0]/fr.vol; fr.stress[1] = -vals[4]/fr.vol; fr.stress[2] = -vals[8]/fr.vol;
            fr.stress[3] = -0.5*(vals[1]+vals[3])/fr.vol; fr.stress[4] = -0.5*(vals[2]+vals[6])/fr.vol; fr.stress[5] = -0.5*(vals[5]+vals[7])/fr.vol;
        } else if ((parse_key_vals("stress", vals) || parse_key_vals("REF_stress", vals) || parse_key_vals("dft_stress", vals)) && vals.size() == 9) {
            fr.has_stress = true;
            fr.stress[0] = vals[0]; fr.stress[1] = vals[4]; fr.stress[2] = vals[8];
            fr.stress[3] = 0.5*(vals[1]+vals[3]); fr.stress[4] = 0.5*(vals[2]+vals[6]); fr.stress[5] = 0.5*(vals[5]+vals[7]);
        }

        // Detect column index of forces from Properties=
        int f_col = -1;
        size_t ppos = hdr.find("Properties=");
        if (ppos != std::string::npos) {
            size_t ps = ppos + 11;
            size_t pe = hdr.find(' ', ps);
            std::string prop = hdr.substr(ps, pe - ps);
            std::vector<std::string> toks;
            std::istringstream ss(prop); std::string tk;
            while (std::getline(ss, tk, ':')) toks.push_back(tk);
            int col = 0;
            for (size_t k = 0; k + 2 < toks.size(); k += 3) {
                int cnt = std::atoi(toks[k + 2].c_str());
                if (toks[k] == "forces" || toks[k] == "REF_forces" || toks[k] == "dft_forces") f_col = col;
                col += cnt;
            }
        }
        fr.has_forces = (f_col >= 0);

        for (int i = 0; i < N; ++i) {
            std::getline(in, line);
            std::istringstream ls(line);
            std::string sym; ls >> sym;
            int Z = symbol_to_Z(sym);
            fr.Z[i] = Z;
            int sp = -1;
            for (int s = 0; s < cfg.n_sp; ++s) if (cfg.sp_z[s] == Z) sp = s;
            if (sp < 0) { fprintf(stderr, "Unknown Z=%d in %s\n", Z, path.c_str()); std::exit(1); }
            fr.sp[i] = sp;
            ls >> fr.pos[3*i+0] >> fr.pos[3*i+1] >> fr.pos[3*i+2];
            if (fr.has_forces) {
                std::string skip;
                for (int c = 4; c < f_col; ++c) ls >> skip;
                ls >> fr.forces[3*i+0] >> fr.forces[3*i+1] >> fr.forces[3*i+2];
            }
        }
        frames.push_back(std::move(fr));
        if (max_frames > 0 && (int)frames.size() >= max_frames) break;
    }
    return frames;
}

// ============================================================================
// Host Periodic CSR Builder (Exact Reference for Parity & Frame Verification)
// ============================================================================
struct HostFrameLists {
    int N = 0;
    std::vector<float4> pos_s, shifts;
    std::vector<int> row1, rowl;
    std::vector<uint32_t> col1, col2, coll;
    std::vector<uint4> meta2;
};

static HostFrameLists build_host_frame_lists(const XyzFrame& fr, const TcuModelConfig& cfg, double pad = 0.0) {
    HostFrameLists out;
    out.N = fr.N;
    out.pos_s.resize(fr.N);

    double rc_max = std::max({cfg.rc1, cfg.rc2, cfg.rc_long}) + pad;
    MdCell cell{};
    for (int k = 0; k < 9; ++k) cell.c[k] = fr.cell[k];
    double vol = inv3_cell(cell.c, cell.inv);

    // Wrap coordinates into [0, 1) fractional box so {-1, 0, +1} periodic shifts always find ALL neighbors!
    std::vector<double> wpos(3 * (size_t)fr.N);
    for (int i = 0; i < fr.N; ++i) {
        double x0 = fr.pos[3*i+0], y0 = fr.pos[3*i+1], z0 = fr.pos[3*i+2];
        double f0 = x0*cell.inv[0] + y0*cell.inv[3] + z0*cell.inv[6]; f0 -= std::floor(f0); if (f0 >= 1.0) f0 = 0.0;
        double f1 = x0*cell.inv[1] + y0*cell.inv[4] + z0*cell.inv[7]; f1 -= std::floor(f1); if (f1 >= 1.0) f1 = 0.0;
        double f2 = x0*cell.inv[2] + y0*cell.inv[5] + z0*cell.inv[8]; f2 -= std::floor(f2); if (f2 >= 1.0) f2 = 0.0;
        double x = f0*cell.c[0] + f1*cell.c[3] + f2*cell.c[6];
        double y = f0*cell.c[1] + f1*cell.c[4] + f2*cell.c[7];
        double z = f0*cell.c[2] + f1*cell.c[5] + f2*cell.c[8];
        wpos[3*i+0] = x; wpos[3*i+1] = y; wpos[3*i+2] = z;
        uint32_t u = (uint32_t)fr.sp[i];
        float wf; std::memcpy(&wf, &u, 4);
        out.pos_s[i] = make_float4((float)x, (float)y, (float)z, wf);
    }
    int nrep[3];
    for (int k = 0; k < 3; ++k) {
        const double* a = cell.c + 3*((k+1)%3), *b = cell.c + 3*((k+2)%3);
        double cx = a[1]*b[2]-a[2]*b[1], cy = a[2]*b[0]-a[0]*b[2], cz = a[0]*b[1]-a[1]*b[0];
        double hp = vol / std::sqrt(cx*cx + cy*cy + cz*cz);
        nrep[k] = std::max(1, (int)std::ceil((rc_max + 0.05) / hp));
    }
    // Check if fits in 27-shift encoding (sc = (sx+1)*9 + (sy+1)*3 + (sz+1) for nrep<=1); else use general shifts (up to 32)
    std::vector<std::array<int, 3>> sh_ijk;
    if (nrep[0] <= 1 && nrep[1] <= 1 && nrep[2] <= 1) {
        out.shifts.assign(32, make_float4(0.f, 0.f, 0.f, 0.f));
        for (int sx = -1; sx <= 1; ++sx)
            for (int sy = -1; sy <= 1; ++sy)
                for (int sz = -1; sz <= 1; ++sz) {
                    int sc = (sx+1)*9 + (sy+1)*3 + (sz+1);
                    out.shifts[sc] = make_float4(
                        (float)(sx*cell.c[0] + sy*cell.c[3] + sz*cell.c[6]),
                        (float)(sx*cell.c[1] + sy*cell.c[4] + sz*cell.c[7]),
                        (float)(sx*cell.c[2] + sy*cell.c[5] + sz*cell.c[8]), 0.f);
                    sh_ijk.push_back({sx, sy, sz});
                }
    } else {
        for (int sx = -nrep[0]; sx <= nrep[0]; ++sx)
            for (int sy = -nrep[1]; sy <= nrep[1]; ++sy)
                for (int sz = -nrep[2]; sz <= nrep[2]; ++sz) {
                    out.shifts.push_back(make_float4(
                        (float)(sx*cell.c[0] + sy*cell.c[3] + sz*cell.c[6]),
                        (float)(sx*cell.c[1] + sy*cell.c[4] + sz*cell.c[7]),
                        (float)(sx*cell.c[2] + sy*cell.c[5] + sz*cell.c[8]), 0.f));
                    sh_ijk.push_back({sx, sy, sz});
                }
        if (out.shifts.size() > 32) {
            fprintf(stderr, "Small unit cell needs %zu shifts > 32; replicate cell!\n", out.shifts.size());
            std::exit(1);
        }
    }

    double r1_2 = (cfg.rc1 + pad) * (cfg.rc1 + pad);
    double r2_2 = (cfg.rc2 + pad) * (cfg.rc2 + pad);
    double rl_2 = (cfg.rc_long > 0.0) ? (cfg.rc_long + pad) * (cfg.rc_long + pad) : 0.0;

    out.row1.assign(fr.N + 1, 0);
    out.rowl.assign(fr.N + 1, 0);
    out.meta2.resize(fr.N);

    for (int i = 0; i < fr.N; ++i) {
        double xi = wpos[3*i+0], yi = wpos[3*i+1], zi = wpos[3*i+2];
        std::vector<uint32_t> sp_buckets[MAX_SP];
        for (size_t sidx = 0; sidx < sh_ijk.size(); ++sidx) {
            int sx = sh_ijk[sidx][0], sy = sh_ijk[sidx][1], sz = sh_ijk[sidx][2];
            int sc = (nrep[0] <= 1 && nrep[1] <= 1 && nrep[2] <= 1) ? ((sx+1)*9 + (sy+1)*3 + (sz+1)) : (int)sidx;
            double shx = sx*cell.c[0] + sy*cell.c[3] + sz*cell.c[6];
            double shy = sx*cell.c[1] + sy*cell.c[4] + sz*cell.c[7];
            double shz = sx*cell.c[2] + sy*cell.c[5] + sz*cell.c[8];
            for (int j = 0; j < fr.N; ++j) {
                if (j == i && sx == 0 && sy == 0 && sz == 0) continue;
                double dx = (wpos[3*j+0] + shx) - xi;
                double dy = (wpos[3*j+1] + shy) - yi;
                double dz = (wpos[3*j+2] + shz) - zi;
                double d2 = dx*dx + dy*dy + dz*dz;
                uint32_t eid = ((uint32_t)j << 5) | (uint32_t)sc;
                if (d2 < r1_2) out.col1.push_back(eid);
                if (d2 < r2_2) {
                    int b = cfg.shared_c ? 0 : fr.sp[j];
                    sp_buckets[b].push_back(eid);
                }
                if (rl_2 > 0.0 && d2 < rl_2) out.coll.push_back(eid);
            }
        }
        out.row1[i + 1] = (int)out.col1.size();
        out.rowl[i + 1] = (int)out.coll.size();
        uint32_t beg2 = (uint32_t)out.col2.size();
        uint32_t fc4 = 0u;
        int n_seg = cfg.shared_c ? 1 : cfg.n_sp;
        for (int s = 0; s < n_seg; ++s) {
            uint32_t cnt = (uint32_t)sp_buckets[s].size();
            if (cnt > 255) { fprintf(stderr, "fc overflow %u > 255\n", cnt); std::exit(1); }
            fc4 |= (cnt << (s * 8));
            out.col2.insert(out.col2.end(), sp_buckets[s].begin(), sp_buckets[s].end());
        }
        uint32_t end2 = (uint32_t)out.col2.size();
        out.meta2[i] = make_uint4(beg2, end2, fc4, 0u);
    }
    return out;
}

// ============================================================================
// GPU Model Context + Unified Force Launcher (Dispatches All Winning Configs!)
// ============================================================================
struct TcuGpuModel {
    TcuCkpt ck;
    FoldedAtomW hW;
    PackedLutsHost hLuts;
    S1Const hS1{};
    S2Const hS2{};
    S2CgTables hCg{};

    DevBuf<FoldedAtomW> d_W;
    DevBuf<S1RadBin>    d_s1_rad;
    DevBuf<S2M16RadBin> d_s2_m16;
    DevBuf<LongRadBin>  d_long_rad;
    DevBuf<PairLutBin>  d_pair_lut;
    DevBuf<S2CgTables>  d_cg;

    // Per-atom runtime workspace
    int N_alloc = 0;
    DevBuf<float>    d_Glong, d_dGlong_s2, d_dGlong_tot;
    DevBuf<float>    d_G1_0, d_V1, d_Q1, d_O1, d_pre1, d_E1, d_B_f32, d_Epair;
    DevBuf<uint4>    d_B_f16;
    DevBuf<float>    d_Ezbl, d_sw, d_dsw_fac, d_eml_dsw;
    DevBuf<int>      d_has_zbl;
    DevBuf<float>    d_Y, d_Eatom, d_dB_atom, d_dH1_s2, d_dB_tot;
    DevBuf<uint4>    d_dG1;
    DevBuf<MdPack64> d_pack64;
    DevBuf<float4>   d_F;
    DevBuf<double>   d_Wvir;

    void init(const std::string& ckpt_path) {
        if (!load_tcu_ckpt(ckpt_path, ck)) std::exit(1);
        const TcuModelConfig& c = ck.cfg;
        if (c.m2 != 16 || c.n2 != 16 || c.packet != PKT_MULTIPOLE || c.sp1 != 1 || c.sp2 != 1) {
            fprintf(stderr, "Unsupported config (need m2=16 n2=16 multipole sp1=1 sp2=1, got m2=%d n2=%d sp1=%d sp2=%d)\n",
                    c.m2, c.n2, c.sp1, c.sp2);
            std::exit(1);
        }
        fold_weights_from_ckpt(ck, hW);
        build_all_luts_from_ckpt(ck, hLuts);

        // Gaunt tables
        GauntHost G = build_gaunt_tables();
        CK(cudaMemcpyToSymbol(c_md_ng123, &G.ng123, sizeof(int)));
        CK(cudaMemcpyToSymbol(c_md_g123_idx, G.g123_idx, sizeof(G.g123_idx)));
        CK(cudaMemcpyToSymbol(c_md_g123_val, G.g123_val, sizeof(G.g123_val)));
        CK(cudaMemcpyToSymbol(c_md_ng233, &G.ng233, sizeof(int)));
        CK(cudaMemcpyToSymbol(c_md_g233_idx, G.g233_idx, sizeof(G.g233_idx)));
        CK(cudaMemcpyToSymbol(c_md_g233_val, G.g233_val, sizeof(G.g233_val)));

        // S1Const
        hS1.n_sp = c.n_sp; hS1.lmax = c.lmax; hS1.cg_eff = c.cg_eff; hS1.use_ez = c.use_ez;
        hS1.sr_lmax1 = c.sr_lmax1; hS1.lmax1_z = c.lmax1_z; hS1.h1 = c.h1; hS1.h2 = c.h2;
        hS1.s1_in = c.s1_in; hS1.s1_out = c.s1_out; hS1.n_long = c.n_long;
        hS1.zbl_on = c.zbl_on; hS1.h1_skip = c.h1_skip; hS1.l2_skip = c.l2_skip;
        hS1.s2_in = c.s2_in; hS1.s2_mlp_in = c.s2_mlp_in;
        for (int s = 0; s < MAX_SP; ++s) hS1.sp_z[s] = c.sp_z[s];
        hS1.rc1 = (float)c.rc1; hS1.rc1_2 = (float)(c.rc1 * c.rc1);
        hS1.c_a1 = (float)(hLuts.alpha1 / (c.rc1 * c.rc1));
        hS1.c_u1 = (float)(LUT_NI * (1.0 + hLuts.alpha1) / (c.rc1 * c.rc1));
        hS1.inv_bmax2 = (float)(1.0 / (c.b_max * c.b_max));
        double zrm = 0.0;
        for (int k = 0; k < c.n_sp * c.n_sp; ++k) zrm = std::max(zrm, c.zbl_rs[k]);
        hS1.zbl_rmax2 = (float)(zrm * zrm);
        CK(cudaMemcpyToSymbol(d_S1, &hS1, sizeof(S1Const)));

        // S2Const (shifts filled later per cell)
        hS2.n_sp = c.n_sp; hS2.m2 = c.m2; hS2.shared_c = c.shared_c;
        hS2.has_long = (c.rc_long > 0.0) ? 1 : 0;
        hS2.has_pair_in_s2 = (hS2.has_long == 0) ? 1 : 0;
        hS2.rc2 = (float)c.rc2; hS2.rc2_2 = (float)(c.rc2 * c.rc2);
        hS2.c_a2 = (float)(hLuts.alpha2 / (c.rc2 * c.rc2));
        hS2.c_u2 = (float)(LUT_NI * (1.0 + hLuts.alpha2) / (c.rc2 * c.rc2));
        if (hS2.has_long) {
            hS2.rc_long = (float)c.rc_long; hS2.rc_long2 = (float)(c.rc_long * c.rc_long);
            hS2.c_al = (float)(hLuts.alpha_l / (c.rc_long * c.rc_long));
            hS2.c_ul = (float)(LUT_NI * (1.0 + hLuts.alpha_l) / (c.rc_long * c.rc_long));
        }

        d_W.alloc(1); CK(cudaMemcpy(d_W.p, &hW, sizeof(FoldedAtomW), cudaMemcpyHostToDevice));
        d_s1_rad.up(hLuts.s1_rad);
        d_s2_m16.up(hLuts.s2_m16);
        d_long_rad.up(hLuts.long_rad);
        d_pair_lut.up(hLuts.pair_lut);
        d_cg.alloc(1);
        d_has_zbl.alloc(1);
        d_Wvir.alloc(6);
    }

    void upload_shifts(const std::vector<float4>& shifts, cudaStream_t st = 0) {
        compile_s2_cg_tables(ck, shifts, hS2, hCg);
        CK(cudaMemcpyToSymbolAsync(d_S2, &hS2, sizeof(S2Const), 0, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_cg.p, &hCg, sizeof(S2CgTables), cudaMemcpyHostToDevice, st));
    }

    void ensure_ws(int N) {
        if (N <= N_alloc) return;
        N_alloc = N;
        const int N_str = (N + 31) & ~31;
        const TcuModelConfig& c = ck.cfg;
        const int M1_U4 = (c.lmax == 3) ? 6 : 4;
        if (c.n_long > 0) {
            d_Glong.alloc((size_t)N * c.n_long);
            d_dGlong_s2.alloc((size_t)N * c.n_long);
            d_dGlong_tot.alloc((size_t)N * c.n_long);
        }
        d_G1_0.alloc((size_t)N * (4 * c.cg_eff));
        d_V1.alloc((size_t)N * 18);
        d_Q1.alloc((size_t)N * 20);
        if (c.lmax == 3) d_O1.alloc((size_t)N * 28);
        d_pre1.alloc((size_t)c.h1 * N_str);
        d_E1.alloc(N); d_Epair.alloc(N);
        d_B_f32.alloc((size_t)16 * N_str);
        d_B_f16.alloc((size_t)N * 2);
        d_Ezbl.alloc(N); d_sw.alloc(N); d_dsw_fac.alloc(N); d_eml_dsw.alloc(N);
        d_Y.alloc((size_t)N * 16);
        d_Eatom.alloc(N);
        d_dB_atom.alloc((size_t)N * 16);
        if (c.h1_skip) d_dH1_s2.alloc((size_t)c.h1 * N_str);
        d_dB_tot.alloc((size_t)N * 16);
        d_dG1.alloc((size_t)c.cg_eff * N * M1_U4);
        d_pack64.alloc(N);
        d_F.alloc(N);
    }

    // Launch individual pipeline stages (for both full eval and per-kernel profiling!)
    template <bool DO_VIRIAL = false>
    void launch_step(
        int N,
        const float4* d_pos_s, const float4* d_sh,
        const int* d_row1, const uint32_t* d_col1,
        const uint4* d_meta2, const uint32_t* d_col2,
        const int* d_rowl, const uint32_t* d_coll,
        cudaStream_t st, int stage_mask = 0x1FF)
    {
        const TcuModelConfig& c = ck.cfg;
        const int N_str = (N + 31) & ~31;
        const int nb4   = (N + 3) / 4;
        const int nb16  = (N + 15) / 16;
        const int nb64  = (N + 63) / 64;
        const int nb128 = (N + 127) / 128;

        if (stage_mask == 0x1FF) {
            if (c.zbl_on) CK(cudaMemsetAsync(d_has_zbl.p, 0, sizeof(int), st));
            if constexpr (DO_VIRIAL) CK(cudaMemsetAsync(d_Wvir.p, 0, 6 * sizeof(double), st));
        }

        // 0. Optional Long Forward (8 lanes/atom -> 16 atoms per 128-thr CTA)
        if ((stage_mask & 1) && hS2.has_long) {
            if (c.cg_eff == 2 && !c.use_ez)      k_long_fwd<2, false><<<nb16, 128, 0, st>>>(N, d_rowl, d_coll, d_pos_s, d_sh, d_long_rad.p, d_pair_lut.p, d_W.p, d_Glong.p, d_Epair.p);
            else if (c.cg_eff == 3 && !c.use_ez) k_long_fwd<3, false><<<nb16, 128, 0, st>>>(N, d_rowl, d_coll, d_pos_s, d_sh, d_long_rad.p, d_pair_lut.p, d_W.p, d_Glong.p, d_Epair.p);
            else if (c.cg_eff == 2 && c.use_ez)  k_long_fwd<2, true> <<<nb16, 128, 0, st>>>(N, d_rowl, d_coll, d_pos_s, d_sh, d_long_rad.p, d_pair_lut.p, d_W.p, d_Glong.p, d_Epair.p);
            else { fprintf(stderr, "Unsupported long cg_eff=%d use_ez=%d\n", c.cg_eff, c.use_ez); std::exit(1); }
        }

        // 1. Stage-1 Edge Forward + Projections + ZBL
        if (stage_mask & 2) {
            auto run_s1f = [&]() {
                if (c.lmax == 3 && c.cg_eff == 3 && !c.use_ez)
                    k_s1_edge_fwd<3, 3, false><<<nb4, 64, 0, st>>>(N, d_row1, d_col1, d_pos_s, d_sh, d_s1_rad.p, d_W.p, d_G1_0.p, d_V1.p, d_Q1.p, d_O1.p, d_Ezbl.p, d_sw.p, d_dsw_fac.p, d_has_zbl.p);
                else if (c.lmax == 3 && c.cg_eff == 2 && !c.use_ez)
                    k_s1_edge_fwd<3, 2, false><<<nb4, 64, 0, st>>>(N, d_row1, d_col1, d_pos_s, d_sh, d_s1_rad.p, d_W.p, d_G1_0.p, d_V1.p, d_Q1.p, d_O1.p, d_Ezbl.p, d_sw.p, d_dsw_fac.p, d_has_zbl.p);
                else if (c.lmax == 3 && c.cg_eff == 2 && c.use_ez)
                    k_s1_edge_fwd<3, 2, true> <<<nb4, 64, 0, st>>>(N, d_row1, d_col1, d_pos_s, d_sh, d_s1_rad.p, d_W.p, d_G1_0.p, d_V1.p, d_Q1.p, d_O1.p, d_Ezbl.p, d_sw.p, d_dsw_fac.p, d_has_zbl.p);
                else if (c.lmax == 2 && c.cg_eff == 2 && !c.use_ez)
                    k_s1_edge_fwd<2, 2, false><<<nb4, 64, 0, st>>>(N, d_row1, d_col1, d_pos_s, d_sh, d_s1_rad.p, d_W.p, d_G1_0.p, d_V1.p, d_Q1.p, nullptr, d_Ezbl.p, d_sw.p, d_dsw_fac.p, d_has_zbl.p);
                else { fprintf(stderr, "Unsupported S1f lmax=%d cg=%d ez=%d\n", c.lmax, c.cg_eff, c.use_ez); std::exit(1); }
            };
            run_s1f();
        }

        // 2. Stage-1 Atom Forward (128 thr, 0 B SMEM, SoA pre1/B_f32 -> 100% coalesced!)
        if (stage_mask & 4) {
            const float* glp = hS2.has_long ? d_Glong.p : nullptr;
            if (c.lmax == 3 && c.cg_eff == 3 && c.h1 == 32)      k_s1_atom_fwd<3, 3, 32><<<nb128, 128, 0, st>>>(N, N_str, d_pos_s, d_W.p, d_G1_0.p, d_V1.p, d_Q1.p, d_O1.p, glp, d_pre1.p, d_E1.p, d_B_f32.p, d_B_f16.p);
            else if (c.lmax == 3 && c.cg_eff == 2 && c.h1 == 48) k_s1_atom_fwd<3, 2, 48><<<nb128, 128, 0, st>>>(N, N_str, d_pos_s, d_W.p, d_G1_0.p, d_V1.p, d_Q1.p, d_O1.p, glp, d_pre1.p, d_E1.p, d_B_f32.p, d_B_f16.p);
            else if (c.lmax == 3 && c.cg_eff == 2 && c.h1 == 32) k_s1_atom_fwd<3, 2, 32><<<nb128, 128, 0, st>>>(N, N_str, d_pos_s, d_W.p, d_G1_0.p, d_V1.p, d_Q1.p, d_O1.p, glp, d_pre1.p, d_E1.p, d_B_f32.p, d_B_f16.p);
            else if (c.lmax == 2 && c.cg_eff == 2 && c.h1 == 32) k_s1_atom_fwd<2, 2, 32><<<nb128, 128, 0, st>>>(N, N_str, d_pos_s, d_W.p, d_G1_0.p, d_V1.p, d_Q1.p, nullptr, glp, d_pre1.p, d_E1.p, d_B_f32.p, d_B_f16.p);
            else { fprintf(stderr, "Unsupported S1a lmax=%d cg=%d h1=%d\n", c.lmax, c.cg_eff, c.h1); std::exit(1); }
        }

        // 3. Stage-2 TC Forward
        if (stage_mask & 8) {
            if (hS2.has_pair_in_s2) k_s2_m16_fwd<true> <<<nb4, 64, 0, st>>>(N, d_meta2, d_col2, d_pos_s, d_s2_m16.p, d_pair_lut.p, d_cg.p, d_B_f16.p, d_Y.p, d_Epair.p);
            else                    k_s2_m16_fwd<false><<<nb4, 64, 0, st>>>(N, d_meta2, d_col2, d_pos_s, d_s2_m16.p, nullptr,      d_cg.p, d_B_f16.p, d_Y.p, nullptr);
        }

        // 4. Stage-2 Atom (128 thr, 0 B SMEM, SoA pre1/B_f32/dH1_s2 + float4 Y!)
        if (stage_mask & 16) {
            const float* glp = hS2.has_long ? d_Glong.p : nullptr;
            float* dgl2 = hS2.has_long ? d_dGlong_s2.p : nullptr;
            if (c.h1 == 32 && c.h2 == 32)      k_s2_atom<32, 32><<<nb128, 128, 0, st>>>(N, N_str, d_pos_s, d_W.p, d_Y.p, d_B_f32.p, d_pre1.p, glp, d_E1.p, d_Epair.p, d_Ezbl.p, d_sw.p, d_dsw_fac.p, d_Eatom.p, d_eml_dsw.p, d_dB_atom.p, d_dH1_s2.p, dgl2, d_pack64.p);
            else if (c.h1 == 48 && c.h2 == 48) k_s2_atom<48, 48><<<nb128, 128, 0, st>>>(N, N_str, d_pos_s, d_W.p, d_Y.p, d_B_f32.p, d_pre1.p, glp, d_E1.p, d_Epair.p, d_Ezbl.p, d_sw.p, d_dsw_fac.p, d_Eatom.p, d_eml_dsw.p, d_dB_atom.p, d_dH1_s2.p, dgl2, d_pack64.p);
            else { fprintf(stderr, "Unsupported S2a h1=%d h2=%d\n", c.h1, c.h2); std::exit(1); }
        }

        // 5. Stage-2 Zero-Atomic Dual-Factor TC Backward (writes F_out + dB_tot)
        if (stage_mask & 32) {
            if (hS2.has_pair_in_s2) k_s2_m16_bwd<true,  DO_VIRIAL><<<nb4, 64, 0, st>>>(N, d_meta2, d_col2, d_pos_s, d_s2_m16.p, d_pair_lut.p, d_cg.p, d_pack64.p, d_dB_atom.p, d_sw.p, d_has_zbl.p, d_F.p, d_dB_tot.p, d_Wvir.p);
            else                    k_s2_m16_bwd<false, DO_VIRIAL><<<nb4, 64, 0, st>>>(N, d_meta2, d_col2, d_pos_s, d_s2_m16.p, nullptr,      d_cg.p, d_pack64.p, d_dB_atom.p, nullptr, nullptr,    d_F.p, d_dB_tot.p, d_Wvir.p);
        }

        // 6. Stage-1 Atom Backward (coalesced warp-transposed FP16 uint4 dG1_out!)
        if (stage_mask & 64) {
            const float* dgl2 = hS2.has_long ? d_dGlong_s2.p : nullptr;
            float* dglt = hS2.has_long ? d_dGlong_tot.p : nullptr;
            if (c.lmax == 3 && c.cg_eff == 3 && c.h1 == 32)      k_s1_atom_bwd<3, 3, 32><<<nb64, 64, 0, st>>>(N, N_str, d_pos_s, d_W.p, d_V1.p, d_Q1.p, d_O1.p, d_pre1.p, d_sw.p, d_dB_tot.p, d_dH1_s2.p, dgl2, d_dG1.p, dglt);
            else if (c.lmax == 3 && c.cg_eff == 2 && c.h1 == 48) k_s1_atom_bwd<3, 2, 48><<<nb64, 64, 0, st>>>(N, N_str, d_pos_s, d_W.p, d_V1.p, d_Q1.p, d_O1.p, d_pre1.p, d_sw.p, d_dB_tot.p, d_dH1_s2.p, dgl2, d_dG1.p, dglt);
            else if (c.lmax == 3 && c.cg_eff == 2 && c.h1 == 32) k_s1_atom_bwd<3, 2, 32><<<nb64, 64, 0, st>>>(N, N_str, d_pos_s, d_W.p, d_V1.p, d_Q1.p, d_O1.p, d_pre1.p, d_sw.p, d_dB_tot.p, d_dH1_s2.p, dgl2, d_dG1.p, dglt);
            else if (c.lmax == 2 && c.cg_eff == 2 && c.h1 == 32) k_s1_atom_bwd<2, 2, 32><<<nb64, 64, 0, st>>>(N, N_str, d_pos_s, d_W.p, d_V1.p, d_Q1.p, nullptr, d_pre1.p, d_sw.p, d_dB_tot.p, d_dH1_s2.p, dgl2, d_dG1.p, dglt);
        }

        // 7. Stage-1 Edge Backward (reads 2x smaller FP16 uint4 dG1_in -> adds Stage-1 + ZBL force into F_out)
        if (stage_mask & 128) {
            if (c.lmax == 3 && c.cg_eff == 3 && !c.use_ez)      k_s1_edge_bwd<3, 3, false, DO_VIRIAL><<<nb4, 64, 0, st>>>(N, d_row1, d_col1, d_pos_s, d_sh, d_s1_rad.p, d_W.p, d_dG1.p, d_eml_dsw.p, d_has_zbl.p, d_F.p, d_Wvir.p);
            else if (c.lmax == 3 && c.cg_eff == 2 && !c.use_ez) k_s1_edge_bwd<3, 2, false, DO_VIRIAL><<<nb4, 64, 0, st>>>(N, d_row1, d_col1, d_pos_s, d_sh, d_s1_rad.p, d_W.p, d_dG1.p, d_eml_dsw.p, d_has_zbl.p, d_F.p, d_Wvir.p);
            else if (c.lmax == 3 && c.cg_eff == 2 && c.use_ez)  k_s1_edge_bwd<3, 2, true,  DO_VIRIAL><<<nb4, 64, 0, st>>>(N, d_row1, d_col1, d_pos_s, d_sh, d_s1_rad.p, d_W.p, d_dG1.p, d_eml_dsw.p, d_has_zbl.p, d_F.p, d_Wvir.p);
            else if (c.lmax == 2 && c.cg_eff == 2 && !c.use_ez) k_s1_edge_bwd<2, 2, false, DO_VIRIAL><<<nb4, 64, 0, st>>>(N, d_row1, d_col1, d_pos_s, d_sh, d_s1_rad.p, d_W.p, d_dG1.p, d_eml_dsw.p, d_has_zbl.p, d_F.p, d_Wvir.p);
        }

        // 8. Optional Long Backward (8 lanes/atom -> adds zero-rsqrt long + pair force into F_out)
        if ((stage_mask & 256) && hS2.has_long) {
            if (c.cg_eff == 2 && !c.use_ez)      k_long_bwd<2, false, DO_VIRIAL><<<nb16, 128, 0, st>>>(N, d_rowl, d_coll, d_pos_s, d_sh, d_long_rad.p, d_pair_lut.p, d_W.p, d_dGlong_tot.p, d_sw.p, d_has_zbl.p, d_F.p, d_Wvir.p);
            else if (c.cg_eff == 3 && !c.use_ez) k_long_bwd<3, false, DO_VIRIAL><<<nb16, 128, 0, st>>>(N, d_rowl, d_coll, d_pos_s, d_sh, d_long_rad.p, d_pair_lut.p, d_W.p, d_dGlong_tot.p, d_sw.p, d_has_zbl.p, d_F.p, d_Wvir.p);
            else if (c.cg_eff == 2 && c.use_ez)  k_long_bwd<2, true,  DO_VIRIAL><<<nb16, 128, 0, st>>>(N, d_rowl, d_coll, d_pos_s, d_sh, d_long_rad.p, d_pair_lut.p, d_W.p, d_dGlong_tot.p, d_sw.p, d_has_zbl.p, d_F.p, d_Wvir.p);
        }
    }
};

// ============================================================================
// V21-MD GPU Kernels (128-bit double2 SoA Verlet + Spatial Binning +
// Species-Partitioned PART_L2 Filter + Conditional Graph Gate + FP64 Energy)
// ============================================================================
struct MdMass { double inv_m[4], m[4]; };

__global__ void k_tcu_verlet_step(
    int Np, int S, double dt,
    float th_out2, float th_l2_2, float th_l1_2, bool chk_l2, bool chk_l1,
    MdMass ms, const float4* __restrict__ Fs,
    double2* __restrict__ pxy64, double2* __restrict__ pzv64, double2* __restrict__ vyz64,
    const float4* __restrict__ ref_out, const float4* __restrict__ ref_l2, const float4* __restrict__ ref_l1,
    float4* __restrict__ pos_s, int* __restrict__ flags)
{
    const int si = blockIdx.x * blockDim.x + threadIdx.x;
    bool to = false, t2 = false, t1 = false;
    if (si < Np) {
        float4 ro = __ldg(ref_out + si);
        uint32_t sp = __float_as_uint(ro.w);
        if ((int)sp < S) {
            float4 fi = __ldg(Fs + si);
            double k = dt * kMdConv * ms.inv_m[sp];
            double2 pxy = pxy64[si], pzv = pzv64[si], vyz = vyz64[si];
            double vx = pzv.y + k * (double)fi.x;
            double vy = vyz.x + k * (double)fi.y;
            double vz = vyz.y + k * (double)fi.z;
            double x  = pxy.x + dt * vx, y = pxy.y + dt * vy, z = pzv.x + dt * vz;
            pxy64[si] = make_double2(x, y); pzv64[si] = make_double2(z, vx); vyz64[si] = make_double2(vy, vz);
            float xf = (float)x, yf = (float)y, zf = (float)z;
            pos_s[si] = make_float4(xf, yf, zf, ro.w);
            float dx = xf - ro.x, dy = yf - ro.y, dz = zf - ro.z;
            if (dx*dx + dy*dy + dz*dz >= th_out2) to = true;
            if (chk_l2) { float4 r2 = __ldg(ref_l2 + si); dx=xf-r2.x; dy=yf-r2.y; dz=zf-r2.z; if (dx*dx+dy*dy+dz*dz >= th_l2_2) t2 = true; }
            if (chk_l1) { float4 r1 = __ldg(ref_l1 + si); dx=xf-r1.x; dy=yf-r1.y; dz=zf-r1.z; if (dx*dx+dy*dy+dz*dz >= th_l1_2) t1 = true; }
        }
    }
    unsigned mo = __ballot_sync(TCU_FULL, to), m2 = chk_l2 ? __ballot_sync(TCU_FULL, t2) : 0u, m1 = chk_l1 ? __ballot_sync(TCU_FULL, t1) : 0u;
    if ((threadIdx.x & 31) == 0) {
        if (mo) atomicOr(flags + 0, 1);
        if (m2) atomicOr(flags + 1, 1);
        if (m1) atomicOr(flags + 2, 1);
    }
}

#if CUDART_VERSION >= 12040
__global__ void k_tcu_verlet_step_cond(
    int Np, int S, double dt,
    float th_out2, float th_l2_2, float th_l1_2, bool chk_l2, bool chk_l1,
    MdMass ms, const float4* __restrict__ Fs,
    double2* __restrict__ pxy64, double2* __restrict__ pzv64, double2* __restrict__ vyz64,
    const float4* __restrict__ ref_out, const float4* __restrict__ ref_l2, const float4* __restrict__ ref_l1,
    float4* __restrict__ pos_s, int* __restrict__ flags,
    cudaGraphConditionalHandle h_reb, cudaGraphConditionalHandle h_while)
{
    __shared__ int s_trig[3];
    if (threadIdx.x < 3) s_trig[threadIdx.x] = 0;
    __syncthreads();
    const int si = blockIdx.x * blockDim.x + threadIdx.x;
    bool to = false, t2 = false, t1 = false;
    if (si < Np) {
        float4 ro = __ldg(ref_out + si);
        uint32_t sp = __float_as_uint(ro.w);
        if ((int)sp < S) {
            float4 fi = __ldg(Fs + si);
            double k = dt * kMdConv * ms.inv_m[sp];
            double2 pxy = pxy64[si], pzv = pzv64[si], vyz = vyz64[si];
            double vx = pzv.y + k * (double)fi.x;
            double vy = vyz.x + k * (double)fi.y;
            double vz = vyz.y + k * (double)fi.z;
            double x  = pxy.x + dt * vx, y = pxy.y + dt * vy, z = pzv.x + dt * vz;
            pxy64[si] = make_double2(x, y); pzv64[si] = make_double2(z, vx); vyz64[si] = make_double2(vy, vz);
            float xf = (float)x, yf = (float)y, zf = (float)z;
            pos_s[si] = make_float4(xf, yf, zf, ro.w);
            float dx = xf - ro.x, dy = yf - ro.y, dz = zf - ro.z;
            if (dx*dx + dy*dy + dz*dz >= th_out2) to = true;
            if (chk_l2) { float4 r2 = __ldg(ref_l2 + si); dx=xf-r2.x; dy=yf-r2.y; dz=zf-r2.z; if (dx*dx+dy*dy+dz*dz >= th_l2_2) t2 = true; }
            if (chk_l1) { float4 r1 = __ldg(ref_l1 + si); dx=xf-r1.x; dy=yf-r1.y; dz=zf-r1.z; if (dx*dx+dy*dy+dz*dz >= th_l1_2) t1 = true; }
        }
    }
    unsigned mo = __ballot_sync(TCU_FULL, to), m2 = chk_l2 ? __ballot_sync(TCU_FULL, t2) : 0u, m1 = chk_l1 ? __ballot_sync(TCU_FULL, t1) : 0u;
    if ((threadIdx.x & 31) == 0) {
        if (mo) atomicOr(&s_trig[0], 1);
        if (m2) atomicOr(&s_trig[1], 1);
        if (m1) atomicOr(&s_trig[2], 1);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        if (s_trig[0]) atomicOr(flags + 0, 1);
        if (s_trig[1]) atomicOr(flags + 1, 1);
        if (s_trig[2]) atomicOr(flags + 2, 1);
        __threadfence();
        int done = atomicAdd(flags + 10, 1) + 1;
        if (done == (int)gridDim.x) {
            flags[10] = 0;
            int need = (flags[0] | flags[1] | flags[2]);
            cudaGraphSetConditional(h_reb, need ? 1u : 0u);
            int st = flags[3] + 1;
            flags[3] = st;
            cudaGraphSetConditional(h_while, (st < flags[4]) ? 1u : 0u);
        }
    }
}

__global__ void k_tcu_reb_dispatch(
    bool chk_l2, bool chk_l1, int* __restrict__ flags,
    cudaGraphConditionalHandle h_out, cudaGraphConditionalHandle h_l2, cudaGraphConditionalHandle h_l1)
{
    int f0 = flags[0], f1 = chk_l2 ? flags[1] : 0, f2 = chk_l1 ? flags[2] : 0;
    flags[0] = flags[1] = flags[2] = 0;
    if (f0)      { flags[6]++; cudaGraphSetConditional(h_out, 1u); if (chk_l2) cudaGraphSetConditional(h_l2, 0u); if (chk_l1) cudaGraphSetConditional(h_l1, 0u); }
    else if (f1) { flags[7]++; cudaGraphSetConditional(h_out, 0u); cudaGraphSetConditional(h_l2, 1u); if (chk_l1) cudaGraphSetConditional(h_l1, 0u); }
    else if (f2) { flags[8]++; cudaGraphSetConditional(h_out, 0u); if (chk_l2) cudaGraphSetConditional(h_l2, 0u); cudaGraphSetConditional(h_l1, 1u); }
    else         { cudaGraphSetConditional(h_out, 0u); if (chk_l2) cudaGraphSetConditional(h_l2, 0u); if (chk_l1) cudaGraphSetConditional(h_l1, 0u); }
}

__global__ void k_tcu_check_ovf(
    int kind, int cap_o, int cap_1, int cap_2, int cap_l,
    int cap_c1, int cap_c2, int cap_cl,
    const int* __restrict__ ovf, const int* __restrict__ tot1, const int* __restrict__ tot2, const int* __restrict__ totl,
    int* __restrict__ flags, cudaGraphConditionalHandle h_while)
{
    bool bad = (ovf[0] > cap_o) || (ovf[1] > cap_1) || (ovf[2] > cap_2) || (ovf[3] > cap_l);
    if (tot1 && *tot1 > cap_c1) bad = true;
    if (tot2 && *tot2 > cap_c2) bad = true;
    if (totl && *totl > cap_cl) bad = true;
    if (bad) {
        flags[5] = 1;
        flags[9] = kind;
        cudaGraphSetConditional(h_while, 0u);
    }
}
#endif

__global__ void k_tcu_half_kick(
    int Np, int S, double hdt, MdMass ms, const int* __restrict__ perm, const int* __restrict__ zs,
    const float4* __restrict__ Fs, double2* __restrict__ pzv64, double2* __restrict__ vyz64)
{
    int si = blockIdx.x * blockDim.x + threadIdx.x;
    if (si >= Np || perm[si] < 0) return;
    int sp = zs[si];
    double k = hdt * kMdConv * ms.inv_m[sp];
    float4 fi = Fs[si];
    double2 pzv = pzv64[si], vyz = vyz64[si];
    pzv.y += k * (double)fi.x; vyz.x += k * (double)fi.y; vyz.y += k * (double)fi.z;
    pzv64[si] = pzv; vyz64[si] = vyz;
}

__global__ void k_tcu_ekin_epot64(
    int Np, int S, MdMass ms, const int* __restrict__ perm, const int* __restrict__ zs,
    const double2* __restrict__ pzv64, const double2* __restrict__ vyz64, const float* __restrict__ Eatom,
    double* __restrict__ out_ek_ep)
{
    double ek = 0.0, ep = 0.0;
    for (int si = blockIdx.x * blockDim.x + threadIdx.x; si < Np; si += blockDim.x * gridDim.x) {
        if (perm[si] < 0) continue;
        int sp = zs[si];
        double vx = pzv64[si].y, vy = vyz64[si].x, vz = vyz64[si].y;
        ek += 0.5 * ms.m[sp] * (vx*vx + vy*vy + vz*vz) / kMdConv;
        ep += (double)Eatom[si];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ek += __shfl_xor_sync(TCU_FULL, ek, off);
        ep += __shfl_xor_sync(TCU_FULL, ep, off);
    }
    if ((threadIdx.x & 31) == 0) {
        atomicAdd(out_ek_ep + 0, ek);
        atomicAdd(out_ek_ep + 1, ep);
    }
}

__global__ void k_tcu_rescale_vel(
    int Np, const int* __restrict__ perm, double vscale,
    double2* __restrict__ pzv64, double2* __restrict__ vyz64)
{
    int si = blockIdx.x * blockDim.x + threadIdx.x;
    if (si >= Np || perm[si] < 0) return;
    double2 pzv = pzv64[si], vyz = vyz64[si];
    pzv.y *= vscale; vyz.x *= vscale; vyz.y *= vscale;
    pzv64[si] = pzv; vyz64[si] = vyz;
}

// Spatial binning & coalesced outer neighbor list builder (exact shift convention: dx = rj + sh - ri!)
__global__ void k_tcu_wrap_and_bin(
    int Np, MdCell cell, int nx, int ny, int nz,
    const int* __restrict__ perm, const int* __restrict__ zs,
    double2* __restrict__ pxy64, double2* __restrict__ pzv64,
    float4* __restrict__ ref_out, float4* __restrict__ ref_l2, float4* __restrict__ ref_l1,
    float4* __restrict__ pos_s, int* __restrict__ atom_bin, int* __restrict__ bin_cnt)
{
    int si = blockIdx.x * blockDim.x + threadIdx.x;
    if (si >= Np) return;
    if (perm[si] < 0) {
        atom_bin[si] = -1;
        ref_out[si] = make_float4(0.f, 0.f, 0.f, __uint_as_float(4u));
        return;
    }
    double2 pxy = pxy64[si], pzv = pzv64[si];
    double x0 = pxy.x, y0 = pxy.y, z0 = pzv.x;
    double f0 = x0*cell.inv[0] + y0*cell.inv[3] + z0*cell.inv[6]; f0 -= floor(f0); if (f0 >= 1.0) f0 = 0.0;
    double f1 = x0*cell.inv[1] + y0*cell.inv[4] + z0*cell.inv[7]; f1 -= floor(f1); if (f1 >= 1.0) f1 = 0.0;
    double f2 = x0*cell.inv[2] + y0*cell.inv[5] + z0*cell.inv[8]; f2 -= floor(f2); if (f2 >= 1.0) f2 = 0.0;
    double x = f0*cell.c[0] + f1*cell.c[3] + f2*cell.c[6];
    double y = f0*cell.c[1] + f1*cell.c[4] + f2*cell.c[7];
    double z = f0*cell.c[2] + f1*cell.c[5] + f2*cell.c[8];
    pxy64[si] = make_double2(x, y); pzv.x = z; pzv64[si] = pzv;
    float4 pf = make_float4((float)x, (float)y, (float)z, __uint_as_float((uint32_t)zs[si]));
    pos_s[si] = pf; ref_out[si] = pf; ref_l2[si] = pf; ref_l1[si] = pf;
    int bx = min(nx - 1, max(0, (int)(f0 * nx)));
    int by = min(ny - 1, max(0, (int)(f1 * ny)));
    int bz = min(nz - 1, max(0, (int)(f2 * nz)));
    int b = (bx * ny + by) * nz + bz;
    atom_bin[si] = b;
    atomicAdd(bin_cnt + b, 1);
}

__global__ void k_tcu_scatter_bins(
    int Np, const int* __restrict__ atom_bin, const float4* __restrict__ pos_s,
    int* __restrict__ bin_cur, float4* __restrict__ bin_pos, int* __restrict__ bin_si,
    int* __restrict__ bin_b, int* __restrict__ si_p)
{
    int si = blockIdx.x * blockDim.x + threadIdx.x;
    if (si >= Np) return;
    int b = atom_bin[si];
    if (b < 0) { si_p[si] = -1; return; }
    int dst = atomicAdd(bin_cur + b, 1);
    float4 p = pos_s[si];
    bin_pos[dst] = make_float4(p.x, p.y, p.z, __int_as_float(si));
    bin_si[dst] = si; bin_b[dst] = b; si_p[si] = dst;
}

static constexpr int kTcuMaxSt = 343;
__global__ void __launch_bounds__(128) k_tcu_fill_outer(
    int N, int nx, int ny, int nz, int n_st, float r_outer2, int outer_stride,
    const char4* __restrict__ stencil, const float4* __restrict__ sh_in,
    const int* __restrict__ bin_off, const float4* __restrict__ bin_pos, const int* __restrict__ bin_b,
    uint32_t* __restrict__ outer_eid, int* __restrict__ outer_deg, int* __restrict__ ovf0)
{
    __shared__ float4 sSh[32];
    __shared__ char4  sSt[kTcuMaxSt];
    if (threadIdx.x < 32) sSh[threadIdx.x] = sh_in[threadIdx.x];
    int n_sm = (n_st <= kTcuMaxSt) ? n_st : 0;
    for (int k = threadIdx.x; k < n_sm; k += 128) sSt[k] = stencil[k];
    __syncthreads();

    constexpr int LANES = 4;
    const int p_atom = blockIdx.x * (128 / LANES) + (threadIdx.x / LANES);
    const int sub_ln = threadIdx.x & (LANES - 1);
    if (p_atom >= N) return;
    const int b = __ldg(bin_b + p_atom);
    const float4 pi = __ldg(bin_pos + p_atom);
    const int bz = b % nz, tmp = b / nz, by = tmp % ny, bx = tmp / ny;
    const int sub_in_w = (threadIdx.x & 31) / LANES;
    const unsigned sub_mask = (((1u << LANES) - 1u) << (sub_in_w * LANES));
    const unsigned lo_mask  = (((1u << sub_ln) - 1u) << (sub_in_w * LANES));
    uint32_t* dst = outer_eid + (size_t)p_atom * outer_stride;
    int deg = 0;

    for (int s = 0; s < n_st; ++s) {
        char4 st = n_sm ? sSt[s] : __ldg(stencil + s);
        // dx = (pj + sh) - pi: if nbx < 0 (wrapped to nx-1), image of j is at -L -> sx = -1!
        int nbx = bx + (int)st.x, sx = 0;
        if (nx == 1) { nbx = 0; sx = (int)st.x; }
        else if (nbx < 0) { nbx += nx; sx = -1; }
        else if (nbx >= nx) { nbx -= nx; sx = 1; }
        int nby = by + (int)st.y, sy = 0;
        if (ny == 1) { nby = 0; sy = (int)st.y; }
        else if (nby < 0) { nby += ny; sy = -1; }
        else if (nby >= ny) { nby -= ny; sy = 1; }
        int nbz = bz + (int)st.z, sz = 0;
        if (nz == 1) { nbz = 0; sz = (int)st.z; }
        else if (nbz < 0) { nbz += nz; sy = sy; sz = -1; }
        else if (nbz >= nz) { nbz -= nz; sz = 1; }

        int sc = (sx + 1) * 9 + (sy + 1) * 3 + (sz + 1);
        float4 sv = sSh[sc];
        float ox = sv.x - pi.x, oy = sv.y - pi.y, oz = sv.z - pi.z;
        int nb = (nbx * ny + nby) * nz + nbz;
        int p0 = __ldg(bin_off + nb), p1 = __ldg(bin_off + nb + 1);
        for (int p = p0; p < p1; p += LANES) {
            int idx = p + sub_ln;
            bool hit = false; uint32_t eid = 0u;
            if (idx < p1 && (idx != p_atom || sc != 13)) {
                float4 pj = __ldg(bin_pos + idx);
                float dx = pj.x + ox, dy = pj.y + oy, dz = pj.z + oz;
                float d2 = dx*dx + dy*dy + dz*dz;
                if (d2 < r_outer2 && d2 > 1e-12f) {
                    hit = true;
                    eid = ((uint32_t)__float_as_int(pj.w) << 5) | (uint32_t)sc;
                }
            }
            unsigned bm = __ballot_sync(sub_mask, hit) & sub_mask;
            if (bm) {
                if (hit) { int rk = __popc(bm & lo_mask); if (deg + rk < outer_stride) dst[deg + rk] = eid; }
                deg += __popc(bm);
            }
        }
    }
    if (sub_ln == 0) {
        outer_deg[p_atom] = deg;
        if (deg > outer_stride) atomicMax(ovf0, deg);
    }
}

// Multi-list filter: outer -> tmp1 (L1), tmp2 (L2 PART_L2 with species buckets!), optional tmpl (Long)
// 1 warp per atom (4 warps/CTA = 128 thr) -> ultra-fast coalesced scan!
__global__ void __launch_bounds__(128) k_tcu_filter_multi(
    int N, int S, bool shared_c, bool do_l2, bool do_long,
    float r1_2, float r2_2, float r2_core2, float rl_2,
    int outer_stride, int t1_stride, int t2_stride, int tl_stride,
    const int* __restrict__ bin_si, const float4* __restrict__ pos_s, const float4* __restrict__ sh_in,
    const uint32_t* __restrict__ outer_eid, const int* __restrict__ outer_deg,
    uint32_t* __restrict__ tmp1_eid, int* __restrict__ tmp1_deg,
    uint32_t* __restrict__ tmp2_eid, uint4* __restrict__ tmp2_meta_cnt, int* __restrict__ tmp2_deg,
    uint32_t* __restrict__ tmpl_eid, int* __restrict__ tmpl_deg,
    float4* __restrict__ ref_l2, float4* __restrict__ ref_l1, int* __restrict__ ovf)
{
    __shared__ float4 sSh[32];
    if (threadIdx.x < 32) sSh[threadIdx.x] = sh_in[threadIdx.x];
    __syncthreads();

    const int wid = threadIdx.x >> 5;
    const int ln  = threadIdx.x & 31;
    const int p_atom = blockIdx.x * 4 + wid;
    if (p_atom >= N) return;
    const int si = __ldg(bin_si + p_atom);
    const float4 pi = __ldg(pos_s + si);
    if (ln == 0) {
        if (ref_l1) ref_l1[si] = pi;
        if (ref_l2 && do_l2) ref_l2[si] = pi;
    }

    const uint32_t* src = outer_eid + (size_t)p_atom * outer_stride;
    const int ndeg = min(__ldg(outer_deg + p_atom), outer_stride);
    const unsigned lo_mask = (1u << ln) - 1u;

    uint32_t* d1 = tmp1_eid + (size_t)p_atom * t1_stride;
    uint32_t* d2 = do_l2 ? (tmp2_eid + (size_t)p_atom * t2_stride) : nullptr;
    uint32_t* dl = do_long ? (tmpl_eid + (size_t)p_atom * tl_stride) : nullptr;
    int c1 = 0, c2 = 0, cl = 0;
    int fc[4] = {0, 0, 0, 0}, sc[4] = {0, 0, 0, 0};

    for (int off = 0; off < ndeg; off += 32) {
        int e = off + ln;
        bool h1 = false, h2 = false, h2_core = false, hl = false;
        uint32_t eid = 0u;
        int spj = 0;
        if (e < ndeg) {
            eid = __ldg(src + e);
            int sj = (int)(eid >> 5);
            float4 pj = __ldg(pos_s + sj);
            float4 sv = sSh[eid & 31u];
            float dx = (pj.x + sv.x) - pi.x, dy = (pj.y + sv.y) - pi.y, dz = (pj.z + sv.z) - pi.z;
            float d2 = dx*dx + dy*dy + dz*dz;
            h1 = (d2 < r1_2);
            if (do_l2 && d2 < r2_2) {
                h2 = true;
                h2_core = (d2 < r2_core2);
                spj = shared_c ? 0 : (int)__float_as_uint(pj.w);
            }
            if (do_long && d2 < rl_2) hl = true;
        }
        unsigned b1 = __ballot_sync(TCU_FULL, h1);
        if (b1) {
            if (h1) { int rk = __popc(b1 & lo_mask); if (c1 + rk < t1_stride) d1[c1 + rk] = eid; }
            c1 += __popc(b1);
        }
        if (do_l2) {
            unsigned b2 = __ballot_sync(TCU_FULL, h2);
            if (b2) {
                if (h2) {
                    int rk = __popc(b2 & lo_mask);
                    // Tag top 3 bits? No, eid uses 27+5 bits; store raw eid and recount spj on pack!
                    if (c2 + rk < t2_stride) d2[c2 + rk] = eid;
                }
                c2 += __popc(b2);
                // Count front/skin per species via warp ballot (at most 4 species!)
                int nseg = shared_c ? 1 : S;
                for (int s = 0; s < nseg; ++s) {
                    fc[s] += __popc(__ballot_sync(TCU_FULL, h2 && h2_core && spj == s));
                    sc[s] += __popc(__ballot_sync(TCU_FULL, h2 && !h2_core && spj == s));
                }
            }
        }
        if (do_long) {
            unsigned bl = __ballot_sync(TCU_FULL, hl);
            if (bl) {
                if (hl) { int rk = __popc(bl & lo_mask); if (cl + rk < tl_stride) dl[cl + rk] = eid; }
                cl += __popc(bl);
            }
        }
    }
    if (ln == 0) {
        tmp1_deg[si] = c1;
        if (c1 > t1_stride) atomicMax(ovf + 1, c1);
        if (do_l2) {
            tmp2_deg[si] = c2;
            uint32_t fc4 = (uint32_t)fc[0] | ((uint32_t)fc[1] << 8) | ((uint32_t)fc[2] << 16) | ((uint32_t)fc[3] << 24);
            uint32_t sc4 = (uint32_t)sc[0] | ((uint32_t)sc[1] << 8) | ((uint32_t)sc[2] << 16) | ((uint32_t)sc[3] << 24);
            tmp2_meta_cnt[si] = make_uint4(0u, (uint32_t)(fc[0]+fc[1]+fc[2]+fc[3]), fc4, sc4);
            if (c2 > t2_stride) atomicMax(ovf + 2, c2);
        }
        if (do_long) {
            tmpl_deg[si] = cl;
            if (cl > tl_stride) atomicMax(ovf + 3, cl);
        }
    }
}

// Pack plain CSR (row1/col1 or rowl/coll): 8 atoms/block (16 lanes/atom)
__global__ void __launch_bounds__(128) k_tcu_pack_csr(
    int Np, int tmp_stride, int col_cap,
    const int* __restrict__ si_p, const int* __restrict__ row, const uint32_t* __restrict__ tmp_eid,
    uint32_t* __restrict__ col_out)
{
    const int si = blockIdx.x * 8 + (threadIdx.x >> 4);
    const int k  = threadIdx.x & 15;
    if (si >= Np) return;
    int p = __ldg(si_p + si);
    if (p < 0) return;
    int r0 = __ldg(row + si), r1 = __ldg(row + si + 1);
    if (r1 > col_cap) return;
    int deg = r1 - r0;
    const uint32_t* src = tmp_eid + (size_t)p * tmp_stride;
    for (int e = k; e < deg; e += 16) col_out[r0 + e] = __ldg(src + e);
}

// Pack Species-Partitioned PART_L2 CSR for Stage-2 TC (col2 sorted [front(sp=0..S-1), skin(sp=0..S-1)]!)
// 1 warp per atom (4 warps/CTA = 128 thr) -> exact zero-atomic perC metadata + coalesced writes!
__global__ void __launch_bounds__(128) k_tcu_pack_s2_part(
    int Np, int S, bool shared_c, float r2_core2, int tmp2_stride, int col2_cap,
    const int* __restrict__ si_p, const float4* __restrict__ pos_s, const float4* __restrict__ sh_in,
    const int* __restrict__ row2, const uint4* __restrict__ tmp2_meta_cnt, const uint32_t* __restrict__ tmp2_eid,
    uint4* __restrict__ atom_meta2, uint32_t* __restrict__ col2_out)
{
    __shared__ float4 sSh[32];
    if (threadIdx.x < 32) sSh[threadIdx.x] = sh_in[threadIdx.x];
    __syncthreads();

    const int wid = threadIdx.x >> 5;
    const int ln  = threadIdx.x & 31;
    const int si  = blockIdx.x * 4 + wid;
    if (si >= Np) return;
    int p = __ldg(si_p + si);
    if (p < 0) { if (ln == 0) atom_meta2[si] = make_uint4(0u, 0u, 0u, 0u); return; }

    int r0 = __ldg(row2 + si), r1 = __ldg(row2 + si + 1);
    uint4 mc = __ldg(tmp2_meta_cnt + si);
    int near_end = r0 + (int)mc.y;
    if (ln == 0) atom_meta2[si] = make_uint4((uint32_t)r0, (uint32_t)near_end, mc.z, mc.w);
    if (r1 > col2_cap) return;

    int deg = r1 - r0;
    const uint32_t* src = tmp2_eid + (size_t)p * tmp2_stride;
    const float4 pi = __ldg(pos_s + si);
    const unsigned lo_mask = (1u << ln) - 1u;

    int f_cur[4], s_cur[4];
    int fo = r0, so = near_end;
    int nseg = shared_c ? 1 : S;
    for (int s = 0; s < nseg; ++s) {
        f_cur[s] = fo; fo += md_byte(mc.z, s);
        s_cur[s] = so; so += md_byte(mc.w, s);
    }

    for (int off = 0; off < deg; off += 32) {
        int e = off + ln;
        bool act = (e < deg);
        uint32_t eid = act ? __ldg(src + e) : 0u;
        int spj = 0; bool is_core = false;
        if (act) {
            float4 pj = __ldg(pos_s + (eid >> 5));
            float4 sv = sSh[eid & 31u];
            float dx = (pj.x + sv.x) - pi.x, dy = (pj.y + sv.y) - pi.y, dz = (pj.z + sv.z) - pi.z;
            is_core = (dx*dx + dy*dy + dz*dz < r2_core2);
            spj = shared_c ? 0 : (int)__float_as_uint(pj.w);
        }
        for (int s = 0; s < nseg; ++s) {
            unsigned bf = __ballot_sync(TCU_FULL, act && is_core && spj == s);
            if (bf) {
                if (act && is_core && spj == s) col2_out[f_cur[s] + __popc(bf & lo_mask)] = eid;
                f_cur[s] += __popc(bf);
            }
            unsigned bs = __ballot_sync(TCU_FULL, act && !is_core && spj == s);
            if (bs) {
                if (act && !is_core && spj == s) col2_out[s_cur[s] + __popc(bs & lo_mask)] = eid;
                s_cur[s] += __popc(bs);
            }
        }
    }
}

// ============================================================================
// Mode 1: --verify (Dataset Accuracy + FD Force Check + Determinism!)
// ============================================================================
static void run_verify(TcuGpuModel& M, const std::string& xyz_path, int max_frames, bool do_fd, const std::string& dump_path) {
    auto frames = load_extxyz(xyz_path, M.ck.cfg, max_frames);
    cudaStream_t st; CK(cudaStreamCreate(&st));
    DevBuf<float4> d_pos, d_sh;
    DevBuf<int> d_row1, d_rowl;
    DevBuf<uint32_t> d_col1, d_col2, d_coll;
    DevBuf<uint4> d_meta2;

    double ss_f = 0.0, ss_e = 0.0, ss_s = 0.0;
    int n_f = 0, n_e = 0, n_s = 0;
    std::vector<float> all_F_pred;
    std::vector<double> all_E_pred;

    for (size_t fi = 0; fi < frames.size(); ++fi) {
        const auto& fr = frames[fi];
        M.ensure_ws(fr.N);
        auto L = build_host_frame_lists(fr, M.ck.cfg, 0.0);
        M.upload_shifts(L.shifts, st);
        d_pos.up(L.pos_s, st); d_sh.up(L.shifts, st);
        d_row1.up(L.row1, st); d_col1.up(L.col1, st);
        d_meta2.up(L.meta2, st); d_col2.up(L.col2, st);
        if (M.hS2.has_long) { d_rowl.up(L.rowl, st); d_coll.up(L.coll, st); }

        M.launch_step<true>(fr.N, d_pos.p, d_sh.p, d_row1.p, d_col1.p, d_meta2.p, d_col2.p,
                            M.hS2.has_long ? d_rowl.p : nullptr, M.hS2.has_long ? d_coll.p : nullptr, st);
        CK(cudaStreamSynchronize(st));

        std::vector<float4> hF(fr.N);
        std::vector<float> hE(fr.N);
        double hW[6] = {};
        CK(cudaMemcpy(hF.data(), M.d_F.p, fr.N * sizeof(float4), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hE.data(), M.d_Eatom.p, fr.N * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hW, M.d_Wvir.p, 6 * sizeof(double), cudaMemcpyDeviceToHost));

        double Etot = 0.0;
        for (int i = 0; i < fr.N; ++i) Etot += (double)hE[i];
        all_E_pred.push_back(Etot);
        for (int i = 0; i < fr.N; ++i) {
            all_F_pred.push_back(hF[i].x); all_F_pred.push_back(hF[i].y); all_F_pred.push_back(hF[i].z);
        }

        if (fr.has_energy) { double de = (Etot - fr.energy) / fr.N; ss_e += de * de; ++n_e; }
        if (fr.has_forces) {
            for (int i = 0; i < fr.N; ++i) {
                double dx = hF[i].x - fr.forces[3*i+0];
                double dy = hF[i].y - fr.forces[3*i+1];
                double dz = hF[i].z - fr.forces[3*i+2];
                ss_f += dx*dx + dy*dy + dz*dz;
                n_f += 3;
            }
        }
        if (fr.has_stress && fr.vol > 0.0) {
            for (int k = 0; k < 6; ++k) {
                double ds = (hW[k] / fr.vol) - fr.stress[k];
                ss_s += ds * ds; ++n_s;
            }
        }

        // Bitwise determinism & PART_L2 parity on frame 0 (same DO_VIRIAL=true instantiation!)
        if (fi == 0) {
            M.launch_step<true>(fr.N, d_pos.p, d_sh.p, d_row1.p, d_col1.p, d_meta2.p, d_col2.p,
                                M.hS2.has_long ? d_rowl.p : nullptr, M.hS2.has_long ? d_coll.p : nullptr, st);
            CK(cudaStreamSynchronize(st));
            std::vector<float4> hF2(fr.N);
            CK(cudaMemcpy(hF2.data(), M.d_F.p, fr.N * sizeof(float4), cudaMemcpyDeviceToHost));
            int det_diff = 0;
            for (int i = 0; i < fr.N; ++i)
                if (std::memcmp(&hF[i], &hF2[i], 12) != 0) ++det_diff;
            // Check padded list parity (extra skin edges must give identical forces!)
            auto Lp = build_host_frame_lists(fr, M.ck.cfg, 0.5);
            d_row1.up(Lp.row1, st); d_col1.up(Lp.col1, st);
            d_meta2.up(Lp.meta2, st); d_col2.up(Lp.col2, st);
            if (M.hS2.has_long) { d_rowl.up(Lp.rowl, st); d_coll.up(Lp.coll, st); }
            M.launch_step<true>(fr.N, d_pos.p, d_sh.p, d_row1.p, d_col1.p, d_meta2.p, d_col2.p,
                                M.hS2.has_long ? d_rowl.p : nullptr, M.hS2.has_long ? d_coll.p : nullptr, st);
            CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(hF2.data(), M.d_F.p, fr.N * sizeof(float4), cudaMemcpyDeviceToHost));
            double max_skin_df = 0.0;
            for (int i = 0; i < fr.N; ++i)
                max_skin_df = std::max({max_skin_df, (double)std::fabs(hF[i].x-hF2[i].x), (double)std::fabs(hF[i].y-hF2[i].y), (double)std::fabs(hF[i].z-hF2[i].z)});
            printf("  frame0 check: N=%d det_diffs=%d skin0.5_max|dF|=%.3e eV/A\n", fr.N, det_diff, max_skin_df);
        }
    }

    double f_rmse = n_f ? 1000.0 * std::sqrt(ss_f / n_f) : 0.0;
    double e_rmse = n_e ? 1000.0 * std::sqrt(ss_e / n_e) : 0.0;
    double s_rmse = n_s ? 1000.0 * std::sqrt(ss_s / n_s) : 0.0;
    printf("VERIFY [%s] (%zu frames): F_rmse=%.4f meV/A | E_rmse=%.4f meV/at | S_rmse=%.4f meV/A^3\n",
           xyz_path.c_str(), frames.size(), f_rmse, e_rmse, s_rmse);

    if (!dump_path.empty()) {
        FILE* fp = std::fopen(dump_path.c_str(), "wb");
        int nf = (int)frames.size(), nt = (int)all_F_pred.size();
        std::fwrite(&nf, sizeof(int), 1, fp);
        std::fwrite(all_E_pred.data(), sizeof(double), nf, fp);
        std::fwrite(&nt, sizeof(int), 1, fp);
        std::fwrite(all_F_pred.data(), sizeof(float), nt, fp);
        std::fclose(fp);
        printf("  dumped predictions to %s\n", dump_path.c_str());
    }

    // Central-FD check on frame 0 (first 6 atoms, h = 1e-3 A for FP32 energy precision)
    if (do_fd && !frames.empty()) {
        XyzFrame fr = frames[0];
        auto L = build_host_frame_lists(fr, M.ck.cfg, 0.25);
        M.ensure_ws(fr.N);
        M.upload_shifts(L.shifts, st);
        d_sh.up(L.shifts, st);
        d_row1.up(L.row1, st); d_col1.up(L.col1, st);
        d_meta2.up(L.meta2, st); d_col2.up(L.col2, st);
        if (M.hS2.has_long) { d_rowl.up(L.rowl, st); d_coll.up(L.coll, st); }

        auto eval_EF = [&](const std::vector<float4>& ps, std::vector<float4>& Fout) -> double {
            d_pos.up(ps, st);
            M.launch_step<false>(fr.N, d_pos.p, d_sh.p, d_row1.p, d_col1.p, d_meta2.p, d_col2.p,
                                 M.hS2.has_long ? d_rowl.p : nullptr, M.hS2.has_long ? d_coll.p : nullptr, st);
            CK(cudaStreamSynchronize(st));
            std::vector<float> hE(fr.N);
            Fout.resize(fr.N);
            CK(cudaMemcpy(hE.data(), M.d_Eatom.p, fr.N * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(Fout.data(), M.d_F.p, fr.N * sizeof(float4), cudaMemcpyDeviceToHost));
            double Et = 0.0; for (int i = 0; i < fr.N; ++i) Et += (double)hE[i];
            return Et;
        };
        std::vector<float4> F0, dummyF;
        eval_EF(L.pos_s, F0);
        const float hh = 2e-3f;
        int nchk = std::min(fr.N, 6);
        double max_err = 0.0, ss_err = 0.0;
        for (int a = 0; a < nchk; ++a) {
            for (int c = 0; c < 3; ++c) {
                auto pp = L.pos_s, pm = L.pos_s;
                float* cp = (c == 0) ? &pp[a].x : ((c == 1) ? &pp[a].y : &pp[a].z);
                float* cm = (c == 0) ? &pm[a].x : ((c == 1) ? &pm[a].y : &pm[a].z);
                *cp += hh; *cm -= hh;
                double ep = eval_EF(pp, dummyF), em = eval_EF(pm, dummyF);
                double f_fd = -(ep - em) / (2.0 * (double)hh);
                double f_an = (c == 0) ? F0[a].x : ((c == 1) ? F0[a].y : F0[a].z);
                double err = std::fabs(f_an - f_fd);
                max_err = std::max(max_err, err);
                ss_err += err * err;
            }
        }
        printf("  FD force check (%d atoms, h=%.1e A, FP32 E): rms=%.3f meV/A max=%.3f meV/A\n",
               nchk, hh, 1000.0 * std::sqrt(ss_err / (3.0 * nchk)), 1000.0 * max_err);
    }
    CK(cudaStreamDestroy(st));
}

// ============================================================================
// Mode 2 & 3: Full V21-MD Whole-MD Benchmark, 10 ps NVE, and 5,000 K Melt Ramp
// ============================================================================
static void run_md(
    TcuGpuModel& M, const std::string& xyz_path, int rx, int ry, int rz,
    int nsteps, int nwarm, double dt, double T0, double T1, int n_seeds,
    double skin_out, double skin_l2, double skin_l1, double cpad, bool do_profile, bool use_graph)
{
    auto frames = load_extxyz(xyz_path, M.ck.cfg, 1);
    const XyzFrame& u = frames[0];
    const TcuModelConfig& cfg = M.ck.cfg;
    const int S = cfg.n_sp;
    const int N = u.N * rx * ry * rz;

    // Replicate & species-sort atoms (padded to multiple of 32 for clean warp uniformity!)
    MdCell cell{};
    for (int k = 0; k < 3; ++k) {
        cell.c[0 + k] = u.cell[0 + k] * rx;
        cell.c[3 + k] = u.cell[3 + k] * ry;
        cell.c[6 + k] = u.cell[6 + k] * rz;
    }
    double vol = inv3_cell(cell.c, cell.inv);

    std::vector<double> pos_orig(3 * (size_t)N);
    std::vector<int> sp_orig(N), Z_orig(N);
    size_t idx = 0;
    for (int ix = 0; ix < rx; ++ix)
        for (int iy = 0; iy < ry; ++iy)
            for (int iz = 0; iz < rz; ++iz) {
                double sx = ix*u.cell[0] + iy*u.cell[3] + iz*u.cell[6];
                double sy = ix*u.cell[1] + iy*u.cell[4] + iz*u.cell[7];
                double sz = ix*u.cell[2] + iy*u.cell[5] + iz*u.cell[8];
                for (int i = 0; i < u.N; ++i) {
                    pos_orig[3*idx+0] = u.pos[3*i+0] + sx;
                    pos_orig[3*idx+1] = u.pos[3*i+1] + sy;
                    pos_orig[3*idx+2] = u.pos[3*i+2] + sz;
                    sp_orig[idx] = u.sp[i]; Z_orig[idx] = u.Z[i];
                    ++idx;
                }
            }

    // Species-sorted + 32-aligned padding per species (exact LOUPT_WS warp-uniform species!)
    std::vector<int> perm, z_sort;
    for (int s = 0; s < S; ++s) {
        int cnt = 0;
        for (int i = 0; i < N; ++i) if (sp_orig[i] == s) { perm.push_back(i); z_sort.push_back(s); ++cnt; }
        int pad = (32 - (cnt & 31)) & 31;
        for (int p = 0; p < pad; ++p) { perm.push_back(-1); z_sort.push_back(4); }
    }
    const int Np = (int)perm.size();
    M.ensure_ws(Np);

    // 27-shift table
    std::vector<float4> h_sh(32, make_float4(0.f, 0.f, 0.f, 0.f));
    for (int sx = -1; sx <= 1; ++sx)
        for (int sy = -1; sy <= 1; ++sy)
            for (int sz = -1; sz <= 1; ++sz) {
                int sc = (sx+1)*9 + (sy+1)*3 + (sz+1);
                h_sh[sc] = make_float4(
                    (float)(sx*cell.c[0] + sy*cell.c[3] + sz*cell.c[6]),
                    (float)(sx*cell.c[1] + sy*cell.c[4] + sz*cell.c[7]),
                    (float)(sx*cell.c[2] + sy*cell.c[5] + sz*cell.c[8]), 0.f);
            }
    cudaStream_t st; CK(cudaStreamCreate(&st));
    M.upload_shifts(h_sh, st);

    // Cutoffs & 3-tier skins
    const bool has_long = (cfg.rc_long > 0.0);
    const double rc_max = std::max({cfg.rc1, cfg.rc2, cfg.rc_long});
    const double r_outer = rc_max + skin_out;
    const double r_l2    = cfg.rc2 + skin_l2;
    const double r_l2_core = std::min(r_l2, cfg.rc2 + cpad);
    const double r_l1    = cfg.rc1 + skin_l1;
    const double r_long_l = has_long ? (cfg.rc_long + skin_l2) : 0.0;
    const bool chk_l2 = (skin_l2 < skin_out - 1e-6);
    const bool chk_l1 = (skin_l1 < skin_l2 - 1e-6);

    // Spatial bin grid (~r_outer / 2.0)
    double h_plane[3];
    for (int k = 0; k < 3; ++k) {
        const double* a = cell.c + 3*((k+1)%3), *b = cell.c + 3*((k+2)%3);
        double cx = a[1]*b[2]-a[2]*b[1], cy = a[2]*b[0]-a[0]*b[2], cz = a[0]*b[1]-a[1]*b[0];
        h_plane[k] = vol / std::sqrt(cx*cx + cy*cy + cz*cz);
    }
    int nbin[3], rad[3];
    for (int k = 0; k < 3; ++k) {
        int nb = std::max(1, (int)std::floor(h_plane[k] / (r_outer * 0.5)));
        int r  = (int)std::ceil(r_outer / (h_plane[k] / nb));
        while (nb > 1 && 2*r + 1 > nb) { --nb; r = (int)std::ceil(r_outer / (h_plane[k] / nb)); }
        if (nb == 1) r = 1;
        nbin[k] = nb; rad[k] = r;
    }
    int nx = nbin[0], ny = nbin[1], nz = nbin[2], n_bins = nx * ny * nz;
    double bw[3] = {h_plane[0]/nx, h_plane[1]/ny, h_plane[2]/nz};
    bool is_ortho = (std::fabs(cell.c[1])+std::fabs(cell.c[2])+std::fabs(cell.c[3])+
                     std::fabs(cell.c[5])+std::fabs(cell.c[6])+std::fabs(cell.c[7])) < 1e-5;
    std::vector<char4> h_st;
    double rst2 = (r_outer + 0.05) * (r_outer + 0.05);
    for (int ox = -rad[0]; ox <= rad[0]; ++ox)
        for (int oy = -rad[1]; oy <= rad[1]; ++oy)
            for (int oz = -rad[2]; oz <= rad[2]; ++oz) {
                if (is_ortho && nx > 1 && ny > 1 && nz > 1) {
                    double dx = std::max(0, std::abs(ox)-1)*bw[0], dy = std::max(0, std::abs(oy)-1)*bw[1], dz = std::max(0, std::abs(oz)-1)*bw[2];
                    if (dx*dx + dy*dy + dz*dz >= rst2) continue;
                }
                h_st.push_back(make_char4((signed char)ox, (signed char)oy, (signed char)oz, 0));
            }
    int n_st = (int)h_st.size();

    // Capacities
    double rho = (double)N / std::max(vol, 1.0);
    auto est_stride = [&](double r, double mult, int mn) {
        int v = std::max(mn, (int)std::ceil(mult * rho * (4.0/3.0) * 3.14159265 * r*r*r) + 32);
        return (v + 15) & ~15;
    };
    int outer_stride = est_stride(r_outer, 1.85, 64);
    int t1_stride    = est_stride(r_l1,    2.10, 32);
    int t2_stride    = est_stride(r_l2,    2.10, 48);
    int tl_stride    = has_long ? est_stride(r_long_l, 2.10, 64) : 16;

    DevBuf<double2> d_pxy, d_pzv, d_vyz;
    DevBuf<double>  d_ek_ep;
    DevBuf<float4>  d_pos_s, d_ref_out, d_ref_l2, d_ref_l1, d_sh, d_bin_pos;
    DevBuf<char4>   d_stencil;
    DevBuf<int>     d_perm, d_zs, d_atom_bin, d_bin_cnt, d_bin_off, d_bin_cur, d_bin_si, d_bin_b, d_si_p;
    DevBuf<int>     d_outer_deg, d_t1_deg, d_t2_deg, d_tl_deg, d_row1, d_row2, d_rowl, d_flags, d_ovf;
    DevBuf<uint4>   d_t2_mc, d_meta2;
    DevBuf<uint32_t> d_outer_eid, d_t1_eid, d_t2_eid, d_tl_eid, d_col1, d_col2, d_coll;
    DevBuf<unsigned char> d_cub;

    d_sh.up(h_sh, st); d_stencil.up(h_st, st); d_perm.up(perm, st); d_zs.up(z_sort, st);
    d_ek_ep.alloc(2); d_flags.alloc(16); d_ovf.alloc(4);
    d_pos_s.alloc(Np); d_ref_out.alloc(Np); d_ref_l2.alloc(Np); d_ref_l1.alloc(Np); d_bin_pos.alloc(Np);
    d_atom_bin.alloc(Np); d_bin_cnt.alloc(n_bins + 1); d_bin_off.alloc(n_bins + 1); d_bin_cur.alloc(n_bins);
    d_bin_si.alloc(Np); d_bin_b.alloc(Np); d_si_p.alloc(Np);
    d_outer_deg.alloc(Np); d_t1_deg.alloc(Np + 1); d_t2_deg.alloc(Np + 1); d_tl_deg.alloc(Np + 1);
    d_row1.alloc(Np + 1); d_row2.alloc(Np + 1); d_rowl.alloc(Np + 1);
    d_t2_mc.alloc(Np); d_meta2.alloc(Np);
    d_outer_eid.alloc((size_t)Np * outer_stride);
    d_t1_eid.alloc((size_t)Np * t1_stride);
    d_t2_eid.alloc((size_t)Np * t2_stride);
    if (has_long) d_tl_eid.alloc((size_t)Np * tl_stride);
    int col1_cap = std::max(1024, (int)((double)Np * t1_stride * 0.85));
    int col2_cap = std::max(1024, (int)((double)Np * t2_stride * 0.85));
    int coll_cap = has_long ? std::max(1024, (int)((double)Np * tl_stride * 0.85)) : 16;
    d_col1.alloc(col1_cap); d_col2.alloc(col2_cap); d_coll.alloc(coll_cap);

    size_t cb1 = 0, cb2 = 0;
    cub::DeviceScan::ExclusiveSum(nullptr, cb1, d_bin_cnt.p, d_bin_off.p, n_bins + 1, st);
    cub::DeviceScan::ExclusiveSum(nullptr, cb2, d_t1_deg.p,  d_row1.p,    Np + 1,     st);
    size_t cub_bytes = std::max({cb1, cb2, (size_t)1024});
    d_cub.alloc(cub_bytes);

    int* h_flags = nullptr; CK(cudaMallocHost(&h_flags, 16 * sizeof(int)));

    MdMass ms{};
    for (int s = 0; s < 4; ++s) { ms.m[s] = 1.0; ms.inv_m[s] = 0.0; }
    for (int s = 0; s < S; ++s) { ms.m[s] = atomic_mass_of_Z(cfg.sp_z[s]); ms.inv_m[s] = 1.0 / ms.m[s]; }

    // Pure-GPU rebuild emitters (100% graph-capturable!)
    const float r_out2 = (float)(r_outer * r_outer);
    const float r1_2   = (float)(r_l1 * r_l1);
    const float r2_2   = (float)(r_l2 * r_l2);
    const float r2_c2  = (float)(r_l2_core * r_l2_core);
    const float rl_2   = (float)(r_long_l * r_long_l);

    auto emit_filter_pack = [&](bool do_l2, bool do_long, bool save_refs, bool zero_ovf0 = true) {
        if (zero_ovf0) d_ovf.zero(4, st);
        else           CK(cudaMemsetAsync(d_ovf.p + 1, 0, 3 * sizeof(int), st));
        if (Np > N) {
            d_t1_deg.zero(Np + 1, st);
            if (do_l2)   d_t2_deg.zero(Np + 1, st);
            if (do_long) d_tl_deg.zero(Np + 1, st);
        }
        k_tcu_filter_multi<<<(N + 3) / 4, 128, 0, st>>>(
            N, S, cfg.shared_c != 0, do_l2, do_long, r1_2, r2_2, r2_c2, rl_2,
            outer_stride, t1_stride, t2_stride, tl_stride,
            d_bin_si.p, d_pos_s.p, d_sh.p, d_outer_eid.p, d_outer_deg.p,
            d_t1_eid.p, d_t1_deg.p, d_t2_eid.p, d_t2_mc.p, d_t2_deg.p,
            has_long ? d_tl_eid.p : nullptr, has_long ? d_tl_deg.p : nullptr,
            save_refs ? d_ref_l2.p : nullptr, save_refs ? d_ref_l1.p : nullptr, d_ovf.p);
        size_t cb = cub_bytes;
        cub::DeviceScan::ExclusiveSum(d_cub.p, cb, d_t1_deg.p, d_row1.p, Np + 1, st);
        k_tcu_pack_csr<<<(Np + 7) / 8, 128, 0, st>>>(Np, t1_stride, col1_cap, d_si_p.p, d_row1.p, d_t1_eid.p, d_col1.p);
        if (do_l2) {
            cb = cub_bytes;
            cub::DeviceScan::ExclusiveSum(d_cub.p, cb, d_t2_deg.p, d_row2.p, Np + 1, st);
            k_tcu_pack_s2_part<<<(Np + 3) / 4, 128, 0, st>>>(
                Np, S, cfg.shared_c != 0, r2_c2, t2_stride, col2_cap,
                d_si_p.p, d_pos_s.p, d_sh.p, d_row2.p, d_t2_mc.p, d_t2_eid.p, d_meta2.p, d_col2.p);
        }
        if (do_long) {
            cb = cub_bytes;
            cub::DeviceScan::ExclusiveSum(d_cub.p, cb, d_tl_deg.p, d_rowl.p, Np + 1, st);
            k_tcu_pack_csr<<<(Np + 7) / 8, 128, 0, st>>>(Np, tl_stride, coll_cap, d_si_p.p, d_rowl.p, d_tl_eid.p, d_coll.p);
        }
    };
    auto emit_outer = [&]() {
        d_ovf.zero(4, st);
        d_bin_cnt.zero(n_bins + 1, st);
        k_tcu_wrap_and_bin<<<(Np + 255) / 256, 256, 0, st>>>(
            Np, cell, nx, ny, nz, d_perm.p, d_zs.p, d_pxy.p, d_pzv.p,
            d_ref_out.p, d_ref_l2.p, d_ref_l1.p, d_pos_s.p, d_atom_bin.p, d_bin_cnt.p);
        size_t cb = cub_bytes;
        cub::DeviceScan::ExclusiveSum(d_cub.p, cb, d_bin_cnt.p, d_bin_off.p, n_bins + 1, st);
        CK(cudaMemcpyAsync(d_bin_cur.p, d_bin_off.p, n_bins * sizeof(int), cudaMemcpyDeviceToDevice, st));
        k_tcu_scatter_bins<<<(Np + 255) / 256, 256, 0, st>>>(
            Np, d_atom_bin.p, d_pos_s.p, d_bin_cur.p, d_bin_pos.p, d_bin_si.p, d_bin_b.p, d_si_p.p);
        k_tcu_fill_outer<<<(N + 31) / 32, 128, 0, st>>>(
            N, nx, ny, nz, n_st, r_out2, outer_stride, d_stencil.p, d_sh.p,
            d_bin_off.p, d_bin_pos.p, d_bin_b.p, d_outer_eid.p, d_outer_deg.p, d_ovf.p);
        emit_filter_pack(true, has_long, false, false);
    };

    bool graph_dirty = true;
    auto check_grow = [&]() -> bool {
        int ov[4] = {}, t1 = 0, t2 = 0, tl = 0;
        CK(cudaMemcpyAsync(ov, d_ovf.p, 4 * sizeof(int), cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(&t1, d_row1.p + Np, sizeof(int), cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(&t2, d_row2.p + Np, sizeof(int), cudaMemcpyDeviceToHost, st));
        if (has_long) CK(cudaMemcpyAsync(&tl, d_rowl.p + Np, sizeof(int), cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        bool retry = false;
        if (ov[0] > outer_stride) { outer_stride = (ov[0] + 47) & ~15; d_outer_eid.alloc((size_t)Np * outer_stride); retry = true; }
        if (ov[1] > t1_stride)    { t1_stride = (ov[1] + 23) & ~15;    d_t1_eid.alloc((size_t)Np * t1_stride); retry = true; }
        if (ov[2] > t2_stride)    { t2_stride = (ov[2] + 31) & ~15;    d_t2_eid.alloc((size_t)Np * t2_stride); retry = true; }
        if (has_long && ov[3] > tl_stride) { tl_stride = (ov[3] + 31) & ~15; d_tl_eid.alloc((size_t)Np * tl_stride); retry = true; }
        if (t1 > col1_cap) { col1_cap = (int)(t1 * 1.4) + 8192; d_col1.alloc(col1_cap); retry = true; }
        if (t2 > col2_cap) { col2_cap = (int)(t2 * 1.4) + 8192; d_col2.alloc(col2_cap); retry = true; }
        if (has_long && tl > coll_cap) { coll_cap = (int)(tl * 1.4) + 8192; d_coll.alloc(coll_cap); retry = true; }
        if (retry) graph_dirty = true;
        return retry;
    };
    auto do_outer = [&]() { while (true) { emit_outer(); if (!check_grow()) break; } };
    auto do_l2    = [&]() { while (true) { emit_filter_pack(true, has_long, true); if (!check_grow()) break; } };
    auto do_l1    = [&]() { while (true) { emit_filter_pack(false, false, true); if (!check_grow()) break; } };

    auto run_force = [&]() {
        M.launch_step<false>(Np, d_pos_s.p, d_sh.p, d_row1.p, d_col1.p, d_meta2.p, d_col2.p,
                             has_long ? d_rowl.p : nullptr, has_long ? d_coll.p : nullptr, st);
    };

    const float th_out2 = (float)(std::max(0.0, 0.5*skin_out - 1e-4) * std::max(0.0, 0.5*skin_out - 1e-4));
    const float th_l2_2 = (float)(std::max(0.0, 0.5*skin_l2  - 1e-4) * std::max(0.0, 0.5*skin_l2  - 1e-4));
    const float th_l1_2 = (float)(std::max(0.0, 0.5*skin_l1  - 1e-4) * std::max(0.0, 0.5*skin_l1  - 1e-4));

    const bool is_ramp = (T1 > 0.0 && std::fabs(T1 - T0) > 1.0);

    auto host_u2f = [](uint32_t u) -> float { float f; std::memcpy(&f, &u, 4); return f; };
    for (int seed_i = 0; seed_i < n_seeds; ++seed_i) {
        // Init positions & Maxwell-Boltzmann velocities
        std::vector<double2> h_pxy(Np, make_double2(0.0, 0.0)), h_pzv(Np, make_double2(0.0, 0.0)), h_vyz(Np, make_double2(0.0, 0.0));
        std::vector<float4> h_ps(Np, make_float4(0.f, 0.f, 0.f, host_u2f(4u)));
        std::mt19937_64 rng(20261209ULL + (uint64_t)seed_i * 1009ULL);
        std::normal_distribution<double> nd(0.0, 1.0);
        double pcom[3] = {}, mtot = 0.0;
        for (int si = 0; si < Np; ++si) {
            int oi = perm[si];
            if (oi < 0) continue;
            int sp = z_sort[si];
            double m = ms.m[sp], sig = std::sqrt(kMdKb * T0 * kMdConv / m);
            double vx = sig*nd(rng), vy = sig*nd(rng), vz = sig*nd(rng);
            h_pxy[si] = make_double2(pos_orig[3*(size_t)oi+0], pos_orig[3*(size_t)oi+1]);
            h_pzv[si] = make_double2(pos_orig[3*(size_t)oi+2], vx);
            h_vyz[si] = make_double2(vy, vz);
            pcom[0] += m*vx; pcom[1] += m*vy; pcom[2] += m*vz; mtot += m;
        }
        double ek0 = 0.0;
        for (int si = 0; si < Np; ++si) {
            if (perm[si] < 0) continue;
            double vx = h_pzv[si].y - pcom[0]/mtot, vy = h_vyz[si].x - pcom[1]/mtot, vz = h_vyz[si].y - pcom[2]/mtot;
            h_pzv[si].y = vx; h_vyz[si].x = vy; h_vyz[si].y = vz;
            ek0 += 0.5 * ms.m[z_sort[si]] * (vx*vx + vy*vy + vz*vz) / kMdConv;
        }
        double vsc = (ek0 > 1e-12 && T0 > 0.0) ? std::sqrt(T0 / (2.0 * ek0 / (3.0 * N * kMdKb))) : 0.0;
        for (int si = 0; si < Np; ++si) {
            if (perm[si] < 0) continue;
            h_pzv[si].y *= vsc; h_vyz[si].x *= vsc; h_vyz[si].y *= vsc;
            h_ps[si] = make_float4((float)h_pxy[si].x, (float)h_pxy[si].y, (float)h_pzv[si].x, host_u2f((uint32_t)z_sort[si]));
        }
        d_pxy.up(h_pxy, st); d_pzv.up(h_pzv, st); d_vyz.up(h_vyz, st);
        d_pos_s.up(h_ps, st); d_ref_out.up(h_ps, st); d_ref_l2.up(h_ps, st); d_ref_l1.up(h_ps, st);

        do_outer();
        run_force();
        CK(cudaStreamSynchronize(st));

        // Optional per-kernel CUDA-Graph breakdown on seed 0
        if (do_profile && seed_i == 0) {
            auto time_g = [&](int mask) -> double {
                for (int w = 0; w < 5; ++w)
                    M.launch_step<false>(Np, d_pos_s.p, d_sh.p, d_row1.p, d_col1.p, d_meta2.p, d_col2.p,
                                         has_long ? d_rowl.p : nullptr, has_long ? d_coll.p : nullptr, st, mask);
                CK(cudaStreamSynchronize(st));
                cudaGraph_t gr; cudaGraphExec_t ge;
                CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
                M.launch_step<false>(Np, d_pos_s.p, d_sh.p, d_row1.p, d_col1.p, d_meta2.p, d_col2.p,
                                     has_long ? d_rowl.p : nullptr, has_long ? d_coll.p : nullptr, st, mask);
                CK(cudaStreamEndCapture(st, &gr));
                CK(cudaGraphInstantiate(&ge, gr, 0));
                for (int w = 0; w < 5; ++w) CK(cudaGraphLaunch(ge, st));
                CK(cudaStreamSynchronize(st));
                cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
                CK(cudaEventRecord(e0, st));
                for (int it = 0; it < 40; ++it) CK(cudaGraphLaunch(ge, st));
                CK(cudaEventRecord(e1, st)); CK(cudaStreamSynchronize(st));
                float ms_t = 0.f; CK(cudaEventElapsedTime(&ms_t, e0, e1));
                CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
                CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(gr));
                return ((double)ms_t / 40.0) * 1e6 / (double)N;
            };
            double t_lf = has_long ? time_g(1) : 0.0;
            double t_s1f = time_g(2), t_s1a = time_g(4), t_s2f = time_g(8), t_s2a = time_g(16);
            double t_s2b = time_g(32), t_s1ab = time_g(64), t_s1eb = time_g(128);
            double t_lb = has_long ? time_g(256) : 0.0;
            double t_all = time_g(0x1FF);
            printf("PROFILE (N=%d, skin=%.2f/%.2f/%.2f): total_force_skin=%.3f ns/at | "
                   "lf=%.3f s1f=%.3f s1a=%.3f s2f=%.3f s2a=%.3f s2b=%.3f s1ab=%.3f s1eb=%.3f lb=%.3f\n",
                   N, skin_out, skin_l2, skin_l1, t_all, t_lf, t_s1f, t_s1a, t_s2f, t_s2a, t_s2b, t_s1ab, t_s1eb, t_lb);
        }

        auto eval_etot = [&](double& ep, double& ek, double& T) {
            run_force();
            k_tcu_half_kick<<<(Np + 255) / 256, 256, 0, st>>>(Np, S, +0.5*dt, ms, d_perm.p, d_zs.p, M.d_F.p, d_pzv.p, d_vyz.p);
            d_ek_ep.zero(2, st);
            k_tcu_ekin_epot64<<<128, 256, 0, st>>>(Np, S, ms, d_perm.p, d_zs.p, d_pzv.p, d_vyz.p, M.d_Eatom.p, d_ek_ep.p);
            double out[2] = {};
            CK(cudaMemcpyAsync(out, d_ek_ep.p, 2 * sizeof(double), cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            ek = out[0]; ep = out[1];
            T = 2.0 * ek / (3.0 * N * kMdKb);
            k_tcu_half_kick<<<(Np + 255) / 256, 256, 0, st>>>(Np, S, -0.5*dt, ms, d_perm.p, d_zs.p, M.d_F.p, d_pzv.p, d_vyz.p);
        };

        // Start leapfrog: pull v(0) -> v(-dt/2)
        k_tcu_half_kick<<<(Np + 255) / 256, 256, 0, st>>>(Np, S, -0.5*dt, ms, d_perm.p, d_zs.p, M.d_F.p, d_pzv.p, d_vyz.p);

        if (is_ramp) {
            // Mode 3: 5,000 K Melt Ramp with Berendsen velocity rescaling every 10 steps
            int n_o = 0, n_2 = 0, n_1 = 0;
            bool ok = true; double T_cur = T0, fmax_all = 0.0;
            d_flags.zero(3, st);
            for (int step = 1; step <= nsteps; ++step) {
                k_tcu_verlet_step<<<(Np + 255) / 256, 256, 0, st>>>(
                    Np, S, dt, th_out2, th_l2_2, th_l1_2, chk_l2, chk_l1, ms, M.d_F.p,
                    d_pxy.p, d_pzv.p, d_vyz.p, d_ref_out.p, d_ref_l2.p, d_ref_l1.p, d_pos_s.p, d_flags.p);
                CK(cudaMemcpyAsync(h_flags, d_flags.p, 3 * sizeof(int), cudaMemcpyDeviceToHost, st));
                CK(cudaStreamSynchronize(st));
                if (h_flags[0]) { do_outer(); d_flags.zero(3, st); ++n_o; }
                else if (chk_l2 && h_flags[1]) { do_l2(); d_flags.zero(3, st); ++n_2; }
                else if (chk_l1 && h_flags[2]) { do_l1(); d_flags.zero(3, st); ++n_1; }
                run_force();
                if (step % 10 == 0) {
                    double frac = (double)step / (double)nsteps;
                    double T_tgt = T0 + (T1 - T0) * frac;
                    d_ek_ep.zero(2, st);
                    k_tcu_ekin_epot64<<<128, 256, 0, st>>>(Np, S, ms, d_perm.p, d_zs.p, d_pzv.p, d_vyz.p, M.d_Eatom.p, d_ek_ep.p);
                    double out[2] = {};
                    CK(cudaMemcpyAsync(out, d_ek_ep.p, 2 * sizeof(double), cudaMemcpyDeviceToHost, st));
                    CK(cudaStreamSynchronize(st));
                    T_cur = 2.0 * out[0] / (3.0 * N * kMdKb);
                    if (!std::isfinite(T_cur) || !std::isfinite(out[1]) || T_cur > 30000.0) { ok = false; break; }
                    if (T_cur > 1.0) {
                        double sc = std::sqrt(1.0 + 0.1 * (T_tgt / T_cur - 1.0));
                        k_tcu_rescale_vel<<<(Np + 255) / 256, 256, 0, st>>>(Np, d_perm.p, sc, d_pzv.p, d_vyz.p);
                    }
                }
            }
            if (ok) {
                std::vector<float4> hF(Np);
                CK(cudaMemcpy(hF.data(), M.d_F.p, Np * sizeof(float4), cudaMemcpyDeviceToHost));
                for (int si = 0; si < Np; ++si) if (perm[si] >= 0) {
                    double fm = std::sqrt((double)hF[si].x*hF[si].x + (double)hF[si].y*hF[si].y + (double)hF[si].z*hF[si].z);
                    if (!std::isfinite(fm)) ok = false;
                    fmax_all = std::max(fmax_all, fm);
                }
            }
            printf("RAMP seed=%d/%d (N=%d, %d steps, dt=%.2f, %.0f->%.0f K): %s | T_end=%.1f K F_max=%.2f eV/A (reb %d/%d/%d)\n",
                   seed_i + 1, n_seeds, N, nsteps, dt, T0, T1, ok ? "PASS" : "FAIL", T_cur, fmax_all, n_o, n_2, n_1);
            continue;
        }

        // Mode 2: True GPU-Resident Conditional Graph NVE Whole-MD!
#if CUDART_VERSION >= 12040
        cudaGraph_t md_graph = nullptr;
        cudaGraphExec_t md_exec = nullptr;
        auto destroy_g = [&]() {
            if (md_exec)  { cudaGraphExecDestroy(md_exec); md_exec = nullptr; }
            if (md_graph) { cudaGraphDestroy(md_graph);    md_graph = nullptr; }
        };
        auto add_cond = [](cudaGraph_t parent, const std::vector<cudaGraphNode_t>& deps,
                           cudaGraphConditionalHandle h, cudaGraphConditionalNodeType type, cudaGraph_t& child) {
            cudaGraphNodeParams p{}; p.type = cudaGraphNodeTypeConditional;
            p.conditional.handle = h; p.conditional.type = type; p.conditional.size = 1;
            cudaGraphNode_t nd = nullptr;
#if CUDART_VERSION >= 13000
            CK(cudaGraphAddNode(&nd, parent, deps.empty()?nullptr:deps.data(), nullptr, deps.size(), &p));
#else
            CK(cudaGraphAddNode(&nd, parent, deps.empty()?nullptr:deps.data(), deps.size(), &p));
#endif
            child = p.conditional.phGraph_out[0];
            return nd;
        };
        auto get_leaves = [](cudaGraph_t g) {
            size_t nn = 0; CK(cudaGraphGetNodes(g, nullptr, &nn));
            std::vector<cudaGraphNode_t> nodes(nn), leaves; CK(cudaGraphGetNodes(g, nodes.data(), &nn));
            for (auto nd : nodes) {
                size_t no = 0;
#if CUDART_VERSION >= 13000
                CK(cudaGraphNodeGetDependentNodes(nd, nullptr, nullptr, &no));
#else
                CK(cudaGraphNodeGetDependentNodes(nd, nullptr, &no));
#endif
                if (no == 0) leaves.push_back(nd);
            }
            return leaves;
        };
        auto build_g = [&]() {
            destroy_g();
            CK(cudaGraphCreate(&md_graph, 0));
            cudaGraphConditionalHandle h_while=0, h_reb=0, h_out=0, h_l2=0, h_l1=0;
            CK(cudaGraphConditionalHandleCreate(&h_while, md_graph, 1u, cudaGraphCondAssignDefault));
            CK(cudaGraphConditionalHandleCreate(&h_reb,   md_graph, 0u, cudaGraphCondAssignDefault));
            CK(cudaGraphConditionalHandleCreate(&h_out,   md_graph, 0u, cudaGraphCondAssignDefault));
            if (chk_l2) CK(cudaGraphConditionalHandleCreate(&h_l2, md_graph, 0u, cudaGraphCondAssignDefault));
            if (chk_l1) CK(cudaGraphConditionalHandleCreate(&h_l1, md_graph, 0u, cudaGraphCondAssignDefault));
            cudaGraph_t body = nullptr, cap = nullptr;
            add_cond(md_graph, {}, h_while, cudaGraphCondTypeWhile, body);

            CK(cudaStreamBeginCaptureToGraph(st, body, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
            k_tcu_verlet_step_cond<<<(Np + 255) / 256, 256, 0, st>>>(
                Np, S, dt, th_out2, th_l2_2, th_l1_2, chk_l2, chk_l1, ms, M.d_F.p,
                d_pxy.p, d_pzv.p, d_vyz.p, d_ref_out.p, d_ref_l2.p, d_ref_l1.p, d_pos_s.p, d_flags.p, h_reb, h_while);
            CK(cudaStreamEndCapture(st, &cap));
            auto s1_l = get_leaves(body);

            cudaGraph_t g_reb = nullptr;
            cudaGraphNode_t reb_nd = add_cond(body, s1_l, h_reb, cudaGraphCondTypeIf, g_reb);
            CK(cudaStreamBeginCaptureToGraph(st, g_reb, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
            k_tcu_reb_dispatch<<<1, 1, 0, st>>>(chk_l2, chk_l1, d_flags.p, h_out, h_l2, h_l1);
            CK(cudaStreamEndCapture(st, &cap));
            auto d_l = get_leaves(g_reb);
            {
                cudaGraph_t go = nullptr; add_cond(g_reb, d_l, h_out, cudaGraphCondTypeIf, go);
                CK(cudaStreamBeginCaptureToGraph(st, go, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
                emit_outer();
                k_tcu_check_ovf<<<1, 1, 0, st>>>(1, outer_stride, t1_stride, t2_stride, tl_stride, col1_cap, col2_cap, coll_cap,
                                                 d_ovf.p, d_row1.p+Np, d_row2.p+Np, has_long?(d_rowl.p+Np):nullptr, d_flags.p, h_while);
                CK(cudaStreamEndCapture(st, &cap));
            }
            if (chk_l2) {
                cudaGraph_t g2 = nullptr; add_cond(g_reb, d_l, h_l2, cudaGraphCondTypeIf, g2);
                CK(cudaStreamBeginCaptureToGraph(st, g2, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
                emit_filter_pack(true, has_long, true);
                k_tcu_check_ovf<<<1, 1, 0, st>>>(2, outer_stride, t1_stride, t2_stride, tl_stride, col1_cap, col2_cap, coll_cap,
                                                 d_ovf.p, d_row1.p+Np, d_row2.p+Np, has_long?(d_rowl.p+Np):nullptr, d_flags.p, h_while);
                CK(cudaStreamEndCapture(st, &cap));
            }
            if (chk_l1) {
                cudaGraph_t g1 = nullptr; add_cond(g_reb, d_l, h_l1, cudaGraphCondTypeIf, g1);
                CK(cudaStreamBeginCaptureToGraph(st, g1, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
                emit_filter_pack(false, false, true);
                k_tcu_check_ovf<<<1, 1, 0, st>>>(3, outer_stride, t1_stride, t2_stride, tl_stride, col1_cap, col2_cap, coll_cap,
                                                 d_ovf.p, d_row1.p+Np, nullptr, nullptr, d_flags.p, h_while);
                CK(cudaStreamEndCapture(st, &cap));
            }
            std::vector<cudaGraphNode_t> f_deps = {reb_nd};
            CK(cudaStreamBeginCaptureToGraph(st, body, f_deps.data(), nullptr, f_deps.size(), cudaStreamCaptureModeThreadLocal));
            run_force();
            CK(cudaStreamEndCapture(st, &cap));

            CK(cudaGraphInstantiate(&md_exec, md_graph, 0));
            CK(cudaGraphUpload(md_exec, st));
            CK(cudaStreamSynchronize(st));
            graph_dirty = false;
        };
#endif

        auto run_nve = [&](int n_run, int& c_o, int& c_2, int& c_1) {
            if (n_run <= 0) return;
#if CUDART_VERSION >= 12040
            if (use_graph) {
                for (int k = 0; k < 12; ++k) h_flags[k] = 0;
                h_flags[4] = n_run;
                CK(cudaMemcpyAsync(d_flags.p, h_flags, 12 * sizeof(int), cudaMemcpyHostToDevice, st));
                if (graph_dirty) build_g();
                while (true) {
                    CK(cudaGraphLaunch(md_exec, st));
                    CK(cudaMemcpyAsync(h_flags, d_flags.p, 12 * sizeof(int), cudaMemcpyDeviceToHost, st));
                    CK(cudaStreamSynchronize(st));
                    if (h_flags[5] != 0) {
                        int kind = h_flags[9];
                        if (kind == 1) { do_outer(); ++c_o; }
                        else if (kind == 2) { do_l2(); ++c_2; }
                        else { do_l1(); ++c_1; }
                        h_flags[0]=h_flags[1]=h_flags[2]=h_flags[5]=h_flags[10]=0;
                        CK(cudaMemcpyAsync(d_flags.p, h_flags, 12 * sizeof(int), cudaMemcpyHostToDevice, st));
                        run_force();
                        if (graph_dirty) build_g();
                    }
                    if (h_flags[3] >= n_run) break;
                }
                c_o += h_flags[6]; c_2 += h_flags[7]; c_1 += h_flags[8];
                return;
            }
#endif
            d_flags.zero(3, st);
            for (int step = 0; step < n_run; ++step) {
                k_tcu_verlet_step<<<(Np + 255) / 256, 256, 0, st>>>(
                    Np, S, dt, th_out2, th_l2_2, th_l1_2, chk_l2, chk_l1, ms, M.d_F.p,
                    d_pxy.p, d_pzv.p, d_vyz.p, d_ref_out.p, d_ref_l2.p, d_ref_l1.p, d_pos_s.p, d_flags.p);
                CK(cudaMemcpyAsync(h_flags, d_flags.p, 3 * sizeof(int), cudaMemcpyDeviceToHost, st));
                CK(cudaStreamSynchronize(st));
                if (h_flags[0]) { do_outer(); d_flags.zero(3, st); ++c_o; }
                else if (chk_l2 && h_flags[1]) { do_l2(); d_flags.zero(3, st); ++c_2; }
                else if (chk_l1 && h_flags[2]) { do_l1(); d_flags.zero(3, st); ++c_1; }
                run_force();
            }
        };

        int wo = 0, w2 = 0, w1 = 0;
        run_nve(nwarm, wo, w2, w1);
        CK(cudaStreamSynchronize(st));
        double ep0 = 0.0, ek0_s = 0.0, Ts = 0.0;
        eval_etot(ep0, ek0_s, Ts);
        double etot0 = ep0 + ek0_s;

        int no = 0, n2 = 0, n1 = 0;
        CK(cudaStreamSynchronize(st));
        auto t0 = Clock::now();
        run_nve(nsteps, no, n2, n1);
        CK(cudaStreamSynchronize(st));
        double wall_s = secs(t0);
        double whole_md_ns = wall_s * 1e9 / ((double)N * nsteps);

        double ep1 = 0.0, ek1_s = 0.0, Te = 0.0;
        eval_etot(ep1, ek1_s, Te);
        double dE_mev_pa = 1000.0 * ((ep1 + ek1_s) - etot0) / N;

        printf("TCU_MD (%d steps, N=%d, dt=%.2ffs, skin=%.2f/%.2f/%.2f gr=%d): "
               "whole_md %.3f ns/atom-step | reb out=%d l2=%d l1=%d | T %.1f->%.1fK dE %+.4f meV/at\n",
               nsteps, N, dt, skin_out, skin_l2, skin_l1, use_graph ? 1 : 0,
               whole_md_ns, no, n2, n1, Ts, Te, dE_mev_pa);
#if CUDART_VERSION >= 12040
        destroy_g();
#endif
    }
    CK(cudaFreeHost(h_flags));
    CK(cudaStreamDestroy(st));
}

int main(int argc, char** argv) {
    std::string ckpt, verify_xyz, md_xyz, dump_path;
    int rx = 10, ry = 10, rz = 10, nsteps = 500, nwarm = 50, max_frames = -1, n_seeds = 1;
    double dt = 1.0, T0 = 600.0, T1 = -1.0;
    double skin_out = 2.0, skin_l2 = 0.50, skin_l1 = 0.25, cpad = 0.06;
    bool do_fd = false, do_profile = true, use_graph = true;

    for (int a = 1; a < argc; ++a) {
        std::string s = argv[a];
        if (s == "--load" && a+1 < argc) ckpt = argv[++a];
        else if (s == "--verify" && a+1 < argc) verify_xyz = argv[++a];
        else if (s == "--md" && a+1 < argc) md_xyz = argv[++a];
        else if (s == "--dump" && a+1 < argc) dump_path = argv[++a];
        else if (s == "--max-frames" && a+1 < argc) max_frames = std::atoi(argv[++a]);
        else if (s == "--fd") do_fd = true;
        else if (s == "--rep" && a+1 < argc) std::sscanf(argv[++a], "%d,%d,%d", &rx, &ry, &rz);
        else if (s == "--steps" && a+1 < argc) nsteps = std::atoi(argv[++a]);
        else if (s == "--warm" && a+1 < argc) nwarm = std::atoi(argv[++a]);
        else if (s == "--dt" && a+1 < argc) dt = std::atof(argv[++a]);
        else if (s == "--temp" && a+1 < argc) T0 = std::atof(argv[++a]);
        else if (s == "--ramp-t1" && a+1 < argc) T1 = std::atof(argv[++a]);
        else if (s == "--seeds" && a+1 < argc) n_seeds = std::atoi(argv[++a]);
        else if (s == "--skin-out" && a+1 < argc) skin_out = std::atof(argv[++a]);
        else if (s == "--skin-l2" && a+1 < argc) skin_l2 = std::atof(argv[++a]);
        else if (s == "--skin-l1" && a+1 < argc) skin_l1 = std::atof(argv[++a]);
        else if (s == "--cpad" && a+1 < argc) cpad = std::atof(argv[++a]);
        else if (s == "--no-profile") do_profile = false;
        else if (s == "--no-graph") use_graph = false;
    }
    if (ckpt.empty()) {
        fprintf(stderr, "Usage: %s --load model.tcu [--verify xyz [--fd] [--dump out.bin]] [--md xyz --rep 10,10,10 --steps 500 --dt 1.0 --temp 600 [--ramp-t1 5000 --seeds 6]]\n", argv[0]);
        return 1;
    }

    TcuGpuModel M;
    M.init(ckpt);
    const auto& c = M.ck.cfg;
    printf("Loaded %s: S=%d L=%d cg=%d(ez=%d) sr1=%d h1=%d h2=%d m2=%d shC=%d rc1=%.2f rc2=%.2f rcl=%.2f rcp=%.2f pcal=%d cap=%d\n",
           ckpt.c_str(), c.n_sp, c.lmax, c.cg_eff, c.use_ez, c.sr_lmax1, c.h1, c.h2, c.m2, c.shared_c,
           c.rc1, c.rc2, c.rc_long, c.rc_pair, M.ck.has_pcal, c.cap_oo);

    if (!verify_xyz.empty()) run_verify(M, verify_xyz, max_frames, do_fd, dump_path);
    if (!md_xyz.empty()) run_md(M, md_xyz, rx, ry, rz, nsteps, nwarm, dt, T0, T1, n_seeds, skin_out, skin_l2, skin_l1, cpad, do_profile, use_graph);
    return 0;
}
