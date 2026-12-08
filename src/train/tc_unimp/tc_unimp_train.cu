// TC-UniMP v2 (+ TC-UniMP-Lite) Screen-1 Fast Pure-CUDA Trainer
// Zero-Spill Warp-Tile Edge Kernels + cuBLAS Stacked [2, N, D] GEMMs + SOAP Optimizer + Pair Calibration + Float64 Gradcheck
#include "tc_unimp_core.cuh"
#include "../../src/train/lrsk/lrsk_full_soap.cuh"

#include <cublas_v2.h>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <fstream>
#include <map>
#include <numeric>
#include <sstream>
#include <type_traits>

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err), __FILE__, __LINE__); \
        std::exit(1); \
    } \
} while (0)

#define CUBLAS_CHECK(call) do { \
    cublasStatus_t st_ = (call); \
    if (st_ != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "cuBLAS error %d at %s:%d\n", (int)st_, __FILE__, __LINE__); \
        std::exit(1); \
    } \
} while (0)

// =============================================================================
// Row-Major cuBLAS Wrappers (CUBLAS_DEFAULT_MATH: exact IEEE FP32 / FP64!)
// =============================================================================
template <typename T>
inline void gemm_rm(
    cublasHandle_t h, bool tA, bool tB, int M, int N, int K,
    T alpha, const T* A, int lda, const T* B, int ldb, T beta, T* C, int ldc);

template <>
inline void gemm_rm<float>(
    cublasHandle_t h, bool tA, bool tB, int M, int N, int K,
    float alpha, const float* A, int lda, const float* B, int ldb, float beta, float* C, int ldc)
{
    if (M <= 0 || N <= 0 || K <= 0) return;
    CUBLAS_CHECK(cublasSgemm(h, tB ? CUBLAS_OP_T : CUBLAS_OP_N, tA ? CUBLAS_OP_T : CUBLAS_OP_N,
                             N, M, K, &alpha, B, ldb, A, lda, &beta, C, ldc));
}

template <>
inline void gemm_rm<double>(
    cublasHandle_t h, bool tA, bool tB, int M, int N, int K,
    double alpha, const double* A, int lda, const double* B, int ldb, double beta, double* C, int ldc)
{
    if (M <= 0 || N <= 0 || K <= 0) return;
    CUBLAS_CHECK(cublasDgemm(h, tB ? CUBLAS_OP_T : CUBLAS_OP_N, tA ? CUBLAS_OP_T : CUBLAS_OP_N,
                             N, M, K, &alpha, B, ldb, A, lda, &beta, C, ldc));
}

// Stacked [2, N_rows, D] Strided-Batched GEMM (batchCount = 2, shared weight B with strideB = 0)
template <typename T>
inline void gemm_rm_dual(
    cublasHandle_t h, bool tA, bool tB, int M, int N, int K,
    T alpha, const T* A, int lda, long long strideA,
    const T* B, int ldb, T beta, T* C, int ldc, long long strideC);

template <>
inline void gemm_rm_dual<float>(
    cublasHandle_t h, bool tA, bool tB, int M, int N, int K,
    float alpha, const float* A, int lda, long long strideA,
    const float* B, int ldb, float beta, float* C, int ldc, long long strideC)
{
    if (M <= 0 || N <= 0 || K <= 0) return;
    CUBLAS_CHECK(cublasSgemmStridedBatched(
        h, tB ? CUBLAS_OP_T : CUBLAS_OP_N, tA ? CUBLAS_OP_T : CUBLAS_OP_N,
        N, M, K, &alpha, B, ldb, 0LL, A, lda, strideA, &beta, C, ldc, strideC, 2));
}

template <>
inline void gemm_rm_dual<double>(
    cublasHandle_t h, bool tA, bool tB, int M, int N, int K,
    double alpha, const double* A, int lda, long long strideA,
    const double* B, int ldb, double beta, double* C, int ldc, long long strideC)
{
    if (M <= 0 || N <= 0 || K <= 0) return;
    CUBLAS_CHECK(cublasDgemmStridedBatched(
        h, tB ? CUBLAS_OP_T : CUBLAS_OP_N, tA ? CUBLAS_OP_T : CUBLAS_OP_N,
        N, M, K, &alpha, B, ldb, 0LL, A, lda, strideA, &beta, C, ldc, strideC, 2));
}

// =============================================================================
// Periodic Table (ASE covalent radii & symbols, Z = 0..86)
// =============================================================================
static const double kCovRad[87] = {
    0.20, 0.31, 0.28, 1.28, 0.96, 0.84, 0.76, 0.71, 0.66, 0.57, 0.58, 1.66, 1.41, 1.21, 1.11, 1.07, 1.05, 1.02,
    1.06, 2.03, 1.76, 1.70, 1.60, 1.53, 1.39, 1.39, 1.32, 1.26, 1.24, 1.32, 1.22, 1.22, 1.20, 1.19, 1.20, 1.20,
    1.16, 2.20, 1.95, 1.90, 1.75, 1.64, 1.54, 1.47, 1.46, 1.42, 1.39, 1.45, 1.44, 1.42, 1.39, 1.39, 1.38, 1.39,
    1.40, 2.44, 2.15, 2.07, 2.04, 2.03, 2.01, 1.99, 1.98, 1.98, 1.96, 1.94, 1.92, 1.92, 1.89, 1.90, 1.87, 1.87,
    1.75, 1.70, 1.62, 1.51, 1.44, 1.41, 1.36, 1.36, 1.32, 1.45, 1.46, 1.48, 1.40, 1.50, 1.50
};
static const char* kSym[87] = {
    "X",  "H",  "He", "Li", "Be", "B",  "C",  "N",  "O",  "F",  "Ne", "Na", "Mg", "Al", "Si", "P",  "S",  "Cl",
    "Ar", "K",  "Ca", "Sc", "Ti", "V",  "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br",
    "Kr", "Rb", "Sr", "Y",  "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I",
    "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu",
    "Hf", "Ta", "W",  "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn"
};

static int sym_to_z(const std::string& s) {
    for (int z = 1; z < 87; ++z)
        if (s == kSym[z]) return z;
    return -1;
}

// =============================================================================
// ExtXYZ Loader & Separate Compact CSR Builder (csr1, csr2, csr_p, csr_z)
// =============================================================================
struct HostCsr {
    std::vector<int> row, col;
    std::vector<double> dx, dy, dz;
    void clear_and_init(int N) {
        row.assign(N + 1, 0);
        col.clear(); dx.clear(); dy.clear(); dz.clear();
    }
    void push(int j, double x, double y, double z) {
        col.push_back(j); dx.push_back(x); dy.push_back(y); dz.push_back(z);
    }
};

struct Frame {
    int N = 0;
    double cell[9] = {}, cell_inv[9] = {}, V = 1.0;
    int pbc[3] = {1, 1, 1};
    bool has_E = false, has_F = false, has_S = false;
    double E_ref = 0.0, S_ref[9] = {}, e0_sum = 0.0, weight = 1.0;
    std::string regime;
    std::vector<int> sp;
    std::vector<double> pos, F_ref;
    HostCsr csr1, csr2, csrp, csrz, csrl;
};

// Long-branch edge source: 0 = off, 1 = own compact list csrl, 2 = alias csr2 (rc_long == rc2), 3 = alias csrp (rc_pair == rc_long)
static int tcu_long_src(const TcuModelConfig& cfg) {
    if (!(cfg.rc_long > 0.0)) return 0;
    if (std::fabs(cfg.rc_long - cfg.rc2) <= 1e-12) return 2;
    const bool sep_pair = (std::fabs(cfg.rc_pair - cfg.rc2) > 1e-12);
    if (sep_pair && std::fabs(cfg.rc_pair - cfg.rc_long) <= 1e-12) return 3;
    return 1;
}

static bool invert3x3(const double M[9], double inv[9], double& det) {
    double c00 = M[4]*M[8] - M[5]*M[7], c01 = M[5]*M[6] - M[3]*M[8], c02 = M[3]*M[7] - M[4]*M[6];
    det = M[0]*c00 + M[1]*c01 + M[2]*c02;
    if (std::fabs(det) < 1e-12) return false;
    double id = 1.0 / det;
    inv[0] = c00*id; inv[1] = (M[2]*M[7] - M[1]*M[8])*id; inv[2] = (M[1]*M[5] - M[2]*M[4])*id;
    inv[3] = c01*id; inv[4] = (M[0]*M[8] - M[2]*M[6])*id; inv[5] = (M[2]*M[3] - M[0]*M[5])*id;
    inv[6] = c02*id; inv[7] = (M[1]*M[6] - M[0]*M[7])*id; inv[8] = (M[0]*M[4] - M[1]*M[3])*id;
    return true;
}

static std::string extract_attr(const std::string& hdr, const std::string& key) {
    const size_t kl = key.size();
    size_t p = 0;
    while ((p = hdr.find(key, p)) != std::string::npos) {
        bool ok = (p == 0 || hdr[p - 1] == ' ' || hdr[p - 1] == '\t');
        if (ok && p + kl < hdr.size() && hdr[p + kl] == '=') {
            size_t v = p + kl + 1;
            if (v < hdr.size() && hdr[v] == '"') {
                size_t q = hdr.find('"', v + 1);
                return (q == std::string::npos) ? hdr.substr(v + 1) : hdr.substr(v + 1, q - v - 1);
            }
            size_t q = v;
            while (q < hdr.size() && !std::isspace((unsigned char)hdr[q])) ++q;
            return hdr.substr(v, q - v);
        }
        p += kl;
    }
    return "";
}

static std::vector<Frame> load_extxyz(const std::string& path, std::vector<int>& sp_z_list, bool freeze_sp) {
    std::ifstream in(path);
    if (!in) { fprintf(stderr, "Cannot open %s\n", path.c_str()); std::exit(1); }
    std::vector<Frame> frames;
    std::string line;
    while (std::getline(in, line)) {
        size_t s0 = line.find_first_not_of(" \t\r\n");
        if (s0 == std::string::npos) continue;
        int N = std::stoi(line.substr(s0));
        std::string hdr;
        std::getline(in, hdr);
        Frame fr;
        fr.N = N;
        fr.regime = extract_attr(hdr, "regime");
        std::string lat = extract_attr(hdr, "Lattice");
        if (!lat.empty()) {
            std::istringstream ls(lat);
            for (int k = 0; k < 9; ++k) ls >> fr.cell[k];
        } else {
            fr.cell[0] = fr.cell[4] = fr.cell[8] = 100.0;
            fr.pbc[0] = fr.pbc[1] = fr.pbc[2] = 0;
        }
        std::string pbcs = extract_attr(hdr, "pbc");
        if (!pbcs.empty()) {
            int k = 0;
            for (char ch : pbcs) {
                if (ch == 'T' || ch == 't') { if (k < 3) fr.pbc[k++] = 1; }
                else if (ch == 'F' || ch == 'f') { if (k < 3) fr.pbc[k++] = 0; }
            }
        }
        double det = 1.0;
        invert3x3(fr.cell, fr.cell_inv, det);
        fr.V = std::fabs(det);
        std::string er = extract_attr(hdr, "REF_energy");
        if (er.empty()) er = extract_attr(hdr, "energy");
        if (!er.empty()) { fr.has_E = true; fr.E_ref = std::stod(er); }
        std::string sr = extract_attr(hdr, "REF_stress");
        if (!sr.empty()) {
            for (char& ch : sr)
                if (!(std::isdigit((unsigned char)ch) || ch == '-' || ch == '+' || ch == '.' || ch == 'e' || ch == 'E')) ch = ' ';
            std::istringstream ss(sr);
            std::vector<double> sv;
            double v;
            while (ss >> v) sv.push_back(v);
            if (sv.size() == 9) {
                for (int k = 0; k < 9; ++k) fr.S_ref[k] = sv[k];
                fr.has_S = true;
            } else if (sv.size() == 6) {
                fr.S_ref[0] = sv[0]; fr.S_ref[4] = sv[1]; fr.S_ref[8] = sv[2];
                fr.S_ref[5] = fr.S_ref[7] = sv[3];
                fr.S_ref[2] = fr.S_ref[6] = sv[4];
                fr.S_ref[1] = fr.S_ref[3] = sv[5];
                fr.has_S = true;
            }
        }
        std::string props = extract_attr(hdr, "Properties");
        int off_sp = 0, off_pos = 1, off_f = -1;
        {
            std::vector<std::string> parts;
            std::stringstream ps(props);
            std::string tok;
            while (std::getline(ps, tok, ':')) parts.push_back(tok);
            int off = 0;
            for (size_t k = 0; k + 2 < parts.size(); k += 3) {
                std::string nm = parts[k];
                int cnt = std::stoi(parts[k + 2]);
                if (nm == "species") off_sp = off;
                else if (nm == "pos") off_pos = off;
                else if (nm == "REF_forces" || (nm == "forces" && off_f < 0)) off_f = off;
                off += cnt;
            }
            fr.has_F = (off_f >= 0);
        }
        fr.sp.resize(N); fr.pos.resize(3 * N); fr.F_ref.assign(3 * N, 0.0);
        for (int i = 0; i < N; ++i) {
            std::string aln;
            std::getline(in, aln);
            std::istringstream as(aln);
            std::vector<std::string> toks;
            std::string t;
            while (as >> t) toks.push_back(t);
            int z = sym_to_z(toks[off_sp]);
            if (z < 0) z = std::stoi(toks[off_sp]);
            auto it = std::find(sp_z_list.begin(), sp_z_list.end(), z);
            int sid = -1;
            if (it == sp_z_list.end()) {
                if (freeze_sp) { fprintf(stderr, "Unknown species z=%d in %s\n", z, path.c_str()); std::exit(1); }
                sid = (int)sp_z_list.size();
                sp_z_list.push_back(z);
            } else sid = (int)(it - sp_z_list.begin());
            fr.sp[i] = sid;
            for (int c = 0; c < 3; ++c) fr.pos[3*i + c] = std::stod(toks[off_pos + c]);
            if (fr.has_F) for (int c = 0; c < 3; ++c) fr.F_ref[3*i + c] = std::stod(toks[off_f + c]);
        }
        frames.push_back(std::move(fr));
    }
    return frames;
}

// Build compact CSRs: csr1 (r_eff < rc1), csr2 (r_eff < rc2), csrp (r_eff < rc_pair if != rc2), csrz (r < zbl_rs)
static void precompute_frame_csr(Frame& fr, const TcuModelConfig& cfg) {
    const double rc_build = cfg.max_rc();
    const double rc_b2    = rc_build * rc_build;
    const bool sep_pair   = (std::fabs(cfg.rc_pair - cfg.rc2) > 1e-12);
    const int S           = cfg.n_sp;
    const bool own_long   = (tcu_long_src(cfg) == 1);

    fr.csr1.clear_and_init(fr.N);
    fr.csr2.clear_and_init(fr.N);
    fr.csrp.clear_and_init(fr.N);
    fr.csrz.clear_and_init(fr.N);
    fr.csrl.clear_and_init(fr.N);

    int nx = 0, ny = 0, nz = 0;
    bool per = fr.pbc[0] || fr.pbc[1] || fr.pbc[2];
    if (per) {
        for (int r = 0; r < 3; ++r) {
            if (!fr.pbc[r]) continue;
            double hn = std::sqrt(fr.cell_inv[r]*fr.cell_inv[r] + fr.cell_inv[3+r]*fr.cell_inv[3+r] + fr.cell_inv[6+r]*fr.cell_inv[6+r]);
            int nreq = (int)std::ceil(rc_build * hn) + 1;
            if (r == 0) nx = nreq; else if (r == 1) ny = nreq; else nz = nreq;
        }
    }
    std::vector<double> fx(fr.N, 0.0), fy(fr.N, 0.0), fz(fr.N, 0.0);
    if (per) {
        for (int i = 0; i < fr.N; ++i) {
            double x = fr.pos[3*i+0], y = fr.pos[3*i+1], z = fr.pos[3*i+2];
            fx[i] = x*fr.cell_inv[0] + y*fr.cell_inv[3] + z*fr.cell_inv[6];
            fy[i] = x*fr.cell_inv[1] + y*fr.cell_inv[4] + z*fr.cell_inv[7];
            fz[i] = x*fr.cell_inv[2] + y*fr.cell_inv[5] + z*fr.cell_inv[8];
        }
    }
    auto maybe_add = [&](int spi, int j, double dx, double dy, double dz) {
        double r2 = dx*dx + dy*dy + dz*dz;
        if (r2 >= rc_b2 || r2 <= 1e-12) return;
        double r = std::sqrt(r2);
        int spj = fr.sp[j];
        double r_eff, dre;
        cap_r_primal<double>(r, cfg.cap_R[spi * S + spj], cfg.cap_w, r_eff, dre);
        if (r_eff < cfg.rc1) fr.csr1.push(j, dx, dy, dz);
        if (r_eff < cfg.rc2) fr.csr2.push(j, dx, dy, dz);
        if (sep_pair && r_eff < cfg.rc_pair) fr.csrp.push(j, dx, dy, dz);
        if (own_long && r_eff < cfg.rc_long) fr.csrl.push(j, dx, dy, dz);
        if (cfg.zbl_on) {
            double rs = cfg.zbl_rs[spi * S + spj];
            if (rs > 0.0 && r < rs) fr.csrz.push(j, dx, dy, dz);
        }
    };

    for (int i = 0; i < fr.N; ++i) {
        int spi = fr.sp[i];
        for (int j = 0; j < fr.N; ++j) {
            if (!per) {
                if (i == j) continue;
                maybe_add(spi, j, fr.pos[3*j+0] - fr.pos[3*i+0], fr.pos[3*j+1] - fr.pos[3*i+1], fr.pos[3*j+2] - fr.pos[3*i+2]);
                continue;
            }
            double dfx0 = fx[j] - fx[i], dfy0 = fy[j] - fy[i], dfz0 = fz[j] - fz[i];
            if (fr.pbc[0]) dfx0 -= std::round(dfx0);
            if (fr.pbc[1]) dfy0 -= std::round(dfy0);
            if (fr.pbc[2]) dfz0 -= std::round(dfz0);
            for (int ix = -nx; ix <= nx; ++ix)
                for (int iy = -ny; iy <= ny; ++iy)
                    for (int iz = -nz; iz <= nz; ++iz) {
                        if (i == j && ix == 0 && iy == 0 && iz == 0) continue;
                        double dfx = dfx0 + ix, dfy = dfy0 + iy, dfz = dfz0 + iz;
                        double dx = dfx*fr.cell[0] + dfy*fr.cell[3] + dfz*fr.cell[6];
                        double dy = dfx*fr.cell[1] + dfy*fr.cell[4] + dfz*fr.cell[7];
                        double dz = dfx*fr.cell[2] + dfy*fr.cell[5] + dfz*fr.cell[8];
                        maybe_add(spi, j, dx, dy, dz);
                    }
        }
        fr.csr1.row[i + 1] = (int)fr.csr1.col.size();
        fr.csr2.row[i + 1] = (int)fr.csr2.col.size();
        fr.csrp.row[i + 1] = (int)fr.csrp.col.size();
        fr.csrz.row[i + 1] = (int)fr.csrz.col.size();
        fr.csrl.row[i + 1] = (int)fr.csrl.col.size();
    }
}

// =============================================================================
// Exact Gaunt (1,2,3) and (2,3,3) Table Computation (16x32 Sphere Quadrature)
// =============================================================================
static int g_host_has_pcal = 0;

static void init_gaunt_tables() {
    const int nzq = 16, nph = 32, nq = nzq * nph;
    const double kPi = 3.14159265358979323846;
    std::vector<double> Yh((size_t)nq * 16), wq(nq);
    for (int a = 0; a < nzq; ++a) {
        double x = std::cos(kPi * (a + 0.75) / (nzq + 0.5)), dp = 1.0;
        for (int it = 0; it < 100; ++it) {
            double p0 = 1.0, p1 = x;
            for (int n = 2; n <= nzq; ++n) {
                double p2 = ((2*n - 1)*x*p1 - (n - 1)*p0) / n;
                p0 = p1; p1 = p2;
            }
            dp = nzq * (x*p1 - p0) / (x*x - 1.0);
            double dx = p1 / dp;
            x -= dx;
            if (std::fabs(dx) < 1e-15) {
                p0 = 1.0; p1 = x;
                for (int n = 2; n <= nzq; ++n) {
                    double p2 = ((2*n - 1)*x*p1 - (n - 1)*p0) / n;
                    p0 = p1; p1 = p2;
                }
                dp = nzq * (x*p1 - p0) / (x*x - 1.0);
                break;
            }
        }
        double w = 2.0 / ((1.0 - x*x) * dp * dp);
        double sr = std::sqrt(std::max(0.0, 1.0 - x*x));
        for (int b = 0; b < nph; ++b) {
            double ph = 2.0 * kPi * (b + 0.5) / nph;
            int q = a * nph + b;
            wq[q] = w / (2.0 * nph);
            eval_sh_full_host(sr * std::cos(ph), sr * std::sin(ph), x, Yh.data() + (size_t)q * 16);
        }
    }
    double orth = 0.0;
    for (int a = 0; a < 16; ++a)
        for (int b = 0; b < 16; ++b) {
            double acc = 0.0;
            for (int q = 0; q < nq; ++q) acc += wq[q] * Yh[(size_t)q*16 + a] * Yh[(size_t)q*16 + b];
            orth = std::max(orth, std::fabs(acc - (a == b ? 1.0 : 0.0)));
        }
    if (orth > 1e-11) { fprintf(stderr, "Gaunt quadrature orthonormality failed: %.3e\n", orth); std::exit(1); }

    int h_ng123 = 0, h_g123_idx[TCU_MAX_G123] = {};
    double h_g123_val[TCU_MAX_G123] = {};
    for (int m1 = 0; m1 < 3; ++m1)
        for (int m2 = 0; m2 < 5; ++m2)
            for (int m3 = 0; m3 < 7; ++m3) {
                double acc = 0.0;
                for (int q = 0; q < nq; ++q) {
                    const double* y = Yh.data() + (size_t)q * 16;
                    acc += wq[q] * y[1 + m1] * y[4 + m2] * y[9 + m3];
                }
                if (std::fabs(acc) > 1e-12) {
                    if (h_ng123 >= TCU_MAX_G123) { fprintf(stderr, "G123 overflow\n"); std::exit(1); }
                    h_g123_idx[h_ng123] = m1 | (m2 << 8) | (m3 << 16);
                    h_g123_val[h_ng123] = acc;
                    ++h_ng123;
                }
            }

    int h_ng233 = 0, h_g233_idx[TCU_MAX_G233] = {};
    double h_g233_val[TCU_MAX_G233] = {};
    for (int m1 = 0; m1 < 5; ++m1)
        for (int m2 = 0; m2 < 7; ++m2)
            for (int m3 = 0; m3 < 7; ++m3) {
                double acc = 0.0;
                for (int q = 0; q < nq; ++q) {
                    const double* y = Yh.data() + (size_t)q * 16;
                    acc += wq[q] * y[4 + m1] * y[9 + m2] * y[9 + m3];
                }
                if (std::fabs(acc) > 1e-12) {
                    if (h_ng233 >= TCU_MAX_G233) { fprintf(stderr, "G233 overflow\n"); std::exit(1); }
                    h_g233_idx[h_ng233] = m1 | (m2 << 8) | (m3 << 16);
                    h_g233_val[h_ng233] = acc;
                    ++h_ng233;
                }
            }

    CUDA_CHECK(cudaMemcpyToSymbol(c_tcu_ng123, &h_ng123, sizeof(int)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_tcu_g123_idx, h_g123_idx, sizeof(h_g123_idx)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_tcu_g123_val, h_g123_val, sizeof(h_g123_val)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_tcu_ng233, &h_ng233, sizeof(int)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_tcu_g233_idx, h_g233_idx, sizeof(h_g233_idx)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_tcu_g233_val, h_g233_val, sizeof(h_g233_val)));
}

static void upload_pcal(int has_pcal, int pcal_deg, const double pcal[TCU_MAX_SYM_PAIRS][TCU_MAX_PDEG]) {
    g_host_has_pcal = has_pcal;
    CUDA_CHECK(cudaMemcpyToSymbol(c_tcu_has_pcal, &has_pcal, sizeof(int)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_tcu_pcal_deg, &pcal_deg, sizeof(int)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_tcu_pcal, pcal, sizeof(double) * TCU_MAX_SYM_PAIRS * TCU_MAX_PDEG));
}

// =============================================================================
// Parameter Initialization & Checkpoint Save/Load (TCUMP2V2 100% compatible)
// =============================================================================
static void init_params(const TcuModelConfig& cfg, std::vector<double>& p, uint64_t seed) {
    p.assign(cfg.off.total, 0.0);
    auto next_u64 = [&]() -> uint64_t {
        seed += 0x9e3779b97f4a7c15ULL;
        uint64_t z = seed;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    };
    auto randn = [&]() -> double {
        double u1 = ((next_u64() >> 11) + 0.5) * (1.0 / 9007199254740992.0);
        double u2 = ((next_u64() >> 11) + 0.5) * (1.0 / 9007199254740992.0);
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2);
    };

    for (int pr = 0; pr < cfg.n_p1_pairs; ++pr) {
        for (int r = 0; r < cfg.r1_tot; ++r) {
            int rl = (r < 4) ? r : ((r < 8) ? (r - 4) : ((r < 11) ? (r - 8) : (r - 11)));
            for (int b = 0; b < TCU_NB; ++b)
                p[cfg.off.Wrad1 + (pr * cfg.r1_tot + r) * TCU_NB + b] = (b == rl ? 0.8 : 0.0) + 0.04 * randn();
        }
    }
    if (cfg.use_ez) {
        const double kPi = 3.14159265358979323846;
        for (int s = 0; s < cfg.n_sp; ++s) {
            for (int c = 0; c < cfg.cg_eff; ++c) {
                double ang = (2.0 * kPi * s) / cfg.n_sp;
                double base = (c == 0) ? std::cos(ang) : ((c == 1) ? std::sin(ang) : std::cos(2.0 * ang + c));
                p[cfg.off.ez + s * cfg.cg_eff + c] = 0.7 * base + 0.1 * randn();
            }
        }
    }
    auto fill_glorot = [&](int off, int rows, int cols, double gain) {
        double sd = gain / std::sqrt((double)std::max(1, rows));
        for (int k = 0; k < rows * cols; ++k) p[off + k] = sd * randn();
    };
    for (int s = 0; s < cfg.n_sp; ++s) {
        int nv = TCU_R1_1 * cfg.cg_eff, nq = TCU_R1_2 * cfg.cg_eff, no = TCU_R1_3 * cfg.cg_eff;
        fill_glorot(cfg.off.Pv1 + s * nv * TCU_KV1, nv, TCU_KV1, 0.7);
        fill_glorot(cfg.off.Pq1 + s * nq * TCU_KQ1, nq, TCU_KQ1, 0.7);
        if (cfg.lmax == 3) fill_glorot(cfg.off.Po1 + s * no * TCU_KO1, no, TCU_KO1, 0.7);
        fill_glorot(cfg.off.W1_1 + s * cfg.s1_in * cfg.h1, cfg.s1_in, cfg.h1, 1.0);
        for (int h = 0; h < cfg.h1; ++h) p[cfg.off.b1_1 + s * cfg.h1 + h] = 0.03 * randn();
        fill_glorot(cfg.off.W1_2 + s * cfg.h1 * cfg.s1_out, cfg.h1, cfg.s1_out, 0.7);
        for (int j = 0; j < cfg.s1_out; ++j) p[cfg.off.b1_2 + s * cfg.s1_out + j] = 0.03 * randn();
        if (!(cfg.packet == TCU_PKT_MULTIPOLE && cfg.n2 == 16)) {
            int nq_s = (cfg.packet == TCU_PKT_HEA_VEC) ? 1 : 2;
            for (int c = 0; c < nq_s; ++c)
                if (c == s) p[cfg.off.b1_2 + s * cfg.s1_out + 1 + c] += 0.5;
        }
    }
    for (int pr = 0; pr < cfg.n_p2_pairs; ++pr) {
        for (int r = 0; r < cfg.r2_tot; ++r) {
            int rl = (r < cfg.r2_0) ? r : ((r < cfg.r2_0 + cfg.r2_1) ? (r - cfg.r2_0) : (r - cfg.r2_0 - cfg.r2_1));
            for (int b = 0; b < TCU_NB; ++b)
                p[cfg.off.Wrad2 + (pr * cfg.r2_tot + r) * TCU_NB + b] = (b == rl ? 0.6 : 0.0) + 0.04 * randn();
        }
    }
    for (int pr = 0; pr < cfg.n_sym_pairs; ++pr)
        for (int b = 0; b < cfg.pair_p; ++b)
            p[cfg.off.pair_p + pr * cfg.pair_p + b] = (0.04 / (1.0 + b)) * randn();
    for (int csp = 0; csp < cfg.n_c_sp; ++csp) {
        if (cfg.dy0 > 0) fill_glorot(cfg.off.C0 + csp * cfg.n_cg_sc * cfg.dy0, cfg.n_cg_sc, cfg.dy0, 0.8);
        if (cfg.dy1 > 0) fill_glorot(cfg.off.C1 + csp * cfg.n_cg_vc * cfg.dy1, cfg.n_cg_vc, cfg.dy1, 0.8);
        if (cfg.dy2 > 0) fill_glorot(cfg.off.C2 + csp * cfg.n_cg_qd * cfg.dy2, cfg.n_cg_qd, cfg.dy2, 0.8);
    }
    for (int s = 0; s < cfg.n_sp; ++s) {
        fill_glorot(cfg.off.W2_1 + s * cfg.s2_mlp_in * cfg.h2, cfg.s2_mlp_in, cfg.h2, 1.0);
        for (int h = 0; h < cfg.h2; ++h) p[cfg.off.b2_1 + s * cfg.h2 + h] = 0.03 * randn();
        fill_glorot(cfg.off.W2_2 + s * cfg.h2, cfg.h2, 1, 0.5);
        p[cfg.off.b2_2 + s] = 0.01 * randn();
        if (cfg.l2_skip)
            fill_glorot(cfg.off.u2lin + s * cfg.s2_in, cfg.s2_in, 1, 0.05);
    }
    // Two-scale long branch radial weights (appended LAST -> rc_long=0 init stream byte-identical to v2)
    if (cfg.r_long > 0) {
        for (int pr = 0; pr < cfg.n_sym_pairs; ++pr)
            for (int r = 0; r < TCU_R_LONG; ++r)
                for (int b = 0; b < TCU_NB; ++b)
                    p[cfg.off.Wrad_long + (pr * TCU_R_LONG + r) * TCU_NB + b] = (b == r ? 0.6 : 0.0) + 0.04 * randn();
    }
}

// Legacy TCUMP2V2 on-disk config layout (field-for-field copy of the pre-v3 TcuModelConfig, S1_IN_MAX=81, S2_IN_MAX=44)
struct TcuParamOffV2Disk {
    int Wrad1, ez, Pv1, Pq1, Po1, W1_1, b1_1, W1_2, b1_2, Wrad2, pair_p, C0, C1, C2, W2_1, b2_1, W2_2, b2_2, u2lin, total;
};
struct TcuModelConfigV2Disk {
    int    n_sp;
    int    sp_z[TCU_MAX_SP];
    double rc1, rc2, rc_pair, warp1, warp2;
    int    lmax, cg, cg_eff, use_ez, sr_lmax1, lmax1_z, h1, h2, packet, n2, m2, sp1, sp2, shared_c, std_feat, h1_skip, l2_skip, pair_p, zbl_on;
    double zbl_rc, z_c;
    double zbl_rs[TCU_MAX_DIR_PAIRS];
    int    cap_oo;
    double cap_R[TCU_MAX_DIR_PAIRS];
    double cap_w, b_max;
    double e0[TCU_MAX_SP];
    double scale;
    double mu1[TCU_S1_IN_MAX_V2], istd1[TCU_S1_IN_MAX_V2], mu2[TCU_S2_IN_MAX_V2], istd2[TCU_S2_IN_MAX_V2];
    int    n_sym_pairs, n_p1_pairs, n_p2_pairs, r1_tot, m1, s1_in, s1_out;
    int    r2_0, r2_1, r2_2, r2_tot;
    int    n_sc_snd, n_vc_snd, n_qd_snd;
    int    dy0, dy1, dy2;
    int    n_cg_sc, n_cg_vc, n_cg_qd;
    int    s2_in, s2_mlp_in, n_c_sp;
    TcuParamOffV2Disk off;
};
static_assert(sizeof(TcuModelConfigV2Disk) == 2656, "TCUMP2V2 legacy config layout must stay 2656 bytes (verified vs pre-v3 binary)");
static_assert(sizeof(TcuParamOffV2Disk) == 20 * sizeof(int), "TCUMP2V2 legacy offset block");

#define TCU_V2_SCALARS(X) \
    X(n_sp) X(rc1) X(rc2) X(rc_pair) X(warp1) X(warp2) X(lmax) X(cg) X(cg_eff) X(use_ez) X(sr_lmax1) X(lmax1_z) \
    X(h1) X(h2) X(packet) X(n2) X(m2) X(sp1) X(sp2) X(shared_c) X(std_feat) X(h1_skip) X(l2_skip) X(pair_p) X(zbl_on) \
    X(zbl_rc) X(z_c) X(cap_oo) X(cap_w) X(b_max) X(scale) \
    X(n_sym_pairs) X(n_p1_pairs) X(n_p2_pairs) X(r1_tot) X(m1) X(s1_in) X(s1_out) X(r2_0) X(r2_1) X(r2_2) X(r2_tot) \
    X(n_sc_snd) X(n_vc_snd) X(n_qd_snd) X(dy0) X(dy1) X(dy2) X(n_cg_sc) X(n_cg_vc) X(n_cg_qd) X(s2_in) X(s2_mlp_in) X(n_c_sp)
#define TCU_V2_OFFS(X) \
    X(Wrad1) X(ez) X(Pv1) X(Pq1) X(Po1) X(W1_1) X(b1_1) X(W1_2) X(b1_2) X(Wrad2) X(pair_p) X(C0) X(C1) X(C2) \
    X(W2_1) X(b2_1) X(W2_2) X(b2_2) X(u2lin) X(total)

static void cfg_from_v2disk(const TcuModelConfigV2Disk& d, TcuModelConfig& c) {
    c = TcuModelConfig();
#define X(f) c.f = d.f;
    TCU_V2_SCALARS(X)
#undef X
#define X(f) c.off.f = d.off.f;
    TCU_V2_OFFS(X)
#undef X
    for (int s = 0; s < TCU_MAX_SP; ++s) { c.sp_z[s] = d.sp_z[s]; c.e0[s] = d.e0[s]; }
    for (int k = 0; k < TCU_MAX_DIR_PAIRS; ++k) { c.zbl_rs[k] = d.zbl_rs[k]; c.cap_R[k] = d.cap_R[k]; }
    for (int k = 0; k < TCU_S1_IN_MAX_V2; ++k) { c.mu1[k] = d.mu1[k]; c.istd1[k] = d.istd1[k]; }
    for (int k = 0; k < TCU_S2_IN_MAX_V2; ++k) { c.mu2[k] = d.mu2[k]; c.istd2[k] = d.istd2[k]; }
    c.rc_long = 0.0; c.r_long = 0; c.n_long = 0; c.n_rs_ovr = 0;
    c.off.Wrad_long = d.off.total; // empty block
}

static bool cfg_to_v2disk(const TcuModelConfig& c, TcuModelConfigV2Disk& d) {
    if (c.r_long != 0 || c.s1_in > TCU_S1_IN_MAX_V2 || c.s2_in > TCU_S2_IN_MAX_V2) return false;
    std::memset(&d, 0, sizeof(d));
#define X(f) d.f = c.f;
    TCU_V2_SCALARS(X)
#undef X
#define X(f) d.off.f = c.off.f;
    TCU_V2_OFFS(X)
#undef X
    for (int s = 0; s < TCU_MAX_SP; ++s) { d.sp_z[s] = c.sp_z[s]; d.e0[s] = c.e0[s]; }
    for (int k = 0; k < TCU_MAX_DIR_PAIRS; ++k) { d.zbl_rs[k] = c.zbl_rs[k]; d.cap_R[k] = c.cap_R[k]; }
    for (int k = 0; k < TCU_S1_IN_MAX_V2; ++k) { d.mu1[k] = c.mu1[k]; d.istd1[k] = c.istd1[k]; }
    for (int k = 0; k < TCU_S2_IN_MAX_V2; ++k) { d.mu2[k] = c.mu2[k]; d.istd2[k] = c.istd2[k]; }
    return true;
}

// Checkpoints: rc_long == 0 -> byte-identical legacy TCUMP2V2 layout; rc_long > 0 -> TCUMP2V3 (full v3 config)
static bool save_ckpt(
    const std::string& path, const TcuModelConfig& cfg, const std::vector<double>& p,
    int has_pcal, int pcal_deg, const double pcal[TCU_MAX_SYM_PAIRS][TCU_MAX_PDEG])
{
    FILE* fp = std::fopen(path.c_str(), "wb");
    if (!fp) return false;
    TcuModelConfigV2Disk d2;
    if (cfg_to_v2disk(cfg, d2)) {
        const char magic[8] = {'T','C','U','M','P','2','V','2'};
        std::fwrite(magic, 1, 8, fp);
        std::fwrite(&d2, sizeof(TcuModelConfigV2Disk), 1, fp);
    } else {
        const char magic[8] = {'T','C','U','M','P','2','V','3'};
        std::fwrite(magic, 1, 8, fp);
        int csz = (int)sizeof(TcuModelConfig);
        std::fwrite(&csz, sizeof(int), 1, fp);
        std::fwrite(&cfg, sizeof(TcuModelConfig), 1, fp);
    }
    std::fwrite(&has_pcal, sizeof(int), 1, fp);
    std::fwrite(&pcal_deg, sizeof(int), 1, fp);
    std::fwrite(pcal, sizeof(double), TCU_MAX_SYM_PAIRS * TCU_MAX_PDEG, fp);
    int np = (int)p.size();
    std::fwrite(&np, sizeof(int), 1, fp);
    std::fwrite(p.data(), sizeof(double), np, fp);
    std::fclose(fp);
    return true;
}

static bool load_ckpt(
    const std::string& path, TcuModelConfig& cfg, std::vector<double>& p,
    int& has_pcal, int& pcal_deg, double pcal[TCU_MAX_SYM_PAIRS][TCU_MAX_PDEG])
{
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) return false;
    char magic[8] = {};
    if (std::fread(magic, 1, 8, fp) != 8) { std::fclose(fp); return false; }
    if (std::memcmp(magic, "TCUMP2V2", 8) == 0) {
        TcuModelConfigV2Disk d2;
        if (std::fread(&d2, sizeof(TcuModelConfigV2Disk), 1, fp) != 1) { std::fclose(fp); return false; }
        cfg_from_v2disk(d2, cfg);
    } else if (std::memcmp(magic, "TCUMP2V3", 8) == 0) {
        int csz = 0;
        if (std::fread(&csz, sizeof(int), 1, fp) != 1 || csz != (int)sizeof(TcuModelConfig)) {
            fprintf(stderr, "TCUMP2V3 config size mismatch (%d vs %d)\n", csz, (int)sizeof(TcuModelConfig));
            std::fclose(fp); return false;
        }
        if (std::fread(&cfg, sizeof(TcuModelConfig), 1, fp) != 1) { std::fclose(fp); return false; }
    } else { std::fclose(fp); return false; }
    if (std::fread(&has_pcal, sizeof(int), 1, fp) != 1) { std::fclose(fp); return false; }
    if (std::fread(&pcal_deg, sizeof(int), 1, fp) != 1) { std::fclose(fp); return false; }
    if (std::fread(pcal, sizeof(double), TCU_MAX_SYM_PAIRS * TCU_MAX_PDEG, fp) != TCU_MAX_SYM_PAIRS * TCU_MAX_PDEG) { std::fclose(fp); return false; }
    int np = 0;
    if (std::fread(&np, sizeof(int), 1, fp) != 1) { std::fclose(fp); return false; }
    p.resize(np);
    if (std::fread(p.data(), sizeof(double), np, fp) != (size_t)np) { std::fclose(fp); return false; }
    std::fclose(fp);
    return true;
}

// =============================================================================
// Species-Grouped GPU-Resident Dataset & Fused Gather + Precompute Kernels
// =============================================================================
constexpr int TCU_MAX_BS  = 64;
constexpr int TCU_MAX_SEG = TCU_MAX_SP * TCU_MAX_BS;

struct EdgeSegDesc {
    int E = 0;
    int e0[TCU_MAX_SEG + 1];
    int de[TCU_MAX_SEG];
};

struct BatchDesc {
    int B = 0, n_sp = 0, N = 0;
    int fid[TCU_MAX_BS];
    int f_na[TCU_MAX_BS];
    int f_da[TCU_MAX_BS];
    int sp_off[TCU_MAX_SP + 1];
    int sp_cnt[TCU_MAX_SP];
    int f_sp_batch_a0[TCU_MAX_BS][TCU_MAX_SP];
    int f_sp_loc_a0[TCU_MAX_BS][TCU_MAX_SP];
    int f_sp_cnt[TCU_MAX_BS][TCU_MAX_SP];
    int seg_a0[TCU_MAX_SEG + 1];
    EdgeSegDesc e1, e2, ep, ez, el;
    double tot_wt = 1.0;
};

template <typename Real>
struct GpuEdgeList {
    int Ne = 0;
    std::vector<int> fe0, fne;
    std::vector<std::array<int, TCU_MAX_SP>> f_sp_e0, f_sp_en; // global dataset edge start & count per (f, sp)
    int *d_row = nullptr, *d_ei = nullptr, *d_col = nullptr;
    Real *d_dx = nullptr, *d_dy = nullptr, *d_dz = nullptr;

    void free_all() {
        cudaFree(d_row); cudaFree(d_ei); cudaFree(d_col);
        cudaFree(d_dx); cudaFree(d_dy); cudaFree(d_dz);
        d_row = d_ei = d_col = nullptr;
        d_dx = d_dy = d_dz = nullptr;
        Ne = 0;
    }
    ~GpuEdgeList() { free_all(); }
};

template <typename Real>
struct GpuDataset {
    int nf = 0, Na = 0, n_sp = 0;
    bool sep_pair = false;
    int long_src = 0; // see tcu_long_src()
    std::vector<int> fa0, fna, orig_loc;
    std::vector<double> fwt;
    std::vector<std::array<int, TCU_MAX_SP>> f_sp_cnt, f_sp_loc_a0;

    int *d_sp = nullptr;
    Real *d_Fref = nullptr, *d_Eref = nullptr, *d_Sref = nullptr, *d_V = nullptr, *d_wt = nullptr;
    int *d_hasE = nullptr, *d_hasF = nullptr, *d_hasS = nullptr;
    GpuEdgeList<Real> e1, e2, ep, ez, el;

    void free_all() {
        e1.free_all(); e2.free_all(); ep.free_all(); ez.free_all(); el.free_all();
        cudaFree(d_sp); cudaFree(d_Fref); cudaFree(d_Eref); cudaFree(d_Sref);
        cudaFree(d_V); cudaFree(d_wt); cudaFree(d_hasE); cudaFree(d_hasF); cudaFree(d_hasS);
        d_sp = d_hasE = d_hasF = d_hasS = nullptr;
        d_Fref = d_Eref = d_Sref = d_V = d_wt = nullptr;
        nf = Na = 0;
    }
    ~GpuDataset() { free_all(); }

    void upload(const std::vector<Frame>& frames, const TcuModelConfig& cfg) {
        free_all();
        nf = (int)frames.size();
        n_sp = cfg.n_sp;
        sep_pair = (std::fabs(cfg.rc_pair - cfg.rc2) > 1e-12);
        long_src = tcu_long_src(cfg);
        fa0.assign(nf + 1, 0); fna.resize(nf); fwt.resize(nf);
        f_sp_cnt.resize(nf); f_sp_loc_a0.resize(nf);

        std::vector<std::vector<int>> old2new(nf), new2old(nf);
        for (int f = 0; f < nf; ++f) {
            const Frame& fr = frames[f];
            fna[f] = fr.N;
            fwt[f] = fr.weight;
            fa0[f + 1] = fa0[f] + fr.N;
            f_sp_cnt[f].fill(0);
            for (int i = 0; i < fr.N; ++i) f_sp_cnt[f][fr.sp[i]]++;
            int cur[TCU_MAX_SP];
            int acc = 0;
            for (int s = 0; s < n_sp; ++s) { f_sp_loc_a0[f][s] = acc; cur[s] = acc; acc += f_sp_cnt[f][s]; }
            for (int s = n_sp; s < TCU_MAX_SP; ++s) f_sp_loc_a0[f][s] = acc;
            old2new[f].resize(fr.N);
            new2old[f].resize(fr.N);
            for (int i = 0; i < fr.N; ++i) {
                int ni = cur[fr.sp[i]]++;
                old2new[f][i] = ni;
                new2old[f][ni] = i;
            }
        }
        Na = fa0[nf];
        orig_loc.resize(Na);
        std::vector<int> sp(Na), hE(nf), hF(nf), hS(nf);
        std::vector<Real> Fref(3 * (size_t)Na), Eref(nf), Sref(9 * (size_t)nf), V(nf), wt(nf);

        for (int f = 0; f < nf; ++f) {
            const Frame& fr = frames[f];
            hE[f] = fr.has_E ? 1 : 0; hF[f] = fr.has_F ? 1 : 0; hS[f] = fr.has_S ? 1 : 0;
            Eref[f] = (Real)(fr.E_ref - fr.e0_sum);
            V[f] = (Real)fr.V; wt[f] = (Real)fr.weight;
            for (int k = 0; k < 9; ++k) Sref[9 * f + k] = (Real)fr.S_ref[k];
            for (int ni = 0; ni < fr.N; ++ni) {
                int oi = new2old[f][ni];
                orig_loc[fa0[f] + ni] = oi;
                sp[fa0[f] + ni] = fr.sp[oi];
                for (int c = 0; c < 3; ++c) Fref[3 * (size_t)(fa0[f] + ni) + c] = (Real)fr.F_ref[3 * oi + c];
            }
        }

        auto up_i = [](int*& ptr, const std::vector<int>& v) {
            if (v.empty()) return;
            CUDA_CHECK(cudaMalloc(&ptr, v.size() * sizeof(int)));
            CUDA_CHECK(cudaMemcpy(ptr, v.data(), v.size() * sizeof(int), cudaMemcpyHostToDevice));
        };
        auto up_r = [](Real*& ptr, const std::vector<Real>& v) {
            if (v.empty()) return;
            CUDA_CHECK(cudaMalloc(&ptr, v.size() * sizeof(Real)));
            CUDA_CHECK(cudaMemcpy(ptr, v.data(), v.size() * sizeof(Real), cudaMemcpyHostToDevice));
        };

        up_i(d_sp, sp);
        up_r(d_Fref, Fref); up_r(d_Eref, Eref); up_r(d_Sref, Sref); up_r(d_V, V); up_r(d_wt, wt);
        up_i(d_hasE, hE); up_i(d_hasF, hF); up_i(d_hasS, hS);

        // Helper to upload one species-sorted edge list (e1, e2, ep, or ez)
        auto upload_csr = [&](GpuEdgeList<Real>& dst, const HostCsr Frame::* member) {
            dst.fe0.assign(nf + 1, 0);
            dst.fne.resize(nf);
            dst.f_sp_e0.resize(nf);
            dst.f_sp_en.resize(nf);
            for (int f = 0; f < nf; ++f) {
                const HostCsr& src = frames[f].*member;
                dst.fne[f] = (int)src.col.size();
                dst.fe0[f + 1] = dst.fe0[f] + dst.fne[f];
            }
            dst.Ne = dst.fe0[nf];
            std::vector<int> row_g(Na), ei(dst.Ne), col(dst.Ne);
            std::vector<Real> dx(dst.Ne), dy(dst.Ne), dz(dst.Ne);
            for (int f = 0; f < nf; ++f) {
                const Frame& fr = frames[f];
                const HostCsr& src = fr.*member;
                int ge = dst.fe0[f];
                dst.f_sp_e0[f].fill(ge);
                dst.f_sp_en[f].fill(0);
                for (int s = 0; s < n_sp; ++s) {
                    dst.f_sp_e0[f][s] = ge;
                    int a0 = f_sp_loc_a0[f][s];
                    int cnt = f_sp_cnt[f][s];
                    for (int loc = 0; loc < cnt; ++loc) {
                        int ni = a0 + loc;
                        int oi = new2old[f][ni];
                        row_g[fa0[f] + ni] = ge;
                        for (int e = src.row[oi]; e < src.row[oi + 1]; ++e) {
                            ei[ge]  = ni;
                            col[ge] = old2new[f][src.col[e]];
                            dx[ge]  = (Real)src.dx[e];
                            dy[ge]  = (Real)src.dy[e];
                            dz[ge]  = (Real)src.dz[e];
                            ++ge;
                        }
                    }
                    dst.f_sp_en[f][s] = ge - dst.f_sp_e0[f][s];
                }
            }
            up_i(dst.d_row, row_g);
            up_i(dst.d_ei, ei);
            up_i(dst.d_col, col);
            up_r(dst.d_dx, dx); up_r(dst.d_dy, dy); up_r(dst.d_dz, dz);
        };

        upload_csr(e1, &Frame::csr1);
        upload_csr(e2, &Frame::csr2);
        if (sep_pair) upload_csr(ep, &Frame::csrp);
        upload_csr(ez, &Frame::csrz);
        if (long_src == 1) upload_csr(el, &Frame::csrl);
    }

    BatchDesc make_meta(const int* idxs, int B) const {
        BatchDesc m{};
        m.B = B;
        m.n_sp = n_sp;
        m.tot_wt = 0.0;
        for (int bi = 0; bi < B; ++bi) {
            int f = idxs[bi];
            m.fid[bi] = f;
            m.f_na[bi] = fna[f];
            m.f_da[bi] = fa0[f];
            m.tot_wt += fwt[f];
            for (int s = 0; s < n_sp; ++s) {
                m.f_sp_cnt[bi][s] = f_sp_cnt[f][s];
                m.f_sp_loc_a0[bi][s] = f_sp_loc_a0[f][s];
            }
        }
        int a_acc = 0;
        int e1_acc = 0, e2_acc = 0, ep_acc = 0, ez_acc = 0, el_acc = 0;
        const bool own_long = (long_src == 1);
        m.sp_off[0] = 0;
        m.seg_a0[0] = 0;
        m.e1.e0[0] = m.e2.e0[0] = m.ep.e0[0] = m.ez.e0[0] = m.el.e0[0] = 0;

        for (int s = 0; s < n_sp; ++s) {
            int sp_start = a_acc;
            for (int bi = 0; bi < B; ++bi) {
                int f = idxs[bi];
                int seg = s * B + bi;
                m.f_sp_batch_a0[bi][s] = a_acc;
                a_acc += f_sp_cnt[f][s];
                m.seg_a0[seg + 1] = a_acc;

                m.e1.de[seg] = e1.f_sp_e0[f][s];
                e1_acc += e1.f_sp_en[f][s];
                m.e1.e0[seg + 1] = e1_acc;

                m.e2.de[seg] = e2.f_sp_e0[f][s];
                e2_acc += e2.f_sp_en[f][s];
                m.e2.e0[seg + 1] = e2_acc;

                if (sep_pair) {
                    m.ep.de[seg] = ep.f_sp_e0[f][s];
                    ep_acc += ep.f_sp_en[f][s];
                    m.ep.e0[seg + 1] = ep_acc;
                }
                m.ez.de[seg] = ez.f_sp_e0[f][s];
                ez_acc += ez.f_sp_en[f][s];
                m.ez.e0[seg + 1] = ez_acc;

                if (own_long) {
                    m.el.de[seg] = el.f_sp_e0[f][s];
                    el_acc += el.f_sp_en[f][s];
                    m.el.e0[seg + 1] = el_acc;
                }
            }
            m.sp_cnt[s] = a_acc - sp_start;
            m.sp_off[s + 1] = a_acc;
        }
        m.N = a_acc;
        m.e1.E = e1_acc;
        m.e2.E = e2_acc;
        m.ep.E = sep_pair ? ep_acc : 0;
        m.ez.E = ez_acc;
        m.el.E = own_long ? el_acc : 0;
        return m;
    }
};

__device__ __forceinline__ int find_seg(const int* off, int n_seg, int idx) {
    int lo = 0, hi = n_seg - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (off[mid] <= idx) lo = mid; else hi = mid - 1;
    }
    return lo;
}

template <typename Real>
__global__ void k_tcu_gather_batch_atoms(
    const BatchDesc* __restrict__ bm, int sep_pair, int own_long,
    const Real* __restrict__ ds_Fref,
    const int* __restrict__ ds_row1, const int* __restrict__ ds_row2,
    const int* __restrict__ ds_rowp, const int* __restrict__ ds_rowz, const int* __restrict__ ds_rowl,
    int* __restrict__ b_sp, int* __restrict__ b_af, Real* __restrict__ b_Fref,
    int* __restrict__ b_row1, int* __restrict__ b_row2,
    int* __restrict__ b_rowp, int* __restrict__ b_rowz, int* __restrict__ b_rowl)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int N = bm->N;
    if (i >= N) return;
    int n_seg = bm->n_sp * bm->B;
    int seg = find_seg(bm->seg_a0, n_seg, i);
    int s = seg / bm->B;
    int bi = seg - s * bm->B;
    int loc_in_seg = i - bm->seg_a0[seg];
    int j_loc = bm->f_sp_loc_a0[bi][s] + loc_in_seg;
    int d_a = bm->f_da[bi] + j_loc;

    b_sp[i] = s;
    b_af[i] = bi;
    #pragma unroll
    for (int c = 0; c < 3; ++c) b_Fref[3 * (size_t)i + c] = ds_Fref[3 * (size_t)d_a + c];

    b_row1[i] = bm->e1.e0[seg] + (ds_row1[d_a] - bm->e1.de[seg]);
    b_row2[i] = bm->e2.e0[seg] + (ds_row2[d_a] - bm->e2.de[seg]);
    if (sep_pair) b_rowp[i] = bm->ep.e0[seg] + (ds_rowp[d_a] - bm->ep.de[seg]);
    b_rowz[i] = bm->ez.e0[seg] + (ds_rowz[d_a] - bm->ez.de[seg]);
    if (own_long) b_rowl[i] = bm->el.e0[seg] + (ds_rowl[d_a] - bm->el.de[seg]);
    if (i == N - 1) {
        b_row1[N] = bm->e1.E;
        b_row2[N] = bm->e2.E;
        if (sep_pair) b_rowp[N] = bm->ep.E;
        b_rowz[N] = bm->ez.E;
        if (own_long) b_rowl[N] = bm->el.E;
    }
}

// Fused batch edge gather + species-grouped remap + precompute (u, invr, B_soa, dB_soa) — 0 B STACK!
template <typename Real>
__global__ void k_tcu_gather_precomp_edges(
    const BatchDesc* __restrict__ bm, int which_list, int nb, Real inv_rc, Real warp, TcuEdgeCfg cfg,
    const int* __restrict__ ds_sp, const int* __restrict__ ds_ei, const int* __restrict__ ds_col,
    const Real* __restrict__ ds_dx, const Real* __restrict__ ds_dy, const Real* __restrict__ ds_dz,
    int* __restrict__ b_col, int* __restrict__ b_ei, int* __restrict__ b_ef, int* __restrict__ b_spj,
    Real* __restrict__ b_dx, Real* __restrict__ b_dy, Real* __restrict__ b_dz,
    Real* __restrict__ b_ux, Real* __restrict__ b_uy, Real* __restrict__ b_uz, Real* __restrict__ b_invr,
    Real* __restrict__ b_B, Real* __restrict__ b_dB)
{
    const EdgeSegDesc* es = (which_list == 0) ? &bm->e1 : ((which_list == 1) ? &bm->e2 : ((which_list == 2) ? &bm->ep : ((which_list == 3) ? &bm->ez : &bm->el)));
    int E = es->E;
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E) return;

    int n_seg = bm->n_sp * bm->B;
    int seg = find_seg(es->e0, n_seg, e);
    int spi = seg / bm->B;
    int bi  = seg - spi * bm->B;
    int d_e = es->de[seg] + (e - es->e0[seg]);

    int i_loc = ds_ei[d_e];
    int i_batch = bm->f_sp_batch_a0[bi][spi] + (i_loc - bm->f_sp_loc_a0[bi][spi]);
    int j_loc = ds_col[d_e];
    int spj = ds_sp[bm->f_da[bi] + j_loc];
    int j_batch = bm->f_sp_batch_a0[bi][spj] + (j_loc - bm->f_sp_loc_a0[bi][spj]);

    b_col[e] = j_batch;
    b_ei[e]  = i_batch;
    b_ef[e]  = bi;
    b_spj[e] = spj;

    Real dx = ds_dx[d_e], dy = ds_dy[d_e], dz = ds_dz[d_e];
    b_dx[e] = dx; b_dy[e] = dy; b_dz[e] = dz;

    if (nb > 0) {
        Real r2 = dx*dx + dy*dy + dz*dz;
        Real r = tcu_sqrt(r2);
        Real invr = (Real)1 / r;
        b_ux[e] = dx * invr; b_uy[e] = dy * invr; b_uz[e] = dz * invr; b_invr[e] = invr;
        Real r_eff, dre;
        cap_r_primal(r, (Real)cfg.cap_R[spi * cfg.n_sp + spj], (Real)cfg.cap_w, r_eff, dre);
        cheb_lin_store_soa(e, E, r_eff, dre, inv_rc, warp, nb, b_B, b_dB);
    }
}

// 1 CTA per frame: computes E_frame, S_frame, loss, fwE, u_r, u_eps over species-grouped batch atoms!
template <typename Real>
__global__ void k_tcu_loss_and_seed(
    const BatchDesc* __restrict__ bm, double inv_r2, double w_E, double w_F, double w_S,
    const Real* __restrict__ E_atom, const Real* __restrict__ F_atom, const Real* __restrict__ vir_atom,
    const Real* __restrict__ b_Fref,
    const Real* __restrict__ ds_Eref, const Real* __restrict__ ds_Sref,
    const Real* __restrict__ ds_V, const Real* __restrict__ ds_wt,
    const int* __restrict__ ds_hasE, const int* __restrict__ ds_hasF, const int* __restrict__ ds_hasS,
    Real* __restrict__ fwE_out, Real* __restrict__ ur_out, Real* __restrict__ ueps_out,
    double* __restrict__ loss_acc)
{
    int bi = blockIdx.x;
    if (bi >= bm->B) return;
    int tid = threadIdx.x;
    int f = bm->fid[bi];
    int n = bm->f_na[bi];
    int n_sp = bm->n_sp;
    double wf = (double)ds_wt[f];
    double V  = (double)ds_V[f];
    int hE = ds_hasE[f], hF = ds_hasF[f], hS = ds_hasS[f];

    __shared__ double sm_E[128], sm_F2[128], sm_V[9][128];
    double loc_E = 0.0, loc_F2 = 0.0, loc_V[9] = {};
    double f_fac = (hF && w_F > 0.0) ? (-2.0 * wf * w_F * inv_r2 / (3.0 * n)) : 0.0;

    for (int s = 0; s < n_sp; ++s) {
        int a0  = bm->f_sp_batch_a0[bi][s];
        int cnt = bm->f_sp_cnt[bi][s];
        for (int loc = tid; loc < cnt; loc += 128) {
            int i = a0 + loc;
            loc_E += (double)E_atom[i];
            #pragma unroll
            for (int k = 0; k < 9; ++k) loc_V[k] += (double)vir_atom[9 * (size_t)i + k];
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                double df = (double)F_atom[3 * (size_t)i + c] - (double)b_Fref[3 * (size_t)i + c];
                loc_F2 += df * df;
                ur_out[3 * (size_t)i + c] = (Real)(f_fac * df);
            }
        }
    }

    sm_E[tid] = loc_E; sm_F2[tid] = loc_F2;
    #pragma unroll
    for (int k = 0; k < 9; ++k) sm_V[k][tid] = loc_V[k];
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) {
            sm_E[tid]  += sm_E[tid + s];
            sm_F2[tid] += sm_F2[tid + s];
            #pragma unroll
            for (int k = 0; k < 9; ++k) sm_V[k][tid] += sm_V[k][tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        double loss = 0.0, fwE = 0.0;
        if (hE && w_E > 0.0) {
            double de_tot = sm_E[0] - (double)ds_Eref[f];
            double dE = de_tot / n;
            loss += wf * w_E * dE * dE * inv_r2;
            fwE = 2.0 * wf * w_E * de_tot * inv_r2 / ((double)n * n);
        }
        fwE_out[bi] = (Real)fwE;
        if (hF && w_F > 0.0) loss += wf * w_F * (sm_F2[0] / (3.0 * n)) * inv_r2;
        double ueps[9] = {};
        if (hS && w_S > 0.0) {
            double invV = 1.0 / V;
            double S[9], gS[9], s2 = 0.0;
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b)
                    S[3*a + b] = 0.5 * (sm_V[3*a + b][0] + sm_V[3*b + a][0]) * invV;
            for (int k = 0; k < 9; ++k) {
                double ds = S[k] - (double)ds_Sref[9 * f + k];
                s2 += ds * ds;
                gS[k] = 2.0 * wf * w_S * ds * inv_r2 / 9.0;
            }
            loss += wf * w_S * (s2 / 9.0) * inv_r2;
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b)
                    ueps[3*a + b] = 0.5 * (gS[3*a + b] + gS[3*b + a]) * invV;
        }
        for (int k = 0; k < 9; ++k) ueps_out[9 * bi + k] = (Real)ueps[k];
        if (loss_acc) atomicAdd(loss_acc, loss);
    }
}

// =============================================================================
// GPU Trainer Workspace & Blocked SOAP + Cautious Adam Engine
// =============================================================================
struct ParamSlot {
    std::string name;
    int off, n, rows, cols, is_soap;
};

static std::vector<ParamSlot> build_param_slots(const TcuModelConfig& cfg, bool use_soap) {
    std::vector<ParamSlot> s;
    auto add = [&](const std::string& nm, int off, int rows, int cols, int soap) {
        if (rows * cols <= 0) return;
        s.push_back({nm, off, rows * cols, rows, cols, use_soap ? soap : 0});
    };
    for (int pr = 0; pr < cfg.n_p1_pairs; ++pr)
        add("Wrad1_" + std::to_string(pr), cfg.off.Wrad1 + pr * cfg.r1_tot * TCU_NB, cfg.r1_tot, TCU_NB, 1);
    if (cfg.use_ez)
        add("ez", cfg.off.ez, cfg.n_sp, cfg.cg_eff, 0);
    for (int sp = 0; sp < cfg.n_sp; ++sp) {
        int nv = TCU_R1_1 * cfg.cg_eff, nq = TCU_R1_2 * cfg.cg_eff, no = TCU_R1_3 * cfg.cg_eff;
        add("Pv1_" + std::to_string(sp),  cfg.off.Pv1  + sp * nv * TCU_KV1, nv, TCU_KV1, 1);
        add("Pq1_" + std::to_string(sp),  cfg.off.Pq1  + sp * nq * TCU_KQ1, nq, TCU_KQ1, 1);
        if (cfg.lmax == 3)
            add("Po1_" + std::to_string(sp), cfg.off.Po1 + sp * no * TCU_KO1, no, TCU_KO1, 1);
        add("W1_1_" + std::to_string(sp), cfg.off.W1_1 + sp * cfg.s1_in * cfg.h1,  cfg.s1_in, cfg.h1, 1);
        add("b1_1_" + std::to_string(sp), cfg.off.b1_1 + sp * cfg.h1,              1, cfg.h1, 0);
        add("W1_2_" + std::to_string(sp), cfg.off.W1_2 + sp * cfg.h1 * cfg.s1_out, cfg.h1, cfg.s1_out, 1);
        add("b1_2_" + std::to_string(sp), cfg.off.b1_2 + sp * cfg.s1_out,          1, cfg.s1_out, 0);
    }
    for (int pr = 0; pr < cfg.n_p2_pairs; ++pr)
        add("Wrad2_" + std::to_string(pr), cfg.off.Wrad2 + pr * cfg.r2_tot * TCU_NB, cfg.r2_tot, TCU_NB, 1);
    if (cfg.pair_p > 0)
        for (int pr = 0; pr < cfg.n_sym_pairs; ++pr)
            add("pair_p_" + std::to_string(pr), cfg.off.pair_p + pr * cfg.pair_p, 1, cfg.pair_p, 0);
    for (int csp = 0; csp < cfg.n_c_sp; ++csp) {
        if (cfg.dy0 > 0) add("C0_" + std::to_string(csp), cfg.off.C0 + csp * cfg.n_cg_sc * cfg.dy0, cfg.n_cg_sc, cfg.dy0, (cfg.dy0 >= 2) ? 1 : 0);
        if (cfg.dy1 > 0) add("C1_" + std::to_string(csp), cfg.off.C1 + csp * cfg.n_cg_vc * cfg.dy1, cfg.n_cg_vc, cfg.dy1, (cfg.dy1 >= 2) ? 1 : 0);
        if (cfg.dy2 > 0) add("C2_" + std::to_string(csp), cfg.off.C2 + csp * cfg.n_cg_qd * cfg.dy2, cfg.n_cg_qd, cfg.dy2, 0);
    }
    for (int sp = 0; sp < cfg.n_sp; ++sp) {
        add("W2_1_" + std::to_string(sp), cfg.off.W2_1 + sp * cfg.s2_mlp_in * cfg.h2, cfg.s2_mlp_in, cfg.h2, 1);
        add("b2_1_" + std::to_string(sp), cfg.off.b2_1 + sp * cfg.h2,                 1, cfg.h2, 0);
        add("W2_2_" + std::to_string(sp), cfg.off.W2_2 + sp * cfg.h2,                 1, cfg.h2, 0);
    }
    add("b2_2", cfg.off.b2_2, 1, cfg.n_sp, 0);
    if (cfg.l2_skip)
        for (int sp = 0; sp < cfg.n_sp; ++sp)
            add("u2lin_" + std::to_string(sp), cfg.off.u2lin + sp * cfg.s2_in, 1, cfg.s2_in, 0);
    if (cfg.r_long > 0)
        for (int pr = 0; pr < cfg.n_sym_pairs; ++pr)
            add("Wrad_long_" + std::to_string(pr), cfg.off.Wrad_long + pr * TCU_R_LONG * TCU_NB, TCU_R_LONG, TCU_NB, 1);
    return s;
}

template <typename Real>
struct EdgeBatchBuf {
    int maxE = 0, maxNb = 0;
    int *d_col = nullptr, *d_ei = nullptr, *d_ef = nullptr, *d_spj = nullptr;
    Real *d_dx = nullptr, *d_dy = nullptr, *d_dz = nullptr;
    Real *d_ux = nullptr, *d_uy = nullptr, *d_uz = nullptr, *d_invr = nullptr;
    Real *d_B = nullptr, *d_dB = nullptr;
    Real *d_tux = nullptr, *d_tuy = nullptr, *d_tuz = nullptr, *d_drt = nullptr;

    void free_all() {
        cudaFree(d_col); cudaFree(d_ei); cudaFree(d_ef); cudaFree(d_spj);
        cudaFree(d_dx); cudaFree(d_dy); cudaFree(d_dz);
        cudaFree(d_ux); cudaFree(d_uy); cudaFree(d_uz); cudaFree(d_invr);
        cudaFree(d_B); cudaFree(d_dB);
        cudaFree(d_tux); cudaFree(d_tuy); cudaFree(d_tuz); cudaFree(d_drt);
        d_col = d_ei = d_ef = d_spj = nullptr;
        d_dx = d_dy = d_dz = d_ux = d_uy = d_uz = d_invr = d_B = d_dB = nullptr;
        d_tux = d_tuy = d_tuz = d_drt = nullptr;
        maxE = maxNb = 0;
    }
    ~EdgeBatchBuf() { free_all(); }

    void ensure(int E, int nb, bool need_precomp) {
        if (E <= maxE && (!need_precomp || nb <= maxNb)) return;
        free_all();
        int nE = std::max(E * 2, 1024);
        int nNb = need_precomp ? std::max(nb, 1) : 0;
        CUDA_CHECK(cudaMalloc(&d_col, nE * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_ei,  nE * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_ef,  nE * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_spj, nE * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_dx,  nE * sizeof(Real)));
        CUDA_CHECK(cudaMalloc(&d_dy,  nE * sizeof(Real)));
        CUDA_CHECK(cudaMalloc(&d_dz,  nE * sizeof(Real)));
        if (need_precomp) {
            CUDA_CHECK(cudaMalloc(&d_ux,   nE * sizeof(Real)));
            CUDA_CHECK(cudaMalloc(&d_uy,   nE * sizeof(Real)));
            CUDA_CHECK(cudaMalloc(&d_uz,   nE * sizeof(Real)));
            CUDA_CHECK(cudaMalloc(&d_invr, nE * sizeof(Real)));
            CUDA_CHECK(cudaMalloc(&d_B,    (size_t)nNb * nE * sizeof(Real)));
            CUDA_CHECK(cudaMalloc(&d_dB,   (size_t)nNb * nE * sizeof(Real)));
            CUDA_CHECK(cudaMalloc(&d_tux,  nE * sizeof(Real)));
            CUDA_CHECK(cudaMalloc(&d_tuy,  nE * sizeof(Real)));
            CUDA_CHECK(cudaMalloc(&d_tuz,  nE * sizeof(Real)));
            CUDA_CHECK(cudaMalloc(&d_drt,  nE * sizeof(Real)));
        }
        maxE = nE; maxNb = nNb;
    }
};

template <typename Real>
struct TcuWorkspace {
    cublasHandle_t cb = nullptr;
    BatchDesc* d_bmeta = nullptr;
    int maxN = 0, maxB = 0, nP = 0;

    // Atom batch geometry & outputs
    int *d_sp = nullptr, *d_af = nullptr;
    int *d_row1 = nullptr, *d_row2 = nullptr, *d_rowp = nullptr, *d_rowz = nullptr, *d_rowl = nullptr;
    Real *d_bFref = nullptr;
    Real *d_Ezbl = nullptr, *d_sw = nullptr, *d_dsw_fac = nullptr, *d_epair = nullptr;
    Real *d_E1 = nullptr, *d_Eml = nullptr, *d_Eatom = nullptr;
    Real *d_F = nullptr, *d_vir = nullptr, *d_ur = nullptr;
    Real *d_ueps = nullptr, *d_fwE = nullptr;
    Real *d_aE_ml = nullptr, *d_aE2 = nullptr;

    // Stacked [2, N_rows, D] Stage-1 activations & adjoints
    Real *d_G1_0 = nullptr, *d_G1_1 = nullptr, *d_G1_2 = nullptr, *d_G1_3 = nullptr;
    Real *d_dG1_0 = nullptr, *d_dG1_1 = nullptr, *d_dG1_2 = nullptr, *d_dG1_3 = nullptr;
    Real *d_V1 = nullptr, *d_Q1 = nullptr, *d_O1 = nullptr;
    Real *d_dV1 = nullptr, *d_dQ1 = nullptr, *d_dO1 = nullptr;
    Real *d_in1 = nullptr, *d_din1 = nullptr;
    Real *d_pre1 = nullptr, *d_dpre1 = nullptr;
    Real *d_H1 = nullptr, *d_dH1 = nullptr;
    Real *d_z1 = nullptr, *d_dz1 = nullptr;
    Real *d_Braw = nullptr, *d_B = nullptr, *d_dB = nullptr;

    // Stacked [2, N_rows, D] Stage-2 activations & adjoints
    Real *d_sc = nullptr, *d_vc = nullptr, *d_qd = nullptr;
    Real *d_dsc = nullptr, *d_dvc = nullptr, *d_dqd = nullptr;
    Real *d_dG2 = nullptr;
    Real *d_Y0 = nullptr, *d_Y1 = nullptr, *d_Y2 = nullptr;
    Real *d_dY0 = nullptr, *d_dY1 = nullptr, *d_dY2 = nullptr;
    Real *d_s2x = nullptr, *d_ds2x = nullptr;
    Real *d_pre2 = nullptr, *d_dpre2 = nullptr, *d_H2 = nullptr;

    // Two-scale long branch: raw G_long[2, N, r_long*cg] and its total adjoint dG_long[2, N, r_long*cg]
    Real *d_Glong = nullptr, *d_dGlong = nullptr;

    // Precomputed edge buffers
    EdgeBatchBuf<Real> eb1, eb2, ebp, ebz, ebl;

    // Params, grads, and optimizer state
    Real *d_p = nullptr, *d_g = nullptr, *d_ema = nullptr;
    Real *d_m = nullptr, *d_v = nullptr, *d_vmax = nullptr, *d_dir = nullptr;
    double *d_norm2 = nullptr, *d_loss = nullptr;
    Real *d_opt_sc = nullptr;
    lrsk_opt::PDesc<Real>* d_pdesc = nullptr;
    lrsk_opt::SoapMat* d_mats = nullptr;
    int *d_soap_pids = nullptr, *d_adam_pids = nullptr;
    int2 *d_units = nullptr, *d_eunits = nullptr;
    Real *d_soap_ws = nullptr;
    int n_slots = 0, n_soap = 0, n_adam = 0, n_units = 0, n_eunits = 0;
    size_t eig_smem = 0;
    bool eig_qs = false, eig_g128 = false;

    TcuWorkspace() {
        CUBLAS_CHECK(cublasCreate(&cb));
        CUBLAS_CHECK(cublasSetMathMode(cb, CUBLAS_DEFAULT_MATH));
        CUDA_CHECK(cudaMalloc(&d_bmeta, sizeof(BatchDesc)));
    }

    void free_atom_bufs() {
        cudaFree(d_sp); cudaFree(d_af);
        cudaFree(d_row1); cudaFree(d_row2); cudaFree(d_rowp); cudaFree(d_rowz); cudaFree(d_rowl);
        cudaFree(d_bFref); cudaFree(d_Ezbl); cudaFree(d_sw); cudaFree(d_dsw_fac); cudaFree(d_epair);
        cudaFree(d_E1); cudaFree(d_Eml); cudaFree(d_Eatom);
        cudaFree(d_F); cudaFree(d_vir); cudaFree(d_ur);
        cudaFree(d_aE_ml); cudaFree(d_aE2);
        cudaFree(d_G1_0); cudaFree(d_G1_1); cudaFree(d_G1_2); cudaFree(d_G1_3);
        cudaFree(d_dG1_0); cudaFree(d_dG1_1); cudaFree(d_dG1_2); cudaFree(d_dG1_3);
        cudaFree(d_V1); cudaFree(d_Q1); cudaFree(d_O1);
        cudaFree(d_dV1); cudaFree(d_dQ1); cudaFree(d_dO1);
        cudaFree(d_in1); cudaFree(d_din1); cudaFree(d_pre1); cudaFree(d_dpre1);
        cudaFree(d_H1); cudaFree(d_dH1); cudaFree(d_z1); cudaFree(d_dz1);
        cudaFree(d_Braw); cudaFree(d_B); cudaFree(d_dB);
        cudaFree(d_sc); cudaFree(d_vc); cudaFree(d_qd);
        cudaFree(d_dsc); cudaFree(d_dvc); cudaFree(d_dqd); cudaFree(d_dG2);
        cudaFree(d_Y0); cudaFree(d_Y1); cudaFree(d_Y2);
        cudaFree(d_dY0); cudaFree(d_dY1); cudaFree(d_dY2);
        cudaFree(d_s2x); cudaFree(d_ds2x); cudaFree(d_pre2); cudaFree(d_dpre2); cudaFree(d_H2);
        cudaFree(d_Glong); cudaFree(d_dGlong);
        d_sp = d_af = d_row1 = d_row2 = d_rowp = d_rowz = d_rowl = nullptr;
        d_Glong = d_dGlong = nullptr;
        d_bFref = d_Ezbl = d_sw = d_dsw_fac = d_epair = d_E1 = d_Eml = d_Eatom = d_F = d_vir = d_ur = nullptr;
        d_aE_ml = d_aE2 = nullptr;
        d_G1_0 = d_G1_1 = d_G1_2 = d_G1_3 = d_dG1_0 = d_dG1_1 = d_dG1_2 = d_dG1_3 = nullptr;
        d_V1 = d_Q1 = d_O1 = d_dV1 = d_dQ1 = d_dO1 = nullptr;
        d_in1 = d_din1 = d_pre1 = d_dpre1 = d_H1 = d_dH1 = d_z1 = d_dz1 = d_Braw = d_B = d_dB = nullptr;
        d_sc = d_vc = d_qd = d_dsc = d_dvc = d_dqd = d_dG2 = nullptr;
        d_Y0 = d_Y1 = d_Y2 = d_dY0 = d_dY1 = d_dY2 = d_s2x = d_ds2x = d_pre2 = d_dpre2 = d_H2 = nullptr;
        maxN = 0;
    }

    void free_opt() {
        cudaFree(d_p); cudaFree(d_g); cudaFree(d_ema);
        cudaFree(d_m); cudaFree(d_v); cudaFree(d_vmax); cudaFree(d_dir);
        cudaFree(d_norm2); cudaFree(d_loss); cudaFree(d_opt_sc);
        cudaFree(d_pdesc); cudaFree(d_mats); cudaFree(d_soap_pids); cudaFree(d_adam_pids);
        cudaFree(d_units); cudaFree(d_eunits); cudaFree(d_soap_ws);
        d_p = d_g = d_ema = d_m = d_v = d_vmax = d_dir = d_opt_sc = d_soap_ws = nullptr;
        d_norm2 = d_loss = nullptr; d_pdesc = nullptr; d_mats = nullptr;
        d_soap_pids = d_adam_pids = nullptr; d_units = d_eunits = nullptr;
        nP = 0;
    }

    ~TcuWorkspace() {
        free_atom_bufs();
        eb1.free_all(); eb2.free_all(); ebp.free_all(); ebz.free_all(); ebl.free_all();
        cudaFree(d_ueps); cudaFree(d_fwE);
        cudaFree(d_bmeta);
        free_opt();
        if (cb) cublasDestroy(cb);
    }

    void ensure(const BatchDesc& bm, const TcuModelConfig& cfg) {
        if (bm.N > maxN) {
            free_atom_bufs();
            int nN = std::max(bm.N * 2, 1024);
            auto ma_i = [&](int*& p, size_t cnt) { CUDA_CHECK(cudaMalloc(&p, cnt * sizeof(int))); };
            auto ma_r = [&](Real*& p, size_t cnt) { CUDA_CHECK(cudaMalloc(&p, cnt * sizeof(Real))); };

            ma_i(d_sp, nN); ma_i(d_af, nN);
            ma_i(d_row1, nN + 1); ma_i(d_row2, nN + 1); ma_i(d_rowp, nN + 1); ma_i(d_rowz, nN + 1); ma_i(d_rowl, nN + 1);
            ma_r(d_bFref, 3 * (size_t)nN);
            ma_r(d_Ezbl, nN); ma_r(d_sw, nN); ma_r(d_dsw_fac, nN); ma_r(d_epair, nN);
            ma_r(d_E1, nN); ma_r(d_Eml, nN); ma_r(d_Eatom, nN);
            ma_r(d_F, 3 * (size_t)nN); ma_r(d_vir, 9 * (size_t)nN); ma_r(d_ur, 3 * (size_t)nN);
            ma_r(d_aE_ml, 2 * (size_t)nN); ma_r(d_aE2, 2 * (size_t)nN);

            ma_r(d_G1_0,  2 * (size_t)nN * 4 * TCU_MAX_CG);
            ma_r(d_dG1_0, 2 * (size_t)nN * 4 * TCU_MAX_CG);
            ma_r(d_G1_1,  2 * (size_t)(3 * nN) * 4 * TCU_MAX_CG);
            ma_r(d_dG1_1, 2 * (size_t)(3 * nN) * 4 * TCU_MAX_CG);
            ma_r(d_G1_2,  2 * (size_t)(5 * nN) * 3 * TCU_MAX_CG);
            ma_r(d_dG1_2, 2 * (size_t)(5 * nN) * 3 * TCU_MAX_CG);
            ma_r(d_G1_3,  2 * (size_t)(7 * nN) * 2 * TCU_MAX_CG);
            ma_r(d_dG1_3, 2 * (size_t)(7 * nN) * 2 * TCU_MAX_CG);

            ma_r(d_V1,  2 * (size_t)(3 * nN) * TCU_KV1);
            ma_r(d_dV1, 2 * (size_t)(3 * nN) * TCU_KV1);
            ma_r(d_Q1,  2 * (size_t)(5 * nN) * TCU_KQ1);
            ma_r(d_dQ1, 2 * (size_t)(5 * nN) * TCU_KQ1);
            ma_r(d_O1,  2 * (size_t)(7 * nN) * TCU_KO1);
            ma_r(d_dO1, 2 * (size_t)(7 * nN) * TCU_KO1);

            ma_r(d_in1,   2 * (size_t)nN * TCU_S1_IN_MAX);
            ma_r(d_din1,  2 * (size_t)nN * TCU_S1_IN_MAX);
            ma_r(d_pre1,  2 * (size_t)nN * TCU_S1_H_MAX);
            ma_r(d_dpre1, 2 * (size_t)nN * TCU_S1_H_MAX);
            ma_r(d_H1,    2 * (size_t)nN * TCU_S1_H_MAX);
            ma_r(d_dH1,   2 * (size_t)nN * TCU_S1_H_MAX);
            ma_r(d_z1,    2 * (size_t)nN * TCU_S1_OUT_MAX);
            ma_r(d_dz1,   2 * (size_t)nN * TCU_S1_OUT_MAX);
            ma_r(d_Braw,  2 * (size_t)nN * TCU_MAX_N2);
            ma_r(d_B,     2 * (size_t)nN * TCU_MAX_N2);
            ma_r(d_dB,    2 * (size_t)nN * TCU_MAX_N2);

            ma_r(d_sc,  2 * (size_t)nN * TCU_MAX_CG_SC);
            ma_r(d_dsc, 2 * (size_t)nN * TCU_MAX_CG_SC);
            ma_r(d_vc,  2 * (size_t)(3 * nN) * TCU_MAX_CG_VC);
            ma_r(d_dvc, 2 * (size_t)(3 * nN) * TCU_MAX_CG_VC);
            ma_r(d_qd,  2 * (size_t)(5 * nN) * TCU_MAX_CG_QD);
            ma_r(d_dqd, 2 * (size_t)(5 * nN) * TCU_MAX_CG_QD);
            ma_r(d_dG2, 2 * (size_t)nN * TCU_MAX_M2 * TCU_MAX_N2);

            ma_r(d_Y0,  2 * (size_t)nN * TCU_MAX_DY0);
            ma_r(d_dY0, 2 * (size_t)nN * TCU_MAX_DY0);
            ma_r(d_Y1,  2 * (size_t)(3 * nN) * TCU_MAX_DY1);
            ma_r(d_dY1, 2 * (size_t)(3 * nN) * TCU_MAX_DY1);
            ma_r(d_Y2,  2 * (size_t)(5 * nN) * TCU_MAX_DY2);
            ma_r(d_dY2, 2 * (size_t)(5 * nN) * TCU_MAX_DY2);

            ma_r(d_s2x,   2 * (size_t)nN * (TCU_S1_H_MAX + TCU_S2_IN_MAX));
            ma_r(d_ds2x,  2 * (size_t)nN * (TCU_S1_H_MAX + TCU_S2_IN_MAX));
            ma_r(d_pre2,  2 * (size_t)nN * TCU_S2_H_MAX);
            ma_r(d_dpre2, 2 * (size_t)nN * TCU_S2_H_MAX);
            ma_r(d_H2,    2 * (size_t)nN * TCU_S2_H_MAX);
            ma_r(d_Glong,  2 * (size_t)nN * TCU_R_LONG * TCU_MAX_CG);
            ma_r(d_dGlong, 2 * (size_t)nN * TCU_R_LONG * TCU_MAX_CG);
            maxN = nN;
        }
        const int long_src = tcu_long_src(cfg);
        bool same_rc_pair = (std::fabs(cfg.rc_pair - cfg.rc2) <= 1e-12);
        int nb2 = (same_rc_pair && cfg.pair_p > TCU_NB) ? cfg.pair_p : TCU_NB;
        if (bm.e1.E > 0) eb1.ensure(bm.e1.E, TCU_NB, true);
        if (bm.e2.E > 0) eb2.ensure(bm.e2.E, nb2, true);
        if (!same_rc_pair && bm.ep.E > 0) ebp.ensure(bm.ep.E, std::max(cfg.pair_p, (long_src == 3) ? TCU_NB : 1), true);
        if (bm.ez.E > 0) ebz.ensure(bm.ez.E, 0, false);
        if (long_src == 1 && bm.el.E > 0) ebl.ensure(bm.el.E, TCU_NB, true);

        if (bm.B > maxB) {
            int nB = std::max(bm.B * 2, TCU_MAX_BS);
            cudaFree(d_ueps); cudaFree(d_fwE);
            CUDA_CHECK(cudaMalloc(&d_ueps, 9 * nB * sizeof(Real)));
            CUDA_CHECK(cudaMalloc(&d_fwE,  nB * sizeof(Real)));
            maxB = nB;
        }
    }

    void init_params_and_opt(const TcuModelConfig& cfg, const std::vector<double>& p_init, bool use_soap, int soap_max_dim = 128) {
        free_opt();
        nP = cfg.off.total;
        CUDA_CHECK(cudaMalloc(&d_p,    nP * sizeof(Real)));
        CUDA_CHECK(cudaMalloc(&d_g,    nP * sizeof(Real)));
        CUDA_CHECK(cudaMalloc(&d_ema,  nP * sizeof(Real)));
        CUDA_CHECK(cudaMalloc(&d_m,    nP * sizeof(Real)));
        CUDA_CHECK(cudaMalloc(&d_v,    nP * sizeof(Real)));
        CUDA_CHECK(cudaMalloc(&d_vmax, nP * sizeof(Real)));
        CUDA_CHECK(cudaMalloc(&d_dir,  nP * sizeof(Real)));
        CUDA_CHECK(cudaMalloc(&d_norm2, sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_loss,  sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_opt_sc, 6 * sizeof(Real)));
        CUDA_CHECK(cudaMemset(d_m,    0, nP * sizeof(Real)));
        CUDA_CHECK(cudaMemset(d_v,    0, nP * sizeof(Real)));
        CUDA_CHECK(cudaMemset(d_vmax, 0, nP * sizeof(Real)));
        CUDA_CHECK(cudaMemset(d_dir,  0, nP * sizeof(Real)));

        upload_params(p_init);
        CUDA_CHECK(cudaMemcpy(d_ema, d_p, nP * sizeof(Real), cudaMemcpyDeviceToDevice));

        auto slots = build_param_slots(cfg, use_soap);
        n_slots = (int)slots.size();
        std::vector<lrsk_opt::PDesc<Real>> pd(n_slots);
        std::vector<lrsk_opt::SoapMat> mats;
        std::vector<int> sp_ids, ap_ids;
        std::vector<int2> hu, he;
        long ws = 0;
        auto al16 = [](long x) { return (x + 15L) & ~15L; };

        for (int i = 0; i < n_slots; ++i) {
            const auto& s = slots[i];
            lrsk_opt::PDesc<Real> d{};
            d.p = d_p + s.off; d.g = d_g + s.off; d.ema = d_ema + s.off;
            d.m = d_m + s.off; d.v = d_v + s.off; d.vmax = d_vmax + s.off; d.dir = d_dir + s.off;
            d.n = s.n; d.is_soap = s.is_soap; d.is_ro = 0;
            pd[i] = d;
            if (s.is_soap) {
                sp_ids.push_back(i);
                lrsk_opt::SoapMat mt{};
                mt.param = i; mt.off = 0; mt.to_dir = 0;
                if (s.rows <= s.cols) { mt.m = s.rows; mt.n = s.cols; mt.xi = s.cols; mt.xj = 1; }
                else                  { mt.m = s.cols; mt.n = s.rows; mt.xi = 1; mt.xj = s.cols; }
                mt.pm = (soap_max_dim == 0 || mt.m <= soap_max_dim) ? 1 : 0;
                mt.pn = (soap_max_dim == 0 || mt.n <= soap_max_dim) ? 1 : 0;
                mt.use_smem = (mt.m <= lrsk_opt::TS && (!mt.pn || mt.n <= lrsk_opt::TS)) ? 1 : 0;
                mt.nch = (mt.use_smem && !mt.pn && mt.n > lrsk_opt::TS) ? ((mt.n + lrsk_opt::TS - 1) / lrsk_opt::TS) : 1;
                if (mt.pm) {
                    mt.Lm = ws; ws = al16(ws + (long)mt.m * mt.m);
                    mt.Qm = ws; ws = al16(ws + (long)mt.m * mt.m);
                    mt.Bm = ws; ws = al16(ws + (long)mt.m * mt.m);
                    if (mt.nch > 1) { mt.Lp = ws; ws = al16(ws + (long)mt.nch * mt.m * mt.m); }
                }
                if (mt.pn) {
                    mt.Rn = ws; ws = al16(ws + (long)mt.n * mt.n);
                    mt.Qn = ws; ws = al16(ws + (long)mt.n * mt.n);
                    mt.Bn = ws; ws = al16(ws + (long)mt.n * mt.n);
                }
                mt.V = ws; ws = al16(ws + (long)mt.m * mt.n);
                if (!mt.use_smem) {
                    long mn = std::max((long)mt.m * mt.n, std::max((long)mt.m * mt.m, (long)mt.n * mt.n));
                    mt.W1 = ws; ws = al16(ws + mn); mt.W2 = ws; ws = al16(ws + mn);
                    mt.W3 = ws; ws = al16(ws + mn); mt.W4 = ws; ws = al16(ws + mn);
                }
                int mid = (int)mats.size();
                mats.push_back(mt);
                for (int ch = 0; ch < mt.nch; ++ch) hu.push_back(make_int2(mid, ch));
                if (mt.pm) he.push_back(make_int2(mid, 0));
                if (mt.pn) he.push_back(make_int2(mid, 1));
            } else {
                ap_ids.push_back(i);
            }
        }
        CUDA_CHECK(cudaMalloc(&d_pdesc, pd.size() * sizeof(lrsk_opt::PDesc<Real>)));
        CUDA_CHECK(cudaMemcpy(d_pdesc, pd.data(), pd.size() * sizeof(lrsk_opt::PDesc<Real>), cudaMemcpyHostToDevice));
        n_soap = (int)sp_ids.size(); n_adam = (int)ap_ids.size();
        n_units = (int)hu.size(); n_eunits = (int)he.size();
        if (n_soap > 0) {
            CUDA_CHECK(cudaMalloc(&d_soap_pids, n_soap * sizeof(int)));
            CUDA_CHECK(cudaMemcpy(d_soap_pids, sp_ids.data(), n_soap * sizeof(int), cudaMemcpyHostToDevice));
        }
        if (n_adam > 0) {
            CUDA_CHECK(cudaMalloc(&d_adam_pids, n_adam * sizeof(int)));
            CUDA_CHECK(cudaMemcpy(d_adam_pids, ap_ids.data(), n_adam * sizeof(int), cudaMemcpyHostToDevice));
        }
        if (!mats.empty()) {
            CUDA_CHECK(cudaMalloc(&d_mats, mats.size() * sizeof(lrsk_opt::SoapMat)));
            CUDA_CHECK(cudaMemcpy(d_mats, mats.data(), mats.size() * sizeof(lrsk_opt::SoapMat), cudaMemcpyHostToDevice));
        }
        if (n_units > 0) {
            CUDA_CHECK(cudaMalloc(&d_units, n_units * sizeof(int2)));
            CUDA_CHECK(cudaMemcpy(d_units, hu.data(), n_units * sizeof(int2), cudaMemcpyHostToDevice));
        }
        if (n_eunits > 0) {
            CUDA_CHECK(cudaMalloc(&d_eunits, n_eunits * sizeof(int2)));
            CUDA_CHECK(cudaMemcpy(d_eunits, he.data(), n_eunits * sizeof(int2), cudaMemcpyHostToDevice));
        }

        int max_d = 0;
        for (const auto& e : he) max_d = std::max(max_d, e.y == 0 ? mats[e.x].m : mats[e.x].n);
        eig_smem = 2u * lrsk_opt::TS * lrsk_opt::LDV * sizeof(Real);
        eig_qs = false; eig_g128 = false;
        if (std::is_same<Real, float>::value && max_d > lrsk_opt::TS && max_d <= 128) {
            int dev = 0, optin = 0;
            CUDA_CHECK(cudaGetDevice(&dev));
            CUDA_CHECK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
            size_t qs = (size_t)(128u * 129u + 128u * 128u) * sizeof(Real);
            eig_qs = (qs <= (size_t)optin);
            eig_g128 = (!eig_qs && (size_t)128u * 129u * sizeof(Real) > (size_t)optin);
            if (!eig_g128) eig_smem = std::max(eig_smem, eig_qs ? qs : (size_t)128u * 129u * sizeof(Real));
            if (eig_qs)
                CUDA_CHECK(cudaFuncSetAttribute(lrsk_opt::k_soap_eig<Real, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)eig_smem));
            else if (!eig_g128)
                CUDA_CHECK(cudaFuncSetAttribute(lrsk_opt::k_soap_eig<Real>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)eig_smem));
        }
        if (std::is_same<Real, double>::value) {
            int sm = (int)(2u * lrsk_opt::TS * lrsk_opt::LDV * sizeof(Real));
            CUDA_CHECK(cudaFuncSetAttribute(lrsk_opt::k_soap_a<Real>,   cudaFuncAttributeMaxDynamicSharedMemorySize, sm));
            CUDA_CHECK(cudaFuncSetAttribute(lrsk_opt::k_soap_ap<Real>,  cudaFuncAttributeMaxDynamicSharedMemorySize, sm));
            CUDA_CHECK(cudaFuncSetAttribute(lrsk_opt::k_soap_eig<Real>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm));
        }
        if (ws > 0) {
            CUDA_CHECK(cudaMalloc(&d_soap_ws, (size_t)ws * sizeof(Real)));
            CUDA_CHECK(cudaMemset(d_soap_ws, 0, (size_t)ws * sizeof(Real)));
            for (const auto& mt : mats) {
                if (mt.pm) lrsk_opt::k_init_eye<Real><<<(mt.m * mt.m + 127) / 128, 128>>>(d_soap_ws + mt.Qm, mt.m);
                if (mt.pn) lrsk_opt::k_init_eye<Real><<<(mt.n * mt.n + 127) / 128, 128>>>(d_soap_ws + mt.Qn, mt.n);
            }
        }
    }

    void upload_params(const std::vector<double>& p64) {
        std::vector<Real> pr(p64.size());
        for (size_t k = 0; k < p64.size(); ++k) pr[k] = (Real)p64[k];
        CUDA_CHECK(cudaMemcpy(d_p, pr.data(), pr.size() * sizeof(Real), cudaMemcpyHostToDevice));
    }

    void download_params(std::vector<double>& p64, bool from_ema = false) {
        std::vector<Real> pr(nP);
        CUDA_CHECK(cudaMemcpy(pr.data(), from_ema ? d_ema : d_p, nP * sizeof(Real), cudaMemcpyDeviceToHost));
        p64.resize(nP);
        for (int k = 0; k < nP; ++k) p64[k] = (double)pr[k];
    }

    void download_grads(std::vector<double>& g64) {
        std::vector<Real> gr(nP);
        CUDA_CHECK(cudaMemcpy(gr.data(), d_g, nP * sizeof(Real), cudaMemcpyDeviceToHost));
        g64.resize(nP);
        for (int k = 0; k < nP; ++k) g64[k] = (double)gr[k];
    }

    void opt_step(
        int step, double lr, double wd, double clip, int soap_every,
        double soap_b1, double soap_b2, double adam_b1, double adam_b2, double ema_dmax)
    {
        CUDA_CHECK(cudaMemset(d_norm2, 0, sizeof(double)));
        dim3 gn(4, (unsigned)n_slots);
        lrsk_opt::k_grad_norm2<Real><<<gn, 256>>>(d_pdesc, n_slots, d_norm2);
        lrsk_opt::k_opt_prep<Real><<<1, 1>>>(d_norm2, clip, lr, adam_b1, adam_b2, soap_b1, soap_b2, ema_dmax, step, d_opt_sc);
        if (n_adam > 0)
            lrsk_opt::k_caut_adam_compact<Real><<<n_adam, 256>>>(d_pdesc, d_adam_pids, d_opt_sc, adam_b1, adam_b2, 1e-8, 1);
        if (n_soap > 0 && n_units > 0) {
            dim3 sg(4, (unsigned)n_soap);
            lrsk_opt::k_soap_prep_params<Real><<<sg, 256>>>(d_pdesc, d_soap_pids, d_opt_sc, lr, 1.0, wd, soap_b1);
            int refresh = ((step - 1) % soap_every == 0) ? 1 : 0;
            size_t smem = 2u * lrsk_opt::TS * lrsk_opt::LDV * sizeof(Real);
            lrsk_opt::k_soap_a<Real><<<n_units, 256, smem>>>(d_mats, d_units, d_pdesc, d_opt_sc, d_soap_ws, lr, soap_b2, 1e-8, refresh);
            if (refresh) {
                int maxsw = (step <= 1) ? 30 : 4;
                if (n_eunits > 0) {
                    if (eig_g128)
                        lrsk_opt::k_soap_eig<Real, false, true><<<n_eunits, 256, eig_smem>>>(d_mats, d_eunits, d_soap_ws, maxsw, 1e-4);
                    else if (eig_qs)
                        lrsk_opt::k_soap_eig<Real, true><<<n_eunits, 256, eig_smem>>>(d_mats, d_eunits, d_soap_ws, maxsw, 1e-4);
                    else
                        lrsk_opt::k_soap_eig<Real><<<n_eunits, 256, eig_smem>>>(d_mats, d_eunits, d_soap_ws, maxsw, 1e-4);
                }
                lrsk_opt::k_soap_ap<Real><<<n_units, 256, smem>>>(d_mats, d_units, d_pdesc, d_opt_sc, d_soap_ws, lr, soap_b2, 1e-8);
            }
        }
    }
};

// =============================================================================
// Template Dispatchers & Modular Primal / Dual Launch Pipelines
// =============================================================================
template <typename Real>
static constexpr int tcu_warps_per_cta() { return (sizeof(Real) == 8) ? 2 : 4; }

template <typename Real, bool DUAL>
static void launch_s1_edge_fwd(
    TcuWorkspace<Real>& ws, const BatchDesc& bm, const TcuModelConfig& cfg, const TcuEdgeCfg& ecfg, const Real* p_ptr)
{
    constexpr int W = tcu_warps_per_cta<Real>();
    int grid = (bm.N + W - 1) / W;
    if (cfg.lmax == 3) {
        size_t a_el = 16 * 46, w_r = (DUAL ? 2 * a_el : a_el) + 64;
        size_t smem = (size_t)W * w_r * sizeof(Real) + (size_t)W * 16 * sizeof(int);
        k_tcu_s1_edge_fwd<Real, 3, DUAL><<<grid, W * 32, smem>>>(
            bm.N, bm.e1.E, ecfg, ws.d_row1, ws.eb1.d_spj,
            ws.eb1.d_ux, ws.eb1.d_uy, ws.eb1.d_uz, ws.eb1.d_B, ws.eb1.d_dB,
            ws.eb1.d_tux, ws.eb1.d_tuy, ws.eb1.d_tuz, ws.eb1.d_drt,
            ws.d_sp, p_ptr, ws.d_G1_0, ws.d_G1_1, ws.d_G1_2, ws.d_G1_3);
    } else {
        size_t a_el = 16 * 33, w_r = (DUAL ? 2 * a_el : a_el) + 64;
        size_t smem = (size_t)W * w_r * sizeof(Real) + (size_t)W * 16 * sizeof(int);
        k_tcu_s1_edge_fwd<Real, 2, DUAL><<<grid, W * 32, smem>>>(
            bm.N, bm.e1.E, ecfg, ws.d_row1, ws.eb1.d_spj,
            ws.eb1.d_ux, ws.eb1.d_uy, ws.eb1.d_uz, ws.eb1.d_B, ws.eb1.d_dB,
            ws.eb1.d_tux, ws.eb1.d_tuy, ws.eb1.d_tuz, ws.eb1.d_drt,
            ws.d_sp, p_ptr, ws.d_G1_0, ws.d_G1_1, ws.d_G1_2, ws.d_G1_3);
    }
}

template <typename Real>
static void launch_s1_edge_bwd_primal(
    TcuWorkspace<Real>& ws, const BatchDesc& bm, const TcuModelConfig& cfg, const TcuEdgeCfg& ecfg, const Real* p_ptr)
{
    constexpr int W = tcu_warps_per_cta<Real>();
    int grid = (bm.N + W - 1) / W;
    if (cfg.lmax == 3) {
        size_t smem = (size_t)W * TCU_M1_MAX * TCU_MAX_CG * sizeof(Real);
        k_tcu_s1_edge_bwd_primal<Real, 3><<<grid, W * 32, smem>>>(
            bm.N, bm.e1.E, ecfg, ws.d_row1, ws.eb1.d_col, ws.eb1.d_spj,
            ws.eb1.d_dx, ws.eb1.d_dy, ws.eb1.d_dz,
            ws.eb1.d_ux, ws.eb1.d_uy, ws.eb1.d_uz, ws.eb1.d_invr, ws.eb1.d_B, ws.eb1.d_dB,
            ws.d_sp, p_ptr, ws.d_dG1_0, ws.d_dG1_1, ws.d_dG1_2, ws.d_dG1_3, ws.d_F, ws.d_vir);
    } else {
        size_t smem = (size_t)W * TCU_M1_L2 * TCU_MAX_CG * sizeof(Real);
        k_tcu_s1_edge_bwd_primal<Real, 2><<<grid, W * 32, smem>>>(
            bm.N, bm.e1.E, ecfg, ws.d_row1, ws.eb1.d_col, ws.eb1.d_spj,
            ws.eb1.d_dx, ws.eb1.d_dy, ws.eb1.d_dz,
            ws.eb1.d_ux, ws.eb1.d_uy, ws.eb1.d_uz, ws.eb1.d_invr, ws.eb1.d_B, ws.eb1.d_dB,
            ws.d_sp, p_ptr, ws.d_dG1_0, ws.d_dG1_1, ws.d_dG1_2, ws.d_dG1_3, ws.d_F, ws.d_vir);
    }
}

template <typename Real>
static void launch_s1_dual_edge_rev(
    TcuWorkspace<Real>& ws, const BatchDesc& bm, const TcuModelConfig& cfg, const TcuEdgeCfg& ecfg, const Real* p_ptr)
{
    constexpr int W = tcu_warps_per_cta<Real>();
    int grid = (bm.N + W - 1) / W;
    int n_ez = cfg.use_ez ? (cfg.n_sp * cfg.cg_eff) : 0;
    if (cfg.lmax == 3) {
        size_t smem = ((size_t)W * 2 * TCU_M1_MAX * TCU_MAX_CG + (size_t)cfg.n_p1_pairs * 13 * TCU_NB + n_ez) * sizeof(Real);
        k_tcu_s1_dual_edge_rev<Real, 3><<<grid, W * 32, smem>>>(
            bm.N, bm.e1.E, ecfg, ws.d_row1, ws.eb1.d_spj,
            ws.eb1.d_ux, ws.eb1.d_uy, ws.eb1.d_uz, ws.eb1.d_B, ws.eb1.d_dB,
            ws.eb1.d_tux, ws.eb1.d_tuy, ws.eb1.d_tuz, ws.eb1.d_drt,
            ws.d_sp, p_ptr, ws.d_dG1_0, ws.d_dG1_1, ws.d_dG1_2, ws.d_dG1_3, ws.d_g);
    } else {
        size_t smem = ((size_t)W * 2 * TCU_M1_L2 * TCU_MAX_CG + (size_t)cfg.n_p1_pairs * 11 * TCU_NB + n_ez) * sizeof(Real);
        k_tcu_s1_dual_edge_rev<Real, 2><<<grid, W * 32, smem>>>(
            bm.N, bm.e1.E, ecfg, ws.d_row1, ws.eb1.d_spj,
            ws.eb1.d_ux, ws.eb1.d_uy, ws.eb1.d_uz, ws.eb1.d_B, ws.eb1.d_dB,
            ws.eb1.d_tux, ws.eb1.d_tuy, ws.eb1.d_tuz, ws.eb1.d_drt,
            ws.d_sp, p_ptr, ws.d_dG1_0, ws.d_dG1_1, ws.d_dG1_2, ws.d_dG1_3, ws.d_g);
    }
}

template <typename Real, int M2, int N2, bool DUAL>
static void launch_s2_edge_fwd_t(
    TcuWorkspace<Real>& ws, const BatchDesc& bm, const TcuEdgeCfg& ecfg, const Real* p_ptr)
{
    constexpr int W = tcu_warps_per_cta<Real>();
    int grid = (bm.N + W - 1) / W;
    size_t half_r = (size_t)16 * (M2 + 1 + N2 + 1);
    size_t warp_r = DUAL ? (2 * half_r) : half_r;
    size_t smem = (size_t)W * warp_r * sizeof(Real) + (size_t)W * 16 * sizeof(int);
    k_tcu_s2_edge_fwd<Real, M2, N2, DUAL><<<grid, W * 32, smem>>>(
        bm.N, bm.e2.E, ecfg, ws.d_row2, ws.eb2.d_col, ws.eb2.d_spj,
        ws.eb2.d_ux, ws.eb2.d_uy, ws.eb2.d_uz, ws.eb2.d_B, ws.eb2.d_dB,
        ws.eb2.d_tux, ws.eb2.d_tuy, ws.eb2.d_tuz, ws.eb2.d_drt,
        ws.d_sp, p_ptr, ws.d_B, ws.d_sc, ws.d_vc, ws.d_qd);
}

template <typename Real, bool DUAL>
static void launch_s2_edge_fwd(
    TcuWorkspace<Real>& ws, const BatchDesc& bm, const TcuModelConfig& cfg, const TcuEdgeCfg& ecfg, const Real* p_ptr)
{
    if (cfg.m2 == 8 && cfg.n2 == 8)        launch_s2_edge_fwd_t<Real, 8,  8,  DUAL>(ws, bm, ecfg, p_ptr);
    else if (cfg.m2 == 8 && cfg.n2 == 16)  launch_s2_edge_fwd_t<Real, 8,  16, DUAL>(ws, bm, ecfg, p_ptr);
    else if (cfg.m2 == 16 && cfg.n2 == 8)  launch_s2_edge_fwd_t<Real, 16, 8,  DUAL>(ws, bm, ecfg, p_ptr);
    else if (cfg.m2 == 16 && cfg.n2 == 16) launch_s2_edge_fwd_t<Real, 16, 16, DUAL>(ws, bm, ecfg, p_ptr);
    else if (cfg.m2 == 32 && cfg.n2 == 8)  launch_s2_edge_fwd_t<Real, 32, 8,  DUAL>(ws, bm, ecfg, p_ptr);
    else                                   launch_s2_edge_fwd_t<Real, 32, 16, DUAL>(ws, bm, ecfg, p_ptr);
}

template <typename Real, bool DUAL>
static void launch_s2_cg_scatter(
    TcuWorkspace<Real>& ws, const BatchDesc& bm, const TcuModelConfig& cfg, const TcuEdgeCfg& ecfg)
{
    constexpr int W = 4;
    int grid = (bm.N + W - 1) / W;
    if (cfg.m2 == 8 && cfg.n2 == 8)        k_tcu_s2_cg_scatter<Real, 8,  8,  DUAL><<<grid, W * 32>>>(bm.N, ecfg, ws.d_dsc, ws.d_dvc, ws.d_dqd, ws.d_dG2);
    else if (cfg.m2 == 8 && cfg.n2 == 16)  k_tcu_s2_cg_scatter<Real, 8,  16, DUAL><<<grid, W * 32>>>(bm.N, ecfg, ws.d_dsc, ws.d_dvc, ws.d_dqd, ws.d_dG2);
    else if (cfg.m2 == 16 && cfg.n2 == 8)  k_tcu_s2_cg_scatter<Real, 16, 8,  DUAL><<<grid, W * 32>>>(bm.N, ecfg, ws.d_dsc, ws.d_dvc, ws.d_dqd, ws.d_dG2);
    else if (cfg.m2 == 16 && cfg.n2 == 16) k_tcu_s2_cg_scatter<Real, 16, 16, DUAL><<<grid, W * 32>>>(bm.N, ecfg, ws.d_dsc, ws.d_dvc, ws.d_dqd, ws.d_dG2);
    else if (cfg.m2 == 32 && cfg.n2 == 8)  k_tcu_s2_cg_scatter<Real, 32, 8,  DUAL><<<grid, W * 32>>>(bm.N, ecfg, ws.d_dsc, ws.d_dvc, ws.d_dqd, ws.d_dG2);
    else                                   k_tcu_s2_cg_scatter<Real, 32, 16, DUAL><<<grid, W * 32>>>(bm.N, ecfg, ws.d_dsc, ws.d_dvc, ws.d_dqd, ws.d_dG2);
}

template <typename Real, int M2, int N2>
static void launch_s2_edge_bwd_t(
    TcuWorkspace<Real>& ws, const BatchDesc& bm, const TcuEdgeCfg& ecfg, const Real* p_ptr)
{
    constexpr int W = tcu_warps_per_cta<Real>();
    int grid = (bm.N + W - 1) / W;
    size_t smem = (size_t)W * M2 * (N2 + 1) * sizeof(Real);
    k_tcu_s2_edge_bwd_primal<Real, M2, N2><<<grid, W * 32, smem>>>(
        bm.N, bm.e2.E, ecfg, ws.d_row2, ws.eb2.d_col, ws.eb2.d_spj,
        ws.eb2.d_dx, ws.eb2.d_dy, ws.eb2.d_dz,
        ws.eb2.d_ux, ws.eb2.d_uy, ws.eb2.d_uz, ws.eb2.d_invr, ws.eb2.d_B, ws.eb2.d_dB,
        ws.d_sp, p_ptr, ws.d_B, ws.d_dG2, ws.d_dB, ws.d_F, ws.d_vir);
}

template <typename Real>
static void launch_s2_edge_bwd_primal(
    TcuWorkspace<Real>& ws, const BatchDesc& bm, const TcuModelConfig& cfg, const TcuEdgeCfg& ecfg, const Real* p_ptr)
{
    if (cfg.m2 == 8 && cfg.n2 == 8)        launch_s2_edge_bwd_t<Real, 8,  8 >(ws, bm, ecfg, p_ptr);
    else if (cfg.m2 == 8 && cfg.n2 == 16)  launch_s2_edge_bwd_t<Real, 8,  16>(ws, bm, ecfg, p_ptr);
    else if (cfg.m2 == 16 && cfg.n2 == 8)  launch_s2_edge_bwd_t<Real, 16, 8 >(ws, bm, ecfg, p_ptr);
    else if (cfg.m2 == 16 && cfg.n2 == 16) launch_s2_edge_bwd_t<Real, 16, 16>(ws, bm, ecfg, p_ptr);
    else if (cfg.m2 == 32 && cfg.n2 == 8)  launch_s2_edge_bwd_t<Real, 32, 8 >(ws, bm, ecfg, p_ptr);
    else                                   launch_s2_edge_bwd_t<Real, 32, 16>(ws, bm, ecfg, p_ptr);
}

template <typename Real, int M2, int N2>
static void launch_s2_dual_rev_t(
    TcuWorkspace<Real>& ws, const BatchDesc& bm, const TcuEdgeCfg& ecfg, const Real* p_ptr)
{
    constexpr int W = tcu_warps_per_cta<Real>();
    constexpr int RTOT = TcuM2Traits<M2>::RTOT;
    int grid = (bm.N + W - 1) / W;
    size_t smem = ((size_t)W * 2 * M2 * (N2 + 1) + (size_t)ecfg.n_p2_pairs * RTOT * TCU_NB) * sizeof(Real);
    k_tcu_s2_dual_edge_rev<Real, M2, N2><<<grid, W * 32, smem>>>(
        bm.N, bm.e2.E, ecfg, ws.d_row2, ws.eb2.d_col, ws.eb2.d_spj,
        ws.eb2.d_ux, ws.eb2.d_uy, ws.eb2.d_uz, ws.eb2.d_B, ws.eb2.d_dB,
        ws.eb2.d_tux, ws.eb2.d_tuy, ws.eb2.d_tuz, ws.eb2.d_drt,
        ws.d_sp, p_ptr, ws.d_B, ws.d_dG2, ws.d_dB, ws.d_g);
}

template <typename Real>
static void launch_s2_dual_edge_rev(
    TcuWorkspace<Real>& ws, const BatchDesc& bm, const TcuModelConfig& cfg, const TcuEdgeCfg& ecfg, const Real* p_ptr)
{
    if (cfg.m2 == 8 && cfg.n2 == 8)        launch_s2_dual_rev_t<Real, 8,  8 >(ws, bm, ecfg, p_ptr);
    else if (cfg.m2 == 8 && cfg.n2 == 16)  launch_s2_dual_rev_t<Real, 8,  16>(ws, bm, ecfg, p_ptr);
    else if (cfg.m2 == 16 && cfg.n2 == 8)  launch_s2_dual_rev_t<Real, 16, 8 >(ws, bm, ecfg, p_ptr);
    else if (cfg.m2 == 16 && cfg.n2 == 16) launch_s2_dual_rev_t<Real, 16, 16>(ws, bm, ecfg, p_ptr);
    else if (cfg.m2 == 32 && cfg.n2 == 8)  launch_s2_dual_rev_t<Real, 32, 8 >(ws, bm, ecfg, p_ptr);
    else                                   launch_s2_dual_rev_t<Real, 32, 16>(ws, bm, ecfg, p_ptr);
}

// Long-branch edge view (own compact list csrl, or alias of e2 / ep when the cutoffs coincide)
template <typename Real>
struct TcuLongView {
    int E = 0;
    const int* row = nullptr;
    const EdgeBatchBuf<Real>* eb = nullptr;
};

template <typename Real>
static TcuLongView<Real> long_view(const TcuWorkspace<Real>& ws, const BatchDesc& bm, const TcuModelConfig& cfg) {
    TcuLongView<Real> v;
    switch (tcu_long_src(cfg)) {
        case 1: v.E = bm.el.E; v.row = ws.d_rowl; v.eb = &ws.ebl; break;
        case 2: v.E = bm.e2.E; v.row = ws.d_row2; v.eb = &ws.eb2; break;
        case 3: v.E = bm.ep.E; v.row = ws.d_rowp; v.eb = &ws.ebp; break;
        default: break;
    }
    return v;
}

constexpr int TCU_LONG_WARPS = 4;      // fwd / primal bwd warps per CTA
constexpr int TCU_LONG_REV_WARPS = 8;  // dual rev warps per CTA (amortizes CTA-SMEM grad flush)

// Long-branch forward: G_long (raw) + standardized append to in1 (+ optional in1 raw dump)
template <typename Real, bool DUAL>
static void run_long_fwd_s1(
    TcuWorkspace<Real>& ws, const BatchDesc& bm, const TcuModelConfig& cfg, const TcuEdgeCfg& ecfg,
    const Real* p_ptr, Real* in1_raw_dump)
{
    const int N = bm.N, nq = cfg.n_long;
    if (nq <= 0 || N <= 0) return;
    TcuLongView<Real> lv = long_view(ws, bm, cfg);
    if (lv.E > 0) {
        k_tcu_long_fwd<Real, DUAL><<<(N + TCU_LONG_WARPS - 1) / TCU_LONG_WARPS, TCU_LONG_WARPS * 32>>>(
            N, lv.E, ecfg, lv.row, lv.eb->d_spj, lv.eb->d_B, lv.eb->d_dB, lv.eb->d_drt,
            ws.d_sp, p_ptr, ws.d_Glong);
    } else {
        CUDA_CHECK(cudaMemset(ws.d_Glong, 0, (size_t)(DUAL ? 2 : 1) * N * nq * sizeof(Real)));
    }
    k_tcu_long_emit<Real, DUAL><<<(N * nq + 127) / 128, 128>>>(N, 1, cfg, ws.d_Glong, ws.d_in1, in1_raw_dump);
}

// Long-branch primal backward: dG_long_tot (in1 + in2 paths) -> exact radial F / virial
template <typename Real>
static void run_long_bwd_primal(
    TcuWorkspace<Real>& ws, const BatchDesc& bm, const TcuModelConfig& cfg, const TcuEdgeCfg& ecfg, const Real* p_ptr)
{
    const int N = bm.N, nq = cfg.n_long;
    if (nq <= 0 || N <= 0) return;
    TcuLongView<Real> lv = long_view(ws, bm, cfg);
    if (lv.E <= 0) return;
    k_tcu_long_collect_adj<Real, false><<<(N * nq + 127) / 128, 128>>>(
        N, cfg, ws.d_sp, p_ptr, ws.d_din1, ws.d_ds2x, ws.d_sw, (const Real*)nullptr, ws.d_dGlong);
    k_tcu_long_bwd_primal<Real><<<(N + TCU_LONG_WARPS - 1) / TCU_LONG_WARPS, TCU_LONG_WARPS * 32>>>(
        N, lv.E, ecfg, lv.row, lv.eb->d_col, lv.eb->d_spj,
        lv.eb->d_dx, lv.eb->d_dy, lv.eb->d_dz, lv.eb->d_ux, lv.eb->d_uy, lv.eb->d_uz, lv.eb->d_dB,
        ws.d_sp, p_ptr, ws.d_dGlong, ws.d_F, ws.d_vir);
}

// Long-branch dual reverse: stacked dG_long -> CTA-SMEM g_Wrad_long + g_ez
template <typename Real>
static void run_long_dual_rev(
    TcuWorkspace<Real>& ws, const BatchDesc& bm, const TcuModelConfig& cfg, const TcuEdgeCfg& ecfg,
    const Real* p_ptr, const Real* aE2_v, const Real* aE2_d)
{
    const int N = bm.N, nq = cfg.n_long;
    if (nq <= 0 || N <= 0) return;
    TcuLongView<Real> lv = long_view(ws, bm, cfg);
    if (lv.E <= 0) return;
    k_tcu_long_collect_adj<Real, true><<<(N * nq + 127) / 128, 128>>>(
        N, cfg, ws.d_sp, p_ptr, ws.d_din1, ws.d_ds2x, aE2_v, aE2_d, ws.d_dGlong);
    const int n_ez = cfg.use_ez ? (cfg.n_sp * cfg.cg_eff) : 0;
    size_t smem = ((size_t)cfg.n_sym_pairs * TCU_R_LONG * TCU_NB + n_ez) * sizeof(Real);
    k_tcu_long_dual_rev<Real><<<(N + TCU_LONG_REV_WARPS - 1) / TCU_LONG_REV_WARPS, TCU_LONG_REV_WARPS * 32, smem>>>(
        N, lv.E, ecfg, lv.row, lv.eb->d_spj, lv.eb->d_B, lv.eb->d_dB, lv.eb->d_drt,
        ws.d_sp, p_ptr, ws.d_dGlong, ws.d_g);
}

// Gather batch atoms & precompute edge bases ONCE per batch (reused by primal fwd/bwd + dual fwd/rev!)
template <typename Real>
static void gather_and_precomp_batch(
    TcuWorkspace<Real>& ws, const GpuDataset<Real>& ds, const BatchDesc& bm,
    const TcuModelConfig& cfg, const TcuEdgeCfg& ecfg)
{
    ws.ensure(bm, cfg);
    CUDA_CHECK(cudaMemcpy(ws.d_bmeta, &bm, sizeof(BatchDesc), cudaMemcpyHostToDevice));
    const int sep_pair = ds.sep_pair ? 1 : 0;
    const int long_src = tcu_long_src(cfg);
    const int own_long = (long_src == 1) ? 1 : 0;

    k_tcu_gather_batch_atoms<Real><<<(bm.N + 127) / 128, 128>>>(
        ws.d_bmeta, sep_pair, own_long, ds.d_Fref, ds.e1.d_row, ds.e2.d_row, ds.ep.d_row, ds.ez.d_row, ds.el.d_row,
        ws.d_sp, ws.d_af, ws.d_bFref, ws.d_row1, ws.d_row2, ws.d_rowp, ws.d_rowz, ws.d_rowl);

    if (bm.e1.E > 0) {
        k_tcu_gather_precomp_edges<Real><<<(bm.e1.E + 127) / 128, 128>>>(
            ws.d_bmeta, 0, TCU_NB, (Real)(1.0 / cfg.rc1), (Real)cfg.warp1, ecfg,
            ds.d_sp, ds.e1.d_ei, ds.e1.d_col, ds.e1.d_dx, ds.e1.d_dy, ds.e1.d_dz,
            ws.eb1.d_col, ws.eb1.d_ei, ws.eb1.d_ef, ws.eb1.d_spj,
            ws.eb1.d_dx, ws.eb1.d_dy, ws.eb1.d_dz,
            ws.eb1.d_ux, ws.eb1.d_uy, ws.eb1.d_uz, ws.eb1.d_invr, ws.eb1.d_B, ws.eb1.d_dB);
    }
    if (bm.e2.E > 0) {
        int nb2 = (!ds.sep_pair && cfg.pair_p > TCU_NB) ? cfg.pair_p : TCU_NB;
        k_tcu_gather_precomp_edges<Real><<<(bm.e2.E + 127) / 128, 128>>>(
            ws.d_bmeta, 1, nb2, (Real)(1.0 / cfg.rc2), (Real)cfg.warp2, ecfg,
            ds.d_sp, ds.e2.d_ei, ds.e2.d_col, ds.e2.d_dx, ds.e2.d_dy, ds.e2.d_dz,
            ws.eb2.d_col, ws.eb2.d_ei, ws.eb2.d_ef, ws.eb2.d_spj,
            ws.eb2.d_dx, ws.eb2.d_dy, ws.eb2.d_dz,
            ws.eb2.d_ux, ws.eb2.d_uy, ws.eb2.d_uz, ws.eb2.d_invr, ws.eb2.d_B, ws.eb2.d_dB);
    }
    if (ds.sep_pair && bm.ep.E > 0) {
        int nbp = (cfg.pair_p > 0) ? cfg.pair_p : 0;
        if (long_src == 3) nbp = std::max(nbp, TCU_NB); // long branch aliases ep: needs >= 12 basis rows + u
        k_tcu_gather_precomp_edges<Real><<<(bm.ep.E + 127) / 128, 128>>>(
            ws.d_bmeta, 2, nbp, (Real)(1.0 / cfg.rc_pair), (Real)cfg.warp2, ecfg,
            ds.d_sp, ds.ep.d_ei, ds.ep.d_col, ds.ep.d_dx, ds.ep.d_dy, ds.ep.d_dz,
            ws.ebp.d_col, ws.ebp.d_ei, ws.ebp.d_ef, ws.ebp.d_spj,
            ws.ebp.d_dx, ws.ebp.d_dy, ws.ebp.d_dz,
            ws.ebp.d_ux, ws.ebp.d_uy, ws.ebp.d_uz, ws.ebp.d_invr, ws.ebp.d_B, ws.ebp.d_dB);
    }
    if (bm.ez.E > 0) {
        k_tcu_gather_precomp_edges<Real><<<(bm.ez.E + 127) / 128, 128>>>(
            ws.d_bmeta, 3, 0, (Real)0, (Real)0, ecfg,
            ds.d_sp, ds.ez.d_ei, ds.ez.d_col, ds.ez.d_dx, ds.ez.d_dy, ds.ez.d_dz,
            ws.ebz.d_col, ws.ebz.d_ei, ws.ebz.d_ef, ws.ebz.d_spj,
            ws.ebz.d_dx, ws.ebz.d_dy, ws.ebz.d_dz,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    }
    if (own_long && bm.el.E > 0) {
        k_tcu_gather_precomp_edges<Real><<<(bm.el.E + 127) / 128, 128>>>(
            ws.d_bmeta, 4, TCU_NB, (Real)(1.0 / cfg.rc_long), (Real)cfg.warp2, ecfg,
            ds.d_sp, ds.el.d_ei, ds.el.d_col, ds.el.d_dx, ds.el.d_dy, ds.el.d_dz,
            ws.ebl.d_col, ws.ebl.d_ei, ws.ebl.d_ef, ws.ebl.d_spj,
            ws.ebl.d_dx, ws.ebl.d_dy, ws.ebl.d_dz,
            ws.ebl.d_ux, ws.ebl.d_uy, ws.ebl.d_uz, ws.ebl.d_invr, ws.ebl.d_B, ws.ebl.d_dB);
    }
}

// Stage-1 Forward (Primal or Dual) using cuBLAS + Warp-Tile Edge Kernel
template <typename Real, bool DUAL>
static void run_s1_fwd(
    TcuWorkspace<Real>& ws, const BatchDesc& bm, const TcuModelConfig& cfg, const TcuEdgeCfg& ecfg,
    const Real* p_ptr, Real* in1_raw_dump = nullptr, bool stop_at_in1 = false)
{
    const int N = bm.N, cg = cfg.cg_eff;
    const int nv_in = TCU_R1_1 * cg, nq_in = TCU_R1_2 * cg, no_in = TCU_R1_3 * cg;
    const int bN128 = (N + 127) / 128;

    // 1. Warp-per-atom Stage-1 edge sweep -> G1_0, G1_1, G1_2, G1_3
    launch_s1_edge_fwd<Real, DUAL>(ws, bm, cfg, ecfg, p_ptr);

    // 2. cuBLAS linear projections Pv1, Pq1, Po1 (contiguous species slices!)
    for (int s = 0; s < cfg.n_sp; ++s) {
        int ns = bm.sp_cnt[s];
        if (ns == 0) continue;
        int s0 = bm.sp_off[s];
        if constexpr (!DUAL) {
            gemm_rm<Real>(ws.cb, false, false, 3 * ns, TCU_KV1, nv_in, (Real)1,
                          ws.d_G1_1 + (size_t)(3 * s0) * nv_in, nv_in,
                          p_ptr + cfg.off.Pv1 + s * nv_in * TCU_KV1, TCU_KV1, (Real)0,
                          ws.d_V1 + (size_t)(3 * s0) * TCU_KV1, TCU_KV1);
        } else {
            gemm_rm_dual<Real>(ws.cb, false, false, 3 * ns, TCU_KV1, nv_in, (Real)1,
                               ws.d_G1_1 + (size_t)(3 * s0) * nv_in, nv_in, (long long)(3 * N) * nv_in,
                               p_ptr + cfg.off.Pv1 + s * nv_in * TCU_KV1, TCU_KV1, (Real)0,
                               ws.d_V1 + (size_t)(3 * s0) * TCU_KV1, TCU_KV1, (long long)(3 * N) * TCU_KV1);
        }
        if (cfg.mask_l2_of(s)) {
            if constexpr (!DUAL) {
                gemm_rm<Real>(ws.cb, false, false, 5 * ns, TCU_KQ1, nq_in, (Real)1,
                              ws.d_G1_2 + (size_t)(5 * s0) * nq_in, nq_in,
                              p_ptr + cfg.off.Pq1 + s * nq_in * TCU_KQ1, TCU_KQ1, (Real)0,
                              ws.d_Q1 + (size_t)(5 * s0) * TCU_KQ1, TCU_KQ1);
                if (cfg.lmax == 3) {
                    gemm_rm<Real>(ws.cb, false, false, 7 * ns, TCU_KO1, no_in, (Real)1,
                                  ws.d_G1_3 + (size_t)(7 * s0) * no_in, no_in,
                                  p_ptr + cfg.off.Po1 + s * no_in * TCU_KO1, TCU_KO1, (Real)0,
                                  ws.d_O1 + (size_t)(7 * s0) * TCU_KO1, TCU_KO1);
                }
            } else {
                gemm_rm_dual<Real>(ws.cb, false, false, 5 * ns, TCU_KQ1, nq_in, (Real)1,
                                   ws.d_G1_2 + (size_t)(5 * s0) * nq_in, nq_in, (long long)(5 * N) * nq_in,
                                   p_ptr + cfg.off.Pq1 + s * nq_in * TCU_KQ1, TCU_KQ1, (Real)0,
                                   ws.d_Q1 + (size_t)(5 * s0) * TCU_KQ1, TCU_KQ1, (long long)(5 * N) * TCU_KQ1);
                if (cfg.lmax == 3) {
                    gemm_rm_dual<Real>(ws.cb, false, false, 7 * ns, TCU_KO1, no_in, (Real)1,
                                       ws.d_G1_3 + (size_t)(7 * s0) * no_in, no_in, (long long)(7 * N) * no_in,
                                       p_ptr + cfg.off.Po1 + s * no_in * TCU_KO1, TCU_KO1, (Real)0,
                                       ws.d_O1 + (size_t)(7 * s0) * TCU_KO1, TCU_KO1, (long long)(7 * N) * TCU_KO1);
                }
            }
        } else {
            // Zero Q1 (and O1) for sr_lmax1-masked species slice
            CUDA_CHECK(cudaMemset(ws.d_Q1 + (size_t)(5 * s0) * TCU_KQ1, 0, (size_t)(5 * ns) * TCU_KQ1 * sizeof(Real)));
            if constexpr (DUAL)
                CUDA_CHECK(cudaMemset(ws.d_Q1 + (size_t)(5 * N + 5 * s0) * TCU_KQ1, 0, (size_t)(5 * ns) * TCU_KQ1 * sizeof(Real)));
            if (cfg.lmax == 3) {
                CUDA_CHECK(cudaMemset(ws.d_O1 + (size_t)(7 * s0) * TCU_KO1, 0, (size_t)(7 * ns) * TCU_KO1 * sizeof(Real)));
                if constexpr (DUAL)
                    CUDA_CHECK(cudaMemset(ws.d_O1 + (size_t)(7 * N + 7 * s0) * TCU_KO1, 0, (size_t)(7 * ns) * TCU_KO1 * sizeof(Real)));
            }
        }
    }

    // 3. Stage-1 O(3) invariants + standardization -> in1_n
    if (cfg.lmax == 3)
        k_tcu_s1_inv_fwd<Real, 3, DUAL><<<bN128, 128>>>(N, cfg, ws.d_G1_0, ws.d_V1, ws.d_Q1, ws.d_O1, ws.d_in1, in1_raw_dump);
    else
        k_tcu_s1_inv_fwd<Real, 2, DUAL><<<bN128, 128>>>(N, cfg, ws.d_G1_0, ws.d_V1, ws.d_Q1, ws.d_O1, ws.d_in1, in1_raw_dump);
    // 3b. Two-scale long branch -> G_long appended to in1 tail (and later to in2 tail in run_s2_cg_and_inv_fwd)
    if (cfg.r_long > 0) run_long_fwd_s1<Real, DUAL>(ws, bm, cfg, ecfg, p_ptr, in1_raw_dump);
    if (stop_at_in1) return;

    // 4. Stage-1 MLP Layer 1: pre1 = in1_n @ W1_1 -> SiLU(+b1_1) -> H1
    for (int s = 0; s < cfg.n_sp; ++s) {
        int ns = bm.sp_cnt[s]; if (ns == 0) continue;
        int s0 = bm.sp_off[s];
        if constexpr (!DUAL) {
            gemm_rm<Real>(ws.cb, false, false, ns, cfg.h1, cfg.s1_in, (Real)1,
                          ws.d_in1 + (size_t)s0 * cfg.s1_in, cfg.s1_in,
                          p_ptr + cfg.off.W1_1 + s * cfg.s1_in * cfg.h1, cfg.h1, (Real)0,
                          ws.d_pre1 + (size_t)s0 * cfg.h1, cfg.h1);
        } else {
            gemm_rm_dual<Real>(ws.cb, false, false, ns, cfg.h1, cfg.s1_in, (Real)1,
                               ws.d_in1 + (size_t)s0 * cfg.s1_in, cfg.s1_in, (long long)N * cfg.s1_in,
                               p_ptr + cfg.off.W1_1 + s * cfg.s1_in * cfg.h1, cfg.h1, (Real)0,
                               ws.d_pre1 + (size_t)s0 * cfg.h1, cfg.h1, (long long)N * cfg.h1);
        }
    }
    k_tcu_s1_silu_fwd<Real, DUAL><<<(N * cfg.h1 + 127) / 128, 128>>>(N, cfg.h1, ws.d_sp, p_ptr + cfg.off.b1_1, ws.d_pre1, ws.d_H1);

    // 5. Stage-1 MLP Layer 2: z1 = H1 @ W1_2 -> (+b1_2) + Equivariant Sender Packet -> E1, Braw, B
    for (int s = 0; s < cfg.n_sp; ++s) {
        int ns = bm.sp_cnt[s]; if (ns == 0) continue;
        int s0 = bm.sp_off[s];
        if constexpr (!DUAL) {
            gemm_rm<Real>(ws.cb, false, false, ns, cfg.s1_out, cfg.h1, (Real)1,
                          ws.d_H1 + (size_t)s0 * cfg.h1, cfg.h1,
                          p_ptr + cfg.off.W1_2 + s * cfg.h1 * cfg.s1_out, cfg.s1_out, (Real)0,
                          ws.d_z1 + (size_t)s0 * cfg.s1_out, cfg.s1_out);
        } else {
            gemm_rm_dual<Real>(ws.cb, false, false, ns, cfg.s1_out, cfg.h1, (Real)1,
                               ws.d_H1 + (size_t)s0 * cfg.h1, cfg.h1, (long long)N * cfg.h1,
                               p_ptr + cfg.off.W1_2 + s * cfg.h1 * cfg.s1_out, cfg.s1_out, (Real)0,
                               ws.d_z1 + (size_t)s0 * cfg.s1_out, cfg.s1_out, (long long)N * cfg.s1_out);
        }
    }
    k_tcu_s1_pkt_fwd<Real, DUAL><<<bN128, 128>>>(N, cfg, ws.d_sp, p_ptr + cfg.off.b1_2, ws.d_V1, ws.d_Q1,
                                                 ws.d_z1, ws.d_E1, ws.d_Braw, ws.d_B);
}

// Stage-2 Forward up through s2_x (Primal or Dual)
template <typename Real, bool DUAL>
static void run_s2_cg_and_inv_fwd(
    TcuWorkspace<Real>& ws, const BatchDesc& bm, const TcuModelConfig& cfg, const TcuEdgeCfg& ecfg,
    const Real* p_ptr, Real* in2_raw_dump = nullptr)
{
    const int N = bm.N;
    const int bN128 = (N + 127) / 128;

    // 1. Warp-per-atom Stage-2 edge sweep + direct CG block extraction (ZERO G2 DRAM write!)
    launch_s2_edge_fwd<Real, DUAL>(ws, bm, cfg, ecfg, p_ptr);

    // 2. cuBLAS CG projections C0, C1, C2 -> Y0, Y1, Y2
    auto run_c_proj = [&](int n_c_sp, int mult, int K_in, int N_out, int off_C, const Real* X, Real* Y) {
        if (N_out <= 0) return;
        if (n_c_sp == 1) {
            if constexpr (!DUAL) {
                gemm_rm<Real>(ws.cb, false, false, mult * N, N_out, K_in, (Real)1,
                              X, K_in, p_ptr + off_C, N_out, (Real)0, Y, N_out);
            } else {
                gemm_rm_dual<Real>(ws.cb, false, false, mult * N, N_out, K_in, (Real)1,
                                   X, K_in, (long long)(mult * N) * K_in,
                                   p_ptr + off_C, N_out, (Real)0, Y, N_out, (long long)(mult * N) * N_out);
            }
        } else {
            for (int s = 0; s < cfg.n_sp; ++s) {
                int ns = bm.sp_cnt[s]; if (ns == 0) continue;
                int s0 = bm.sp_off[s];
                if constexpr (!DUAL) {
                    gemm_rm<Real>(ws.cb, false, false, mult * ns, N_out, K_in, (Real)1,
                                  X + (size_t)(mult * s0) * K_in, K_in,
                                  p_ptr + off_C + s * K_in * N_out, N_out, (Real)0,
                                  Y + (size_t)(mult * s0) * N_out, N_out);
                } else {
                    gemm_rm_dual<Real>(ws.cb, false, false, mult * ns, N_out, K_in, (Real)1,
                                       X + (size_t)(mult * s0) * K_in, K_in, (long long)(mult * N) * K_in,
                                       p_ptr + off_C + s * K_in * N_out, N_out, (Real)0,
                                       Y + (size_t)(mult * s0) * N_out, N_out, (long long)(mult * N) * N_out);
                }
            }
        }
    };
    run_c_proj(cfg.n_c_sp, 1, cfg.n_cg_sc, cfg.dy0, cfg.off.C0, ws.d_sc, ws.d_Y0);
    run_c_proj(cfg.n_c_sp, 3, cfg.n_cg_vc, cfg.dy1, cfg.off.C1, ws.d_vc, ws.d_Y1);
    run_c_proj(cfg.n_c_sp, 5, cfg.n_cg_qd, cfg.dy2, cfg.off.C2, ws.d_qd, ws.d_Y2);

    // 3. Stage-2 O(3) invariants + standardization + optional H1 skip concat -> s2_x
    k_tcu_s2_inv_fwd<Real, DUAL><<<bN128, 128>>>(N, cfg, ws.d_Y0, ws.d_Y1, ws.d_Y2, ws.d_B, ws.d_H1, ws.d_s2x, in2_raw_dump);
    // 4. Two-scale long branch -> G_long appended to in2 tail (standardized by mu2/istd2)
    if (cfg.r_long > 0 && N > 0)
        k_tcu_long_emit<Real, DUAL><<<(N * cfg.n_long + 127) / 128, 128>>>(N, 2, cfg, ws.d_Glong, ws.d_s2x, in2_raw_dump);
}

// Complete Gather + Primal E/F/Virial Pass
template <typename Real>
static void gather_and_primal_efs(
    TcuWorkspace<Real>& ws, const GpuDataset<Real>& ds, const BatchDesc& bm,
    const TcuModelConfig& cfg, const Real* p_ptr)
{
    const TcuEdgeCfg ecfg = TcuEdgeCfg::from(cfg);
    const int N = bm.N;
    const int bN128 = (N + 127) / 128;

    // 1. Gather batch atoms & precompute edge bases ONCE
    gather_and_precomp_batch(ws, ds, bm, cfg, ecfg);

    // 2. ZBL eval + pair_p + optional post-training pcal
    CUDA_CHECK(cudaMemset(ws.d_F, 0, 3 * (size_t)N * sizeof(Real)));
    k_tcu_zbl_eval<Real><<<bN128, 128>>>(
        N, bm.ez.E, ecfg, ws.d_rowz, ws.ebz.d_col, ws.ebz.d_spj,
        ws.ebz.d_dx, ws.ebz.d_dy, ws.ebz.d_dz, ws.d_sp,
        ws.d_Ezbl, ws.d_sw, ws.d_dsw_fac, ws.d_F, ws.d_vir);

    const bool sep_p = ds.sep_pair;
    const int Ep = sep_p ? bm.ep.E : bm.e2.E;
    const int* row_p = sep_p ? ws.d_rowp : ws.d_row2;
    const EdgeBatchBuf<Real>& ebp = sep_p ? ws.ebp : ws.eb2;

    Real* epair_ptr = nullptr;
    if (cfg.pair_p > 0) {
        epair_ptr = ws.d_epair;
        constexpr int W = 4;
        k_tcu_pair_p_primal<Real><<<(N + W - 1) / W, W * 32>>>(
            N, Ep, ecfg, row_p, ebp.d_col, ebp.d_spj,
            ebp.d_dx, ebp.d_dy, ebp.d_dz, ebp.d_ux, ebp.d_uy, ebp.d_uz, ebp.d_B, ebp.d_dB,
            ws.d_sp, ws.d_sw, p_ptr, ws.d_epair, ws.d_F, ws.d_vir);
    } else if (g_host_has_pcal) {
        epair_ptr = ws.d_epair;
        CUDA_CHECK(cudaMemset(ws.d_epair, 0, (size_t)N * sizeof(Real)));
    }
    if (g_host_has_pcal) {
        k_tcu_pcal_eval<Real><<<bN128, 128>>>(
            N, ecfg, row_p, ebp.d_col, ebp.d_spj, ebp.d_dx, ebp.d_dy, ebp.d_dz,
            ws.d_sp, ws.d_sw, ws.d_epair, ws.d_F, ws.d_vir);
    }

    // 3. Stage-1 Primal Forward
    run_s1_fwd<Real, false>(ws, bm, cfg, ecfg, p_ptr);

    // 4. Stage-2 Primal Forward (CG + Invariants + W2_1 + Head)
    run_s2_cg_and_inv_fwd<Real, false>(ws, bm, cfg, ecfg, p_ptr);
    for (int s = 0; s < cfg.n_sp; ++s) {
        int ns = bm.sp_cnt[s]; if (ns == 0) continue;
        int s0 = bm.sp_off[s];
        gemm_rm<Real>(ws.cb, false, false, ns, cfg.h2, cfg.s2_mlp_in, (Real)1,
                      ws.d_s2x + (size_t)s0 * cfg.s2_mlp_in, cfg.s2_mlp_in,
                      p_ptr + cfg.off.W2_1 + s * cfg.s2_mlp_in * cfg.h2, cfg.h2, (Real)0,
                      ws.d_pre2 + (size_t)s0 * cfg.h2, cfg.h2);
    }
    k_tcu_s2_head_primal<Real><<<bN128, 128>>>(
        N, cfg, ws.d_sp, p_ptr, ws.d_pre2, ws.d_s2x, ws.d_E1, epair_ptr,
        ws.d_Ezbl, ws.d_sw, ws.d_Eml, ws.d_Eatom, ws.d_dpre2);

    // 5. ZBL switch derivative force (only if Ez > 0)
    if (cfg.zbl_on && bm.ez.E > 0) {
        k_tcu_zbl_sw_bwd<Real><<<(bm.ez.E + 127) / 128, 128>>>(
            bm.ez.E, ecfg, ws.ebz.d_ei, ws.ebz.d_col, ws.ebz.d_spj,
            ws.ebz.d_dx, ws.ebz.d_dy, ws.ebz.d_dz, ws.d_sp,
            ws.d_Eml, ws.d_dsw_fac, ws.d_F, ws.d_vir);
    }

    // 6. Stage-2 Primal Backward (W2_1^T -> inv_bwd -> C0/C1/C2^T -> cg_scatter -> edge_bwd)
    for (int s = 0; s < cfg.n_sp; ++s) {
        int ns = bm.sp_cnt[s]; if (ns == 0) continue;
        int s0 = bm.sp_off[s];
        gemm_rm<Real>(ws.cb, false, true, ns, cfg.s2_mlp_in, cfg.h2, (Real)1,
                      ws.d_dpre2 + (size_t)s0 * cfg.h2, cfg.h2,
                      p_ptr + cfg.off.W2_1 + s * cfg.s2_mlp_in * cfg.h2, cfg.h2, (Real)0,
                      ws.d_ds2x + (size_t)s0 * cfg.s2_mlp_in, cfg.s2_mlp_in);
    }
    k_tcu_s2_inv_bwd<Real, false><<<bN128, 128>>>(
        N, cfg, ws.d_sp, p_ptr, ws.d_Y1, ws.d_Y2, ws.d_B, ws.d_ds2x, ws.d_sw, (const Real*)nullptr,
        ws.d_dY0, ws.d_dY1, ws.d_dY2, ws.d_dB);

    auto run_c_bwd_primal = [&](int n_c_sp, int mult, int K_in, int N_out, int off_C, const Real* dY, Real* dX) {
        if (N_out <= 0) return;
        if (n_c_sp == 1) {
            gemm_rm<Real>(ws.cb, false, true, mult * N, K_in, N_out, (Real)1,
                          dY, N_out, p_ptr + off_C, N_out, (Real)0, dX, K_in);
        } else {
            for (int s = 0; s < cfg.n_sp; ++s) {
                int ns = bm.sp_cnt[s]; if (ns == 0) continue;
                int s0 = bm.sp_off[s];
                gemm_rm<Real>(ws.cb, false, true, mult * ns, K_in, N_out, (Real)1,
                              dY + (size_t)(mult * s0) * N_out, N_out,
                              p_ptr + off_C + s * K_in * N_out, N_out, (Real)0,
                              dX + (size_t)(mult * s0) * K_in, K_in);
            }
        }
    };
    run_c_bwd_primal(cfg.n_c_sp, 1, cfg.n_cg_sc, cfg.dy0, cfg.off.C0, ws.d_dY0, ws.d_dsc);
    run_c_bwd_primal(cfg.n_c_sp, 3, cfg.n_cg_vc, cfg.dy1, cfg.off.C1, ws.d_dY1, ws.d_dvc);
    run_c_bwd_primal(cfg.n_c_sp, 5, cfg.n_cg_qd, cfg.dy2, cfg.off.C2, ws.d_dY2, ws.d_dqd);

    launch_s2_cg_scatter<Real, false>(ws, bm, cfg, ecfg);
    if (bm.e2.E > 0) launch_s2_edge_bwd_primal<Real>(ws, bm, cfg, ecfg, p_ptr);

    // 7. Stage-1 Primal Backward (pkt_bwd -> W1_2^T -> silu_bwd -> W1_1^T -> inv_bwd -> Pv1/Pq1/Po1^T -> edge_bwd)
    k_tcu_s1_pkt_bwd<Real, false><<<bN128, 128>>>(
        N, cfg, ws.d_V1, ws.d_Q1, ws.d_z1, ws.d_Braw, ws.d_sw, (const Real*)nullptr,
        ws.d_dB, ws.d_dz1, ws.d_dV1, ws.d_dQ1);

    for (int s = 0; s < cfg.n_sp; ++s) {
        int ns = bm.sp_cnt[s]; if (ns == 0) continue;
        int s0 = bm.sp_off[s];
        gemm_rm<Real>(ws.cb, false, true, ns, cfg.h1, cfg.s1_out, (Real)1,
                      ws.d_dz1 + (size_t)s0 * cfg.s1_out, cfg.s1_out,
                      p_ptr + cfg.off.W1_2 + s * cfg.h1 * cfg.s1_out, cfg.s1_out, (Real)0,
                      ws.d_dH1 + (size_t)s0 * cfg.h1, cfg.h1);
    }
    k_tcu_s1_silu_bwd<Real, false><<<(N * cfg.h1 + 127) / 128, 128>>>(
        N, cfg.h1, cfg.h1_skip, cfg.s2_mlp_in, ws.d_pre1, ws.d_dH1, ws.d_ds2x, ws.d_dpre1);

    for (int s = 0; s < cfg.n_sp; ++s) {
        int ns = bm.sp_cnt[s]; if (ns == 0) continue;
        int s0 = bm.sp_off[s];
        gemm_rm<Real>(ws.cb, false, true, ns, cfg.s1_in, cfg.h1, (Real)1,
                      ws.d_dpre1 + (size_t)s0 * cfg.h1, cfg.h1,
                      p_ptr + cfg.off.W1_1 + s * cfg.s1_in * cfg.h1, cfg.h1, (Real)0,
                      ws.d_din1 + (size_t)s0 * cfg.s1_in, cfg.s1_in);
    }

    // 7b. Two-scale long branch primal backward (dG_long from in1 AND in2 tails) -> radial F / virial
    if (cfg.r_long > 0) run_long_bwd_primal<Real>(ws, bm, cfg, ecfg, p_ptr);

    if (cfg.lmax == 3)
        k_tcu_s1_inv_bwd<Real, 3, false><<<bN128, 128>>>(N, cfg, ws.d_V1, ws.d_Q1, ws.d_O1, ws.d_din1, ws.d_dG1_0, ws.d_dV1, ws.d_dQ1, ws.d_dO1);
    else
        k_tcu_s1_inv_bwd<Real, 2, false><<<bN128, 128>>>(N, cfg, ws.d_V1, ws.d_Q1, ws.d_O1, ws.d_din1, ws.d_dG1_0, ws.d_dV1, ws.d_dQ1, ws.d_dO1);

    const int cg = cfg.cg_eff;
    const int nv_in = TCU_R1_1 * cg, nq_in = TCU_R1_2 * cg, no_in = TCU_R1_3 * cg;
    for (int s = 0; s < cfg.n_sp; ++s) {
        int ns = bm.sp_cnt[s]; if (ns == 0) continue;
        int s0 = bm.sp_off[s];
        gemm_rm<Real>(ws.cb, false, true, 3 * ns, nv_in, TCU_KV1, (Real)1,
                      ws.d_dV1 + (size_t)(3 * s0) * TCU_KV1, TCU_KV1,
                      p_ptr + cfg.off.Pv1 + s * nv_in * TCU_KV1, TCU_KV1, (Real)0,
                      ws.d_dG1_1 + (size_t)(3 * s0) * nv_in, nv_in);
        if (cfg.mask_l2_of(s)) {
            gemm_rm<Real>(ws.cb, false, true, 5 * ns, nq_in, TCU_KQ1, (Real)1,
                          ws.d_dQ1 + (size_t)(5 * s0) * TCU_KQ1, TCU_KQ1,
                          p_ptr + cfg.off.Pq1 + s * nq_in * TCU_KQ1, TCU_KQ1, (Real)0,
                          ws.d_dG1_2 + (size_t)(5 * s0) * nq_in, nq_in);
            if (cfg.lmax == 3) {
                gemm_rm<Real>(ws.cb, false, true, 7 * ns, no_in, TCU_KO1, (Real)1,
                              ws.d_dO1 + (size_t)(7 * s0) * TCU_KO1, TCU_KO1,
                              p_ptr + cfg.off.Po1 + s * no_in * TCU_KO1, TCU_KO1, (Real)0,
                              ws.d_dG1_3 + (size_t)(7 * s0) * no_in, no_in);
            }
        }
    }
    if (bm.e1.E > 0) launch_s1_edge_bwd_primal<Real>(ws, bm, cfg, ecfg, p_ptr);
}

// Complete Reverse-over-Forward Dual<Real> Parameter Gradient Pass (reuses precomputed B1/dB1/u1, B2/dB2/u2!)
template <typename Real>
static void run_dual_grad(
    TcuWorkspace<Real>& ws, const GpuDataset<Real>& ds, const BatchDesc& bm,
    const TcuModelConfig& cfg, const Real* p_ptr)
{
    const TcuEdgeCfg ecfg = TcuEdgeCfg::from(cfg);
    const int N = bm.N;
    const int bN128 = (N + 127) / 128;

    CUDA_CHECK(cudaMemset(ws.d_g, 0, (size_t)cfg.off.total * sizeof(Real)));

    // 1. Fill edge tangents (tux, tuy, tuz, dr_tan) on compact edge lists
    if (bm.e1.E > 0) {
        k_tcu_fill_edge_tangents<Real><<<(bm.e1.E + 127) / 128, 128>>>(
            bm.e1.E, ws.eb1.d_ei, ws.eb1.d_col, ws.eb1.d_ef,
            ws.eb1.d_dx, ws.eb1.d_dy, ws.eb1.d_dz,
            ws.eb1.d_ux, ws.eb1.d_uy, ws.eb1.d_uz, ws.eb1.d_invr,
            ws.d_ur, ws.d_ueps, ws.eb1.d_tux, ws.eb1.d_tuy, ws.eb1.d_tuz, ws.eb1.d_drt);
    }
    if (bm.e2.E > 0) {
        k_tcu_fill_edge_tangents<Real><<<(bm.e2.E + 127) / 128, 128>>>(
            bm.e2.E, ws.eb2.d_ei, ws.eb2.d_col, ws.eb2.d_ef,
            ws.eb2.d_dx, ws.eb2.d_dy, ws.eb2.d_dz,
            ws.eb2.d_ux, ws.eb2.d_uy, ws.eb2.d_uz, ws.eb2.d_invr,
            ws.d_ur, ws.d_ueps, ws.eb2.d_tux, ws.eb2.d_tuy, ws.eb2.d_tuz, ws.eb2.d_drt);
    }
    if (ds.sep_pair && (cfg.pair_p > 0 || tcu_long_src(cfg) == 3) && bm.ep.E > 0) {
        k_tcu_fill_edge_tangents<Real><<<(bm.ep.E + 127) / 128, 128>>>(
            bm.ep.E, ws.ebp.d_ei, ws.ebp.d_col, ws.ebp.d_ef,
            ws.ebp.d_dx, ws.ebp.d_dy, ws.ebp.d_dz,
            ws.ebp.d_ux, ws.ebp.d_uy, ws.ebp.d_uz, ws.ebp.d_invr,
            ws.d_ur, ws.d_ueps, ws.ebp.d_tux, ws.ebp.d_tuy, ws.ebp.d_tuz, ws.ebp.d_drt);
    }
    if (tcu_long_src(cfg) == 1 && bm.el.E > 0) {
        k_tcu_fill_edge_tangents<Real><<<(bm.el.E + 127) / 128, 128>>>(
            bm.el.E, ws.ebl.d_ei, ws.ebl.d_col, ws.ebl.d_ef,
            ws.ebl.d_dx, ws.ebl.d_dy, ws.ebl.d_dz,
            ws.ebl.d_ux, ws.ebl.d_uy, ws.ebl.d_uz, ws.ebl.d_invr,
            ws.d_ur, ws.d_ueps, ws.ebl.d_tux, ws.ebl.d_tuy, ws.ebl.d_tuz, ws.ebl.d_drt);
    }

    // 2. ZBL dual switch adjoint -> aE_ml[2, N]
    Real* aE_ml_v = ws.d_aE_ml;
    Real* aE_ml_d = ws.d_aE_ml + N;
    k_tcu_zbl_dual<Real><<<bN128, 128>>>(
        N, bm.ez.E, ecfg, ws.d_rowz, ws.ebz.d_col, ws.ebz.d_spj,
        ws.ebz.d_dx, ws.ebz.d_dy, ws.ebz.d_dz, ws.d_sp, ws.d_af,
        ws.d_fwE, ws.d_ur, ws.d_ueps, ws.d_sw, ws.d_dsw_fac, aE_ml_v, aE_ml_d);

    // 3. pair_p dual reverse (CTA-SMEM reduced!)
    if (cfg.pair_p > 0) {
        const bool sep_p = ds.sep_pair;
        const int Ep = sep_p ? bm.ep.E : bm.e2.E;
        const EdgeBatchBuf<Real>& ebp = sep_p ? ws.ebp : ws.eb2;
        if (Ep > 0) {
            size_t smem = (size_t)cfg.n_sym_pairs * cfg.pair_p * sizeof(Real);
            k_tcu_pair_p_dual_rev<Real><<<(Ep + 127) / 128, 128, smem>>>(
                Ep, ecfg, ebp.d_ei, ebp.d_spj, ebp.d_B, ebp.d_dB, ebp.d_drt,
                ws.d_sp, aE_ml_v, aE_ml_d, ws.d_g);
        }
    }

    // 4. Stage-1 Dual Forward (G1 -> V1/Q1/O1 -> in1 -> H1 -> z1 -> Braw, B)
    run_s1_fwd<Real, true>(ws, bm, cfg, ecfg, p_ptr);

    // 5. Stage-2 Dual Forward (sc/vc/qd -> Y0/Y1/Y2 -> s2_x -> pre2)
    run_s2_cg_and_inv_fwd<Real, true>(ws, bm, cfg, ecfg, p_ptr);
    for (int s = 0; s < cfg.n_sp; ++s) {
        int ns = bm.sp_cnt[s]; if (ns == 0) continue;
        int s0 = bm.sp_off[s];
        gemm_rm_dual<Real>(ws.cb, false, false, ns, cfg.h2, cfg.s2_mlp_in, (Real)1,
                           ws.d_s2x + (size_t)s0 * cfg.s2_mlp_in, cfg.s2_mlp_in, (long long)N * cfg.s2_mlp_in,
                           p_ptr + cfg.off.W2_1 + s * cfg.s2_mlp_in * cfg.h2, cfg.h2, (Real)0,
                           ws.d_pre2 + (size_t)s0 * cfg.h2, cfg.h2, (long long)N * cfg.h2);
    }

    // 6. Stage-2 Head Dual Activation + Adjoint -> H2, apre2, aE2
    Real* aE2_v = ws.d_aE2;
    Real* aE2_d = ws.d_aE2 + N;
    k_tcu_s2_head_dual<Real><<<(N * cfg.h2 + 127) / 128, 128>>>(
        N, cfg.h2, (Real)cfg.scale, ws.d_sp, p_ptr + cfg.off.b2_1, p_ptr + cfg.off.W2_2,
        ws.d_pre2, aE_ml_v, aE_ml_d, ws.d_H2, ws.d_dpre2, aE2_v, aE2_d);

    // 7. Stage-2 MLP cuBLAS weight & input grads (W2_2, b2_2, u2lin, b2_1, W2_1)
    const int h1_off = cfg.h1_skip ? cfg.h1 : 0;
    for (int s = 0; s < cfg.n_sp; ++s) {
        int ns = bm.sp_cnt[s]; if (ns == 0) continue;
        int s0 = bm.sp_off[s];
        // g_b2_2[s]
        k_tcu_accum_bias_sp<Real><<<1, 128>>>(ns, 1, aE2_v + s0, ws.d_g + cfg.off.b2_2 + s);
        // g_W2_2[s] += H2_v^T @ aE2_v + H2_d^T @ aE2_d
        gemm_rm<Real>(ws.cb, true, false, cfg.h2, 1, ns, (Real)1,
                      ws.d_H2 + (size_t)s0 * cfg.h2, cfg.h2, aE2_v + s0, 1, (Real)1,
                      ws.d_g + cfg.off.W2_2 + s * cfg.h2, 1);
        gemm_rm<Real>(ws.cb, true, false, cfg.h2, 1, ns, (Real)1,
                      ws.d_H2 + (size_t)(N + s0) * cfg.h2, cfg.h2, aE2_d + s0, 1, (Real)1,
                      ws.d_g + cfg.off.W2_2 + s * cfg.h2, 1);
        // g_u2lin[s] += in2_v^T @ aE2_v + in2_d^T @ aE2_d
        if (cfg.l2_skip) {
            gemm_rm<Real>(ws.cb, true, false, cfg.s2_in, 1, ns, (Real)1,
                          ws.d_s2x + (size_t)s0 * cfg.s2_mlp_in + h1_off, cfg.s2_mlp_in, aE2_v + s0, 1, (Real)1,
                          ws.d_g + cfg.off.u2lin + s * cfg.s2_in, 1);
            gemm_rm<Real>(ws.cb, true, false, cfg.s2_in, 1, ns, (Real)1,
                          ws.d_s2x + (size_t)(N + s0) * cfg.s2_mlp_in + h1_off, cfg.s2_mlp_in, aE2_d + s0, 1, (Real)1,
                          ws.d_g + cfg.off.u2lin + s * cfg.s2_in, 1);
        }
        // g_b2_1[s]
        k_tcu_accum_bias_sp<Real><<<cfg.h2, 128>>>(ns, cfg.h2, ws.d_dpre2 + (size_t)s0 * cfg.h2, ws.d_g + cfg.off.b2_1 + s * cfg.h2);
        // g_W2_1[s] += s2x_v^T @ apre2_v + s2x_d^T @ apre2_d
        gemm_rm<Real>(ws.cb, true, false, cfg.s2_mlp_in, cfg.h2, ns, (Real)1,
                      ws.d_s2x + (size_t)s0 * cfg.s2_mlp_in, cfg.s2_mlp_in,
                      ws.d_dpre2 + (size_t)s0 * cfg.h2, cfg.h2, (Real)1,
                      ws.d_g + cfg.off.W2_1 + s * cfg.s2_mlp_in * cfg.h2, cfg.h2);
        gemm_rm<Real>(ws.cb, true, false, cfg.s2_mlp_in, cfg.h2, ns, (Real)1,
                      ws.d_s2x + (size_t)(N + s0) * cfg.s2_mlp_in, cfg.s2_mlp_in,
                      ws.d_dpre2 + (size_t)(N + s0) * cfg.h2, cfg.h2, (Real)1,
                      ws.d_g + cfg.off.W2_1 + s * cfg.s2_mlp_in * cfg.h2, cfg.h2);
        // as2_x = apre2 @ W2_1^T
        gemm_rm_dual<Real>(ws.cb, false, true, ns, cfg.s2_mlp_in, cfg.h2, (Real)1,
                           ws.d_dpre2 + (size_t)s0 * cfg.h2, cfg.h2, (long long)N * cfg.h2,
                           p_ptr + cfg.off.W2_1 + s * cfg.s2_mlp_in * cfg.h2, cfg.h2, (Real)0,
                           ws.d_ds2x + (size_t)s0 * cfg.s2_mlp_in, cfg.s2_mlp_in, (long long)N * cfg.s2_mlp_in);
    }

    // 8. Stage-2 Invariants Dual Reverse -> aY0, aY1, aY2, aB(self)
    k_tcu_s2_inv_bwd<Real, true><<<bN128, 128>>>(
        N, cfg, ws.d_sp, p_ptr, ws.d_Y1, ws.d_Y2, ws.d_B, ws.d_ds2x, aE2_v, aE2_d,
        ws.d_dY0, ws.d_dY1, ws.d_dY2, ws.d_dB);

    // 9. C0, C1, C2 cuBLAS weight & input grads -> gC0/1/2 + asc/avc/aqd
    auto run_c_rev_dual = [&](int n_c_sp, int mult, int K_in, int N_out, int off_C, const Real* X, const Real* aY, Real* aX) {
        if (N_out <= 0) return;
        if (n_c_sp == 1) {
            // Single GEMM over stacked [2 * mult * N]!
            gemm_rm<Real>(ws.cb, true, false, K_in, N_out, 2 * mult * N, (Real)1,
                          X, K_in, aY, N_out, (Real)1, ws.d_g + off_C, N_out);
            gemm_rm_dual<Real>(ws.cb, false, true, mult * N, K_in, N_out, (Real)1,
                               aY, N_out, (long long)(mult * N) * N_out,
                               p_ptr + off_C, N_out, (Real)0, aX, K_in, (long long)(mult * N) * K_in);
        } else {
            for (int s = 0; s < cfg.n_sp; ++s) {
                int ns = bm.sp_cnt[s]; if (ns == 0) continue;
                int s0 = bm.sp_off[s];
                gemm_rm<Real>(ws.cb, true, false, K_in, N_out, mult * ns, (Real)1,
                              X + (size_t)(mult * s0) * K_in, K_in,
                              aY + (size_t)(mult * s0) * N_out, N_out, (Real)1,
                              ws.d_g + off_C + s * K_in * N_out, N_out);
                gemm_rm<Real>(ws.cb, true, false, K_in, N_out, mult * ns, (Real)1,
                              X + (size_t)(mult * N + mult * s0) * K_in, K_in,
                              aY + (size_t)(mult * N + mult * s0) * N_out, N_out, (Real)1,
                              ws.d_g + off_C + s * K_in * N_out, N_out);
                gemm_rm_dual<Real>(ws.cb, false, true, mult * ns, K_in, N_out, (Real)1,
                                   aY + (size_t)(mult * s0) * N_out, N_out, (long long)(mult * N) * N_out,
                                   p_ptr + off_C + s * K_in * N_out, N_out, (Real)0,
                                   aX + (size_t)(mult * s0) * K_in, K_in, (long long)(mult * N) * K_in);
            }
        }
    };
    run_c_rev_dual(cfg.n_c_sp, 1, cfg.n_cg_sc, cfg.dy0, cfg.off.C0, ws.d_sc, ws.d_dY0, ws.d_dsc);
    run_c_rev_dual(cfg.n_c_sp, 3, cfg.n_cg_vc, cfg.dy1, cfg.off.C1, ws.d_vc, ws.d_dY1, ws.d_dvc);
    run_c_rev_dual(cfg.n_c_sp, 5, cfg.n_cg_qd, cfg.dy2, cfg.off.C2, ws.d_qd, ws.d_dY2, ws.d_dqd);

    // 10. Stage-2 CG Scatter + Warp-Per-Atom Edge Reverse -> aB(sender) + CTA-SMEM g_Wrad2
    launch_s2_cg_scatter<Real, true>(ws, bm, cfg, ecfg);
    if (bm.e2.E > 0) launch_s2_dual_edge_rev<Real>(ws, bm, cfg, ecfg, p_ptr);

    // 11. Stage-1 Packet Dual Reverse -> az1, aV1, aQ1
    k_tcu_s1_pkt_bwd<Real, true><<<bN128, 128>>>(
        N, cfg, ws.d_V1, ws.d_Q1, ws.d_z1, ws.d_Braw, aE_ml_v, aE_ml_d,
        ws.d_dB, ws.d_dz1, ws.d_dV1, ws.d_dQ1);

    // 12. Stage-1 MLP cuBLAS weight & input grads (b1_2, W1_2, SiLU, b1_1, W1_1)
    for (int s = 0; s < cfg.n_sp; ++s) {
        int ns = bm.sp_cnt[s]; if (ns == 0) continue;
        int s0 = bm.sp_off[s];
        k_tcu_accum_bias_sp<Real><<<cfg.s1_out, 128>>>(ns, cfg.s1_out, ws.d_dz1 + (size_t)s0 * cfg.s1_out, ws.d_g + cfg.off.b1_2 + s * cfg.s1_out);
        gemm_rm<Real>(ws.cb, true, false, cfg.h1, cfg.s1_out, ns, (Real)1,
                      ws.d_H1 + (size_t)s0 * cfg.h1, cfg.h1,
                      ws.d_dz1 + (size_t)s0 * cfg.s1_out, cfg.s1_out, (Real)1,
                      ws.d_g + cfg.off.W1_2 + s * cfg.h1 * cfg.s1_out, cfg.s1_out);
        gemm_rm<Real>(ws.cb, true, false, cfg.h1, cfg.s1_out, ns, (Real)1,
                      ws.d_H1 + (size_t)(N + s0) * cfg.h1, cfg.h1,
                      ws.d_dz1 + (size_t)(N + s0) * cfg.s1_out, cfg.s1_out, (Real)1,
                      ws.d_g + cfg.off.W1_2 + s * cfg.h1 * cfg.s1_out, cfg.s1_out);
        gemm_rm_dual<Real>(ws.cb, false, true, ns, cfg.h1, cfg.s1_out, (Real)1,
                           ws.d_dz1 + (size_t)s0 * cfg.s1_out, cfg.s1_out, (long long)N * cfg.s1_out,
                           p_ptr + cfg.off.W1_2 + s * cfg.h1 * cfg.s1_out, cfg.s1_out, (Real)0,
                           ws.d_dH1 + (size_t)s0 * cfg.h1, cfg.h1, (long long)N * cfg.h1);
    }
    k_tcu_s1_silu_bwd<Real, true><<<(N * cfg.h1 + 127) / 128, 128>>>(
        N, cfg.h1, cfg.h1_skip, cfg.s2_mlp_in, ws.d_pre1, ws.d_dH1, ws.d_ds2x, ws.d_dpre1);

    for (int s = 0; s < cfg.n_sp; ++s) {
        int ns = bm.sp_cnt[s]; if (ns == 0) continue;
        int s0 = bm.sp_off[s];
        k_tcu_accum_bias_sp<Real><<<cfg.h1, 128>>>(ns, cfg.h1, ws.d_dpre1 + (size_t)s0 * cfg.h1, ws.d_g + cfg.off.b1_1 + s * cfg.h1);
        gemm_rm<Real>(ws.cb, true, false, cfg.s1_in, cfg.h1, ns, (Real)1,
                      ws.d_in1 + (size_t)s0 * cfg.s1_in, cfg.s1_in,
                      ws.d_dpre1 + (size_t)s0 * cfg.h1, cfg.h1, (Real)1,
                      ws.d_g + cfg.off.W1_1 + s * cfg.s1_in * cfg.h1, cfg.h1);
        gemm_rm<Real>(ws.cb, true, false, cfg.s1_in, cfg.h1, ns, (Real)1,
                      ws.d_in1 + (size_t)(N + s0) * cfg.s1_in, cfg.s1_in,
                      ws.d_dpre1 + (size_t)(N + s0) * cfg.h1, cfg.h1, (Real)1,
                      ws.d_g + cfg.off.W1_1 + s * cfg.s1_in * cfg.h1, cfg.h1);
        gemm_rm_dual<Real>(ws.cb, false, true, ns, cfg.s1_in, cfg.h1, (Real)1,
                           ws.d_dpre1 + (size_t)s0 * cfg.h1, cfg.h1, (long long)N * cfg.h1,
                           p_ptr + cfg.off.W1_1 + s * cfg.s1_in * cfg.h1, cfg.h1, (Real)0,
                           ws.d_din1 + (size_t)s0 * cfg.s1_in, cfg.s1_in, (long long)N * cfg.s1_in);
    }

    // 12b. Two-scale long branch dual reverse (aG_long from in1 AND in2 tails) -> g_Wrad_long + g_ez
    if (cfg.r_long > 0) run_long_dual_rev<Real>(ws, bm, cfg, ecfg, p_ptr, aE2_v, aE2_d);

    // 13. Stage-1 Invariants Dual Reverse -> aG1_0, aV1, aQ1, aO1
    if (cfg.lmax == 3)
        k_tcu_s1_inv_bwd<Real, 3, true><<<bN128, 128>>>(N, cfg, ws.d_V1, ws.d_Q1, ws.d_O1, ws.d_din1, ws.d_dG1_0, ws.d_dV1, ws.d_dQ1, ws.d_dO1);
    else
        k_tcu_s1_inv_bwd<Real, 2, true><<<bN128, 128>>>(N, cfg, ws.d_V1, ws.d_Q1, ws.d_O1, ws.d_din1, ws.d_dG1_0, ws.d_dV1, ws.d_dQ1, ws.d_dO1);

    // 14. Stage-1 Linear Projections Dual Reverse (Pv1, Pq1, Po1) -> gPv1/Pq1/Po1 + aG1_1/2/3
    const int cg = cfg.cg_eff;
    const int nv_in = TCU_R1_1 * cg, nq_in = TCU_R1_2 * cg, no_in = TCU_R1_3 * cg;
    for (int s = 0; s < cfg.n_sp; ++s) {
        int ns = bm.sp_cnt[s]; if (ns == 0) continue;
        int s0 = bm.sp_off[s];
        // Pv1
        gemm_rm<Real>(ws.cb, true, false, nv_in, TCU_KV1, 3 * ns, (Real)1,
                      ws.d_G1_1 + (size_t)(3 * s0) * nv_in, nv_in,
                      ws.d_dV1 + (size_t)(3 * s0) * TCU_KV1, TCU_KV1, (Real)1,
                      ws.d_g + cfg.off.Pv1 + s * nv_in * TCU_KV1, TCU_KV1);
        gemm_rm<Real>(ws.cb, true, false, nv_in, TCU_KV1, 3 * ns, (Real)1,
                      ws.d_G1_1 + (size_t)(3 * N + 3 * s0) * nv_in, nv_in,
                      ws.d_dV1 + (size_t)(3 * N + 3 * s0) * TCU_KV1, TCU_KV1, (Real)1,
                      ws.d_g + cfg.off.Pv1 + s * nv_in * TCU_KV1, TCU_KV1);
        gemm_rm_dual<Real>(ws.cb, false, true, 3 * ns, nv_in, TCU_KV1, (Real)1,
                           ws.d_dV1 + (size_t)(3 * s0) * TCU_KV1, TCU_KV1, (long long)(3 * N) * TCU_KV1,
                           p_ptr + cfg.off.Pv1 + s * nv_in * TCU_KV1, TCU_KV1, (Real)0,
                           ws.d_dG1_1 + (size_t)(3 * s0) * nv_in, nv_in, (long long)(3 * N) * nv_in);

        if (cfg.mask_l2_of(s)) {
            // Pq1
            gemm_rm<Real>(ws.cb, true, false, nq_in, TCU_KQ1, 5 * ns, (Real)1,
                          ws.d_G1_2 + (size_t)(5 * s0) * nq_in, nq_in,
                          ws.d_dQ1 + (size_t)(5 * s0) * TCU_KQ1, TCU_KQ1, (Real)1,
                          ws.d_g + cfg.off.Pq1 + s * nq_in * TCU_KQ1, TCU_KQ1);
            gemm_rm<Real>(ws.cb, true, false, nq_in, TCU_KQ1, 5 * ns, (Real)1,
                          ws.d_G1_2 + (size_t)(5 * N + 5 * s0) * nq_in, nq_in,
                          ws.d_dQ1 + (size_t)(5 * N + 5 * s0) * TCU_KQ1, TCU_KQ1, (Real)1,
                          ws.d_g + cfg.off.Pq1 + s * nq_in * TCU_KQ1, TCU_KQ1);
            gemm_rm_dual<Real>(ws.cb, false, true, 5 * ns, nq_in, TCU_KQ1, (Real)1,
                               ws.d_dQ1 + (size_t)(5 * s0) * TCU_KQ1, TCU_KQ1, (long long)(5 * N) * TCU_KQ1,
                               p_ptr + cfg.off.Pq1 + s * nq_in * TCU_KQ1, TCU_KQ1, (Real)0,
                               ws.d_dG1_2 + (size_t)(5 * s0) * nq_in, nq_in, (long long)(5 * N) * nq_in);
            if (cfg.lmax == 3) {
                // Po1
                gemm_rm<Real>(ws.cb, true, false, no_in, TCU_KO1, 7 * ns, (Real)1,
                              ws.d_G1_3 + (size_t)(7 * s0) * no_in, no_in,
                              ws.d_dO1 + (size_t)(7 * s0) * TCU_KO1, TCU_KO1, (Real)1,
                              ws.d_g + cfg.off.Po1 + s * no_in * TCU_KO1, TCU_KO1);
                gemm_rm<Real>(ws.cb, true, false, no_in, TCU_KO1, 7 * ns, (Real)1,
                              ws.d_G1_3 + (size_t)(7 * N + 7 * s0) * no_in, no_in,
                              ws.d_dO1 + (size_t)(7 * N + 7 * s0) * TCU_KO1, TCU_KO1, (Real)1,
                              ws.d_g + cfg.off.Po1 + s * no_in * TCU_KO1, TCU_KO1);
                gemm_rm_dual<Real>(ws.cb, false, true, 7 * ns, no_in, TCU_KO1, (Real)1,
                                   ws.d_dO1 + (size_t)(7 * s0) * TCU_KO1, TCU_KO1, (long long)(7 * N) * TCU_KO1,
                                   p_ptr + cfg.off.Po1 + s * no_in * TCU_KO1, TCU_KO1, (Real)0,
                                   ws.d_dG1_3 + (size_t)(7 * s0) * no_in, no_in, (long long)(7 * N) * no_in);
            }
        }
    }

    // 15. Stage-1 Warp-Per-Atom Edge Reverse -> CTA-SMEM g_Wrad1 + g_ez
    if (bm.e1.E > 0) launch_s1_dual_edge_rev<Real>(ws, bm, cfg, ecfg, p_ptr);
}

// =============================================================================
// 2-Pass Feature Standardization Calibration (Exact Match to Original)
// =============================================================================
template <typename Real>
static void calibrate_feature_std(
    TcuWorkspace<Real>& ws, const GpuDataset<Real>& ds, const std::vector<Frame>& frames,
    TcuModelConfig& cfg, const Real* p_ptr, const std::vector<std::string>& scale_excl,
    bool print_summary = true)
{
    cfg.reset_std();
    std::vector<int> avail;
    for (int f = 0; f < (int)frames.size(); ++f) {
        if (std::find(scale_excl.begin(), scale_excl.end(), frames[f].regime) == scale_excl.end())
            avail.push_back(f);
    }
    if (avail.empty()) {
        for (int f = 0; f < (int)frames.size(); ++f) avail.push_back(f);
    }
    int n_cal = std::min(64, (int)avail.size());
    if (n_cal <= 0) return;

    std::vector<int> cal_idx(n_cal);
    for (int k = 0; k < n_cal; ++k)
        cal_idx[k] = avail[(size_t)k * avail.size() / (size_t)n_cal];

    int max_bN = 0;
    for (int k0 = 0; k0 < n_cal; k0 += 8) {
        int B = std::min(8, n_cal - k0);
        int sumN = 0;
        for (int b = 0; b < B; ++b) sumN += frames[cal_idx[k0 + b]].N;
        max_bN = std::max(max_bN, sumN);
    }
    if (max_bN <= 0) return;

    Real *d_in1_dump = nullptr, *d_in2_dump = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in1_dump, (size_t)max_bN * TCU_S1_IN_MAX * sizeof(Real)));
    CUDA_CHECK(cudaMalloc(&d_in2_dump, (size_t)max_bN * TCU_S2_IN_MAX * sizeof(Real)));
    const TcuEdgeCfg ecfg = TcuEdgeCfg::from(cfg);

    // Pass 1: Stage-1 raw in1 mean/std
    double mean1[TCU_S1_IN_MAX] = {}, m2_1[TCU_S1_IN_MAX] = {};
    long long n_atoms_1 = 0;
    std::vector<Real> h_in1((size_t)max_bN * TCU_S1_IN_MAX);
    for (int k0 = 0; k0 < n_cal; k0 += 8) {
        int B = std::min(8, n_cal - k0);
        BatchDesc bm = ds.make_meta(cal_idx.data() + k0, B);
        gather_and_precomp_batch(ws, ds, bm, cfg, ecfg);
        run_s1_fwd<Real, false>(ws, bm, cfg, ecfg, p_ptr, d_in1_dump, true);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_in1.data(), d_in1_dump, (size_t)bm.N * TCU_S1_IN_MAX * sizeof(Real), cudaMemcpyDeviceToHost));
        for (int i = 0; i < bm.N; ++i) {
            ++n_atoms_1;
            double inv_n = 1.0 / (double)n_atoms_1;
            const Real* row_in1 = h_in1.data() + (size_t)i * TCU_S1_IN_MAX;
            for (int k = 0; k < cfg.s1_in; ++k) {
                double x = (double)row_in1[k];
                double d1 = x - mean1[k];
                mean1[k] += d1 * inv_n;
                double d2 = x - mean1[k];
                m2_1[k] += d1 * d2;
            }
        }
    }
    double in1_std_min = 1e300, in1_std_max = 0.0;
    for (int k = 0; k < cfg.s1_in; ++k) {
        double var = (n_atoms_1 > 0) ? (m2_1[k] / (double)n_atoms_1) : 0.0;
        double sd = (var > 0.0) ? std::sqrt(var) : 0.0;
        in1_std_min = std::min(in1_std_min, sd);
        in1_std_max = std::max(in1_std_max, sd);
        if (var < 1e-12) {
            cfg.mu1[k] = 0.0; cfg.istd1[k] = 1.0;
        } else {
            cfg.mu1[k] = mean1[k]; cfg.istd1[k] = (sd > 1e-4) ? (1.0 / sd) : 1.0;
        }
    }

    // Pass 2: with mu1/istd1 active, dump Stage-2 raw in2 AND inspect B_out norm
    double mean2[TCU_S2_IN_MAX] = {}, m2_2[TCU_S2_IN_MAX] = {};
    long long n_atoms_2 = 0;
    double b_norm2_sum = 0.0, b_norm_max = 0.0;
    std::vector<Real> h_in2((size_t)max_bN * TCU_S2_IN_MAX);
    std::vector<Real> h_B((size_t)max_bN * cfg.n2);
    for (int k0 = 0; k0 < n_cal; k0 += 8) {
        int B = std::min(8, n_cal - k0);
        BatchDesc bm = ds.make_meta(cal_idx.data() + k0, B);
        gather_and_precomp_batch(ws, ds, bm, cfg, ecfg);
        run_s1_fwd<Real, false>(ws, bm, cfg, ecfg, p_ptr);
        run_s2_cg_and_inv_fwd<Real, false>(ws, bm, cfg, ecfg, p_ptr, d_in2_dump);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_in2.data(), d_in2_dump, (size_t)bm.N * TCU_S2_IN_MAX * sizeof(Real), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_B.data(), ws.d_B, (size_t)bm.N * cfg.n2 * sizeof(Real), cudaMemcpyDeviceToHost));
        for (int i = 0; i < bm.N; ++i) {
            ++n_atoms_2;
            double inv_n = 1.0 / (double)n_atoms_2;
            const Real* row_in2 = h_in2.data() + (size_t)i * TCU_S2_IN_MAX;
            for (int k = 0; k < cfg.s2_in; ++k) {
                double x = (double)row_in2[k];
                double d1 = x - mean2[k];
                mean2[k] += d1 * inv_n;
                double d2 = x - mean2[k];
                m2_2[k] += d1 * d2;
            }
            const Real* bi = h_B.data() + (size_t)i * cfg.n2;
            double bn2 = 0.0;
            if (cfg.packet == TCU_PKT_MULTIPOLE && cfg.n2 == 16) {
                for (int c = 0; c < 10; ++c) bn2 += (double)bi[c] * (double)bi[c];
                double q0 = (double)bi[10], q1 = (double)bi[11], q2 = (double)bi[12], q3 = (double)bi[13], q4 = (double)bi[14];
                double qz = -q0 - q1;
                bn2 += q0*q0 + q1*q1 + qz*qz + 2.0*(q2*q2 + q3*q3 + q4*q4);
                bn2 += (double)bi[15] * (double)bi[15];
            } else {
                for (int c = 0; c < cfg.n2; ++c) bn2 += (double)bi[c] * (double)bi[c];
            }
            b_norm2_sum += bn2;
            b_norm_max = std::max(b_norm_max, std::sqrt(bn2));
        }
    }
    double in2_std_min = 1e300, in2_std_max = 0.0;
    for (int k = 0; k < cfg.s2_in; ++k) {
        double var = (n_atoms_2 > 0) ? (m2_2[k] / (double)n_atoms_2) : 0.0;
        double sd = (var > 0.0) ? std::sqrt(var) : 0.0;
        in2_std_min = std::min(in2_std_min, sd);
        in2_std_max = std::max(in2_std_max, sd);
        if (var < 1e-12) {
            cfg.mu2[k] = 0.0; cfg.istd2[k] = 1.0;
        } else {
            cfg.mu2[k] = mean2[k]; cfg.istd2[k] = (sd > 1e-4) ? (1.0 / sd) : 1.0;
        }
    }
    double b_norm_rms = (n_atoms_2 > 0) ? std::sqrt(b_norm2_sum / (double)n_atoms_2) : 0.0;
    if (print_summary) {
        printf("cal: in1_std=[%.3e..%.3e] in2_std=[%.3e..%.3e] B_norm_rms=%.4f B_norm_max=%.4f\n",
               in1_std_min, in1_std_max, in2_std_min, in2_std_max, b_norm_rms, b_norm_max);
        std::fflush(stdout);
    }

    CUDA_CHECK(cudaFree(d_in1_dump));
    CUDA_CHECK(cudaFree(d_in2_dump));
}

// =============================================================================
// Dataset Evaluation (maps species-grouped outputs back to original atom indices!)
// =============================================================================
struct EvalStats {
    double E_mev = 0.0, F_mev = 0.0, F_mae = 0.0, S_mev = 0.0;
};

template <typename Real>
static EvalStats eval_dataset(
    TcuWorkspace<Real>& ws, const GpuDataset<Real>& ds, const std::vector<Frame>& frames,
    const TcuModelConfig& cfg, bool use_ema,
    std::vector<double>* E_pred_out = nullptr, std::vector<double>* F_pred_out = nullptr, std::vector<double>* S_pred_out = nullptr)
{
    double e2s = 0.0, f2s = 0.0, f1s = 0.0, s2s = 0.0;
    long long nf = 0, na_f = 0, ns = 0;
    if (E_pred_out) E_pred_out->assign(frames.size(), 0.0);
    if (F_pred_out) F_pred_out->assign(3 * (size_t)ds.Na, 0.0);
    if (S_pred_out) S_pred_out->assign(9 * frames.size(), 0.0);
    const Real* p_ptr = use_ema ? ws.d_ema : ws.d_p;

    for (int f0 = 0; f0 < (int)frames.size(); f0 += 8) {
        int B = std::min(8, (int)frames.size() - f0);
        int idxs[8]; for (int k = 0; k < B; ++k) idxs[k] = f0 + k;
        BatchDesc bm = ds.make_meta(idxs, B);
        gather_and_primal_efs(ws, ds, bm, cfg, p_ptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<Real> hE(bm.N), hF(3 * (size_t)bm.N), hV(9 * (size_t)bm.N);
        CUDA_CHECK(cudaMemcpy(hE.data(), ws.d_Eatom, bm.N * sizeof(Real), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hF.data(), ws.d_F, 3 * (size_t)bm.N * sizeof(Real), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hV.data(), ws.d_vir, 9 * (size_t)bm.N * sizeof(Real), cudaMemcpyDeviceToHost));

        for (int bi = 0; bi < B; ++bi) {
            int f = idxs[bi];
            const Frame& fr = frames[f];
            double es = 0.0, vv[9] = {};
            for (int s = 0; s < cfg.n_sp; ++s) {
                int ba0 = bm.f_sp_batch_a0[bi][s];
                int la0 = ds.f_sp_loc_a0[f][s];
                int cnt = bm.f_sp_cnt[bi][s];
                for (int loc = 0; loc < cnt; ++loc) {
                    int i = ba0 + loc;
                    int oi = ds.orig_loc[ds.fa0[f] + la0 + loc];
                    es += (double)hE[i];
                    for (int k = 0; k < 9; ++k) vv[k] += (double)hV[9 * (size_t)i + k];
                    if (fr.has_F) {
                        for (int c = 0; c < 3; ++c) {
                            double fp = (double)hF[3 * (size_t)i + c];
                            if (F_pred_out) (*F_pred_out)[3 * (size_t)(ds.fa0[f] + oi) + c] = fp;
                            double df = fp - fr.F_ref[3 * oi + c];
                            f2s += df * df; f1s += std::fabs(df);
                        }
                    } else if (F_pred_out) {
                        for (int c = 0; c < 3; ++c)
                            (*F_pred_out)[3 * (size_t)(ds.fa0[f] + oi) + c] = (double)hF[3 * (size_t)i + c];
                    }
                }
            }
            if (E_pred_out) (*E_pred_out)[f] = es + fr.e0_sum;
            if (fr.has_E) { double de = (es + fr.e0_sum - fr.E_ref) / fr.N; e2s += de * de; ++nf; }
            if (fr.has_F) na_f += 3LL * fr.N;
            double invV = 1.0 / fr.V;
            double S[9];
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b) S[3*a + b] = 0.5 * (vv[3*a + b] + vv[3*b + a]) * invV;
            if (S_pred_out) for (int k = 0; k < 9; ++k) (*S_pred_out)[9 * f + k] = S[k];
            if (fr.has_S) {
                for (int k = 0; k < 9; ++k) { double d = S[k] - fr.S_ref[k]; s2s += d * d; }
                ns += 9;
            }
        }
    }
    EvalStats st;
    if (nf) st.E_mev = std::sqrt(e2s / nf) * 1000.0;
    if (na_f) { st.F_mev = std::sqrt(f2s / na_f) * 1000.0; st.F_mae = (f1s / na_f) * 1000.0; }
    if (ns) st.S_mev = std::sqrt(s2s / ns) * 1000.0;
    return st;
}

// =============================================================================
// Linear Solver (Cholesky) + Post-Training e0 Refit + 36-Term Joint E/F/S Pair Calibration
// =============================================================================
static bool solve_spd_cholesky(std::vector<double>& A, std::vector<double>& b, int n) {
    std::vector<double> L((size_t)n * n, 0.0);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = A[(size_t)i * n + j];
            for (int k = 0; k < j; ++k) s -= L[(size_t)i * n + k] * L[(size_t)j * n + k];
            if (i == j) {
                if (s <= 1e-18) return false;
                L[(size_t)i * n + j] = std::sqrt(s);
            } else {
                L[(size_t)i * n + j] = s / L[(size_t)j * n + j];
            }
        }
    }
    for (int i = 0; i < n; ++i) {
        double s = b[i];
        for (int k = 0; k < i; ++k) s -= L[(size_t)i * n + k] * b[k];
        b[i] = s / L[(size_t)i * n + i];
    }
    for (int i = n - 1; i >= 0; --i) {
        double s = b[i];
        for (int k = i + 1; k < n; ++k) s -= L[(size_t)k * n + i] * b[k];
        b[i] = s / L[(size_t)i * n + i];
    }
    return true;
}

static void refit_e0_on_train(
    TcuModelConfig& cfg, const std::vector<Frame>& tr, const std::vector<double>& E_pred,
    const std::vector<std::string>& scale_excl)
{
    int S = cfg.n_sp;
    std::vector<double> M(S * S, 0.0), r(S, 0.0);
    for (size_t f = 0; f < tr.size(); ++f) {
        const Frame& fr = tr[f];
        if (!fr.has_E) continue;
        if (std::find(scale_excl.begin(), scale_excl.end(), fr.regime) != scale_excl.end()) continue;
        double cnt[TCU_MAX_SP] = {};
        for (int s : fr.sp) cnt[s] += 1.0 / fr.N;
        double res = (fr.E_ref - E_pred[f]) / fr.N;
        for (int a = 0; a < S; ++a) {
            r[a] += fr.weight * cnt[a] * res;
            for (int b = 0; b < S; ++b) M[a * S + b] += fr.weight * cnt[a] * cnt[b];
        }
    }
    for (int a = 0; a < S; ++a) M[a * S + a] += 1e-10;
    if (solve_spd_cholesky(M, r, S)) {
        for (int a = 0; a < S; ++a) cfg.e0[a] += r[a];
    }
}

static void cheb_lin_host(double r_eff, double dr_eff_dr, double rc, double warp, int nb, double* B, double* dB_dr) {
    double inv_rc = 1.0 / rc, t = r_eff * inv_rc;
    if (t >= 1.0) { for (int k = 0; k < nb; ++k) { B[k] = 0.0; dB_dr[k] = 0.0; } return; }
    double t2 = t*t, t4 = t2*t2, t5 = t4*t, t6 = t5*t, t7 = t6*t;
    double env  = 1.0 - 21.0*t5 + 35.0*t6 - 15.0*t7;
    double denv = -105.0*t4 + 210.0*t5 - 105.0*t6;
    double den = 1.0 + warp*t, iden = 1.0 / den;
    double w = (1.0 + warp)*t*iden, dw = (1.0 + warp)*iden*iden;
    double x = 2.0*w - 1.0, dx = 2.0*dw, sr = inv_rc * dr_eff_dr;
    double T0 = 1.0, dT0 = 0.0, T1 = x, dT1 = 1.0;
    B[0] = env * T0; dB_dr[0] = sr * (denv * T0);
    if (nb > 1) { B[1] = env * T1; dB_dr[1] = sr * (denv * T1 + env * dT1 * dx); }
    for (int k = 2; k < nb; ++k) {
        double Tk = 2.0*x*T1 - T0, dTk = 2.0*T1 + 2.0*x*dT1 - dT0;
        B[k] = env * Tk; dB_dr[k] = sr * (denv * Tk + env * dTk * dx);
        T0 = T1; T1 = Tk; dT0 = dT1; dT1 = dTk;
    }
}

static void zbl_pair_host(double r, double zz, double au, double rs, double& v, double& dv) {
    static const double zc[4] = {0.18175, 0.50986, 0.28022, 0.02817};
    static const double zd[4] = {3.19980, 0.94229, 0.40290, 0.20162};
    double u = r / rs;
    if (u >= 1.0) { v = dv = 0.0; return; }
    double u6 = std::pow(u, 6);
    double tau = 1.0 - 28.0*u6 + 48.0*u6*u - 21.0*u6*u*u;
    double dtau = (-168.0*u6/u + 336.0*u6 - 168.0*u6*u) / rs;
    double x = r / au, ph = 0.0, dph = 0.0;
    for (int k = 0; k < 4; ++k) {
        double ex = zc[k] * std::exp(-zd[k] * x);
        ph += ex; dph += (-zd[k] / au) * ex;
    }
    double c = 0.5 * TCU_ZBL_KE * zz;
    v  = c / r * ph * tau;
    dv = c * (-ph*tau/(r*r) + (dph*tau + ph*dtau)/r);
}

static bool fit_pair_cal_36(
    TcuModelConfig& cfg, const std::vector<Frame>& tr, const std::vector<int>& fa0,
    const std::vector<double>& E_pred, const std::vector<double>& F_pred, const std::vector<double>& S_pred,
    double w_E, double w_F, double w_S, double ridge,
    double pcal_out[TCU_MAX_SYM_PAIRS][TCU_MAX_PDEG])
{
    const int K = TCU_MAX_PDEG;
    const int n_p = cfg.n_sym_pairs;
    const int S = cfg.n_sp;
    const int D = n_p * K + S;
    const bool sep_pair = (std::fabs(cfg.rc_pair - cfg.rc2) > 1e-12);
    std::vector<double> G((size_t)D * D, 0.0), z(D, 0.0);

    for (size_t f = 0; f < tr.size(); ++f) {
        const Frame& fr = tr[f];
        const HostCsr& cp = sep_pair ? fr.csrp : fr.csr2;
        const HostCsr& cz = fr.csrz;
        double wf = fr.weight;
        int N = fr.N;
        std::vector<double> ez(N, 0.0), sw(N, 1.0), dsw_fac(N, 0.0);
        if (cfg.zbl_on && !cz.col.empty()) {
            for (int i = 0; i < N; ++i) {
                int spi = fr.sp[i];
                double Zi = cfg.sp_z[spi], Zi23 = std::pow(Zi, 0.23);
                for (int e = cz.row[i]; e < cz.row[i + 1]; ++e) {
                    int j = cz.col[e], spj = fr.sp[j];
                    double rs = cfg.zbl_rs[spi * S + spj];
                    if (rs <= 0.0) continue;
                    double dx = cz.dx[e], dy = cz.dy[e], dz = cz.dz[e];
                    double r = std::sqrt(dx*dx + dy*dy + dz*dz);
                    if (r < rs && r > 1e-6) {
                        double Zj = cfg.sp_z[spj], au = 0.46850 / (Zi23 + std::pow(Zj, 0.23));
                        double v, dv; zbl_pair_host(r, Zi * Zj, au, rs, v, dv);
                        ez[i] += v;
                    }
                }
                double x = ez[i] / cfg.z_c;
                if (x <= 0.0)      { sw[i] = 1.0; dsw_fac[i] = 0.0; }
                else if (x >= 1.0) { sw[i] = 0.0; dsw_fac[i] = 0.0; }
                else {
                    sw[i] = 1.0 - 10.0*x*x*x + 15.0*x*x*x*x - 6.0*x*x*x*x*x;
                    dsw_fac[i] = (-30.0*x*x + 60.0*x*x*x - 30.0*x*x*x*x) / cfg.z_c;
                }
            }
        }

        std::vector<double> aE(D, 0.0), aF((size_t)(3 * N) * D, 0.0), aS(9 * D, 0.0);
        for (int i = 0; i < N; ++i) aE[n_p * K + fr.sp[i]] += 1.0 / N;

        for (int i = 0; i < N; ++i) {
            int spi = fr.sp[i];
            double Zi = cfg.sp_z[spi], Zi23 = std::pow(Zi, 0.23);
            std::vector<double> pair_e_i(n_p * K, 0.0);
            for (int e = cp.row[i]; e < cp.row[i + 1]; ++e) {
                int j = cp.col[e], spj = fr.sp[j];
                double dx = cp.dx[e], dy = cp.dy[e], dz = cp.dz[e];
                double r = std::sqrt(dx*dx + dy*dy + dz*dz);
                if (r <= 1e-6) continue;
                double r_eff, dre;
                cap_r_primal<double>(r, cfg.cap_R[spi * S + spj], cfg.cap_w, r_eff, dre);
                if (r_eff >= cfg.rc_pair) continue;
                double B[TCU_MAX_PDEG], dB[TCU_MAX_PDEG];
                cheb_lin_host(r_eff, dre, cfg.rc_pair, cfg.warp2, K, B, dB);
                int symp = tcu_sym_pair(spi, spj);
                double ux = dx / r, uy = dy / r, uz = dz / r;
                double invV = 1.0 / fr.V;
                for (int k = 0; k < K; ++k) {
                    int col = symp * K + k;
                    double ei_k = 0.5 * B[k];
                    aE[col] += sw[i] * ei_k / N;
                    if (dsw_fac[i] != 0.0) pair_e_i[col] += ei_k;
                    double sc = 0.5 * sw[i] * dB[k];
                    double gx = sc * ux, gy = sc * uy, gz = sc * uz;
                    aF[(size_t)(3*i + 0) * D + col] += gx; aF[(size_t)(3*j + 0) * D + col] -= gx;
                    aF[(size_t)(3*i + 1) * D + col] += gy; aF[(size_t)(3*j + 1) * D + col] -= gy;
                    aF[(size_t)(3*i + 2) * D + col] += gz; aF[(size_t)(3*j + 2) * D + col] -= gz;
                    double gg[3] = {gx, gy, gz}, rr[3] = {dx, dy, dz};
                    for (int a = 0; a < 3; ++a)
                        for (int b = 0; b < 3; ++b)
                            aS[(3*a + b) * D + col] += 0.5 * (gg[a]*rr[b] + gg[b]*rr[a]) * invV;
                }
            }
            if (cfg.zbl_on && dsw_fac[i] != 0.0) {
                for (int e = cz.row[i]; e < cz.row[i + 1]; ++e) {
                    int j = cz.col[e], spj = fr.sp[j];
                    double rs = cfg.zbl_rs[spi * S + spj];
                    if (rs <= 0.0) continue;
                    double dx = cz.dx[e], dy = cz.dy[e], dz = cz.dz[e];
                    double r = std::sqrt(dx*dx + dy*dy + dz*dz);
                    if (r < rs && r > 1e-6) {
                        double Zj = cfg.sp_z[spj], au = 0.46850 / (Zi23 + std::pow(Zj, 0.23));
                        double v, dv; zbl_pair_host(r, Zi * Zj, au, rs, v, dv);
                        double sc = dsw_fac[i] * dv / r;
                        double gzx = sc * dx, gzy = sc * dy, gzz = sc * dz;
                        double rr[3] = {dx, dy, dz}, invV = 1.0 / fr.V;
                        for (int col = 0; col < n_p * K; ++col) {
                            double pe = pair_e_i[col];
                            if (pe == 0.0) continue;
                            double gx = pe*gzx, gy = pe*gzy, gz = pe*gzz;
                            aF[(size_t)(3*i + 0) * D + col] += gx; aF[(size_t)(3*j + 0) * D + col] -= gx;
                            aF[(size_t)(3*i + 1) * D + col] += gy; aF[(size_t)(3*j + 1) * D + col] -= gy;
                            aF[(size_t)(3*i + 2) * D + col] += gz; aF[(size_t)(3*j + 2) * D + col] -= gz;
                            double gg[3] = {gx, gy, gz};
                            for (int a = 0; a < 3; ++a)
                                for (int b = 0; b < 3; ++b)
                                    aS[(3*a + b) * D + col] += 0.5 * (gg[a]*rr[b] + gg[b]*rr[a]) * invV;
                        }
                    }
                }
            }
        }

        if (fr.has_E && w_E > 0.0) {
            double wt = wf * w_E;
            double rE = (fr.E_ref - E_pred[f]) / N;
            for (int a = 0; a < D; ++a) {
                double aa = aE[a]; if (aa == 0.0) continue;
                z[a] += wt * aa * rE;
                for (int b = a; b < D; ++b) G[(size_t)a * D + b] += wt * aa * aE[b];
            }
        }
        if (fr.has_F && w_F > 0.0) {
            double wt = wf * w_F / (3.0 * N);
            for (int row = 0; row < 3 * N; ++row) {
                double rF = fr.F_ref[row] - F_pred[3 * (size_t)fa0[f] + row];
                const double* ar = aF.data() + (size_t)row * D;
                for (int a = 0; a < n_p * K; ++a) {
                    double aa = ar[a]; if (aa == 0.0) continue;
                    z[a] += wt * aa * rF;
                    for (int b = a; b < n_p * K; ++b) G[(size_t)a * D + b] += wt * aa * ar[b];
                }
            }
        }
        if (fr.has_S && w_S > 0.0) {
            double wt = wf * w_S / 9.0;
            for (int k = 0; k < 9; ++k) {
                double rS = fr.S_ref[k] - S_pred[9 * f + k];
                const double* ar = aS.data() + (size_t)k * D;
                for (int a = 0; a < n_p * K; ++a) {
                    double aa = ar[a]; if (aa == 0.0) continue;
                    z[a] += wt * aa * rS;
                    for (int b = a; b < n_p * K; ++b) G[(size_t)a * D + b] += wt * aa * ar[b];
                }
            }
        }
    }
    for (int a = 0; a < D; ++a)
        for (int b = a + 1; b < D; ++b) G[(size_t)b * D + a] = G[(size_t)a * D + b];

    for (int pr = 0; pr < n_p; ++pr)
        for (int k = 0; k < K; ++k) {
            double rk = 1.0 + std::pow((double)k / 8.0, 4);
            int idx = pr * K + k;
            G[(size_t)idx * D + idx] += ridge * rk * std::max(1.0, G[(size_t)idx * D + idx]);
        }
    for (int s = 0; s < S; ++s) {
        int idx = n_p * K + s;
        G[(size_t)idx * D + idx] += 1e-10;
    }

    if (!solve_spd_cholesky(G, z, D)) return false;
    std::memset(pcal_out, 0, sizeof(double) * TCU_MAX_SYM_PAIRS * TCU_MAX_PDEG);
    for (int pr = 0; pr < n_p; ++pr)
        for (int k = 0; k < K; ++k) pcal_out[pr][k] = z[pr * K + k];
    for (int s = 0; s < S; ++s) cfg.e0[s] += z[n_p * K + s];
    return true;
}

// =============================================================================
// Comprehensive Float64 Gradcheck (O(3) + Central-FD F, S, and dL/dTheta)
// =============================================================================
static bool run_single_gradcheck(const Frame& fr_orig, TcuModelConfig cfg, const char* label, bool compress_pair = false) {
    if (sizeof(TcuReal) != 8) {
        fprintf(stderr, "WARNING: --gradcheck running on FP32 binary! Use tc_unimp_train_f64_sm120 (-DTCU_F64) for exact FP64 verification.\n");
    }
    cfg.scale = 0.75;
    cfg.reset_std();
    cfg.finalize(kCovRad);
    Frame fr = fr_orig;
    if (compress_pair && fr.N >= 2) {
        int i0 = 0, j0 = 1;
        double best_r = 1e9, best_dx = 1.0, best_dy = 0.0, best_dz = 0.0;
        bool found_cap = false;
        for (int i = 0; i < fr.N; ++i) {
            for (int j = i + 1; j < fr.N; ++j) {
                double dx = fr.pos[3*j+0] - fr.pos[3*i+0];
                double dy = fr.pos[3*j+1] - fr.pos[3*i+1];
                double dz = fr.pos[3*j+2] - fr.pos[3*i+2];
                if (fr.pbc[0] || fr.pbc[1] || fr.pbc[2]) {
                    double fx = dx*fr.cell_inv[0] + dy*fr.cell_inv[3] + dz*fr.cell_inv[6];
                    double fy = dx*fr.cell_inv[1] + dy*fr.cell_inv[4] + dz*fr.cell_inv[7];
                    double fz = dx*fr.cell_inv[2] + dy*fr.cell_inv[5] + dz*fr.cell_inv[8];
                    if (fr.pbc[0]) fx -= std::round(fx);
                    if (fr.pbc[1]) fy -= std::round(fy);
                    if (fr.pbc[2]) fz -= std::round(fz);
                    dx = fx*fr.cell[0] + fy*fr.cell[3] + fz*fr.cell[6];
                    dy = fx*fr.cell[1] + fy*fr.cell[4] + fz*fr.cell[7];
                    dz = fx*fr.cell[2] + fy*fr.cell[5] + fz*fr.cell[8];
                }
                double r = std::sqrt(dx*dx + dy*dy + dz*dz);
                bool is_cap = (cfg.cap_oo && cfg.cap_R[fr.sp[i] * cfg.n_sp + fr.sp[j]] > 0.0);
                if (r > 0.5) {
                    if ((is_cap && !found_cap) || (is_cap == found_cap && r < best_r)) {
                        found_cap = is_cap; best_r = r; i0 = i; j0 = j;
                        best_dx = dx; best_dy = dy; best_dz = dz;
                    }
                }
            }
        }
        double rs = cfg.zbl_rs[fr.sp[i0] * cfg.n_sp + fr.sp[j0]];
        double target_r = (rs > 0.5) ? (0.82 * rs) : 0.78;
        if (found_cap) {
            double Rcap = cfg.cap_R[fr.sp[i0] * cfg.n_sp + fr.sp[j0]];
            target_r = Rcap - 0.9 * cfg.cap_w;
        }
        if (best_r > 1e-6) {
            double shift = (target_r - best_r) / best_r;
            fr.pos[3*j0 + 0] += shift * best_dx;
            fr.pos[3*j0 + 1] += shift * best_dy;
            fr.pos[3*j0 + 2] += shift * best_dz;
        }
    }
    fr.e0_sum = 0.0; for (int s : fr.sp) fr.e0_sum += cfg.e0[s];
    fr.has_E = true; fr.has_F = true; fr.has_S = true;
    fr.weight = 1.0;

    std::vector<double> P;
    init_params(cfg, P, 12345ULL);
    double zero_pcal[TCU_MAX_SYM_PAIRS][TCU_MAX_PDEG] = {};
    upload_pcal(0, TCU_MAX_PDEG, zero_pcal);

    TcuWorkspace<TcuReal> ws;
    ws.init_params_and_opt(cfg, P, false);

    if (cfg.std_feat == 1) {
        Frame fcal = fr;
        precompute_frame_csr(fcal, cfg);
        std::vector<Frame> vcal = {fcal};
        GpuDataset<TcuReal> dscal;
        dscal.upload(vcal, cfg);
        calibrate_feature_std(ws, dscal, vcal, cfg, ws.d_p, {}, true);
    }
    auto eval_frame = [&](const Frame& f_in, std::vector<double>& Ea_o, double& E_ml_o, std::vector<double>& F_o, double S_o[9]) {
        Frame ft = f_in;
        precompute_frame_csr(ft, cfg);
        std::vector<Frame> vf = {ft};
        GpuDataset<TcuReal> ds; ds.upload(vf, cfg);
        int idx0 = 0; BatchDesc bm = ds.make_meta(&idx0, 1);
        gather_and_primal_efs(ws, ds, bm, cfg, ws.d_p);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<TcuReal> hE(ft.N), hF(3 * ft.N), hV(9 * ft.N);
        CUDA_CHECK(cudaMemcpy(hE.data(), ws.d_Eatom, ft.N * sizeof(TcuReal), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hF.data(), ws.d_F, 3 * ft.N * sizeof(TcuReal), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hV.data(), ws.d_vir, 9 * ft.N * sizeof(TcuReal), cudaMemcpyDeviceToHost));
        Ea_o.assign(ft.N, 0.0);
        F_o.assign(3 * ft.N, 0.0);
        E_ml_o = 0.0; double vv[9] = {};
        for (int s = 0; s < cfg.n_sp; ++s) {
            int ba0 = bm.f_sp_batch_a0[0][s];
            int la0 = ds.f_sp_loc_a0[0][s];
            int cnt = bm.f_sp_cnt[0][s];
            for (int loc = 0; loc < cnt; ++loc) {
                int i = ba0 + loc;
                int oi = ds.orig_loc[la0 + loc];
                Ea_o[oi] = (double)hE[i];
                E_ml_o += Ea_o[oi];
                for (int c = 0; c < 3; ++c) F_o[3 * oi + c] = (double)hF[3 * i + c];
                for (int k = 0; k < 9; ++k) vv[k] += (double)hV[9 * i + k];
            }
        }
        for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) S_o[3*a + b] = 0.5 * (vv[3*a + b] + vv[3*b + a]) / ft.V;
    };

    double E0 = 0.0, S0[9] = {};
    std::vector<double> Ea0, F0;
    eval_frame(fr, Ea0, E0, F0, S0);
    double max_F_mag = 0.0;
    for (double fv : F0) max_F_mag = std::max(max_F_mag, std::fabs(fv));

    // 1. O(3) invariance: proper rotation R (det=+1) AND improper roto-inversion -R (det=-1)
    double ax[3] = {0.37, -0.81, 0.45475268};
    double an = std::sqrt(ax[0]*ax[0] + ax[1]*ax[1] + ax[2]*ax[2]);
    for (int c = 0; c < 3; ++c) ax[c] /= an;
    double th = 1.137, ct = std::cos(th), st = std::sin(th), omc = 1.0 - ct;
    double R_so3[9] = {
        ct + ax[0]*ax[0]*omc,          ax[0]*ax[1]*omc - ax[2]*st, ax[0]*ax[2]*omc + ax[1]*st,
        ax[1]*ax[0]*omc + ax[2]*st,    ct + ax[1]*ax[1]*omc,       ax[1]*ax[2]*omc - ax[0]*st,
        ax[2]*ax[0]*omc - ax[1]*st,    ax[2]*ax[1]*omc + ax[0]*st, ct + ax[2]*ax[2]*omc
    };
    double o3_E_err = 0.0, o3_F_err = 0.0, o3_S_err = 0.0;
    for (int sign : {+1, -1}) {
        double R[9]; for (int k = 0; k < 9; ++k) R[k] = sign * R_so3[k];
        Frame frot = fr;
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c) {
                double s = 0.0; for (int k = 0; k < 3; ++k) s += fr.cell[3*r + k] * R[3*c + k];
                frot.cell[3*r + c] = s;
            }
        double det; invert3x3(frot.cell, frot.cell_inv, det); frot.V = std::fabs(det);
        for (int i = 0; i < fr.N; ++i)
            for (int c = 0; c < 3; ++c) {
                double s = 0.0; for (int k = 0; k < 3; ++k) s += fr.pos[3*i + k] * R[3*c + k];
                frot.pos[3*i + c] = s;
            }
        double Er = 0.0, Sr[9] = {}; std::vector<double> Ear, Fr;
        eval_frame(frot, Ear, Er, Fr, Sr);
        double dE_o3 = 0.0;
        for (int i = 0; i < fr.N; ++i) dE_o3 += (Ear[i] - Ea0[i]);
        o3_E_err = std::max(o3_E_err, std::fabs(dE_o3));
        for (int i = 0; i < fr.N; ++i)
            for (int c = 0; c < 3; ++c) {
                double rf = 0.0; for (int k = 0; k < 3; ++k) rf += R[3*c + k] * F0[3*i + k];
                o3_F_err = std::max(o3_F_err, std::fabs(Fr[3*i + c] - rf));
            }
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) {
                double rsr = 0.0;
                for (int p = 0; p < 3; ++p) for (int q = 0; q < 3; ++q) rsr += R[3*a + p] * S0[3*p + q] * R[3*b + q];
                o3_S_err = std::max(o3_S_err, std::fabs(Sr[3*a + b] - rsr));
            }
    }

    // 2. Central-FD Forces
    double h_x = 2e-6, max_ferr = 0.0;
    std::vector<int> f_atoms = {0};
    for (int s = 1; s < cfg.n_sp; ++s) {
        for (int i = 0; i < fr.N; ++i) if (fr.sp[i] == s) { f_atoms.push_back(i); break; }
    }
    if ((int)f_atoms.size() < 2 && fr.N > 1) f_atoms.push_back(fr.N - 1);
    for (int atom : f_atoms) {
        for (int c = 0; c < 3; ++c) {
            Frame fp = fr, fm = fr; fp.pos[3*atom + c] += h_x; fm.pos[3*atom + c] -= h_x;
            double Ep, Em, Sp[9], Sm[9]; std::vector<double> Eap, Eam, Fp, Fm;
            eval_frame(fp, Eap, Ep, Fp, Sp); eval_frame(fm, Eam, Em, Fm, Sm);
            double dE = 0.0;
            for (int i = 0; i < fr.N; ++i) dE += (Eap[i] - Eam[i]);
            double f_fd = -dE / (2.0 * h_x);
            max_ferr = std::max(max_ferr, std::fabs(F0[3*atom + c] - f_fd));
        }
    }

    // 3. Central-FD Stress / Virial
    double max_serr = 0.0;
    for (int a = 0; a < 3; ++a)
        for (int b = a; b < 3; ++b) {
            double eps[9] = {};
            if (a == b) eps[3*a + a] = h_x; else { eps[3*a + b] = 0.5*h_x; eps[3*b + a] = 0.5*h_x; }
            auto deform = [&](int sign) {
                Frame fd = fr;
                double M[9] = {1,0,0, 0,1,0, 0,0,1};
                for (int k = 0; k < 9; ++k) M[k] += sign * eps[k];
                for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) {
                    double s = 0; for (int k = 0; k < 3; ++k) s += fr.cell[3*r + k] * M[3*c + k];
                    fd.cell[3*r + c] = s;
                }
                double det; invert3x3(fd.cell, fd.cell_inv, det); fd.V = std::fabs(det);
                for (int i = 0; i < fr.N; ++i) for (int c = 0; c < 3; ++c) {
                    double s = 0; for (int k = 0; k < 3; ++k) s += fr.pos[3*i + k] * M[3*c + k];
                    fd.pos[3*i + c] = s;
                }
                return fd;
            };
            double Ep, Em, Sp[9], Sm[9]; std::vector<double> Eap, Eam, Fp, Fm;
            eval_frame(deform(+1), Eap, Ep, Fp, Sp); eval_frame(deform(-1), Eam, Em, Fm, Sm);
            double dE = 0.0;
            for (int i = 0; i < fr.N; ++i) dE += (Eap[i] - Eam[i]);
            double s_fd = dE / (2.0 * h_x * fr.V);
            max_serr = std::max(max_serr, std::fabs(S0[3*a + b] - s_fd));
        }

    // 4. Central-FD Parameter Gradients dL/dTheta (all active blocks!)
    precompute_frame_csr(fr, cfg);
    std::vector<Frame> vf = {fr};
    GpuDataset<TcuReal> ds; ds.upload(vf, cfg);
    int idx0 = 0; BatchDesc bm = ds.make_meta(&idx0, 1);
    const double inv_r2 = 1.0 / (0.7 * 0.7), w_E = 1.0, w_F = 100.0, w_S = 40.0;

    auto eval_loss = [&](const std::vector<double>& pv, bool need_grad, std::vector<double>& g_out) {
        ws.upload_params(pv);
        gather_and_primal_efs(ws, ds, bm, cfg, ws.d_p);
        CUDA_CHECK(cudaMemset(ws.d_loss, 0, sizeof(double)));
        k_tcu_loss_and_seed<TcuReal><<<bm.B, 128>>>(ws.d_bmeta, inv_r2, w_E, w_F, w_S, ws.d_Eatom, ws.d_F, ws.d_vir, ws.d_bFref,
                                                    ds.d_Eref, ds.d_Sref, ds.d_V, ds.d_wt, ds.d_hasE, ds.d_hasF, ds.d_hasS,
                                                    ws.d_fwE, ws.d_ur, ws.d_ueps, ws.d_loss);
        if (need_grad) run_dual_grad(ws, ds, bm, cfg, ws.d_p);
        CUDA_CHECK(cudaDeviceSynchronize());
        double lval = 0.0;
        CUDA_CHECK(cudaMemcpy(&lval, ws.d_loss, sizeof(double), cudaMemcpyDeviceToHost));
        if (need_grad) ws.download_grads(g_out);
        return lval;
    };

    std::vector<double> g_an;
    double L0 = eval_loss(P, true, g_an);
    double g2sum = 0.0;
    for (double gv : g_an) g2sum += gv * gv;
    double grad_rms = std::sqrt(g2sum / std::max(1, (int)g_an.size()));

    int sp_act = fr.sp[0], sp_masked = -1;
    for (int s : fr.sp) {
        if (!(cfg.sr_lmax1 && cfg.sp_z[s] == cfg.lmax1_z)) { sp_act = s; break; }
    }
    for (int s : fr.sp) {
        if (cfg.sr_lmax1 && cfg.sp_z[s] == cfg.lmax1_z) { sp_masked = s; break; }
    }
    int sp_b = sp_act;
    for (int s : fr.sp) if (s != sp_act) { sp_b = s; break; }
    int symp = tcu_sym_pair(sp_act, sp_b);
    int p1   = (cfg.sp1 == 1) ? symp : (sp_act * cfg.n_sp + sp_b);
    int p2   = (cfg.sp2 == 1) ? symp : (sp_act * cfg.n_sp + sp_b);
    int csp  = cfg.shared_c ? 0 : sp_act;

    std::vector<std::pair<std::string, int>> checks;
    checks.push_back({"Wrad1_l0", cfg.off.Wrad1 + (p1 * cfg.r1_tot + 1) * TCU_NB + 3});
    checks.push_back({"Wrad1_l1", cfg.off.Wrad1 + (p1 * cfg.r1_tot + 5) * TCU_NB + 4});
    checks.push_back({"Wrad1_l2", cfg.off.Wrad1 + (p1 * cfg.r1_tot + 9) * TCU_NB + 5});
    if (cfg.lmax == 3)
        checks.push_back({"Wrad1_l3", cfg.off.Wrad1 + (p1 * cfg.r1_tot + 12) * TCU_NB + 2});
    if (cfg.sp1 == 2 && sp_act != sp_b) {
        int p1_rev = sp_b * cfg.n_sp + sp_act;
        checks.push_back({"Wrad1_rev", cfg.off.Wrad1 + (p1_rev * cfg.r1_tot + 5) * TCU_NB + 4});
    }
    if (cfg.use_ez)
        checks.push_back({"ez", cfg.off.ez + sp_b * cfg.cg_eff + (cfg.cg_eff - 1)});
    checks.push_back({"Pv1", cfg.off.Pv1 + sp_act * (TCU_R1_1 * cfg.cg_eff) * TCU_KV1 + 3});
    checks.push_back({"Pq1", cfg.off.Pq1 + sp_act * (TCU_R1_2 * cfg.cg_eff) * TCU_KQ1 + 2});
    if (cfg.lmax == 3)
        checks.push_back({"Po1", cfg.off.Po1 + sp_act * (TCU_R1_3 * cfg.cg_eff) * TCU_KO1 + 1});
    if (sp_masked >= 0)
        checks.push_back({"Pq1_SrMasked", cfg.off.Pq1 + sp_masked * (TCU_R1_2 * cfg.cg_eff) * TCU_KQ1 + 1});
    checks.push_back({"W1_1", cfg.off.W1_1 + sp_act * cfg.s1_in * cfg.h1 + (cfg.s1_in - 3) * cfg.h1 + std::min(2, cfg.h1 - 1)});
    checks.push_back({"b1_1", cfg.off.b1_1 + sp_act * cfg.h1 + std::min(1, cfg.h1 - 1)});
    checks.push_back({"W1_2", cfg.off.W1_2 + sp_act * cfg.h1 * cfg.s1_out + std::min(2, cfg.h1 - 1) * cfg.s1_out + (cfg.s1_out - 2)});
    checks.push_back({"b1_2", cfg.off.b1_2 + sp_act * cfg.s1_out + 0});
    checks.push_back({"Wrad2_s", cfg.off.Wrad2 + (p2 * cfg.r2_tot + 0) * TCU_NB + 4});
    checks.push_back({"Wrad2_p", cfg.off.Wrad2 + (p2 * cfg.r2_tot + cfg.r2_0) * TCU_NB + 3});
    if (cfg.r2_2 > 0)
        checks.push_back({"Wrad2_d", cfg.off.Wrad2 + (p2 * cfg.r2_tot + cfg.r2_0 + cfg.r2_1) * TCU_NB + 2});
    if (cfg.pair_p > 0)
        checks.push_back({"pair_p", cfg.off.pair_p + symp * cfg.pair_p + std::min(2, cfg.pair_p - 1)});
    if (cfg.dy0 > 0)
        checks.push_back({"C0", cfg.off.C0 + csp * cfg.n_cg_sc * cfg.dy0 + (cfg.n_cg_sc - 1) * cfg.dy0 + (cfg.dy0 - 1)});
    if (cfg.dy1 > 0)
        checks.push_back({"C1", cfg.off.C1 + csp * cfg.n_cg_vc * cfg.dy1 + (cfg.n_cg_vc - 1) * cfg.dy1 + (cfg.dy1 - 1)});
    if (cfg.dy2 > 0)
        checks.push_back({"C2", cfg.off.C2 + csp * cfg.n_cg_qd * cfg.dy2 + (cfg.n_cg_qd - 1) * cfg.dy2 + 0});
    if (cfg.h1_skip)
        checks.push_back({"W2_1_h1", cfg.off.W2_1 + sp_act * cfg.s2_mlp_in * cfg.h2 + std::min(1, cfg.h1 - 1) * cfg.h2 + std::min(2, cfg.h2 - 1)});
    checks.push_back({"W2_1_in2", cfg.off.W2_1 + sp_act * cfg.s2_mlp_in * cfg.h2 + (cfg.s2_mlp_in - 1) * cfg.h2 + std::min(3, cfg.h2 - 1)});
    checks.push_back({"b2_1", cfg.off.b2_1 + sp_act * cfg.h2 + std::min(2, cfg.h2 - 1)});
    checks.push_back({"W2_2", cfg.off.W2_2 + sp_act * cfg.h2 + std::min(1, cfg.h2 - 1)});
    checks.push_back({"b2_2", cfg.off.b2_2 + sp_act});
    if (cfg.l2_skip) {
        checks.push_back({"u2lin_0", cfg.off.u2lin + sp_act * cfg.s2_in + 0});
        checks.push_back({"u2lin_end", cfg.off.u2lin + sp_act * cfg.s2_in + (cfg.s2_in - 1)});
    }
    if (cfg.r_long > 0) {
        const int symp_aa = tcu_sym_pair(sp_act, sp_act);
        checks.push_back({"Wlong_r0", cfg.off.Wrad_long + (symp * TCU_R_LONG + 0) * TCU_NB + 3});
        checks.push_back({"Wlong_r3", cfg.off.Wrad_long + (symp * TCU_R_LONG + 3) * TCU_NB + 7});
        checks.push_back({"Wlong_aa", cfg.off.Wrad_long + (symp_aa * TCU_R_LONG + 1) * TCU_NB + 0});
        if (cfg.use_ez) checks.push_back({"ez_act0", cfg.off.ez + sp_act * cfg.cg_eff + 0});
        checks.push_back({"W1_1_long", cfg.off.W1_1 + sp_act * cfg.s1_in * cfg.h1 + (cfg.s1_in - 1) * cfg.h1 + 0});
        checks.push_back({"W2_1_long", cfg.off.W2_1 + sp_act * cfg.s2_mlp_in * cfg.h2 + (cfg.s2_mlp_in - cfg.n_long) * cfg.h2 + std::min(1, cfg.h2 - 1)});
    }

    double h_p = 1e-5;
    double max_perr = 0.0, max_prel = 0.0;
    double rel_floor = std::max(1e-4, 1e-3 * grad_rms);
    std::vector<double> gd;
    for (const auto& kv : checks) {
        int pi = kv.second;
        double orig = P[pi];
        P[pi] = orig + h_p; double lp = eval_loss(P, false, gd);
        P[pi] = orig - h_p; double lm = eval_loss(P, false, gd);
        P[pi] = orig;
        double g_fd = (lp - lm) / (2.0 * h_p);
        double err = std::fabs(g_an[pi] - g_fd);
        double den = std::max({std::fabs(g_an[pi]), std::fabs(g_fd), rel_floor});
        double rel = err / den;
        max_perr = std::max(max_perr, err);
        max_prel = std::max(max_prel, rel);
        if (rel > 1e-6)
            printf("    [!] %-12s idx=%5d an=%+.8e fd=%+.8e err=%.2e rel=%.2e\n", kv.first.c_str(), pi, g_an[pi], g_fd, err, rel);
    }

    bool pass = (o3_E_err < 1e-11 && o3_F_err < 1e-11 && o3_S_err < 1e-11 &&
                 max_ferr < 1e-8 && max_serr < 1e-6 && max_prel < 1e-5);
    printf("GRADCHECK [%s] (m2=%d n2=%d sp1=%d sp2=%d sc=%d L=%d cg=%d/%d sr1=%d h=%d/%d std=%d h1s=%d l2s=%d rcp=%.2f rcl=%.2f/src%d rs_ovr=%d zbl=%d pkt=%s cap=%d params=%d):\n"
           "  O(3) E=%.2e F=%.2e S=%.2e | max|F|=%.2e FD_F=%.2e FD_S=%.2e | L0=%.2e g_rms=%.2e dL/dTh abs=%.2e rel=%.2e -> %s\n",
           label, cfg.m2, cfg.n2, cfg.sp1, cfg.sp2, cfg.shared_c, cfg.lmax, cfg.cg, cfg.cg_eff, cfg.sr_lmax1,
           cfg.h1, cfg.h2, cfg.std_feat, cfg.h1_skip, cfg.l2_skip, cfg.rc_pair, cfg.rc_long, tcu_long_src(cfg), cfg.n_rs_ovr, cfg.zbl_on,
           cfg.packet == TCU_PKT_HEA_VEC ? "hea-vec" : "multipole", cfg.cap_oo, cfg.off.total,
           o3_E_err, o3_F_err, o3_S_err, max_F_mag, max_ferr, max_serr, L0, grad_rms, max_perr, max_prel, pass ? "PASS" : "FAIL");
    return pass;
}

// =============================================================================
// Main Driver (100% CLI & Output Compatible!)
// =============================================================================
int main(int argc, char** argv) {
    std::string tr_path, va_path, te_path, save_path, load_path, name = "tc_unimp_v2";
    std::string opt_str = "soap", pkt_str = "multipole";
    std::vector<std::pair<std::string, std::string>> extras;
    std::vector<std::pair<std::string, double>> rweights;
    std::vector<std::string> scale_excl;

    TcuModelConfig cfg;
    double warp2_arg = -1.0;
    int epochs = 1000, bs = 4, print_every = 200, seed = 1, soap_every = 8;
    int do_refit_e0 = 1, do_pair_cal = 0;
    double lr_peak = 0.01, lr_final = 5e-5, wd = 1e-4, grad_clip = 1.0;
    double soap_b1 = 0.98, soap_b2 = 0.98, adam_b1 = 0.85, adam_b2 = 0.96, ema_decay = 0.96;
    double w_E = 1.0, w_e_tail = 400.0, w_F = 100.0, w_S = 40.0, tail_start_frac = 0.75;
    double pair_cal_ridge = 1e-4;
    bool do_gradcheck = false, do_gradcheck_suite = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return (i + 1 < argc) ? std::string(argv[++i]) : std::string(); };
        if      (a == "--train") tr_path = next();
        else if (a == "--valid") va_path = next();
        else if (a == "--test")  te_path = next();
        else if (a == "--extra") { std::string v = next(); auto p = v.find('='); extras.push_back({v.substr(0, p), v.substr(p + 1)}); }
        else if (a == "--regime-weight") { std::string v = next(); auto p = v.find('='); rweights.push_back({v.substr(0, p), std::stod(v.substr(p + 1))}); }
        else if (a == "--scale-exclude-regime") scale_excl.push_back(next());
        else if (a == "--rc1") cfg.rc1 = std::stod(next());
        else if (a == "--rc2") cfg.rc2 = std::stod(next());
        else if (a == "--rc-pair") cfg.rc_pair = std::stod(next());
        else if (a == "--rc-long") cfg.rc_long = std::stod(next());
        else if (a == "--rs-pair") {
            // Loup-T syntax: "[s:]Za-Zb=rs,Zc-Zd=rs,..." (Z as integer or element symbol); applied symmetrically in finalize()
            std::string v = next();
            v.erase(std::remove_if(v.begin(), v.end(), [](unsigned char ch) { return std::isspace(ch) != 0; }), v.end());
            if (v.size() >= 2 && (v[0] == 's' || v[0] == 'S') && v[1] == ':') v = v.substr(2);
            std::stringstream ss(v);
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                if (tok.empty()) continue;
                size_t pd = tok.find('-'), pe = tok.find('=');
                if (pd == std::string::npos || pe == std::string::npos || pd == 0 || pe < pd + 2 || pe + 1 >= tok.size()) {
                    fprintf(stderr, "Bad --rs-pair token '%s' (want Za-Zb=rs)\n", tok.c_str()); std::exit(1);
                }
                auto parse_z = [&](const std::string& s) -> int {
                    int z = sym_to_z(s);
                    if (z < 0) {
                        char* endp = nullptr;
                        long zl = std::strtol(s.c_str(), &endp, 10);
                        if (endp == s.c_str() || *endp != '\0' || zl < 1 || zl > 86) {
                            fprintf(stderr, "Bad --rs-pair element '%s'\n", s.c_str()); std::exit(1);
                        }
                        z = (int)zl;
                    }
                    return z;
                };
                int za = parse_z(tok.substr(0, pd));
                int zb = parse_z(tok.substr(pd + 1, pe - pd - 1));
                double rs = std::stod(tok.substr(pe + 1));
                int k = -1;
                for (int q = 0; q < cfg.n_rs_ovr; ++q)
                    if ((cfg.rs_ovr_za[q] == za && cfg.rs_ovr_zb[q] == zb) || (cfg.rs_ovr_za[q] == zb && cfg.rs_ovr_zb[q] == za)) k = q;
                if (k < 0) {
                    if (cfg.n_rs_ovr >= TCU_MAX_RS_OVR) { fprintf(stderr, "Too many --rs-pair overrides (max %d)\n", TCU_MAX_RS_OVR); std::exit(1); }
                    k = cfg.n_rs_ovr++;
                }
                cfg.rs_ovr_za[k] = za; cfg.rs_ovr_zb[k] = zb; cfg.rs_ovr_val[k] = rs;
            }
        }
        else if (a == "--warp" || a == "--warp-a") cfg.warp1 = std::stod(next());
        else if (a == "--warp2") warp2_arg = std::stod(next());
        else if (a == "--lmax") cfg.lmax = std::stoi(next());
        else if (a == "--cg") cfg.cg = std::stoi(next());
        else if (a == "--sr-lmax1") cfg.sr_lmax1 = std::stoi(next());
        else if (a == "--lmax1-z") cfg.lmax1_z = std::stoi(next());
        else if (a == "--h1") cfg.h1 = std::stoi(next());
        else if (a == "--h2") cfg.h2 = std::stoi(next());
        else if (a == "--packet") pkt_str = next();
        else if (a == "--n2") cfg.n2 = std::stoi(next());
        else if (a == "--m2") cfg.m2 = std::stoi(next());
        else if (a == "--sp1") cfg.sp1 = std::stoi(next());
        else if (a == "--sp2") cfg.sp2 = std::stoi(next());
        else if (a == "--shared-c") cfg.shared_c = std::stoi(next());
        else if (a == "--std-feat") cfg.std_feat = std::stoi(next());
        else if (a == "--h1-skip") cfg.h1_skip = std::stoi(next());
        else if (a == "--l2-skip") cfg.l2_skip = std::stoi(next());
        else if (a == "--pair-p") cfg.pair_p = std::stoi(next());
        else if (a == "--zbl-rc") cfg.zbl_rc = std::stod(next());
        else if (a == "--no-zbl") cfg.zbl_rc = 0.0;
        else if (a == "--z-c") cfg.z_c = std::stod(next());
        else if (a == "--cap-oo") cfg.cap_oo = std::stoi(next());
        else if (a == "--opt") opt_str = next();
        else if (a == "--epochs") epochs = std::stoi(next());
        else if (a == "--bs") bs = std::stoi(next());
        else if (a == "--lr-peak") lr_peak = std::stod(next());
        else if (a == "--lr-final") lr_final = std::stod(next());
        else if (a == "--wd") wd = std::stod(next());
        else if (a == "--grad-clip") grad_clip = std::stod(next());
        else if (a == "--soap-every") soap_every = std::stoi(next());
        else if (a == "--soap-b1") soap_b1 = std::stod(next());
        else if (a == "--soap-b2") soap_b2 = std::stod(next());
        else if (a == "--adam-b1") adam_b1 = std::stod(next());
        else if (a == "--adam-b2") adam_b2 = std::stod(next());
        else if (a == "--ema" || a == "--ema-decay") ema_decay = std::stod(next());
        else if (a == "--w-e" || a == "--w-ei") w_E = std::stod(next());
        else if (a == "--w-e-tail") w_e_tail = std::stod(next());
        else if (a == "--tail-frac") tail_start_frac = std::stod(next());
        else if (a == "--w-f" || a == "--w-force") w_F = std::stod(next());
        else if (a == "--w-s" || a == "--w-stress") w_S = std::stod(next());
        else if (a == "--seed") seed = std::stoi(next());
        else if (a == "--print-every") print_every = std::stoi(next());
        else if (a == "--save") save_path = next();
        else if (a == "--load") load_path = next();
        else if (a == "--name") name = next();
        else if (a == "--refit-e0") do_refit_e0 = std::stoi(next());
        else if (a == "--pair-cal") do_pair_cal = std::stoi(next());
        else if (a == "--pair-cal-ridge") pair_cal_ridge = std::stod(next());
        else if (a == "--gradcheck") do_gradcheck = true;
        else if (a == "--gradcheck-suite") do_gradcheck_suite = true;
        else { fprintf(stderr, "Unknown flag: %s\n", a.c_str()); std::exit(1); }
    }

    if (tr_path.empty()) {
        fprintf(stderr, "Usage: %s --train <xyz> [--valid <xyz>] [--test <xyz>] [--extra name=xyz] [--gradcheck | --gradcheck-suite] ...\n", argv[0]);
        return 1;
    }
    if (bs < 1 || bs > TCU_MAX_BS) { fprintf(stderr, "Bad bs=%d (need 1..%d)\n", bs, TCU_MAX_BS); return 1; }

    cfg.warp2  = (warp2_arg >= 0.0) ? warp2_arg : cfg.warp1;
    cfg.packet = (pkt_str == "hea-vec" || pkt_str == "hea_vec") ? TCU_PKT_HEA_VEC : TCU_PKT_MULTIPOLE;

    init_gaunt_tables();

    std::vector<int> sp_z;
    auto tr = load_extxyz(tr_path, sp_z, false);
    if (tr.empty()) { fprintf(stderr, "Empty train dataset!\n"); return 1; }
    cfg.n_sp = (int)sp_z.size();
    for (int s = 0; s < cfg.n_sp; ++s) cfg.sp_z[s] = sp_z[s];

    double ATA[TCU_MAX_SP][TCU_MAX_SP] = {}, ATb[TCU_MAX_SP] = {};
    double f2s = 0.0; long long fc = 0;
    for (const auto& fr : tr) {
        if (std::find(scale_excl.begin(), scale_excl.end(), fr.regime) != scale_excl.end()) continue;
        double cnt[TCU_MAX_SP] = {}; for (int s : fr.sp) cnt[s] += 1.0;
        if (fr.has_E)
            for (int a = 0; a < cfg.n_sp; ++a) {
                ATb[a] += cnt[a] * fr.E_ref;
                for (int b = 0; b < cfg.n_sp; ++b) ATA[a][b] += cnt[a] * cnt[b];
            }
        if (fr.has_F) for (double v : fr.F_ref) { f2s += v * v; ++fc; }
    }
    std::vector<double> M_e0(cfg.n_sp * cfg.n_sp), r_e0(cfg.n_sp);
    for (int a = 0; a < cfg.n_sp; ++a) {
        r_e0[a] = ATb[a];
        for (int b = 0; b < cfg.n_sp; ++b) M_e0[a * cfg.n_sp + b] = ATA[a][b] + (a == b ? 1e-3 : 0.0);
    }
    solve_spd_cholesky(M_e0, r_e0, cfg.n_sp);
    for (int a = 0; a < cfg.n_sp; ++a) cfg.e0[a] = r_e0[a];
    double rms_f = std::sqrt(f2s / std::max(1LL, fc));
    if (rms_f < 1e-6) rms_f = 1.0;
    cfg.scale = rms_f;

    cfg.finalize(kCovRad);

    if (do_gradcheck_suite) {
        bool all_ok = true;
        TcuModelConfig c;
        c = cfg; c.rc_long = 0.0; c.m2 = 16; c.n2 = 16; c.sp1 = 1; c.sp2 = 1; c.shared_c = 1; c.lmax = 2; c.sr_lmax1 = 0; c.packet = TCU_PKT_MULTIPOLE; c.cap_oo = 0; c.rc_pair = -1.0; c.std_feat = 1; c.h1_skip = 1; c.l2_skip = 1;
        all_ok &= run_single_gradcheck(tr[0], c, "v2_M16_sp1_shC1_L2", false);

        c = cfg; c.rc_long = 0.0; c.m2 = 8; c.n2 = 8; c.sp1 = 1; c.sp2 = 1; c.shared_c = 1; c.lmax = 2; c.sr_lmax1 = 0; c.packet = TCU_PKT_MULTIPOLE; c.h1 = 24; c.h2 = 16; c.cap_oo = 0; c.rc_pair = -1.0; c.std_feat = 1; c.h1_skip = 1; c.l2_skip = 1;
        all_ok &= run_single_gradcheck(tr[0], c, "Lite_M8_N8_sp1_L2", false);

        c = cfg; c.rc_long = 0.0; c.m2 = 32; c.n2 = 16; c.sp1 = 2; c.sp2 = 2; c.shared_c = 0; c.lmax = 2; c.sr_lmax1 = 0; c.packet = TCU_PKT_MULTIPOLE; c.h1 = 48; c.h2 = 48; c.cap_oo = 0; c.rc_pair = cfg.rc2 + 0.8; c.std_feat = 1; c.h1_skip = 1; c.l2_skip = 1;
        all_ok &= run_single_gradcheck(tr[0], c, "v2_M32_sp12_rcp_perC", false);

        int cg_embed = std::min(2, std::max(1, cfg.n_sp - 1));
        c = cfg; c.rc_long = 0.0; c.m2 = 16; c.n2 = 16; c.sp1 = 1; c.sp2 = 1; c.shared_c = 1; c.lmax = 3; c.sr_lmax1 = 1; c.cg = cg_embed; c.packet = TCU_PKT_MULTIPOLE; c.cap_oo = 0; c.rc_pair = -1.0; c.std_feat = 1; c.h1_skip = 1; c.l2_skip = 1;
        all_ok &= run_single_gradcheck(tr[0], c, "v2_M16_L3_Sr1_ez", false);

        c = cfg; c.rc_long = 0.0; c.m2 = 16; c.n2 = 16; c.sp1 = 1; c.sp2 = 1; c.shared_c = 0; c.lmax = 3; c.sr_lmax1 = 0; c.cg = cg_embed; c.packet = TCU_PKT_HEA_VEC; c.cap_oo = 0; c.rc_pair = -1.0; c.std_feat = 1; c.h1_skip = 1; c.l2_skip = 1;
        all_ok &= run_single_gradcheck(tr[0], c, "HEA_M16_L3_perC_vec", false);

        c = cfg; c.rc_long = 0.0; c.m2 = 16; c.n2 = 16; c.sp1 = 1; c.sp2 = 1; c.shared_c = 1; c.lmax = 2; c.warp1 = 2.0; c.warp2 = 2.0; c.cap_oo = 1; c.rc_pair = -1.0; c.std_feat = 1; c.h1_skip = 1; c.l2_skip = 1;
        all_ok &= run_single_gradcheck(tr[0], c, "ZBL_CapOO_Warp2", true);

        // 7. Two-scale long branch (directional 3.6/3.6 + scalar rc_long=5.5; rc_pair defaults to 5.5 -> long aliases ep)
        //    + ez embedding (cg_embed) + L3 + sr_lmax1 + --rs-pair ZBL overrides on a compressed short contact
        c = cfg; c.rc_long = 0.0; c.m2 = 16; c.n2 = 16; c.sp1 = 1; c.sp2 = 1; c.shared_c = 1; c.lmax = 3; c.sr_lmax1 = 1; c.cg = cg_embed; c.packet = TCU_PKT_MULTIPOLE; c.cap_oo = 0; c.std_feat = 1; c.h1_skip = 1; c.l2_skip = 1;
        c.rc1 = 3.6; c.rc2 = 3.6; c.rc_long = 5.5; c.rc_pair = -1.0;
        c.n_rs_ovr = 2;
        c.rs_ovr_za[0] = cfg.sp_z[0];            c.rs_ovr_zb[0] = cfg.sp_z[cfg.n_sp - 1]; c.rs_ovr_val[0] = 1.35;
        c.rs_ovr_za[1] = cfg.sp_z[cfg.n_sp - 1]; c.rs_ovr_zb[1] = cfg.sp_z[cfg.n_sp - 1]; c.rs_ovr_val[1] = 1.60;
        all_ok &= run_single_gradcheck(tr[0], c, "v2_M16_L3_Sr1_Long55", true);

        // 8. Two-scale long branch on its OWN compact list (rc_pair explicit != rc_long) + one-hot species channels (no ez)
        c = cfg; c.rc_long = 0.0; c.m2 = 8; c.n2 = 8; c.sp1 = 1; c.sp2 = 1; c.shared_c = 1; c.lmax = 2; c.sr_lmax1 = 0; c.cg = TCU_MAX_CG; c.packet = TCU_PKT_MULTIPOLE; c.h1 = 24; c.h2 = 16; c.cap_oo = 0; c.std_feat = 1; c.h1_skip = 1; c.l2_skip = 1;
        c.rc_long = cfg.rc2 + 0.9; c.rc_pair = cfg.rc2 + 0.4; c.n_rs_ovr = 0;
        all_ok &= run_single_gradcheck(tr[0], c, "Lite_M8_LongOwn_noez", false);

        printf("=== GRADCHECK SUITE: %s ===\n", all_ok ? "ALL PASS" : "FAILED");
        return all_ok ? 0 : 2;
    }

    if (do_gradcheck) {
        bool ok = run_single_gradcheck(tr[0], cfg, name.c_str(), false);
        return ok ? 0 : 2;
    }

    auto va = va_path.empty() ? std::vector<Frame>() : load_extxyz(va_path, sp_z, true);
    auto te = te_path.empty() ? std::vector<Frame>() : load_extxyz(te_path, sp_z, true);
    std::vector<std::pair<std::string, std::vector<Frame>>> ex_sets;
    for (auto& kv : extras) ex_sets.push_back({kv.first, load_extxyz(kv.second, sp_z, true)});

    std::vector<double> P_init;
    int has_pcal = 0, pcal_deg = TCU_MAX_PDEG;
    double pcal[TCU_MAX_SYM_PAIRS][TCU_MAX_PDEG] = {};
    if (!load_path.empty()) {
        if (!load_ckpt(load_path, cfg, P_init, has_pcal, pcal_deg, pcal)) {
            fprintf(stderr, "Failed to load checkpoint %s\n", load_path.c_str());
            return 1;
        }
    } else {
        init_params(cfg, P_init, (uint64_t)seed);
    }
    upload_pcal(has_pcal, pcal_deg, pcal);

    auto prep_frames = [&](std::vector<Frame>& fs, bool apply_rweights) {
        for (auto& fr : fs) {
            fr.e0_sum = 0.0;
            for (int s : fr.sp) fr.e0_sum += cfg.e0[s];
            fr.weight = 1.0;
            if (apply_rweights)
                for (auto& kv : rweights) if (fr.regime == kv.first) fr.weight = kv.second;
            precompute_frame_csr(fr, cfg);
        }
    };
    prep_frames(tr, true);
    prep_frames(va, false);
    prep_frames(te, false);
    for (auto& kv : ex_sets) prep_frames(kv.second, false);

    GpuDataset<TcuReal> ds_tr, ds_va, ds_te;
    ds_tr.upload(tr, cfg);
    if (!va.empty()) ds_va.upload(va, cfg);
    if (!te.empty()) ds_te.upload(te, cfg);
    std::vector<GpuDataset<TcuReal>> ds_ex(ex_sets.size());
    for (size_t k = 0; k < ex_sets.size(); ++k) ds_ex[k].upload(ex_sets[k].second, cfg);

    bool use_soap = (opt_str != "adam");
    TcuWorkspace<TcuReal> ws;
    ws.init_params_and_opt(cfg, P_init, use_soap);

    if (load_path.empty() && cfg.std_feat == 1) {
        calibrate_feature_std(ws, ds_tr, tr, cfg, ws.d_p, scale_excl, true);
    }

    printf("tc_unimp_v2 %s [%s]: train=%zu valid=%zu test=%zu sp=%d rms_f=%.4f scale=%.4f rc1=%.2f rc2=%.2f rcp=%.2f rcl=%.2f warp=%.2f/%.2f "
           "L=%d cg=%d/%d sr1=%d h1=%d h2=%d pkt=%s m2=%d n2=%d sp1=%d sp2=%d shC=%d std=%d h1s=%d l2s=%d cap=%d opt=%s params=%d (soap=%d adam=%d)\n",
           name.c_str(), sizeof(TcuReal) == 8 ? "f64" : "f32",
           tr.size(), va.size(), te.size(), cfg.n_sp, rms_f, cfg.scale, cfg.rc1, cfg.rc2, cfg.rc_pair, cfg.rc_long, cfg.warp1, cfg.warp2,
           cfg.lmax, cfg.cg, cfg.cg_eff, cfg.sr_lmax1, cfg.h1, cfg.h2,
           cfg.packet == TCU_PKT_HEA_VEC ? "hea-vec" : "multipole",
           cfg.m2, cfg.n2, cfg.sp1, cfg.sp2, cfg.shared_c, cfg.std_feat, cfg.h1_skip, cfg.l2_skip,
           cfg.cap_oo, use_soap ? "soap" : "adam",
           cfg.off.total, ws.n_soap, ws.n_adam);
    if (cfg.r_long > 0)
        printf("  long branch: rc_long=%.3f r_long=%d n_long=%d (in1 %d -> s1_in=%d, in2 -> s2_in=%d) src=%d Wrad_long=%d params\n",
               cfg.rc_long, cfg.r_long, cfg.n_long, cfg.s1_in - cfg.n_long, cfg.s1_in, cfg.s2_in, tcu_long_src(cfg),
               cfg.n_sym_pairs * TCU_R_LONG * TCU_NB);
    if (cfg.n_rs_ovr > 0) {
        printf("  rs-pair ZBL cutoffs (zbl_on=%d):", cfg.zbl_on);
        for (int a = 0; a < cfg.n_sp; ++a)
            for (int b = a; b < cfg.n_sp; ++b) printf(" %d-%d=%.3f", cfg.sp_z[a], cfg.sp_z[b], cfg.zbl_rs[a * cfg.n_sp + b]);
        printf("\n");
    }
    std::fflush(stdout);

    // Training loop (100% GPU-resident with zero per-step host sync!)
    std::vector<int> perm(tr.size());
    std::iota(perm.begin(), perm.end(), 0);
    uint32_t rng = (uint32_t)seed * 99991u + 17u;
    int tot_batches = (int)((tr.size() + bs - 1) / bs);
    int total_steps = epochs * tot_batches;
    int warmup_steps = std::max(1, (int)(0.05 * total_steps));
    int tail_start = (int)(tail_start_frac * total_steps);
    int step = 0;

    auto t_start = std::chrono::steady_clock::now();
    for (int ep = 1; ep <= epochs; ++ep) {
        for (size_t i = perm.size(); i > 1; --i) {
            rng = 1664525u * rng + 1013904223u;
            std::swap(perm[i - 1], perm[(rng >> 8) % i]);
        }
        bool want_log = (ep == 1 || ep % print_every == 0 || ep == epochs);
        if (want_log) CUDA_CHECK(cudaMemset(ws.d_loss, 0, sizeof(double)));

        for (int b0 = 0; b0 < (int)tr.size(); b0 += bs) {
            int cur_B = std::min(bs, (int)tr.size() - b0);
            BatchDesc bm = ds_tr.make_meta(perm.data() + b0, cur_B);
            ++step;
            bool in_tail = (step > tail_start);
            double tail_frac = in_tail ? ((double)(step - tail_start) / std::max(1, total_steps - tail_start)) : 0.0;
            double wE_cur = (w_E > 0.0) ? (in_tail ? (w_E + (w_e_tail - w_E) * tail_frac) : w_E) : 0.0;
            double wS_cur = (w_S > 0.0) ? (in_tail ? std::max(w_S, 30.0) : w_S) : 0.0;
            double inv_r2 = 1.0 / (rms_f * rms_f * bm.tot_wt);

            gather_and_primal_efs(ws, ds_tr, bm, cfg, ws.d_p);
            k_tcu_loss_and_seed<TcuReal><<<bm.B, 128>>>(ws.d_bmeta, inv_r2, wE_cur, w_F, wS_cur,
                                                        ws.d_Eatom, ws.d_F, ws.d_vir, ws.d_bFref,
                                                        ds_tr.d_Eref, ds_tr.d_Sref, ds_tr.d_V, ds_tr.d_wt,
                                                        ds_tr.d_hasE, ds_tr.d_hasF, ds_tr.d_hasS,
                                                        ws.d_fwE, ws.d_ur, ws.d_ueps, want_log ? ws.d_loss : nullptr);
            run_dual_grad(ws, ds_tr, bm, cfg, ws.d_p);

            double lr;
            if (step <= warmup_steps) lr = lr_peak * (0.05 + 0.95 * ((double)step / warmup_steps));
            else lr = lr_final + 0.5 * (lr_peak - lr_final) * (1.0 + std::cos(3.14159265358979323846 * ((double)(step - warmup_steps) / std::max(1, total_steps - warmup_steps))));

            ws.opt_step(step, lr, wd, grad_clip, soap_every, soap_b1, soap_b2, adam_b1, adam_b2, ema_decay);
        }

        if (want_log) {
            CUDA_CHECK(cudaDeviceSynchronize());
            double ep_loss = 0.0;
            CUDA_CHECK(cudaMemcpy(&ep_loss, ws.d_loss, sizeof(double), cudaMemcpyDeviceToHost));
            double dt_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            printf("  ep %4d/%d | %6.1f s | loss %.5f\n", ep, epochs, dt_s, ep_loss / tot_batches);
            std::fflush(stdout);
        }
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    double train_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();

    EvalStats st_va_raw = va.empty() ? EvalStats{} : eval_dataset(ws, ds_va, va, cfg, false);
    EvalStats st_va_ema = va.empty() ? EvalStats{} : eval_dataset(ws, ds_va, va, cfg, true);
    bool use_ema = (!va.empty() && st_va_ema.F_mev <= st_va_raw.F_mev);
    printf("  eval raw valid=(E=%.3f F=%.3f S=%.3f) | ema valid=(E=%.3f F=%.3f S=%.3f) -> pick %s\n",
           st_va_raw.E_mev, st_va_raw.F_mev, st_va_raw.S_mev,
           st_va_ema.E_mev, st_va_ema.F_mev, st_va_ema.S_mev, use_ema ? "EMA" : "RAW");

    if (do_refit_e0 || do_pair_cal) {
        std::vector<double> E_tr, F_tr, S_tr;
        eval_dataset(ws, ds_tr, tr, cfg, use_ema, &E_tr, do_pair_cal ? &F_tr : nullptr, do_pair_cal ? &S_tr : nullptr);
        if (do_pair_cal) {
            double pcal_fit[TCU_MAX_SYM_PAIRS][TCU_MAX_PDEG] = {};
            double wE_cal = (w_E > 0.0) ? std::max(w_E, 100.0) : 0.0;
            double wS_cal = (w_S > 0.0) ? std::max(w_S, 40.0) : 0.0;
            if (fit_pair_cal_36(cfg, tr, ds_tr.fa0, E_tr, F_tr, S_tr, wE_cal, w_F, wS_cal, pair_cal_ridge, pcal_fit)) {
                for (int pr = 0; pr < TCU_MAX_SYM_PAIRS; ++pr)
                    for (int k = 0; k < TCU_MAX_PDEG; ++k) pcal[pr][k] += pcal_fit[pr][k];
                has_pcal = 1; pcal_deg = TCU_MAX_PDEG;
                upload_pcal(has_pcal, pcal_deg, pcal);
                printf("  applied 36-term joint E/F/S pair calibration + e0 refit (ridge=%.1e)\n", pair_cal_ridge);
            }
        } else if (do_refit_e0) {
            refit_e0_on_train(cfg, tr, E_tr, scale_excl);
            printf("  applied post-training e0 refit\n");
        }
        auto update_e0 = [&](std::vector<Frame>& fs) {
            for (auto& fr : fs) { fr.e0_sum = 0.0; for (int s : fr.sp) fr.e0_sum += cfg.e0[s]; }
        };
        update_e0(tr); update_e0(va); update_e0(te);
        for (auto& kv : ex_sets) update_e0(kv.second);
    }

    EvalStats st_va = va.empty() ? EvalStats{} : eval_dataset(ws, ds_va, va, cfg, use_ema);
    EvalStats st_te = te.empty() ? EvalStats{} : eval_dataset(ws, ds_te, te, cfg, use_ema);

    printf("RESULT {\"name\": \"%s\", \"train_s\": %.3f, \"params\": %d, \"picked\": \"%s\", "
           "\"m2\": %d, \"n2\": %d, \"sp1\": %d, \"sp2\": %d, \"shared_c\": %d, \"lmax\": %d, \"cg\": %d, \"sr_lmax1\": %d, "
           "\"h1\": %d, \"h2\": %d, \"std_feat\": %d, \"h1_skip\": %d, \"l2_skip\": %d, \"scale\": %.6f, "
           "\"rc1\": %.3f, \"rc2\": %.3f, \"rc_pair\": %.3f, \"rc_long\": %.3f, \"warp\": %.3f, \"packet\": \"%s\", \"pair_cal\": %d, "
           "\"valid_F\": %.6f, \"valid_E\": %.6f, \"valid_S\": %.6f, "
           "\"test_F\": %.6f, \"test_E\": %.6f, \"test_S\": %.6f",
           name.c_str(), train_s, cfg.off.total, use_ema ? "ema" : "raw",
           cfg.m2, cfg.n2, cfg.sp1, cfg.sp2, cfg.shared_c, cfg.lmax, cfg.cg_eff, cfg.sr_lmax1,
           cfg.h1, cfg.h2, cfg.std_feat, cfg.h1_skip, cfg.l2_skip, cfg.scale,
           cfg.rc1, cfg.rc2, cfg.rc_pair, cfg.rc_long, cfg.warp1, cfg.packet == TCU_PKT_HEA_VEC ? "hea-vec" : "multipole", has_pcal,
           st_va.F_mev, st_va.E_mev, st_va.S_mev, st_te.F_mev, st_te.E_mev, st_te.S_mev);
    for (size_t k = 0; k < ex_sets.size(); ++k) {
        EvalStats st_ex = eval_dataset(ws, ds_ex[k], ex_sets[k].second, cfg, use_ema);
        printf(", \"%s_F\": %.6f, \"%s_E\": %.6f, \"%s_S\": %.6f",
               ex_sets[k].first.c_str(), st_ex.F_mev, ex_sets[k].first.c_str(), st_ex.E_mev, ex_sets[k].first.c_str(), st_ex.S_mev);
    }
    printf("}\n");

    if (!save_path.empty()) {
        std::vector<double> p_best;
        ws.download_params(p_best, use_ema);
        if (!save_ckpt(save_path, cfg, p_best, has_pcal, pcal_deg, pcal)) {
            fprintf(stderr, "Failed to save checkpoint to %s\n", save_path.c_str());
            return 1;
        }
    }
    return 0;
}
