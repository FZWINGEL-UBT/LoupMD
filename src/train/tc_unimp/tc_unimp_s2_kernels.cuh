#pragma once
// ============================================================================
// tc_unimp_s2_kernels.cuh — Stage-2 Zero-Atomic Dual-Factor TC Kernels
// (M2=16 AND M2=32, sp2=1, exact perC via species-partitioned K=16 tiles,
// Cartesian qxx..qyz matching tc_unimp_core.cuh, FP32 pair_p+pcal LUT,
// ZBL sw weighting), Stage-2 Atom Kernel (H1/H2 in {32,48}, h1_skip, l2_skip,
// G_long tail, PACK64), and Zero-rsqrt Two-Scale Long Branch (R_long=4).
// ============================================================================

#include "tc_unimp_s1_kernels.cuh"

namespace tcu_md {

// ---- PTX Tensor Core intrinsics (sm_80 / sm_89 / sm_120) ----
__device__ __forceinline__ void md_mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)d; (void)a; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void md_ldsm_x4(uint32_t (&r)[4], const void* smem_ptr) {
#if __CUDA_ARCH__ >= 750
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
#else
    (void)smem_ptr; r[0] = r[1] = r[2] = r[3] = 0;
#endif
}

__device__ __forceinline__ void md_ldsm_x4_t(uint32_t (&r)[4], const void* smem_ptr) {
#if __CUDA_ARCH__ >= 750
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
#else
    (void)smem_ptr; r[0] = r[1] = r[2] = r[3] = 0;
#endif
}

__device__ __forceinline__ uint32_t md_h2u(__half2 h) { return *reinterpret_cast<const uint32_t*>(&h); }

__device__ __forceinline__ uint4 md_pack_h8(
    float f0, float f1, float f2, float f3, float f4, float f5, float f6, float f7)
{
    __half2 h0 = __floats2half2_rn(f0, f1), h1 = __floats2half2_rn(f2, f3);
    __half2 h2 = __floats2half2_rn(f4, f5), h3 = __floats2half2_rn(f6, f7);
    return make_uint4(md_h2u(h0), md_h2u(h1), md_h2u(h2), md_h2u(h3));
}

__device__ __forceinline__ void md_eval_f4_pair(float4 c, float xi, float& v, float& dv) {
    float t2 = fmaf(c.w, xi, c.z);
    float t1 = fmaf(t2, xi, c.y);
    v  = fmaf(t1, xi, c.x);
    dv = fmaf(fmaf(c.w, xi, t2), xi, t1);
}
__device__ __forceinline__ float md_eval_f4_val(float4 c, float xi) {
    return fmaf(fmaf(fmaf(c.w, xi, c.z), xi, c.y), xi, c.x);
}

__device__ __forceinline__ int md_byte(uint32_t x, int s) { return (int)((x >> (s << 3)) & 0xFFu); }
__device__ __forceinline__ int md_bytesum(uint32_t x) {
    return (int)((x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + (x >> 24));
}

// Bank-conflict-free XOR swizzles (zero padding)
__host__ __device__ __forceinline__ int md_swz16_chunk(int r, int c8) { return (c8 ^ ((r >> 2) & 1)) << 3; }
__host__ __device__ __forceinline__ int md_swz32_chunk(int r, int c8) { return (c8 ^ ((r >> 1) & 3)) << 3; }
__host__ __device__ __forceinline__ int md_da32_f(int k) { return ((k & 3) << 1) | ((k >> 2) & 1); }
__host__ __device__ __forceinline__ int md_da32_el(int s, int k, int m) {
    return (s << 9) + (k << 5) + ((((m >> 2) ^ md_da32_f(k))) << 2) + (m & 3);
}

// ---- Melt-safe PACK64: [B_j (32 B), dY_hat (30 B), sigma_j (2 B)] ----
struct alignas(64) MdPack64 {
    uint4 b0, b1, dy0, dy1;
};
static_assert(sizeof(MdPack64) == 64, "MdPack64 = 64 B");

// ---- Stage-2 + Long Uniform Constants & L1-Resident CG Plan Tables ----
struct S2Const {
    int   n_sp;
    int   m2;
    int   shared_c;
    int   has_pair_in_s2;
    int   dg_steps_max;
    int   bt_steps[MAX_SP];
    int   ya_p1[MAX_SP];
    int   ya_p2[MAX_SP];
    int   bn_p1[MAX_SP];
    int   bn_p2[MAX_SP];
    float rc2;
    float rc2_2;
    float c_a2;
    float c_u2;
    // Long branch constants
    int   has_long;
    float rc_long;
    float rc_long2;
    float c_al;
    float c_ul;
};

__constant__ S2Const d_S2;

struct alignas(128) S2CgTables {
    float4   shifts[MAX_SH];
    uint4    dg_plan[MAX_SP][CG_MAX_PLAN][16];
    uint4    bt_plan[MAX_SP][CG_MAX_PLAN][16];
    uint4    ya_plan[MAX_SP][CG_MAX_EPAIRS][16];
    uint4    bn_plan[MAX_SP][CG_MAX_EPAIRS][16];
    uint32_t ya_meta[MAX_SP][16];
    uint32_t bn_meta[MAX_SP][16];
};

// ---- Host-side CG Plan Compiler (supports BOTH M2=16 and M2=32, dense C_{sp}) ----
inline void compile_s2_cg_tables(
    const TcuCkpt& ck, const std::vector<float4>& shifts,
    S2Const& hc, S2CgTables& hcg)
{
    const TcuModelConfig& c = ck.cfg;
    std::memset(&hcg, 0, sizeof(hcg));
    for (size_t s = 0; s < shifts.size() && s < MAX_SH; ++s) hcg.shifts[s] = shifts[s];

    const int M2 = c.m2;
    const int l1_beg = (M2 == 16) ? 2 : 5;
    const int l1_end = (M2 == 16) ? 10 : 16;

    struct H2Term { int src; float w; };
    struct H2Slot { int word_idx, bank, kmax; std::vector<H2Term> lo, hi; };
    struct EpiTerm { int row, col; float w; };

    int dg_max = 0;
    for (int sp = 0; sp < c.n_sp; ++sp) {
        double C[S2_DY][MAX_M2][MAX_N2];
        extract_stage2_cg_dense(ck, sp, C);

        auto build_h2_plan = [&](bool is_bt, uint4 plan[CG_MAX_PLAN][16]) -> int {
            std::vector<H2Slot> slots;
            for (int m = 0; m < M2; ++m) {
                double pm = (is_bt && m >= l1_beg && m <= l1_end) ? -1.0 : 1.0;
                for (int col2 = 0; col2 < 8; ++col2) {
                    H2Slot sl{};
                    int col0 = 2 * col2, col1 = 2 * col2 + 1;
                    if (!is_bt) {
                        for (int a = 0; a < S2_DY; ++a) {
                            if (std::fabs(C[a][m][col0]) > 1e-14) sl.lo.push_back({a, (float)C[a][m][col0]});
                            if (std::fabs(C[a][m][col1]) > 1e-14) sl.hi.push_back({a, (float)C[a][m][col1]});
                        }
                    } else {
                        for (int n = 0; n < MAX_N2; ++n) {
                            if (col0 < S2_DY && std::fabs(C[col0][m][n]) > 1e-14) sl.lo.push_back({n, (float)(pm * C[col0][m][n])});
                            if (col1 < S2_DY && std::fabs(C[col1][m][n]) > 1e-14) sl.hi.push_back({n, (float)(pm * C[col1][m][n])});
                        }
                    }
                    if (sl.lo.empty() && sl.hi.empty()) continue;
                    int sc = col0 ^ (((m >> 2) & 1) << 3);
                    sl.word_idx = (m * 16 + sc) >> 1;
                    sl.bank     = sl.word_idx & 31;
                    sl.kmax     = (int)std::max(sl.lo.size(), sl.hi.size());
                    slots.push_back(std::move(sl));
                }
            }
            if (slots.empty()) return 0;
            std::sort(slots.begin(), slots.end(), [](const H2Slot& x, const H2Slot& y) {
                return (x.kmax != y.kmax) ? (x.kmax > y.kmax) : (x.bank < y.bank);
            });
            int tot = 0; for (const auto& sl : slots) tot += sl.kmax;
            int target = (tot + 15) / 16;
            std::vector<uint4> lane_steps[16];
            while (true) {
                if (target > CG_MAX_PLAN) {
                    fprintf(stderr, "ERROR: CG half2 plan overflow %d > %d\n", target, CG_MAX_PLAN); std::exit(1);
                }
                for (int k = 0; k < 16; ++k) lane_steps[k].clear();
                std::vector<uint32_t> bmask(target, 0u);
                bool ok = true;
                for (const auto& sl : slots) {
                    int bk = -1, bpen = 1e9, bcur = 1e9;
                    for (int k = 0; k < 16; ++k) {
                        int cur = (int)lane_steps[k].size();
                        if (cur + sl.kmax > target) continue;
                        int st = cur + sl.kmax - 1;
                        int pen = ((bmask[st] >> sl.bank) & 1u) * 10 + ((bmask[st] >> (sl.bank ^ 16)) & 1u);
                        if (pen < bpen || (pen == bpen && cur < bcur)) { bpen = pen; bcur = cur; bk = k; }
                    }
                    if (bk < 0) { ok = false; break; }
                    int cur = (int)lane_steps[bk].size();
                    uint32_t dst_b = (uint32_t)(sl.word_idx * 4);
                    for (int t = 0; t < sl.kmax; ++t) {
                        float w0 = (t < (int)sl.lo.size()) ? sl.lo[t].w : 0.0f;
                        float w1 = (t < (int)sl.hi.size()) ? sl.hi[t].w : 0.0f;
                        uint32_t s0 = (t < (int)sl.lo.size()) ? (uint32_t)(sl.lo[t].src * 4) : 0u;
                        uint32_t s1 = (t < (int)sl.hi.size()) ? (uint32_t)(sl.hi[t].src * 4) : 0u;
                        uint32_t sb = (t == sl.kmax - 1) ? 0x80000000u : 0u;
                        lane_steps[bk].push_back(make_uint4(f2u(w0), f2u(w1), s0, dst_b | (s1 << 16) | sb));
                    }
                    bmask[cur + sl.kmax - 1] |= (1u << sl.bank);
                }
                if (ok) break;
                ++target;
            }
            int padded = (target + 3) & ~3;
            if (padded > CG_MAX_PLAN) {
                fprintf(stderr, "ERROR: CG padded plan overflow %d > %d\n", padded, CG_MAX_PLAN); std::exit(1);
            }
            for (int s = 0; s < padded; ++s)
                for (int k = 0; k < 16; ++k)
                    plan[s][k] = (s < (int)lane_steps[k].size()) ? lane_steps[k][s] : make_uint4(0u, 0u, 0u, 0u);
            return padded;
        };

        int dgs = build_h2_plan(false, hcg.dg_plan[sp]);
        dg_max = std::max(dg_max, dgs);
        hc.bt_steps[sp] = build_h2_plan(true, hcg.bt_plan[sp]);

        auto build_epi_plan = [&](bool is_bn, uint4 plan[CG_MAX_EPAIRS][16], uint32_t meta[16],
                                  int& p1_out, int& p2_out) {
            std::vector<EpiTerm> lists[16];
            int max_len = 0;
            for (int a = 0; a < S2_DY; ++a)
                for (int m = 0; m < M2; ++m) {
                    double pm = (is_bn && m >= l1_beg && m <= l1_end) ? -1.0 : 1.0;
                    for (int n = 0; n < MAX_N2; ++n) {
                        if (std::fabs(C[a][m][n]) <= 1e-14) continue;
                        if (!is_bn) lists[a].push_back({m, n, (float)C[a][m][n]});
                        else        lists[n].push_back({m, a, (float)(pm * C[a][m][n])});
                    }
                }
            for (int k = 0; k < 16; ++k) max_len = std::max(max_len, (int)lists[k].size());
            if (max_len == 0) { p1_out = p2_out = 0; for (int k = 0; k < 16; ++k) meta[k] = 0u; return; }

            int best_tot = max_len, best_p1 = max_len, best_p2 = 0, best_helper[16];
            for (int k = 0; k < 16; ++k) best_helper[k] = -1;
            for (int P1 = 1; P1 <= max_len; ++P1) {
                std::vector<int> avail;
                for (int k = 0; k < 16; ++k) if ((int)lists[k].size() <= P1) avail.push_back(k);
                for (int P2 = 0; P1 + P2 < best_tot; ++P2) {
                    std::vector<int> heavy;
                    bool ok = true;
                    for (int k = 0; k < 16; ++k) {
                        int ov = (int)lists[k].size() - (P1 + P2);
                        if (ov > 0) { if (ov > P2) { ok = false; break; } heavy.push_back(k); }
                    }
                    if (ok && heavy.size() <= avail.size()) {
                        best_tot = P1 + P2; best_p1 = P1; best_p2 = P2;
                        for (int k = 0; k < 16; ++k) best_helper[k] = -1;
                        for (size_t idx = 0; idx < heavy.size(); ++idx) best_helper[heavy[idx]] = avail[idx];
                        break;
                    }
                }
            }
            if ((best_tot + 1) / 2 > CG_MAX_EPAIRS) {
                fprintf(stderr, "ERROR: CG epilogue plan overflow %d > %d\n", (best_tot + 1) / 2, CG_MAX_EPAIRS);
                std::exit(1);
            }
            bool is_helper[16] = {};
            for (int k = 0; k < 16; ++k) {
                meta[k] = 0u;
                if (best_helper[k] >= 0) { is_helper[best_helper[k]] = true; meta[k] |= (uint32_t)best_helper[k] | 0x200u; }
            }
            for (int k = 0; k < 16; ++k) if (is_helper[k]) meta[k] |= 0x100u;

            std::vector<EpiTerm> p1_rem[16], p2_rem[16];
            for (int k = 0; k < 16; ++k) {
                const auto& v = lists[k];
                int n1 = std::min((int)v.size(), best_p1);
                p1_rem[k].assign(v.begin(), v.begin() + n1);
                int n2_end = std::min((int)v.size(), best_p1 + best_p2);
                if (n2_end > n1) p2_rem[k].assign(v.begin() + n1, v.begin() + n2_end);
                if (best_helper[k] >= 0 && (int)v.size() > best_p1 + best_p2)
                    p2_rem[best_helper[k]].assign(v.begin() + best_p1 + best_p2, v.end());
            }
            auto swz_idx = [](int r, int c) -> int { return (r << 4) + (c ^ (((r >> 1) & 1) << 3)); };
            auto schedule_steps = [&](std::vector<EpiTerm> rem[16], int n_steps, std::vector<EpiTerm> out[16]) {
                for (int s = 0; s < n_steps; ++s) {
                    int used[32] = {}, order[16];
                    for (int k = 0; k < 16; ++k) order[k] = k;
                    std::sort(order, order + 16, [&](int a, int b) { return rem[a].size() > rem[b].size(); });
                    for (int oi = 0; oi < 16; ++oi) {
                        int k = order[oi];
                        if (rem[k].empty()) { out[k].push_back({0, 0, 0.0f}); continue; }
                        int bi = 0, bp = 1e9;
                        for (int idx = 0; idx < (int)rem[k].size(); ++idx) {
                            int b = swz_idx(rem[k][idx].row, rem[k][idx].col) & 31;
                            int pen = used[b] * 10 + used[b ^ 16];
                            if (pen < bp) { bp = pen; bi = idx; }
                        }
                        EpiTerm it = rem[k][bi]; rem[k].erase(rem[k].begin() + bi);
                        out[k].push_back(it); used[swz_idx(it.row, it.col) & 31]++;
                    }
                }
            };
            std::vector<EpiTerm> flat[16];
            schedule_steps(p1_rem, best_p1, flat);
            schedule_steps(p2_rem, best_p2, flat);
            int tot_pairs = (best_tot + 1) / 2;
            for (int p = 0; p < tot_pairs; ++p)
                for (int k = 0; k < 16; ++k) {
                    EpiTerm t0 = (2*p   < best_tot) ? flat[k][2*p]   : EpiTerm{0, 0, 0.0f};
                    EpiTerm t1 = (2*p+1 < best_tot) ? flat[k][2*p+1] : EpiTerm{0, 0, 0.0f};
                    uint32_t o0 = (uint32_t)(swz_idx(t0.row, t0.col) * 4);
                    uint32_t o1 = (uint32_t)(swz_idx(t1.row, t1.col) * 4);
                    plan[p][k] = make_uint4(f2u(t0.w), o0, f2u(t1.w), o1);
                }
            p1_out = best_p1; p2_out = best_p2;
        };

        build_epi_plan(false, hcg.ya_plan[sp], hcg.ya_meta[sp], hc.ya_p1[sp], hc.ya_p2[sp]);
        build_epi_plan(true,  hcg.bn_plan[sp], hcg.bn_meta[sp], hc.bn_p1[sp], hc.bn_p2[sp]);
    }
    hc.dg_steps_max = dg_max;
}

// ============================================================================
// PART A: Stage-2 M2 = 16 (2s + 3p + 1d, 6 radials) Zero-Atomic TC Kernels
//   Supports exact perC (shared_c=0) via species-partitioned K=16 tiles AND
//   shared_c=1 (unified tiles)! Cartesian qxx..qyz matching tc_unimp_core.cuh!
//   SMEM: fwd = 4,864 B, bwd = 11,392 B (<= 12,288 B = 8 blk/SM on sm_89/120!)
// ============================================================================
struct M16HalfMat2 {
    __half v[2][16][16];
    __device__ __forceinline__ __half* base(int hw) { return &v[hw][0][0]; }
    __device__ __forceinline__ __half* ptr(int s, int r, int c8) { return &v[s][r][md_swz16_chunk(r, c8)]; }
};
struct M16FloatMat2 {
    float v[2][16][16];
    __device__ __forceinline__ float* base(int hw) { return &v[hw][0][0]; }
    __device__ __forceinline__ void store_el(int s, int r, int c, float val) {
        v[s][r][c ^ (((r >> 1) & 1) << 3)] = val;
    }
};
struct M16SkinBuf { float dx[16], dy[16], dz[16], r2[16]; int j[16]; };

struct M16FwdWarpSmem {
    union {
        struct { __half A[2][16][16]; __half B[2][16][16]; } ab; // 2,048 B
        M16FloatMat2 G;                                           // 2,048 B
        M16SkinBuf   skin[2];                                     //   640 B
    } u;
};
struct M16FwdSmem { M16FwdWarpSmem w[2]; }; // 4,096 B

template <bool HAS_PAIR>
__global__ void __launch_bounds__(64, 8) k_s2_m16_fwd(
    int N,
    const uint4* __restrict__ atom_meta,  // .x=beg, .y=near_end, .z=fc4, .w=sc4
    const uint32_t* __restrict__ col2,    // (j << 5) | shift_code
    const float4* __restrict__ pos_s,
    const S2M16RadBin* __restrict__ rad2_lut,
    const PairLutBin* __restrict__ pair_lut,
    const S2CgTables* __restrict__ cg_tab,
    const uint4* __restrict__ B_f16,      // [N*2] (32 B/atom)
    float* __restrict__ Y_out,            // [N, 15]
    float* __restrict__ Epair_out)        // [N] (written if HAS_PAIR)
{
    __shared__ M16FwdSmem sm_cta;

    const int wid    = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int hw     = lane >> 4;
    const int k      = lane & 15;
    const int i      = (blockIdx.x << 2) + ((wid << 1) | hw);
    const bool valid = (i < N);
    if (((blockIdx.x << 2) + (wid << 1)) >= N) return;

    float4 ri = valid ? __ldg(&pos_s[i]) : make_float4(0.f, 0.f, 0.f, 0.f);
    int spi   = valid ? (int)__float_as_uint(ri.w) : 0;
    const bool live_i = valid && (spi < d_S2.n_sp);
    uint4 meta = live_i ? __ldg(&atom_meta[i]) : make_uint4(0u, 0u, 0u, 0u);

    const int beg = (int)meta.x;
    const int f_tot = live_i ? md_bytesum(meta.z) : 0;
    const int s_tot = live_i ? md_bytesum(meta.w) : 0;
    const int f_end = beg + f_tot;
    const int s_beg = (int)meta.y;
    const int s_end = s_beg + s_tot;

    const int f0 = __shfl_sync(TCU_FULL, f_tot, 0), f1 = __shfl_sync(TCU_FULL, f_tot, 16);
    const int s0 = __shfl_sync(TCU_FULL, s_tot, 0), s1 = __shfl_sync(TCU_FULL, s_tot, 16);
    const int max_f = (f0 > f1) ? f0 : f1;
    const int max_s = (s0 > s1) ? s0 : s1;

    M16FwdWarpSmem& wsm = sm_cta.w[wid];
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    const float rc2_2 = d_S2.rc2_2, c_a2 = d_S2.c_a2, c_u2 = d_S2.c_u2;

    float G_acc[2][2][4]; // [s=0..1][nt=0..1][4]
    #pragma unroll
    for (int s = 0; s < 2; ++s)
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt)
            G_acc[s][nt][0] = G_acc[s][nt][1] = G_acc[s][nt][2] = G_acc[s][nt][3] = 0.0f;
    float epair = 0.0f;

    auto run_tile_mma = [&](bool act, int j_loc, float dx, float dy, float dz, float r2, int spj, bool any0, bool any1) {
        uint4 a0 = zero4, a1 = zero4, b0 = zero4, b1 = zero4;
        if (act) {
            float invr = rsqrtf(r2);
            float ux = dx * invr, uy = dy * invr, uz = dz * invr;
            float q  = md_rcp_nr(fmaf(c_a2, r2, 1.0f));
            float xf = (c_u2 * r2) * q;
            int lk   = min(max((int)xf, 0), LUT_NI - 1);
            float xi = xf - (float)lk;
            size_t lidx = (size_t)sym_pair(spi, spj) * LUT_NI + lk;
            const S2M16RadBin* rb = &rad2_lut[lidx];
            float p0, p1, p2, p3, p4, p5;
            md_eval_h2_val(__ldg(&rb->p[0]), xi, p0, p1);
            md_eval_h2_val(__ldg(&rb->p[1]), xi, p2, p3);
            md_eval_h2_val(__ldg(&rb->p[2]), xi, p4, p5);
            if constexpr (HAS_PAIR) epair += 0.5f * md_eval_f4_val(__ldg(&pair_lut[lidx]), xi);
            float qxx = ux*ux - (1.0f/3.0f), qyy = uy*uy - (1.0f/3.0f);
            float qxy = ux*uy, qxz = ux*uz, qyz = uy*uz;
            a0 = md_pack_h8(p0, p1, p2*ux, p2*uy, p2*uz, p3*ux, p3*uy, p3*uz);
            a1 = md_pack_h8(p4*ux, p4*uy, p4*uz, p5*qxx, p5*qyy, p5*qxy, p5*qxz, p5*qyz);
            b0 = __ldg(&B_f16[(size_t)j_loc * 2 + 0]);
            b1 = __ldg(&B_f16[(size_t)j_loc * 2 + 1]);
        }
        *reinterpret_cast<uint4*>(&wsm.u.ab.A[hw][k][md_swz16_chunk(k, 0)]) = a0;
        *reinterpret_cast<uint4*>(&wsm.u.ab.A[hw][k][md_swz16_chunk(k, 1)]) = a1;
        *reinterpret_cast<uint4*>(&wsm.u.ab.B[hw][k][md_swz16_chunk(k, 0)]) = b0;
        *reinterpret_cast<uint4*>(&wsm.u.ab.B[hw][k][md_swz16_chunk(k, 1)]) = b1;
        __syncwarp();

        const int ld_a_r = (lane & 7) + ((lane >> 4) << 3);
        const int ld_a_c = md_swz16_chunk(ld_a_r, (lane >> 3) & 1);
        const int ld_b_r = lane & 15;
        const int ld_b_c = md_swz16_chunk(ld_b_r, lane >> 4);
        if (any0) {
            uint32_t a_f[4], b_f[4];
            md_ldsm_x4_t(a_f, &wsm.u.ab.A[0][ld_a_r][ld_a_c]);
            md_ldsm_x4_t(b_f, &wsm.u.ab.B[0][ld_b_r][ld_b_c]);
            md_mma16816(G_acc[0][0], a_f, b_f[0], b_f[1]);
            md_mma16816(G_acc[0][1], a_f, b_f[2], b_f[3]);
        }
        if (any1) {
            uint32_t a_f[4], b_f[4];
            md_ldsm_x4_t(a_f, &wsm.u.ab.A[1][ld_a_r][ld_a_c]);
            md_ldsm_x4_t(b_f, &wsm.u.ab.B[1][ld_b_r][ld_b_c]);
            md_mma16816(G_acc[1][0], a_f, b_f[0], b_f[1]);
            md_mma16816(G_acc[1][1], a_f, b_f[2], b_f[3]);
        }
        __syncwarp();
    };

    // Front-live K=16 tiles
    for (int off = 0; off < max_f; off += 16) {
        int e = beg + off + k;
        bool act = false; int j_loc = 0, spj = 0;
        float dx = 0.f, dy = 0.f, dz = 0.f, r2 = 0.f;
        if (live_i && e < f_end) {
            uint32_t eid = __ldg(&col2[e]);
            j_loc = (int)(eid >> 5);
            float4 rj = __ldg(&pos_s[j_loc]);
            float4 sh = __ldg(&cg_tab->shifts[eid & 31u]);
            dx = (rj.x + sh.x) - ri.x; dy = (rj.y + sh.y) - ri.y; dz = (rj.z + sh.z) - ri.z;
            r2 = dx*dx + dy*dy + dz*dz;
            if (r2 > 1e-12f && r2 < rc2_2) { act = true; spj = (int)__float_as_uint(rj.w); }
        }
        uint32_t bm = __ballot_sync(TCU_FULL, act);
        bool any0 = (bm & 0xFFFFu) != 0u, any1 = (bm >> 16) != 0u;
        if (any0 || any1) run_tile_mma(act, j_loc, dx, dy, dz, r2, spj, any0, any1);
    }

    // Back-skin compacted scan (ballot/popc)
    if (max_s > 0) {
        int n_buf = 0;
        for (int off = 0; off < max_s; off += 16) {
            int e = s_beg + off + k;
            bool act = false; int j_loc = 0;
            float dx = 0.f, dy = 0.f, dz = 0.f, r2 = 0.f;
            if (live_i && e < s_end) {
                uint32_t eid = __ldg(&col2[e]);
                j_loc = (int)(eid >> 5);
                float4 rj = __ldg(&pos_s[j_loc]);
                float4 sh = __ldg(&cg_tab->shifts[eid & 31u]);
                dx = (rj.x + sh.x) - ri.x; dy = (rj.y + sh.y) - ri.y; dz = (rj.z + sh.z) - ri.z;
                r2 = dx*dx + dy*dy + dz*dz;
                act = (r2 > 1e-12f && r2 < rc2_2);
            }
            uint32_t bm = __ballot_sync(TCU_FULL, act);
            uint32_t hbm = (hw == 0) ? (bm & 0xFFFFu) : (bm >> 16);
            int n_new = __popc(hbm);
            int rank  = __popc(hbm & ((1u << k) - 1u));
            int n0 = __shfl_sync(TCU_FULL, n_buf + n_new, 0);
            int n1 = __shfl_sync(TCU_FULL, n_buf + n_new, 16);
            if (n0 > 16 || n1 > 16) {
                bool a2 = (k < n_buf);
                int jj = a2 ? wsm.u.skin[hw].j[k] : 0;
                int sp2 = a2 ? (int)__float_as_uint(__ldg(&pos_s[jj]).w) : 0;
                float x2 = a2 ? wsm.u.skin[hw].dx[k] : 0.f, y2 = a2 ? wsm.u.skin[hw].dy[k] : 0.f;
                float z2 = a2 ? wsm.u.skin[hw].dz[k] : 0.f, rr = a2 ? wsm.u.skin[hw].r2[k] : 0.f;
                __syncwarp();
                run_tile_mma(a2, jj, x2, y2, z2, rr, sp2, n0 > 0, n1 > 0);
                n_buf = 0;
            }
            if (act) {
                int dst = n_buf + rank;
                wsm.u.skin[hw].dx[dst] = dx; wsm.u.skin[hw].dy[dst] = dy;
                wsm.u.skin[hw].dz[dst] = dz; wsm.u.skin[hw].r2[dst] = r2;
                wsm.u.skin[hw].j[dst]  = j_loc;
            }
            n_buf += n_new;
            __syncwarp();
        }
        int n0 = __shfl_sync(TCU_FULL, n_buf, 0), n1 = __shfl_sync(TCU_FULL, n_buf, 16);
        if (n0 > 0 || n1 > 0) {
            bool a2 = (k < n_buf);
            int jj = a2 ? wsm.u.skin[hw].j[k] : 0;
            int sp2 = a2 ? (int)__float_as_uint(__ldg(&pos_s[jj]).w) : 0;
            float x2 = a2 ? wsm.u.skin[hw].dx[k] : 0.f, y2 = a2 ? wsm.u.skin[hw].dy[k] : 0.f;
            float z2 = a2 ? wsm.u.skin[hw].dz[k] : 0.f, rr = a2 ? wsm.u.skin[hw].r2[k] : 0.f;
            __syncwarp();
            run_tile_mma(a2, jj, x2, y2, z2, rr, sp2, n0 > 0, n1 > 0);
        }
    }

    // Epilogue: scatter G_acc -> wsm.u.G and contract with C_{spi} -> Y_out[15]
    const int gid = lane >> 2, tid4 = lane & 3;
    const int r0 = gid, r1 = gid + 8, c0 = tid4 << 1;
    #pragma unroll
    for (int s = 0; s < 2; ++s) {
        wsm.u.G.store_el(s, r0, c0 + 0, G_acc[s][0][0]);
        wsm.u.G.store_el(s, r0, c0 + 1, G_acc[s][0][1]);
        wsm.u.G.store_el(s, r1, c0 + 0, G_acc[s][0][2]);
        wsm.u.G.store_el(s, r1, c0 + 1, G_acc[s][0][3]);
        wsm.u.G.store_el(s, r0, c0 + 8, G_acc[s][1][0]);
        wsm.u.G.store_el(s, r0, c0 + 9, G_acc[s][1][1]);
        wsm.u.G.store_el(s, r1, c0 + 8, G_acc[s][1][2]);
        wsm.u.G.store_el(s, r1, c0 + 9, G_acc[s][1][3]);
    }
    __syncwarp();

    if (live_i) {
        const char* g_base = reinterpret_cast<const char*>(wsm.u.G.base(hw));
        int csp = d_S2.shared_c ? 0 : spi;
        uint32_t ym = __ldg(&cg_tab->ya_meta[csp][k]);
        int p1 = d_S2.ya_p1[csp], p1_pairs = p1 >> 1, tot_pairs = (p1 + d_S2.ya_p2[csp] + 1) >> 1;
        float acc = 0.0f, acc_own = 0.0f;
        for (int p = 0; p < p1_pairs; ++p) {
            uint4 e = __ldg(&cg_tab->ya_plan[csp][p][k]);
            acc = fmaf(__uint_as_float(e.x), *reinterpret_cast<const float*>(g_base + e.y), acc);
            acc = fmaf(__uint_as_float(e.z), *reinterpret_cast<const float*>(g_base + e.w), acc);
        }
        int p2s = p1_pairs;
        if (p1 & 1) {
            uint4 e = __ldg(&cg_tab->ya_plan[csp][p1_pairs][k]);
            acc = fmaf(__uint_as_float(e.x), *reinterpret_cast<const float*>(g_base + e.y), acc);
            if (ym & 0x100u) { acc_own = acc; acc = 0.0f; }
            acc = fmaf(__uint_as_float(e.z), *reinterpret_cast<const float*>(g_base + e.w), acc);
            p2s = p1_pairs + 1;
        } else {
            if (ym & 0x100u) { acc_own = acc; acc = 0.0f; }
        }
        for (int p = p2s; p < tot_pairs; ++p) {
            uint4 e = __ldg(&cg_tab->ya_plan[csp][p][k]);
            acc = fmaf(__uint_as_float(e.x), *reinterpret_cast<const float*>(g_base + e.y), acc);
            acc = fmaf(__uint_as_float(e.z), *reinterpret_cast<const float*>(g_base + e.w), acc);
        }
        float own = (ym & 0x100u) ? acc_own : acc;
        const uint32_t hmask = (hw == 0) ? 0x0000FFFFu : 0xFFFF0000u;
        float ov  = __shfl_sync(hmask, acc, ym & 15u, 16);
        float yv  = (ym & 0x200u) ? (own + ov) : own;
        Y_out[(size_t)i * 16 + k] = (k < S2_DY) ? yv : 0.0f;
    }
    if constexpr (HAS_PAIR) {
        epair += __shfl_xor_sync(TCU_FULL, epair, 8);
        epair += __shfl_xor_sync(TCU_FULL, epair, 4);
        epair += __shfl_xor_sync(TCU_FULL, epair, 2);
        epair += __shfl_xor_sync(TCU_FULL, epair, 1);
        if (live_i && k == 0) Epair_out[i] = epair;
    }
}

// ---- M2=16 Zero-Atomic Dual-Factor TC Backward (perC via species-partitioned K=16 tiles!) ----
struct M16BwdWarpSmem {
    M16HalfMat2 dG;            // 1,024 B
    M16HalfMat2 Bt_pi;         // 1,024 B
    float bi[2][16];           //   128 B
    union {
        struct {
            union {
                struct { __half A[16][16]; __half B[16][16]; __half dY[16][16]; } abdy; // 1,536 B
                float dAT[16][18];                                                      // 1,152 B (8B-aligned float2!)
            } s;
        } slot[2];                                                                      // 3,072 B (disjoint per half-warp!)
        M16FloatMat2 H;                                                                 // 2,048 B
        M16SkinBuf   skin[2];                                                           //   640 B
        float        dy_tmp[2][16];                                                     //   128 B
    } u;
};
struct M16BwdSmem { M16BwdWarpSmem w[2]; }; // 10,496 B (<= 12,288 B = 8 blk/SM on sm_89/120!)
static_assert(sizeof(M16BwdSmem) <= 12288, "k_s2_m16_bwd SMEM must be <= 12,288 B (8 blk/SM)");

template <bool HAS_PAIR, bool DO_VIRIAL = false>
__global__ void __launch_bounds__(64, 8) k_s2_m16_bwd(
    int N,
    const uint4* __restrict__ atom_meta,
    const uint32_t* __restrict__ col2,
    const float4* __restrict__ pos_s,
    const S2M16RadBin* __restrict__ rad2_lut,
    const PairLutBin* __restrict__ pair_lut,
    const S2CgTables* __restrict__ cg_tab,
    const MdPack64* __restrict__ pack64_in,
    const float* __restrict__ dB_atom_in,
    const float* __restrict__ sw_in,       // read only if HAS_PAIR && *d_has_zbl != 0
    const int*   __restrict__ d_has_zbl,
    float4* __restrict__ F_out,            // OVERWRITES F_out[i] (Stage 2 is first force writer!)
    float* __restrict__ dB_out,            // [N, 16]
    double* __restrict__ W_out)
{
    __shared__ M16BwdSmem sm_cta;

    const int wid    = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int hw     = lane >> 4;
    const int k      = lane & 15;
    const int i      = (blockIdx.x << 2) + ((wid << 1) | hw);
    const bool valid = (i < N);
    if (((blockIdx.x << 2) + (wid << 1)) >= N) return;

    M16BwdWarpSmem& wsm = sm_cta.w[wid];
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    const int sw0 = md_swz16_chunk(k, 0);
    const int sw1 = md_swz16_chunk(k, 1);

    float4 ri = valid ? __ldg(&pos_s[i]) : make_float4(0.f, 0.f, 0.f, 0.f);
    int spi   = valid ? (int)__float_as_uint(ri.w) : 0;
    const bool live_i = valid && (spi < d_S2.n_sp);
    uint4 meta = live_i ? __ldg(&atom_meta[i]) : make_uint4(0u, 0u, 0u, 0u);
    int f_off = (int)meta.x;
    int s_off = (int)meta.y;
    const uint32_t meta_fc = meta.z;
    const uint32_t meta_sc = meta.w;
    uint32_t pk_u = live_i ? __ldg(&reinterpret_cast<const uint32_t*>(&pack64_in[i])[k]) : 0u;

    __half* dg_hw = wsm.dG.base(hw);
    *reinterpret_cast<uint4*>(dg_hw + (k << 4) + 0) = zero4;
    *reinterpret_cast<uint4*>(dg_hw + (k << 4) + 8) = zero4;

    float2 pk_f = md_u2f2(pk_u);
    const float sig_i0 = __shfl_sync(TCU_FULL, pk_f.y, 15);
    const float sig_i1 = __shfl_sync(TCU_FULL, pk_f.y, 31);
    if (k == 15) pk_f.y = 0.0f;
    if (k < 8) *reinterpret_cast<float2*>(&wsm.bi[hw][k << 1])         = pk_f;
    else       *reinterpret_cast<float2*>(&wsm.u.dy_tmp[hw][(k-8)<<1]) = pk_f;
    __syncwarp();

    auto run_h2_plan = [&](const uint4 (*plan)[16], int n_steps, const char* src_p, char* dst_p) {
        float acc0 = 0.0f, acc1 = 0.0f;
        #pragma unroll 1
        for (int s = 0; s < n_steps; s += 4) {
            uint4 e[4]; float v0[4], v1[4];
            #pragma unroll
            for (int u = 0; u < 4; ++u) e[u] = __ldg(&plan[s + u][k]);
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                v0[u] = *reinterpret_cast<const float*>(src_p + e[u].z);
                v1[u] = *reinterpret_cast<const float*>(src_p + ((e[u].w >> 16) & 0x3Cu));
            }
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                acc0 = fmaf(__uint_as_float(e[u].x), v0[u], acc0);
                acc1 = fmaf(__uint_as_float(e[u].y), v1[u], acc1);
                if (static_cast<int>(e[u].w) < 0) {
                    __half2 h2 = __floats2half2_rn(acc0, acc1);
                    *reinterpret_cast<uint32_t*>(dst_p + (e[u].w & 0x3FCu)) = md_h2u(h2);
                    acc0 = 0.0f; acc1 = 0.0f;
                }
            }
        }
    };

    const int csp_i = (live_i && !d_S2.shared_c) ? spi : 0;
    run_h2_plan(cg_tab->dg_plan[csp_i], d_S2.dg_steps_max,
                reinterpret_cast<const char*>(wsm.u.dy_tmp[hw]), reinterpret_cast<char*>(dg_hw));
    __syncwarp();

    const float rc2_2 = d_S2.rc2_2, c_a2 = d_S2.c_a2, c_u2 = d_S2.c_u2;
    const bool has_zbl = HAS_PAIR && (d_has_zbl != nullptr) && (__ldg(d_has_zbl) != 0);
    const float sw_i = (has_zbl && live_i) ? __ldg(&sw_in[i]) : 1.0f;

    float fx = 0.0f, fy = 0.0f, fz = 0.0f;
    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f, w4 = 0.0f, w5 = 0.0f;
    float db_msg = 0.0f;

    const int ld_rc_r = lane & 15;
    const int ld_rc_c = md_swz16_chunk(ld_rc_r, lane >> 4);
    const int ld_p4_r = (lane & 7) + ((lane >> 4) << 3);
    const int ld_p4_c = md_swz16_chunk(ld_p4_r, (lane >> 3) & 1);
    const int g = lane >> 2, t = lane & 3, c0_dat = t << 1;

    const int n_seg = d_S2.shared_c ? 1 : d_S2.n_sp;

    #pragma unroll 1
    for (int seg = 0; seg < n_seg; ++seg) {
        int fc = live_i ? (d_S2.shared_c ? md_bytesum(meta_fc) : md_byte(meta_fc, seg)) : 0;
        int sc = live_i ? (d_S2.shared_c ? md_bytesum(meta_sc) : md_byte(meta_sc, seg)) : 0;
        int f_beg = f_off, f_end = f_off + fc; f_off = f_end;
        int s_beg = s_off, s_end = s_off + sc; s_off = s_end;

        int fc0 = __shfl_sync(TCU_FULL, fc, 0), fc1 = __shfl_sync(TCU_FULL, fc, 16);
        int sc0 = __shfl_sync(TCU_FULL, sc, 0), sc1 = __shfl_sync(TCU_FULL, sc, 16);
        int max_fc = (fc0 > fc1) ? fc0 : fc1;
        int max_sc = (sc0 > sc1) ? sc0 : sc1;
        if (max_fc == 0 && max_sc == 0) continue;

        __half* bt_hw = wsm.Bt_pi.base(hw);
        *reinterpret_cast<uint4*>(bt_hw + (k << 4) + 0) = zero4;
        *reinterpret_cast<uint4*>(bt_hw + (k << 4) + 8) = zero4;
        __syncwarp();
        run_h2_plan(cg_tab->bt_plan[seg], d_S2.bt_steps[seg],
                    reinterpret_cast<const char*>(wsm.bi[hw]), reinterpret_cast<char*>(bt_hw));
        __syncwarp();

        float H_acc[2][2][4];
        #pragma unroll
        for (int s = 0; s < 2; ++s)
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt)
                H_acc[s][nt][0] = H_acc[s][nt][1] = H_acc[s][nt][2] = H_acc[s][nt][3] = 0.0f;

        auto process_tile = [&](bool act, int j_loc, int spj, float dx, float dy, float dz, float r2, bool any0, bool any1) {
            float invr = 0.f, two_dxf_dr2 = 0.f;
            float p2=0.f, p3=0.f, p4=0.f, p5=0.f;
            float dp0=0.f, dp1=0.f, dp2=0.f, dp3=0.f, dp4=0.f, dp5=0.f;
            float sig_j = 0.f;
            uint4 dy0_u = zero4, dy1_u = zero4;

            if (act) {
                invr = rsqrtf(r2);
                float ux = dx * invr, uy = dy * invr, uz = dz * invr;
                float q  = md_rcp_nr(fmaf(c_a2, r2, 1.0f));
                float xf = (c_u2 * r2) * q;
                int lk   = min(max((int)xf, 0), LUT_NI - 1);
                float xi = xf - (float)lk;
                two_dxf_dr2 = (2.0f * c_u2) * (q * q);
                size_t lidx = (size_t)sym_pair(spi, spj) * LUT_NI + lk;
                const S2M16RadBin* rb = &rad2_lut[lidx];
                float p0, p1;
                md_eval_h2_lut(__ldg(&rb->p[0]), xi, p0, dp0, p1, dp1);
                md_eval_h2_lut(__ldg(&rb->p[1]), xi, p2, dp2, p3, dp3);
                md_eval_h2_lut(__ldg(&rb->p[2]), xi, p4, dp4, p5, dp5);
                if constexpr (HAS_PAIR) {
                    float vp, dv_pair;
                    md_eval_f4_pair(__ldg(&pair_lut[lidx]), xi, vp, dv_pair);
                    if (has_zbl) dv_pair *= 0.5f * (sw_i + __ldg(&sw_in[j_loc]));
                    float pfac = two_dxf_dr2 * dv_pair;
                    float pfx = pfac * dx, pfy = pfac * dy, pfz = pfac * dz;
                    fx += pfx; fy += pfy; fz += pfz;
                    if constexpr (DO_VIRIAL) {
                        w0 = fmaf(0.5f * pfx, dx, w0); w1 = fmaf(0.5f * pfy, dy, w1); w2 = fmaf(0.5f * pfz, dz, w2);
                        w3 = fmaf(0.5f * pfx, dy, w3); w4 = fmaf(0.5f * pfx, dz, w4); w5 = fmaf(0.5f * pfy, dz, w5);
                    }
                }
                float qxx = fmaf(ux, ux, -(1.0f/3.0f)), qyy = fmaf(uy, uy, -(1.0f/3.0f));
                float qxy = ux*uy, qxz = ux*uz, qyz = uy*uz;
                *reinterpret_cast<uint4*>(&wsm.u.slot[hw].s.abdy.A[k][sw0]) =
                    md_pack_h8(p0, p1, p2*ux, p2*uy, p2*uz, p3*ux, p3*uy, p3*uz);
                *reinterpret_cast<uint4*>(&wsm.u.slot[hw].s.abdy.A[k][sw1]) =
                    md_pack_h8(p4*ux, p4*uy, p4*uz, p5*qxx, p5*qyy, p5*qxy, p5*qxz, p5*qyz);

                const MdPack64* pk = &pack64_in[j_loc];
                *reinterpret_cast<uint4*>(&wsm.u.slot[hw].s.abdy.B[k][sw0]) = __ldg(&pk->b0);
                *reinterpret_cast<uint4*>(&wsm.u.slot[hw].s.abdy.B[k][sw1]) = __ldg(&pk->b1);
                dy0_u = __ldg(&pk->dy0);
                dy1_u = __ldg(&pk->dy1);
                sig_j = __half2float(__high2half(*reinterpret_cast<const __half2*>(&dy1_u.w)));
            } else {
                *reinterpret_cast<uint4*>(&wsm.u.slot[hw].s.abdy.A[k][sw0]) = zero4;
                *reinterpret_cast<uint4*>(&wsm.u.slot[hw].s.abdy.A[k][sw1]) = zero4;
                *reinterpret_cast<uint4*>(&wsm.u.slot[hw].s.abdy.B[k][sw0]) = zero4;
                *reinterpret_cast<uint4*>(&wsm.u.slot[hw].s.abdy.B[k][sw1]) = zero4;
            }
            float sig_t = sig_j;
            sig_t = fmaxf(sig_t, __shfl_xor_sync(TCU_FULL, sig_t, 8));
            sig_t = fmaxf(sig_t, __shfl_xor_sync(TCU_FULL, sig_t, 4));
            sig_t = fmaxf(sig_t, __shfl_xor_sync(TCU_FULL, sig_t, 2));
            sig_t = fmaxf(sig_t, __shfl_xor_sync(TCU_FULL, sig_t, 1));
            float sig_t0 = __shfl_sync(TCU_FULL, sig_t, 0);
            float sig_t1 = __shfl_sync(TCU_FULL, sig_t, 16);

            if (act && sig_t > 0.0f) {
                float sc_s = sig_j * md_rcp_nr(sig_t);
                __half2 sc_h2 = __float2half2_rn(sc_s);
                __half2* h0 = reinterpret_cast<__half2*>(&dy0_u);
                __half2* h1 = reinterpret_cast<__half2*>(&dy1_u);
                h0[0] = __hmul2(h0[0], sc_h2); h0[1] = __hmul2(h0[1], sc_h2);
                h0[2] = __hmul2(h0[2], sc_h2); h0[3] = __hmul2(h0[3], sc_h2);
                h1[0] = __hmul2(h1[0], sc_h2); h1[1] = __hmul2(h1[1], sc_h2);
                h1[2] = __hmul2(h1[2], sc_h2);
                h1[3] = __halves2half2(__hmul(__low2half(h1[3]), __low2half(sc_h2)), __float2half_rn(0.0f));
                *reinterpret_cast<uint4*>(&wsm.u.slot[hw].s.abdy.dY[k][sw0]) = dy0_u;
                *reinterpret_cast<uint4*>(&wsm.u.slot[hw].s.abdy.dY[k][sw1]) = dy1_u;
            } else {
                *reinterpret_cast<uint4*>(&wsm.u.slot[hw].s.abdy.dY[k][sw0]) = zero4;
                *reinterpret_cast<uint4*>(&wsm.u.slot[hw].s.abdy.dY[k][sw1]) = zero4;
            }
            __syncwarp();

            // Sequential per-atom 6-MMA + immediate writeback to disjoint slot[s].s.dAT -> saves 8 live regs!
            auto run_atom_mma = [&](int s, float sig_i_s, float sig_t_s) {
                uint32_t aB[4], b_dG[4], a_dY[4], b_Bt[4], a_AT[4], b_dY[4];

                // 1) da1 = B * dG_hat^T (rows=k, cols=m)
                md_ldsm_x4(aB,   &wsm.u.slot[s].s.abdy.B[ld_rc_r][ld_rc_c]);
                md_ldsm_x4(b_dG, &wsm.dG.v[s][ld_p4_r][ld_p4_c]);
                float da0[4] = {0.f,0.f,0.f,0.f}, da1[4] = {0.f,0.f,0.f,0.f};
                md_mma16816(da0, aB, b_dG[0], b_dG[1]);
                md_mma16816(da1, aB, b_dG[2], b_dG[3]);

                // 2) da2 = dY_tile * Bt_pi^T (rows=k, cols=m) -> fuse da = sig_i*da1 + sig_t*da2
                md_ldsm_x4(a_dY, &wsm.u.slot[s].s.abdy.dY[ld_rc_r][ld_rc_c]);
                md_ldsm_x4(b_Bt, &wsm.Bt_pi.v[s][ld_p4_r][ld_p4_c]);
                float d2_0[4] = {0.f,0.f,0.f,0.f}, d2_1[4] = {0.f,0.f,0.f,0.f};
                md_mma16816(d2_0, a_dY, b_Bt[0], b_Bt[1]);
                md_mma16816(d2_1, a_dY, b_Bt[2], b_Bt[3]);
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    da0[q] = fmaf(sig_t_s, d2_0[q], sig_i_s * da0[q]);
                    da1[q] = fmaf(sig_t_s, d2_1[q], sig_i_s * da1[q]);
                }

                // 3) H_tile = AT^T * dY_tile (rows=m, cols=a)
                md_ldsm_x4_t(a_AT, &wsm.u.slot[s].s.abdy.A[ld_p4_r][ld_p4_c]);
                md_ldsm_x4_t(b_dY, &wsm.u.slot[s].s.abdy.dY[ld_rc_r][ld_rc_c]);
                float h0[4] = {0.f,0.f,0.f,0.f}, h1[4] = {0.f,0.f,0.f,0.f};
                md_mma16816(h0, a_AT, b_dY[0], b_dY[1]);
                md_mma16816(h1, a_AT, b_dY[2], b_dY[3]);
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    H_acc[s][0][q] = fmaf(sig_t_s, h0[q], H_acc[s][0][q]);
                    H_acc[s][1][q] = fmaf(sig_t_s, h1[q], H_acc[s][1][q]);
                }
                __syncwarp(); // all lanes done reading slot[s].s.abdy before writing slot[s].s.dAT!
                *reinterpret_cast<float2*>(&wsm.u.slot[s].s.dAT[g][c0_dat])         = make_float2(da0[0], da0[1]);
                *reinterpret_cast<float2*>(&wsm.u.slot[s].s.dAT[g + 8][c0_dat])     = make_float2(da0[2], da0[3]);
                *reinterpret_cast<float2*>(&wsm.u.slot[s].s.dAT[g][8 + c0_dat])     = make_float2(da1[0], da1[1]);
                *reinterpret_cast<float2*>(&wsm.u.slot[s].s.dAT[g + 8][8 + c0_dat]) = make_float2(da1[2], da1[3]);
            };
            if (any0) run_atom_mma(0, sig_i0, sig_t0);
            if (any1) run_atom_mma(1, sig_i1, sig_t1);
            __syncwarp();

            if (act) {
                const float* da = wsm.u.slot[hw].s.dAT[k];
                float ux = dx * invr, uy = dy * invr, uz = dz * invr;
                float c_rad = fmaf(da[0], dp0, da[1] * dp1);
                float gux = 0.f, guy = 0.f, guz = 0.f;
                c_rad = fmaf(da[2]*ux + da[3]*uy + da[4]*uz, dp2, c_rad);
                gux = fmaf(da[2], p2, gux); guy = fmaf(da[3], p2, guy); guz = fmaf(da[4], p2, guz);
                c_rad = fmaf(da[5]*ux + da[6]*uy + da[7]*uz, dp3, c_rad);
                gux = fmaf(da[5], p3, gux); guy = fmaf(da[6], p3, guy); guz = fmaf(da[7], p3, guz);
                c_rad = fmaf(da[8]*ux + da[9]*uy + da[10]*uz, dp4, c_rad);
                gux = fmaf(da[8], p4, gux); guy = fmaf(da[9], p4, guy); guz = fmaf(da[10], p4, guz);

                float qxx = fmaf(ux, ux, -(1.0f/3.0f)), qyy = fmaf(uy, uy, -(1.0f/3.0f));
                float qxy = ux*uy, qxz = ux*uz, qyz = uy*uz;
                c_rad = fmaf(da[11]*qxx + da[12]*qyy + da[13]*qxy + da[14]*qxz + da[15]*qyz, dp5, c_rad);
                gux = fmaf(p5, 2.0f*da[11]*ux + da[13]*uy + da[14]*uz, gux);
                guy = fmaf(p5, 2.0f*da[12]*uy + da[13]*ux + da[15]*uz, guy);
                guz = fmaf(p5, da[14]*ux + da[15]*uy, guz);

                float c_dr2 = c_rad * two_dxf_dr2;
                float gdot = gux*ux + guy*uy + guz*uz;
                float gx = fmaf(c_dr2, dx, invr * (gux - gdot * ux));
                float gy = fmaf(c_dr2, dy, invr * (guy - gdot * uy));
                float gz = fmaf(c_dr2, dz, invr * (guz - gdot * uz));
                fx += gx; fy += gy; fz += gz;
                if constexpr (DO_VIRIAL) {
                    w0 = fmaf(0.5f * gx, dx, w0); w1 = fmaf(0.5f * gy, dy, w1); w2 = fmaf(0.5f * gz, dz, w2);
                    w3 = fmaf(0.5f * gx, dy, w3); w4 = fmaf(0.5f * gx, dz, w4); w5 = fmaf(0.5f * gy, dz, w5);
                }
            }
            __syncwarp();
        };

        // Front-live K=16 tiles in this species segment
        for (int off = 0; off < max_fc; off += 16) {
            int e = f_beg + off + k;
            bool act = false; int j_loc = 0, spj = seg;
            float dx = 0.f, dy = 0.f, dz = 0.f, r2 = 0.f;
            if (live_i && e < f_end) {
                uint32_t eid = __ldg(&col2[e]);
                j_loc = (int)(eid >> 5);
                float4 rj = __ldg(&pos_s[j_loc]);
                float4 sh = __ldg(&cg_tab->shifts[eid & 31u]);
                dx = (rj.x + sh.x) - ri.x; dy = (rj.y + sh.y) - ri.y; dz = (rj.z + sh.z) - ri.z;
                r2 = dx*dx + dy*dy + dz*dz;
                if (r2 > 1e-12f && r2 < rc2_2) { act = true; spj = (int)__float_as_uint(rj.w); }
            }
            uint32_t bm = __ballot_sync(TCU_FULL, act);
            bool any0 = (bm & 0xFFFFu) != 0u, any1 = (bm >> 16) != 0u;
            if (any0 || any1) process_tile(act, j_loc, spj, dx, dy, dz, r2, any0, any1);
        }

        // Back-skin compacted scan in this species segment
        if (max_sc > 0) {
            int n_buf = 0;
            for (int off = 0; off < max_sc; off += 16) {
                int e = s_beg + off + k;
                bool act = false; int j_loc = 0;
                float dx = 0.f, dy = 0.f, dz = 0.f, r2 = 0.f;
                if (live_i && e < s_end) {
                    uint32_t eid = __ldg(&col2[e]);
                    j_loc = (int)(eid >> 5);
                    float4 rj = __ldg(&pos_s[j_loc]);
                    float4 sh = __ldg(&cg_tab->shifts[eid & 31u]);
                    dx = (rj.x + sh.x) - ri.x; dy = (rj.y + sh.y) - ri.y; dz = (rj.z + sh.z) - ri.z;
                    r2 = dx*dx + dy*dy + dz*dz;
                    act = (r2 > 1e-12f && r2 < rc2_2);
                }
                uint32_t bm = __ballot_sync(TCU_FULL, act);
                uint32_t hbm = (hw == 0) ? (bm & 0xFFFFu) : (bm >> 16);
                int n_new = __popc(hbm), rank = __popc(hbm & ((1u << k) - 1u));
                int n0 = __shfl_sync(TCU_FULL, n_buf + n_new, 0), n1 = __shfl_sync(TCU_FULL, n_buf + n_new, 16);
                if (n0 > 16 || n1 > 16) {
                    bool a2 = (k < n_buf);
                    int jj = a2 ? wsm.u.skin[hw].j[k] : 0;
                    int sp2 = a2 ? (int)__float_as_uint(__ldg(&pos_s[jj]).w) : seg;
                    float x2 = a2 ? wsm.u.skin[hw].dx[k] : 0.f, y2 = a2 ? wsm.u.skin[hw].dy[k] : 0.f;
                    float z2 = a2 ? wsm.u.skin[hw].dz[k] : 0.f, rr = a2 ? wsm.u.skin[hw].r2[k] : 0.f;
                    __syncwarp();
                    process_tile(a2, jj, sp2, x2, y2, z2, rr, n0 > 0, n1 > 0);
                    n_buf = 0;
                }
                if (act) {
                    int dst = n_buf + rank;
                    wsm.u.skin[hw].dx[dst] = dx; wsm.u.skin[hw].dy[dst] = dy;
                    wsm.u.skin[hw].dz[dst] = dz; wsm.u.skin[hw].r2[dst] = r2;
                    wsm.u.skin[hw].j[dst]  = j_loc;
                }
                n_buf += n_new;
                __syncwarp();
            }
            int n0 = __shfl_sync(TCU_FULL, n_buf, 0), n1 = __shfl_sync(TCU_FULL, n_buf, 16);
            if (n0 > 0 || n1 > 0) {
                bool a2 = (k < n_buf);
                int jj = a2 ? wsm.u.skin[hw].j[k] : 0;
                int sp2 = a2 ? (int)__float_as_uint(__ldg(&pos_s[jj]).w) : seg;
                float x2 = a2 ? wsm.u.skin[hw].dx[k] : 0.f, y2 = a2 ? wsm.u.skin[hw].dy[k] : 0.f;
                float z2 = a2 ? wsm.u.skin[hw].dz[k] : 0.f, rr = a2 ? wsm.u.skin[hw].r2[k] : 0.f;
                __syncwarp();
                process_tile(a2, jj, sp2, x2, y2, z2, rr, n0 > 0, n1 > 0);
            }
        }

        // Epilogue: scatter H_acc -> wsm.u.H and contract with bn_plan[seg] -> db_msg!
        const int gid = lane >> 2, tid4 = lane & 3;
        const int r0 = gid, r1 = gid + 8, c0 = tid4 << 1;
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            wsm.u.H.store_el(s, r0, c0 + 0, H_acc[s][0][0]); wsm.u.H.store_el(s, r0, c0 + 1, H_acc[s][0][1]);
            wsm.u.H.store_el(s, r1, c0 + 0, H_acc[s][0][2]); wsm.u.H.store_el(s, r1, c0 + 1, H_acc[s][0][3]);
            wsm.u.H.store_el(s, r0, c0 + 8, H_acc[s][1][0]); wsm.u.H.store_el(s, r0, c0 + 9, H_acc[s][1][1]);
            wsm.u.H.store_el(s, r1, c0 + 8, H_acc[s][1][2]); wsm.u.H.store_el(s, r1, c0 + 9, H_acc[s][1][3]);
        }
        __syncwarp();

        if (live_i) {
            const char* h_base = reinterpret_cast<const char*>(wsm.u.H.base(hw));
            uint32_t bm = __ldg(&cg_tab->bn_meta[seg][k]);
            int p1 = d_S2.bn_p1[seg], p1_pairs = p1 >> 1, tot_pairs = (p1 + d_S2.bn_p2[seg] + 1) >> 1;
            float acc = 0.0f, acc_own = 0.0f;
            for (int p = 0; p < p1_pairs; ++p) {
                uint4 e = __ldg(&cg_tab->bn_plan[seg][p][k]);
                acc = fmaf(__uint_as_float(e.x), *reinterpret_cast<const float*>(h_base + e.y), acc);
                acc = fmaf(__uint_as_float(e.z), *reinterpret_cast<const float*>(h_base + e.w), acc);
            }
            int p2s = p1_pairs;
            if (p1 & 1) {
                uint4 e = __ldg(&cg_tab->bn_plan[seg][p1_pairs][k]);
                acc = fmaf(__uint_as_float(e.x), *reinterpret_cast<const float*>(h_base + e.y), acc);
                if (bm & 0x100u) { acc_own = acc; acc = 0.0f; }
                acc = fmaf(__uint_as_float(e.z), *reinterpret_cast<const float*>(h_base + e.w), acc);
                p2s = p1_pairs + 1;
            } else {
                if (bm & 0x100u) { acc_own = acc; acc = 0.0f; }
            }
            for (int p = p2s; p < tot_pairs; ++p) {
                uint4 e = __ldg(&cg_tab->bn_plan[seg][p][k]);
                acc = fmaf(__uint_as_float(e.x), *reinterpret_cast<const float*>(h_base + e.y), acc);
                acc = fmaf(__uint_as_float(e.z), *reinterpret_cast<const float*>(h_base + e.w), acc);
            }
            float own = (bm & 0x100u) ? acc_own : acc;
            const uint32_t hmask = (hw == 0) ? 0x0000FFFFu : 0xFFFF0000u;
            float ov  = __shfl_sync(hmask, acc, bm & 15u, 16);
            db_msg += (bm & 0x200u) ? (own + ov) : own;
        }
        __syncwarp();
    }

    float db_atom = (live_i && dB_atom_in) ? __ldg(&dB_atom_in[(size_t)i * 16 + k]) : 0.0f;
    auto hw_red = [](float v) -> float {
        v += __shfl_xor_sync(TCU_FULL, v, 8);
        v += __shfl_xor_sync(TCU_FULL, v, 4);
        v += __shfl_xor_sync(TCU_FULL, v, 2);
        v += __shfl_xor_sync(TCU_FULL, v, 1);
        return v;
    };
    fx = hw_red(fx); fy = hw_red(fy); fz = hw_red(fz);
    if (live_i && k == 0) F_out[i] = make_float4(fx, fy, fz, 0.0f);
    if constexpr (DO_VIRIAL) {
        w0 = hw_red(w0); w1 = hw_red(w1); w2 = hw_red(w2);
        w3 = hw_red(w3); w4 = hw_red(w4); w5 = hw_red(w5);
        if (live_i && k == 0) {
            atomicAdd(&W_out[0], (double)w0); atomicAdd(&W_out[1], (double)w1); atomicAdd(&W_out[2], (double)w2);
            atomicAdd(&W_out[3], (double)w3); atomicAdd(&W_out[4], (double)w4); atomicAdd(&W_out[5], (double)w5);
        }
    }
    if (live_i) dB_out[(size_t)i * 16 + k] = db_atom + db_msg;
}

// ============================================================================
// PART B: Stage-2 Atom Kernel (k_s2_atom<H1, H2>): 128 thr, 0 B SMEM, 0 B STACK!
//   Fixes 1024x expf() bug (now H1 expf total!) + 100% float4 __ldg broadcast!
// ============================================================================
template <int H1, int H2>
__global__ void __launch_bounds__(128, 3) k_s2_atom(
    int N, int N_stride,
    const float4* __restrict__ pos_s,
    const FoldedAtomW* __restrict__ W,
    const float* __restrict__ Y_in,         // [N, 16] padded -> 4 float4 loads!
    const float* __restrict__ B_f32_in,     // [16, N_stride] SoA -> 100% coalesced!
    const float* __restrict__ pre1_in,      // [H1, N_stride] SoA -> 100% coalesced!
    const float* __restrict__ Glong_in,     // [N, CG_EFF, 4] or nullptr
    const float* __restrict__ E1_in,        // [N]
    const float* __restrict__ Epair_in,     // [N]
    const float* __restrict__ Ezbl_in,      // [N]
    const float* __restrict__ sw_in,        // [N]
    const float* __restrict__ dsw_fac_in,   // [N]
    float* __restrict__ Eatom_out,          // [N] (with e0[sp] added!)
    float* __restrict__ eml_dsw_out,        // [N] Eml * dsw_fac (for ZBL-switch bwd!)
    float* __restrict__ dB_atom_out,        // [N, 16]
    float* __restrict__ dH1_s2_out,         // [H1, N_stride] SoA (if h1_skip)
    float* __restrict__ dGlong_s2_out,      // [N, CG_EFF, 4] (if n_long > 0)
    MdPack64* __restrict__ pack64_out)      // [N]
{
    const int i = blockIdx.x * 128 + threadIdx.x;
    if (i >= N) return;
    const int sp = (int)__float_as_uint(__ldg(&pos_s[i]).w);
    if (sp >= d_S1.n_sp) {
        Eatom_out[i] = 0.0f; eml_dsw_out[i] = 0.0f;
        uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        pack64_out[i] = MdPack64{z4, z4, z4, z4};
        return;
    }

    const float4* yp4 = reinterpret_cast<const float4*>(Y_in + (size_t)i * 16);
    const float  sw = __ldg(&sw_in[i]);
    const int h1_off = d_S1.h1_skip ? H1 : 0;
    const bool l2_skip = (d_S1.l2_skip != 0);
    const int n_long = d_S1.n_long;
    const int cg_eff = d_S1.cg_eff;

    // 1. Initialize pre2[H2] from b2_1 and stream SoA H1_skip (100% coalesced 128B reads!)
    float pre2[H2];
    {
        const float4* b4 = reinterpret_cast<const float4*>(W->b2_1[sp]);
        #pragma unroll
        for (int q = 0; q < H2 / 4; ++q) {
            float4 bv = __ldg(b4 + q);
            pre2[4*q + 0] = bv.x; pre2[4*q + 1] = bv.y; pre2[4*q + 2] = bv.z; pre2[4*q + 3] = bv.w;
        }
    }
    const float* w2_sp = &W->W2_1[sp][0][0];
    if (d_S1.h1_skip) {
        #pragma unroll 1
        for (int k = 0; k < H1; ++k) {
            float p1 = __ldg(&pre1_in[(size_t)k * N_stride + i]);
            float hk = p1 * md_rcp_nr(1.0f + expf(-p1));
            const float4* wp = reinterpret_cast<const float4*>(w2_sp + (size_t)k * S2_H_MAX);
            #pragma unroll
            for (int q = 0; q < H2 / 4; ++q) {
                float4 w = __ldg(wp + q);
                pre2[4*q + 0] = fmaf(hk, w.x, pre2[4*q + 0]);
                pre2[4*q + 1] = fmaf(hk, w.y, pre2[4*q + 1]);
                pre2[4*q + 2] = fmaf(hk, w.z, pre2[4*q + 2]);
                pre2[4*q + 3] = fmaf(hk, w.w, pre2[4*q + 3]);
            }
        }
    }

    // 2. Scope A: Forward-only load of float4 Y + SoA B_f32 -> stream 35 invariants + n_long -> input regs DIE!
    float E2 = __ldg(&W->b2_2[sp]);
    {
        float4 yf0 = __ldg(&yp4[0]), yf1 = __ldg(&yp4[1]), yf2 = __ldg(&yp4[2]), yf3 = __ldg(&yp4[3]);
        float y0[4]  = {yf0.x, yf0.y, yf0.z, yf0.w};
        float ye0[3] = {yf1.x, yf1.y, yf1.z};
        float ye1[3] = {yf1.w, yf2.x, yf2.y};
        float yt[5]  = {yf2.z, yf2.w, yf3.x, yf3.y, yf3.z};
        float bsc[4], bp0[3], bp1[3], bq[5];
        #pragma unroll
        for (int a = 0; a < 4; ++a) bsc[a] = __ldg(&B_f32_in[(size_t)a * N_stride + i]);
        #pragma unroll
        for (int d = 0; d < 3; ++d) {
            bp0[d] = __ldg(&B_f32_in[(size_t)(4 + d) * N_stride + i]);
            bp1[d] = __ldg(&B_f32_in[(size_t)(7 + d) * N_stride + i]);
        }
        #pragma unroll
        for (int c = 0; c < 5; ++c) bq[c] = __ldg(&B_f32_in[(size_t)(10 + c) * N_stride + i]);

        int p_idx = 0;
        auto emit2 = [&](float val) {
            if (l2_skip) E2 = fmaf(__ldg(&W->u2lin[sp][p_idx]), val, E2);
            const float4* wp = reinterpret_cast<const float4*>(w2_sp + (size_t)(h1_off + p_idx) * S2_H_MAX);
            ++p_idx;
            #pragma unroll
            for (int q = 0; q < H2 / 4; ++q) {
                float4 w = __ldg(wp + q);
                pre2[4*q + 0] = fmaf(val, w.x, pre2[4*q + 0]);
                pre2[4*q + 1] = fmaf(val, w.y, pre2[4*q + 1]);
                pre2[4*q + 2] = fmaf(val, w.z, pre2[4*q + 2]);
                pre2[4*q + 3] = fmaf(val, w.w, pre2[4*q + 3]);
            }
        };
        auto dot3 = [](const float a[3], const float b[3]) { return fmaf(a[0], b[0], fmaf(a[1], b[1], a[2]*b[2])); };

        #pragma unroll
        for (int a = 0; a < 4; ++a) emit2(y0[a]);
        #pragma unroll
        for (int a = 0; a < 4; ++a) emit2(bsc[a]);
        emit2(dot3(ye0, ye0)); emit2(dot3(ye0, ye1)); emit2(dot3(ye1, ye1));
        emit2(dot3(ye0, bp0)); emit2(dot3(ye0, bp1)); emit2(dot3(ye1, bp0)); emit2(dot3(ye1, bp1));
        emit2(md_q_frob(yt, yt)); emit2(md_q_frob(yt, bq));
        emit2(md_vQv(ye0, yt, ye0)); emit2(md_vQv(ye0, yt, ye1)); emit2(md_vQv(ye1, yt, ye1));
        emit2(md_vQv(bp0, yt, bp0)); emit2(md_vQv(bp0, yt, bp1)); emit2(md_vQv(bp1, yt, bp1));
        emit2(md_vQv(ye0, yt, bp0)); emit2(md_vQv(ye0, yt, bp1));
        emit2(md_vQv(ye1, yt, bp0)); emit2(md_vQv(ye1, yt, bp1));
        emit2(md_vQv(ye0, bq, ye0)); emit2(md_vQv(ye0, bq, ye1)); emit2(md_vQv(ye1, bq, ye1));
        emit2(md_vQv(ye0, bq, bp0)); emit2(md_vQv(ye0, bq, bp1));
        emit2(md_vQv(ye1, bq, bp0)); emit2(md_vQv(ye1, bq, bp1));
        emit2(md_trQ3(yt));
        if (n_long > 0 && Glong_in) {
            const float* glp = Glong_in + (size_t)i * n_long;
            #pragma unroll 1
            for (int r = 0; r < 4; ++r)
                #pragma unroll 1
                for (int c = 0; c < cg_eff; ++c) emit2(__ldg(&glp[c * 4 + r]));
        }
    }

    // 3. In-place SiLU forward -> overwrite pre2[h] with dpre2[h] (100% STATIC indices -> 0 B STACK!)
    {
        const float4* w2_4 = reinterpret_cast<const float4*>(W->W2_2[sp]);
        auto silu_one = [&](float& pv, float w2h) {
            float sig = md_rcp_nr(1.0f + expf(-pv));
            E2 = fmaf(w2h, pv * sig, E2);
            pv = sw * w2h * sig * fmaf(pv, 1.0f - sig, 1.0f);
        };
        #pragma unroll
        for (int q = 0; q < H2 / 4; ++q) {
            float4 w = __ldg(w2_4 + q);
            silu_one(pre2[4*q + 0], w.x);
            silu_one(pre2[4*q + 1], w.y);
            silu_one(pre2[4*q + 2], w.z);
            silu_one(pre2[4*q + 3], w.w);
        }
    }

    float ep  = Epair_in ? __ldg(&Epair_in[i]) : 0.0f;
    float Eml = __ldg(&E1_in[i]) + E2 + ep;
    Eatom_out[i]   = __ldg(&Ezbl_in[i]) + sw * Eml + __ldg(&W->e0[sp]);
    eml_dsw_out[i] = Eml * __ldg(&dsw_fac_in[i]);

    // 4. Backward to H1 (if h1_skip) -> 100% COALESCED SoA write!
    if (d_S1.h1_skip && dH1_s2_out) {
        #pragma unroll 1
        for (int k = 0; k < H1; ++k) {
            const float4* wp = reinterpret_cast<const float4*>(w2_sp + (size_t)k * S2_H_MAX);
            float s = 0.0f;
            #pragma unroll
            for (int q = 0; q < H2 / 4; ++q) {
                float4 w = __ldg(wp + q);
                s = fmaf(w.x, pre2[4*q+0], fmaf(w.y, pre2[4*q+1], fmaf(w.z, pre2[4*q+2], fmaf(w.w, pre2[4*q+3], s))));
            }
            dH1_s2_out[(size_t)k * N_stride + i] = s;
        }
    }

    // 5. Scope B: Reload L1-hot float4 Y + SoA B_f32 (prevent live-range hoist via asm barrier) + backward + PACK64!
    const float4* yp4_b = yp4;
    const float*  bf_b  = B_f32_in;
    asm volatile("" : "+l"(yp4_b), "+l"(bf_b));

    int p_idx = 0;
    auto next_din2 = [&]() -> float {
        float s = l2_skip ? (sw * __ldg(&W->u2lin[sp][p_idx])) : 0.0f;
        const float4* wp = reinterpret_cast<const float4*>(w2_sp + (size_t)(h1_off + p_idx) * S2_H_MAX);
        ++p_idx;
        #pragma unroll
        for (int q = 0; q < H2 / 4; ++q) {
            float4 w = __ldg(wp + q);
            s = fmaf(w.x, pre2[4*q+0], fmaf(w.y, pre2[4*q+1], fmaf(w.z, pre2[4*q+2], fmaf(w.w, pre2[4*q+3], s))));
        }
        return s;
    };

    float dY[15];
    float dB_sc[4];
    #pragma unroll
    for (int a = 0; a < 4; ++a) dY[a] = next_din2();
    #pragma unroll
    for (int a = 0; a < 4; ++a) dB_sc[a] = next_din2();

    float4 yf1 = __ldg(&yp4_b[1]), yf2 = __ldg(&yp4_b[2]), yf3 = __ldg(&yp4_b[3]);
    float ye0[3] = {yf1.x, yf1.y, yf1.z};
    float ye1[3] = {yf1.w, yf2.x, yf2.y};
    float yt[5]  = {yf2.z, yf2.w, yf3.x, yf3.y, yf3.z};
    float bp0[3], bp1[3], bq[5];
    #pragma unroll
    for (int d = 0; d < 3; ++d) {
        bp0[d] = __ldg(&bf_b[(size_t)(4 + d) * N_stride + i]);
        bp1[d] = __ldg(&bf_b[(size_t)(7 + d) * N_stride + i]);
    }
    #pragma unroll
    for (int c = 0; c < 5; ++c) bq[c] = __ldg(&bf_b[(size_t)(10 + c) * N_stride + i]);

    float dye0[3] = {}, dye1[3] = {}, dbp0[3] = {}, dbp1[3] = {}, dyt[5] = {}, dbq[5] = {};
    auto dot_bwd = [](float g, const float a[3], const float b[3], float da[3], float db[3]) {
        #pragma unroll
        for (int d = 0; d < 3; ++d) { da[d] = fmaf(g, b[d], da[d]); db[d] = fmaf(g, a[d], db[d]); }
    };
    dot_bwd(next_din2(), ye0, ye0, dye0, dye0);
    dot_bwd(next_din2(), ye0, ye1, dye0, dye1);
    dot_bwd(next_din2(), ye1, ye1, dye1, dye1);
    dot_bwd(next_din2(), ye0, bp0, dye0, dbp0);
    dot_bwd(next_din2(), ye0, bp1, dye0, dbp1);
    dot_bwd(next_din2(), ye1, bp0, dye1, dbp0);
    dot_bwd(next_din2(), ye1, bp1, dye1, dbp1);
    md_q_frob_bwd(next_din2(), yt, yt, dyt, dyt);
    md_q_frob_bwd(next_din2(), yt, bq, dyt, dbq);
    md_vQv_bwd(next_din2(), ye0, yt, ye0, dye0, dyt, dye0);
    md_vQv_bwd(next_din2(), ye0, yt, ye1, dye0, dyt, dye1);
    md_vQv_bwd(next_din2(), ye1, yt, ye1, dye1, dyt, dye1);
    md_vQv_bwd(next_din2(), bp0, yt, bp0, dbp0, dyt, dbp0);
    md_vQv_bwd(next_din2(), bp0, yt, bp1, dbp0, dyt, dbp1);
    md_vQv_bwd(next_din2(), bp1, yt, bp1, dbp1, dyt, dbp1);
    md_vQv_bwd(next_din2(), ye0, yt, bp0, dye0, dyt, dbp0);
    md_vQv_bwd(next_din2(), ye0, yt, bp1, dye0, dyt, dbp1);
    md_vQv_bwd(next_din2(), ye1, yt, bp0, dye1, dyt, dbp0);
    md_vQv_bwd(next_din2(), ye1, yt, bp1, dye1, dyt, dbp1);
    md_vQv_bwd(next_din2(), ye0, bq, ye0, dye0, dbq, dye0);
    md_vQv_bwd(next_din2(), ye0, bq, ye1, dye0, dbq, dye1);
    md_vQv_bwd(next_din2(), ye1, bq, ye1, dye1, dbq, dye1);
    md_vQv_bwd(next_din2(), ye0, bq, bp0, dye0, dbq, dbp0);
    md_vQv_bwd(next_din2(), ye0, bq, bp1, dye0, dbq, dbp1);
    md_vQv_bwd(next_din2(), ye1, bq, bp0, dye1, dbq, dbp0);
    md_vQv_bwd(next_din2(), ye1, bq, bp1, dye1, dbq, dbp1);
    md_trQ3_bwd(next_din2(), yt, dyt);

    if (n_long > 0 && dGlong_s2_out) {
        float* dst = dGlong_s2_out + (size_t)i * n_long;
        #pragma unroll 1
        for (int r = 0; r < 4; ++r)
            #pragma unroll 1
            for (int c = 0; c < cg_eff; ++c) dst[c * 4 + r] = next_din2();
    }

    #pragma unroll
    for (int d = 0; d < 3; ++d) { dY[4 + d] = dye0[d]; dY[7 + d] = dye1[d]; }
    #pragma unroll
    for (int c = 0; c < 5; ++c) { dY[10 + c] = dyt[c]; }

    float4* db_dst4 = reinterpret_cast<float4*>(dB_atom_out + (size_t)i * 16);
    db_dst4[0] = make_float4(dB_sc[0], dB_sc[1], dB_sc[2], dB_sc[3]);
    db_dst4[1] = make_float4(dbp0[0], dbp0[1], dbp0[2], dbp1[0]);
    db_dst4[2] = make_float4(dbp1[1], dbp1[2], dbq[0], dbq[1]);
    db_dst4[3] = make_float4(dbq[2], dbq[3], dbq[4], 0.0f);

    // 6. Melt-safe PACK64: [B_f16 (32 B), dY_hat (30 B), sigma (2 B)]
    float amax = 0.0f;
    #pragma unroll
    for (int a = 0; a < 15; ++a) amax = fmaxf(amax, fabsf(dY[a]));
    float sig = fmaxf(amax * (1.0f / 64.0f), 6.103515625e-5f); // >= 2^-14
    __half sig_h = __float2half_rn(sig);
    float sig_q = __half2float(sig_h);
    float inv_s = 1.0f / sig_q;

    float bsc0 = __ldg(&bf_b[(size_t)0 * N_stride + i]);
    float bsc1 = __ldg(&bf_b[(size_t)1 * N_stride + i]);
    float bsc2 = __ldg(&bf_b[(size_t)2 * N_stride + i]);
    float bsc3 = __ldg(&bf_b[(size_t)3 * N_stride + i]);
    MdPack64 pk;
    pk.b0  = md_pack_h8(bsc0, bsc1, bsc2, bsc3, bp0[0], bp0[1], bp0[2], bp1[0]);
    pk.b1  = md_pack_h8(bp1[1], bp1[2], bq[0], bq[1], bq[2], bq[3], bq[4], 1.0f);
    pk.dy0 = md_pack_h8(dY[0]*inv_s, dY[1]*inv_s, dY[2]*inv_s, dY[3]*inv_s,
                        dY[4]*inv_s, dY[5]*inv_s, dY[6]*inv_s, dY[7]*inv_s);
    pk.dy1 = md_pack_h8(dY[8]*inv_s, dY[9]*inv_s, dY[10]*inv_s, dY[11]*inv_s,
                        dY[12]*inv_s, dY[13]*inv_s, dY[14]*inv_s, sig_q);
    pack64_out[i] = pk;
}

// ============================================================================
// PART C: Zero-rsqrt Two-Scale Scalar Long Branch (R_long=4 + FP32 pair_p+pcal)
//   16 lanes/atom (8 atoms per 128-thr CTA -> matches Screen-0 2.93 ns PART_L2!),
//   ZERO rsqrtf, ZERO Y_lm, ZERO TC, ZERO force atomics!
// ============================================================================
template <int CG_EFF, bool USE_EZ>
__global__ void __launch_bounds__(128, 8) k_long_fwd(
    int N,
    const int* __restrict__ row_l,
    const uint32_t* __restrict__ col_l,
    const float4* __restrict__ pos_s,
    const float4* __restrict__ shifts,
    const LongRadBin* __restrict__ long_lut,
    const PairLutBin* __restrict__ pair_lut,
    const FoldedAtomW* __restrict__ W,
    float* __restrict__ Glong_out,   // [N, CG_EFF, 4] float4-aligned
    float* __restrict__ Epair_out)   // [N]
{
    const int lane   = threadIdx.x & 7;
    const int i      = (blockIdx.x << 4) + (threadIdx.x >> 3);
    if (i >= N) return;
    float4 ri = __ldg(&pos_s[i]);
    int spi   = (int)__float_as_uint(ri.w);
    if (spi >= d_S2.n_sp) { if (lane == 0) Epair_out[i] = 0.0f; return; }

    const int e_beg = __ldg(&row_l[i]), e_end = __ldg(&row_l[i + 1]);
    const float rcl2 = d_S2.rc_long2, c_al = d_S2.c_al, c_ul = d_S2.c_ul;

    float acc[4][CG_EFF];
    #pragma unroll
    for (int r = 0; r < 4; ++r)
        #pragma unroll
        for (int c = 0; c < CG_EFF; ++c) acc[r][c] = 0.0f;
    float ep = 0.0f;

    for (int e = e_beg + lane; e < e_end; e += 8) {
        uint32_t eid = __ldg(&col_l[e]);
        int j = (int)(eid >> 5);
        float4 rj = __ldg(&pos_s[j]);
        float4 sh = __ldg(&shifts[eid & 31u]);
        float dx = (rj.x + sh.x) - ri.x;
        float dy = (rj.y + sh.y) - ri.y;
        float dz = (rj.z + sh.z) - ri.z;
        float r2 = dx*dx + dy*dy + dz*dz;
        if (r2 <= 1e-12f || r2 >= rcl2) continue;

        int spj = (int)__float_as_uint(rj.w);
        float q  = md_rcp_nr(fmaf(c_al, r2, 1.0f));
        float xf = (c_ul * r2) * q;
        int lk   = min(max((int)xf, 0), LUT_NI - 1);
        float xi = xf - (float)lk;
        size_t lidx = (size_t)sym_pair(spi, spj) * LUT_NI + lk;
        const LongRadBin* lb = &long_lut[lidx];
        float p0, p1, p2, p3;
        md_eval_h2_val(__ldg(&lb->p01), xi, p0, p1);
        md_eval_h2_val(__ldg(&lb->p23), xi, p2, p3);
        ep += 0.5f * md_eval_f4_val(__ldg(&pair_lut[lidx]), xi);

        if constexpr (!USE_EZ) {
            #pragma unroll
            for (int c = 0; c < CG_EFF; ++c) {
                if (c == spj) { acc[0][c] += p0; acc[1][c] += p1; acc[2][c] += p2; acc[3][c] += p3; }
            }
        } else {
            #pragma unroll
            for (int c = 0; c < CG_EFF; ++c) {
                float ec = W->ez[spj][c];
                acc[0][c] = fmaf(p0, ec, acc[0][c]); acc[1][c] = fmaf(p1, ec, acc[1][c]);
                acc[2][c] = fmaf(p2, ec, acc[2][c]); acc[3][c] = fmaf(p3, ec, acc[3][c]);
            }
        }
    }

    const uint32_t gmask = 0xFFu << (threadIdx.x & 24);
    auto red8 = [&](float v) -> float {
        v += __shfl_xor_sync(gmask, v, 4, 8);
        v += __shfl_xor_sync(gmask, v, 2, 8);
        v += __shfl_xor_sync(gmask, v, 1, 8);
        return v;
    };
    ep = red8(ep);
    float4* gl_dst4 = reinterpret_cast<float4*>(Glong_out);
    #pragma unroll
    for (int c = 0; c < CG_EFF; ++c) {
        float v0 = red8(acc[0][c]), v1 = red8(acc[1][c]), v2 = red8(acc[2][c]), v3 = red8(acc[3][c]);
        if (lane == 0) gl_dst4[(size_t)i * CG_EFF + c] = make_float4(v0, v1, v2, v3);
    }
    if (lane == 0) Epair_out[i] = ep;
}

template <int CG_EFF, bool USE_EZ, bool DO_VIRIAL = false>
__global__ void __launch_bounds__(128, 8) k_long_bwd(
    int N,
    const int* __restrict__ row_l,
    const uint32_t* __restrict__ col_l,
    const float4* __restrict__ pos_s,
    const float4* __restrict__ shifts,
    const LongRadBin* __restrict__ long_lut,
    const PairLutBin* __restrict__ pair_lut,
    const FoldedAtomW* __restrict__ W,
    const float* __restrict__ dGlong_in, // [N, CG_EFF, 4] float4-aligned
    const float* __restrict__ sw_in,
    const int*   __restrict__ d_has_zbl,
    float4* __restrict__ F_io,           // ADDS zero-atomic long+pair force into F_io[i]!
    double* __restrict__ W_out)
{
    const int lane = threadIdx.x & 7;
    const int i    = (blockIdx.x << 4) + (threadIdx.x >> 3);
    if (i >= N) return;
    float4 ri = __ldg(&pos_s[i]);
    int spi   = (int)__float_as_uint(ri.w);
    if (spi >= d_S2.n_sp) return;

    const int e_beg = __ldg(&row_l[i]), e_end = __ldg(&row_l[i + 1]);
    const float rcl2 = d_S2.rc_long2, c_al = d_S2.c_al, c_ul = d_S2.c_ul;
    const bool has_zbl = (d_has_zbl != nullptr) && (__ldg(d_has_zbl) != 0);
    const float sw_i = has_zbl ? __ldg(&sw_in[i]) : 1.0f;

    // Cache atom i's dGlong[CG_EFF] as float4 in registers (1 LDG.128 per c!)
    const float4* dgl4 = reinterpret_cast<const float4*>(dGlong_in);
    float4 dgi[CG_EFF];
    #pragma unroll
    for (int c = 0; c < CG_EFF; ++c) dgi[c] = __ldg(&dgl4[(size_t)i * CG_EFF + c]);

    float fx = 0.0f, fy = 0.0f, fz = 0.0f;
    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f, w4 = 0.0f, w5 = 0.0f;

    for (int e = e_beg + lane; e < e_end; e += 8) {
        uint32_t eid = __ldg(&col_l[e]);
        int j = (int)(eid >> 5);
        float4 rj = __ldg(&pos_s[j]);
        float4 sh = __ldg(&shifts[eid & 31u]);
        float dx = (rj.x + sh.x) - ri.x;
        float dy = (rj.y + sh.y) - ri.y;
        float dz = (rj.z + sh.z) - ri.z;
        float r2 = dx*dx + dy*dy + dz*dz;
        if (r2 <= 1e-12f || r2 >= rcl2) continue;

        int spj = (int)__float_as_uint(rj.w);
        float q  = md_rcp_nr(fmaf(c_al, r2, 1.0f));
        float xf = (c_ul * r2) * q;
        int lk   = min(max((int)xf, 0), LUT_NI - 1);
        float xi = xf - (float)lk;
        // ZERO rsqrtf! dphi/dr * u = (2 * dxf/dr^2 * dphi/dxf) * d_ij!
        float two_dxf_dr2 = (2.0f * c_ul) * (q * q);
        size_t lidx = (size_t)sym_pair(spi, spj) * LUT_NI + lk;
        const LongRadBin* lb = &long_lut[lidx];
        float p0, dp0, p1, dp1, p2, dp2, p3, dp3, vp, dvp;
        md_eval_h2_lut(__ldg(&lb->p01), xi, p0, dp0, p1, dp1);
        md_eval_h2_lut(__ldg(&lb->p23), xi, p2, dp2, p3, dp3);
        md_eval_f4_pair(__ldg(&pair_lut[lidx]), xi, vp, dvp);
        if (has_zbl) dvp *= 0.5f * (sw_i + __ldg(&sw_in[j]));

        float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
        if constexpr (!USE_EZ) {
            float4 di = (spj == 0) ? dgi[0] : ((CG_EFF > 2 && spj == 2) ? dgi[2] : dgi[1]);
            float4 dj = __ldg(&dgl4[(size_t)j * CG_EFF + spi]);
            c0 = di.x + dj.x; c1 = di.y + dj.y; c2 = di.z + dj.z; c3 = di.w + dj.w;
        } else {
            #pragma unroll
            for (int c = 0; c < CG_EFF; ++c) {
                float ej = __ldg(&W->ez[spj][c]), ei = __ldg(&W->ez[spi][c]);
                float4 dj = __ldg(&dgl4[(size_t)j * CG_EFF + c]);
                c0 = fmaf(dgi[c].x, ej, fmaf(dj.x, ei, c0));
                c1 = fmaf(dgi[c].y, ej, fmaf(dj.y, ei, c1));
                c2 = fmaf(dgi[c].z, ej, fmaf(dj.z, ei, c2));
                c3 = fmaf(dgi[c].w, ej, fmaf(dj.w, ei, c3));
            }
        }
        float sc = two_dxf_dr2 * fmaf(c3, dp3, fmaf(c2, dp2, fmaf(c1, dp1, fmaf(c0, dp0, dvp))));
        float gx = sc * dx, gy = sc * dy, gz = sc * dz;
        fx += gx; fy += gy; fz += gz;
        if constexpr (DO_VIRIAL) {
            w0 = fmaf(0.5f * gx, dx, w0); w1 = fmaf(0.5f * gy, dy, w1); w2 = fmaf(0.5f * gz, dz, w2);
            w3 = fmaf(0.5f * gx, dy, w3); w4 = fmaf(0.5f * gx, dz, w4); w5 = fmaf(0.5f * gy, dz, w5);
        }
    }

    const uint32_t gmask = 0xFFu << (threadIdx.x & 24);
    auto red8 = [&](float v) -> float {
        v += __shfl_xor_sync(gmask, v, 4, 8);
        v += __shfl_xor_sync(gmask, v, 2, 8);
        v += __shfl_xor_sync(gmask, v, 1, 8);
        return v;
    };
    fx = red8(fx); fy = red8(fy); fz = red8(fz);
    if (lane == 0) {
        float4 prev = F_io[i];
        F_io[i] = make_float4(prev.x + fx, prev.y + fy, prev.z + fz, 0.0f);
    }
    if constexpr (DO_VIRIAL) {
        w0 = red8(w0); w1 = red8(w1); w2 = red8(w2);
        w3 = red8(w3); w4 = red8(w4); w5 = red8(w5);
        if (lane == 0) {
            atomicAdd(&W_out[0], (double)w0); atomicAdd(&W_out[1], (double)w1); atomicAdd(&W_out[2], (double)w2);
            atomicAdd(&W_out[3], (double)w3); atomicAdd(&W_out[4], (double)w4); atomicAdd(&W_out[5], (double)w5);
        }
    }
}

} // namespace tcu_md
