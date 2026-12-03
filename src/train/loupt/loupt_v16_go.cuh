// V16 dispatch: tc_v16_go (one layout shape's pass, its kernel variants chosen by g_v16_l2h / g_v16_k3p / g_v16_k3g)
// and tc_v16_pick_impl<P> (the shapes of part P). Included by loupt.cu (one translation unit, every part) and by
// loupt_v16_part.cu (-DLOUPT_V16_PART=p, one part; loupt.cu then built with -DLOUPT_V16_SPLIT): src/train/loupt/build.sh.
// Default build is lean: TW 1 runs OPT 0, TW 2 outside the fold OPT 3, no --k3-paths 1 (OPT 195 / 227) and no NW 4;
// -DLOUPT_V16_ALL builds every variant as before (2 Dec 2026: 2,376 k1 / k3 instances, 17 min on leto).
#pragma once
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include "loupt_tc_v16.cuh"

#ifndef CK
#define CK(x)                                                                                          \
    do {                                                                                               \
        cudaError_t e_ = (x);                                                                          \
        if (e_ != cudaSuccess) {                                                                       \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); \
            std::exit(1);                                                                              \
        }                                                                                              \
    } while (0)
#endif
#if defined(LOUPT_V16_SPLIT) && defined(LOUPT_TC_PROF)
#error "-DLOUPT_TC_PROF needs the one-unit build (g_tc_prof is per translation unit)"
#endif

using namespace loupt;
extern int g_v16_l2h, g_v16_k3g, g_v16_k3p;  // defined in loupt.cu
// g_v16_ch (LOUPT_V16_CH=1): k1 / k3 in chunks of <= 16 edges, two a pass (OPT & 2048; the PD 3 fold instances 451 /
// 483); g_v16_one (LOUPT_V16_ONE=1, with g_v16_ch): the one-layer pass, k0 + k1 + k3 + k0b with kt_v16_k1 / k3<ONE>
extern int g_v16_ch, g_v16_one;
// g_v16_sb (LOUPT_V16_SB=1, with g_v16_ch, PD 2): kt_v16_k3's edges backward one edge a lane in FP32 (OPT & 4096)
extern int g_v16_sb;
extern int g_v16_pair;  // LOUPT_V16_PAIR (with g_v16_sb): OPT & 8192, k3's edge-paired binary16 contraction
// S-G width diets on the one-layer K3 fold (lmax 2, S 0 c0 4 nb 4, prec 0, SB): 1 = H 16; 6 = C 8 K2 4; 15 = C 8 K2 4 K3 4
// H 16 (OPT | diet << 22); lmax 1 without K3 (S 0 c0 4 nb 4, SB, prec 0 / 2 / 3 / 4): 1 = H 16; 6 = C 8 K2 4; 7 = C 8 K2 4
// H 16; set by the bench from the student's widths
extern int g_v16_diet;
extern int g_v16_fuse0;  // LOUPT_V16_FUSE0=1 (E4): k0b runs inside the tail sweep (kt_v16_k0b_tail), not here
extern tc::V16Il g_v16_il0, g_v16_il1, g_v16_il2;
// LOUPT_V16_SHELL=1 with --rc-ang (bench; A4): the shell list (rc_ang <= r < rc1) and its rows; k1 / k3 at OPT | 16384
extern int g_v16_shell;
extern int g_v16_shell_es;  // the shell list has edges (0 with --rc-ang-lmin >= 2: no shell kernels)
extern tc::V16Il g_v16_ilS;
extern const int* g_v16_rowS;  // lists 0 / 1 / 2 as index lists, when the bench made them
extern int g_v16_shell_u, g_v16_shell_lpa, g_v16_shell_vec;  // LOUPT_V16_SHELL_K / _VEC: the batched shell sweeps
extern const float4* g_v16_vecS;                              // the shell list as stored float4 records
// the shell sweeps (S 0, c0 4, NB 4 / 8): shell_f / _b(n), or shell_f2 / b2 at (U, LPA, IL)
template <int NB, int U, int LPA, bool IL>
static void v16_shell_launch(bool fwd, int N, const tc::TcW2v16& w, const float* dS0, float* G0, const float* dDG0, float* dDs,
                             float* F, cudaStream_t st) {
    const int grid = (N + 256 / LPA - 1) / (256 / LPA);
    if (fwd) tc::kt_v16_shell_f2<4, NB, U, LPA, IL><<<grid, 256, 0, st>>>(N, w, g_v16_rowS, g_v16_ilS, g_v16_vecS, dS0, G0);
    else tc::kt_v16_shell_b2<4, NB, U, LPA, IL><<<grid, 256, 0, st>>>(N, w, g_v16_rowS, g_v16_ilS, g_v16_vecS, dS0, dDG0, dDs, F);
}
template <int NB>
static void v16_shell_sweep(bool fwd, int N, const tc::TcW2v16& w, const float* dS0, float* G0, const float* dDG0, float* dDs,
                            float* F, cudaStream_t st) {
    const int u = g_v16_shell_u, lpa = g_v16_shell_lpa;
    const bool il = !g_v16_shell_vec;
    if (u == 0) {
        if (fwd) tc::kt_v16_shell_f<4, NB><<<(N + 31) / 32, 256, 0, st>>>(N, w, g_v16_rowS, g_v16_ilS, dS0, G0);
        else if constexpr (NB == 4) tc::kt_v16_shell_b<4, 4><<<(N + 31) / 32, 256, 0, st>>>(N, w, g_v16_rowS, g_v16_ilS, dS0, dDG0, dDs, F);
        else tc::kt_v16_shell_bn<4, NB><<<(N + 31) / 32, 256, 0, st>>>(N, w, g_v16_rowS, g_v16_ilS, dS0, dDG0, dDs, F);
    }
#define V16_SH(U_, L_)                                                                                      \
    else if (u == U_ && lpa == L_) {                                                                         \
        if (il) v16_shell_launch<NB, U_, L_, true>(fwd, N, w, dS0, G0, dDG0, dDs, F, st);                    \
        else v16_shell_launch<NB, U_, L_, false>(fwd, N, w, dS0, G0, dDG0, dDs, F, st);                      \
    }
    V16_SH(2, 8) V16_SH(4, 8) V16_SH(2, 4) V16_SH(4, 4)
#undef V16_SH
}
constexpr int kV16Parts = 8;
#ifdef LOUPT_V16_ALL
#define LOUPT_V16_NW4(...) if (nw == 4) { __VA_ARGS__ }
#else
#define LOUPT_V16_NW4(...)
#endif
// lean build: a variant asked for by g_v16_l2h / --k3-paths 1 that is not built runs the base one; said once
static inline void v16_lean_note(int opt, int prec, int ran) {
#ifndef LOUPT_V16_ALL
    static bool said = false;
    if (!said && (opt != ran || prec != 0 || g_v16_k3p == 1)) {
        std::printf("v16 lean build: OPT %d prec %d%s not built, ran OPT %d (build with -DLOUPT_V16_ALL)\n", opt, prec,
                    g_v16_k3p == 1 ? " (k3-paths 1)" : "", ran);
        said = true;
    }
#else
    (void)opt; (void)prec; (void)ran;
#endif
}
extern int g_v16_sb_env;  // LOUPT_V16_SB was set (1) / not set (0): an explicit SB that no instance has is refused
// the 3 Dec 2026 audit (F1-F5): with_cfg ran instances that ignored a requested option (a width diet's full-width
// instance on the diet's weights, prec bits at PE 3 PD 2, --k3-paths 1 without the K3 features on the lean build, the
// lane-per-edge k3 dropped). Each launch's instance is checked against the options; a mismatch is refused (exit 1).
// pe / pd < 0: with_cfg found no instance at all.
static inline void v16_check_inst(int opt, int pe, int pd, int prec) {
    auto die = [&](const char* why) {
        std::fprintf(stderr, "v16: %s (instance OPT %d PE %d PD %d; asked: prec %d, diet %d, --k3-paths %d, SB %d, pair %d, "
                             "shell %d, hv %d)\n", why, opt, pe, pd, prec, g_v16_diet, g_v16_k3p, g_v16_sb, g_v16_pair, g_v16_shell,
                     g_v16_l2h);
        std::exit(1);
    };
    if (pe < 0) die("no kernel instance for this combination of options (width diets: no pair / shell / PD 3 / LOUPT_V16_SB=0 "
                    "below prec 0; prec 1 (hv 65536) has no chunked instance)");
    if (((opt >> 22) & 15) != g_v16_diet) die("the width diet has no instance with these options (pair, shell, PD 3)");
    if (opt & 64) {  // the fold: its K3 features must be the ones asked for
        const int k3 = (opt & 256) ? 2 : ((opt & 128) ? 1 : 0);
        if (k3 != g_v16_k3p)
            die(g_v16_k3p == 1 ? "--k3-paths 1 needs the K3 path 1 instances (OPT 195 / 227): build with -DLOUPT_V16_ALL"
                               : "the instance's K3 features differ from --k3-paths");
    }
#ifndef LOUPT_V16_ALL
    const bool lean_fallback = (opt & 64) == 0;  // the lean build's OPT 0 / 3 (v16_lean_note said so)
#else
    const bool lean_fallback = false;
#endif
    if (pd == 3) {
        if (prec != 0) die("PD 3 (hv 1048576) has no lower-precision instances (hv bits 16-18)");
    } else if (!lean_fallback) {
        static const int kPe[5] = {3, 3, 2, 2, 1}, kPd[5] = {2, 1, 2, 1, 1};
        if (prec < 0 || prec > 4 || pe != kPe[prec] || pd != kPd[prec]) die("this instance has no such precision (hv bits 16-18)");
    }
    if (g_v16_sb && (opt & 2048) && !(opt & 4096)) {
        if (g_v16_sb_env) die("LOUPT_V16_SB=1: no lane-per-edge k3 instance for this shape / precision / option");
        static bool said = false;
        if (!said) {
            std::printf("v16: no lane-per-edge k3 (SB) instance for this shape / precision, ran OPT %d\n", opt);
            said = true;
        }
    }
}

// V16 (loupt_tc_v16.cuh): the candidate student's pass, PE 3 / PD 2, forces in the kernels. ev[0..4] are recorded after
// k0, k1, k2, k2b and k3 (k0b follows). row0 / vec4_0: the full list (layer 0, r < r0); row1: r < rc1; row2: r < rc2.
// g_v16_l2h (Cv 4): bit 0 runs kt_v16_k2h, bit 1 kt_v16_k2bh (two atoms a warp) in place of kt_v16_k2 / kt_v16_k2b;
// bit 8 (with bits 0 and 4) kt_v16_k2h's pipelined part 1, bit 9 (with bit 1) kt_v16_k2bp, bit 10 its 4-edge batches,
// bit 23 (with bits 1 and 9) its half form: each pair's force once, atomics to j.
extern int g_v16_l2h;
extern int g_v16_k3g;  // --k3g 123:8/ppp on the K3 fold at lmax 3 (OPT & 512)
extern int g_v16_k3p;  // --k3-paths 1, K3 8: the fold's kernels with the three-body features (OPT & 128; S 3 C0 1 only);
                       // 2: --k3-paths 3, also tr(A^3) (OPT & 256)
template <int L, int S, int C0, int NWQ, int CV, int NB, int NB0, int NB2 = NB>  // NB2: layer 2's radial count (--nbv)
static size_t tc_v16_go(int N, int ntile, const int* ta, const int* tz, const tc::TcW2v16& w, const int* row1, const float4* vec4_1,
                        const int* row2, const float4* vec4_2, const int* row0, const float4* vec4_0, const int* zat, const float* sw,
                        float* Eml, tc::TcB2v16Bufs b, float* F, cudaStream_t st, cudaEvent_t* ev) {
    constexpr int PD = 2;  // kt_v16_k2 / k2h; kt_v16_k1 / k3 take PE / PD from with_cfg
    constexpr size_t PW = (size_t)tc::TcShape16<L, S + C0, NB>::PER_WARP_H * 2;
    constexpr int NW = (size_t)NWQ * PW <= 158 * 1024 ? NWQ : (2 * PW <= 158 * 1024 ? 2 : 1);
    // shapes with a lane-per-edge k3 (OPT & 4096; kt_v16_k3's static_assert): 16 / 32 unpadded G columns, NB 4 or S 0.
    // S 2 C0 1 and lmax 1 S 3 C0 0 (12 columns) instantiated it and failed to compile wherever their shape was built
    // (3 Dec: one-unit / all-shape builds); they run without SB
    using ShSB = tc::TcShape16<L, S + C0, NB>;
    constexpr bool kSB = ShSB::SN == ShSB::SNP && (ShSB::NTS == 2 || ShSB::NTS == 4) && (NB == 4 || S == 0);
    // g_v16_l2h bit 5: kt_v16_k3's G by cp.async (overlaps its first dense steps); bit 6: kt_v16_k1 / k3 load the raw
    // edge records two passes ahead and s_j one pass ahead; bit 7: two warps a tile (with bits 5 and 6)
    // bit 11 (with bit 6): kt_v16_k3's edge prologue before its dense reverse (OPT 4); bit 12 (with bit 6, one warp a
    // tile): kt_v16_k1's persistent warps (OPT 8)
    const bool tw2 = (g_v16_l2h & 128) != 0 && NW % 2 == 0;
    int opt = (g_v16_l2h >> 5) & 3;
    if ((opt & 2) && (g_v16_l2h & 2048)) opt |= 4;
    if ((opt & 2) && (g_v16_l2h & 4096) && !tw2) opt |= 8;
    // bit 14 (with bit 6): kt_v16_k3 recomputes silu' (no dSilud, OPT 16); bit 15 (with bit 6): G's high halves only
    // between k1 and k3 (k3's A from them, OPT 32; changes the forces at the 1e-4 level)
    if ((opt & 2) && (g_v16_l2h & 16384)) opt |= 16;
    if ((opt & 2) && (g_v16_l2h & 32768)) opt |= 32;
    // bits 16-18: kt_v16_k1 / k3's precision (TW 2 at OPT 3 / 7 only; elsewhere PE 3 PD 2): 65536 PD 1 (the dense
    // products' activations one binary16 rounded to nearest, not a high / low pair), 131072 PE 2 (the edge products
    // without the B operand's low halves, B rounded to nearest), 262144 PE 1 PD 1 (every operand one rounded binary16)
    const int prec = (g_v16_l2h & 262144) ? 4 : ((g_v16_l2h & 131072) ? 2 : 0) | ((g_v16_l2h & 65536) ? 1 : 0);
    // bit 19 (TW 2 with bits 5 and 6; softnorm 0 only): Wp / Wv folded into C1 (OPT 64): kt_v16_k1 forms P / Q and vr
    // from G in one product each, kt_v16_k3 forms dG without A: OPT 67 (with PD 1 when bit 16), 99 (with bit 15)
    if ((opt & 3) == 3 && tw2 && (g_v16_l2h & 524288)) opt |= 64;
    constexpr size_t smem1 = (size_t)NW * PW, smem2 = (size_t)(NW / 2) * tc::v16_tile_h<L, S + C0, NB, 2>() * 2;
    // LOUPT_V16_SMEM_PAD (dev, bytes): unused dynamic shared memory on k1 / k3 (occupancy experiments)
    static const size_t smem_pad = [] { const char* e = std::getenv("LOUPT_V16_SMEM_PAD"); return e ? (size_t)std::atol(e) : (size_t)0; }();
    const size_t smem = (tw2 ? smem2 : smem1) + smem_pad;
    if (ntile <= 0) return smem;
    // the packed dSend / dRecvB rows (TcB2v16Bufs::pk) where layer 2 runs the PL + P3 k2h and the plain k2bp forms (bits
    // 0 4 8 + 1 9, none of 2 3 10 23 27-30); any other layer 2 keeps the old rows. Default since 2 Dec 2026 (A100: u3r
    // 9.47 -> 9.10, ks1 11.17 -> 10.76 ns, water -4-5%, forces identical); LOUPT_V16_PACK=0 the old rows
    static const bool pk_env = [] { const char* e = std::getenv("LOUPT_V16_PACK"); return !e || std::atoi(e) != 0; }();
    constexpr int pk_need = 1 | 16 | 256 | 2 | 512;
    constexpr int pk_bar = 4 | 8 | 1024 | 8388608 | 134217728 | 268435456 | 536870912 | 1073741824;
    // lmax 2 only: lmax 3's packed k1 (OPT 451) runs 2.69 against 2.15 ns on the A100 (106 against 114 registers)
    b.pk = (L == 2 && CV == 4 && pk_env && (g_v16_l2h & pk_need) == pk_need && (g_v16_l2h & pk_bar) == 0) ? 1 : 0;
    b.sw = sw;  // the one-layer k3's head backward (F8 of the 3 Dec audit: it ran with sw_i = 1)
    auto with_cfg = [&](auto fn) {  // fn(OPT, TW, PE, PD)
        using I0 = std::integral_constant<int, 0>; using I1 = std::integral_constant<int, 1>;
        using I2 = std::integral_constant<int, 2>; using I3 = std::integral_constant<int, 3>;
        using I6 = std::integral_constant<int, 6>; using I7 = std::integral_constant<int, 7>;
        using I10 = std::integral_constant<int, 10>; using I14 = std::integral_constant<int, 14>;
        using I18 = std::integral_constant<int, 18>; using I50 = std::integral_constant<int, 50>;
        using I19 = std::integral_constant<int, 19>; using I51 = std::integral_constant<int, 51>;
        using I23 = std::integral_constant<int, 23>; using I55 = std::integral_constant<int, 55>;
        using I35 = std::integral_constant<int, 35>; using I39 = std::integral_constant<int, 39>;
        using I67 = std::integral_constant<int, 67>; using I99 = std::integral_constant<int, 99>;
        if constexpr (NW % 2 == 0) {
            if (tw2) {  // TW 2: OPT 3, 7 (bit 2), 19 (bit 4), 23 (2, 4), 35 (5), 39 (2, 5), 51 (4, 5), 55 (2, 4, 5)
                if (opt & 64) {  // the fold: OPT 67 (PD 2, or PD 1 with prec 1), 99 (rounded G); bits 2 / 4 dropped
                    // the K3 / PD 3 instances: S 3 C0 1 (SrTiO3), S 2 C0 1 / 2 (water; S + C0 <= 4: G's 16 columns)
                    if constexpr ((S == 3 && C0 == 1) || (S == 2 && (C0 == 1 || C0 == 2)) || (S == 2 && C0 == 0 && NB == 8) ||
                                  (S == 4 && C0 == 0 && NB == 4) || (S == 0 && C0 * NB == 16) || (L == 1 && S == 3 && C0 == 0) ||
                                  (S == 0 && C0 == 4 && NB == 8)) {
                        if constexpr (NW == 2) {
                            // hv 1048576 (bit 20; with bit 15): PD 3, the weights' low halves too (a third MMA per weight
                            // product in kt_v16_k1 / k3; their packs uint4)
                            if ((g_v16_l2h & 1048576) && (opt & 32)) {
                                if (g_v16_k3p == 2 && g_v16_k3g) { if constexpr (L == 3) { if (g_v16_k3g == 2) fn(std::integral_constant<int, 2019>{}, I2{}, I3{}, I3{}); else fn(std::integral_constant<int, 995>{}, I2{}, I3{}, I3{}); } }
                                else if (g_v16_k3p == 2 && g_v16_sb) {  // + k3's lane-per-edge backward (NB 4 shapes)
                                    if constexpr (NB == 4 && kSB) {
                                        if (g_v16_ch) fn(std::integral_constant<int, 483 | 2048 | 4096>{}, I2{}, I3{}, I3{});
                                        else fn(std::integral_constant<int, 483 | 4096>{}, I2{}, I3{}, I3{});
                                    } else {  // no SB instance (v16_check_inst: said, or refused when LOUPT_V16_SB is set)
                                        if (g_v16_ch) fn(std::integral_constant<int, 483 | 2048>{}, I2{}, I3{}, I3{});
                                        else fn(std::integral_constant<int, 483>{}, I2{}, I3{}, I3{});
                                    }
                                }
                                else if (g_v16_k3p == 2 && g_v16_ch) fn(std::integral_constant<int, 483 | 2048>{}, I2{}, I3{}, I3{});
                                else if (g_v16_k3p == 2) fn(std::integral_constant<int, 483>{}, I2{}, I3{}, I3{});
#ifdef LOUPT_V16_ALL
                                else if (g_v16_k3p) fn(std::integral_constant<int, 227>{}, I2{}, I3{}, I3{});
#endif
                                else fn(I99{}, I2{}, I3{}, I3{});
                                return;
                            }
                            // hv 1048576 without bit 15: PD 3 with G's low halves kept for k3 (OPT 451 / 195 / 67)
                            if (g_v16_l2h & 1048576) {
                                if (g_v16_k3p == 2 && g_v16_k3g) { if constexpr (L == 3) { if (g_v16_k3g == 2) fn(std::integral_constant<int, 1987>{}, I2{}, I3{}, I3{}); else fn(std::integral_constant<int, 963>{}, I2{}, I3{}, I3{}); } }
                                else if (g_v16_k3p == 2 && g_v16_ch) fn(std::integral_constant<int, 451 | 2048>{}, I2{}, I3{}, I3{});
                                else if (g_v16_k3p == 2) fn(std::integral_constant<int, 451>{}, I2{}, I3{}, I3{});
#ifdef LOUPT_V16_ALL
                                else if (g_v16_k3p) fn(std::integral_constant<int, 195>{}, I2{}, I3{}, I3{});
#endif
                                else fn(I67{}, I2{}, I3{}, I3{});
                                return;
                            }
                        }
                        if constexpr (L == 3) {
                            if (g_v16_k3p == 2 && g_v16_k3g) {  // OPT 963 / 995: + --k3g 123:8/ppp (OPT & 512)
                                using I963 = std::integral_constant<int, 963>; using I995 = std::integral_constant<int, 995>;
                                using I1987 = std::integral_constant<int, 1987>; using I2019 = std::integral_constant<int, 2019>;
                                if (g_v16_k3g == 2) {  // A2: + 233:8/ppq (OPT & 1024)
                                    if (opt & 32) fn(I2019{}, I2{}, I3{}, I2{});
                                    else if (prec == 1) fn(I1987{}, I2{}, I3{}, I1{});
                                    else fn(I1987{}, I2{}, I3{}, I2{});
                                    return;
                                }
                                if (opt & 32) fn(I995{}, I2{}, I3{}, I2{});
                                else if (prec == 1) fn(I963{}, I2{}, I3{}, I1{});
                                else fn(I963{}, I2{}, I3{}, I2{});
                                return;
                            }
                        }
                        if (g_v16_k3p == 2 && g_v16_ch && (opt & 32)) {  // chunked OPT 483 at PD 2 and the lower precisions
                            using I2531 = std::integral_constant<int, 483 | 2048>;
                            using I6627 = std::integral_constant<int, 483 | 2048 | 4096>;  // + k3's lane-per-edge backward
                            // prec 2: k1's edges at PE 2 (k3's are FP32); prec 4 / 3 (PE 1 PD 1 / PE 2 PD 1) keep the
                            // lane-per-edge backward too (3 Dec: without it B200 k3 ran 1.04 -> 1.37 ns at prec 4)
                            // prec 0 / 2 / 3 / 4 at its PE / PD (prec 1 has no chunked instance: v16_check_inst refuses it)
                            auto pr = [&](auto I) {
                                if (prec == 4) fn(I, I2{}, I1{}, I1{});
                                else if (prec == 3) fn(I, I2{}, I2{}, I1{});
                                else if (prec == 2) fn(I, I2{}, I2{}, I2{});
                                else if (prec == 0) fn(I, I2{}, I3{}, I2{});
                            };
                            // S-G width diets first (OPT bits 22-25, see kt_v16_k1; 3 Dec audit F1: any other branch ran the
                            // full-width instance on the diet's weights): SB at prec 0 / 2 / 3 / 4, SB 0 at prec 0; pair,
                            // shell and PD 3 have no diet instances (v16_check_inst refuses them)
                            if constexpr (L == 2 && S == 0 && C0 == 4 && NB == 4) {
                                if (g_v16_diet) {
                                    if (g_v16_pair || g_v16_shell) return;
                                    auto dd = [&](auto D) {
                                        constexpr int Dv = decltype(D)::value;
                                        if (g_v16_sb) pr(std::integral_constant<int, 6627 | (Dv << 22)>{});
                                        else if (prec == 0) fn(std::integral_constant<int, 2531 | (Dv << 22)>{}, I2{}, I3{}, I2{});
                                    };
                                    if (g_v16_diet == 1) dd(std::integral_constant<int, 1>{});
                                    else if (g_v16_diet == 6) dd(std::integral_constant<int, 6>{});
                                    else if (g_v16_diet == 15) dd(std::integral_constant<int, 15>{});
                                    return;
                                }
                            }
                            if constexpr (S == 0 && C0 == 4 && NB == 8) {  // nb 8 (32 G columns): the lane-per-edge k3
                                if (g_v16_sb && prec == 0) {
                                    if constexpr (L >= 2) {  // --rc-ang-lmin 2
                                        if (g_v16_shell && w.ang_lm0 >= 4) { fn(std::integral_constant<int, 483 | 2048 | 4096 | 16384 | 32768>{}, I2{}, I3{}, I2{}); return; }
                                    }
                                    if (g_v16_shell) fn(std::integral_constant<int, 483 | 2048 | 4096 | 16384>{}, I2{}, I3{}, I2{});
                                    else fn(I6627{}, I2{}, I3{}, I2{});
                                    return;
                                }
                                // prec 2 / 3 / 4 keep the lane-per-edge k3 (audit F3: they ran OPT 2531, prec 2 at PE 3)
                                if (g_v16_sb && !g_v16_shell && (prec == 2 || prec == 3 || prec == 4)) { pr(I6627{}); return; }
                            }
                            if (NB == 4 && kSB && g_v16_sb && (prec == 0 || prec == 2 || prec == 3 || prec == 4)) {
                                if constexpr (NB == 4 && kSB) {
                                    using I14819 = std::integral_constant<int, 483 | 2048 | 4096 | 8192>;  // + paired FP16
                                    if (g_v16_pair && prec == 4) fn(I14819{}, I2{}, I1{}, I1{});
                                    else if (g_v16_pair && prec == 0) fn(I14819{}, I2{}, I3{}, I2{});
                                    else if (prec == 4) fn(I6627{}, I2{}, I1{}, I1{});
                                    else if (prec == 3) fn(I6627{}, I2{}, I2{}, I1{});
                                    else if (prec == 2) fn(I6627{}, I2{}, I2{}, I2{});
                                    else if (g_v16_shell) {
                                        if constexpr (S == 0 && C0 == 4) {
                                            if constexpr (L >= 2) {  // --rc-ang-lmin 2
                                                if (w.ang_lm0 >= 4) { fn(std::integral_constant<int, 483 | 2048 | 4096 | 16384 | 32768>{}, I2{}, I3{}, I2{}); return; }
                                            }
                                            fn(std::integral_constant<int, 483 | 2048 | 4096 | 16384>{}, I2{}, I3{}, I2{});
                                        }
                                    }
                                    else fn(I6627{}, I2{}, I3{}, I2{});
                                }
                            }
                            else if (prec == 4) fn(I2531{}, I2{}, I1{}, I1{});
                            else if (prec == 2) fn(I2531{}, I2{}, I2{}, I2{});
                            else if (prec == 3) fn(I2531{}, I2{}, I2{}, I1{});
                            else fn(I2531{}, I2{}, I3{}, I2{});
                            return;
                        }
                        if (g_v16_k3p == 2) {  // OPT 451 / 483: + tr(A^3) (OPT & 256)
                            using I451 = std::integral_constant<int, 451>; using I483 = std::integral_constant<int, 483>;
                            if (opt & 32) fn(I483{}, I2{}, I3{}, I2{});
                            else if (prec == 1) fn(I451{}, I2{}, I3{}, I1{});
                            else fn(I451{}, I2{}, I3{}, I2{});
                            return;
                        }
#ifdef LOUPT_V16_ALL
                        if (g_v16_k3p) {  // OPT 195 / 227: the same with the three-body features (OPT & 128)
                            using I195 = std::integral_constant<int, 195>; using I227 = std::integral_constant<int, 227>;
                            if (opt & 32) fn(I227{}, I2{}, I3{}, I2{});
                            else if (prec == 1) fn(I195{}, I2{}, I3{}, I1{});
                            else fn(I195{}, I2{}, I3{}, I2{});
                            return;
                        }
#endif
                        if constexpr (L == 1) {  // lmax 1 without K3 (the one-layer B200 demonstration): chunked OPT 99
                            if (g_v16_ch && (opt & 32) && !g_v16_k3p) {
                                using I2147 = std::integral_constant<int, 99 | 2048>;
                                using I6243 = std::integral_constant<int, 99 | 2048 | 4096>;  // + k3's lane-per-edge backward
                                using I14435 = std::integral_constant<int, 99 | 2048 | 4096 | 8192>;  // + paired FP16
                                auto pr = [&](auto I) {  // prec 0 / 2 / 3 / 4 (prec 1: refused by v16_check_inst)
                                    if (prec == 4) fn(I, I2{}, I1{}, I1{});
                                    else if (prec == 3) fn(I, I2{}, I2{}, I1{});
                                    else if (prec == 2) fn(I, I2{}, I2{}, I2{});
                                    else if (prec == 0) fn(I, I2{}, I3{}, I2{});
                                };
                                if constexpr (S == 0 && C0 == 4 && NB == 8) {  // nb 8: the lane-per-edge k3 (+ shell)
                                    if (g_v16_sb && prec == 0 && g_v16_shell) { fn(std::integral_constant<int, 99 | 2048 | 4096 | 16384>{}, I2{}, I3{}, I2{}); return; }
                                    if (g_v16_sb && !g_v16_shell) { pr(I6243{}); return; }  // prec 2 / 3 / 4 too (audit F3)
                                }
                                if constexpr (S == 0 && C0 == 4 && NB == 4) {  // width diets first (audit F1)
                                    if (g_v16_diet) {
                                        if (g_v16_pair || g_v16_shell) return;  // no diet instances: v16_check_inst refuses
                                        auto dd = [&](auto D) {
                                            constexpr int Dv = decltype(D)::value;
                                            if (g_v16_sb) pr(std::integral_constant<int, 6243 | (Dv << 22)>{});
                                            else if (prec == 0) fn(std::integral_constant<int, 2147 | (Dv << 22)>{}, I2{}, I3{}, I2{});
                                        };
                                        if (g_v16_diet == 1) dd(std::integral_constant<int, 1>{});
                                        else if (g_v16_diet == 6) dd(std::integral_constant<int, 6>{});
                                        else if (g_v16_diet == 7) dd(std::integral_constant<int, 7>{});
                                        return;
                                    }
                                }
                                if constexpr (NB == 4 && kSB) {
                                    if (g_v16_sb && g_v16_pair && prec == 0) { fn(I14435{}, I2{}, I3{}, I2{}); return; }
                                    if (g_v16_sb && prec == 0 && g_v16_shell) {
                                        if constexpr (S == 0 && C0 == 4)
                                            fn(std::integral_constant<int, 99 | 2048 | 4096 | 16384>{}, I2{}, I3{}, I2{});
                                        return;
                                    }
                                    if constexpr (S == 0 && C0 == 4) {
                                        // sub-1 ns track (3 Dec 2026): the lower precisions (prec 4 a16 = PE 1 PD 1, 3 = PE 2
                                        // PD 1, 2 = PE 2) with the lane-per-edge k3, as at lmax 2 (the width diets: above)
                                        if (g_v16_sb) { pr(I6243{}); return; }
                                    }
                                    if (g_v16_sb && prec == 0) { fn(I6243{}, I2{}, I3{}, I2{}); return; }
                                }
                                fn(I2147{}, I2{}, I3{}, I2{});
                                return;
                            }
                        }
                    }
                    if (opt & 32) fn(I99{}, I2{}, I3{}, I2{});
                    else if (prec == 1) fn(I67{}, I2{}, I3{}, I1{});
                    else fn(I67{}, I2{}, I3{}, I2{});
                    return;
                }
#ifdef LOUPT_V16_ALL
                if (prec != 0 && (opt & ~4) == 3) {
                    auto go = [&](auto oo) {
                        switch (prec) {
                            case 1: fn(oo, I2{}, I3{}, I1{}); break;
                            case 2: fn(oo, I2{}, I2{}, I2{}); break;
                            case 3: fn(oo, I2{}, I2{}, I1{}); break;
                            default: fn(oo, I2{}, I1{}, I1{}); break;
                        }
                    };
                    if (opt & 4) go(I7{});
                    else go(I3{});
                    return;
                }
                if ((opt & 32) && (opt & 16) && (opt & 4)) fn(I55{}, I2{}, I3{}, I2{});
                else if ((opt & 32) && (opt & 16)) fn(I51{}, I2{}, I3{}, I2{});
                else if ((opt & 32) && (opt & 4)) fn(I39{}, I2{}, I3{}, I2{});
                else if (opt & 32) fn(I35{}, I2{}, I3{}, I2{});
                else if ((opt & 16) && (opt & 4)) fn(I23{}, I2{}, I3{}, I2{});
                else if (opt & 16) fn(I19{}, I2{}, I3{}, I2{});
                else if (opt & 4) fn(I7{}, I2{}, I3{}, I2{});
                else fn(I3{}, I2{}, I3{}, I2{});
                return;
#else
                v16_lean_note(opt, prec, 3);
                fn(I3{}, I2{}, I3{}, I2{});
                return;
#endif
            }
        }
#ifdef LOUPT_V16_ALL
        switch (opt & ~1) {  // with bits 2 / 3 / 4 / 5, G by cp.async (bit 0) is dropped: it did not gain on leto (1 Dec)
            case 6: fn(I6{}, I1{}, I3{}, I2{}); return;
            case 10: fn(I10{}, I1{}, I3{}, I2{}); return;
            case 14: fn(I14{}, I1{}, I3{}, I2{}); return;
            case 18: fn(I18{}, I1{}, I3{}, I2{}); return;
            case 50: case 34: fn(I50{}, I1{}, I3{}, I2{}); return;
            default: break;
        }
        switch (opt) {
            case 1: fn(I1{}, I1{}, I3{}, I2{}); break;
            case 2: fn(I2{}, I1{}, I3{}, I2{}); break;
            case 3: fn(I3{}, I1{}, I3{}, I2{}); break;
            default: fn(I0{}, I1{}, I3{}, I2{}); break;
        }
#else
        v16_lean_note(opt, prec, 0);
        fn(I0{}, I1{}, I3{}, I2{});
#endif
    };
    static int nres_k1[64][3] = {};  // OPT 8: resident blocks of kt_v16_k1 (all SMs), by OPT and TW
    bool picked = false;
    with_cfg([&](auto o, auto t, auto pe, auto pd) {
        constexpr int O = decltype(o)::value, TW = decltype(t)::value, PEk = decltype(pe)::value, PDk = decltype(pd)::value;
        v16_check_inst(O, PEk, PDk, prec);
        picked = true;
        static bool attr = false;
        if (!attr) {
            const int sm = (int)((TW == 2 ? smem2 : smem1) + smem_pad);  // LOUPT_V16_SMEM_PAD included
            CK(cudaFuncSetAttribute(tc::kt_v16_k1<L, S, C0, NW, PEk, PDk, CV, NB, O, TW>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm));
            if constexpr (CV == 4)
                CK(cudaFuncSetAttribute(tc::kt_v16_k1<L, S, C0, NW, PEk, PDk, CV, NB, O, TW, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm));
            CK(cudaFuncSetAttribute(tc::kt_v16_k3<L, S, C0, NW, PEk, PDk, CV, NB, O, TW>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm));
            if constexpr ((O & 2048) != 0) {
                CK(cudaFuncSetAttribute(tc::kt_v16_k1<L, S, C0, NW, PEk, PDk, CV, NB, O, TW, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm));
                CK(cudaFuncSetAttribute(tc::kt_v16_k3<L, S, C0, NW, PEk, PDk, CV, NB, O, TW, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm));
            }
            if constexpr ((O & 8) != 0) {
                int dev = 0, sms = 0, nb = 0;
                CK(cudaGetDevice(&dev));
                CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
                CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, tc::kt_v16_k1<L, S, C0, NW, PEk, PDk, CV, NB, O, TW>, NW * 32, sm));
                nres_k1[O][TW] = nb * sms;
                std::printf("v16 k1 persistent: %d blocks an SM x %d SMs\n", nb, sms);
            }
            attr = true;
        }
    });
    if (!picked) v16_check_inst(opt, -1, -1, prec);
    const bool l0u = (g_v16_l2h & 8192) != 0;  // bit 13: kt_v16_k0 / k0b's records (and k0b's dDs) in batches of 4
    // bit 24 (with bit 13, when the host made one: g_v16_il0): k0 / k0b read the index list (4 B an edge)
    const bool l0i = l0u && (g_v16_l2h & 16777216) && g_v16_il0.il;
    // bit 25: k1 / k3 read list 1 as an index list (a kernel argument; empty: the float4 list); bit 26: k2 / k2b list 2
    const tc::V16Il l1i = (g_v16_l2h & 33554432) ? g_v16_il1 : tc::V16Il{nullptr, nullptr, nullptr};
    const tc::V16Il l2i = (g_v16_l2h & 67108864) ? g_v16_il2 : tc::V16Il{nullptr, nullptr, nullptr};
    if constexpr (C0 > 0) {
        if (l0i) tc::kt_v16_k0<C0, NB0, 4, true><<<(N + 31) / 32, 256, 0, st>>>(N, w, row0, vec4_0, zat, b.dS0, b.dDs, g_v16_il0);
        else if (l0u) tc::kt_v16_k0<C0, NB0, 4><<<(N + 31) / 32, 256, 0, st>>>(N, w, row0, vec4_0, zat, b.dS0, b.dDs, g_v16_il0);
        else tc::kt_v16_k0<C0, NB0><<<(N + 31) / 32, 256, 0, st>>>(N, w, row0, vec4_0, zat, b.dS0, b.dDs, g_v16_il0);
    }
    if constexpr (S == 0 && C0 == 4 && (NB == 4 || NB == 8)) {  // A4 shell: its l = 0 sums before k1
        if (g_v16_shell && g_v16_shell_es)
            v16_shell_sweep<NB>(true, N, w, b.dS0, b.dG0, nullptr, nullptr, nullptr, st);
    }
    if (ev) CK(cudaEventRecord(ev[0], st));
    with_cfg([&](auto o, auto t, auto pe, auto pd) {
        constexpr int O = decltype(o)::value, TW = decltype(t)::value, TPB = NW / TW, PEk = decltype(pe)::value, PDk = decltype(pd)::value;
        int g1 = (ntile + TPB - 1) / TPB;
        if constexpr ((O & 8) != 0) g1 = std::max(1, std::min(g1, nres_k1[O][TW]));
        if constexpr ((O & 8192) == 0) {  // the paired list's dead records need the OPT 8192 kernels
            if (g_v16_pair) { std::fprintf(stderr, "LOUPT_V16_PAIR: this shape / precision has no edge-paired k3 (OPT %d)\n", O); std::abort(); }
        }
        if constexpr ((O & 16384) == 0) {
            if (g_v16_shell) {
                std::fprintf(stderr, "LOUPT_V16_SHELL: no shell instance for this shape / variant (OPT %d; needs S 0 c0 4 nb 4 / 8, "
                                     "LOUPT_V16_CH / ONE / SB, prec 0, lmax 2 with --k3-paths 3 or lmax 1 without K3)\n", O);
                std::exit(1);
            }
        }
        bool done = false;
        if constexpr ((O & 2048) != 0) {
            if (g_v16_one) {
                tc::kt_v16_k1<L, S, C0, NW, PEk, PDk, CV, NB, O, TW, false, true><<<g1, NW * 32, smem, st>>>(ntile, ta, tz, w, row1, vec4_1, Eml, b, l1i);
                done = true;
            }
        }
        if (done) return;
        if constexpr (CV == 4) {  // the packed dSend rows: their own instance (PK), the old layout's keeps its code
            if (b.pk) {
                tc::kt_v16_k1<L, S, C0, NW, PEk, PDk, CV, NB, O, TW, true><<<g1, NW * 32, smem, st>>>(ntile, ta, tz, w, row1, vec4_1, Eml, b, l1i);
                done = true;
            }
        }
        if (!done) tc::kt_v16_k1<L, S, C0, NW, PEk, PDk, CV, NB, O, TW><<<g1, NW * 32, smem, st>>>(ntile, ta, tz, w, row1, vec4_1, Eml, b, l1i);
    });
    if (ev) CK(cudaEventRecord(ev[1], st));
    const int mb = (g_v16_l2h & 8) ? 6 : (g_v16_l2h & 4) ? 5 : 1;  // bits 2 / 3: __launch_bounds__(128, 5 / 6)
    if (g_v16_one) {
        // one layer: no k2 / k2b
    } else if constexpr (CV == 4) {
        const int g2 = (ntile + 3) / 4;
        if (g_v16_l2h & 134217728) {  // bit 27: kt_v16_k2t, the radial filters on tensor cores (PL + P3 path)
            tc::kt_v16_k2t<PD, NB2><<<g2, 128, 0, st>>>(ntile, ta, tz, w, row2, vec4_2, sw, Eml, b, l2i);
        } else if (g_v16_l2h & 1) {
            if (mb == 6) tc::kt_v16_k2h<PD, CV, NB2, 6><<<g2, 128, 0, st>>>(ntile, ta, tz, w, row2, vec4_2, sw, Eml, b, l2i);
            else if (mb == 5) tc::kt_v16_k2h<PD, CV, NB2, 5><<<g2, 128, 0, st>>>(ntile, ta, tz, w, row2, vec4_2, sw, Eml, b, l2i);
            else if ((g_v16_l2h & 16) && (g_v16_l2h & 256))  // bit 8: next-pass records and batched gathers (PL)
            {
                // bits 21 / 22: launch bounds 4 / 5 (137 registers allow 3 blocks of 128 threads an SM); both: bound 4
                // here and k2bp's bound 4 (A100 2 Dec: k2h bound 4 -15%, k2bp bound 4 -9%, k2h bound 5 +35%)
                if (b.pk) {  // the packed rows (LOUPT_V16_PACK), bounds as below
                    if (g_v16_l2h & 2097152)
                        tc::kt_v16_k2h<PD, CV, NB2, 4, 1, 1, 0, true><<<g2, 128, 0, st>>>(ntile, ta, tz, w, row2, vec4_2, sw, Eml, b, l2i);
                    else if (g_v16_l2h & 4194304)
                        tc::kt_v16_k2h<PD, CV, NB2, 5, 1, 1, 0, true><<<g2, 128, 0, st>>>(ntile, ta, tz, w, row2, vec4_2, sw, Eml, b, l2i);
                    else
                        tc::kt_v16_k2h<PD, CV, NB2, 1, 1, 1, 0, true><<<g2, 128, 0, st>>>(ntile, ta, tz, w, row2, vec4_2, sw, Eml, b, l2i);
                }
                else if (g_v16_l2h & 2097152)
                    tc::kt_v16_k2h<PD, CV, NB2, 4, 1, 1><<<g2, 128, 0, st>>>(ntile, ta, tz, w, row2, vec4_2, sw, Eml, b, l2i);
                else if (g_v16_l2h & 4194304)
                    tc::kt_v16_k2h<PD, CV, NB2, 5, 1, 1><<<g2, 128, 0, st>>>(ntile, ta, tz, w, row2, vec4_2, sw, Eml, b, l2i);
                else if (g_v16_l2h & 536870912)  // bit 29: gather probe (timing only, wrong forces)
                    tc::kt_v16_k2h<PD, CV, NB2, 1, 1, 1, 1><<<g2, 128, 0, st>>>(ntile, ta, tz, w, row2, vec4_2, sw, Eml, b, l2i);
                else
                    tc::kt_v16_k2h<PD, CV, NB2, 1, 1, 1><<<g2, 128, 0, st>>>(ntile, ta, tz, w, row2, vec4_2, sw, Eml, b, l2i);
            }
            else if (g_v16_l2h & 16) tc::kt_v16_k2h<PD, CV, NB2, 1, 1><<<g2, 128, 0, st>>>(ntile, ta, tz, w, row2, vec4_2, sw, Eml, b, l2i);
            else tc::kt_v16_k2h<PD, CV, NB2, 1, 0><<<g2, 128, 0, st>>>(ntile, ta, tz, w, row2, vec4_2, sw, Eml, b, l2i);
        } else {
            tc::kt_v16_k2<PD, CV, NB2><<<g2, 128, 0, st>>>(ntile, ta, tz, w, row2, vec4_2, sw, Eml, b);
        }
    } else {
        tc::kt_v16_k2<PD, CV, NB2><<<(ntile + 3) / 4, 128, 0, st>>>(ntile, ta, tz, w, row2, vec4_2, sw, Eml, b);
    }
    if (ev) CK(cudaEventRecord(ev[2], st));
    if (g_v16_one) {
    } else if constexpr (CV == 4) {
        if (g_v16_l2h & 268435456) {  // bit 28: kt_v16_k2bt, k2bp's full form with the radial filters on tensor cores
            tc::kt_v16_k2bt<NB2, 1, 8><<<(N + 31) / 32, 128, 0, st>>>(N, w, row2, vec4_2, b, F, l2i);
        } else if ((g_v16_l2h & 2) && (g_v16_l2h & 512)) {  // bit 9: kt_v16_k2bp, 4 rounds a warp; bit 10: 4 edges a batch
            const int gp = (N + 31) / 32;
            if (b.pk) {  // the packed rows (LOUPT_V16_PACK): the production form (EB 2), bounds as below
                if (g_v16_l2h & 4194304) tc::kt_v16_k2bp<NB2, 4, 4, 2, false, 0, true><<<gp, 128, 0, st>>>(N, w, row2, vec4_2, b, F, l2i);
                else if (g_v16_l2h & 2097152) tc::kt_v16_k2bp<NB2, 3, 4, 2, false, 0, true><<<gp, 128, 0, st>>>(N, w, row2, vec4_2, b, F, l2i);
                else tc::kt_v16_k2bp<NB2, 1, 4, 2, false, 0, true><<<gp, 128, 0, st>>>(N, w, row2, vec4_2, b, F, l2i);
            }
            else if (g_v16_l2h & 8388608) {  // bit 23: each pair's force once (HALF), 2 edges a batch (bit 10: 4)
                if (g_v16_l2h & 1024) tc::kt_v16_k2bp<NB2, 1, 4, 4, true><<<gp, 128, 0, st>>>(N, w, row2, vec4_2, b, F, l2i);
                else tc::kt_v16_k2bp<NB2, 1, 4, 2, true><<<gp, 128, 0, st>>>(N, w, row2, vec4_2, b, F, l2i);
            }
            else if ((g_v16_l2h & 1024) && (g_v16_l2h & 4194304)) tc::kt_v16_k2bp<NB2, 4, 4, 4><<<gp, 128, 0, st>>>(N, w, row2, vec4_2, b, F, l2i);
            else if ((g_v16_l2h & 1024) && (g_v16_l2h & 2097152)) tc::kt_v16_k2bp<NB2, 3, 4, 4><<<gp, 128, 0, st>>>(N, w, row2, vec4_2, b, F, l2i);
            else if (g_v16_l2h & 1024) tc::kt_v16_k2bp<NB2, 1, 4, 4><<<gp, 128, 0, st>>>(N, w, row2, vec4_2, b, F, l2i);
            else if (g_v16_l2h & 536870912)  // bit 29: gather probe, no j rows (timing only, wrong forces)
                tc::kt_v16_k2bp<NB2, 1, 4, 2, false, 3><<<gp, 128, 0, st>>>(N, w, row2, vec4_2, b, F, l2i);
            else if (g_v16_l2h & 1073741824)  // bit 30: gather probe, j's send rows only (no receive rows)
                tc::kt_v16_k2bp<NB2, 1, 4, 2, false, 1><<<gp, 128, 0, st>>>(N, w, row2, vec4_2, b, F, l2i);
            else if (g_v16_l2h & 4194304)  // bit 22 without bit 10: the production form (EB 2) at launch bound 4
                tc::kt_v16_k2bp<NB2, 4, 4, 2><<<gp, 128, 0, st>>>(N, w, row2, vec4_2, b, F, l2i);
            else if (g_v16_l2h & 2097152)  // bit 21 without bit 10: the production form (EB 2) at launch bound 3
                tc::kt_v16_k2bp<NB2, 3, 4, 2><<<gp, 128, 0, st>>>(N, w, row2, vec4_2, b, F, l2i);
            else tc::kt_v16_k2bp<NB2, 1, 4, 2><<<gp, 128, 0, st>>>(N, w, row2, vec4_2, b, F, l2i);
        } else if (g_v16_l2h & 2) {
            const int gb = (N + 7) / 8;
            if (mb == 6) tc::kt_v16_k2bh<NB2, 6><<<gb, 128, 0, st>>>(N, w, row2, vec4_2, b, F);
            else if (mb == 5) tc::kt_v16_k2bh<NB2, 5><<<gb, 128, 0, st>>>(N, w, row2, vec4_2, b, F);
            else tc::kt_v16_k2bh<NB2, 1><<<gb, 128, 0, st>>>(N, w, row2, vec4_2, b, F);
        } else {
            tc::kt_v16_k2b<1, CV, NB2><<<(N + 3) / 4, 128, 0, st>>>(N, w, row2, vec4_2, b, nullptr, F);
        }
    } else {
        tc::kt_v16_k2b<1, CV, NB2><<<(N + 3) / 4, 128, 0, st>>>(N, w, row2, vec4_2, b, nullptr, F);
    }
    if (ev) CK(cudaEventRecord(ev[3], st));
    with_cfg([&](auto o, auto t, auto pe, auto pd) {
        constexpr int O = decltype(o)::value, TW = decltype(t)::value, TPB = NW / TW, PEk = decltype(pe)::value, PDk = decltype(pd)::value;
        if constexpr ((O & 2048) != 0) {
            if (g_v16_one) {
                tc::kt_v16_k3<L, S, C0, NW, PEk, PDk, CV, NB, O, TW, true><<<(ntile + TPB - 1) / TPB, NW * 32, smem, st>>>(ntile, ta, tz, w, row1, vec4_1, F, b, l1i);
                return;
            }
        } else {
            // 3 Dec: the one-layer pass exists only in the chunked instances (OPT & 2048); any other ran the two-layer
            // pass on the model's unloaded layer 2 (512-783 meV/A off on km0 without hv bit 15)
            if (g_v16_one) {
                std::fprintf(stderr, "v16: LOUPT_V16_ONE needs a chunked instance (LOUPT_V16_CH=1 with hv bit 15); OPT %d is not\n", O);
                std::exit(1);
            }
        }
        tc::kt_v16_k3<L, S, C0, NW, PEk, PDk, CV, NB, O, TW><<<(ntile + TPB - 1) / TPB, NW * 32, smem, st>>>(ntile, ta, tz, w, row1, vec4_1, F, b, l1i);
    });
    if (ev) CK(cudaEventRecord(ev[4], st));
    if constexpr (S == 0 && C0 == 4 && (NB == 4 || NB == 8)) {  // A4 shell: forces and dE/ds_j after k3's atomics, before k0b
        if (g_v16_shell && g_v16_shell_es) {
            v16_shell_sweep<NB>(false, N, w, b.dS0, nullptr, b.dDG0, b.dDs, F, st);
        }
    }
    if constexpr (C0 > 0) {
        if (g_v16_fuse0) {}  // E4: in the bench's tail sweep (kt_v16_k0b_tail)
        else if (l0i) tc::kt_v16_k0b<C0, NB0, 4, true><<<(N + 31) / 32, 256, 0, st>>>(N, w, row0, vec4_0, zat, b.dDs, F, g_v16_il0);
        else if (l0u) tc::kt_v16_k0b<C0, NB0, 4><<<(N + 31) / 32, 256, 0, st>>>(N, w, row0, vec4_0, zat, b.dDs, F, g_v16_il0);
        else tc::kt_v16_k0b<C0, NB0><<<(N + 31) / 32, 256, 0, st>>>(N, w, row0, vec4_0, zat, b.dDs, F, g_v16_il0);
    }
    return smem;
}
using TcV16Fn = size_t (*)(int, int, const int*, const int*, const tc::TcW2v16&, const int*, const float4*, const int*, const float4*,
                           const int*, const float4*, const int*, const float*, float*, tc::TcB2v16Bufs, float*, cudaStream_t, cudaEvent_t*);
// -DLOUPT_V16_SHAPE=L,S,C0,CV,NB,NB0,NB2 (3 Dec 2026): build that one layout shape only (build.sh SHAPE=...; a job that
// times one model needs one shape, and the other ~26 are most of the bench build's time). Other shapes then pick nullptr.
// (nvcc splits a -D value at commas, so build.sh passes the seven numbers as LOUPT_V16_SHAPE_0 .. _6)
#ifdef LOUPT_V16_SHAPE_0
#define LOUPT_V16_SHAPE
#endif
#ifdef LOUPT_V16_SHAPE
constexpr int kV16Only[7] = {LOUPT_V16_SHAPE_0, LOUPT_V16_SHAPE_1, LOUPT_V16_SHAPE_2, LOUPT_V16_SHAPE_3,
                             LOUPT_V16_SHAPE_4, LOUPT_V16_SHAPE_5, LOUPT_V16_SHAPE_6};
#define LOUPT_V16_KEEP(a, b, c, d, e, f, g) \
    (kV16Only[0] == (a) && kV16Only[1] == (b) && kV16Only[2] == (c) && kV16Only[3] == (d) && kV16Only[4] == (e) && \
     kV16Only[5] == (f) && kV16Only[6] == (g))
#else
#define LOUPT_V16_KEEP(a, b, c, d, e, f, g) true
#endif
template <int P>
static TcV16Fn tc_v16_pick_impl(int L, int S, int C0, int CV, int NB, int NB0, int nw, int NB2) {
    constexpr int base_ = __COUNTER__;  // each LOUPT_V16G expansion takes the next value: shape k goes to part k % kV16Parts
#define LOUPT_V16G(LV, SV, C0V, CVV, NBV, NB0V, NB2V)                                                       \
    if constexpr ((__COUNTER__ - base_ - 1) % kV16Parts == P && LOUPT_V16_KEEP(LV, SV, C0V, CVV, NBV, NB0V, NB2V)) { \
        if (L == LV && S == SV && C0 == C0V && CV == CVV && NB == NBV && NB0 == NB0V && NB2 == NB2V) {      \
            LOUPT_V16_NW4(return tc_v16_go<LV, SV, C0V, 4, CVV, NBV, NB0V, NB2V>;)                          \
            if (nw == 2) return tc_v16_go<LV, SV, C0V, 2, CVV, NBV, NB0V, NB2V>;                             \
        }                                                                                                    \
    }
#define LOUPT_V16N(SV, C0V, CVV, NBV, NB0V, NB2V) LOUPT_V16G(2, SV, C0V, CVV, NBV, NB0V, NB2V)
#define LOUPT_V16(SV, C0V, CVV, NBV, NB0V) LOUPT_V16N(SV, C0V, CVV, NBV, NB0V, NBV)
    LOUPT_V16(3, 0, 4, 4, 1) LOUPT_V16(3, 1, 4, 4, 3) LOUPT_V16(3, 2, 4, 4, 3) LOUPT_V16(0, 4, 4, 4, 3)  // S 0 C0 4: --l0-cs
    LOUPT_V16(2, 1, 4, 4, 3) LOUPT_V16(2, 2, 4, 4, 3)  // two species (water) with layer 0 c0 1 / 2
    LOUPT_V16(2, 2, 8, 4, 3)  // water c0 2 with layer 2 at Cv 8 (kt_v16_k2 / k2b)
    LOUPT_V16(2, 0, 4, 8, 1)  // water without layer 0 at nb 8 (2 x 8 = 16 G columns)
    LOUPT_V16N(2, 0, 4, 8, 1, 4)  // the same with layer 2 at nb 4 (--nbv 4)
    LOUPT_V16N(2, 0, 4, 8, 1, 2)  // ... and at nb 2 (--nbv 2)
    LOUPT_V16N(3, 1, 4, 4, 3, 2)  // SrTiO3 c0 1 with layer 2 at nb 2 (--nbv 2: 7.54 against 7.48 at nb 4)
    // lmax 3 (SrTiO3 K3P3 + --lmax 3: 6.39 against 7.14 at 1,500 epochs): the l 3 rows' power spectrum, same G columns
    LOUPT_V16G(3, 3, 1, 4, 4, 3, 4)
    // water nb 8 / nbv 4 without layer 0 (round p: + Cv 8 25.03, + lmax 3 25.36 against 26.10), and both
    LOUPT_V16G(3, 2, 0, 4, 8, 1, 4) LOUPT_V16G(2, 2, 0, 8, 8, 1, 4) LOUPT_V16G(3, 2, 0, 8, 8, 1, 4)
    // molten LiCl-NaCl-KCl without layer 0: 4 species x nb 4 = 16 G columns
    LOUPT_V16G(2, 4, 0, 4, 4, 1, 4)
    // ... with layer 0 through --l0-cs: c0 2 x nb 8 (layer 2 at nb 4), c0 4 x nb 4 (the latter also had a non-fold instance)
    LOUPT_V16G(2, 0, 2, 4, 8, 3, 4)
    LOUPT_V16G(3, 0, 2, 4, 8, 3, 4) LOUPT_V16G(2, 0, 2, 4, 8, 3, 8)  // the salt's layout at lmax 3 / at nbv 8
    // NbMoTaW at lmax 3 (round ho: Cv 8 60.1, nbv 8 60.9, both 58.9 against 61.4): layer 2 at Cv 8 / nbv 8 / both
    LOUPT_V16G(3, 0, 2, 8, 8, 3, 4) LOUPT_V16G(3, 0, 2, 4, 8, 3, 8) LOUPT_V16G(3, 0, 2, 8, 8, 3, 8)
    // SrTiO3 c0 1 with layer 2 at Cv 8 (round ig4: u3r + Cv 8 7.30 against 7.86), lmax 2 and lmax 3
    LOUPT_V16(3, 1, 8, 4, 3) LOUPT_V16G(3, 3, 1, 8, 4, 3, 4)
    // SrTiO3 c0 1 at lmax 1 without K3 (the one-layer B200 demonstration's cheaper shape: 4 lm rows, Din 24)
    LOUPT_V16G(1, 3, 1, 4, 4, 3, 4)
    // the same without layer 0 (no k0 / k0b; G's 3 columns): the demonstration's cheapest shape
    LOUPT_V16G(1, 3, 0, 4, 4, 1, 4)
    // lmax 1 with layer 0 through --l0-cs (c0 4 x nb 4; round kx: + tail 41.5, + rc 3.6 35.8 meV/A)
    LOUPT_V16G(1, 0, 4, 4, 4, 3, 4)
    // c0 4 x nb 8 (32 G columns; the A4 shell students of round ky, --nb 8), lmax 2 and 1, layer 2 at nb 4 (one layer)
    LOUPT_V16G(2, 0, 4, 4, 8, 3, 4) LOUPT_V16G(1, 0, 4, 4, 8, 3, 4)
#undef LOUPT_V16G
#undef LOUPT_V16
#undef LOUPT_V16N
    return nullptr;
}

#ifdef LOUPT_V16_PART
#define LOUPT_V16_CAT2(a, b) a##b
#define LOUPT_V16_CAT(a, b) LOUPT_V16_CAT2(a, b)
TcV16Fn LOUPT_V16_CAT(tc_v16_pick_p, LOUPT_V16_PART)(int L, int S, int C0, int CV, int NB, int NB0, int nw, int NB2) {
    return tc_v16_pick_impl<LOUPT_V16_PART>(L, S, C0, CV, NB, NB0, nw, NB2);
}
#endif
