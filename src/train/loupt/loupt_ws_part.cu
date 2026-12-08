// Split-compilation kernel launchers for LOUPT_WS (7 parallel units for build.sh ws,
// or included inline when LOUPT_WS_PART is undefined).
#ifdef LOUPT_WS_PART
#include "loupt_ws.cuh"
#endif

namespace loupt {
namespace ws {

[[maybe_unused]] static inline void ws_set_carve(const WsLaunchCtx& x, const void* fn) {
    if (x.carve_smem) {
        cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaGetLastError();
    }
}

#if !defined(LOUPT_WS_PART) || LOUPT_WS_PART == 0
#include "loupt_ws_l1v.cuh"

void ws_launch_k0(const WsLaunchCtx& x) {
    if (x.C0 <= 0) return;
    float* eg_zero_k0 = (x.fuse_eg && !x.two_l && !x.b2p && !x.b2r) ? x.Eg : nullptr;
    if (x.sb.on) {
        auto dis_l0a = [&](auto s_c, auto r2_c, auto c0_c) {
            constexpr int S_V = decltype(s_c)::value;
            constexpr bool L2_V = decltype(r2_c)::value;
            constexpr int C0_V = decltype(c0_c)::value;
            if (x.dg_mode == 0) {
                k_ws_l0a_fwd<S_V, L2_V, 0, 128, C0_V><<<x.b32, 256, 0, x.st>>>(
                    x.Np, x.blkz, x.perm, x.row0, x.il0, x.W.pos_s, x.W.sh,
                    x.sb.phi_tab_f, x.sb.phis_tab_f, x.W.k0_r02, x.sb.r0s2, x.W.k0_s0, x.W.k0_A,
                    x.sb.W01, x.sb.b01, x.sb.W02, eg_zero_k0, x.s0, x.sb.dsilu_f, x.sb.dsilu_16);
            } else {
                k_ws_l0a_fwd<S_V, L2_V, 1, 64, C0_V><<<x.b32, 256, 0, x.st>>>(
                    x.Np, x.blkz, x.perm, x.row0, x.il0, x.W.pos_s, x.W.sh,
                    x.sb.phi_tab_64, x.sb.phis_tab_64, x.W.k0_r02, x.sb.r0s2, x.W.k0_s0, x.W.k0_A16,
                    x.sb.W01, x.sb.b01, x.sb.W02, eg_zero_k0, x.s0, x.sb.dsilu_f, x.sb.dsilu_16);
            }
        };
        auto dis_l0a_c = [&](auto s_c, auto r2_c) {
            if (x.sb.c0nl == 1) dis_l0a(s_c, r2_c, std::integral_constant<int,1>{});
            else                dis_l0a(s_c, r2_c, std::integral_constant<int,2>{});
        };
        if (x.S == 3 && x.sb.l0r2)       dis_l0a_c(std::integral_constant<int,3>{}, std::true_type{});
        else if (x.S == 3 && !x.sb.l0r2) dis_l0a_c(std::integral_constant<int,3>{}, std::false_type{});
        else if (x.S == 2 && x.sb.l0r2)  dis_l0a_c(std::integral_constant<int,2>{}, std::true_type{});
        else                             dis_l0a_c(std::integral_constant<int,2>{}, std::false_type{});

        auto dis_sb = [&](auto sp_c, auto br2_c, auto cv_c, auto csr_c) {
            constexpr int K = decltype(cv_c)::value;
            k_ws_l0sb_fwd<decltype(sp_c)::value, decltype(br2_c)::value, K, K, decltype(csr_c)::value><<<x.b128, 128, 0, x.st>>>(
                x.Np, x.blkz, x.perm, x.wo1, x.v1, x.row0, x.il0, x.sb.r0b, x.sb.ir0b, x.s0, x.sb.Wsb, x.W, x.sp0);
        };
        auto dis_sb_csr = [&](auto sp_c, auto br2_c, auto cv_c) {
            if (x.sb.same_rc1) dis_sb(sp_c, br2_c, cv_c, std::false_type{});
            else               dis_sb(sp_c, br2_c, cv_c, std::true_type{});
        };
        auto dis_sb_cv = [&](auto sp_c, auto br2_c) {
            if (x.sb.cv0 == 1) dis_sb_csr(sp_c, br2_c, std::integral_constant<int,1>{});
            else               dis_sb_csr(sp_c, br2_c, std::integral_constant<int,2>{});
        };
        if (x.Sp == 3 && x.W.basis_r2)       dis_sb_cv(std::integral_constant<int,3>{}, std::true_type{});
        else if (x.Sp == 3 && !x.W.basis_r2) dis_sb_cv(std::integral_constant<int,3>{}, std::false_type{});
        else if (x.Sp == 2 && x.W.basis_r2)  dis_sb_cv(std::integral_constant<int,2>{}, std::true_type{});
        else                                 dis_sb_cv(std::integral_constant<int,2>{}, std::false_type{});
        return;
    }
    const bool has_k0p = x.l0dir || x.l0vec;
    auto dis_k0 = [&](auto c0_c, auto s_c, auto dir_c, auto ni_c) {
        constexpr int C0_V = decltype(c0_c)::value, S_V = decltype(s_c)::value, NI_V = decltype(ni_c)::value;
        constexpr bool DIR_V = decltype(dir_c)::value;
        auto go_k0 = [&](auto qd_c) {
            constexpr bool HQ = decltype(qd_c)::value;
            if (x.dg_mode >= 1) {
                k_ws_k0_lpa8_f16<C0_V, S_V, DIR_V, 64, HQ><<<x.b32, 256, 0, x.st>>>(
                    x.Np, x.blkz, x.perm, x.row0, x.il0, x.W.pos_s, x.W.sh, x.W.k0tab16, x.W.k0ptab16, x.W.k0_r02,
                    x.W.k0_s0, x.W.k0_A16, x.W.W0b, eg_zero_k0, x.s0, x.sp0, x.W.k0qtab16, x.W.sq0_16, x.W.sto_cap, x.W.sto_cap_w);
            } else {
                k_ws_k0_lpa8<C0_V, S_V, DIR_V, NI_V, HQ><<<x.b32, 256, 0, x.st>>>(
                    x.Np, x.blkz, x.perm, x.row0, x.il0, x.W.pos_s, x.W.sh, x.W.k0tab, x.W.k0ptab, x.W.k0_r02,
                    x.W.k0_s0, x.W.k0_A, x.W.W0b, eg_zero_k0, x.s0, x.sp0, x.W.k0qtab, x.W.sq0_f, x.W.sto_cap, x.W.sto_cap_w);
            }
        };
        if constexpr (C0_V == 1) {
            if (x.l0quad) go_k0(std::true_type{});
            else          go_k0(std::false_type{});
        } else {
            go_k0(std::false_type{});
        }
    };
    if (x.C0 == 1 && x.S == 3 && !has_k0p)      dis_k0(std::integral_constant<int,1>{}, std::integral_constant<int,3>{}, std::false_type{}, std::integral_constant<int,128>{});
    else if (x.C0 == 1 && x.S == 3 && has_k0p)  dis_k0(std::integral_constant<int,1>{}, std::integral_constant<int,3>{}, std::true_type{},  std::integral_constant<int,128>{});
    else if (x.C0 == 1 && x.S == 2 && !has_k0p) dis_k0(std::integral_constant<int,1>{}, std::integral_constant<int,2>{}, std::false_type{}, std::integral_constant<int,128>{});
    else if (x.C0 == 1 && x.S == 2 && has_k0p)  dis_k0(std::integral_constant<int,1>{}, std::integral_constant<int,2>{}, std::true_type{},  std::integral_constant<int,128>{});
    else if (x.C0 == 4 && x.S == 3 && !has_k0p) dis_k0(std::integral_constant<int,4>{}, std::integral_constant<int,3>{}, std::false_type{}, std::integral_constant<int,128>{});
    else if (x.C0 == 4 && x.S == 3 && has_k0p)  dis_k0(std::integral_constant<int,4>{}, std::integral_constant<int,3>{}, std::true_type{},  std::integral_constant<int,96>{});
    else if (x.C0 == 4 && x.S == 2 && !has_k0p) dis_k0(std::integral_constant<int,4>{}, std::integral_constant<int,2>{}, std::false_type{}, std::integral_constant<int,128>{});
    else if (x.C0 == 4 && x.S == 2 && has_k0p)  dis_k0(std::integral_constant<int,4>{}, std::integral_constant<int,2>{}, std::true_type{},  std::integral_constant<int,128>{});
}

void ws_launch_l1v_fwd(const WsLaunchCtx& x) {
    if (!x.l0vec || ws_fuse_l1v_fwd(x)) return;
    const int nsl_v = (x.L == 2) ? 12 : 4;
    const int nv = (int)x.W.l0vec_n;
    auto go_f = [&](auto l_c, auto sp_c, auto r2_c) {
        constexpr int L_V = decltype(l_c)::value, SP_V = decltype(sp_c)::value;
        constexpr bool R2_V = decltype(r2_c)::value;
        for (int v = 0; v < nv; ++v) {
            k_ws_l1v_fwd<L_V, SP_V, R2_V><<<x.b128, 128, 0, x.st>>>(
                x.Np, x.perm, x.wo1, x.v1, x.sp0 + (size_t)v * x.Np, x.W, x.W.Gvx + (size_t)v * nsl_v * x.Np);
        }
        if (x.W.l0s2_n) {
            k_ws_l1s2_fwd<L_V, SP_V, R2_V><<<x.b128, 128, 0, x.st>>>(
                x.Np, x.perm, x.wo1, x.v1, x.s0 + (size_t)x.Np, x.W, x.W.Gvx + (size_t)nv * nsl_v * x.Np);
        }
    };
    auto go_sp = [&](auto l_c, auto r2_c) {
        if (x.Sp == 3) go_f(l_c, std::integral_constant<int,3>{}, r2_c);
        else           go_f(l_c, std::integral_constant<int,2>{}, r2_c);
    };
    auto go_l = [&](auto r2_c) {
        if (x.L == 2) go_sp(std::integral_constant<int,2>{}, r2_c);
        else          go_sp(std::integral_constant<int,1>{}, r2_c);
    };
    if (x.W.basis_r2) go_l(std::true_type{});
    else              go_l(std::false_type{});
}

void ws_launch_l1v_bwd(const WsLaunchCtx& x) {
    if (!x.l0vec || ws_fuse_l1v_bwd(x)) return;
    const int nsl_v = (x.L == 2) ? 12 : 4;
    const int nq_v  = nsl_v / 2;
    const int nv = (int)x.W.l0vec_n;
    auto go_b = [&](auto l_c, auto sp_c, auto dg_c, auto r2_c) {
        constexpr int L_V = decltype(l_c)::value, SP_V = decltype(sp_c)::value, DG_V = decltype(dg_c)::value;
        constexpr bool R2_V = decltype(r2_c)::value;
        if (x.W.l0s2_n) {
            k_ws_l1s2_bwd<L_V, SP_V, DG_V, R2_V><<<x.b128, 128, 0, x.st>>>(
                x.Np, x.perm, x.wo1, x.v1, x.s0 + (size_t)x.Np,
                x.W.dGvx_f  ? (x.W.dGvx_f  + (size_t)nv * nsl_v * x.Np) : nullptr,
                x.W.dGvx_16 ? (x.W.dGvx_16 + (size_t)nv * nq_v  * x.Np) : nullptr,
                x.W, x.Fs, x.dS0 + (size_t)x.Np);
        }
        constexpr int DG_V_VEC = (DG_V == 0) ? 0 : 1;
        for (int v = 0; v < nv; ++v) {
            k_ws_l1v_bwd<L_V, SP_V, DG_V_VEC, R2_V><<<x.b128, 128, 0, x.st>>>(
                x.Np, x.perm, x.wo1, x.v1, x.sp0 + (size_t)v * x.Np,
                x.W.dGvx_f  ? (x.W.dGvx_f  + (size_t)v * nsl_v * x.Np) : nullptr,
                x.W.dGvx_16 ? (x.W.dGvx_16 + (size_t)v * nq_v  * x.Np) : nullptr,
                (v == 0 && !x.sb.on) ? x.dS0 : nullptr, x.W, x.Fs,
                x.dSP0    ? (x.dSP0    + (size_t)v * x.Np)       : nullptr,
                x.dSP0_16 ? (x.dSP0_16 + (size_t)v * (x.Np / 2)) : nullptr);
        }
    };
    auto go_dg = [&](auto l_c, auto sp_c, auto r2_c) {
        if (x.dg_mode == 0)      go_b(l_c, sp_c, std::integral_constant<int,0>{}, r2_c);
        else if (x.dg_mode == 1) go_b(l_c, sp_c, std::integral_constant<int,1>{}, r2_c);
        else                     go_b(l_c, sp_c, std::integral_constant<int,2>{}, r2_c);
    };
    auto go_sp = [&](auto l_c, auto r2_c) {
        if (x.Sp == 3) go_dg(l_c, std::integral_constant<int,3>{}, r2_c);
        else           go_dg(l_c, std::integral_constant<int,2>{}, r2_c);
    };
    auto go_l = [&](auto r2_c) {
        if (x.L == 2) go_sp(std::integral_constant<int,2>{}, r2_c);
        else          go_sp(std::integral_constant<int,1>{}, r2_c);
    };
    if (x.W.basis_r2) go_l(std::true_type{});
    else              go_l(std::false_type{});
}

void ws_launch_k0b_tail(const WsLaunchCtx& x) {
    float* eg_k0b = (x.fuse_eg && x.tail_same_r0) ? x.Eg : nullptr;
    if (x.C0 > 0 && x.sb.on) {
        const bool bf16_fbar = (x.dg_mode == 2);
        auto dis_sbb = [&](auto sp_c, auto br2_c, auto l2_c, auto dg_c, auto cv_c, auto csr_c) {
            constexpr int K = decltype(cv_c)::value;
            k_ws_l0sb_bwd<decltype(sp_c)::value, decltype(br2_c)::value, decltype(l2_c)::value,
                          decltype(dg_c)::value, K, K, decltype(csr_c)::value><<<x.b128, 128, 0, x.st>>>(
                x.Np, x.blkz, x.perm, x.wo1, x.v1, x.row0, x.il0, x.sb.r0b, x.sb.ir0b,
                x.s0, x.dS0, x.dSP0, x.dSP0_16, x.sb.Wsb,
                x.sb.W01, x.sb.W02, x.sb.dsilu_f, x.sb.dsilu_16, x.W, bf16_fbar, x.Fs, x.sb.fbar_f, x.sb.fbar_16);
        };
        auto dis_sbb_csr = [&](auto sp_c, auto br2_c, auto l2_c, auto dg_c, auto cv_c) {
            if (x.sb.same_rc1) dis_sbb(sp_c, br2_c, l2_c, dg_c, cv_c, std::false_type{});
            else               dis_sbb(sp_c, br2_c, l2_c, dg_c, cv_c, std::true_type{});
        };
        auto dis_sbb_cv = [&](auto sp_c, auto br2_c, auto l2_c, auto dg_c) {
            if (x.sb.cv0 == 1) dis_sbb_csr(sp_c, br2_c, l2_c, dg_c, std::integral_constant<int,1>{});
            else               dis_sbb_csr(sp_c, br2_c, l2_c, dg_c, std::integral_constant<int,2>{});
        };
        auto dis_sbb_dg = [&](auto sp_c, auto br2_c, auto l2_c) {
            if (x.dg_mode == 0) dis_sbb_cv(sp_c, br2_c, l2_c, std::integral_constant<int,0>{});
            else                dis_sbb_cv(sp_c, br2_c, l2_c, std::integral_constant<int,1>{});
        };
        auto dis_sbb_l2 = [&](auto sp_c, auto br2_c) {
            if (x.sb.l0r2) dis_sbb_dg(sp_c, br2_c, std::true_type{});
            else           dis_sbb_dg(sp_c, br2_c, std::false_type{});
        };
        if (x.Sp == 3 && x.W.basis_r2)       dis_sbb_l2(std::integral_constant<int,3>{}, std::true_type{});
        else if (x.Sp == 3 && !x.W.basis_r2) dis_sbb_l2(std::integral_constant<int,3>{}, std::false_type{});
        else if (x.Sp == 2 && x.W.basis_r2)  dis_sbb_l2(std::integral_constant<int,2>{}, std::true_type{});
        else                                 dis_sbb_l2(std::integral_constant<int,2>{}, std::false_type{});

        auto dis_l0ab = [&](auto s_c, auto l2_c, auto ft_c, auto dg_c) {
            constexpr int S_V = decltype(s_c)::value, DG_V = decltype(dg_c)::value;
            constexpr bool L2_V = decltype(l2_c)::value, FT_V = decltype(ft_c)::value;
            if constexpr (DG_V == 0) {
                k_ws_l0a_bwd<S_V, L2_V, FT_V, 0, 128><<<x.b32, 256, 0, x.st>>>(
                    x.Np, x.blkz, x.perm, x.row0, x.il0, x.W.pos_s, x.W.sh,
                    x.sb.fbar_f, x.sb.fbar_16, x.sb.phi_tab_f, x.sb.phis_tab_f,
                    x.W.k0_r02, x.sb.r0s2, x.W.k0_s0, x.W.k0_A, x.W.k0_twoAs0,
                    x.W.ttab, x.et, x.Fs, eg_k0b);
            } else {
                k_ws_l0a_bwd<S_V, L2_V, FT_V, DG_V, 64><<<x.b32, 256, 0, x.st>>>(
                    x.Np, x.blkz, x.perm, x.row0, x.il0, x.W.pos_s, x.W.sh,
                    x.sb.fbar_f, x.sb.fbar_16, x.sb.phi_tab_64, x.sb.phis_tab_64,
                    x.W.k0_r02, x.sb.r0s2, x.W.k0_s0, x.W.k0_A16, x.W.k0_twoAs0_16,
                    x.W.ttab64, x.et, x.Fs, eg_k0b);
            }
        };
        auto dis_l0ab_dg = [&](auto s_c, auto l2_c, auto ft_c) {
            if (x.dg_mode == 0)      dis_l0ab(s_c, l2_c, ft_c, std::integral_constant<int,0>{});
            else if (x.dg_mode == 1) dis_l0ab(s_c, l2_c, ft_c, std::integral_constant<int,1>{});
            else                     dis_l0ab(s_c, l2_c, ft_c, std::integral_constant<int,2>{});
        };
        auto dis_l0ab_ft = [&](auto s_c, auto l2_c) {
            if (x.tail_same_r0) dis_l0ab_dg(s_c, l2_c, std::true_type{});
            else                dis_l0ab_dg(s_c, l2_c, std::false_type{});
        };
        if (x.S == 3 && x.sb.l0r2)       dis_l0ab_ft(std::integral_constant<int,3>{}, std::true_type{});
        else if (x.S == 3 && !x.sb.l0r2) dis_l0ab_ft(std::integral_constant<int,3>{}, std::false_type{});
        else if (x.S == 2 && x.sb.l0r2)  dis_l0ab_ft(std::integral_constant<int,2>{}, std::true_type{});
        else                             dis_l0ab_ft(std::integral_constant<int,2>{}, std::false_type{});

        if (x.do_sep_tail && x.fuse_eg) {
            if (x.S == 3) k_ws_tail_lpa8<3, 128><<<x.b32, 256, 0, x.st>>>(x.Np, x.blkz, x.perm, x.rowt, x.ilt, x.W.pos_s, x.W.sh, x.W.ttab, x.W.tail_rt2, x.W.tail_idu, x.et, x.Fs, x.Eg);
            else          k_ws_tail_lpa8<2, 128><<<x.b32, 256, 0, x.st>>>(x.Np, x.blkz, x.perm, x.rowt, x.ilt, x.W.pos_s, x.W.sh, x.W.ttab, x.W.tail_rt2, x.W.tail_idu, x.et, x.Fs, x.Eg);
        }
        return;
    }
    if (x.C0 > 0) {
        const bool has_k0p = x.l0dir || x.l0vec;
        auto dis_k0b = [&](auto c0_c, auto s_c, auto dir_c, auto ft_c, auto ni_c) {
            constexpr int C0_V = decltype(c0_c)::value, S_V = decltype(s_c)::value, NI_V = decltype(ni_c)::value;
            constexpr bool DIR_V = decltype(dir_c)::value, FT_V = decltype(ft_c)::value;
            auto go_q = [&](auto qd_c) {
                constexpr bool HQ = decltype(qd_c)::value;
                auto go_md = [&](auto md_c) {
                    constexpr bool FMD = decltype(md_c)::value;
                    if (x.dg_mode >= 1) {
                        k_ws_k0b_lpa8_f16<C0_V, S_V, DIR_V, FT_V, 64, HQ, FMD><<<x.b32, 256, 0, x.st>>>(
                            x.Np, x.blkz, x.perm, x.row0, x.il0, x.W.pos_s, x.W.sh, x.dS0, x.dSP0_16, x.W.k0tab16,
                            x.W.k0ptab16, x.W.k0_r02, x.W.k0_s0, x.W.k0_A16, x.W.k0_twoAs0_16, x.W.ttab64, x.et, x.Fs,
                            eg_k0b, x.W.k0qtab16, x.W.dSQ0_16, x.md, x.W.sto_cap, x.W.sto_cap_w);
                    } else {
                        k_ws_k0b_lpa8<C0_V, S_V, DIR_V, FT_V, NI_V, HQ, FMD><<<x.b32, 256, 0, x.st>>>(
                            x.Np, x.blkz, x.perm, x.row0, x.il0, x.W.pos_s, x.W.sh, x.dS0, x.dSP0, x.W.k0tab,
                            x.W.k0ptab, x.W.k0_r02, x.W.k0_s0, x.W.k0_A, x.W.k0_twoAs0, x.W.ttab, x.et, x.Fs,
                            eg_k0b, x.W.k0qtab, x.W.dSQ0_f, x.md, x.W.sto_cap, x.W.sto_cap_w);
                    }
                };
                if (x.md.on && !x.do_sep_tail) go_md(std::true_type{});
                else                           go_md(std::false_type{});
            };
            if constexpr (C0_V == 1) {
                if (x.l0quad) go_q(std::true_type{});
                else          go_q(std::false_type{});
            } else {
                go_q(std::false_type{});
            }
        };
        auto dis_k0b_ft = [&](auto c0_c, auto s_c, auto dir_c, auto ni_c) {
            if (x.tail_same_r0) dis_k0b(c0_c, s_c, dir_c, std::true_type{}, ni_c);
            else                dis_k0b(c0_c, s_c, dir_c, std::false_type{}, ni_c);
        };
        if (x.C0 == 1 && x.S == 3 && !has_k0p)      dis_k0b_ft(std::integral_constant<int,1>{}, std::integral_constant<int,3>{}, std::false_type{}, std::integral_constant<int,128>{});
        else if (x.C0 == 1 && x.S == 3 && has_k0p)  dis_k0b_ft(std::integral_constant<int,1>{}, std::integral_constant<int,3>{}, std::true_type{},  std::integral_constant<int,128>{});
        else if (x.C0 == 1 && x.S == 2 && !has_k0p) dis_k0b_ft(std::integral_constant<int,1>{}, std::integral_constant<int,2>{}, std::false_type{}, std::integral_constant<int,128>{});
        else if (x.C0 == 1 && x.S == 2 && has_k0p)  dis_k0b_ft(std::integral_constant<int,1>{}, std::integral_constant<int,2>{}, std::true_type{},  std::integral_constant<int,128>{});
        else if (x.C0 == 4 && x.S == 3 && !has_k0p) dis_k0b_ft(std::integral_constant<int,4>{}, std::integral_constant<int,3>{}, std::false_type{}, std::integral_constant<int,128>{});
        else if (x.C0 == 4 && x.S == 3 && has_k0p)  dis_k0b_ft(std::integral_constant<int,4>{}, std::integral_constant<int,3>{}, std::true_type{},  std::integral_constant<int,96>{});
        else if (x.C0 == 4 && x.S == 2 && !has_k0p) dis_k0b_ft(std::integral_constant<int,4>{}, std::integral_constant<int,2>{}, std::false_type{}, std::integral_constant<int,128>{});
        else if (x.C0 == 4 && x.S == 2 && has_k0p)  dis_k0b_ft(std::integral_constant<int,4>{}, std::integral_constant<int,2>{}, std::true_type{},  std::integral_constant<int,128>{});
    }
    if (x.do_sep_tail && x.fuse_eg) {
        if (x.md.on) {
            if (x.S == 3) k_ws_tail_lpa8<3, 128, true><<<x.b32, 256, 0, x.st>>>(x.Np, x.blkz, x.perm, x.rowt, x.ilt, x.W.pos_s, x.W.sh, x.W.ttab, x.W.tail_rt2, x.W.tail_idu, x.et, x.Fs, x.Eg, x.md);
            else          k_ws_tail_lpa8<2, 128, true><<<x.b32, 256, 0, x.st>>>(x.Np, x.blkz, x.perm, x.rowt, x.ilt, x.W.pos_s, x.W.sh, x.W.ttab, x.W.tail_rt2, x.W.tail_idu, x.et, x.Fs, x.Eg, x.md);
        } else {
            if (x.S == 3) k_ws_tail_lpa8<3, 128, false><<<x.b32, 256, 0, x.st>>>(x.Np, x.blkz, x.perm, x.rowt, x.ilt, x.W.pos_s, x.W.sh, x.W.ttab, x.W.tail_rt2, x.W.tail_idu, x.et, x.Fs, x.Eg);
            else          k_ws_tail_lpa8<2, 128, false><<<x.b32, 256, 0, x.st>>>(x.Np, x.blkz, x.perm, x.rowt, x.ilt, x.W.pos_s, x.W.sh, x.W.ttab, x.W.tail_rt2, x.W.tail_idu, x.et, x.Fs, x.Eg);
        }
    }
}

void ws_launch_zbl_red(const WsLaunchCtx& x) {
    if (x.fuse_eg) return;
    if (x.Ez > 0) k_ws_zsw<<<(x.Ez + 255) / 256, 256, 0, x.st>>>(x.Ez, x.zedge, x.rcvs, x.snds, x.bdsw, x.Eml, x.Fs);
    if (x.do_sep_tail) {
        if (x.S == 3) k_ws_tail_lpa8<3, 128><<<x.b32, 256, 0, x.st>>>(x.Np, x.blkz, x.perm, x.rowt, x.ilt, x.W.pos_s, x.W.sh, x.W.ttab, x.W.tail_rt2, x.W.tail_idu, x.et, x.Fs);
        else          k_ws_tail_lpa8<2, 128><<<x.b32, 256, 0, x.st>>>(x.Np, x.blkz, x.perm, x.rowt, x.ilt, x.W.pos_s, x.W.sh, x.W.ttab, x.W.tail_rt2, x.W.tail_idu, x.et, x.Fs);
    }
    cudaMemsetAsync(x.Eg, 0, sizeof(float), x.st);
    k_ws_reduce<<<128, 256, 0, x.st>>>(x.Np, x.perm, x.zs, x.sws, x.Eml, x.ezs, x.e0z, x.tail_on ? x.et : nullptr, x.Eg);
}
#endif  // PART 0

#if !defined(LOUPT_WS_PART) || LOUPT_WS_PART == 1 || LOUPT_WS_PART == 2
template <bool R2>
static inline void ws_launch_l1_fwd_impl(const WsLaunchCtx& x) {
    float* eg_zero_l1 = (x.fuse_eg && (x.two_l || x.b2p || x.b2r)) ? x.Eg : nullptr;
    float* eg_out_l1  = (x.fuse_eg && !x.two_l && !x.b2p && !x.b2r) ? x.Eg : nullptr;
    auto go_l1f = [&](auto dg_c) {
        constexpr int DG = decltype(dg_c)::value;
        if (x.L == 1) {
            const bool fuse_v = ws_fuse_l1v_fwd(x);
            auto dis_l1 = [&](auto fc_c, auto sp_c, auto c0_c, auto c_c, auto k2_c, auto h_c, auto tl_c, auto dir_c, auto bcm_c, auto l0v_c, auto l1g_c) {
                k_ws_l1_fwd<decltype(fc_c)::value, decltype(sp_c)::value, decltype(c0_c)::value,
                            decltype(c_c)::value, decltype(k2_c)::value, decltype(h_c)::value,
                            decltype(tl_c)::value, DG, decltype(dir_c)::value, decltype(bcm_c)::value, R2,
                            decltype(l0v_c)::value, decltype(l1g_c)::value><<<x.b128, 128, 0, x.st>>>(
                    x.Np, x.blkz, x.perm, x.wo1, x.v1, x.s0, x.sp0, x.sws, x.ezs, x.e0z, x.W,
                    x.Eml, eg_zero_l1, eg_out_l1, x.Hh, x.Sd, x.send_q, x.send_vz, x.Vr, x.PQ1, x.xm,
                    x.dGsp_f, x.dGsp_16, x.dGc0_f, x.dGc0_16);
            };
            auto dis_shape = [&](auto fc_c, auto sp_c, auto c0_c) {
                constexpr int C0_V = decltype(c0_c)::value;
                auto dis_dir = [&](auto c_c, auto k2_c, auto h_c, auto tl_c, auto bcm_c, auto l1g_c) {
                    if (x.l0dir) {
                        dis_l1(fc_c, sp_c, c0_c, c_c, k2_c, h_c, tl_c, std::true_type{}, bcm_c, std::false_type{}, l1g_c);
                    } else if constexpr (C0_V == 1 && decltype(bcm_c)::value == 0 && !decltype(l1g_c)::value) {
                        if (fuse_v) dis_l1(fc_c, sp_c, c0_c, c_c, k2_c, h_c, tl_c, std::false_type{}, bcm_c, std::true_type{},  l1g_c);
                        else        dis_l1(fc_c, sp_c, c0_c, c_c, k2_c, h_c, tl_c, std::false_type{}, bcm_c, std::false_type{}, l1g_c);
                    } else {
                        dis_l1(fc_c, sp_c, c0_c, c_c, k2_c, h_c, tl_c, std::false_type{}, bcm_c, std::false_type{}, l1g_c);
                    }
                };
                if (x.W.l1_gram && x.use_two_l_l1) {
                    if (x.C == 16 && x.W.K2 == 8)      dis_dir(std::integral_constant<int,16>{}, std::integral_constant<int,8>{}, std::integral_constant<int,32>{}, std::true_type{}, std::integral_constant<int,0>{}, std::true_type{});
                    else if (x.C == 8 && x.W.K2 == 6)  dis_dir(std::integral_constant<int,8>{},  std::integral_constant<int,6>{}, std::integral_constant<int,16>{}, std::true_type{}, std::integral_constant<int,0>{}, std::true_type{});
                    else                               dis_dir(std::integral_constant<int,8>{},  std::integral_constant<int,4>{}, std::integral_constant<int,16>{}, std::true_type{}, std::integral_constant<int,0>{}, std::true_type{});
                } else {
                    if (x.C == 16 && x.use_two_l_l1)                  dis_dir(std::integral_constant<int,16>{}, std::integral_constant<int,8>{}, std::integral_constant<int,32>{}, std::true_type{},  std::integral_constant<int,0>{}, std::false_type{});
                    else if (x.C == 8 && x.W.K2 == 6 && x.use_two_l_l1) dis_dir(std::integral_constant<int,8>{},  std::integral_constant<int,6>{}, std::integral_constant<int,16>{}, std::true_type{},  std::integral_constant<int,0>{}, std::false_type{});
                    else if (x.C == 8 && x.use_two_l_l1)              dis_dir(std::integral_constant<int,8>{},  std::integral_constant<int,4>{}, std::integral_constant<int,16>{}, std::true_type{},  std::integral_constant<int,0>{}, std::false_type{});
                    else if (x.C == 16 && x.b2p)                      dis_dir(std::integral_constant<int,16>{}, std::integral_constant<int,8>{}, std::integral_constant<int,32>{}, std::false_type{}, std::integral_constant<int,1>{}, std::false_type{});
                    else if (x.C == 8 && x.b2p)                       dis_dir(std::integral_constant<int,8>{},  std::integral_constant<int,4>{}, std::integral_constant<int,16>{}, std::false_type{}, std::integral_constant<int,1>{}, std::false_type{});
                    else if (x.C == 16)                               dis_dir(std::integral_constant<int,16>{}, std::integral_constant<int,8>{}, std::integral_constant<int,32>{}, std::false_type{}, std::integral_constant<int,0>{}, std::false_type{});
                    else                                              dis_dir(std::integral_constant<int,8>{},  std::integral_constant<int,4>{}, std::integral_constant<int,16>{}, std::false_type{}, std::integral_constant<int,0>{}, std::false_type{});
                }
            };
            if (x.Sp == 3 && x.C0 == 0)      dis_shape(std::integral_constant<int,3>{}, std::integral_constant<int,3>{}, std::integral_constant<int,0>{});
            else if (x.Sp == 3 && x.C0 == 1) dis_shape(std::integral_constant<int,4>{}, std::integral_constant<int,3>{}, std::integral_constant<int,1>{});
            else if (x.Sp == 2 && x.C0 == 0) dis_shape(std::integral_constant<int,2>{}, std::integral_constant<int,2>{}, std::integral_constant<int,0>{});
            else if (x.Sp == 2 && x.C0 == 1) dis_shape(std::integral_constant<int,3>{}, std::integral_constant<int,2>{}, std::integral_constant<int,1>{});
            else if (x.Sp == 0 && x.C0 == 4) dis_shape(std::integral_constant<int,4>{}, std::integral_constant<int,0>{}, std::integral_constant<int,4>{});
        } else if (x.ok_l2_c4) {
            auto dis_tc = [&](auto c_c, auto k2_c, auto k3_c, auto h_c, auto sp_c, auto c0_c, auto dir_c, auto cm_c, auto cv_c, auto tl_c) {
                constexpr int SP_V = decltype(sp_c)::value, C0_V = decltype(c0_c)::value;
                constexpr bool DIR_V = decltype(dir_c)::value, TL_V = decltype(tl_c)::value;
                if constexpr (TL_V && (SP_V == 2 || SP_V == 3) && (C0_V == 0 || C0_V == 1) &&
                              decltype(c_c)::value == 16 && decltype(k2_c)::value == 8 && decltype(k3_c)::value == 8 && decltype(h_c)::value == 32) {
                    if (x.W.l1_gram) {
                        if constexpr (!R2 && !DIR_V && SP_V == 2 && C0_V == 0) {
                            if (x.W.nb == 8) {
                                auto fn8g = k_ws_l1_fwd_tc_l2<16, 8, 8, 32, 2, 0, false, 0, 0, DG, false, true, 8, 0, true>;
                                if (x.first_run) ws_set_carve(x, (const void*)fn8g);
                                fn8g<<<x.b64, 64, 0, x.st>>>(
                                    x.Np, x.blkz, x.perm, x.wo1, x.v1, x.s0, x.sp0, x.sws, x.ezs, x.e0z, x.W,
                                    x.Eml, eg_zero_l1, eg_out_l1, x.Hh, x.send_q, x.send_vz, x.Vr,
                                    x.Sd_tc, x.PQ1_tc, x.PQ2_tc, x.xm, x.vs, x.b2p16,
                                    x.dGsp_f, x.dGsp_16, x.dGc0_f, x.dGc0_16);
                                return;
                            }
                        }
                        auto fng = k_ws_l1_fwd_tc_l2<16, 8, 8, 32, SP_V, C0_V, DIR_V, 0, 0, DG, R2, true, 4, 0, true>;
                        if (x.first_run) ws_set_carve(x, (const void*)fng);
                        fng<<<x.b64, 64, 0, x.st>>>(
                            x.Np, x.blkz, x.perm, x.wo1, x.v1, x.s0, x.sp0, x.sws, x.ezs, x.e0z, x.W,
                            x.Eml, eg_zero_l1, eg_out_l1, x.Hh, x.send_q, x.send_vz, x.Vr,
                            x.Sd_tc, x.PQ1_tc, x.PQ2_tc, x.xm, x.vs, x.b2p16,
                            x.dGsp_f, x.dGsp_16, x.dGc0_f, x.dGc0_16);
                        return;
                    }
                }
                if constexpr (TL_V && C0_V == 0 && !DIR_V && (SP_V == 2 || SP_V == 3) &&
                              decltype(c_c)::value == 16 && decltype(k2_c)::value == 8 && decltype(k3_c)::value == 8 && decltype(h_c)::value == 32 && DG > 0) {
                    if (x.ang_replay > 0 && x.W.nb == 4) {
                        if (x.ang_replay == 1) {
                            auto fn_r1 = k_ws_l1_fwd_tc_l2<16, 8, 8, 32, SP_V, 0, false, 0, 0, DG, R2, true, 4, 1>;
                            if (x.first_run) ws_set_carve(x, (const void*)fn_r1);
                            fn_r1<<<x.b64, 64, 0, x.st>>>(
                                x.Np, x.blkz, x.perm, x.wo1, x.v1, x.s0, x.sp0, x.sws, x.ezs, x.e0z, x.W,
                                x.Eml, eg_zero_l1, eg_out_l1, x.Hh, x.send_q, x.send_vz, x.Vr,
                                x.Sd_tc, x.PQ1_tc, x.PQ2_tc, x.xm, x.vs, x.b2p16,
                                x.dGsp_f, x.dGsp_16, x.dGc0_f, x.dGc0_16);
                            return;
                        } else if constexpr (SP_V == 2) {
                            if (x.ang_replay == 2) {
                                auto fn_r2 = k_ws_l1_fwd_tc_l2<16, 8, 8, 32, 2, 0, false, 0, 0, DG, R2, true, 4, 2>;
                                if (x.first_run) ws_set_carve(x, (const void*)fn_r2);
                                fn_r2<<<x.b64, 64, 0, x.st>>>(
                                    x.Np, x.blkz, x.perm, x.wo1, x.v1, x.s0, x.sp0, x.sws, x.ezs, x.e0z, x.W,
                                    x.Eml, eg_zero_l1, eg_out_l1, x.Hh, x.send_q, x.send_vz, x.Vr,
                                    x.Sd_tc, x.PQ1_tc, x.PQ2_tc, x.xm, x.vs, x.b2p16,
                                    x.dGsp_f, x.dGsp_16, x.dGc0_f, x.dGc0_16);
                                return;
                            }
                        }
                    }
                }
                if constexpr (!R2 && SP_V == 2 && C0_V == 0 && !DIR_V && TL_V) {
                    if (x.W.nb == 8) {
                        auto fn8 = k_ws_l1_fwd_tc_l2<decltype(c_c)::value, decltype(k2_c)::value, decltype(k3_c)::value, decltype(h_c)::value,
                                                     2, 0, false, 0, 0, DG, false, true, 8>;
                        if (x.first_run) ws_set_carve(x, (const void*)fn8);
                        fn8<<<x.b64, 64, 0, x.st>>>(
                            x.Np, x.blkz, x.perm, x.wo1, x.v1, x.s0, x.sp0, x.sws, x.ezs, x.e0z, x.W,
                            x.Eml, eg_zero_l1, eg_out_l1, x.Hh, x.send_q, x.send_vz, x.Vr,
                            x.Sd_tc, x.PQ1_tc, x.PQ2_tc, x.xm, x.vs, x.b2p16,
                            x.dGsp_f, x.dGsp_16, x.dGc0_f, x.dGc0_16);
                        return;
                    }
                }
                auto fn = k_ws_l1_fwd_tc_l2<decltype(c_c)::value, decltype(k2_c)::value, decltype(k3_c)::value, decltype(h_c)::value,
                                            SP_V, C0_V, DIR_V,
                                            decltype(cm_c)::value, decltype(cv_c)::value, DG, R2, TL_V>;
                if (x.first_run) ws_set_carve(x, (const void*)fn);
                fn<<<x.b64, 64, 0, x.st>>>(
                    x.Np, x.blkz, x.perm, x.wo1, x.v1, x.s0, x.sp0, x.sws, x.ezs, x.e0z, x.W,
                    x.Eml, eg_zero_l1, eg_out_l1, x.Hh, x.send_q, x.send_vz, x.Vr,
                    x.Sd_tc, x.PQ1_tc, x.PQ2_tc, x.xm, x.vs, x.b2p16,
                    x.dGsp_f, x.dGsp_16, x.dGc0_f, x.dGc0_16);
            };
            auto dis_tc_b2p = [&](auto c_c, auto k2_c, auto k3_c, auto h_c, auto sp_c, auto c0_c, auto dir_c) {
                if (x.use_two_l_l1) {
                    dis_tc(c_c, k2_c, k3_c, h_c, sp_c, c0_c, dir_c, std::integral_constant<int,0>{}, std::integral_constant<int,0>{}, std::true_type{});
                } else if (!x.b2p) {
                    dis_tc(c_c, k2_c, k3_c, h_c, sp_c, c0_c, dir_c, std::integral_constant<int,0>{}, std::integral_constant<int,0>{}, std::false_type{});
                } else if (x.Cv == 0) {
                    dis_tc(c_c, k2_c, k3_c, h_c, sp_c, c0_c, dir_c, std::integral_constant<int,4>{}, std::integral_constant<int,0>{}, std::false_type{});
                } else {
                    dis_tc(c_c, k2_c, k3_c, h_c, sp_c, c0_c, dir_c, std::integral_constant<int,2>{}, std::integral_constant<int,1>{}, std::false_type{});
                }
            };
            auto dis_tc_l0 = [&](auto c_c, auto k2_c, auto k3_c, auto h_c) {
                if (x.Sp == 0 && x.C0 == 4 && !x.l0dir)      dis_tc_b2p(c_c, k2_c, k3_c, h_c, std::integral_constant<int,0>{}, std::integral_constant<int,4>{}, std::false_type{});
                else if (x.Sp == 0 && x.C0 == 4 && x.l0dir)  dis_tc_b2p(c_c, k2_c, k3_c, h_c, std::integral_constant<int,0>{}, std::integral_constant<int,4>{}, std::true_type{});
                else if (x.Sp == 3 && x.C0 == 1 && !x.l0dir) dis_tc_b2p(c_c, k2_c, k3_c, h_c, std::integral_constant<int,3>{}, std::integral_constant<int,1>{}, std::false_type{});
                else if (x.Sp == 3 && x.C0 == 1 && x.l0dir)  dis_tc_b2p(c_c, k2_c, k3_c, h_c, std::integral_constant<int,3>{}, std::integral_constant<int,1>{}, std::true_type{});
                else if (x.Sp == 2 && x.C0 == 1 && !x.l0dir) dis_tc_b2p(c_c, k2_c, k3_c, h_c, std::integral_constant<int,2>{}, std::integral_constant<int,1>{}, std::false_type{});
                else if (x.Sp == 2 && x.C0 == 1 && x.l0dir)  dis_tc_b2p(c_c, k2_c, k3_c, h_c, std::integral_constant<int,2>{}, std::integral_constant<int,1>{}, std::true_type{});
                else if (x.Sp == 3 && x.C0 == 0)             dis_tc_b2p(c_c, k2_c, k3_c, h_c, std::integral_constant<int,3>{}, std::integral_constant<int,0>{}, std::false_type{});
                else if (x.Sp == 2 && x.C0 == 0)             dis_tc_b2p(c_c, k2_c, k3_c, h_c, std::integral_constant<int,2>{}, std::integral_constant<int,0>{}, std::false_type{});
            };
            if (x.C == 16) dis_tc_l0(std::integral_constant<int,16>{}, std::integral_constant<int,8>{}, std::integral_constant<int,8>{}, std::integral_constant<int,32>{});
            else           dis_tc_l0(std::integral_constant<int,8>{},  std::integral_constant<int,4>{}, std::integral_constant<int,4>{}, std::integral_constant<int,16>{});
        } else {
            auto dis_l2d = [&](auto fc_c, auto sp_c, auto c0_c, auto dir_c) {
                constexpr bool HD = decltype(dir_c)::value;
                if (!x.b2p)
                    k_ws_l1_fwd_l2d<decltype(fc_c)::value, decltype(sp_c)::value, decltype(c0_c)::value, 0, 0, R2, HD><<<x.b64, 64, 0, x.st>>>(x.Np, x.blkz, x.perm, x.wo1, x.v1, x.s0, x.sp0, x.W, x.Eml, eg_zero_l1, x.Hh, x.Sd, x.send_q, x.send_vz, x.Vr, x.xm, x.vs, x.b2p16, x.PQ1, x.PQ2);
                else if (x.Cv == 0)
                    k_ws_l1_fwd_l2d<decltype(fc_c)::value, decltype(sp_c)::value, decltype(c0_c)::value, 4, 0, R2, HD><<<x.b64, 64, 0, x.st>>>(x.Np, x.blkz, x.perm, x.wo1, x.v1, x.s0, x.sp0, x.W, x.Eml, eg_zero_l1, x.Hh, x.Sd, x.send_q, x.send_vz, x.Vr, x.xm, x.vs, x.b2p16, x.PQ1, x.PQ2);
                else
                    k_ws_l1_fwd_l2d<decltype(fc_c)::value, decltype(sp_c)::value, decltype(c0_c)::value, 2, 1, R2, HD><<<x.b64, 64, 0, x.st>>>(x.Np, x.blkz, x.perm, x.wo1, x.v1, x.s0, x.sp0, x.W, x.Eml, eg_zero_l1, x.Hh, x.Sd, x.send_q, x.send_vz, x.Vr, x.xm, x.vs, x.b2p16, x.PQ1, x.PQ2);
            };
            if (x.Sp == 3 && x.C0 == 0)                dis_l2d(std::integral_constant<int,3>{}, std::integral_constant<int,3>{}, std::integral_constant<int,0>{}, std::false_type{});
            else if (x.Sp == 3 && x.C0 == 1 && !x.l0dir) dis_l2d(std::integral_constant<int,4>{}, std::integral_constant<int,3>{}, std::integral_constant<int,1>{}, std::false_type{});
            else if (x.Sp == 3 && x.C0 == 1 && x.l0dir)  dis_l2d(std::integral_constant<int,4>{}, std::integral_constant<int,3>{}, std::integral_constant<int,1>{}, std::true_type{});
            else if (x.Sp == 2 && x.C0 == 0)             dis_l2d(std::integral_constant<int,2>{}, std::integral_constant<int,2>{}, std::integral_constant<int,0>{}, std::false_type{});
            else if (x.Sp == 2 && x.C0 == 1 && !x.l0dir) dis_l2d(std::integral_constant<int,3>{}, std::integral_constant<int,2>{}, std::integral_constant<int,1>{}, std::false_type{});
            else if (x.Sp == 2 && x.C0 == 1 && x.l0dir)  dis_l2d(std::integral_constant<int,3>{}, std::integral_constant<int,2>{}, std::integral_constant<int,1>{}, std::true_type{});
        }
    };
    if (x.dg_mode == 0)      go_l1f(std::integral_constant<int,0>{});
    else if (x.dg_mode == 1) go_l1f(std::integral_constant<int,1>{});
    else                     go_l1f(std::integral_constant<int,2>{});
}
#endif

#if !defined(LOUPT_WS_PART) || LOUPT_WS_PART == 1
void ws_launch_l1_fwd_r2(const WsLaunchCtx& x) { ws_launch_l1_fwd_impl<true>(x); }
#endif

#if !defined(LOUPT_WS_PART) || LOUPT_WS_PART == 2
void ws_launch_l1_fwd_r1(const WsLaunchCtx& x) { ws_launch_l1_fwd_impl<false>(x); }
#endif

#if !defined(LOUPT_WS_PART) || LOUPT_WS_PART == 3
void ws_launch_a3_fdg(const WsLaunchCtx& x) {
    auto go_fdg = [&](auto dg_c, auto r2_c) {
        constexpr int DG = decltype(dg_c)::value;
        constexpr bool R2 = decltype(r2_c)::value;
        auto dis_fdg = [&](auto fc_c, auto sp_c, auto c0_c) {
            constexpr int FC_V = decltype(fc_c)::value, SP_V = decltype(sp_c)::value, C0_V = decltype(c0_c)::value;
            auto launch_fdg = [&](auto tl_c, auto cv_c) {
                constexpr bool TLO = decltype(tl_c)::value;
                constexpr int CVV = decltype(cv_c)::value;
                if constexpr (!TLO || (R2 && DG < 2)) {
                    if (x.C == 16) k_ws_a3_bwd_dg_l1<FC_V, SP_V, C0_V, 16, 8, 32, DG, R2, TLO, CVV><<<x.b128, 128, 0, x.st>>>(
                                       x.Np, x.blkz, x.perm, x.wo2, x.v2, x.send_q, x.send_vz, x.dM_ab, x.dM_z, x.Sd, x.dHh, x.dVr, x.PQ1, x.W, x.Fzs, x.Fs, x.dGsp_f, x.dGsp_16, x.dGc0_f, x.dGc0_16);
                    else           k_ws_a3_bwd_dg_l1<FC_V, SP_V, C0_V, 8, 4, 16, DG, R2, TLO, CVV><<<x.b128, 128, 0, x.st>>>(
                                       x.Np, x.blkz, x.perm, x.wo2, x.v2, x.send_q, x.send_vz, x.dM_ab, x.dM_z, x.Sd, x.dHh, x.dVr, x.PQ1, x.W, x.Fzs, x.Fs, x.dGsp_f, x.dGsp_16, x.dGc0_f, x.dGc0_16);
                }
            };
            if (x.b2v_tl && x.Cv == 1)      launch_fdg(std::true_type{},  std::integral_constant<int,1>{});
            else if (x.b2v_tl && x.Cv == 2) launch_fdg(std::true_type{},  std::integral_constant<int,2>{});
            else                            launch_fdg(std::false_type{}, std::integral_constant<int,2>{});
        };
        if (x.Sp == 3 && x.C0 == 0)      dis_fdg(std::integral_constant<int,3>{}, std::integral_constant<int,3>{}, std::integral_constant<int,0>{});
        else if (x.Sp == 3 && x.C0 == 1) dis_fdg(std::integral_constant<int,4>{}, std::integral_constant<int,3>{}, std::integral_constant<int,1>{});
        else if (x.Sp == 2 && x.C0 == 0) dis_fdg(std::integral_constant<int,2>{}, std::integral_constant<int,2>{}, std::integral_constant<int,0>{});
        else if (x.Sp == 2 && x.C0 == 1) dis_fdg(std::integral_constant<int,3>{}, std::integral_constant<int,2>{}, std::integral_constant<int,1>{});
        else if (x.Sp == 0 && x.C0 == 4) dis_fdg(std::integral_constant<int,4>{}, std::integral_constant<int,0>{}, std::integral_constant<int,4>{});
    };
    auto call_fdg = [&](auto r2_c) {
        if (x.dg_mode == 0)      go_fdg(std::integral_constant<int,0>{}, r2_c);
        else if (x.dg_mode == 1) go_fdg(std::integral_constant<int,1>{}, r2_c);
        else                     go_fdg(std::integral_constant<int,2>{}, r2_c);
    };
    if (x.W.basis_r2) call_fdg(std::true_type{});
    else              call_fdg(std::false_type{});
}

void ws_launch_l1_dg(const WsLaunchCtx& x) {
    if (x.W.l1_eqgate) {
        if (x.L == 2 && x.H == 32)      k_ws_eqgate_bwd<32, true> <<<x.b128, 128, 0, x.st>>>(x.Np, x.blkz, x.perm, x.Hh, x.dsend_q, x.dsend_vz, x.dVr, x.W, x.dHh);
        else if (x.L == 2 && x.H == 16) k_ws_eqgate_bwd<16, true> <<<x.b128, 128, 0, x.st>>>(x.Np, x.blkz, x.perm, x.Hh, x.dsend_q, x.dsend_vz, x.dVr, x.W, x.dHh);
        else if (x.H == 32)             k_ws_eqgate_bwd<32, false><<<x.b128, 128, 0, x.st>>>(x.Np, x.blkz, x.perm, x.Hh, x.dsend_q, x.dsend_vz, x.dVr, x.W, x.dHh);
        else                            k_ws_eqgate_bwd<16, false><<<x.b128, 128, 0, x.st>>>(x.Np, x.blkz, x.perm, x.Hh, x.dsend_q, x.dsend_vz, x.dVr, x.W, x.dHh);
    }
    auto go_dg = [&](auto dg_c) {
        constexpr int DG = decltype(dg_c)::value;
        if (x.L == 1) {
            auto dis_dg = [&](auto fc_c, auto sp_c, auto c0_c) {
                constexpr int FC_V = decltype(fc_c)::value, SP_V = decltype(sp_c)::value, C0_V = decltype(c0_c)::value;
                if (x.W.l1_gram && !x.b2p) {
                    if (x.C == 16 && x.W.K2 == 8)     k_ws_l1_dG<FC_V, SP_V, C0_V, 16, 8, 32, DG, 0, true><<<x.b128, 128, 0, x.st>>>(x.Np, x.blkz, x.perm, x.Sd, x.dHh, x.dsend_q, x.dsend_vz, x.dVr, x.sws, x.dXm, x.PQ1, x.W, x.dGsp_f, x.dGsp_16, x.dGc0_f, x.dGc0_16);
                    else if (x.C == 8 && x.W.K2 == 6) k_ws_l1_dG<FC_V, SP_V, C0_V, 8,  6, 16, DG, 0, true><<<x.b128, 128, 0, x.st>>>(x.Np, x.blkz, x.perm, x.Sd, x.dHh, x.dsend_q, x.dsend_vz, x.dVr, x.sws, x.dXm, x.PQ1, x.W, x.dGsp_f, x.dGsp_16, x.dGc0_f, x.dGc0_16);
                    else                              k_ws_l1_dG<FC_V, SP_V, C0_V, 8,  4, 16, DG, 0, true><<<x.b128, 128, 0, x.st>>>(x.Np, x.blkz, x.perm, x.Sd, x.dHh, x.dsend_q, x.dsend_vz, x.dVr, x.sws, x.dXm, x.PQ1, x.W, x.dGsp_f, x.dGsp_16, x.dGc0_f, x.dGc0_16);
                } else {
                    if (x.C == 16 && !x.b2p)                 k_ws_l1_dG<FC_V, SP_V, C0_V, 16, 8, 32, DG, 0><<<x.b128, 128, 0, x.st>>>(x.Np, x.blkz, x.perm, x.Sd, x.dHh, x.dsend_q, x.dsend_vz, x.dVr, x.sws, x.dXm, x.PQ1, x.W, x.dGsp_f, x.dGsp_16, x.dGc0_f, x.dGc0_16);
                    else if (x.C == 8 && x.W.K2 == 6 && !x.b2p) k_ws_l1_dG<FC_V, SP_V, C0_V, 8,  6, 16, DG, 0><<<x.b128, 128, 0, x.st>>>(x.Np, x.blkz, x.perm, x.Sd, x.dHh, x.dsend_q, x.dsend_vz, x.dVr, x.sws, x.dXm, x.PQ1, x.W, x.dGsp_f, x.dGsp_16, x.dGc0_f, x.dGc0_16);
                    else if (x.C == 8 && !x.b2p)             k_ws_l1_dG<FC_V, SP_V, C0_V, 8,  4, 16, DG, 0><<<x.b128, 128, 0, x.st>>>(x.Np, x.blkz, x.perm, x.Sd, x.dHh, x.dsend_q, x.dsend_vz, x.dVr, x.sws, x.dXm, x.PQ1, x.W, x.dGsp_f, x.dGsp_16, x.dGc0_f, x.dGc0_16);
                    else if (x.C == 16 && x.b2p)             k_ws_l1_dG<FC_V, SP_V, C0_V, 16, 8, 32, DG, 1><<<x.b128, 128, 0, x.st>>>(x.Np, x.blkz, x.perm, x.Sd, x.dHh, x.dsend_q, x.dsend_vz, x.dVr, x.sws, x.dXm, x.PQ1, x.W, x.dGsp_f, x.dGsp_16, x.dGc0_f, x.dGc0_16);
                    else                                     k_ws_l1_dG<FC_V, SP_V, C0_V, 8,  4, 16, DG, 1><<<x.b128, 128, 0, x.st>>>(x.Np, x.blkz, x.perm, x.Sd, x.dHh, x.dsend_q, x.dsend_vz, x.dVr, x.sws, x.dXm, x.PQ1, x.W, x.dGsp_f, x.dGsp_16, x.dGc0_f, x.dGc0_16);
                }
            };
            if (x.Sp == 3 && x.C0 == 0)      dis_dg(std::integral_constant<int,3>{}, std::integral_constant<int,3>{}, std::integral_constant<int,0>{});
            else if (x.Sp == 3 && x.C0 == 1) dis_dg(std::integral_constant<int,4>{}, std::integral_constant<int,3>{}, std::integral_constant<int,1>{});
            else if (x.Sp == 2 && x.C0 == 0) dis_dg(std::integral_constant<int,2>{}, std::integral_constant<int,2>{}, std::integral_constant<int,0>{});
            else if (x.Sp == 2 && x.C0 == 1) dis_dg(std::integral_constant<int,3>{}, std::integral_constant<int,2>{}, std::integral_constant<int,1>{});
            else if (x.Sp == 0 && x.C0 == 4) dis_dg(std::integral_constant<int,4>{}, std::integral_constant<int,0>{}, std::integral_constant<int,4>{});
        } else if (x.ok_l2_c4) {
            auto dis_dgtc = [&](auto c_c, auto k2_c, auto k3_c, auto h_c, auto sp_c, auto c0_c) {
                constexpr int SP_V = decltype(sp_c)::value, C0_V = decltype(c0_c)::value;
                if (x.use_two_l_l1) {
                    const bool has_ext = (x.W.Cq > 0 || x.W.Crv > 2 || x.W.b2r_use_qr || x.W.l1_eqgate);
                    if constexpr ((SP_V == 2 || SP_V == 3) && (C0_V == 0 || C0_V == 1) &&
                                  decltype(c_c)::value == 16 && decltype(k2_c)::value == 8 && decltype(k3_c)::value == 8 && decltype(h_c)::value == 32) {
                        if (x.W.l1_gram) {
                            auto go_gr = [&](auto ext_c, auto nb_c) {
                                k_ws_l1_dG_tc_l2<16, 8, 8, 32, SP_V, C0_V, 0, 0, DG, true, decltype(nb_c)::value, decltype(ext_c)::value, 0, true><<<x.b64, 128, 0, x.st>>>(
                                    x.Np, x.blkz, x.perm, x.Sd_tc, x.PQ1_tc, x.PQ2_tc, x.dHh, x.dsend_q, x.dsend_vz, x.dVr,
                                    x.sws, x.dXm, x.dVs, x.W, x.dGsp_f, x.dGsp_16, x.dGc0_f, x.dGc0_16);
                            };
                            if constexpr (SP_V == 2 && C0_V == 0) {
                                if (x.W.nb == 8) {
                                    if (has_ext) go_gr(std::true_type{},  std::integral_constant<int,8>{});
                                    else         go_gr(std::false_type{}, std::integral_constant<int,8>{});
                                    return;
                                }
                            }
                            if (has_ext) go_gr(std::true_type{},  std::integral_constant<int,4>{});
                            else         go_gr(std::false_type{}, std::integral_constant<int,4>{});
                            return;
                        }
                    }
                    if constexpr (C0_V == 0 && (SP_V == 2 || SP_V == 3) &&
                                  decltype(c_c)::value == 16 && decltype(k2_c)::value == 8 && decltype(k3_c)::value == 8 && decltype(h_c)::value == 32 && DG > 0) {
                        if (x.ang_replay > 0 && x.W.nb == 4) {
                            auto go_rep = [&](auto ext_c, auto rep_c) {
                                k_ws_l1_dG_tc_l2<16, 8, 8, 32, SP_V, 0, 0, 0, DG, true, 4, decltype(ext_c)::value, decltype(rep_c)::value><<<x.b64, 128, 0, x.st>>>(
                                    x.Np, x.blkz, x.perm, x.Sd_tc, x.PQ1_tc, x.PQ2_tc, x.dHh, x.dsend_q, x.dsend_vz, x.dVr,
                                    x.sws, x.dXm, x.dVs, x.W, x.dGsp_f, x.dGsp_16, x.dGc0_f, x.dGc0_16);
                            };
                            if (x.ang_replay == 1) {
                                if (has_ext) go_rep(std::true_type{},  std::integral_constant<int,1>{});
                                else         go_rep(std::false_type{}, std::integral_constant<int,1>{});
                                return;
                            } else if constexpr (SP_V == 2) {
                                if (x.ang_replay == 2) {
                                    if (has_ext) go_rep(std::true_type{},  std::integral_constant<int,2>{});
                                    else         go_rep(std::false_type{}, std::integral_constant<int,2>{});
                                    return;
                                }
                            }
                        }
                    }
                    if constexpr (SP_V == 2 && C0_V == 0) {
                        if (x.W.nb == 8) {
                            if (has_ext) {
                                k_ws_l1_dG_tc_l2<decltype(c_c)::value, decltype(k2_c)::value, decltype(k3_c)::value, decltype(h_c)::value,
                                                 2, 0, 0, 0, DG, true, 8, true><<<x.b64, 128, 0, x.st>>>(
                                    x.Np, x.blkz, x.perm, x.Sd_tc, x.PQ1_tc, x.PQ2_tc, x.dHh, x.dsend_q, x.dsend_vz, x.dVr,
                                    x.sws, x.dXm, x.dVs, x.W, x.dGsp_f, x.dGsp_16, x.dGc0_f, x.dGc0_16);
                            } else {
                                k_ws_l1_dG_tc_l2<decltype(c_c)::value, decltype(k2_c)::value, decltype(k3_c)::value, decltype(h_c)::value,
                                                 2, 0, 0, 0, DG, true, 8, false><<<x.b64, 128, 0, x.st>>>(
                                    x.Np, x.blkz, x.perm, x.Sd_tc, x.PQ1_tc, x.PQ2_tc, x.dHh, x.dsend_q, x.dsend_vz, x.dVr,
                                    x.sws, x.dXm, x.dVs, x.W, x.dGsp_f, x.dGsp_16, x.dGc0_f, x.dGc0_16);
                            }
                            return;
                        }
                    }
                    if (has_ext) {
                        k_ws_l1_dG_tc_l2<decltype(c_c)::value, decltype(k2_c)::value, decltype(k3_c)::value, decltype(h_c)::value,
                                         SP_V, C0_V, 0, 0, DG, true, 4, true><<<x.b64, 128, 0, x.st>>>(
                            x.Np, x.blkz, x.perm, x.Sd_tc, x.PQ1_tc, x.PQ2_tc, x.dHh, x.dsend_q, x.dsend_vz, x.dVr,
                            x.sws, x.dXm, x.dVs, x.W, x.dGsp_f, x.dGsp_16, x.dGc0_f, x.dGc0_16);
                    } else {
                        k_ws_l1_dG_tc_l2<decltype(c_c)::value, decltype(k2_c)::value, decltype(k3_c)::value, decltype(h_c)::value,
                                         SP_V, C0_V, 0, 0, DG, true, 4, false><<<x.b64, 128, 0, x.st>>>(
                            x.Np, x.blkz, x.perm, x.Sd_tc, x.PQ1_tc, x.PQ2_tc, x.dHh, x.dsend_q, x.dsend_vz, x.dVr,
                            x.sws, x.dXm, x.dVs, x.W, x.dGsp_f, x.dGsp_16, x.dGc0_f, x.dGc0_16);
                    }
                } else if (x.Cv == 0) {
                    k_ws_l1_dG_tc_l2<decltype(c_c)::value, decltype(k2_c)::value, decltype(k3_c)::value, decltype(h_c)::value,
                                     decltype(sp_c)::value, decltype(c0_c)::value, 4, 0, DG, false><<<x.b64, 128, 0, x.st>>>(
                        x.Np, x.blkz, x.perm, x.Sd_tc, x.PQ1_tc, x.PQ2_tc, x.dHh, x.dsend_q, x.dsend_vz, x.dVr,
                        x.sws, x.dXm, x.dVs, x.W, x.dGsp_f, x.dGsp_16, x.dGc0_f, x.dGc0_16);
                } else {
                    k_ws_l1_dG_tc_l2<decltype(c_c)::value, decltype(k2_c)::value, decltype(k3_c)::value, decltype(h_c)::value,
                                     decltype(sp_c)::value, decltype(c0_c)::value, 2, 1, DG, false><<<x.b64, 128, 0, x.st>>>(
                        x.Np, x.blkz, x.perm, x.Sd_tc, x.PQ1_tc, x.PQ2_tc, x.dHh, x.dsend_q, x.dsend_vz, x.dVr,
                        x.sws, x.dXm, x.dVs, x.W, x.dGsp_f, x.dGsp_16, x.dGc0_f, x.dGc0_16);
                }
            };
            auto dis_dgtc_l0 = [&](auto c_c, auto k2_c, auto k3_c, auto h_c) {
                if (x.Sp == 0 && x.C0 == 4)      dis_dgtc(c_c, k2_c, k3_c, h_c, std::integral_constant<int,0>{}, std::integral_constant<int,4>{});
                else if (x.Sp == 3 && x.C0 == 1) dis_dgtc(c_c, k2_c, k3_c, h_c, std::integral_constant<int,3>{}, std::integral_constant<int,1>{});
                else if (x.Sp == 2 && x.C0 == 1) dis_dgtc(c_c, k2_c, k3_c, h_c, std::integral_constant<int,2>{}, std::integral_constant<int,1>{});
                else if (x.Sp == 3 && x.C0 == 0) dis_dgtc(c_c, k2_c, k3_c, h_c, std::integral_constant<int,3>{}, std::integral_constant<int,0>{});
                else if (x.Sp == 2 && x.C0 == 0) dis_dgtc(c_c, k2_c, k3_c, h_c, std::integral_constant<int,2>{}, std::integral_constant<int,0>{});
            };
            if (x.C == 16) dis_dgtc_l0(std::integral_constant<int,16>{}, std::integral_constant<int,8>{}, std::integral_constant<int,8>{}, std::integral_constant<int,32>{});
            else           dis_dgtc_l0(std::integral_constant<int,8>{},  std::integral_constant<int,4>{}, std::integral_constant<int,4>{}, std::integral_constant<int,16>{});
        } else {
            auto dis_dg_l2d = [&](auto fc_c, auto sp_c, auto c0_c) {
                if (!x.b2p)
                    k_ws_l1_dG_l2d<decltype(fc_c)::value, decltype(sp_c)::value, decltype(c0_c)::value, DG, 0, 0><<<x.b128, 128, 0, x.st>>>(x.Np, x.blkz, x.perm, x.Sd, x.dHh, x.dsend_q, x.dsend_vz, x.dVr, x.sws, x.dXm, x.dVs, x.PQ1, x.PQ2, x.W, x.dGsp_f, x.dGsp_16, x.dGc0_f, x.dGc0_16);
                else if (x.Cv == 0)
                    k_ws_l1_dG_l2d<decltype(fc_c)::value, decltype(sp_c)::value, decltype(c0_c)::value, DG, 4, 0><<<x.b128, 128, 0, x.st>>>(x.Np, x.blkz, x.perm, x.Sd, x.dHh, x.dsend_q, x.dsend_vz, x.dVr, x.sws, x.dXm, x.dVs, x.PQ1, x.PQ2, x.W, x.dGsp_f, x.dGsp_16, x.dGc0_f, x.dGc0_16);
                else
                    k_ws_l1_dG_l2d<decltype(fc_c)::value, decltype(sp_c)::value, decltype(c0_c)::value, DG, 2, 1><<<x.b128, 128, 0, x.st>>>(x.Np, x.blkz, x.perm, x.Sd, x.dHh, x.dsend_q, x.dsend_vz, x.dVr, x.sws, x.dXm, x.dVs, x.PQ1, x.PQ2, x.W, x.dGsp_f, x.dGsp_16, x.dGc0_f, x.dGc0_16);
            };
            if (x.Sp == 3 && x.C0 == 0)      dis_dg_l2d(std::integral_constant<int,3>{}, std::integral_constant<int,3>{}, std::integral_constant<int,0>{});
            else if (x.Sp == 3 && x.C0 == 1) dis_dg_l2d(std::integral_constant<int,4>{}, std::integral_constant<int,3>{}, std::integral_constant<int,1>{});
            else if (x.Sp == 2 && x.C0 == 0) dis_dg_l2d(std::integral_constant<int,2>{}, std::integral_constant<int,2>{}, std::integral_constant<int,0>{});
            else if (x.Sp == 2 && x.C0 == 1) dis_dg_l2d(std::integral_constant<int,3>{}, std::integral_constant<int,2>{}, std::integral_constant<int,1>{});
        }
    };
    if (x.dg_mode == 0)      go_dg(std::integral_constant<int,0>{});
    else if (x.dg_mode == 1) go_dg(std::integral_constant<int,1>{});
    else                     go_dg(std::integral_constant<int,2>{});
}
#endif  // PART 3

#if !defined(LOUPT_WS_PART) || LOUPT_WS_PART == 4 || LOUPT_WS_PART == 5
template <bool R2>
static inline void ws_launch_l1_bwd_impl(const WsLaunchCtx& x) {
    const float* f_init_l1 = (x.two_l || x.b2p || x.b2r) ? nullptr : x.Fzs;
    const bool pr = (x.W.l1_pair_rtab && x.W.nb == 4);
    auto go_l1b = [&](auto dg_c) {
        constexpr int DG = decltype(dg_c)::value;
        if (x.L == 1) {
            const bool fuse_v = ws_fuse_l1v_bwd(x);
            auto go_l1b_1 = [&](auto sp_c, auto c0_c, auto hd_c) {
                constexpr int SP_V = decltype(sp_c)::value, C0_V = decltype(c0_c)::value;
                constexpr bool HD_V = decltype(hd_c)::value;
                auto go_qv = [&](auto qd_c, auto l0v_c) {
                    if (pr) {
                        k_ws_l1_bwd<SP_V, C0_V, DG, HD_V, R2, decltype(qd_c)::value, decltype(l0v_c)::value, false, true><<<x.b128, 128, 0, x.st>>>(
                            x.Np, x.blkz, x.perm, x.wo1, x.v1, x.s0, x.sp0, x.dGsp_f, x.dGsp_16, x.dGc0_f, x.dGc0_16,
                            x.W, f_init_l1, x.Fs, x.dS0, x.dSP0, x.dSP0_16);
                    } else {
                        k_ws_l1_bwd<SP_V, C0_V, DG, HD_V, R2, decltype(qd_c)::value, decltype(l0v_c)::value, false, false><<<x.b128, 128, 0, x.st>>>(
                            x.Np, x.blkz, x.perm, x.wo1, x.v1, x.s0, x.sp0, x.dGsp_f, x.dGsp_16, x.dGc0_f, x.dGc0_16,
                            x.W, f_init_l1, x.Fs, x.dS0, x.dSP0, x.dSP0_16);
                    }
                };
                if constexpr (C0_V == 1 && !HD_V) {
                    if (x.l0quad && fuse_v)       go_qv(std::true_type{},  std::true_type{});
                    else if (x.l0quad && !fuse_v) go_qv(std::true_type{},  std::false_type{});
                    else if (fuse_v)              go_qv(std::false_type{}, std::true_type{});
                    else                          go_qv(std::false_type{}, std::false_type{});
                } else if constexpr (C0_V == 1) {
                    if (x.l0quad) go_qv(std::true_type{},  std::false_type{});
                    else          go_qv(std::false_type{}, std::false_type{});
                } else {
                    if (x.md.on && !x.do_sep_tail) {
                        const float* fi_md = (x.two_l || x.b2p || x.b2r) ? nullptr : (x.has_sw ? x.Fzs : nullptr);
                        float* f_md = (x.two_l || x.b2p || x.b2r) ? x.Fs : nullptr;
                        if (pr) {
                            k_ws_l1_bwd<SP_V, 0, DG, false, R2, false, false, true, true><<<x.b128, 128, 0, x.st>>>(
                                x.Np, x.blkz, x.perm, x.wo1, x.v1, x.s0, x.sp0, x.dGsp_f, x.dGsp_16, x.dGc0_f, x.dGc0_16,
                                x.W, fi_md, f_md, x.dS0, x.dSP0, x.dSP0_16, x.md);
                        } else {
                            k_ws_l1_bwd<SP_V, 0, DG, false, R2, false, false, true, false><<<x.b128, 128, 0, x.st>>>(
                                x.Np, x.blkz, x.perm, x.wo1, x.v1, x.s0, x.sp0, x.dGsp_f, x.dGsp_16, x.dGc0_f, x.dGc0_16,
                                x.W, fi_md, f_md, x.dS0, x.dSP0, x.dSP0_16, x.md);
                        }
                    } else {
                        go_qv(std::false_type{}, std::false_type{});
                    }
                }
            };
            if (x.Sp == 3 && x.C0 == 0)                  go_l1b_1(std::integral_constant<int,3>{}, std::integral_constant<int,0>{}, std::false_type{});
            else if (x.Sp == 3 && x.C0 == 1 && !x.l0dir) go_l1b_1(std::integral_constant<int,3>{}, std::integral_constant<int,1>{}, std::false_type{});
            else if (x.Sp == 3 && x.C0 == 1 && x.l0dir)  go_l1b_1(std::integral_constant<int,3>{}, std::integral_constant<int,1>{}, std::true_type{});
            else if (x.Sp == 2 && x.C0 == 0)             go_l1b_1(std::integral_constant<int,2>{}, std::integral_constant<int,0>{}, std::false_type{});
            else if (x.Sp == 2 && x.C0 == 1 && !x.l0dir) go_l1b_1(std::integral_constant<int,2>{}, std::integral_constant<int,1>{}, std::false_type{});
            else if (x.Sp == 2 && x.C0 == 1 && x.l0dir)  go_l1b_1(std::integral_constant<int,2>{}, std::integral_constant<int,1>{}, std::true_type{});
            else if (x.Sp == 0 && x.C0 == 4 && !x.l0dir) go_l1b_1(std::integral_constant<int,0>{}, std::integral_constant<int,4>{}, std::false_type{});
            else if (x.Sp == 0 && x.C0 == 4 && x.l0dir)  go_l1b_1(std::integral_constant<int,0>{}, std::integral_constant<int,4>{}, std::true_type{});
        } else if (x.Sp == 0 && x.C0 == 4) {
            if (!x.l0dir) {
                if (pr) k_ws_l1_bwd_l2_c04<false, DG, R2, true> <<<x.b128, 128, 0, x.st>>>(x.Np, x.perm, x.wo1, x.v1, x.s0, x.sp0, x.dGc0_f, x.dGc0_16, x.W, f_init_l1, x.Fs, x.dS0, x.dSP0, x.dSP0_16);
                else    k_ws_l1_bwd_l2_c04<false, DG, R2, false><<<x.b128, 128, 0, x.st>>>(x.Np, x.perm, x.wo1, x.v1, x.s0, x.sp0, x.dGc0_f, x.dGc0_16, x.W, f_init_l1, x.Fs, x.dS0, x.dSP0, x.dSP0_16);
            } else if (DG > 0 && x.use_sgi) {
                auto fn = pr ? k_ws_l1_bwd_l2_c04_sgi<R2, true> : k_ws_l1_bwd_l2_c04_sgi<R2, false>;
                if (x.first_run) ws_set_carve(x, (const void*)fn);
                fn<<<x.b64, 64, 0, x.st>>>(x.Np, x.perm, x.wo1, x.v1, x.sp0, x.dGc0_16, x.W, f_init_l1, x.Fs, x.dSP0_16);
            } else {
                if (pr) k_ws_l1_bwd_l2_c04<true,  DG, R2, true> <<<x.b128, 128, 0, x.st>>>(x.Np, x.perm, x.wo1, x.v1, x.s0, x.sp0, x.dGc0_f, x.dGc0_16, x.W, f_init_l1, x.Fs, x.dS0, x.dSP0, x.dSP0_16);
                else    k_ws_l1_bwd_l2_c04<true,  DG, R2, false><<<x.b128, 128, 0, x.st>>>(x.Np, x.perm, x.wo1, x.v1, x.s0, x.sp0, x.dGc0_f, x.dGc0_16, x.W, f_init_l1, x.Fs, x.dS0, x.dSP0, x.dSP0_16);
            }
        } else {
            auto dis_l1b_l2 = [&](auto dgb_c) {
                constexpr int DGB = decltype(dgb_c)::value;
                auto launch_b = [&](auto sp_c, auto c0_c, auto hd_c) {
                    constexpr int SP_V = decltype(sp_c)::value, C0_V = decltype(c0_c)::value;
                    constexpr bool HD_V = decltype(hd_c)::value;
                    auto go_q = [&](auto qd_c) {
                        constexpr bool HQ = decltype(qd_c)::value;
                        if constexpr (DGB == 1) {
                            if (x.use_hfma2) {
                                auto fn = pr ? k_ws_l1_bwd_l2<SP_V, C0_V, 1, R2, HD_V, true, HQ, false, 4, true>
                                             : k_ws_l1_bwd_l2<SP_V, C0_V, 1, R2, HD_V, true, HQ, false, 4, false>;
                                if constexpr (C0_V == 1) { if (x.first_run) ws_set_carve(x, (const void*)fn); }
                                fn<<<x.b128, 128, 0, x.st>>>(x.Np, x.blkz, x.perm, x.wo1, x.v1, x.s0, x.sp0, x.dGsp_f, x.dGsp_16, x.dGc0_f, x.dGc0_16, x.W, f_init_l1, x.Fs, x.dS0, x.dSP0, x.dSP0_16, WsMdFuse{});
                                return;
                            }
                        }
                        auto fn = pr ? k_ws_l1_bwd_l2<SP_V, C0_V, DGB, R2, HD_V, false, HQ, false, 4, true>
                                     : k_ws_l1_bwd_l2<SP_V, C0_V, DGB, R2, HD_V, false, HQ, false, 4, false>;
                        if constexpr (C0_V == 1 && DGB > 0) { if (x.first_run) ws_set_carve(x, (const void*)fn); }
                        fn<<<x.b128, 128, 0, x.st>>>(x.Np, x.blkz, x.perm, x.wo1, x.v1, x.s0, x.sp0, x.dGsp_f, x.dGsp_16, x.dGc0_f, x.dGc0_16, x.W, f_init_l1, x.Fs, x.dS0, x.dSP0, x.dSP0_16, WsMdFuse{});
                    };
                    if constexpr (C0_V == 1) {
                        if (x.l0quad) go_q(std::true_type{});
                        else          go_q(std::false_type{});
                    } else {
                        if constexpr (!R2 && SP_V == 2) {
                            if (x.W.nb == 8) {
                                constexpr int DGN8 = (DG == 2) ? 2 : DGB;
                                if (x.md.on && !x.do_sep_tail) {
                                    const float* fi_md = (x.two_l || x.b2p || x.b2r) ? nullptr : (x.has_sw ? x.Fzs : nullptr);
                                    float* f_md = (x.two_l || x.b2p || x.b2r) ? x.Fs : nullptr;
                                    auto fn8 = k_ws_l1_bwd_l2<2, 0, DGN8, false, false, false, false, true, 8>;
                                    if (x.first_run) ws_set_carve(x, (const void*)fn8);
                                    fn8<<<x.b128, 128, 0, x.st>>>(
                                        x.Np, x.blkz, x.perm, x.wo1, x.v1, x.s0, x.sp0, x.dGsp_f, x.dGsp_16, x.dGc0_f, x.dGc0_16,
                                        x.W, fi_md, f_md, x.dS0, x.dSP0, x.dSP0_16, x.md);
                                } else {
                                    auto fn8 = k_ws_l1_bwd_l2<2, 0, DGN8, false, false, false, false, false, 8>;
                                    if (x.first_run) ws_set_carve(x, (const void*)fn8);
                                    fn8<<<x.b128, 128, 0, x.st>>>(
                                        x.Np, x.blkz, x.perm, x.wo1, x.v1, x.s0, x.sp0, x.dGsp_f, x.dGsp_16, x.dGc0_f, x.dGc0_16,
                                        x.W, f_init_l1, x.Fs, x.dS0, x.dSP0, x.dSP0_16, WsMdFuse{});
                                }
                                return;
                            }
                        }
                        if (x.md.on && !x.do_sep_tail) {
                            const float* fi_md = (x.two_l || x.b2p || x.b2r) ? nullptr : (x.has_sw ? x.Fzs : nullptr);
                            float* f_md = (x.two_l || x.b2p || x.b2r) ? x.Fs : nullptr;
                            if constexpr (DGB == 1) {
                                if (x.use_hfma2) {
                                    if (pr) {
                                        k_ws_l1_bwd_l2<SP_V, 0, 1, R2, false, true, false, true, 4, true><<<x.b128, 128, 0, x.st>>>(
                                            x.Np, x.blkz, x.perm, x.wo1, x.v1, x.s0, x.sp0, x.dGsp_f, x.dGsp_16, x.dGc0_f, x.dGc0_16,
                                            x.W, fi_md, f_md, x.dS0, x.dSP0, x.dSP0_16, x.md);
                                    } else {
                                        k_ws_l1_bwd_l2<SP_V, 0, 1, R2, false, true, false, true, 4, false><<<x.b128, 128, 0, x.st>>>(
                                            x.Np, x.blkz, x.perm, x.wo1, x.v1, x.s0, x.sp0, x.dGsp_f, x.dGsp_16, x.dGc0_f, x.dGc0_16,
                                            x.W, fi_md, f_md, x.dS0, x.dSP0, x.dSP0_16, x.md);
                                    }
                                    return;
                                }
                            }
                            if (pr) {
                                k_ws_l1_bwd_l2<SP_V, 0, DGB, R2, false, false, false, true, 4, true><<<x.b128, 128, 0, x.st>>>(
                                    x.Np, x.blkz, x.perm, x.wo1, x.v1, x.s0, x.sp0, x.dGsp_f, x.dGsp_16, x.dGc0_f, x.dGc0_16,
                                    x.W, fi_md, f_md, x.dS0, x.dSP0, x.dSP0_16, x.md);
                            } else {
                                k_ws_l1_bwd_l2<SP_V, 0, DGB, R2, false, false, false, true, 4, false><<<x.b128, 128, 0, x.st>>>(
                                    x.Np, x.blkz, x.perm, x.wo1, x.v1, x.s0, x.sp0, x.dGsp_f, x.dGsp_16, x.dGc0_f, x.dGc0_16,
                                    x.W, fi_md, f_md, x.dS0, x.dSP0, x.dSP0_16, x.md);
                            }
                        } else {
                            go_q(std::false_type{});
                        }
                    }
                };
                if (x.Sp == 3 && x.C0 == 0)                  launch_b(std::integral_constant<int,3>{}, std::integral_constant<int,0>{}, std::false_type{});
                else if (x.Sp == 3 && x.C0 == 1 && !x.l0dir) launch_b(std::integral_constant<int,3>{}, std::integral_constant<int,1>{}, std::false_type{});
                else if (x.Sp == 3 && x.C0 == 1 && x.l0dir)  launch_b(std::integral_constant<int,3>{}, std::integral_constant<int,1>{}, std::true_type{});
                else if (x.Sp == 2 && x.C0 == 0)             launch_b(std::integral_constant<int,2>{}, std::integral_constant<int,0>{}, std::false_type{});
                else if (x.Sp == 2 && x.C0 == 1 && !x.l0dir) launch_b(std::integral_constant<int,2>{}, std::integral_constant<int,1>{}, std::false_type{});
                else if (x.Sp == 2 && x.C0 == 1 && x.l0dir)  launch_b(std::integral_constant<int,2>{}, std::integral_constant<int,1>{}, std::true_type{});
            };
            if (x.ok_l2_c4 && DG > 0) dis_l1b_l2(std::integral_constant<int,1>{});
            else                      dis_l1b_l2(std::integral_constant<int,DG>{});
        }
    };
    if (x.dg_mode == 0)      go_l1b(std::integral_constant<int,0>{});
    else if (x.dg_mode == 1) go_l1b(std::integral_constant<int,1>{});
    else                     go_l1b(std::integral_constant<int,2>{});
}
#endif

#if !defined(LOUPT_WS_PART) || LOUPT_WS_PART == 4
void ws_launch_l1_bwd_r2(const WsLaunchCtx& x) { ws_launch_l1_bwd_impl<true>(x); }
#endif

#if !defined(LOUPT_WS_PART) || LOUPT_WS_PART == 5
void ws_launch_l1_bwd_r1(const WsLaunchCtx& x) { ws_launch_l1_bwd_impl<false>(x); }
#endif

#if !defined(LOUPT_WS_PART) || LOUPT_WS_PART == 6
void ws_launch_l2_fwd(const WsLaunchCtx& x) {
    if (x.W.l1_eqgate) {
        if (x.L == 2 && x.H == 32)      k_ws_eqgate_fwd<32, true> <<<x.b64, 64, 0, x.st>>>(x.Np, x.blkz, x.perm, x.Hh, x.W, x.send_q, x.send_vz, x.Vr);
        else if (x.L == 2 && x.H == 16) k_ws_eqgate_fwd<16, true> <<<x.b64, 64, 0, x.st>>>(x.Np, x.blkz, x.perm, x.Hh, x.W, x.send_q, x.send_vz, x.Vr);
        else if (x.H == 32)             k_ws_eqgate_fwd<32, false><<<x.b64, 64, 0, x.st>>>(x.Np, x.blkz, x.perm, x.Hh, x.W, x.send_q, x.send_vz, x.Vr);
        else                            k_ws_eqgate_fwd<16, false><<<x.b64, 64, 0, x.st>>>(x.Np, x.blkz, x.perm, x.Hh, x.W, x.send_q, x.send_vz, x.Vr);
    }
    if (x.two_l) {
        float* eg_a3 = x.fuse_eg ? x.Eg : nullptr;
        auto go_a3f = [&](auto r2_c, auto h2_c, auto a3h_c) {
            constexpr bool R2 = decltype(r2_c)::value;
            constexpr int H2T = decltype(h2_c)::value;
            constexpr bool A3H = decltype(a3h_c)::value;
            if (x.b2v_tl) {
                auto dis_tl = [&](auto cv_c) {
                    constexpr int CVV = decltype(cv_c)::value;
                    if constexpr (CVV == 1) {
                        if (x.W.l2_rv_on || x.W.l2_skip) {
                            if (x.H == 32) k_ws_a3_fwd<32, H2T, 1, R2, A3H, true, 1, true><<<x.b128, 128, 0, x.st>>>(x.Np, x.blkz, x.perm, x.wo2, x.v2, x.send_q, x.send_vz, x.Vr, x.Hh, x.sws, x.ezs, x.e0z, x.W, x.Eml, eg_a3, x.dM_ab, x.dM_z, x.dM32, x.dHh, x.dVr);
                            else           k_ws_a3_fwd<16, H2T, 1, R2, A3H, true, 1, true><<<x.b128, 128, 0, x.st>>>(x.Np, x.blkz, x.perm, x.wo2, x.v2, x.send_q, x.send_vz, x.Vr, x.Hh, x.sws, x.ezs, x.e0z, x.W, x.Eml, eg_a3, x.dM_ab, x.dM_z, x.dM32, x.dHh, x.dVr);
                            return;
                        }
                    }
                    if (x.H == 32) k_ws_a3_fwd<32, H2T, 1, R2, A3H, true, CVV><<<x.b128, 128, 0, x.st>>>(x.Np, x.blkz, x.perm, x.wo2, x.v2, x.send_q, x.send_vz, x.Vr, x.Hh, x.sws, x.ezs, x.e0z, x.W, x.Eml, eg_a3, x.dM_ab, x.dM_z, x.dM32, x.dHh, x.dVr);
                    else           k_ws_a3_fwd<16, H2T, 1, R2, A3H, true, CVV><<<x.b128, 128, 0, x.st>>>(x.Np, x.blkz, x.perm, x.wo2, x.v2, x.send_q, x.send_vz, x.Vr, x.Hh, x.sws, x.ezs, x.e0z, x.W, x.Eml, eg_a3, x.dM_ab, x.dM_z, x.dM32, x.dHh, x.dVr);
                };
                if (x.Cv == 1) dis_tl(std::integral_constant<int,1>{});
                else           dis_tl(std::integral_constant<int,2>{});
            } else if (x.H == 32 && x.dm_fp16)  k_ws_a3_fwd<32, H2T, 1, R2, A3H><<<x.b128, 128, 0, x.st>>>(x.Np, x.blkz, x.perm, x.wo2, x.v2, x.send_q, x.send_vz, x.Vr, x.Hh, x.sws, x.ezs, x.e0z, x.W, x.Eml, eg_a3, x.dM_ab, x.dM_z, x.dM32, x.dHh, x.dVr);
            else if (x.H == 32 && !x.dm_fp16)   k_ws_a3_fwd<32, H2T, 0, R2, false><<<x.b128, 128, 0, x.st>>>(x.Np, x.blkz, x.perm, x.wo2, x.v2, x.send_q, x.send_vz, x.Vr, x.Hh, x.sws, x.ezs, x.e0z, x.W, x.Eml, eg_a3, x.dM_ab, x.dM_z, x.dM32, x.dHh, x.dVr);
            else if (x.H == 16 && x.dm_fp16)    k_ws_a3_fwd<16, H2T, 1, R2, A3H><<<x.b128, 128, 0, x.st>>>(x.Np, x.blkz, x.perm, x.wo2, x.v2, x.send_q, x.send_vz, x.Vr, x.Hh, x.sws, x.ezs, x.e0z, x.W, x.Eml, eg_a3, x.dM_ab, x.dM_z, x.dM32, x.dHh, x.dVr);
            else                                k_ws_a3_fwd<16, H2T, 0, R2, false><<<x.b128, 128, 0, x.st>>>(x.Np, x.blkz, x.perm, x.wo2, x.v2, x.send_q, x.send_vz, x.Vr, x.Hh, x.sws, x.ezs, x.e0z, x.W, x.Eml, eg_a3, x.dM_ab, x.dM_z, x.dM32, x.dHh, x.dVr);
        };
        auto call_a3f = [&](auto r2_c) {
            if (x.H2 == 16 && x.a3_h2) go_a3f(r2_c, std::integral_constant<int,16>{}, std::true_type{});
            else if (x.H2 == 16)       go_a3f(r2_c, std::integral_constant<int,16>{}, std::false_type{});
            else if (x.a3_h2)          go_a3f(r2_c, std::integral_constant<int,8>{},  std::true_type{});
            else                       go_a3f(r2_c, std::integral_constant<int,8>{},  std::false_type{});
        };
        if (x.W.basis_r2) call_a3f(std::true_type{});
        else              call_a3f(std::false_type{});
    } else if (x.b2p) {
        float* eg_b2p = x.fuse_eg ? x.Eg : nullptr;
        auto dis_b2p = [&](auto sw_c) {
            constexpr bool HSW = decltype(sw_c)::value;
            if (x.b2p_f16) {
                auto go_b2p16 = [&](auto ft_c, auto st_c) {
                    constexpr bool FT = decltype(ft_c)::value;
                    constexpr int ST = decltype(st_c)::value;
                    if (x.Cm == 1 && x.Cv == 0)
                        k_ws_b2p_lpa8_f16<1, 0, 128, HSW, false, FT, ST><<<x.b32, 256, 0, x.st>>>(x.Np, x.blkz, x.perm, x.b2p_row, x.b2p_il, x.W.pos_s, x.W.sh, x.W.b2ptab16_01, x.W.b2ptab16_23, x.W.b2ptab16_4, x.W.ttab16_128, x.W.b2p_rc2, x.W.b2p_idu, x.xm, x.vs, x.b2p16, x.sws, x.ezs, x.e0z, x.Fzs, x.Eml, x.et, eg_b2p, x.dXm, x.dVs, x.Fs, x.W.sto_cap, x.W.sto_cap_w);
                    else if (x.Cm == 2 && x.Cv == 0)
                        k_ws_b2p_lpa8_f16<2, 0, 128, HSW, false, FT, ST><<<x.b32, 256, 0, x.st>>>(x.Np, x.blkz, x.perm, x.b2p_row, x.b2p_il, x.W.pos_s, x.W.sh, x.W.b2ptab16_01, x.W.b2ptab16_23, x.W.b2ptab16_4, x.W.ttab16_128, x.W.b2p_rc2, x.W.b2p_idu, x.xm, x.vs, x.b2p16, x.sws, x.ezs, x.e0z, x.Fzs, x.Eml, x.et, eg_b2p, x.dXm, x.dVs, x.Fs, x.W.sto_cap, x.W.sto_cap_w);
                    else if (x.Cm == 4 && x.Cv == 0)
                        k_ws_b2p_lpa8_f16<4, 0, 128, HSW, false, FT, ST><<<x.b32, 256, 0, x.st>>>(x.Np, x.blkz, x.perm, x.b2p_row, x.b2p_il, x.W.pos_s, x.W.sh, x.W.b2ptab16_01, x.W.b2ptab16_23, x.W.b2ptab16_4, x.W.ttab16_128, x.W.b2p_rc2, x.W.b2p_idu, x.xm, x.vs, x.b2p16, x.sws, x.ezs, x.e0z, x.Fzs, x.Eml, x.et, eg_b2p, x.dXm, x.dVs, x.Fs, x.W.sto_cap, x.W.sto_cap_w);
                    else if (x.b2p16)
                        k_ws_b2p_lpa8_f16<2, 1, 128, HSW, true,  FT, ST><<<x.b32, 256, 0, x.st>>>(x.Np, x.blkz, x.perm, x.b2p_row, x.b2p_il, x.W.pos_s, x.W.sh, x.W.b2ptab16_01, x.W.b2ptab16_23, x.W.b2ptab16_4, x.W.ttab16_128, x.W.b2p_rc2, x.W.b2p_idu, x.xm, x.vs, x.b2p16, x.sws, x.ezs, x.e0z, x.Fzs, x.Eml, x.et, eg_b2p, x.dXm, x.dVs, x.Fs, x.W.sto_cap, x.W.sto_cap_w);
                    else
                        k_ws_b2p_lpa8_f16<2, 1, 128, HSW, false, FT, ST><<<x.b32, 256, 0, x.st>>>(x.Np, x.blkz, x.perm, x.b2p_row, x.b2p_il, x.W.pos_s, x.W.sh, x.W.b2ptab16_01, x.W.b2ptab16_23, x.W.b2ptab16_4, x.W.ttab16_128, x.W.b2p_rc2, x.W.b2p_idu, x.xm, x.vs, x.b2p16, x.sws, x.ezs, x.e0z, x.Fzs, x.Eml, x.et, eg_b2p, x.dXm, x.dVs, x.Fs, x.W.sto_cap, x.W.sto_cap_w);
                };
                if (x.b2p_fuse_tail && x.S == 3)      go_b2p16(std::true_type{},  std::integral_constant<int,3>{});
                else if (x.b2p_fuse_tail && x.S == 2) go_b2p16(std::true_type{},  std::integral_constant<int,2>{});
                else                                  go_b2p16(std::false_type{}, std::integral_constant<int,3>{});
            } else {
                if (x.Cm == 1 && x.Cv == 0)
                    k_ws_b2p_lpa8<1, 0, 128, HSW, false><<<x.b32, 256, 0, x.st>>>(x.Np, x.blkz, x.perm, x.b2p_row, x.b2p_il, x.W.pos_s, x.W.sh, x.W.b2ptab, x.W.b2p_rc2, x.W.b2p_idu, x.W.scale, x.xm, x.vs, x.b2p16, x.sws, x.ezs, x.e0z, x.Fzs, x.Eml, eg_b2p, x.dXm, x.dVs, x.Fs, x.W.sto_cap, x.W.sto_cap_w);
                else if (x.Cm == 2 && x.Cv == 0)
                    k_ws_b2p_lpa8<2, 0, 128, HSW, false><<<x.b32, 256, 0, x.st>>>(x.Np, x.blkz, x.perm, x.b2p_row, x.b2p_il, x.W.pos_s, x.W.sh, x.W.b2ptab, x.W.b2p_rc2, x.W.b2p_idu, x.W.scale, x.xm, x.vs, x.b2p16, x.sws, x.ezs, x.e0z, x.Fzs, x.Eml, eg_b2p, x.dXm, x.dVs, x.Fs, x.W.sto_cap, x.W.sto_cap_w);
                else if (x.Cm == 4 && x.Cv == 0)
                    k_ws_b2p_lpa8<4, 0, 128, HSW, false><<<x.b32, 256, 0, x.st>>>(x.Np, x.blkz, x.perm, x.b2p_row, x.b2p_il, x.W.pos_s, x.W.sh, x.W.b2ptab, x.W.b2p_rc2, x.W.b2p_idu, x.W.scale, x.xm, x.vs, x.b2p16, x.sws, x.ezs, x.e0z, x.Fzs, x.Eml, eg_b2p, x.dXm, x.dVs, x.Fs, x.W.sto_cap, x.W.sto_cap_w);
                else if (x.b2p16)
                    k_ws_b2p_lpa8<2, 1, 128, HSW, true> <<<x.b32, 256, 0, x.st>>>(x.Np, x.blkz, x.perm, x.b2p_row, x.b2p_il, x.W.pos_s, x.W.sh, x.W.b2ptab, x.W.b2p_rc2, x.W.b2p_idu, x.W.scale, x.xm, x.vs, x.b2p16, x.sws, x.ezs, x.e0z, x.Fzs, x.Eml, eg_b2p, x.dXm, x.dVs, x.Fs, x.W.sto_cap, x.W.sto_cap_w);
                else
                    k_ws_b2p_lpa8<2, 1, 128, HSW, false><<<x.b32, 256, 0, x.st>>>(x.Np, x.blkz, x.perm, x.b2p_row, x.b2p_il, x.W.pos_s, x.W.sh, x.W.b2ptab, x.W.b2p_rc2, x.W.b2p_idu, x.W.scale, x.xm, x.vs, x.b2p16, x.sws, x.ezs, x.e0z, x.Fzs, x.Eml, eg_b2p, x.dXm, x.dVs, x.Fs, x.W.sto_cap, x.W.sto_cap_w);
            }
        };
        if (x.has_sw) dis_b2p(std::true_type{});
        else          dis_b2p(std::false_type{});
    } else if (x.b2r) {
        float* eg_b2r = x.fuse_eg ? x.Eg : nullptr;
        const int efg_ct = (x.Cq == 0 && x.b2r_efg > 0) ? ((x.b2r_efg == 2) ? x.Cm : x.Cv) : 0;
        auto dis_b2r_g = [&](auto cm_c, auto cv_c, auto sp_c, auto cq_c, auto st_c, auto dq_c, auto efg_c) {
            constexpr int CMV = decltype(cm_c)::value, CVV = decltype(cv_c)::value;
            constexpr bool SPB = decltype(sp_c)::value, DQB = decltype(dq_c)::value;
            constexpr int CQV = decltype(cq_c)::value, STV = decltype(st_c)::value, EFGV = decltype(efg_c)::value;
            const bool rel_s21 = (x.b2r_iter == 2 && CMV == 2 && CVV == 1 && CQV == 1);
            float4* gf_out = rel_s21 ? x.b2r_f0 : x.b2r_f;
            k_ws_b2r_gather_f16<CMV, CVV, 128, SPB, CQV, STV, DQB, EFGV><<<x.b32, 256, 0, x.st>>>(
                x.Np, x.blkz, x.perm, x.b2p_row, x.b2p_il, x.W.pos_s, x.W.sh, x.send_q, x.send_vz, x.W.b2r_sendQ, x.W, gf_out, x.b2r_near);
            if constexpr (CMV == 2 && CVV == 1) {
                if (x.b2r_near) {
                    k_ws_b2r_gather_far_s2_f16<CQV, SPB, STV><<<x.b32, 256, 0, x.st>>>(
                        x.Np, x.blkz, x.perm, x.b2p_row, x.b2r_near, x.b2p_il, x.W.pos_s, x.W.sh, x.send_q, x.W, gf_out);
                }
            }
            if constexpr (CMV == 2 && CVV == 1 && CQV == 1) {
                if (rel_s21) {
                    const int nblk = (x.Np + 255) / 256;
                    if (x.b2r_cv_rel > 0) {
                        k_ws_b2r_relay_fwd_s21<1><<<nblk, 256, 0, x.st>>>(x.Np, x.perm, x.zs, x.b2r_f0, x.W, x.send_q1, nullptr);
                        k_ws_b2r_gather_f16<2, 1, 128, SPB, 0, STV, false, 0><<<x.b32, 256, 0, x.st>>>(
                            x.Np, x.blkz, x.perm, x.b2p_row, x.b2p_il, x.W.pos_s, x.W.sh, x.send_q1, x.send_vz, nullptr, x.W, x.b2r_f1, x.b2r_near);
                        if (x.b2r_near) {
                            k_ws_b2r_gather_far_s2_f16<0, SPB, STV><<<x.b32, 256, 0, x.st>>>(
                                x.Np, x.blkz, x.perm, x.b2p_row, x.b2r_near, x.b2p_il, x.W.pos_s, x.W.sh, x.send_q1, x.W, x.b2r_f1);
                        }
                        k_ws_b2r_add_f1_s21<<<nblk, 256, 0, x.st>>>(x.Np, x.b2r_f0, x.b2r_f1, x.b2r_f);
                    } else {
                        k_ws_b2r_relay_fwd_s21<0><<<nblk, 256, 0, x.st>>>(x.Np, x.perm, x.zs, x.b2r_f0, x.W, x.send_q1, x.b2r_f);
                        k_ws_b2r_gather_far_s2_f16<0, SPB, STV><<<x.b32, 256, 0, x.st>>>(
                            x.Np, x.blkz, x.perm, x.b2p_row, nullptr, x.b2p_il, x.W.pos_s, x.W.sh, x.send_q1, x.W, x.b2r_f);
                    }
                }
            }
        };
        auto dis_b2r_a = [&](auto cm_c, auto cv_c, auto h_c, auto h2_c, auto sw_c, auto xb_c, auto cq_c, auto dq_c, auto vr_c, auto ext_c, auto efg_c) {
            k_ws_b2r_atom_f16<decltype(cm_c)::value, decltype(cv_c)::value, decltype(h_c)::value, decltype(h2_c)::value,
                              decltype(sw_c)::value, decltype(xb_c)::value, decltype(cq_c)::value,
                              decltype(dq_c)::value, decltype(vr_c)::value, decltype(ext_c)::value, decltype(efg_c)::value><<<x.b128, 128, 0, x.st>>>(
                x.Np, x.blkz, x.perm, x.b2r_f, x.send_q, x.send_vz, x.W.b2r_sendQ, x.Vr, x.Hh,
                x.sws, x.ezs, x.e0z, x.W, x.Eml, eg_b2r, x.dHh, x.rbar_q, x.rbar_z, x.dsend_dir, x.dVr);
        };
        auto dis_b2r_pair = [&](auto cm_c, auto cv_c, auto cq_c) {
            constexpr int CMV = decltype(cm_c)::value, CVV = decltype(cv_c)::value, CQV = decltype(cq_c)::value;
            constexpr bool CAN_EXT = (CMV == 2 && CVV == 1) || (CMV == 4 && CVV == 2);
            constexpr bool CAN_NEW_EFG = (CMV == 2 && CVV == 2 && CQV == 0) || (CMV == 4 && CVV == 1 && CQV == 0);
            constexpr int  NEW_EFG = (CMV == 2) ? 2 : 1;
            auto go_g_dq = [&](auto sp_c, auto st_c) {
                if constexpr (CAN_EXT && CQV == 1) {
                    if (x.b2r_dq) dis_b2r_g(cm_c, cv_c, sp_c, cq_c, st_c, std::true_type{},  std::integral_constant<int,0>{});
                    else          dis_b2r_g(cm_c, cv_c, sp_c, cq_c, st_c, std::false_type{}, std::integral_constant<int,0>{});
                } else if constexpr (CAN_EXT && CQV == 0) {
                    if (efg_ct == 2)      dis_b2r_g(cm_c, cv_c, sp_c, cq_c, st_c, std::false_type{}, std::integral_constant<int,2>{});
                    else if constexpr (CMV == 2) {
                        if (efg_ct == 1)  dis_b2r_g(cm_c, cv_c, sp_c, cq_c, st_c, std::false_type{}, std::integral_constant<int,1>{});
                        else              dis_b2r_g(cm_c, cv_c, sp_c, cq_c, st_c, std::false_type{}, std::integral_constant<int,0>{});
                    } else                dis_b2r_g(cm_c, cv_c, sp_c, cq_c, st_c, std::false_type{}, std::integral_constant<int,0>{});
                } else if constexpr (CAN_NEW_EFG) {
                    dis_b2r_g(cm_c, cv_c, sp_c, cq_c, st_c, std::false_type{}, std::integral_constant<int,NEW_EFG>{});
                } else {
                    dis_b2r_g(cm_c, cv_c, sp_c, cq_c, st_c, std::false_type{}, std::integral_constant<int,0>{});
                }
            };
            if constexpr (CAN_EXT || CAN_NEW_EFG) {
                if (x.b2r_sp > 0 && x.S == 2)      go_g_dq(std::true_type{},  std::integral_constant<int,2>{});
                else if (x.b2r_sp > 0 && x.S == 3) go_g_dq(std::true_type{},  std::integral_constant<int,3>{});
                else                               go_g_dq(std::false_type{}, std::integral_constant<int,3>{});
            } else {
                dis_b2r_g(cm_c, cv_c, std::false_type{}, std::integral_constant<int,0>{}, std::integral_constant<int,3>{}, std::false_type{}, std::integral_constant<int,0>{});
            }
            const bool use_ext_rx = (x.W.l2_rv_on || x.W.l2_rq_on || x.W.l2_skip || efg_ct > 0 || x.b2r_t3);
            auto go_vr = [&](auto h_c, auto h2_c, auto sw_c, auto xb_c, auto dq_c) {
                if constexpr (CAN_NEW_EFG) {
                    if constexpr (decltype(xb_c)::value && (decltype(h2_c)::value == 0 || decltype(h2_c)::value == 16 || decltype(h2_c)::value == 32)) {
                        dis_b2r_a(cm_c, cv_c, h_c, h2_c, sw_c, xb_c, cq_c, std::false_type{}, std::false_type{}, std::true_type{}, std::integral_constant<int,NEW_EFG>{});
                    }
                } else if constexpr (CAN_EXT) {
                    if constexpr (decltype(xb_c)::value && (decltype(h2_c)::value == 0 || decltype(h2_c)::value == 16 || decltype(h2_c)::value == 32)) {
                        if (use_ext_rx) {
                            if constexpr (CQV == 0 && !decltype(dq_c)::value) {
                                if (efg_ct == 2) {
                                    dis_b2r_a(cm_c, cv_c, h_c, h2_c, sw_c, xb_c, cq_c, dq_c, std::false_type{}, std::true_type{}, std::integral_constant<int,2>{});
                                    return;
                                } else if constexpr (CMV == 2) {
                                    if (efg_ct == 1) {
                                        dis_b2r_a(cm_c, cv_c, h_c, h2_c, sw_c, xb_c, cq_c, dq_c, std::false_type{}, std::true_type{}, std::integral_constant<int,1>{});
                                        return;
                                    }
                                }
                            }
                            dis_b2r_a(cm_c, cv_c, h_c, h2_c, sw_c, xb_c, cq_c, dq_c, std::false_type{}, std::true_type{}, std::integral_constant<int,0>{});
                            return;
                        }
                    }
                    if constexpr (decltype(h2_c)::value != 32) {
                        if (x.b2r_vr) dis_b2r_a(cm_c, cv_c, h_c, h2_c, sw_c, xb_c, cq_c, dq_c, std::true_type{},  std::false_type{}, std::integral_constant<int,0>{});
                        else          dis_b2r_a(cm_c, cv_c, h_c, h2_c, sw_c, xb_c, cq_c, dq_c, std::false_type{}, std::false_type{}, std::integral_constant<int,0>{});
                    }
                } else {
                    if constexpr (decltype(h2_c)::value != 32) {
                        dis_b2r_a(cm_c, cv_c, h_c, h2_c, sw_c, xb_c, cq_c, std::false_type{}, std::false_type{}, std::false_type{}, std::integral_constant<int,0>{});
                    }
                }
            };
            auto go_dq = [&](auto h_c, auto h2_c, auto sw_c, auto xb_c) {
                if constexpr (CAN_EXT && CQV == 1) {
                    if (x.b2r_dq) go_vr(h_c, h2_c, sw_c, xb_c, std::true_type{});
                    else          go_vr(h_c, h2_c, sw_c, xb_c, std::false_type{});
                } else {
                    go_vr(h_c, h2_c, sw_c, xb_c, std::false_type{});
                }
            };
            auto go_sw = [&](auto h_c, auto h2_c, auto xb_c) {
                if (x.has_sw) go_dq(h_c, h2_c, std::true_type{},  xb_c);
                else          go_dq(h_c, h2_c, std::false_type{}, xb_c);
            };
            auto go_xb = [&](auto h_c, auto h2_c) {
                if constexpr (CAN_NEW_EFG) {
                    go_sw(h_c, h2_c, std::true_type{});
                } else if constexpr (CAN_EXT) {
                    if (x.b2r_x) go_sw(h_c, h2_c, std::true_type{});
                    else         go_sw(h_c, h2_c, std::false_type{});
                } else {
                    go_sw(h_c, h2_c, std::false_type{});
                }
            };
            auto go_h = [&](auto h_c) {
                if constexpr (CAN_NEW_EFG) {
                    if (x.H2 == 32)      go_xb(h_c, std::integral_constant<int,32>{});
                    else if (x.H2 == 16) go_xb(h_c, std::integral_constant<int,16>{});
                    else                 go_xb(h_c, std::integral_constant<int,0>{});
                } else {
                    if (x.H2 == 32)      go_xb(h_c, std::integral_constant<int,32>{});
                    else if (x.H2 == 16) go_xb(h_c, std::integral_constant<int,16>{});
                    else if (x.H2 == 8)  go_xb(h_c, std::integral_constant<int,8>{});
                    else                 go_xb(h_c, std::integral_constant<int,0>{});
                }
            };
            if (x.H == 32) go_h(std::integral_constant<int,32>{});
            else           go_h(std::integral_constant<int,16>{});
        };
        if (x.Cm == 2 && x.Cv == 1 && x.Cq == 1)      dis_b2r_pair(std::integral_constant<int,2>{}, std::integral_constant<int,1>{}, std::integral_constant<int,1>{});
        else if (x.Cm == 2 && x.Cv == 1)              dis_b2r_pair(std::integral_constant<int,2>{}, std::integral_constant<int,1>{}, std::integral_constant<int,0>{});
        else if (x.Cm == 4 && x.Cv == 2 && x.Cq == 1) dis_b2r_pair(std::integral_constant<int,4>{}, std::integral_constant<int,2>{}, std::integral_constant<int,1>{});
        else if (x.Cm == 4 && x.Cv == 2)              dis_b2r_pair(std::integral_constant<int,4>{}, std::integral_constant<int,2>{}, std::integral_constant<int,0>{});
        else if (x.Cm == 2 && x.Cv == 2)              dis_b2r_pair(std::integral_constant<int,2>{}, std::integral_constant<int,2>{}, std::integral_constant<int,0>{});
        else if (x.Cm == 4 && x.Cv == 1)              dis_b2r_pair(std::integral_constant<int,4>{}, std::integral_constant<int,1>{}, std::integral_constant<int,0>{});
        else if (x.Cm == 2 && x.Cv == 0)              dis_b2r_pair(std::integral_constant<int,2>{}, std::integral_constant<int,0>{}, std::integral_constant<int,0>{});
        else if (x.Cm == 4 && x.Cv == 0)              dis_b2r_pair(std::integral_constant<int,4>{}, std::integral_constant<int,0>{}, std::integral_constant<int,0>{});
    }
}

void ws_launch_l2_bwd_unfused(const WsLaunchCtx& x) {
    if (x.b2r) {
        float* eg_b2rb = (x.fuse_eg && x.b2r_fuse_tail) ? x.Eg : nullptr;
        const int efg_ct = (x.Cq == 0 && x.b2r_efg > 0) ? ((x.b2r_efg == 2) ? x.Cm : x.Cv) : 0;
        auto dis_b2r_b = [&](auto cm_c, auto cv_c, auto sw_c, auto ft_c, auto st_c, auto sp_c, auto cq_c, auto dq_c, auto efg_c) {
            const int* r2_ptr = x.b2r_fuse_tail_diff ? x.rowt : x.b2p_row;
            const uint32_t* il2_ptr = x.b2r_fuse_tail_diff ? x.ilt : x.b2p_il;
            constexpr int CMV = decltype(cm_c)::value, CVV = decltype(cv_c)::value, CQV = decltype(cq_c)::value, EFGV = decltype(efg_c)::value;
            constexpr bool FTV = decltype(ft_c)::value, SPB = decltype(sp_c)::value;
            constexpr int STV = decltype(st_c)::value;
            const bool rel_s21 = (x.b2r_iter == 2 && CMV == 2 && CVV == 1 && CQV == 1);
            if constexpr (CMV == 2 && CVV == 1 && CQV == 1) {
                if (rel_s21) {
                    const int nblk = (x.Np + 255) / 256;
                    if (x.b2r_cv_rel > 0) {
                        k_ws_b2r_prep_rel_bwd_s21<1><<<nblk, 256, 0, x.st>>>(x.Np, x.send_q1, x.rbar_q, x.rbar_q1, x.rbar_z1);
                        k_ws_b2r_bwd_f16<2, 1, 128, false, false, STV, SPB, 0, false, 0><<<x.b32, 256, 0, x.st>>>(
                            x.Np, x.blkz, x.perm, x.b2p_row, x.b2p_il, x.W.pos_s, x.W.sh, x.send_q1, x.send_vz,
                            x.rbar_q1, x.rbar_z1, x.dsend_dir_zero, x.W.ttab16_128, x.Fzs, x.W, x.et, nullptr,
                            x.dsend_q1, x.dsend_vz1, nullptr, x.F_rel, x.b2r_near);
                        if (x.b2r_near) {
                            k_ws_b2r_bwd_far_s2_f16<false, STV, SPB, 1, false><<<x.b32, 256, 0, x.st>>>(
                                x.Np, x.blkz, x.perm, x.b2p_row, x.b2r_near, x.b2p_il, x.W.pos_s, x.W.sh, x.rbar_q1,
                                x.W.ttab16_128, x.W, x.et, nullptr, x.dsend_q1, x.F_rel);
                        }
                        k_ws_b2r_relay_bwd_s21<1><<<nblk, 256, 0, x.st>>>(x.Np, x.perm, x.zs, x.b2r_f0, x.W, x.dsend_q1, x.dsend_vz1, x.rbar_q);
                    } else {
                        k_ws_b2r_prep_rel_bwd_s21<0><<<nblk, 256, 0, x.st>>>(x.Np, x.send_q1, x.rbar_q, x.rbar_q1, nullptr);
                        k_ws_b2r_bwd_far_s2_f16<false, STV, SPB, 1, true><<<x.b32, 256, 0, x.st>>>(
                            x.Np, x.blkz, x.perm, x.b2p_row, nullptr, x.b2p_il, x.W.pos_s, x.W.sh, x.rbar_q1,
                            x.W.ttab16_128, x.W, x.et, nullptr, x.dsend_q1, x.F_rel);
                        k_ws_b2r_relay_bwd_s21<0><<<nblk, 256, 0, x.st>>>(x.Np, x.perm, x.zs, x.b2r_f0, x.W, x.dsend_q1, nullptr, x.rbar_q);
                    }
                }
            }
            if constexpr (CMV == 4 && CVV == 2 && (CQV == 1 || EFGV == 2)) {
                if (x.b2r_tile != 0) {
                    k_ws_b2r_bwd_f16<CMV, CVV, 128, decltype(sw_c)::value, FTV,
                                     STV, SPB, CQV, decltype(dq_c)::value,
                                     EFGV, 1><<<x.b32, 256, 0, x.st>>>(
                        x.Np, x.blkz, x.perm, r2_ptr, il2_ptr, x.W.pos_s, x.W.sh, x.send_q, x.send_vz,
                        x.rbar_q, x.rbar_z, x.dsend_dir, x.W.ttab16_128, x.Fzs, x.W, x.et, eg_b2rb,
                        x.dsend_q, x.dsend_vz, x.W.b2r_dSendQ, x.Fs, x.b2r_near);
                    k_ws_b2r_bwd_f16<CMV, CVV, 128, false, false,
                                     STV, SPB, CQV, decltype(dq_c)::value,
                                     EFGV, 2><<<x.b32, 256, 0, x.st>>>(
                        x.Np, x.blkz, x.perm, r2_ptr, il2_ptr, x.W.pos_s, x.W.sh, x.send_q, x.send_vz,
                        x.rbar_q, x.rbar_z, x.dsend_dir, x.W.ttab16_128, x.Fzs, x.W, x.et, nullptr,
                        x.dsend_q, x.dsend_vz, x.W.b2r_dSendQ, x.Fs, x.b2r_near);
                } else {
                    k_ws_b2r_bwd_f16<CMV, CVV, 128, decltype(sw_c)::value, FTV,
                                     STV, SPB, CQV, decltype(dq_c)::value,
                                     EFGV, 0><<<x.b32, 256, 0, x.st>>>(
                        x.Np, x.blkz, x.perm, r2_ptr, il2_ptr, x.W.pos_s, x.W.sh, x.send_q, x.send_vz,
                        x.rbar_q, x.rbar_z, x.dsend_dir, x.W.ttab16_128, x.Fzs, x.W, x.et, eg_b2rb,
                        x.dsend_q, x.dsend_vz, x.W.b2r_dSendQ, x.Fs, x.b2r_near);
                }
            } else {
                k_ws_b2r_bwd_f16<CMV, CVV, 128, decltype(sw_c)::value, FTV,
                                 STV, SPB, CQV, decltype(dq_c)::value,
                                 EFGV, 0><<<x.b32, 256, 0, x.st>>>(
                    x.Np, x.blkz, x.perm, r2_ptr, il2_ptr, x.W.pos_s, x.W.sh, x.send_q, x.send_vz,
                    x.rbar_q, x.rbar_z, x.dsend_dir, x.W.ttab16_128, x.Fzs, x.W, x.et, eg_b2rb,
                    x.dsend_q, x.dsend_vz, x.W.b2r_dSendQ, x.Fs, x.b2r_near);
            }
            if constexpr (CMV == 2 && CVV == 1) {
                if (x.b2r_near) {
                    constexpr int RSTRIDE = (CQV == 1 || EFGV == 2) ? 3 : ((EFGV == 1) ? 2 : 1);
                    k_ws_b2r_bwd_far_s2_f16<FTV, STV, SPB, RSTRIDE><<<x.b32, 256, 0, x.st>>>(
                        x.Np, x.blkz, x.perm, r2_ptr, x.b2r_near, il2_ptr, x.W.pos_s, x.W.sh, x.rbar_q,
                        x.W.ttab16_128, x.W, x.et, eg_b2rb, x.dsend_q, x.Fs);
                }
            }
            if constexpr (CMV == 2 && CVV == 1 && CQV == 1) {
                if (rel_s21) {
                    k_ws_add_f3<<<(3 * x.Np + 255) / 256, 256, 0, x.st>>>(x.Np, x.F_rel, x.Fs);
                }
            }
        };
        auto dis_b2r_bft = [&](auto cm_c, auto cv_c, auto sw_c, auto cq_c) {
            constexpr int CMV = decltype(cm_c)::value, CVV = decltype(cv_c)::value, CQV = decltype(cq_c)::value;
            constexpr bool CAN_EXT = (CMV == 2 && CVV == 1) || (CMV == 4 && CVV == 2);
            constexpr bool CAN_NEW_EFG = (CMV == 2 && CVV == 2 && CQV == 0) || (CMV == 4 && CVV == 1 && CQV == 0);
            constexpr int  NEW_EFG = (CMV == 2) ? 2 : 1;
            auto go_dq = [&](auto ft_c, auto st_c, auto sp_c) {
                if constexpr (CAN_EXT && CQV == 1) {
                    if (x.b2r_dq) dis_b2r_b(cm_c, cv_c, sw_c, ft_c, st_c, sp_c, cq_c, std::true_type{},  std::integral_constant<int,0>{});
                    else          dis_b2r_b(cm_c, cv_c, sw_c, ft_c, st_c, sp_c, cq_c, std::false_type{}, std::integral_constant<int,0>{});
                } else if constexpr (CAN_EXT && CQV == 0) {
                    if (efg_ct == 2)      dis_b2r_b(cm_c, cv_c, sw_c, ft_c, st_c, sp_c, cq_c, std::false_type{}, std::integral_constant<int,2>{});
                    else if constexpr (CMV == 2) {
                        if (efg_ct == 1)  dis_b2r_b(cm_c, cv_c, sw_c, ft_c, st_c, sp_c, cq_c, std::false_type{}, std::integral_constant<int,1>{});
                        else              dis_b2r_b(cm_c, cv_c, sw_c, ft_c, st_c, sp_c, cq_c, std::false_type{}, std::integral_constant<int,0>{});
                    } else                dis_b2r_b(cm_c, cv_c, sw_c, ft_c, st_c, sp_c, cq_c, std::false_type{}, std::integral_constant<int,0>{});
                } else if constexpr (CAN_NEW_EFG) {
                    dis_b2r_b(cm_c, cv_c, sw_c, ft_c, st_c, sp_c, cq_c, std::false_type{}, std::integral_constant<int,NEW_EFG>{});
                } else {
                    dis_b2r_b(cm_c, cv_c, sw_c, ft_c, st_c, sp_c, cq_c, std::false_type{}, std::integral_constant<int,0>{});
                }
            };
            auto go_sp = [&](auto ft_c, auto st_c) {
                if constexpr (CAN_EXT || CAN_NEW_EFG) {
                    if (x.b2r_sp > 0) go_dq(ft_c, st_c, std::true_type{});
                    else              go_dq(ft_c, st_c, std::false_type{});
                } else {
                    dis_b2r_b(cm_c, cv_c, sw_c, ft_c, st_c, std::false_type{}, std::integral_constant<int,0>{}, std::false_type{}, std::integral_constant<int,0>{});
                }
            };
            if (x.b2r_fuse_tail && x.S == 3)      go_sp(std::true_type{},  std::integral_constant<int,3>{});
            else if (x.b2r_fuse_tail && x.S == 2) go_sp(std::true_type{},  std::integral_constant<int,2>{});
            else if (x.b2r_sp > 0 && x.S == 2)    go_sp(std::false_type{}, std::integral_constant<int,2>{});
            else                                  go_sp(std::false_type{}, std::integral_constant<int,3>{});
        };
        auto dis_b2r_bsw = [&](auto cm_c, auto cv_c, auto cq_c) {
            if (x.has_sw) dis_b2r_bft(cm_c, cv_c, std::true_type{},  cq_c);
            else          dis_b2r_bft(cm_c, cv_c, std::false_type{}, cq_c);
        };
        if (x.Cm == 2 && x.Cv == 1 && x.Cq == 1)      dis_b2r_bsw(std::integral_constant<int,2>{}, std::integral_constant<int,1>{}, std::integral_constant<int,1>{});
        else if (x.Cm == 2 && x.Cv == 1)              dis_b2r_bsw(std::integral_constant<int,2>{}, std::integral_constant<int,1>{}, std::integral_constant<int,0>{});
        else if (x.Cm == 4 && x.Cv == 2 && x.Cq == 1) dis_b2r_bsw(std::integral_constant<int,4>{}, std::integral_constant<int,2>{}, std::integral_constant<int,1>{});
        else if (x.Cm == 4 && x.Cv == 2)              dis_b2r_bsw(std::integral_constant<int,4>{}, std::integral_constant<int,2>{}, std::integral_constant<int,0>{});
        else if (x.Cm == 2 && x.Cv == 2)              dis_b2r_bsw(std::integral_constant<int,2>{}, std::integral_constant<int,2>{}, std::integral_constant<int,0>{});
        else if (x.Cm == 4 && x.Cv == 1)              dis_b2r_bsw(std::integral_constant<int,4>{}, std::integral_constant<int,1>{}, std::integral_constant<int,0>{});
        else if (x.Cm == 2 && x.Cv == 0)              dis_b2r_bsw(std::integral_constant<int,2>{}, std::integral_constant<int,0>{}, std::integral_constant<int,0>{});
        else if (x.Cm == 4 && x.Cv == 0)              dis_b2r_bsw(std::integral_constant<int,4>{}, std::integral_constant<int,0>{}, std::integral_constant<int,0>{});
    } else if (x.two_l) {
        auto go_a3b = [&](auto r2_c) {
            constexpr bool R2 = decltype(r2_c)::value;
            if (x.b2v_tl && x.Cv == 1)      k_ws_a3_bwd<1, R2, true, 1><<<x.b128, 128, 0, x.st>>>(x.Np, x.perm, x.wo2, x.v2, x.send_q, x.send_vz, x.dM_ab, x.dM_z, x.dM32, x.W, x.Fzs, x.dsend_q, x.dsend_vz, x.Fs);
            else if (x.b2v_tl && x.Cv == 2) k_ws_a3_bwd<1, R2, true, 2><<<x.b128, 128, 0, x.st>>>(x.Np, x.perm, x.wo2, x.v2, x.send_q, x.send_vz, x.dM_ab, x.dM_z, x.dM32, x.W, x.Fzs, x.dsend_q, x.dsend_vz, x.Fs);
            else if (x.dm_fp16)             k_ws_a3_bwd<1, R2><<<x.b128, 128, 0, x.st>>>(x.Np, x.perm, x.wo2, x.v2, x.send_q, x.send_vz, x.dM_ab, x.dM_z, x.dM32, x.W, x.Fzs, x.dsend_q, x.dsend_vz, x.Fs);
            else                            k_ws_a3_bwd<0, R2><<<x.b128, 128, 0, x.st>>>(x.Np, x.perm, x.wo2, x.v2, x.send_q, x.send_vz, x.dM_ab, x.dM_z, x.dM32, x.W, x.Fzs, x.dsend_q, x.dsend_vz, x.Fs);
        };
        if (x.W.basis_r2) go_a3b(std::true_type{});
        else              go_a3b(std::false_type{});
    }
}
#endif  // PART 6

}  // namespace ws
}  // namespace loupt
