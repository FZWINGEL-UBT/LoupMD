// The split sum of D3 (plan task S6-D06, decision D78; Opt-A12 unified C^3 spectral-CN + Casimir-Polder
// rank-reduced + 1st-order BJ-r^-12 FP32 batched-SPME), included by d3_pair.cu inside its anonymous namespace.
//
// References:
// - Grimme, Antony, Ehrlich, Krieg, J. Chem. Phys. 132, 154104 (2010); Grimme, Ehrlich, Goerigk, JCC 32, 1456 (2011).
// - Casimir & Polder, Phys. Rev. 73, 360 (1948) (low-rank Casimir-Polder separability of C6_ij).
// - Essmann et al., J. Chem. Phys. 103, 8577 (1995) (Smooth Particle-Mesh Ewald).
//
// Mathematical summary:
// 1. Pair long-range split (1/r^2p = h_s + h_l, x = (beta r)^2, beta = 4.0 / rc_pair):
//      h_{l,2p}(r) = (1 - e^-x sum_{m<p} x^m/m!) / r^2p,   (1/r) dh_{l,2p}/dr = -2p h_{l,2p+2}(r),
//      hhat_{l,2p}(k) = pi^{3/2} beta^{2p-3} / (p-1)! * T_p(b),   b = k / (2 beta),
//      T_3 = 2/3 e (1 - 2 b^2) + 4/3 sqrt(pi) b^3 erfc b,
//      T_4 = e (2/5 - 4/15 b^2 + 8/15 b^4) - 8/15 sqrt(pi) b^5 erfc b,
//      dT_4/db = e (-4/3 b + 8/3 b^3) - 8/3 b^4 sqrt(pi) erfc b,
//      T_6 = (1/120) pi^{3/2} beta^9 * int_0^1 2 u^8 e^{-b^2/u^2} du (for +0.5 s6 M12 / r^12 BJ correction).
//    Across all 94 elements, C6ref has Casimir-Polder numerical rank r6=4, r8=3 and M12 = C6ref * R0^6 has rank r12=2
//    (r12=0 for D3-zero/zerom): <= 9 total pair channels, with consistent short-range subtraction in pair_kernel.
// 2. Compact-support C^3 spectral-CN split (adaptive rc_cn = max(14.0, 3.4 * max_rcov)):
//      psi_LR(r; a,b) = c0 + c1 u + c2 u^2 + c3 u^3  (u = (r/rc_cn)^2, r < rc_cn, C^3-matched to f_CN at rc_cn),
//                     = f_CN(r; rcov_a + rcov_b) * W(r)  (rc_cn <= r <= r_w1),  0 (r > r_w1).
//    Projected onto r_cn <= 2 species modes U[S, r_cn], evaluated on a coarse h = 2.0 A, P = 4 FP32 grid with exact
//    adjoint VJP in Pass 3.

constexpr double SPLIT_BETA_RC = 4.0;       // beta = 4.0 / rc_pair (universal Pareto optimum at rc_pair = 20 b)
constexpr double SPLIT_B_MAX = 4.5;         // direct k-sum cutoff b = k / (2 beta)
constexpr int SPLIT_MAX_R6 = 4;
constexpr int SPLIT_MAX_R8 = 3;
constexpr int SPLIT_MAX_R12 = 2;
constexpr int SPLIT_MAX_PAIR_CH = SPLIT_MAX_R6 + SPLIT_MAX_R8 + SPLIT_MAX_R12;  // 9 max for all 94 elements
constexpr int SPLIT_MAX_CN_CH = 2;

constexpr int T_KNOTS = 512;
constexpr double T_BMAX = 6.0;
constexpr int CN_KNOTS = 2048;
constexpr double CN_KMAX = 4.0;
constexpr double CN_SW_WIDTH = 6.0;
constexpr double CN_SPACING_A = 2.0;
constexpr int CN_PME_ORDER = 4;

struct KVec {
    float kx, ky, kz, k;
    double a6, a8, a12;     // energy factors: E_k = sum_c lam_c a_p |rho_c|^2
    double d6, d8, d12;     // the same with dhhat/dk in place of hhat
};

// Exact T_3(b), T_4(b) and their b-derivatives (b = k / (2 beta)).
__device__ __forceinline__ void split_t(double b, double& t6, double& t8, double& dt6, double& dt8) {
    const double e = exp(-b * b), sp = 1.7724538509055160 * erfc(b);       // sqrt(pi) erfc b
    const double b2 = b * b, b3 = b2 * b, b4 = b2 * b2;
    t6 = 2.0 / 3.0 * e * (1.0 - 2.0 * b2) + 4.0 / 3.0 * b3 * sp;
    dt6 = 4.0 * b2 * sp - 4.0 * b * e;
    t8 = e * (0.4 - 4.0 / 15.0 * b2 + 8.0 / 15.0 * b4) - 8.0 / 15.0 * b4 * b * sp;
    dt8 = e * (-4.0 / 3.0 * b + 8.0 / 3.0 * b3) - 8.0 / 3.0 * b4 * sp;
}

struct SplineCoef {
    double c0, c1, c2, c3;
};

// Uniform C^1 cubic Hermite spline evaluation on [0, n_seg / inv_h]: exact analytic derivative for FD virial.
__device__ __forceinline__ void eval_cubic_spline(double x, double inv_h, int n_seg,
                                                  const SplineCoef* __restrict__ coef, double& val, double& dval) {
    const double u = x * inv_h;
    if (u >= (double)n_seg) {
        val = 0.0;
        dval = 0.0;
        return;
    }
    const int idx = min(max((int)u, 0), n_seg - 1);
    const double t = u - (double)idx;
    const SplineCoef c = coef[idx];
    val = c.c0 + t * (c.c1 + t * (c.c2 + t * c.c3));
    dval = (c.c1 + t * (2.0 * c.c2 + 3.0 * t * c.c3)) * inv_h;
}

// Per sorted atom: fractional coordinates in [0, 1) (shared by CN SPME and Pair SPME).
__global__ LOUP_HIP_BOUNDS(128) void split_frac_kernel(int n, const float4* __restrict__ ps,
                                                       const Grid* __restrict__ gp, float3* __restrict__ frac) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const Grid& g = *gp;
    const float4 p = ps[i];
    const double x = p.x, y = p.y, z = p.z;
    frac[i] = make_float3((float)(x * g.inv[0] + y * g.inv[3] + z * g.inv[6]),
                          (float)(x * g.inv[1] + y * g.inv[4] + z * g.inv[7]),
                          (float)(x * g.inv[2] + y * g.inv[5] + z * g.inv[8]));
}

// Per sorted atom: rank-reduced pair channels qc6_4 (k6 = max(r6, r8) <= 4, padded with 0) and qc12_2 (r12 <= 2,
// padded with 0) plus their CN derivatives. Runs after weight_kernel and before pair_kernel.
__global__ LOUP_HIP_BOUNDS(128) void split_atom_kernel(int n, int k6, int r12, const float4* __restrict__ ps,
                                                       const float* __restrict__ chan6,
                                                       const float* __restrict__ chan12,
                                                       const float* __restrict__ w, const float* __restrict__ dw,
                                                       float4* __restrict__ qc6_4, float4* __restrict__ dqc6_4,
                                                       float2* __restrict__ qc12_2, float2* __restrict__ dqc12_2) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int s = __float_as_int(ps[i].w);
    const float4 w0 = *reinterpret_cast<const float4*>(w + (size_t)i * WSTRIDE);
    const float w4 = w[(size_t)i * WSTRIDE + 4];
    const float wa[5] = {w0.x, w0.y, w0.z, w0.w, w4};
    float dwa[5];
    #pragma unroll
    for (int a = 0; a < MAXREF; ++a) dwa[a] = dw[(size_t)i * MAXREF + a];

    const float* v6 = chan6 + (size_t)s * MAXREF * SPLIT_MAX_R6;
    float q6[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float dq6[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int c = 0; c < k6; ++c) {
        float q = 0.0f, dq = 0.0f;
        #pragma unroll
        for (int a = 0; a < MAXREF; ++a) {
            const float vc = v6[a * SPLIT_MAX_R6 + c];
            q += wa[a] * vc;
            dq += dwa[a] * vc;
        }
        q6[c] = q;
        dq6[c] = dq;
    }
    qc6_4[i] = make_float4(q6[0], q6[1], q6[2], q6[3]);
    dqc6_4[i] = make_float4(dq6[0], dq6[1], dq6[2], dq6[3]);

    if (r12 > 0) {
        const float* v12 = chan12 + (size_t)s * MAXREF * SPLIT_MAX_R12;
        float q12[2] = {0.0f, 0.0f}, dq12[2] = {0.0f, 0.0f};
        for (int c = 0; c < r12; ++c) {
            float q = 0.0f, dq = 0.0f;
            #pragma unroll
            for (int a = 0; a < MAXREF; ++a) {
                const float vc = v12[a * SPLIT_MAX_R12 + c];
                q += wa[a] * vc;
                dq += dwa[a] * vc;
            }
            q12[c] = q;
            dq12[c] = dq;
        }
        qc12_2[i] = make_float2(q12[0], q12[1]);
        dqc12_2[i] = make_float2(dq12[0], dq12[1]);
    }
}

// Per sorted atom: exact Ewald self-energy subtraction (canceling i = j in the reciprocal sum):
//   +0.5 s6 (beta^6 / 6) sum_{c<r6} lam6[c] q6_c^2
//   +0.5 s8 (beta^8 / 24) sum_{c<r8} lam6[c] (sqrt(3) Q_i q6_c)^2
//   -0.5 s6 (beta^12 / 720) sum_{c<r12} lam12[c] q12_c^2
template <bool FORCES>
__global__ LOUP_HIP_BOUNDS(128) void split_self_kernel(
        int n, int r6, int r8, int r12, const float4* __restrict__ ps, const float* __restrict__ r2r4,
        const float4* __restrict__ qc6_4, const float4* __restrict__ dqc6_4,
        const float2* __restrict__ qc12_2, const float2* __restrict__ dqc12_2,
        const double* __restrict__ lam6, const double* __restrict__ lam12,
        double beta, double s6, double s8, double* __restrict__ acc, double* __restrict__ eatom,
        double* __restrict__ dedcn) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int ntot = r6 + r8 + r12;
    double eself = 0.0;
    double vs[SPLIT_MAX_PAIR_CH];
    for (int c = 0; c < ntot; ++c) vs[c] = 0.0;
    if (i < n) {
        const double b2 = beta * beta, b6 = b2 * b2 * b2, b8 = b6 * b2, b12 = b6 * b6;
        const double c6_pre = s6 * (b6 / 6.0);
        const double c8_pre = s8 * (b8 / 24.0);
        const double c12_pre = s6 * (b12 / 720.0);
        const float4 q6v = qc6_4[i];
        const double q6[4] = {(double)q6v.x, (double)q6v.y, (double)q6v.z, (double)q6v.w};
        const double q8s = 1.7320508075688772 * (double)r2r4[__float_as_int(ps[i].w)];
        const double q8s2 = q8s * q8s;
        double dcn = 0.0;
        double dq6[4] = {0.0, 0.0, 0.0, 0.0};
        if (FORCES) {
            const float4 dq6v = dqc6_4[i];
            dq6[0] = dq6v.x; dq6[1] = dq6v.y; dq6[2] = dq6v.z; dq6[3] = dq6v.w;
        }
        for (int c = 0; c < r6; ++c) {
            const double l = lam6[c];
            vs[c] = q6[c];
            eself += 0.5 * c6_pre * l * q6[c] * q6[c];
            if (FORCES) dcn += c6_pre * l * q6[c] * dq6[c];
        }
        for (int c = 0; c < r8; ++c) {
            const double l = lam6[c];
            vs[r6 + c] = q8s * q6[c];
            eself += 0.5 * c8_pre * l * q8s2 * q6[c] * q6[c];
            if (FORCES) dcn += c8_pre * l * q8s2 * q6[c] * dq6[c];
        }
        if (r12 > 0) {
            const float2 q12v = qc12_2[i];
            const double q12[2] = {(double)q12v.x, (double)q12v.y};
            double dq12[2] = {0.0, 0.0};
            if (FORCES) {
                const float2 dq12v = dqc12_2[i];
                dq12[0] = dq12v.x; dq12[1] = dq12v.y;
            }
            for (int c = 0; c < r12; ++c) {
                const double l = lam12[c];
                vs[r6 + r8 + c] = q12[c];
                eself -= 0.5 * c12_pre * l * q12[c] * q12[c];
                if (FORCES) dcn -= c12_pre * l * q12[c] * dq12[c];
            }
        }
        if (eatom) eatom[i] += eself;
        if (FORCES) dedcn[i] += dcn;
    }
    eself = warp_sum(eself);
    for (int c = 0; c < ntot; ++c) vs[c] = warp_sum(vs[c]);
    if ((threadIdx.x & 31) == 0) {
        if (eself != 0.0) atomicAdd(&acc[0], eself);
        for (int c = 0; c < ntot; ++c)
            if (vs[c] != 0.0) atomicAdd(&acc[8 + c], vs[c]);
    }
}

// ------------------------------------------------------------------ Direct k-sum (testing reference: LOUP_D3_KSUM=direct)

__global__ LOUP_HIP_BOUNDS(128) void split_kvec_kernel(int nk, const int3* __restrict__ ms, const Grid* __restrict__ gp,
                                                       double beta, double s6, double s8,
                                                       const SplineCoef* __restrict__ t12_sp, KVec* __restrict__ kv) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= nk) return;
    const Grid& g = *gp;
    const int3 m = ms[t];
    const double TWO_PI = 6.283185307179586;
    const double kx = TWO_PI * (g.inv[0] * m.x + g.inv[1] * m.y + g.inv[2] * m.z);
    const double ky = TWO_PI * (g.inv[3] * m.x + g.inv[4] * m.y + g.inv[5] * m.z);
    const double kz = TWO_PI * (g.inv[6] * m.x + g.inv[7] * m.y + g.inv[8] * m.z);
    const double k = sqrt(kx * kx + ky * ky + kz * kz);
    const double b = k / (2.0 * beta);
    double t6, t8, dt6, dt8;
    split_t(b, t6, t8, dt6, dt8);
    double t12 = 0.0, dt12 = 0.0;
    if (t12_sp) eval_cubic_spline(b, (double)T_KNOTS / T_BMAX, T_KNOTS, t12_sp + 2 * T_KNOTS, t12, dt12);
    const double PI15 = 5.568327996831708;
    const double b2 = beta * beta, b3 = b2 * beta, b5 = b3 * b2, b9 = b5 * b2 * b2;
    const double w = (m.x == 0 && m.y == 0 && m.z == 0) ? 1.0 : 2.0;
    const double f = -w / (2.0 * g.vol);
    KVec o;
    o.kx = (float)kx; o.ky = (float)ky; o.kz = (float)kz; o.k = (float)k;
    o.a6 = f * s6 * (PI15 * b3 / 2.0) * t6;
    o.a8 = f * s8 * (PI15 * b5 / 6.0) * t8;
    o.a12 = (-f) * s6 * (PI15 * b9 / 120.0) * t12;     // POSITIVE +s6/(2V) for +0.5 s6 M12 h12
    o.d6 = f * s6 * (PI15 * b3 / 2.0) * dt6 / (2.0 * beta);
    o.d8 = f * s8 * (PI15 * b5 / 6.0) * dt8 / (2.0 * beta);
    o.d12 = (-f) * s6 * (PI15 * b9 / 120.0) * dt12 / (2.0 * beta);
    kv[t] = o;
}

__global__ LOUP_HIP_BOUNDS(128) void split_rho_kernel(int n, int nk, int r6, int r8, int r12,
                                                      const int3* __restrict__ ms, const float3* __restrict__ frac,
                                                      const float4* __restrict__ ps, const float* __restrict__ r2r4,
                                                      const float4* __restrict__ qc6_4, const float2* __restrict__ qc12_2,
                                                      double2* __restrict__ rho) {
    const int ntot = r6 + r8 + r12;
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= nk * ntot) return;
    const int kk = t / ntot, c = t % ntot;
    const int3 m = ms[kk];
    double re = 0.0, im = 0.0;
    for (int i = 0; i < n; ++i) {
        const float3 f = frac[i];
        float ph = (float)m.x * f.x + (float)m.y * f.y + (float)m.z * f.z;
        ph -= rintf(ph);
        float s, co;
        sincospif(2.0f * ph, &s, &co);
        float v = 0.0f;
        if (c < r6) {
            const float4 q = qc6_4[i];
            v = (c == 0) ? q.x : (c == 1) ? q.y : (c == 2) ? q.z : q.w;
        } else if (c < r6 + r8) {
            const int c8 = c - r6;
            const float4 q = qc6_4[i];
            const float qc = (c8 == 0) ? q.x : (c8 == 1) ? q.y : q.z;
            v = 1.7320508f * r2r4[__float_as_int(ps[i].w)] * qc;
        } else {
            const int c12 = c - r6 - r8;
            const float2 q = qc12_2[i];
            v = (c12 == 0) ? q.x : q.y;
        }
        re += (double)(v * co);
        im += (double)(v * s);
    }
    rho[t] = make_double2(re, im);
}

__global__ LOUP_HIP_BOUNDS(128) void split_energy_kernel(int nk, int r6, int r8, int r12,
                                                         const KVec* __restrict__ kv, const double* __restrict__ lam_all,
                                                         const double2* __restrict__ rho, double* __restrict__ acc) {
    const int ntot = r6 + r8 + r12;
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    double e = 0.0, v[6] = {0, 0, 0, 0, 0, 0};
    if (t < nk * ntot) {
        const int kk = t / ntot, c = t % ntot;
        const KVec k = kv[kk];
        const double l = lam_all[c];
        const double2 a = rho[t];
        const double s2 = a.x * a.x + a.y * a.y;
        const double ak = (c < r6) ? k.a6 : (c < r6 + r8) ? k.a8 : k.a12;
        const double dk_val = (c < r6) ? k.d6 : (c < r6 + r8) ? k.d8 : k.d12;
        e = l * ak * s2;
        if (k.k > 0.0f) {
            const double dk = l * dk_val * s2 / (double)k.k;
            const double kx = k.kx, ky = k.ky, kz = k.kz;
            v[0] = -dk * kx * kx; v[1] = -dk * kx * ky; v[2] = -dk * kx * kz;
            v[3] = -dk * ky * ky; v[4] = -dk * ky * kz; v[5] = -dk * kz * kz;
        }
        v[0] -= e; v[3] -= e; v[5] -= e;
    }
    e = warp_sum(e);
    for (int q = 0; q < 6; ++q) v[q] = warp_sum(v[q]);
    if ((threadIdx.x & 31) == 0 && (e != 0.0 || v[0] != 0.0)) {
        atomicAdd(&acc[0], e);
        for (int q = 0; q < 6; ++q) atomicAdd(&acc[1 + q], v[q]);
    }
}

template <bool FORCES>
__global__ LOUP_HIP_BOUNDS(128) void split_direct_force_kernel(
        int n, int nk, int r6, int r8, int r12, const int3* __restrict__ ms, const KVec* __restrict__ kv,
        const double* __restrict__ lam_all, const double2* __restrict__ rho, const float3* __restrict__ frac,
        const float4* __restrict__ ps, const float* __restrict__ r2r4,
        const float4* __restrict__ qc6_4, const float4* __restrict__ dqc6_4,
        const float2* __restrict__ qc12_2, const float2* __restrict__ dqc12_2,
        double* __restrict__ eatom, double* __restrict__ force_s, double* __restrict__ dedcn) {
    const int ntot = r6 + r8 + r12;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float3 f = frac[i];
    const float q8s = 1.7320508f * r2r4[__float_as_int(ps[i].w)];
    const float4 q6v = qc6_4[i], dq6v = FORCES ? dqc6_4[i] : make_float4(0, 0, 0, 0);
    const float2 q12v = (r12 > 0) ? qc12_2[i] : make_float2(0, 0);
    const float2 dq12v = (FORCES && r12 > 0) ? dqc12_2[i] : make_float2(0, 0);
    double v[SPLIT_MAX_PAIR_CH], dv[SPLIT_MAX_PAIR_CH];
    const float q6a[4] = {q6v.x, q6v.y, q6v.z, q6v.w};
    const float dq6a[4] = {dq6v.x, dq6v.y, dq6v.z, dq6v.w};
    const float q12a[2] = {q12v.x, q12v.y};
    const float dq12a[2] = {dq12v.x, dq12v.y};
    for (int c = 0; c < r6; ++c) { v[c] = q6a[c]; dv[c] = dq6a[c]; }
    for (int c = 0; c < r8; ++c) { v[r6 + c] = q8s * q6a[c]; dv[r6 + c] = q8s * dq6a[c]; }
    for (int c = 0; c < r12; ++c) { v[r6 + r8 + c] = q12a[c]; dv[r6 + r8 + c] = dq12a[c]; }

    double ei = 0.0, fx = 0.0, fy = 0.0, fz = 0.0, dcn = 0.0;
    for (int kk = 0; kk < nk; ++kk) {
        const int3 m = ms[kk];
        float ph = (float)m.x * f.x + (float)m.y * f.y + (float)m.z * f.z;
        ph -= rintf(ph);
        float sn, cs;
        sincospif(2.0f * ph, &sn, &cs);
        const KVec k = kv[kk];
        double im_tot = 0.0;
        for (int c = 0; c < ntot; ++c) {
            const double2 a = rho[(size_t)kk * ntot + c];
            const double re = a.x * cs + a.y * sn;
            const double im = a.x * sn - a.y * cs;
            const double ak = (c < r6) ? k.a6 : (c < r6 + r8) ? k.a8 : k.a12;
            const double lak = lam_all[c] * ak;
            ei += lak * v[c] * re;
            if (FORCES) {
                dcn += 2.0 * lak * dv[c] * re;
                im_tot += 2.0 * lak * v[c] * im;
            }
        }
        if (FORCES) { fx += im_tot * k.kx; fy += im_tot * k.ky; fz += im_tot * k.kz; }
    }
    if (eatom) eatom[i] += ei;
    if (FORCES) {
        force_s[3 * i + 0] += fx;
        force_s[3 * i + 1] += fy;
        force_s[3 * i + 2] += fz;
        dedcn[i] += dcn;
    }
}

// Direct CN k-sum kernels (for LOUP_D3_KSUM=direct exact reference testing).
__global__ LOUP_HIP_BOUNDS(128) void cn_direct_rho_kernel(int n, int nk, int r_cn, const int3* __restrict__ ms,
                                                          const float3* __restrict__ frac,
                                                          const float4* __restrict__ ps,
                                                          const float* __restrict__ u_sp,
                                                          const float* __restrict__ dedcn_f,
                                                          double2* __restrict__ rho_out) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= nk * r_cn) return;
    const int kk = t / r_cn, p = t % r_cn;
    const int3 m = ms[kk];
    double re = 0.0, im = 0.0;
    for (int i = 0; i < n; ++i) {
        const float3 f = frac[i];
        float ph = (float)m.x * f.x + (float)m.y * f.y + (float)m.z * f.z;
        ph -= rintf(ph);
        float s, co;
        sincospif(2.0f * ph, &s, &co);
        const int sp = __float_as_int(ps[i].w);
        double u = (double)u_sp[sp * SPLIT_MAX_CN_CH + p];
        if (dedcn_f) u *= (double)dedcn_f[i];
        re += u * co;
        im += u * s;
    }
    rho_out[t] = make_double2(re, im);
}

template <bool FORCES>
__global__ LOUP_HIP_BOUNDS(128) void cn_direct_fwd_kernel(int n, int nk, int r_cn, const int3* __restrict__ ms,
                                                          const Grid* __restrict__ gp,
                                                          const SplineCoef* __restrict__ cn_sp,
                                                          const double2* __restrict__ rho_cn,
                                                          const float3* __restrict__ frac,
                                                          const float4* __restrict__ ps,
                                                          const float* __restrict__ u_sp,
                                                          const float* __restrict__ cn_self_sp,
                                                          double* __restrict__ cn, double* __restrict__ cn_lr_grad) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const Grid& g = *gp;
    const int sp = __float_as_int(ps[i].w);
    const double u0 = (double)u_sp[sp * SPLIT_MAX_CN_CH + 0];
    const double u1 = (r_cn > 1) ? (double)u_sp[sp * SPLIT_MAX_CN_CH + 1] : 0.0;
    const float3 f = frac[i];
    const double inv_h = (double)CN_KNOTS / CN_KMAX;
    const double TWO_PI = 6.283185307179586;
    const double inv_vol = 1.0 / g.vol;
    double val = 0.0, gx = 0.0, gy = 0.0, gz = 0.0;
    for (int kk = 0; kk < nk; ++kk) {
        const int3 m = ms[kk];
        const double kx = TWO_PI * (g.inv[0] * m.x + g.inv[1] * m.y + g.inv[2] * m.z);
        const double ky = TWO_PI * (g.inv[3] * m.x + g.inv[4] * m.y + g.inv[5] * m.z);
        const double kz = TWO_PI * (g.inv[6] * m.x + g.inv[7] * m.y + g.inv[8] * m.z);
        const double k = sqrt(kx * kx + ky * ky + kz * kz);
        const double w = (m.x == 0 && m.y == 0 && m.z == 0) ? 1.0 : 2.0;
        double k00, k01 = 0.0, k11 = 0.0, dk_tmp;
        eval_cubic_spline(k, inv_h, CN_KNOTS, cn_sp, k00, dk_tmp);
        if (r_cn > 1) {
            eval_cubic_spline(k, inv_h, CN_KNOTS, cn_sp + CN_KNOTS, k01, dk_tmp);
            eval_cubic_spline(k, inv_h, CN_KNOTS, cn_sp + 2 * CN_KNOTS, k11, dk_tmp);
        }
        const double fac = w * inv_vol;
        const double2 r0 = rho_cn[(size_t)kk * r_cn + 0];
        const double2 r1 = (r_cn > 1) ? rho_cn[(size_t)kk * r_cn + 1] : make_double2(0.0, 0.0);
        // Phi_p = fac * sum_q K_pq rho_q
        const double ph0x = fac * (k00 * r0.x + k01 * r1.x);
        const double ph0y = fac * (k00 * r0.y + k01 * r1.y);
        const double ph1x = fac * (k01 * r0.x + k11 * r1.x);
        const double ph1y = fac * (k01 * r0.y + k11 * r1.y);
        float ph = (float)m.x * f.x + (float)m.y * f.y + (float)m.z * f.z;
        ph -= rintf(ph);
        float sn, cs;
        sincospif(2.0f * ph, &sn, &cs);
        // phi_p(r_i) = Re(Phi_p * e^{-i k.r_i}) = Phix * cs + Phiy * sn
        // d/dr_i Re(Phi_p * e^{-i k.r_i}) = k * (Phiy * cs - Phix * sn) => -grad = k * (Phix * sn - Phiy * cs)
        const double sx = u0 * ph0x + u1 * ph1x;
        const double sy = u0 * ph0y + u1 * ph1y;
        val += sx * cs + sy * sn;
        if (FORCES) {
            const double im = sx * sn - sy * cs;     // -d(u.phi)/d(k.r_i)
            gx += im * kx;
            gy += im * ky;
            gz += im * kz;
        }
    }
    cn[i] += val - (double)cn_self_sp[sp];
    if (FORCES) {
        cn_lr_grad[3 * i + 0] = gx;
        cn_lr_grad[3 * i + 1] = gy;
        cn_lr_grad[3 * i + 2] = gz;
    }
}

__global__ LOUP_HIP_BOUNDS(128) void cn_direct_adj_vir_kernel(int nk, int r_cn, const int3* __restrict__ ms,
                                                              const Grid* __restrict__ gp,
                                                              const SplineCoef* __restrict__ cn_sp,
                                                              const double2* __restrict__ rho_cn,
                                                              const double2* __restrict__ rho_eta,
                                                              double* __restrict__ acc) {
    const int kk = blockIdx.x * blockDim.x + threadIdx.x;
    double v[6] = {0, 0, 0, 0, 0, 0};
    if (kk < nk) {
        const Grid& g = *gp;
        const int3 m = ms[kk];
        const double TWO_PI = 6.283185307179586;
        const double kx = TWO_PI * (g.inv[0] * m.x + g.inv[1] * m.y + g.inv[2] * m.z);
        const double ky = TWO_PI * (g.inv[3] * m.x + g.inv[4] * m.y + g.inv[5] * m.z);
        const double kz = TWO_PI * (g.inv[6] * m.x + g.inv[7] * m.y + g.inv[8] * m.z);
        const double k = sqrt(kx * kx + ky * ky + kz * kz);
        const double w = (m.x == 0 && m.y == 0 && m.z == 0) ? 1.0 : 2.0;
        const double inv_h = (double)CN_KNOTS / CN_KMAX;
        double k00, dk00, k01 = 0.0, dk01 = 0.0, k11 = 0.0, dk11 = 0.0;
        eval_cubic_spline(k, inv_h, CN_KNOTS, cn_sp, k00, dk00);
        if (r_cn > 1) {
            eval_cubic_spline(k, inv_h, CN_KNOTS, cn_sp + CN_KNOTS, k01, dk01);
            eval_cubic_spline(k, inv_h, CN_KNOTS, cn_sp + 2 * CN_KNOTS, k11, dk11);
        }
        const double2 c0 = rho_cn[(size_t)kk * r_cn + 0];
        const double2 e0 = rho_eta[(size_t)kk * r_cn + 0];
        const double cr00 = e0.x * c0.x + e0.y * c0.y;
        double e_sum = k00 * cr00, dk_sum = dk00 * cr00;
        if (r_cn > 1) {
            const double2 c1 = rho_cn[(size_t)kk * r_cn + 1];
            const double2 e1 = rho_eta[(size_t)kk * r_cn + 1];
            const double cr01 = (e0.x * c1.x + e0.y * c1.y) + (e1.x * c0.x + e1.y * c0.y);
            const double cr11 = e1.x * c1.x + e1.y * c1.y;
            e_sum += k01 * cr01 + k11 * cr11;
            dk_sum += dk01 * cr01 + dk11 * cr11;
        }
        const double fac = w / g.vol;
        const double ek = fac * e_sum;
        if (k > 0.0) {
            const double dk = fac * dk_sum / k;
            v[0] = -dk * kx * kx; v[1] = -dk * kx * ky; v[2] = -dk * kx * kz;
            v[3] = -dk * ky * ky; v[4] = -dk * ky * kz; v[5] = -dk * kz * kz;
        }
        v[0] -= ek; v[3] -= ek; v[5] -= ek;
    }
    for (int q = 0; q < 6; ++q) v[q] = warp_sum(v[q]);
    if ((threadIdx.x & 31) == 0) {
        for (int q = 0; q < 6; ++q)
            if (v[q] != 0.0) atomicAdd(&acc[1 + q], v[q]);
    }
}

__global__ LOUP_HIP_BOUNDS(128) void cn_direct_adj_force_kernel(int n, int nk, int r_cn, const int3* __restrict__ ms,
                                                                const Grid* __restrict__ gp,
                                                                const SplineCoef* __restrict__ cn_sp,
                                                                const double2* __restrict__ rho_eta,
                                                                const float3* __restrict__ frac,
                                                                const float4* __restrict__ ps,
                                                                const float* __restrict__ u_sp,
                                                                double* __restrict__ force_s) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const Grid& g = *gp;
    const int sp = __float_as_int(ps[i].w);
    const double u0 = (double)u_sp[sp * SPLIT_MAX_CN_CH + 0];
    const double u1 = (r_cn > 1) ? (double)u_sp[sp * SPLIT_MAX_CN_CH + 1] : 0.0;
    const float3 f = frac[i];
    const double inv_h = (double)CN_KNOTS / CN_KMAX;
    const double TWO_PI = 6.283185307179586;
    const double inv_vol = 1.0 / g.vol;
    double fx = 0.0, fy = 0.0, fz = 0.0;
    for (int kk = 0; kk < nk; ++kk) {
        const int3 m = ms[kk];
        const double kx = TWO_PI * (g.inv[0] * m.x + g.inv[1] * m.y + g.inv[2] * m.z);
        const double ky = TWO_PI * (g.inv[3] * m.x + g.inv[4] * m.y + g.inv[5] * m.z);
        const double kz = TWO_PI * (g.inv[6] * m.x + g.inv[7] * m.y + g.inv[8] * m.z);
        const double k = sqrt(kx * kx + ky * ky + kz * kz);
        const double w = (m.x == 0 && m.y == 0 && m.z == 0) ? 1.0 : 2.0;
        double k00, k01 = 0.0, k11 = 0.0, dk_tmp;
        eval_cubic_spline(k, inv_h, CN_KNOTS, cn_sp, k00, dk_tmp);
        if (r_cn > 1) {
            eval_cubic_spline(k, inv_h, CN_KNOTS, cn_sp + CN_KNOTS, k01, dk_tmp);
            eval_cubic_spline(k, inv_h, CN_KNOTS, cn_sp + 2 * CN_KNOTS, k11, dk_tmp);
        }
        const double fac = w * inv_vol;
        const double2 r0 = rho_eta[(size_t)kk * r_cn + 0];
        const double2 r1 = (r_cn > 1) ? rho_eta[(size_t)kk * r_cn + 1] : make_double2(0.0, 0.0);
        const double ph0x = fac * (k00 * r0.x + k01 * r1.x);
        const double ph0y = fac * (k00 * r0.y + k01 * r1.y);
        const double ph1x = fac * (k01 * r0.x + k11 * r1.x);
        const double ph1y = fac * (k01 * r0.y + k11 * r1.y);
        float ph = (float)m.x * f.x + (float)m.y * f.y + (float)m.z * f.z;
        ph -= rintf(ph);
        float sn, cs;
        sincospif(2.0f * ph, &sn, &cs);
        const double sx = u0 * ph0x + u1 * ph1x;
        const double sy = u0 * ph0y + u1 * ph1y;
        const double im = sx * sn - sy * cs;
        fx += im * kx;
        fy += im * ky;
        fz += im * kz;
    }
    force_s[3 * i + 0] += fx;
    force_s[3 * i + 1] += fy;
    force_s[3 * i + 2] += fz;
}

// ------------------------------------------------------------------ Host setup helpers (prepare() only, < 0.5 ms)

// Symmetric Jacobi eigensolver returning top k_max eigenpairs sorted by |lam| descending.
// Uses row-major transposed Vt for cache-friendly rotations and threshold skipping.
inline int sym_eigh_top_k(int d, std::vector<double> A, int k_max, double rel_tol,
                          std::vector<double>& evals, std::vector<double>& evecs_col) {
    if (d <= 0 || k_max <= 0) {
        evals.clear();
        evecs_col.clear();
        return 0;
    }
    for (int x = 0; x < d; ++x)
        for (int y = x + 1; y < d; ++y) {
            const double m = 0.5 * (A[(size_t)x * d + y] + A[(size_t)y * d + x]);
            A[(size_t)x * d + y] = A[(size_t)y * d + x] = m;
        }
    std::vector<double> Vt((size_t)d * d, 0.0);
    for (int x = 0; x < d; ++x) Vt[(size_t)x * d + x] = 1.0;
    for (int sweep = 0; sweep < 100; ++sweep) {
        double off = 0.0, diag = 0.0, max_off = 0.0;
        for (int x = 0; x < d; ++x) {
            const double axx = A[(size_t)x * d + x];
            diag += axx * axx;
            for (int y = x + 1; y < d; ++y) {
                const double axy = std::fabs(A[(size_t)x * d + y]);
                off += axy * axy;
                if (axy > max_off) max_off = axy;
            }
        }
        if (off <= 1e-28 * diag || max_off <= 1e-300) break;
        const double thr = (sweep < 4) ? (max_off * 1e-4) : 0.0;
        for (int p = 0; p < d; ++p) {
            for (int r = p + 1; r < d; ++r) {
                const double apr = A[(size_t)p * d + r];
                if (std::fabs(apr) <= thr || std::fabs(apr) < 1e-300) continue;
                const double theta = (A[(size_t)r * d + r] - A[(size_t)p * d + p]) / (2.0 * apr);
                const double t = (theta >= 0.0 ? 1.0 : -1.0) / (std::fabs(theta) + std::sqrt(theta * theta + 1.0));
                const double c = 1.0 / std::sqrt(t * t + 1.0), s = t * c;
                for (int k = 0; k < d; ++k) {
                    const double akp = A[(size_t)k * d + p], akr = A[(size_t)k * d + r];
                    A[(size_t)k * d + p] = c * akp - s * akr;
                    A[(size_t)k * d + r] = s * akp + c * akr;
                }
                for (int k = 0; k < d; ++k) {
                    const double apk = A[(size_t)p * d + k], ark = A[(size_t)r * d + k];
                    A[(size_t)p * d + k] = c * apk - s * ark;
                    A[(size_t)r * d + k] = s * apk + c * ark;
                }
                double* vp = Vt.data() + (size_t)p * d;
                double* vr = Vt.data() + (size_t)r * d;
                for (int k = 0; k < d; ++k) {
                    const double vpk = vp[k], vrk = vr[k];
                    vp[k] = c * vpk - s * vrk;
                    vr[k] = s * vpk + c * vrk;
                }
            }
        }
    }
    std::vector<int> idx(d);
    for (int x = 0; x < d; ++x) idx[x] = x;
    std::sort(idx.begin(), idx.end(), [&](int a, int b) {
        return std::fabs(A[(size_t)a * d + a]) > std::fabs(A[(size_t)b * d + b]);
    });
    const double big = std::fabs(A[(size_t)idx[0] * d + idx[0]]);
    int keep = 0;
    while (keep < std::min(d, k_max) && std::fabs(A[(size_t)idx[keep] * d + idx[keep]]) > rel_tol * big) ++keep;
    evals.resize(keep);
    evecs_col.assign((size_t)d * keep, 0.0);
    for (int c = 0; c < keep; ++c) {
        const int id = idx[c];
        evals[c] = A[(size_t)id * d + id];
        const double* vc = Vt.data() + (size_t)id * d;
        for (int x = 0; x < d; ++x) evecs_col[(size_t)x * keep + c] = vc[x];
    }
    return keep;
}

// Gauss-Legendre nodes x in [-1, 1] and weights w for n points (exact to 1e-16).
inline void gauss_legendre(int n, std::vector<double>& x, std::vector<double>& w) {
    x.resize(n);
    w.resize(n);
    const int m = (n + 1) / 2;
    for (int i = 0; i < m; ++i) {
        double z = std::cos(M_PI * (i + 0.75) / (n + 0.5));
        double pp = 0.0;
        for (int it = 0; it < 20; ++it) {
            double p1 = 1.0, p2 = 0.0;
            for (int j = 1; j <= n; ++j) {
                const double p3 = p2;
                p2 = p1;
                p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / j;
            }
            pp = n * (z * p1 - p2) / (z * z - 1.0);
            const double dz = p1 / pp;
            z -= dz;
            if (std::fabs(dz) < 1e-15) break;
        }
        x[i] = -z;
        x[n - 1 - i] = z;
        const double wi = 2.0 / ((1.0 - z * z) * pp * pp);
        w[i] = wi;
        w[n - 1 - i] = wi;
    }
}

// Build uniform C^1 cubic Hermite spline coefficients (c0, c1, c2, c3) on [0, n_seg * h] from values & derivatives.
inline void pack_hermite_spline(int n_seg, double h, const std::vector<double>& f, const std::vector<double>& df,
                                SplineCoef* out) {
    for (int i = 0; i < n_seg; ++i) {
        const double y0 = f[i], y1 = f[i + 1];
        const double m0 = df[i] * h, m1 = df[i + 1] * h;
        const double c0 = y0;
        const double c1 = m0;
        const double c2 = 3.0 * (y1 - y0) - 2.0 * m0 - m1;
        const double c3 = 2.0 * (y0 - y1) + m0 + m1;
        out[i] = {c0, c1, c2, c3};
    }
}

// Build combined C^1 cubic Hermite spline table [3 * T_KNOTS] on b in [0, T_BMAX]:
//   [0 .. T_KNOTS-1]:          T6(b)  and dT6/db
//   [T_KNOTS .. 2*T_KNOTS-1]:  T8(b)  and dT8/db
//   [2*T_KNOTS .. 3*T_KNOTS-1]: T12(b) = int_0^1 2 u^8 exp(-b^2/u^2) du and dT12/db
// Eliminates FP64 exp/erfc from pme_kspace_pair_kernel while keeping exact analytic derivatives for FD virial.
inline std::vector<SplineCoef> build_t_splines() {
    std::vector<double> xi, wi;
    gauss_legendre(32, xi, wi);
    std::vector<double> u(32), w8(32), w6(32);
    for (int j = 0; j < 32; ++j) {
        u[j] = 0.5 * (xi[j] + 1.0);
        const double w = 0.5 * wi[j];
        const double u2 = u[j] * u[j], u6 = u2 * u2 * u2;
        w6[j] = 2.0 * u6 * w;
        w8[j] = 2.0 * u6 * u2 * w;
    }
    const double h = T_BMAX / T_KNOTS;
    std::vector<double> f6(T_KNOTS + 1), df6(T_KNOTS + 1);
    std::vector<double> f8(T_KNOTS + 1), df8(T_KNOTS + 1);
    std::vector<double> f12(T_KNOTS + 1), df12(T_KNOTS + 1);
    for (int i = 0; i <= T_KNOTS; ++i) {
        const double b = i * h;
        const double b2 = b * b, b3 = b2 * b, b4 = b2 * b2;
        const double e = std::exp(-b2);
        const double sp = 1.7724538509055160 * std::erfc(b);
        f6[i] = 2.0 / 3.0 * e * (1.0 - 2.0 * b2) + 4.0 / 3.0 * b3 * sp;
        df6[i] = 4.0 * b2 * sp - 4.0 * b * e;
        f8[i] = e * (0.4 - 4.0 / 15.0 * b2 + 8.0 / 15.0 * b4) - 8.0 / 15.0 * b4 * b * sp;
        df8[i] = e * (-4.0 / 3.0 * b + 8.0 / 3.0 * b3) - 8.0 / 3.0 * b4 * sp;
        double i8 = 0.0, i6 = 0.0;
        for (int j = 0; j < 32; ++j) {
            const double arg = -b2 / (u[j] * u[j]);
            const double ex = arg > -700.0 ? std::exp(arg) : 0.0;
            i8 += ex * w8[j];
            i6 += ex * w6[j];
        }
        f12[i] = i8;
        df12[i] = -2.0 * b * i6;
    }
    std::vector<SplineCoef> out(3 * T_KNOTS);
    pack_hermite_spline(T_KNOTS, h, f6, df6, out.data());
    pack_hermite_spline(T_KNOTS, h, f8, df8, out.data() + T_KNOTS);
    pack_hermite_spline(T_KNOTS, h, f12, df12, out.data() + 2 * T_KNOTS);
    return out;
}

// Host: Casimir-Polder rank-reduced pair channels (r6 <= 4, r8 <= 3, r12 <= 2 for BJ/BJM else 0).
struct PairSplitData {
    int r6 = 0, r8 = 0, r12 = 0;
    std::vector<float> chan6;     // [S, MAXREF, SPLIT_MAX_R6]
    std::vector<float> chan12;    // [S, MAXREF, SPLIT_MAX_R12]
    std::vector<double> lam6;     // [SPLIT_MAX_R6]
    std::vector<double> lam12;    // [SPLIT_MAX_R12]
    std::vector<double> lam_all;  // [r6 + r8 + r12]
};

inline PairSplitData build_pair_split(int S, const std::vector<int>& nref, const std::vector<float>& c6,
                                      const std::vector<float>& q, double s6, double s8, double a1, double a2,
                                      bool is_bj) {
    PairSplitData out;
    std::vector<int> slot_s, slot_a;
    for (int s = 0; s < S; ++s)
        for (int a = 0; a < nref[s]; ++a) { slot_s.push_back(s); slot_a.push_back(a); }
    const int d = (int)slot_s.size();
    std::vector<double> M6((size_t)d * d, 0.0);
    for (int x = 0; x < d; ++x)
        for (int y = 0; y < d; ++y)
            M6[(size_t)x * d + y] = (double)c6[((size_t)slot_s[x] * S + slot_s[y]) * MAXREF * MAXREF +
                                               slot_a[x] * MAXREF + slot_a[y]];

    std::vector<double> ev6, vec6;
    const int need6 = (s6 != 0.0 || s8 != 0.0) ? SPLIT_MAX_R6 : 0;
    const int k6 = sym_eigh_top_k(d, M6, need6, 1e-14, ev6, vec6);
    out.r6 = (s6 != 0.0) ? k6 : 0;
    out.r8 = (s8 != 0.0) ? std::min(SPLIT_MAX_R8, k6) : 0;
    const int k6_store = std::max(out.r6, out.r8);
    out.chan6.assign((size_t)S * MAXREF * SPLIT_MAX_R6, 0.0f);
    out.lam6.assign(SPLIT_MAX_R6, 0.0);
    for (int c = 0; c < k6_store; ++c) {
        out.lam6[c] = ev6[c];
        for (int x = 0; x < d; ++x)
            out.chan6[((size_t)slot_s[x] * MAXREF + slot_a[x]) * SPLIT_MAX_R6 + c] =
                (float)vec6[(size_t)x * k6 + c];
    }

    out.chan12.assign((size_t)S * MAXREF * SPLIT_MAX_R12, 0.0f);
    out.lam12.assign(SPLIT_MAX_R12, 0.0);
    if (is_bj && s6 != 0.0) {
        std::vector<double> M12((size_t)d * d, 0.0);
        for (int x = 0; x < d; ++x) {
            const int sx = slot_s[x];
            for (int y = 0; y < d; ++y) {
                const int sy = slot_s[y];
                const double c6v = M6[(size_t)x * d + y];
                if (c6v > 0.0) {
                    const double f0 = a1 * std::sqrt(3.0 * (double)q[sx] * (double)q[sy]) + a2;
                    const double f2 = f0 * f0;
                    M12[(size_t)x * d + y] = c6v * (f2 * f2 * f2);
                }
            }
        }
        std::vector<double> ev12, vec12;
        out.r12 = sym_eigh_top_k(d, M12, SPLIT_MAX_R12, 1e-14, ev12, vec12);
        for (int c = 0; c < out.r12; ++c) {
            out.lam12[c] = ev12[c];
            for (int x = 0; x < d; ++x)
                out.chan12[((size_t)slot_s[x] * MAXREF + slot_a[x]) * SPLIT_MAX_R12 + c] =
                    (float)vec12[(size_t)x * out.r12 + c];
        }
    }
    for (int c = 0; c < out.r6; ++c) out.lam_all.push_back(out.lam6[c]);
    for (int c = 0; c < out.r8; ++c) out.lam_all.push_back(out.lam6[c]);
    for (int c = 0; c < out.r12; ++c) out.lam_all.push_back(out.lam12[c]);
    return out;
}

// Host: Compact-support C^3 spectral-CN split (r_cn <= 2) with exact cubic Hermite spline for Khat_cn(k).
struct CnSplitData {
    int r_cn = 0;
    double rc_cn = 14.0;
    std::vector<float> u_sp;         // [S * SPLIT_MAX_CN_CH]
    std::vector<float> cn_self_sp;   // [S]
    std::vector<float4> poly_sp;     // [S * S] projected core polynomial (c0, c1, c2, c3) in u = (r / rc_cn)^2
    std::vector<SplineCoef> khat_sp;    // [3 * CN_KNOTS]: splines for (0,0), (0,1), (1,1) on k in [0, CN_KMAX]
};

inline CnSplitData build_cn_split(int S, const std::vector<float>& rcov, double rc_cn, double cn_cut) {
    CnSplitData out;
    out.rc_cn = rc_cn;
    const double sw = CN_SW_WIDTH;
    // Exact mid satisfying mid^3/3 + mid * sw^2 / 28 = cn_cut^3 / 3 (volume-matched quintic taper W(r))
    double mid = cn_cut;
    const double target = (cn_cut * cn_cut * cn_cut) / 3.0;
    for (int it = 0; it < 16; ++it) {
        const double f = (mid * mid * mid) / 3.0 + mid * (sw * sw) / 28.0 - target;
        const double df = mid * mid + (sw * sw) / 28.0;
        mid -= f / df;
    }
    const double r_w0 = mid - 0.5 * sw;
    const double r_w1 = mid + 0.5 * sw;

    // 1. Exact C^3 even core polynomial poly[a, b, 0..3] matching f_CN, f', f'', f''' at r = rc_cn
    std::vector<double> poly((size_t)S * S * 4, 0.0);
    for (int a = 0; a < S; ++a) {
        for (int b = 0; b < S; ++b) {
            const double rco = (double)rcov[a] + (double)rcov[b];
            const double z = 16.0 * (rco / rc_cn - 1.0);
            const double sig = 1.0 / (1.0 + std::exp(-z));
            const double s1 = sig * (1.0 - sig);
            const double s2 = s1 * (1.0 - 2.0 * sig);
            const double s3 = s2 * (1.0 - 2.0 * sig) - 2.0 * s1 * s1;
            const double inv_r = 1.0 / rc_cn;
            const double z1 = -16.0 * rco * inv_r * inv_r;
            const double z2 = -2.0 * z1 * inv_r;
            const double z3 = -3.0 * z2 * inv_r;
            const double f0 = sig;
            const double f1 = s1 * z1;
            const double f2 = s2 * z1 * z1 + s1 * z2;
            const double f3 = s3 * z1 * z1 * z1 + 3.0 * s2 * z1 * z2 + s1 * z3;
            const double g0 = f0;
            const double g1 = 0.5 * rc_cn * f1;
            const double g2 = 0.25 * rc_cn * rc_cn * f2 - 0.5 * g1;
            const double g3 = 0.125 * rc_cn * rc_cn * rc_cn * f3 - 1.5 * g2;
            const double a0 = g0, a1 = g1, a2 = 0.5 * g2, a3 = g3 / 6.0;
            double* dst = &poly[((size_t)a * S + b) * 4];
            dst[0] = a0 - a1 + a2 - a3;
            dst[1] = a1 - 2.0 * a2 + 3.0 * a3;
            dst[2] = a2 - 3.0 * a3;
            dst[3] = a3;
        }
    }

    // 2. Gauss-Legendre quadrature on [0, rc_cn] (48 pt) and [rc_cn, r_w1] (128 pt)
    const int n1 = 48, n2 = 128, nq = n1 + n2;
    std::vector<double> x1, w1, x2, w2;
    gauss_legendre(n1, x1, w1);
    gauss_legendre(n2, x2, w2);
    std::vector<double> rq(nq), wq(nq), W2(n2);
    for (int i = 0; i < n1; ++i) {
        rq[i] = 0.5 * rc_cn * (x1[i] + 1.0);
        wq[i] = 0.5 * rc_cn * w1[i];
    }
    for (int i = 0; i < n2; ++i) {
        const double r = 0.5 * (r_w1 - rc_cn) * (x2[i] + 1.0) + rc_cn;
        rq[n1 + i] = r;
        wq[n1 + i] = 0.5 * (r_w1 - rc_cn) * w2[i];
        const double t = std::min(1.0, std::max(0.0, (r - r_w0) / (r_w1 - r_w0)));
        W2[i] = 1.0 - t * t * t * (10.0 - 15.0 * t + 6.0 * t * t);
    }

    std::vector<double> psi_q((size_t)S * S * nq, 0.0);
    for (int a = 0; a < S; ++a) {
        for (int b = 0; b < S; ++b) {
            const double* c = &poly[((size_t)a * S + b) * 4];
            const double rco = (double)rcov[a] + (double)rcov[b];
            double* dst = &psi_q[((size_t)a * S + b) * nq];
            for (int i = 0; i < n1; ++i) {
                const double u = (rq[i] / rc_cn) * (rq[i] / rc_cn);
                dst[i] = c[0] + u * (c[1] + u * (c[2] + u * c[3]));
            }
            for (int i = 0; i < n2; ++i) {
                const double r = rq[n1 + i];
                dst[n1 + i] = (1.0 / (1.0 + std::exp(-16.0 * (rco / r - 1.0)))) * W2[i];
            }
        }
    }

    // 3. Separable species modes U[S, r_cn] (r_cn <= 2) via S x S outer-shell Gram eigendecomposition
    std::vector<double> G((size_t)S * S, 0.0);
    for (int a = 0; a < S; ++a) {
        for (int ap = a; ap < S; ++ap) {
            double s = 0.0;
            for (int b = 0; b < S; ++b) {
                const double* pa = &psi_q[((size_t)a * S + b) * nq + n1];
                const double* pap = &psi_q[((size_t)ap * S + b) * nq + n1];
                for (int i = 0; i < n2; ++i) {
                    const double wt = rq[n1 + i] * rq[n1 + i] * wq[n1 + i];
                    s += pa[i] * pap[i] * wt;
                }
            }
            G[(size_t)a * S + ap] = G[(size_t)ap * S + a] = s;
        }
    }
    std::vector<double> gev, Ucol;
    const int r_cn = sym_eigh_top_k(S, G, SPLIT_MAX_CN_CH, 1e-14, gev, Ucol);
    out.r_cn = r_cn;
    out.u_sp.assign((size_t)S * SPLIT_MAX_CN_CH, 0.0f);
    std::vector<double> Ud((size_t)S * r_cn, 0.0);
    for (int a = 0; a < S; ++a)
        for (int p = 0; p < r_cn; ++p) {
            const double v = Ucol[(size_t)a * r_cn + p];
            Ud[(size_t)a * r_cn + p] = v;
            out.u_sp[(size_t)a * SPLIT_MAX_CN_CH + p] = (float)v;
        }

    // 4. Project poly_core[p, q, 0..3] and psi_core_q[p, q, iq] onto U
    double poly_core[2][2][4] = {};
    for (int p = 0; p < r_cn; ++p)
        for (int q = 0; q < r_cn; ++q)
            for (int c = 0; c < 4; ++c) {
                double s = 0.0;
                for (int a = 0; a < S; ++a)
                    for (int b = 0; b < S; ++b)
                        s += Ud[(size_t)a * r_cn + p] * poly[((size_t)a * S + b) * 4 + c] * Ud[(size_t)b * r_cn + q];
                poly_core[p][q][c] = s;
            }
    // Symmetrize
    for (int c = 0; c < 4; ++c) {
        const double m = 0.5 * (poly_core[0][1][c] + poly_core[1][0][c]);
        poly_core[0][1][c] = poly_core[1][0][c] = m;
    }

    // Reconstruct per-species-pair projected core polynomial and self value
    out.poly_sp.resize((size_t)S * S);
    out.cn_self_sp.resize(S);
    for (int a = 0; a < S; ++a) {
        for (int b = 0; b < S; ++b) {
            double cc[4] = {0.0, 0.0, 0.0, 0.0};
            for (int p = 0; p < r_cn; ++p)
                for (int q = 0; q < r_cn; ++q) {
                    const double upq = Ud[(size_t)a * r_cn + p] * Ud[(size_t)b * r_cn + q];
                    for (int c = 0; c < 4; ++c) cc[c] += upq * poly_core[p][q][c];
                }
            out.poly_sp[(size_t)a * S + b] = make_float4((float)cc[0], (float)cc[1], (float)cc[2], (float)cc[3]);
            if (a == b) out.cn_self_sp[a] = (float)cc[0];
        }
    }

    // Project psi_core_q for the 3 symmetric entries: e=0 -> (0,0), e=1 -> (0,1), e=2 -> (1,1)
    std::vector<double> psi_core(3 * (size_t)nq, 0.0);
    const int ep[3] = {0, 0, 1}, eq[3] = {0, 1, 1};
    for (int e = 0; e < 3; ++e) {
        if (ep[e] >= r_cn || eq[e] >= r_cn) continue;
        for (int iq = 0; iq < nq; ++iq) {
            double s = 0.0;
            for (int a = 0; a < S; ++a) {
                const double ua = Ud[(size_t)a * r_cn + ep[e]];
                for (int b = 0; b < S; ++b)
                    s += ua * psi_q[((size_t)a * S + b) * nq + iq] * Ud[(size_t)b * r_cn + eq[e]];
            }
            psi_core[(size_t)e * nq + iq] = s;
        }
    }

    // 5. Exact 3D Hankel transform Khat(k) and dKhat/dk on uniform grid k_m = m * dk (m = 0..CN_KNOTS)
    //    using fast complex recurrence e^{i m dk r_q} (renormalized every 64 steps; < 0.2 ms on 1 core).
    const double dk = CN_KMAX / CN_KNOTS;
    std::vector<double> f_k[3], df_k[3];
    for (int e = 0; e < 3; ++e) {
        f_k[e].assign(CN_KNOTS + 1, 0.0);
        df_k[e].assign(CN_KNOTS + 1, 0.0);
    }
    for (int iq = 0; iq < nq; ++iq) {
        const double r = rq[iq];
        const double wt0 = 4.0 * M_PI * r * r * wq[iq];
        const double wt1 = -4.0 * M_PI * r * r * r * wq[iq];
        const double p0 = psi_core[0 * nq + iq];
        const double p1 = psi_core[1 * nq + iq];
        const double p2 = psi_core[2 * nq + iq];
        const double dth = dk * r;
        const double cd = std::cos(dth), sd = std::sin(dth);
        double cs = 1.0, sn = 0.0;
        // m = 0: j0(0) = 1, j1(0) = 0
        f_k[0][0] += p0 * wt0;
        f_k[1][0] += p1 * wt0;
        f_k[2][0] += p2 * wt0;
        for (int m = 1; m <= CN_KNOTS; ++m) {
            if ((m & 63) == 0) {
                const double th = (double)m * dth;
                cs = std::cos(th);
                sn = std::sin(th);
            } else {
                const double ncs = cs * cd - sn * sd;
                const double nsn = sn * cd + cs * sd;
                cs = ncs;
                sn = nsn;
            }
            const double kr = (double)m * dth;
            const double j0 = sn / kr;
            const double j1 = (kr > 1e-3) ? (j0 - cs) / kr : (kr / 3.0 - (kr * kr * kr) / 30.0);
            const double a0 = j0 * wt0;
            const double a1 = j1 * wt1;
            f_k[0][m] += p0 * a0;   df_k[0][m] += p0 * a1;
            f_k[1][m] += p1 * a0;   df_k[1][m] += p1 * a1;
            f_k[2][m] += p2 * a0;   df_k[2][m] += p2 * a1;
        }
    }
    out.khat_sp.resize(3 * (size_t)CN_KNOTS);
    for (int e = 0; e < 3; ++e)
        pack_hermite_spline(CN_KNOTS, dk, f_k[e], df_k[e], out.khat_sp.data() + (size_t)e * CN_KNOTS);
    return out;
}

// Host: half-space integer k indices (k = 0 first) within kmax for direct k-sum reference.
inline std::vector<int3> split_kset_kmax(const double cell_A[9], double kmax) {
    double c[9];
    for (int k = 0; k < 9; ++k) c[k] = cell_A[k] / BOHR;
    int M[3];
    for (int a = 0; a < 3; ++a) {
        const double len = std::sqrt(c[3 * a] * c[3 * a] + c[3 * a + 1] * c[3 * a + 1] + c[3 * a + 2] * c[3 * a + 2]);
        M[a] = (int)std::ceil(kmax * len / (2.0 * M_PI));
    }
    const double det = c[0] * (c[4] * c[8] - c[5] * c[7]) - c[1] * (c[3] * c[8] - c[5] * c[6]) +
                       c[2] * (c[3] * c[7] - c[4] * c[6]);
    double inv[9];
    inv[0] = (c[4] * c[8] - c[5] * c[7]) / det; inv[1] = (c[2] * c[7] - c[1] * c[8]) / det;
    inv[2] = (c[1] * c[5] - c[2] * c[4]) / det; inv[3] = (c[5] * c[6] - c[3] * c[8]) / det;
    inv[4] = (c[0] * c[8] - c[2] * c[6]) / det; inv[5] = (c[2] * c[3] - c[0] * c[5]) / det;
    inv[6] = (c[3] * c[7] - c[4] * c[6]) / det; inv[7] = (c[1] * c[6] - c[0] * c[7]) / det;
    inv[8] = (c[0] * c[4] - c[1] * c[3]) / det;
    std::vector<int3> out{make_int3(0, 0, 0)};
    for (int x = 0; x <= M[0]; ++x)
        for (int y = -M[1]; y <= M[1]; ++y)
            for (int z = -M[2]; z <= M[2]; ++z) {
                if (x == 0 && (y < 0 || (y == 0 && z <= 0))) continue;
                const double kx = 2 * M_PI * (inv[0] * x + inv[1] * y + inv[2] * z);
                const double ky = 2 * M_PI * (inv[3] * x + inv[4] * y + inv[5] * z);
                const double kz = 2 * M_PI * (inv[6] * x + inv[7] * y + inv[8] * z);
                if (kx * kx + ky * ky + kz * kz <= kmax * kmax) out.push_back(make_int3(x, y, z));
            }
    return out;
}

inline std::vector<int3> split_kset(const double cell_A[9], double beta) {
    return split_kset_kmax(cell_A, 2.0 * beta * SPLIT_B_MAX * 1.25);
}
