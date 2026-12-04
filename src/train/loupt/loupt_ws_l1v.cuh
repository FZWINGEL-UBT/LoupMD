// Loup-T V16-A: Zero-Atomic --l0-vec 1 Commuted Clebsch-Gordan L1 Forward & Backward Kernels
// Included inside namespace loupt::ws from loupt_ws_part.cu (PART == 0 only -> fast incremental builds!).
//
// Mathematical identity (machine-epsilon verified for BOTH R2=false and R2=true):
//   Gvx0  [slot 0]    = sum_j (u . V_j) * phi[n]
//   Gvx1_0[slot 1..3] = sum_j sqrt(3) * V_j[m] * phi[n]
//   Gvx1_1[slot 4..6] = sum_j sqrt(15/2) * ((u . V_j) * u - (1/3) * |u|^2 * V_j)[m] * phi[n]   (L == 2)
//   Gvx2  [slot 7..11]= sum_j l2adj(sqrt(3) * u outer V_j)[m] * phi[n]                         (L == 2)
// Eliminates the 108-entry Gvc tensor and all Y_2m evaluations completely!
#pragma once

template <int L, int SP, bool R2>
__global__ void __launch_bounds__(128, (L == 2) ? 4 : 6) k_ws_l1v_fwd(
    int Np, const int* __restrict__ orig_of,
    const int* __restrict__ w_off, const float4* __restrict__ vec_ws,
    const float4* __restrict__ sp0_in,
    WsWeights W,
    float4* __restrict__ Gvx_out) {
    __shared__ float4 sSh[kWsE4 ? 32 : 1];
    if constexpr (kWsE4) {
        if (threadIdx.x < 32) sSh[threadIdx.x] = W.sh[threadIdx.x];
        __syncthreads();
    }
    const int i = blockIdx.x * 128 + threadIdx.x;
    if (i >= Np || orig_of[i] < 0) return;
    const int w = i >> 5, lane = i & 31;
    const float4 pi = kWsE4 ? __ldg(W.pos_s + i) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    constexpr float S3    = 1.7320508075688772f;
    constexpr float S15_2 = 2.7386127875258306f;  // sqrt(15/2)
    constexpr float S32   = 1.2247448713915890f;  // sqrt(3/2)
    constexpr float S12   = 0.7071067811865475f;  // 1/sqrt(2)

    float g0[4] = {};
    float g10[3][4] = {};
    float g11[L == 2 ? 3 : 1][4] = {};
    float g2[L == 2 ? 5 : 1][4] = {};

    constexpr int NS = (SP == 0) ? 1 : SP;
    for (int s = 0; s < NS; ++s) {
        const int e0 = (SP == 0) ? w_off[2 * w]     : w_off[w * (SP + 1) + s];
        const int e1 = (SP == 0) ? w_off[2 * w + 1] : w_off[w * (SP + 1) + s + 1];
#pragma unroll 1
        for (int r = e0; r < e1; ++r) {
            int j; float vx, vy, vz;
            if (!ws_load_edge<kWsE4>(vec_ws, W.eid1, (size_t)r * 32 + lane, pi, W.pos_s, sSh, j, vx, vy, vz)) continue;
            float ir, ux, uy, uz, phi[4], dp_u[4];
            if (!ws_edge_geo<4, false, R2, false>(vx, vy, vz, W.rc1, W.irc1, 0.0f, 0.0f, 0.0f, 0.0f, W.warp, ir, ux, uy, uz, phi, dp_u)) continue;
            const float4 spj = __ldg(sp0_in + j);
            const float Vx = spj.x, Vy = spj.y, Vz = spj.z;
            const float uV = ux * Vx + uy * Vy + uz * Vz;
            const float sVx = S3 * Vx, sVy = S3 * Vy, sVz = S3 * Vz;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const float pn = phi[n];
                g0[n]     = fmaf(uV,  pn, g0[n]);
                g10[0][n] = fmaf(sVx, pn, g10[0][n]);
                g10[1][n] = fmaf(sVy, pn, g10[1][n]);
                g10[2][n] = fmaf(sVz, pn, g10[2][n]);
            }
            if constexpr (L == 2) {
                const float u2 = R2 ? (ux * ux + uy * uy + uz * uz) : 1.0f;
                const float c13 = -(1.0f / 3.0f) * u2;
                const float w0 = S15_2 * fmaf(uV, ux, c13 * Vx);
                const float w1 = S15_2 * fmaf(uV, uy, c13 * Vy);
                const float w2 = S15_2 * fmaf(uV, uz, c13 * Vz);
                const float q0 = S32 * (ux * Vz + uz * Vx);
                const float q1 = S32 * (ux * Vy + uy * Vx);
                const float q2 = S12 * (2.0f * uy * Vy - ux * Vx - uz * Vz);
                const float q3 = S32 * (uy * Vz + uz * Vy);
                const float q4 = S32 * (uz * Vz - ux * Vx);
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const float pn = phi[n];
                    g11[0][n] = fmaf(w0, pn, g11[0][n]);
                    g11[1][n] = fmaf(w1, pn, g11[1][n]);
                    g11[2][n] = fmaf(w2, pn, g11[2][n]);
                    g2[0][n]  = fmaf(q0, pn, g2[0][n]);
                    g2[1][n]  = fmaf(q1, pn, g2[1][n]);
                    g2[2][n]  = fmaf(q2, pn, g2[2][n]);
                    g2[3][n]  = fmaf(q3, pn, g2[3][n]);
                    g2[4][n]  = fmaf(q4, pn, g2[4][n]);
                }
            }
        }
    }

    Gvx_out[(size_t)0 * Np + i] = make_float4(g0[0], g0[1], g0[2], g0[3]);
#pragma unroll
    for (int m = 0; m < 3; ++m)
        Gvx_out[(size_t)(1 + m) * Np + i] = make_float4(g10[m][0], g10[m][1], g10[m][2], g10[m][3]);
    if constexpr (L == 2) {
#pragma unroll
        for (int m = 0; m < 3; ++m)
            Gvx_out[(size_t)(4 + m) * Np + i] = make_float4(g11[m][0], g11[m][1], g11[m][2], g11[m][3]);
#pragma unroll
        for (int m = 0; m < 5; ++m)
            Gvx_out[(size_t)(7 + m) * Np + i] = make_float4(g2[m][0], g2[m][1], g2[m][2], g2[m][3]);
    }
}

template <int L, int SP, int DG_MODE, bool R2>
__global__ void __launch_bounds__(128, (L == 2 && DG_MODE > 0) ? 5 : ((L == 2) ? 4 : 6)) k_ws_l1v_bwd(
    int Np, const int* __restrict__ orig_of,
    const int* __restrict__ w_off, const float4* __restrict__ vec_ws,
    const float4* __restrict__ sp0_in,
    const float4* __restrict__ dGvx_f, const uint4* __restrict__ dGvx_16,
    const float* __restrict__ dS0_in,
    WsWeights W,
    float* __restrict__ F,
    float4* __restrict__ dSP0_out, uint4* __restrict__ dSP0_16_out) {
    constexpr int NSLOTS = (L == 2) ? 12 : 4;
    constexpr int NQ16   = NSLOTS / 2;  // 6 for L=2, 2 for L=1
    __shared__ float4 sSh[kWsE4 ? 32 : 1];
    // Thread-private 0-bank-conflict staging of dGvx[i] (ZERO __syncthreads()!)
    __shared__ float    sGi_f[(DG_MODE == 0) ? (NSLOTS * 4) : 1][(DG_MODE == 0) ? 128 : 1];
    __shared__ uint32_t sGi_h[(DG_MODE > 0)  ? (NSLOTS * 2) : 1][(DG_MODE > 0)  ? 128 : 1];

    const int tid = threadIdx.x;
    if constexpr (kWsE4) {
        if (tid < 32) sSh[tid] = W.sh[tid];
        __syncthreads();
    }
    const int i = blockIdx.x * 128 + tid;
    if (i >= Np) return;
    if (orig_of[i] < 0) {
        if constexpr (DG_MODE == 0) dSP0_out[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        else                        reinterpret_cast<uint2*>(dSP0_16_out)[i] = make_uint2(0u, 0u);
        return;
    }

    if constexpr (DG_MODE == 0) {
#pragma unroll
        for (int s = 0; s < NSLOTS; ++s) {
            const float4 v = __ldg(dGvx_f + (size_t)i * NSLOTS + s);
            sGi_f[s * 4 + 0][tid] = v.x; sGi_f[s * 4 + 1][tid] = v.y;
            sGi_f[s * 4 + 2][tid] = v.z; sGi_f[s * 4 + 3][tid] = v.w;
        }
    } else {
#pragma unroll
        for (int q = 0; q < NQ16; ++q) {
            const uint4 u = __ldg(dGvx_16 + (size_t)i * NQ16 + q);
            sGi_h[q * 4 + 0][tid] = u.x; sGi_h[q * 4 + 1][tid] = u.y;
            sGi_h[q * 4 + 2][tid] = u.z; sGi_h[q * 4 + 3][tid] = u.w;
        }
    }

    const int w = i >> 5, lane = i & 31;
    const float4 pi = kWsE4 ? __ldg(W.pos_s + i) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 spi = __ldg(sp0_in + i);
    const float Vix = spi.x, Viy = spi.y, Viz = spi.z;

    constexpr float S3    = 1.7320508075688772f;
    constexpr float S15_2 = 2.7386127875258306f;
    constexpr float S32   = 1.2247448713915890f;
    constexpr float S12   = 0.7071067811865475f;
    constexpr float IS2   = 0.7071067811865475f;
    constexpr float IS6   = 0.4082482904638630f;

    float fx = 0.0f, fy = 0.0f, fz = 0.0f;
    float dVx = 0.0f, dVy = 0.0f, dVz = 0.0f;

    auto dot_si = [&](int sl, const float (&phi)[4], const float (&dphi)[4], float& val, float& dval) {
        float g0, g1, g2, g3;
        if constexpr (DG_MODE == 0) {
            g0 = sGi_f[sl * 4 + 0][tid]; g1 = sGi_f[sl * 4 + 1][tid];
            g2 = sGi_f[sl * 4 + 2][tid]; g3 = sGi_f[sl * 4 + 3][tid];
        } else {
            unp_h2(sGi_h[sl * 2 + 0][tid], g0, g1);
            unp_h2(sGi_h[sl * 2 + 1][tid], g2, g3);
        }
        val  = fmaf(g0, phi[0],  fmaf(g1, phi[1],  fmaf(g2, phi[2],  g3 * phi[3])));
        dval = fmaf(g0, dphi[0], fmaf(g1, dphi[1], fmaf(g2, dphi[2], g3 * dphi[3])));
    };

    auto dot_j2 = [&](int j, int q, const float (&phi)[4], const float (&dphi)[4],
                      float& v0, float& dv0, float& v1, float& dv1) {
        float a0, a1, a2, a3, b0, b1, b2, b3;
        if constexpr (DG_MODE == 0) {
            const float4 f0 = __ldg(dGvx_f + (size_t)j * NSLOTS + 2 * q + 0);
            const float4 f1 = __ldg(dGvx_f + (size_t)j * NSLOTS + 2 * q + 1);
            a0 = f0.x; a1 = f0.y; a2 = f0.z; a3 = f0.w;
            b0 = f1.x; b1 = f1.y; b2 = f1.z; b3 = f1.w;
        } else {
            const uint4 u = __ldg(dGvx_16 + (size_t)j * NQ16 + q);
            unp_h2(u.x, a0, a1); unp_h2(u.y, a2, a3);
            unp_h2(u.z, b0, b1); unp_h2(u.w, b2, b3);
        }
        v0  = fmaf(a0, phi[0],  fmaf(a1, phi[1],  fmaf(a2, phi[2],  a3 * phi[3])));
        dv0 = fmaf(a0, dphi[0], fmaf(a1, dphi[1], fmaf(a2, dphi[2], a3 * dphi[3])));
        v1  = fmaf(b0, phi[0],  fmaf(b1, phi[1],  fmaf(b2, phi[2],  b3 * phi[3])));
        dv1 = fmaf(b0, dphi[0], fmaf(b1, dphi[1], fmaf(b2, dphi[2], b3 * dphi[3])));
    };

    constexpr int NS = (SP == 0) ? 1 : SP;
    for (int s = 0; s < NS; ++s) {
        const int e0 = (SP == 0) ? w_off[2 * w]     : w_off[w * (SP + 1) + s];
        const int e1 = (SP == 0) ? w_off[2 * w + 1] : w_off[w * (SP + 1) + s + 1];
#pragma unroll 1
        for (int r = e0; r < e1; ++r) {
            int j; float vx, vy, vz;
            if (!ws_load_edge<kWsE4>(vec_ws, W.eid1, (size_t)r * 32 + lane, pi, W.pos_s, sSh, j, vx, vy, vz)) continue;
            float ir, ux, uy, uz, phi[4], dphi[4];
            if (!ws_edge_geo<4, true, R2, false>(vx, vy, vz, W.rc1, W.irc1, 0.0f, 0.0f, 0.0f, 0.0f, W.warp, ir, ux, uy, uz, phi, dphi)) continue;
            const float4 spj = __ldg(sp0_in + j);
            const float Vjx = spj.x, Vjy = spj.y, Vjz = spj.z;
            const float u2  = R2 ? (ux * ux + uy * uy + uz * uz) : 1.0f;
            const float uVj = ux * Vjx + uy * Vjy + uz * Vjz;
            const float uVi = ux * Vix + uy * Viy + uz * Viz;

            // Stream slots 0..3 (l=0 and l=1 blk 0)
            float a0, ap0, a10x, ap10x, a10y, ap10y, a10z, ap10z;
            dot_si(0, phi, dphi, a0, ap0);
            dot_si(1, phi, dphi, a10x, ap10x);
            dot_si(2, phi, dphi, a10y, ap10y);
            dot_si(3, phi, dphi, a10z, ap10z);

            float b0, bp0, b10x, bp10x, b10y, bp10y, b10z, bp10z;
            dot_j2(j, 0, phi, dphi, b0, bp0, b10x, bp10x);
            dot_j2(j, 1, phi, dphi, b10y, bp10y, b10z, bp10z);

            // dV_i from l=0 and l=1 blk 0
            dVx = fmaf(-b0, ux, fmaf(S3, b10x, dVx));
            dVy = fmaf(-b0, uy, fmaf(S3, b10y, dVy));
            dVz = fmaf(-b0, uz, fmaf(S3, b10z, dVz));

            // Bij + Bji and Gij - Gji from l=0 & l=1 blk 0 (note u_ji = -u!)
            float B_tot = ap0 * uVj - bp0 * uVi
                        + S3 * (ap10x * Vjx + ap10y * Vjy + ap10z * Vjz
                              + bp10x * Vix + bp10y * Viy + bp10z * Viz);
            float Gx = a0 * Vjx - b0 * Vix;
            float Gy = a0 * Vjy - b0 * Viy;
            float Gz = a0 * Vjz - b0 * Viz;

            if constexpr (L == 2) {
                float a11x, ap11x, a11y, ap11y, a11z, ap11z;
                float a20, ap20, a21, ap21, a22, ap22, a23, ap23, a24, ap24;
                dot_si(4,  phi, dphi, a11x, ap11x);
                dot_si(5,  phi, dphi, a11y, ap11y);
                dot_si(6,  phi, dphi, a11z, ap11z);
                dot_si(7,  phi, dphi, a20,  ap20);
                dot_si(8,  phi, dphi, a21,  ap21);
                dot_si(9,  phi, dphi, a22,  ap22);
                dot_si(10, phi, dphi, a23,  ap23);
                dot_si(11, phi, dphi, a24,  ap24);

                float b11x, bp11x, b11y, bp11y, b11z, bp11z;
                float b20, bp20, b21, bp21, b22, bp22, b23, bp23, b24, bp24;
                dot_j2(j, 2, phi, dphi, b11x, bp11x, b11y, bp11y);
                dot_j2(j, 3, phi, dphi, b11z, bp11z, b20,  bp20);
                dot_j2(j, 4, phi, dphi, b21,  bp21,  b22,  bp22);
                dot_j2(j, 5, phi, dphi, b23,  bp23,  b24,  bp24);

                const float c13 = -(1.0f / 3.0f) * u2;
                // l=1 blk 1: dV_i += S15_2 * ((b11 . u) * u - (1/3) u^2 * b11)
                const float b11u = b11x * ux + b11y * uy + b11z * uz;
                dVx = fmaf(S15_2, fmaf(b11u, ux, c13 * b11x), dVx);
                dVy = fmaf(S15_2, fmaf(b11u, uy, c13 * b11y), dVy);
                dVz = fmaf(S15_2, fmaf(b11u, uz, c13 * b11z), dVz);

                // l=2: dV_i -= S3 * M(b2) * u
                const float mb00 = -IS6 * b22 - IS2 * b24, mb11 = 2.0f * IS6 * b22, mb22 = -IS6 * b22 + IS2 * b24;
                const float mb01 = IS2 * b21, mb02 = IS2 * b20, mb12 = IS2 * b23;
                dVx = fmaf(-S3, mb00 * ux + mb01 * uy + mb02 * uz, dVx);
                dVy = fmaf(-S3, mb01 * ux + mb11 * uy + mb12 * uz, dVy);
                dVz = fmaf(-S3, mb02 * ux + mb12 * uy + mb22 * uz, dVz);

                // l=1 blk 1 radial B_tot: even in u!
                const float ap11u = ap11x * ux + ap11y * uy + ap11z * uz;
                const float ap11V = ap11x * Vjx + ap11y * Vjy + ap11z * Vjz;
                const float bp11u = bp11x * ux + bp11y * uy + bp11z * uz;
                const float bp11V = bp11x * Vix + bp11y * Viy + bp11z * Viz;
                B_tot = fmaf(S15_2, fmaf(ap11u, uVj, c13 * ap11V) + fmaf(bp11u, uVi, c13 * bp11V), B_tot);

                // l=1 blk 1 angular Gij - Gji: note G(c11, V, -u) = -G(c11, V, +u) => Gij - Gji = G_ij(+u) + G_ji(+u)!!
                const float a11u = a11x * ux + a11y * uy + a11z * uz;
                const float a11V = a11x * Vjx + a11y * Vjy + a11z * Vjz;
                const float b11V = b11x * Vix + b11y * Viy + b11z * Viz;
                const float c23_ab = -(2.0f / 3.0f) * (a11V + b11V);
                Gx = fmaf(S15_2, a11u * Vjx + uVj * a11x + b11u * Vix + uVi * b11x + c23_ab * ux, Gx);
                Gy = fmaf(S15_2, a11u * Vjy + uVj * a11y + b11u * Viy + uVi * b11y + c23_ab * uy, Gy);
                Gz = fmaf(S15_2, a11u * Vjz + uVj * a11z + b11u * Viz + uVi * b11z + c23_ab * uz, Gz);

                // l=2 radial B_tot: q5 is odd in u => ap2 . q5(+u, Vj) - bp2 . q5(+u, Vi)
                const float qj0 = S32 * (ux * Vjz + uz * Vjx);
                const float qj1 = S32 * (ux * Vjy + uy * Vjx);
                const float qj2 = S12 * (2.0f * uy * Vjy - ux * Vjx - uz * Vjz);
                const float qj3 = S32 * (uy * Vjz + uz * Vjy);
                const float qj4 = S32 * (uz * Vjz - ux * Vjx);
                const float qi0 = S32 * (ux * Viz + uz * Vix);
                const float qi1 = S32 * (ux * Viy + uy * Vix);
                const float qi2 = S12 * (2.0f * uy * Viy - ux * Vix - uz * Viz);
                const float qi3 = S32 * (uy * Viz + uz * Viy);
                const float qi4 = S32 * (uz * Viz - ux * Vix);
                B_tot += (ap20 * qj0 + ap21 * qj1 + ap22 * qj2 + ap23 * qj3 + ap24 * qj4)
                       - (bp20 * qi0 + bp21 * qi1 + bp22 * qi2 + bp23 * qi3 + bp24 * qi4);

                // l=2 angular Gij - Gji: S3 * (M(a2)*Vj - M(b2)*Vi)
                const float ma00 = -IS6 * a22 - IS2 * a24, ma11 = 2.0f * IS6 * a22, ma22 = -IS6 * a22 + IS2 * a24;
                const float ma01 = IS2 * a21, ma02 = IS2 * a20, ma12 = IS2 * a23;
                Gx = fmaf(S3, (ma00 * Vjx + ma01 * Vjy + ma02 * Vjz) - (mb00 * Vix + mb01 * Viy + mb02 * Viz), Gx);
                Gy = fmaf(S3, (ma01 * Vjx + ma11 * Vjy + ma12 * Vjz) - (mb01 * Vix + mb11 * Viy + mb12 * Viz), Gy);
                Gz = fmaf(S3, (ma02 * Vjx + ma12 * Vjy + ma22 * Vjz) - (mb02 * Vix + mb12 * Viy + mb22 * Viz), Gz);
            }

            if constexpr (R2) {
                fx = fmaf(-ir, Gx, fmaf(-B_tot, ux, fx));
                fy = fmaf(-ir, Gy, fmaf(-B_tot, uy, fy));
                fz = fmaf(-ir, Gz, fmaf(-B_tot, uz, fz));
            } else {
                const float cu = B_tot - ir * (ux * Gx + uy * Gy + uz * Gz);
                fx = fmaf(-ir, Gx, fmaf(-cu, ux, fx));
                fy = fmaf(-ir, Gy, fmaf(-cu, uy, fy));
                fz = fmaf(-ir, Gz, fmaf(-cu, uz, fz));
            }
        }
    }

    F[3 * i + 0] += fx;
    F[3 * i + 1] += fy;
    F[3 * i + 2] += fz;
    const float dsi = dS0_in ? __ldg(dS0_in + i) : 0.0f;
    if constexpr (DG_MODE == 0) {
        dSP0_out[i] = make_float4(dVx, dVy, dVz, dsi);
    } else {
        reinterpret_cast<uint2*>(dSP0_16_out)[i] = make_uint2(pk_h2(dVx, dVy), pk_h2(dVz, dsi));
    }
}

// =========================================================================
// V19-B: Zero-Atomic 2nd Scalar Channel (C0nl == 2) L1 Forward & Backward Kernels
// Stores G_s2 into chunk ch = W.l0vec_n of W.Gvx (slots 0..3 for L=1, 0..8 for L=2).
// =========================================================================

template <int L, int SP, bool R2>
__global__ void __launch_bounds__(128, 6) k_ws_l1s2_fwd(
    int Np, const int* __restrict__ orig_of,
    const int* __restrict__ w_off, const float4* __restrict__ vec_ws,
    const float* __restrict__ s2_in,
    WsWeights W,
    float4* __restrict__ Gvx_s2_out) {
    __shared__ float4 sSh[kWsE4 ? 32 : 1];
    if constexpr (kWsE4) {
        if (threadIdx.x < 32) sSh[threadIdx.x] = W.sh[threadIdx.x];
        __syncthreads();
    }
    const int i = blockIdx.x * 128 + threadIdx.x;
    if (i >= Np || orig_of[i] < 0) return;
    const int w = i >> 5, lane = i & 31;
    const float4 pi = kWsE4 ? __ldg(W.pos_s + i) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    constexpr int NLM = (L == 2) ? 9 : 4;
    constexpr float S3  = 1.7320508075688772f;
    constexpr float S5  = 2.2360679774997898f;
    constexpr float S15 = 3.8729833462074170f;

    float g[NLM][4] = {};

    constexpr int NS = (SP == 0) ? 1 : SP;
    for (int s = 0; s < NS; ++s) {
        const int e0 = (SP == 0) ? w_off[2 * w]     : w_off[w * (SP + 1) + s];
        const int e1 = (SP == 0) ? w_off[2 * w + 1] : w_off[w * (SP + 1) + s + 1];
#pragma unroll 1
        for (int r = e0; r < e1; ++r) {
            int j; float vx, vy, vz;
            if (!ws_load_edge<kWsE4>(vec_ws, W.eid1, (size_t)r * 32 + lane, pi, W.pos_s, sSh, j, vx, vy, vz)) continue;
            float ir, ux, uy, uz, phi[4], dp_u[4];
            if (!ws_edge_geo<4, false, R2, false>(vx, vy, vz, W.rc1, W.irc1, 0.0f, 0.0f, 0.0f, 0.0f, W.warp, ir, ux, uy, uz, phi, dp_u)) continue;
            const float sj = __ldg(s2_in + j);
            float y[NLM];
            y[0] = sj;
            y[1] = (S3 * sj) * ux;
            y[2] = (S3 * sj) * uy;
            y[3] = (S3 * sj) * uz;
            if constexpr (L == 2) {
                y[4] = (S15 * sj) * (ux * uz);
                y[5] = (S15 * sj) * (ux * uy);
                y[6] = (S5  * sj) * (uy * uy - 0.5f * (ux * ux + uz * uz));
                y[7] = (S15 * sj) * (uy * uz);
                y[8] = (0.5f * S15 * sj) * (uz * uz - ux * ux);
            }
#pragma unroll
            for (int lm = 0; lm < NLM; ++lm) {
                const float yl = y[lm];
#pragma unroll
                for (int n = 0; n < 4; ++n) g[lm][n] = fmaf(yl, phi[n], g[lm][n]);
            }
        }
    }
#pragma unroll
    for (int lm = 0; lm < NLM; ++lm)
        Gvx_s2_out[(size_t)lm * Np + i] = make_float4(g[lm][0], g[lm][1], g[lm][2], g[lm][3]);
}

template <int L, int SP, int DG_MODE, bool R2>
__global__ void __launch_bounds__(128, (L == 2 && DG_MODE == 0) ? 4 : 5) k_ws_l1s2_bwd(
    int Np, const int* __restrict__ orig_of,
    const int* __restrict__ w_off, const float4* __restrict__ vec_ws,
    const float* __restrict__ s2_in,
    const float4* __restrict__ dGvx_s2_f, const uint4* __restrict__ dGvx_s2_16,
    WsWeights W,
    float* __restrict__ F,
    float* __restrict__ dS2_out) {
    constexpr int NLM = (L == 2) ? 9 : 4;
    constexpr int NQ16 = (L == 2) ? 5 : 2;
    constexpr bool USE_BF16 = (L == 2 && DG_MODE == 2);
    __shared__ float4 sSh[kWsE4 ? 32 : 1];
    __shared__ float    sGi_f[(DG_MODE == 0) ? (NLM * 4) : 1][(DG_MODE == 0) ? 128 : 1];
    __shared__ uint32_t sGi_h[(DG_MODE > 0)  ? (NLM * 2) : 1][(DG_MODE > 0)  ? 128 : 1];

    const int tid = threadIdx.x;
    if constexpr (kWsE4) {
        if (tid < 32) sSh[tid] = W.sh[tid];
        __syncthreads();
    }
    const int i = blockIdx.x * 128 + tid;
    if (i >= Np) return;
    if (orig_of[i] < 0) { dS2_out[i] = 0.0f; return; }

    if constexpr (DG_MODE == 0) {
#pragma unroll
        for (int lm = 0; lm < NLM; ++lm) {
            const float4 v = __ldg(dGvx_s2_f + (size_t)i * NLM + lm);
            sGi_f[lm * 4 + 0][tid] = v.x; sGi_f[lm * 4 + 1][tid] = v.y;
            sGi_f[lm * 4 + 2][tid] = v.z; sGi_f[lm * 4 + 3][tid] = v.w;
        }
    } else {
        constexpr int NFULL = NLM / 2;  // 4 for L=2, 2 for L=1
#pragma unroll
        for (int q = 0; q < NFULL; ++q) {
            const uint4 u = __ldg(dGvx_s2_16 + (size_t)i * NQ16 + q);
            sGi_h[q * 4 + 0][tid] = u.x; sGi_h[q * 4 + 1][tid] = u.y;
            sGi_h[q * 4 + 2][tid] = u.z; sGi_h[q * 4 + 3][tid] = u.w;
        }
        if constexpr (L == 2) {
            const uint2 u8 = __ldg(reinterpret_cast<const uint2*>(dGvx_s2_16 + (size_t)i * 5 + 4));
            sGi_h[16][tid] = u8.x; sGi_h[17][tid] = u8.y;
        }
    }

    auto unp2 = [](uint32_t u, float& a, float& b) {
        if constexpr (USE_BF16) unp_bf2(u, a, b);
        else                    unp_h2(u, a, b);
    };

    const int w = i >> 5, lane = i & 31;
    const float4 pi = kWsE4 ? __ldg(W.pos_s + i) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float qi = __ldg(s2_in + i);

    constexpr float S3  = 1.7320508075688772f;
    constexpr float S5  = 2.2360679774997898f;
    constexpr float S15 = 3.8729833462074170f;

    float fx = 0.0f, fy = 0.0f, fz = 0.0f, dsi = 0.0f;

    constexpr int NS = (SP == 0) ? 1 : SP;
    for (int s = 0; s < NS; ++s) {
        const int e0 = (SP == 0) ? w_off[2 * w]     : w_off[w * (SP + 1) + s];
        const int e1 = (SP == 0) ? w_off[2 * w + 1] : w_off[w * (SP + 1) + s + 1];
#pragma unroll 1
        for (int r = e0; r < e1; ++r) {
            int j; float vx, vy, vz;
            if (!ws_load_edge<kWsE4>(vec_ws, W.eid1, (size_t)r * 32 + lane, pi, W.pos_s, sSh, j, vx, vy, vz)) continue;
            float ir, ux, uy, uz, phi[4], dphi[4];
            if (!ws_edge_geo<4, true, R2, false>(vx, vy, vz, W.rc1, W.irc1, 0.0f, 0.0f, 0.0f, 0.0f, W.warp, ir, ux, uy, uz, phi, dphi)) continue;
            const float qj = __ldg(s2_in + j);
            float y[NLM];
            y[0] = 1.0f; y[1] = S3 * ux; y[2] = S3 * uy; y[3] = S3 * uz;
            if constexpr (L == 2) {
                y[4] = S15 * (ux * uz);
                y[5] = S15 * (ux * uy);
                y[6] = S5  * (uy * uy - 0.5f * (ux * ux + uz * uz));
                y[7] = S15 * (uy * uz);
                y[8] = (0.5f * S15) * (uz * uz - ux * ux);
            }
            float t[NLM], B = 0.0f, al_j = 0.0f;
            auto acc_lm = [&](int lm, float j0, float j1, float j2, float j3) {
                float i0, i1, i2, i3;
                if constexpr (DG_MODE == 0) {
                    i0 = sGi_f[lm * 4 + 0][tid]; i1 = sGi_f[lm * 4 + 1][tid];
                    i2 = sGi_f[lm * 4 + 2][tid]; i3 = sGi_f[lm * 4 + 3][tid];
                } else {
                    unp2(sGi_h[lm * 2 + 0][tid], i0, i1);
                    unp2(sGi_h[lm * 2 + 1][tid], i2, i3);
                }
                const float sg = (lm >= 1 && lm <= 3) ? -1.0f : 1.0f;
                const float ip  = fmaf(i0, phi[0],  fmaf(i1, phi[1],  fmaf(i2, phi[2],  i3 * phi[3])));
                const float idp = fmaf(i0, dphi[0], fmaf(i1, dphi[1], fmaf(i2, dphi[2], i3 * dphi[3])));
                const float jp  = fmaf(j0, phi[0],  fmaf(j1, phi[1],  fmaf(j2, phi[2],  j3 * phi[3])));
                const float jdp = fmaf(j0, dphi[0], fmaf(j1, dphi[1], fmaf(j2, dphi[2], j3 * dphi[3])));
                al_j  = fmaf(sg * y[lm], jp, al_j);
                t[lm] = fmaf(qj, ip, (sg * qi) * jp);
                B     = fmaf(y[lm], fmaf(qj, idp, (sg * qi) * jdp), B);
            };
            if constexpr (DG_MODE == 0) {
#pragma unroll
                for (int lm = 0; lm < NLM; ++lm) {
                    const float4 f = __ldg(dGvx_s2_f + (size_t)j * NLM + lm);
                    acc_lm(lm, f.x, f.y, f.z, f.w);
                }
            } else {
                constexpr int NFULL = NLM / 2;
#pragma unroll
                for (int q = 0; q < NFULL; ++q) {
                    const uint4 u = __ldg(dGvx_s2_16 + (size_t)j * NQ16 + q);
                    float a0, a1, a2, a3, b0, b1, b2, b3;
                    unp2(u.x, a0, a1); unp2(u.y, a2, a3);
                    unp2(u.z, b0, b1); unp2(u.w, b2, b3);
                    acc_lm(2 * q + 0, a0, a1, a2, a3);
                    acc_lm(2 * q + 1, b0, b1, b2, b3);
                }
                if constexpr (L == 2) {
                    const uint2 u8 = __ldg(reinterpret_cast<const uint2*>(dGvx_s2_16 + (size_t)j * 5 + 4));
                    float a0, a1, a2, a3;
                    unp2(u8.x, a0, a1); unp2(u8.y, a2, a3);
                    acc_lm(8, a0, a1, a2, a3);
                }
            }
            dsi += al_j;
            float gx, gy, gz;
            if constexpr (L == 2) {
                gx = S3 * t[1] + S15 * (t[4] * uz + t[5] * uy - t[8] * ux) - S5 * t[6] * ux;
                gy = S3 * t[2] + S15 * (t[5] * ux + t[7] * uz) + 2.0f * S5 * t[6] * uy;
                gz = S3 * t[3] + S15 * (t[4] * ux + t[7] * uy + t[8] * uz) - S5 * t[6] * uz;
            } else {
                gx = S3 * t[1]; gy = S3 * t[2]; gz = S3 * t[3];
            }
            if constexpr (R2) {
                fx = fmaf(-ir, gx, fmaf(-B, ux, fx));
                fy = fmaf(-ir, gy, fmaf(-B, uy, fy));
                fz = fmaf(-ir, gz, fmaf(-B, uz, fz));
            } else {
                const float cu = B - ir * (ux * gx + uy * gy + uz * gz);
                fx = fmaf(-ir, gx, fmaf(-cu, ux, fx));
                fy = fmaf(-ir, gy, fmaf(-cu, uy, fy));
                fz = fmaf(-ir, gz, fmaf(-cu, uz, fz));
            }
        }
    }
    F[3 * i + 0] += fx;
    F[3 * i + 1] += fy;
    F[3 * i + 2] += fz;
    dS2_out[i] = dsi;
}

// =========================================================================
// V19-A/B: Zero-Atomic Layer 0+ Sweep A (Scalar MLP) + Sweep B (Code-Weighted Moments)
// Supports l0dip=0, l0only_mlp=1, H0=16, C0nl in {1,2}, Cv0 in {1,2}, nb0=4, nbb=4,
// both r0b==rc1 (fast eid1 warp-striped) and r0b<=r0 (CSR il0 fallback).
// =========================================================================

template <int S_T, bool L0R2, int DG_MODE, int NI, int C0NL = 1>
__global__ void __launch_bounds__(256, 4) k_ws_l0a_fwd(
    int Np, const int* __restrict__ blk_z, const int* __restrict__ orig_of,
    const int* __restrict__ row0, const uint32_t* __restrict__ il0,
    const float4* __restrict__ pos_s, const float4* __restrict__ sh_in,
    const float4* __restrict__ phi_tab, const float4* __restrict__ phis_tab,
    float k0_r02, float r0s2, float k0_s0, float k0_A,
    const float* __restrict__ W01, const float* __restrict__ b01, const float* __restrict__ W02,
    float* __restrict__ Eg_zero,
    float* __restrict__ s0_out,
    float* __restrict__ dsilu_f, uint4* __restrict__ dsilu_16) {
    constexpr int FQ = (L0R2 ? 2 : 1) * S_T * 4;
    __shared__ float4 sSh[32];
    __shared__ float4 sPhi[4 * NI];
    __shared__ float4 sPhis[L0R2 ? (4 * NI) : 1];
    __shared__ float  sW01[16 * FQ];
    __shared__ float  sb01[16];
    __shared__ float  sW02[C0NL * 16];
    __shared__ float  sQ[32][FQ];

    const int tid = threadIdx.x;
    const int zt = blk_z[blockIdx.x >> 2];
    if (Eg_zero && blockIdx.x == 0 && tid == 0) *Eg_zero = 0.0f;
    if (tid < 32) sSh[tid] = sh_in[tid];
    for (int k = tid; k < 4 * NI; k += 256) sPhi[k] = phi_tab[k];
    if constexpr (L0R2) {
        for (int k = tid; k < 4 * NI; k += 256) sPhis[k] = phis_tab[k];
    }
    const float* w01_z = W01 + (size_t)zt * 16 * FQ;
    for (int k = tid; k < 16 * FQ; k += 256) sW01[k] = w01_z[k];
    if (tid < 16) sb01[tid] = b01[(size_t)zt * 16 + tid];
    if (tid < C0NL * 16) sW02[tid] = W02[(size_t)zt * C0NL * 16 + tid];
    __syncthreads();

    const int la = tid >> 3, ln = tid & 7;
    const int i = blockIdx.x * 32 + la;
    if (i >= Np) return;
    if (orig_of[i] < 0) {
        if (ln == 0) {
#pragma unroll
            for (int c = 0; c < C0NL; ++c) s0_out[(size_t)c * Np + i] = 0.0f;
        }
        if constexpr (DG_MODE == 0) {
            dsilu_f[(size_t)i * 16 + 2 * ln + 0] = 0.0f;
            dsilu_f[(size_t)i * 16 + 2 * ln + 1] = 0.0f;
        } else {
            reinterpret_cast<uint32_t*>(dsilu_16)[(size_t)i * 8 + ln] = 0u;
        }
        return;
    }

    const float4 pi = __ldg(pos_s + i);
    const int e0 = row0[i], e1 = row0[i + 1];
    float ql0[4] = {}, ql1[4] = {}, ql2[4] = {};
    float qs0[4] = {}, qs1[4] = {}, qs2[4] = {};

#pragma unroll 1
    for (int e = e0 + ln; e < e1; e += 8) {
        const uint32_t eid = __ldg(il0 + e);
        const int j = (int)(eid >> 5);
        const float4 pj = __ldg(pos_s + j);
        const int sj = (int)__float_as_uint(pj.w);
        const float4 sv = sSh[eid & 31u];
        const float vx = pi.x - pj.x + sv.x, vy = pi.y - pj.y + sv.y, vz = pi.z - pj.z + sv.z;
        const float d2 = vx * vx + vy * vy + vz * vz;
        if (d2 >= k0_r02) continue;
        const float inv = __frcp_rn(d2 + k0_s0);
        const float t = (k0_A * d2) * inv;
        const int idx = min((int)t, NI - 1);
        const float f = t - (float)idx;
        float p[4];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const float4 cc = sPhi[n * NI + idx];
            p[n] = fmaf(f, fmaf(f, fmaf(f, cc.w, cc.z), cc.y), cc.x);
        }
        if (sj == 0) {
#pragma unroll
            for (int n = 0; n < 4; ++n) ql0[n] += p[n];
        } else if (sj == 1) {
#pragma unroll
            for (int n = 0; n < 4; ++n) ql1[n] += p[n];
        } else if constexpr (S_T == 3) {
#pragma unroll
            for (int n = 0; n < 4; ++n) ql2[n] += p[n];
        }
        if constexpr (L0R2) {
            if (d2 < r0s2) {
                float ps[4];
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const float4 cc = sPhis[n * NI + idx];
                    ps[n] = fmaf(f, fmaf(f, fmaf(f, cc.w, cc.z), cc.y), cc.x);
                }
                if (sj == 0) {
#pragma unroll
                    for (int n = 0; n < 4; ++n) qs0[n] += ps[n];
                } else if (sj == 1) {
#pragma unroll
                    for (int n = 0; n < 4; ++n) qs1[n] += ps[n];
                } else if constexpr (S_T == 3) {
#pragma unroll
                    for (int n = 0; n < 4; ++n) qs2[n] += ps[n];
                }
            }
        }
    }

    auto red4 = [&](float (&a)[4], int base) {
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            for (int off = 4; off > 0; off >>= 1) a[n] += __shfl_down_sync(0xffffffffu, a[n], off, 8);
            if (ln == 0) sQ[la][base + n] = a[n];
        }
    };
    red4(ql0, 0);
    red4(ql1, 4);
    if constexpr (S_T == 3) red4(ql2, 8);
    if constexpr (L0R2) {
        red4(qs0, S_T * 4 + 0);
        red4(qs1, S_T * 4 + 4);
        if constexpr (S_T == 3) red4(qs2, S_T * 4 + 8);
    }
    __syncwarp();

    // 8 lanes compute H0=16 hidden units in parallel (2 per lane)
    float ds_pair[2], c_part[C0NL] = {};
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int h = 2 * ln + q;
        float z = sb01[h];
        const float* wh = sW01 + h * FQ;
#pragma unroll
        for (int f = 0; f < FQ; ++f) z = fmaf(wh[f], sQ[la][f], z);
        const float sig = 1.0f / (1.0f + expf(-z));
        const float hh = z * sig;
        ds_pair[q] = sig + hh * (1.0f - sig);
#pragma unroll
        for (int c = 0; c < C0NL; ++c) c_part[c] = fmaf(sW02[c * 16 + h], hh, c_part[c]);
    }
    if constexpr (DG_MODE == 0) {
        dsilu_f[(size_t)i * 16 + 2 * ln + 0] = ds_pair[0];
        dsilu_f[(size_t)i * 16 + 2 * ln + 1] = ds_pair[1];
    } else {
        reinterpret_cast<uint32_t*>(dsilu_16)[(size_t)i * 8 + ln] = pk_h2(ds_pair[0], ds_pair[1]);
    }
#pragma unroll
    for (int c = 0; c < C0NL; ++c) {
        for (int off = 4; off > 0; off >>= 1) c_part[c] += __shfl_down_sync(0xffffffffu, c_part[c], off, 8);
        if (ln == 0) s0_out[(size_t)c * Np + i] = c_part[c];
    }
}

template <int SP, bool R2, int C0NL = 1, int CV0 = 1, bool USE_CSR = false>
__global__ void __launch_bounds__(128, (CV0 == 2 && C0NL == 2) ? 5 : 6) k_ws_l0sb_fwd(
    int Np, const int* __restrict__ blk_z, const int* __restrict__ orig_of,
    const int* __restrict__ w_off, const float4* __restrict__ vec_ws,
    const int* __restrict__ row0, const uint32_t* __restrict__ il0,
    float r0b, float ir0b,
    const float* __restrict__ s0_in, const float* __restrict__ Wsb,
    WsWeights W, float4* __restrict__ sp0_out) {
    constexpr int NW = SP * CV0 * C0NL * 4;
    __shared__ float4 sSh[(kWsE4 || USE_CSR) ? 32 : 1];
    __shared__ float  sWsb[NW];
    const int tid = threadIdx.x, zt = blk_z[blockIdx.x];
    if constexpr (kWsE4 || USE_CSR) {
        if (tid < 32) sSh[tid] = W.sh[tid];
    }
    if (tid < NW) sWsb[tid] = Wsb[(size_t)zt * NW + tid];
    __syncthreads();

    const int i = blockIdx.x * 128 + tid;
    if (i >= Np) return;
    if (orig_of[i] < 0) {
#pragma unroll
        for (int c = 0; c < CV0; ++c) sp0_out[(size_t)c * Np + i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    const int w = i >> 5, lane = i & 31;
    const float4 pi = (kWsE4 || USE_CSR) ? __ldg(W.pos_s + i) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float rc_eff  = USE_CSR ? r0b  : W.rc1;
    const float irc_eff = USE_CSR ? ir0b : W.irc1;

    float px[CV0] = {}, py[CV0] = {}, pz[CV0] = {};
    auto proc = [&](int s, int j, float vx, float vy, float vz) {
        float ir, ux, uy, uz, phi[4], dphi[4];
        if (!ws_edge_geo<4, false, R2, false>(vx, vy, vz, rc_eff, irc_eff, 0.0f, 0.0f, 0.0f, 0.0f, W.warp, ir, ux, uy, uz, phi, dphi)) return;
        float cj[C0NL];
#pragma unroll
        for (int k = 0; k < C0NL; ++k) cj[k] = __ldg(s0_in + (size_t)k * Np + j);
#pragma unroll
        for (int c = 0; c < CV0; ++c) {
            float val = 0.0f;
#pragma unroll
            for (int k = 0; k < C0NL; ++k) {
                const float* wp = sWsb + ((s * CV0 + c) * C0NL + k) * 4;
                const float rp = fmaf(wp[0], phi[0], fmaf(wp[1], phi[1], fmaf(wp[2], phi[2], wp[3] * phi[3])));
                val = fmaf(rp, cj[k], val);
            }
            px[c] = fmaf(val, ux, px[c]);
            py[c] = fmaf(val, uy, py[c]);
            pz[c] = fmaf(val, uz, pz[c]);
        }
    };

    if constexpr (USE_CSR) {
        const int e0 = row0[i], e1 = row0[i + 1];
#pragma unroll 1
        for (int e = e0; e < e1; ++e) {
            const uint32_t eid = __ldg(il0 + e);
            const int j = (int)(eid >> 5);
            const float4 pj = __ldg(W.pos_s + j);
            const int s = (int)__float_as_uint(pj.w);
            const float4 sv = sSh[eid & 31u];
            proc(s, j, pi.x - pj.x + sv.x, pi.y - pj.y + sv.y, pi.z - pj.z + sv.z);
        }
    } else {
        for (int s = 0; s < SP; ++s) {
            const int e0 = w_off[w * (SP + 1) + s];
            const int e1 = w_off[w * (SP + 1) + s + 1];
#pragma unroll 1
            for (int r = e0; r < e1; ++r) {
                int j; float vx, vy, vz;
                if (!ws_load_edge<kWsE4>(vec_ws, W.eid1, (size_t)r * 32 + lane, pi, W.pos_s, sSh, j, vx, vy, vz)) continue;
                proc(s, j, vx, vy, vz);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < CV0; ++c) sp0_out[(size_t)c * Np + i] = make_float4(px[c], py[c], pz[c], 0.0f);
}

template <int SP, bool R2, bool L0R2, int DG_MODE, int C0NL = 1, int CV0 = 1, bool USE_CSR = false>
__global__ void __launch_bounds__(128, (CV0 == 2 && C0NL == 2) ? 4 : 6) k_ws_l0sb_bwd(
    int Np, const int* __restrict__ blk_z, const int* __restrict__ orig_of,
    const int* __restrict__ w_off, const float4* __restrict__ vec_ws,
    const int* __restrict__ row0, const uint32_t* __restrict__ il0,
    float r0b, float ir0b,
    const float* __restrict__ s0_in, const float* __restrict__ dS0_in,
    const float4* __restrict__ dSP0_f, const uint4* __restrict__ dSP0_16,
    const float* __restrict__ Wsb,
    const float* __restrict__ W01, const float* __restrict__ W02,
    const float* __restrict__ dsilu_f, const uint4* __restrict__ dsilu_16,
    WsWeights W,
    bool bf16_fbar,
    float* __restrict__ F,
    float4* __restrict__ fbar_f, uint4* __restrict__ fbar_16) {
    constexpr int FQ = (L0R2 ? 2 : 1) * SP * 4;
    constexpr int W_PER_S = CV0 * C0NL * 4;
    constexpr int NW = SP * W_PER_S;
    __shared__ float4 sSh[(kWsE4 || USE_CSR) ? 32 : 1];
    __shared__ float  sWij[NW];
    __shared__ float  sWji[NW];
    __shared__ float  sW01[16 * FQ];
    __shared__ float  sW02[C0NL * 16];

    const int tid = threadIdx.x, zt = blk_z[blockIdx.x];
    if constexpr (kWsE4 || USE_CSR) {
        if (tid < 32) sSh[tid] = W.sh[tid];
    }
    if (tid < NW) {
        const int s = tid / W_PER_S;
        const int rem = tid - s * W_PER_S;
        sWij[tid] = Wsb[((size_t)zt * SP + s) * W_PER_S + rem];
        sWji[tid] = Wsb[((size_t)s * SP + zt) * W_PER_S + rem];
    }
    const float* w01_z = W01 + (size_t)zt * 16 * FQ;
    for (int k = tid; k < 16 * FQ; k += 128) sW01[k] = w01_z[k];
    if (tid < C0NL * 16) sW02[tid] = W02[(size_t)zt * C0NL * 16 + tid];
    __syncthreads();

    const int i = blockIdx.x * 128 + tid;
    if (i >= Np) return;
    if (orig_of[i] < 0) {
        for (int s = 0; s < SP; ++s) {
            const size_t idx = (size_t)s * Np + i;
            if constexpr (DG_MODE == 0) {
                if constexpr (L0R2) {
                    fbar_f[idx * 2 + 0] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    fbar_f[idx * 2 + 1] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                } else {
                    fbar_f[idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            } else {
                if constexpr (L0R2) fbar_16[idx] = make_uint4(0u, 0u, 0u, 0u);
                else                reinterpret_cast<uint2*>(fbar_16)[idx] = make_uint2(0u, 0u);
            }
        }
        return;
    }

    const int w = i >> 5, lane = i & 31;
    const float4 pi = (kWsE4 || USE_CSR) ? __ldg(W.pos_s + i) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float rc_eff  = USE_CSR ? r0b  : W.rc1;
    const float irc_eff = USE_CSR ? ir0b : W.irc1;

    float ci[C0NL], cnlb_i[C0NL];
#pragma unroll
    for (int k = 0; k < C0NL; ++k) {
        ci[k]     = __ldg(s0_in  + (size_t)k * Np + i);
        cnlb_i[k] = __ldg(dS0_in + (size_t)k * Np + i);
    }
    float pbix[CV0], pbiy[CV0], pbiz[CV0];
#pragma unroll
    for (int c = 0; c < CV0; ++c) {
        if constexpr (DG_MODE == 0) {
            const float4 di = __ldg(dSP0_f + (size_t)c * Np + i);
            pbix[c] = di.x; pbiy[c] = di.y; pbiz[c] = di.z;
        } else {
            const uint2 di = __ldg(reinterpret_cast<const uint2*>(dSP0_16) + (size_t)c * Np + i);
            float dum;
            unp_h2(di.x, pbix[c], pbiy[c]); unp_h2(di.y, pbiz[c], dum);
        }
    }

    float fx = 0.0f, fy = 0.0f, fz = 0.0f;

    auto proc = [&](int s, int j, float vx, float vy, float vz) {
        float ir, ux, uy, uz, phi[4], dphi[4];
        if (!ws_edge_geo<4, true, R2, false>(vx, vy, vz, rc_eff, irc_eff, 0.0f, 0.0f, 0.0f, 0.0f, W.warp, ir, ux, uy, uz, phi, dphi)) return;
        float cj[C0NL];
#pragma unroll
        for (int k = 0; k < C0NL; ++k) cj[k] = __ldg(s0_in + (size_t)k * Np + j);
#pragma unroll
        for (int c = 0; c < CV0; ++c) {
            float pbjx, pbjy, pbjz, dum;
            if constexpr (DG_MODE == 0) {
                const float4 dj = __ldg(dSP0_f + (size_t)c * Np + j);
                pbjx = dj.x; pbjy = dj.y; pbjz = dj.z;
            } else {
                const uint2 dj = __ldg(reinterpret_cast<const uint2*>(dSP0_16) + (size_t)c * Np + j);
                unp_h2(dj.x, pbjx, pbjy); unp_h2(dj.y, pbjz, dum);
            }
            const float pbi_u = pbix[c] * ux + pbiy[c] * uy + pbiz[c] * uz;
            const float pbj_u = pbjx * ux + pbjy * uy + pbjz * uz;
            float val_ij = 0.0f, dval_ij = 0.0f, val_ji = 0.0f, dval_ji = 0.0f;
#pragma unroll
            for (int k = 0; k < C0NL; ++k) {
                const int off = ((s * CV0 + c) * C0NL + k) * 4;
                const float* wij = sWij + off;
                const float* wji = sWji + off;
                const float rp_ij  = fmaf(wij[0], phi[0],  fmaf(wij[1], phi[1],  fmaf(wij[2], phi[2],  wij[3] * phi[3])));
                const float drp_ij = fmaf(wij[0], dphi[0], fmaf(wij[1], dphi[1], fmaf(wij[2], dphi[2], wij[3] * dphi[3])));
                const float rp_ji  = fmaf(wji[0], phi[0],  fmaf(wji[1], phi[1],  fmaf(wji[2], phi[2],  wji[3] * phi[3])));
                const float drp_ji = fmaf(wji[0], dphi[0], fmaf(wji[1], dphi[1], fmaf(wji[2], dphi[2], wji[3] * dphi[3])));
                val_ij  = fmaf(rp_ij,  cj[k], val_ij);
                dval_ij = fmaf(drp_ij, cj[k], dval_ij);
                val_ji  = fmaf(rp_ji,  ci[k], val_ji);
                dval_ji = fmaf(drp_ji, ci[k], dval_ji);
                cnlb_i[k] = fmaf(-rp_ji, pbj_u, cnlb_i[k]);
            }
            const float cu_i = pbi_u * (R2 ? dval_ij : (dval_ij - val_ij * ir));
            const float cu_j = pbj_u * (R2 ? dval_ji : (dval_ji - val_ji * ir));
            const float cu = cu_j - cu_i;
            fx = fmaf(cu, ux, fmaf(ir, val_ji * pbjx - val_ij * pbix[c], fx));
            fy = fmaf(cu, uy, fmaf(ir, val_ji * pbjy - val_ij * pbiy[c], fy));
            fz = fmaf(cu, uz, fmaf(ir, val_ji * pbjz - val_ij * pbiz[c], fz));
        }
    };

    if constexpr (USE_CSR) {
        const int e0 = row0[i], e1 = row0[i + 1];
#pragma unroll 1
        for (int e = e0; e < e1; ++e) {
            const uint32_t eid = __ldg(il0 + e);
            const int j = (int)(eid >> 5);
            const float4 pj = __ldg(W.pos_s + j);
            const int s = (int)__float_as_uint(pj.w);
            const float4 sv = sSh[eid & 31u];
            proc(s, j, pi.x - pj.x + sv.x, pi.y - pj.y + sv.y, pi.z - pj.z + sv.z);
        }
    } else {
        for (int s = 0; s < SP; ++s) {
            const int e0 = w_off[w * (SP + 1) + s];
            const int e1 = w_off[w * (SP + 1) + s + 1];
#pragma unroll 1
            for (int r = e0; r < e1; ++r) {
                int j; float vx, vy, vz;
                if (!ws_load_edge<kWsE4>(vec_ws, W.eid1, (size_t)r * 32 + lane, pi, W.pos_s, sSh, j, vx, vy, vz)) continue;
                proc(s, j, vx, vy, vz);
            }
        }
    }

    F[3 * i + 0] += fx;
    F[3 * i + 1] += fy;
    F[3 * i + 2] += fz;

    // Fused L0 MLP backward epilogue: cnlb_i[C0NL] -> zb[16] -> fbar[s, i]
    float zb[16];
    if constexpr (DG_MODE == 0) {
        const float* dsp = dsilu_f + (size_t)i * 16;
#pragma unroll
        for (int h = 0; h < 16; ++h) {
            float hb = cnlb_i[0] * sW02[h];
            if constexpr (C0NL == 2) hb = fmaf(cnlb_i[1], sW02[16 + h], hb);
            zb[h] = hb * __ldg(dsp + h);
        }
    } else {
        const uint4 d0 = __ldg(dsilu_16 + (size_t)i * 2 + 0);
        const uint4 d1 = __ldg(dsilu_16 + (size_t)i * 2 + 1);
        float ds[16];
        unp_h2(d0.x, ds[0], ds[1]); unp_h2(d0.y, ds[2], ds[3]); unp_h2(d0.z, ds[4], ds[5]); unp_h2(d0.w, ds[6], ds[7]);
        unp_h2(d1.x, ds[8], ds[9]); unp_h2(d1.y, ds[10], ds[11]); unp_h2(d1.z, ds[12], ds[13]); unp_h2(d1.w, ds[14], ds[15]);
#pragma unroll
        for (int h = 0; h < 16; ++h) {
            float hb = cnlb_i[0] * sW02[h];
            if constexpr (C0NL == 2) hb = fmaf(cnlb_i[1], sW02[16 + h], hb);
            zb[h] = hb * ds[h];
        }
    }

    for (int s = 0; s < SP; ++s) {
        float fl[4] = {}, fs[4] = {};
#pragma unroll
        for (int h = 0; h < 16; ++h) {
            const float zbh = zb[h];
            const float* wh = sW01 + h * FQ;
#pragma unroll
            for (int n = 0; n < 4; ++n) fl[n] = fmaf(wh[s * 4 + n], zbh, fl[n]);
            if constexpr (L0R2) {
#pragma unroll
                for (int n = 0; n < 4; ++n) fs[n] = fmaf(wh[(SP + s) * 4 + n], zbh, fs[n]);
            }
        }
        const size_t idx = (size_t)s * Np + i;
        if constexpr (DG_MODE == 0) {
            if constexpr (L0R2) {
                fbar_f[idx * 2 + 0] = make_float4(fl[0], fl[1], fl[2], fl[3]);
                fbar_f[idx * 2 + 1] = make_float4(fs[0], fs[1], fs[2], fs[3]);
            } else {
                fbar_f[idx] = make_float4(fl[0], fl[1], fl[2], fl[3]);
            }
        } else {
            if (bf16_fbar) {
                if constexpr (L0R2) fbar_16[idx] = make_uint4(pk_bf2(fl[0], fl[1]), pk_bf2(fl[2], fl[3]), pk_bf2(fs[0], fs[1]), pk_bf2(fs[2], fs[3]));
                else                reinterpret_cast<uint2*>(fbar_16)[idx] = make_uint2(pk_bf2(fl[0], fl[1]), pk_bf2(fl[2], fl[3]));
            } else {
                if constexpr (L0R2) fbar_16[idx] = make_uint4(pk_h2(fl[0], fl[1]), pk_h2(fl[2], fl[3]), pk_h2(fs[0], fs[1]), pk_h2(fs[2], fs[3]));
                else                reinterpret_cast<uint2*>(fbar_16)[idx] = make_uint2(pk_h2(fl[0], fl[1]), pk_h2(fl[2], fl[3]));
            }
        }
    }
}

template <int S_T, bool L0R2, bool FUSE_TAIL, int DG_MODE, int NI>
__global__ void __launch_bounds__(256, 4) k_ws_l0a_bwd(
    int Np, const int* __restrict__ blk_z, const int* __restrict__ orig_of,
    const int* __restrict__ row0, const uint32_t* __restrict__ il0,
    const float4* __restrict__ pos_s, const float4* __restrict__ sh_in,
    const float4* __restrict__ fbar_f, const uint4* __restrict__ fbar_16,
    const float4* __restrict__ phi_tab, const float4* __restrict__ phis_tab,
    float k0_r02, float r0s2, float k0_s0, float k0_A, float k0_twoAs0,
    const float4* __restrict__ ttab,
    float* __restrict__ et_out, float* __restrict__ F, float* __restrict__ Eg_out) {
    __shared__ float4 sSh[32];
    __shared__ float4 sPhi[4 * NI];
    __shared__ float4 sPhis[L0R2 ? (4 * NI) : 1];
    __shared__ float4 sTail[FUSE_TAIL ? (S_T * NI) : 1];
    __shared__ float4 sFi_l[32][S_T];
    __shared__ float4 sFi_s[L0R2 ? 32 : 1][S_T];

    const int tid = threadIdx.x;
    const int zt = blk_z[blockIdx.x >> 2];
    if (tid < 32) sSh[tid] = sh_in[tid];
    for (int k = tid; k < 4 * NI; k += 256) sPhi[k] = phi_tab[k];
    if constexpr (L0R2) {
        for (int k = tid; k < 4 * NI; k += 256) sPhis[k] = phis_tab[k];
    }
    if constexpr (FUSE_TAIL) {
        for (int s = 0; s < S_T; ++s) {
            const int pa = min(zt, s), pb = max(zt, s);
            const float4* tp = ttab + (size_t)(pa * S_T - pa * (pa - 1) / 2 + (pb - pa)) * NI;
            for (int k = tid; k < NI; k += 256) sTail[s * NI + k] = tp[k];
        }
    }
    __syncthreads();

    const int la = tid >> 3, ln = tid & 7;
    const int i = blockIdx.x * 32 + la;
    const bool active = (i < Np && orig_of[i] >= 0);
    float et = 0.0f;

    auto load_fb = [&](size_t idx, float4& fl, float4& fs) {
        if constexpr (DG_MODE == 0) {
            if constexpr (L0R2) {
                fl = __ldg(fbar_f + idx * 2 + 0);
                fs = __ldg(fbar_f + idx * 2 + 1);
            } else {
                fl = __ldg(fbar_f + idx);
                fs = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        } else if constexpr (DG_MODE == 1) {
            if constexpr (L0R2) {
                const uint4 u = __ldg(fbar_16 + idx);
                unp_h2(u.x, fl.x, fl.y); unp_h2(u.y, fl.z, fl.w);
                unp_h2(u.z, fs.x, fs.y); unp_h2(u.w, fs.z, fs.w);
            } else {
                const uint2 u = __ldg(reinterpret_cast<const uint2*>(fbar_16) + idx);
                unp_h2(u.x, fl.x, fl.y); unp_h2(u.y, fl.z, fl.w);
                fs = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        } else {
            if constexpr (L0R2) {
                const uint4 u = __ldg(fbar_16 + idx);
                unp_bf2(u.x, fl.x, fl.y); unp_bf2(u.y, fl.z, fl.w);
                unp_bf2(u.z, fs.x, fs.y); unp_bf2(u.w, fs.z, fs.w);
            } else {
                const uint2 u = __ldg(reinterpret_cast<const uint2*>(fbar_16) + idx);
                unp_bf2(u.x, fl.x, fl.y); unp_bf2(u.y, fl.z, fl.w);
                fs = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
    };

    if (active) {
        if (ln < S_T) {
            float4 fl, fs;
            load_fb((size_t)ln * Np + i, fl, fs);
            sFi_l[la][ln] = fl;
            if constexpr (L0R2) sFi_s[la][ln] = fs;
        }
    }
    __syncwarp();

    if (active) {
        const float4 pi = __ldg(pos_s + i);
        const size_t zt_base = (size_t)zt * Np;
        const int e0 = row0[i], e1 = row0[i + 1];
        float fx = 0.0f, fy = 0.0f, fz = 0.0f;

#pragma unroll 1
        for (int e = e0 + ln; e < e1; e += 8) {
            const uint32_t eid = __ldg(il0 + e);
            const int j = (int)(eid >> 5);
            const float4 pj = __ldg(pos_s + j);
            const int sj = (int)__float_as_uint(pj.w);
            const float4 sv = sSh[eid & 31u];
            const float vx = pi.x - pj.x + sv.x, vy = pi.y - pj.y + sv.y, vz = pi.z - pj.z + sv.z;
            const float d2 = vx * vx + vy * vy + vz * vz;
            if (d2 >= k0_r02) continue;
            const float inv = __frcp_rn(d2 + k0_s0);
            const float t = (k0_A * d2) * inv;
            const int idx = min((int)t, NI - 1);
            const float f = t - (float)idx;

            float4 fjl, fjs;
            load_fb(zt_base + j, fjl, fjs);
            const float4 fil = sFi_l[la][sj];
            const float c0 = fil.x + fjl.x, c1 = fil.y + fjl.y, c2 = fil.z + fjl.z, c3 = fil.w + fjl.w;
            const float4 p0 = sPhi[0 * NI + idx], p1 = sPhi[1 * NI + idx], p2 = sPhi[2 * NI + idx], p3 = sPhi[3 * NI + idx];
            const float d0 = fmaf(f, fmaf(f, 3.0f * p0.w, 2.0f * p0.z), p0.y);
            const float d1 = fmaf(f, fmaf(f, 3.0f * p1.w, 2.0f * p1.z), p1.y);
            const float d2v = fmaf(f, fmaf(f, 3.0f * p2.w, 2.0f * p2.z), p2.y);
            const float d3 = fmaf(f, fmaf(f, 3.0f * p3.w, 2.0f * p3.z), p3.y);
            float tot_d = fmaf(c0, d0, fmaf(c1, d1, fmaf(c2, d2v, c3 * d3)));

            if constexpr (L0R2) {
                if (d2 < r0s2) {
                    const float4 fis = sFi_s[la][sj];
                    const float s0 = fis.x + fjs.x, s1 = fis.y + fjs.y, s2 = fis.z + fjs.z, s3 = fis.w + fjs.w;
                    const float4 q0 = sPhis[0 * NI + idx], q1 = sPhis[1 * NI + idx], q2 = sPhis[2 * NI + idx], q3 = sPhis[3 * NI + idx];
                    const float e0d = fmaf(f, fmaf(f, 3.0f * q0.w, 2.0f * q0.z), q0.y);
                    const float e1d = fmaf(f, fmaf(f, 3.0f * q1.w, 2.0f * q1.z), q1.y);
                    const float e2d = fmaf(f, fmaf(f, 3.0f * q2.w, 2.0f * q2.z), q2.y);
                    const float e3d = fmaf(f, fmaf(f, 3.0f * q3.w, 2.0f * q3.z), q3.y);
                    tot_d = fmaf(s0, e0d, fmaf(s1, e1d, fmaf(s2, e2d, fmaf(s3, e3d, tot_d))));
                }
            }
            if constexpr (FUSE_TAIL) {
                const float4 cc = sTail[sj * NI + idx];
                const float V = fmaf(f, fmaf(f, fmaf(f, cc.w, cc.z), cc.y), cc.x);
                const float dV = fmaf(f, fmaf(f, 3.0f * cc.w, 2.0f * cc.z), cc.y);
                et += 0.5f * V;
                tot_d += dV;
            }
            const float k = (k0_twoAs0 * (inv * inv)) * tot_d;
            fx = fmaf(-k, vx, fx); fy = fmaf(-k, vy, fy); fz = fmaf(-k, vz, fz);
        }

        for (int off = 4; off > 0; off >>= 1) {
            fx += __shfl_down_sync(0xffffffffu, fx, off, 8);
            fy += __shfl_down_sync(0xffffffffu, fy, off, 8);
            fz += __shfl_down_sync(0xffffffffu, fz, off, 8);
            if constexpr (FUSE_TAIL) et += __shfl_down_sync(0xffffffffu, et, off, 8);
        }
        if (ln == 0) {
            F[3 * i + 0] += fx; F[3 * i + 1] += fy; F[3 * i + 2] += fz;
            if constexpr (FUSE_TAIL) {
                if (!Eg_out) et_out[i] = et;
            }
        }
    }
    if constexpr (FUSE_TAIL) {
        if (Eg_out) {
            float e_lane = (active && ln == 0) ? et : 0.0f;
            for (int off = 16; off > 0; off >>= 1) e_lane += __shfl_down_sync(0xffffffffu, e_lane, off);
            __shared__ float sEt[8];
            if ((tid & 31) == 0) sEt[tid >> 5] = e_lane;
            __syncthreads();
            if (tid == 0) {
                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; ++w) sum += sEt[w];
                atomicAdd(Eg_out, sum);
            }
        }
    }
}
