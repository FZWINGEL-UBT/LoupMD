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
__global__ void __launch_bounds__(128, (L == 2) ? 4 : 6) k_ws_l1v_bwd(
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
    const float dsi = __ldg(dS0_in + i);
    if constexpr (DG_MODE == 0) {
        dSP0_out[i] = make_float4(dVx, dVy, dVz, dsi);
    } else {
        reinterpret_cast<uint2*>(dSP0_16_out)[i] = make_uint2(pk_h2(dVx, dVy), pk_h2(dVz, dsi));
    }
}
