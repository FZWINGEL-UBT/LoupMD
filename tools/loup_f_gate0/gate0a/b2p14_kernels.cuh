#pragma once
// ============================================================================
// b2p14_kernels.cuh — Gate 0A Production CUDA Kernels (v2 SASS-Optimized):
//   1. k_b2p_tc<P_DIM, SW_MODE, FP16_PKT, DO_VIRIAL>:
//      - Single deduplicated tile loop (HMMA = 2, ~50% smaller I-cache).
//      - 64-entry power-of-2 ring buffer (eliminates per-tile queue shift LDS/STS).
//      - Bank-conflict-free __half2 STS.32 writes for sU[16][8].
//      - float4-aligned bank-conflict-free sZ[16][12] (2 x LDS.128 vs 8 x LDS.32).
//      - Identical dequantized FP16 packets at sender & receiver, 0 B stack.
//   2. k_b2p_simt<P_DIM, SW_MODE, FP16_PKT, LPA, DO_VIRIAL>:
//      - Phased scalar/vector (lut[0]) then quadrupole/odd (lut[1]) evaluation,
//        reusing 3 temp regs for M(Q)v one vector at a time -> <= 80-96 regs,
//        0 B stack, higher SM occupancy.
//   3. k_b2p8_simt<SW_MODE, DO_VIRIAL>:
//      - 8-wide (2,2,0,0) SIMT fast baseline mirroring loupt_ws.cuh B2-P FULL5.
//
// References:
//   - Loup_Foundation_Pareto.md §2, §3, §5
//   - LoupMD-tcunimp/src/tcunimp/tc_unimp_s2v3.cuh & tc_unimp_s2v5.cuh
//   - LoupMD-fasttiers/src/train/loupt/loupt_ws.cuh (L1880-2200)
// ============================================================================

#include "b2p14_math.cuh"

namespace loup_f {

__constant__ B2PParamsF32 d_b2p_P;
__constant__ float4 d_b2p_shifts[27];

// Helper: unpack 32-byte B2P14Packet (bytes 0..27 = 14 halves, bytes 28..31 = FP32 w)
__device__ __forceinline__ void load_pkt14_f32(
    const B2P14Packet* __restrict__ pkts, int idx, float x[16], float& w)
{
    const uint4 u0 = __ldg(&pkts[idx].u0);
    const uint4 u1 = __ldg(&pkts[idx].u1);
    float2 f0 = md_u2f2(u0.x), f1 = md_u2f2(u0.y), f2 = md_u2f2(u0.z), f3 = md_u2f2(u0.w);
    float2 f4 = md_u2f2(u1.x), f5 = md_u2f2(u1.y), f6 = md_u2f2(u1.z);
    x[0]=f0.x; x[1]=f0.y; x[2]=f1.x; x[3]=f1.y; x[4]=f2.x; x[5]=f2.y; x[6]=f3.x; x[7]=f3.y;
    x[8]=f4.x; x[9]=f4.y; x[10]=f5.x; x[11]=f5.y; x[12]=f6.x; x[13]=f6.y;
    x[14]=0.0f; x[15]=0.0f;
    w = __uint_as_float(u1.w);
}

__device__ __forceinline__ void load_pkt16_f32(
    const B2P16Packet* __restrict__ pkts, const float* __restrict__ sw_in, int idx, float x[16], float& w)
{
    const uint4 u0 = __ldg(&pkts[idx].u0);
    const uint4 u1 = __ldg(&pkts[idx].u1);
    float2 f0 = md_u2f2(u0.x), f1 = md_u2f2(u0.y), f2 = md_u2f2(u0.z), f3 = md_u2f2(u0.w);
    float2 f4 = md_u2f2(u1.x), f5 = md_u2f2(u1.y), f6 = md_u2f2(u1.z), f7 = md_u2f2(u1.w);
    x[0]=f0.x; x[1]=f0.y; x[2]=f1.x; x[3]=f1.y; x[4]=f2.x; x[5]=f2.y; x[6]=f3.x; x[7]=f3.y;
    x[8]=f4.x; x[9]=f4.y; x[10]=f5.x; x[11]=f5.y; x[12]=f6.x; x[13]=f6.y; x[14]=f7.x; x[15]=f7.y;
    w = __ldg(&sw_in[idx]);
}

// ============================================================================
// 1. B2-P14+ / B2-P16 Tensor Core Kernel v2 (1 warp/atom, 4 warps/CTA = 128 thr)
// ============================================================================
struct alignas(16) B2PTcWarp {
    int   q_j[64];
    float q_dx[64], q_dy[64], q_dz[64], q_r2[64]; // 1,280 B power-of-2 ring buffer (0 compaction shifts!)
    float sXi[16];                                // 64 B receiver packet in SMEM (0 stack!)
    union {
        struct {
            __half sX[16][16]; // 512 B XOR-swizzled neighbor packet matrix
            __half sAe[16][8]; // 256 B weighted geometry matrix e_ij * a_ij
        } mma;
        __half sU[16][8];      // 256 B one-time staging for U_i -> u_frag[2]
        float  sZ[16][12];     // 768 B float4-aligned bank-conflict-free Z = X U_i tile (2x LDS.128!)
        float  sH[16][12];     // 768 B epilogue H_i scatter
    } u;
};

template <int P_DIM, int SW_MODE, bool FP16_PKT, bool DO_VIRIAL>
__global__ void __launch_bounds__(128, 4) k_b2p_tc(
    int N, int S, float R2, float inv_du,
    const int* __restrict__ row2,
    const uint32_t* __restrict__ col2,
    const float4* __restrict__ pos_s,       // .xyz = pos, .w = uint32(sp)
    const uint4* __restrict__ lut_h16,      // [n_pairs * LUT_NI * 2]
    const B2P14Packet* __restrict__ pkt14,  // used if P_DIM==14 && FP16_PKT
    const B2P16Packet* __restrict__ pkt16,  // used if P_DIM==16 && FP16_PKT
    const float* __restrict__ X_f32,        // used if !FP16_PKT ([N * 16] padded)
    const float* __restrict__ sw_in,        // used if P_DIM==16 || !FP16_PKT
    float* __restrict__ E_atom_out,         // [N]
    float4* __restrict__ F_out,             // [N]
    float* __restrict__ b_out,              // [N * P_DIM]
    float* __restrict__ wbar_out,           // [N]
    double* __restrict__ W_out)             // [6] Voigt virial (optional)
{
    __shared__ B2PTcWarp sm[4];
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int i = blockIdx.x * 4 + wid;
    if (i >= N) return;

    B2PTcWarp& w = sm[wid];
    const float4 ri = __ldg(&pos_s[i]);
    const int spi = (int)__float_as_uint(ri.w);
    if (spi >= S) {
        if (lane == 0) {
            E_atom_out[i] = 0.0f;
            F_out[i] = make_float4(0.f, 0.f, 0.f, 0.f);
            wbar_out[i] = 0.0f;
        }
        return;
    }

    // Load receiver packet x_i once into w.sXi (identical dequantized FP16 packet when FP16_PKT=true!)
    float wi_tmp = 1.0f;
    if (lane == 0) {
        float xi_loc[16];
        if constexpr (FP16_PKT) {
            if constexpr (P_DIM == 14) load_pkt14_f32(pkt14, i, xi_loc, wi_tmp);
            else load_pkt16_f32(pkt16, sw_in, i, xi_loc, wi_tmp);
        } else {
            const float4* xp = reinterpret_cast<const float4*>(X_f32 + (size_t)i * 16);
            float4 x0 = __ldg(xp + 0), x1 = __ldg(xp + 1), x2 = __ldg(xp + 2), x3 = __ldg(xp + 3);
            xi_loc[0]=x0.x; xi_loc[1]=x0.y; xi_loc[2]=x0.z; xi_loc[3]=x0.w;
            xi_loc[4]=x1.x; xi_loc[5]=x1.y; xi_loc[6]=x1.z; xi_loc[7]=x1.w;
            xi_loc[8]=x2.x; xi_loc[9]=x2.y; xi_loc[10]=x2.z; xi_loc[11]=x2.w;
            xi_loc[12]=x3.x; xi_loc[13]=x3.y;
            xi_loc[14]=(P_DIM==16)?x3.z:0.0f; xi_loc[15]=(P_DIM==16)?x3.w:0.0f;
            wi_tmp = __ldg(&sw_in[i]);
        }
        #pragma unroll
        for (int c = 0; c < 16; ++c) w.sXi[c] = xi_loc[c];
    }
    const float wi = __shfl_sync(LF_FULL, wi_tmp, 0);
    LF_WSYNC();

    // Build U_i[:, m] = T_m^T x_i once (lanes 0..7), pack adjacent cols (2p, 2p+1) via warp shuffle
    // and store with 8 bank-conflict-free __half2 STS.32 instructions (even lanes -> even rows, odd -> odd)!
    {
        float col[16];
        if (lane < 8) {
            float xi_r[16];
            #pragma unroll
            for (int c = 0; c < 16; ++c) xi_r[c] = w.sXi[c];
            apply_Tm_vec<P_DIM>(d_b2p_P, lane, xi_r, col);
            const float sgn = (lane < 2) ? 1.0f : -1.0f;
            #pragma unroll
            for (int c = 0; c < 16; ++c) col[c] *= sgn;
        }
        const int is_odd = lane & 1;
        const int col_pair = lane & 6; // 0, 2, 4, 6
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float r0_self = col[2 * r + 0];
            const float r1_self = col[2 * r + 1];
            const float r0_peer = __shfl_xor_sync(LF_FULL, r0_self, 1);
            const float r1_peer = __shfl_xor_sync(LF_FULL, r1_self, 1);
            if (lane < 8) {
                const float lo = is_odd ? r1_peer : r0_self;
                const float hi = is_odd ? r1_self : r0_peer;
                *reinterpret_cast<__half2*>(&w.u.sU[2 * r + is_odd][col_pair]) = __floats2half2_rn(lo, hi);
            }
        }
    }
    LF_WSYNC();

    // Load U_i (16x8) permanently into warp MMA B-fragment registers u_frag[2]; sU is now dead!
    uint32_t u_frag[2];
    lf_ldsm_x2_t(u_frag, &w.u.sU[lane & 15][0]);
    LF_WSYNC();

    // Swizzle & MMA lane mapping (matches tc_unimp_s2v5.cuh exactly)
    const int ld_a_r  = (lane & 7) + ((lane >> 4) << 3);
    const int ld_a_c  = md_swz16_chunk(ld_a_r, (lane >> 3) & 1);
    const int ld_rc_r = lane & 15;
    const int ld_rc_c = md_swz16_chunk(ld_rc_r, lane >> 4);
    const int gid = lane >> 2;
    const int c0  = (lane & 3) << 1;

    float H_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float fx = 0.0f, fy = 0.0f, fz = 0.0f;
    float wbar = 0.0f;
    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f, w4 = 0.0f, w5 = 0.0f;

    const float rc2_2 = R2 * R2;
    const float inv_R2 = 1.0f / R2;

    // Stream & compact active edges into 64-entry ring buffer; SINGLE deduplicated tile body (HMMA = 2)!
    const int e_beg = __ldg(&row2[i]);
    const int tot = __ldg(&row2[i + 1]) - e_beg;
    int q_head = 0, nq = 0;
    const int e = lane & 15;

    for (int off = 0; off < tot; off += 32) {
        const int t = off + lane;
        bool act = false;
        int j_cand = 0;
        float dx_c = 0.f, dy_c = 0.f, dz_c = 0.f, r2_c = 0.f;
        if (t < tot) {
            const uint32_t eid = __ldg(&col2[e_beg + t]);
            j_cand = (int)(eid >> 5);
            const float4 rj = __ldg(&pos_s[j_cand]);
            const float4 sh = d_b2p_shifts[eid & 31u];
            dx_c = (rj.x + sh.x) - ri.x;
            dy_c = (rj.y + sh.y) - ri.y;
            dz_c = (rj.z + sh.z) - ri.z;
            r2_c = fmaf(dx_c, dx_c, fmaf(dy_c, dy_c, dz_c * dz_c));
            act = (r2_c > 1e-12f && r2_c < rc2_2);
        }
        const uint32_t bm = __ballot_sync(LF_FULL, act);
        if (act) {
            const int d = (q_head + nq + __popc(bm & ((1u << lane) - 1u))) & 63;
            w.q_j[d] = j_cand; w.q_dx[d] = dx_c; w.q_dy[d] = dy_c; w.q_dz[d] = dz_c; w.q_r2[d] = r2_c;
        }
        nq += __popc(bm);
        LF_WSYNC();

        const bool last_chunk = (off + 32 >= tot);
        while (nq >= 16 || (last_chunk && nq > 0)) {
            const int cnt = (nq >= 16) ? 16 : nq;
            const int qidx = (q_head + e) & 63;

            float dx = 0.f, dy = 0.f, dz = 0.f;
            float tx = 0.f, ty = 0.f, tz = 0.f;
            float f0 = 0.f, df0 = 0.f, f1 = 0.f, df1 = 0.f;
            float g0 = 0.f, dg0 = 0.f, g1 = 0.f, dg1 = 0.f;
            float wj_shfl = 0.0f;
            const bool active_e = (lane < 16) && (e < cnt);

            if (lane >= 16) {
                uint4 b0 = make_uint4(0u, 0u, 0u, 0u), b1 = b0;
                if (e < cnt) {
                    const int j = w.q_j[qidx];
                    if constexpr (FP16_PKT) {
                        if constexpr (P_DIM == 14) {
                            b0 = __ldg(&pkt14[j].u0);
                            b1 = __ldg(&pkt14[j].u1);
                            wj_shfl = __uint_as_float(b1.w);
                            b1.w = 0u; // CRITICAL: switch never enters MMA!
                        } else {
                            b0 = __ldg(&pkt16[j].u0);
                            b1 = __ldg(&pkt16[j].u1);
                            wj_shfl = __ldg(&sw_in[j]);
                        }
                    } else {
                        const float4* xp = reinterpret_cast<const float4*>(X_f32 + (size_t)j * 16);
                        float4 x0 = __ldg(xp + 0), x1 = __ldg(xp + 1), x2 = __ldg(xp + 2), x3 = __ldg(xp + 3);
                        b0 = md_pack_h8(x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w);
                        b1 = md_pack_h8(x2.x, x2.y, x2.z, x2.w, x3.x, x3.y,
                                        (P_DIM == 16) ? x3.z : 0.0f, (P_DIM == 16) ? x3.w : 0.0f);
                        wj_shfl = __ldg(&sw_in[j]);
                    }
                }
                *reinterpret_cast<uint4*>(&w.u.mma.sX[e][md_swz16_chunk(e, 0)]) = b0;
                *reinterpret_cast<uint4*>(&w.u.mma.sX[e][md_swz16_chunk(e, 1)]) = b1;
            }
            const float wj = __shfl_xor_sync(LF_FULL, wj_shfl, 16);
            const float e_ij = (SW_MODE == B2P_SW_ARITH) ? (0.5f * (wi + wj)) : (wi * wj);

            if (lane < 16) {
                if (e < cnt) {
                    dx = w.q_dx[qidx]; dy = w.q_dy[qidx]; dz = w.q_dz[qidx];
                    const float rho = w.q_r2[qidx];
                    const int j = w.q_j[qidx];
                    const int spj = (int)__float_as_uint(__ldg(&pos_s[j]).w);
                    const float xf = rho * inv_du;
                    const int lk = min(max((int)xf, 0), LUT_NI - 1);
                    const float fxi = xf - (float)lk;
                    const size_t lidx = ((size_t)sym_pair(spi, spj, S) * LUT_NI + lk) * 2;
                    md_eval_h2_lut(__ldg(&lut_h16[lidx + 0]), fxi, f0, df0, f1, df1);
                    md_eval_h2_lut(__ldg(&lut_h16[lidx + 1]), fxi, g0, dg0, g1, dg1);
                    df0 *= inv_du; df1 *= inv_du; dg0 *= inv_du; dg1 *= inv_du;
                    tx = dx * inv_R2; ty = dy * inv_R2; tz = dz * inv_R2;

                    *reinterpret_cast<uint4*>(&w.u.mma.sAe[e][0]) = md_pack_h8(
                        e_ij * f0, e_ij * f1,
                        e_ij * g0 * tx, e_ij * g0 * ty, e_ij * g0 * tz,
                        e_ij * g1 * tx, e_ij * g1 * ty, e_ij * g1 * tz);
                } else {
                    *reinterpret_cast<uint4*>(&w.u.mma.sAe[e][0]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            LF_WSYNC();

            // MMA 1: H_i (16x8) += X^T (16x16) * Ae (16x8)
            uint32_t xT_f[4], ae_f[2];
            v3_ldsm_x4_t(xT_f, &w.u.mma.sX[ld_a_r][ld_a_c]);
            lf_ldsm_x2_t(ae_f, &w.u.mma.sAe[e][0]);
            md_mma16816(H_acc, xT_f, ae_f[0], ae_f[1]);

            // MMA 2: Z (16x8) = X (16x16) * U_i (16x8, register-resident u_frag!)
            uint32_t x_f[4];
            v3_ldsm_x4(x_f, &w.u.mma.sX[ld_rc_r][ld_rc_c]);
            float Z_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            md_mma16816(Z_acc, x_f, u_frag[0], u_frag[1]);
            LF_WSYNC();

            // Scatter Z_acc to float4-aligned bank-conflict-free sZ[16][12]
            *reinterpret_cast<float2*>(&w.u.sZ[gid][c0])     = make_float2(Z_acc[0], Z_acc[1]);
            *reinterpret_cast<float2*>(&w.u.sZ[gid + 8][c0]) = make_float2(Z_acc[2], Z_acc[3]);
            LF_WSYNC();

            // Immediate consumption via 2 x LDS.128 (float4) loads — zero bank conflicts!
            if (active_e) {
                const float4 z0 = *reinterpret_cast<const float4*>(&w.u.sZ[e][0]);
                const float4 z1 = *reinterpret_cast<const float4*>(&w.u.sZ[e][4]);
                const float u0  = z0.x, u1  = z0.y;
                const float h0x = z0.z, h0y = z0.w, h0z = z1.x;
                const float h1x = z1.y, h1y = z1.z, h1z = z1.w;

                const float h0_t = fmaf(h0x, tx, fmaf(h0y, ty, h0z * tz));
                const float h1_t = fmaf(h1x, tx, fmaf(h1y, ty, h1z * tz));
                const float pair_u = fmaf(u0, f0, fmaf(u1, f1, fmaf(g0, h0_t, g1 * h1_t)));
                wbar = fmaf((SW_MODE == B2P_SW_ARITH) ? 0.5f : wj, pair_u, wbar);

                const float c_rad = 2.0f * fmaf(u0, df0, fmaf(u1, df1, fmaf(h0_t, dg0, h1_t * dg1)));
                const float gx = e_ij * fmaf(c_rad, dx, inv_R2 * fmaf(g0, h0x, g1 * h1x));
                const float gy = e_ij * fmaf(c_rad, dy, inv_R2 * fmaf(g0, h0y, g1 * h1y));
                const float gz = e_ij * fmaf(c_rad, dz, inv_R2 * fmaf(g0, h0z, g1 * h1z));
                fx += gx; fy += gy; fz += gz;

                if constexpr (DO_VIRIAL) {
                    w0 = fmaf(0.5f * gx, dx, w0); w1 = fmaf(0.5f * gy, dy, w1); w2 = fmaf(0.5f * gz, dz, w2);
                    w3 = fmaf(0.5f * gx, dy, w3); w4 = fmaf(0.5f * gx, dz, w4); w5 = fmaf(0.5f * gy, dz, w5);
                }
            }
            LF_WSYNC();

            q_head = (q_head + cnt) & 63;
            nq -= cnt;
        }
    }

    // Epilogue: scatter H_acc -> sH[16][12], contract b_i = sum_m T_m H[:, m]
    *reinterpret_cast<float2*>(&w.u.sH[gid][c0])     = make_float2(H_acc[0], H_acc[1]);
    *reinterpret_cast<float2*>(&w.u.sH[gid + 8][c0]) = make_float2(H_acc[2], H_acc[3]);
    LF_WSYNC();

    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        fx   += __shfl_xor_sync(LF_FULL, fx, off);
        fy   += __shfl_xor_sync(LF_FULL, fy, off);
        fz   += __shfl_xor_sync(LF_FULL, fz, off);
        wbar += __shfl_xor_sync(LF_FULL, wbar, off);
        if constexpr (DO_VIRIAL) {
            w0 += __shfl_xor_sync(LF_FULL, w0, off); w1 += __shfl_xor_sync(LF_FULL, w1, off);
            w2 += __shfl_xor_sync(LF_FULL, w2, off); w3 += __shfl_xor_sync(LF_FULL, w3, off);
            w4 += __shfl_xor_sync(LF_FULL, w4, off); w5 += __shfl_xor_sync(LF_FULL, w5, off);
        }
    }

    float tm_col[16];
    if (lane < 8) {
        float hm[16];
        #pragma unroll
        for (int c = 0; c < 16; ++c) hm[c] = w.u.sH[c][lane];
        apply_Tm_vec<P_DIM>(d_b2p_P, lane, hm, tm_col);
    }
    LF_WSYNC();
    if (lane < 8) {
        #pragma unroll
        for (int c = 0; c < P_DIM; ++c) w.u.sZ[c][lane] = tm_col[c];
    }
    LF_WSYNC();

    float e_lane = 0.0f;
    if (lane < P_DIM) {
        const float4 b0 = *reinterpret_cast<const float4*>(&w.u.sZ[lane][0]);
        const float4 b1 = *reinterpret_cast<const float4*>(&w.u.sZ[lane][4]);
        const float bc = (b0.x + b0.y + b0.z + b0.w) + (b1.x + b1.y + b1.z + b1.w);
        b_out[(size_t)i * P_DIM + lane] = bc;
        e_lane = w.sXi[lane] * bc;
    }
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) e_lane += __shfl_xor_sync(LF_FULL, e_lane, off);

    if (lane == 0) {
        E_atom_out[i] = 0.5f * e_lane;
        F_out[i] = make_float4(fx, fy, fz, 0.0f);
        wbar_out[i] = wbar;
        if constexpr (DO_VIRIAL) {
            atomicAdd(&W_out[0], (double)w0); atomicAdd(&W_out[1], (double)w1); atomicAdd(&W_out[2], (double)w2);
            atomicAdd(&W_out[3], (double)w3); atomicAdd(&W_out[4], (double)w4); atomicAdd(&W_out[5], (double)w5);
        }
    }
}

// ============================================================================
// 2. B2-P14+ / B2-P16 SIMT Kernel v2 (LPA = 8 or 16, phased low-register loop)
//    Evaluates lut[0] (even) then lut[1] (odd) sequentially, streaming M(Q)v
//    one vector at a time and reading receiver x_i/Q_i from SMEM -> <= 80-96 regs, 0 stack!
// ============================================================================
__device__ __forceinline__ void mq_mul_v(
    float q0, float q1, float q2, float q3, float q4,
    float vx, float vy, float vz,
    float& ox, float& oy, float& oz)
{
    const float m00 =  INV_SQRT2_F * q0 - INV_SQRT6_F * q1;
    const float m11 = -INV_SQRT2_F * q0 - INV_SQRT6_F * q1;
    const float m22 =  TWO_ISQRT6_F * q1;
    const float m01 =  INV_SQRT2_F * q2;
    const float m02 =  INV_SQRT2_F * q3;
    const float m12 =  INV_SQRT2_F * q4;
    ox = fmaf(m00, vx, fmaf(m01, vy, m02 * vz));
    oy = fmaf(m01, vx, fmaf(m11, vy, m12 * vz));
    oz = fmaf(m02, vx, fmaf(m12, vy, m22 * vz));
}

template <int P_DIM, int SW_MODE, bool FP16_PKT, int LPA, bool DO_VIRIAL>
__global__ void __launch_bounds__(256, (P_DIM == 14 && FP16_PKT && !DO_VIRIAL) ? 3 : 2) k_b2p_simt(
    int N, int S, float R2, float inv_du,
    const int* __restrict__ row2,
    const uint32_t* __restrict__ col2,
    const float4* __restrict__ pos_s,
    const uint4* __restrict__ lut_h16,
    const B2P14Packet* __restrict__ pkt14,
    const B2P16Packet* __restrict__ pkt16,
    const float* __restrict__ X_f32,
    const float* __restrict__ sw_in,
    float* __restrict__ E_atom_out,
    float4* __restrict__ F_out,
    float* __restrict__ b_out,
    float* __restrict__ wbar_out,
    double* __restrict__ W_out)
{
    constexpr int APB = 256 / LPA;
    constexpr int NS  = P_DIM - 11;
    constexpr int IV  = NS;
    constexpr int IQ  = NS + 6;

    __shared__ float sXi[APB][16];
    __shared__ float sWi[APB];

    const int la = threadIdx.x / LPA;
    const int ln = threadIdx.x & (LPA - 1);
    const int i = blockIdx.x * APB + la;
    const bool valid = (i < N);

    float4 ri = make_float4(0.f, 0.f, 0.f, 0.f);
    int spi = S;
    if (valid) {
        ri = __ldg(&pos_s[i]);
        spi = (int)__float_as_uint(ri.w);
    }
    const bool live = valid && (spi < S);
    if (valid && !live && ln == 0) {
        E_atom_out[i] = 0.0f;
        F_out[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        wbar_out[i] = 0.0f;
    }

    if (live && ln == 0) {
        float xi_loc[16];
        float wi_loc = 1.0f;
        if constexpr (FP16_PKT) {
            if constexpr (P_DIM == 14) load_pkt14_f32(pkt14, i, xi_loc, wi_loc);
            else load_pkt16_f32(pkt16, sw_in, i, xi_loc, wi_loc);
        } else {
            const float4* xp = reinterpret_cast<const float4*>(X_f32 + (size_t)i * 16);
            float4 x0 = __ldg(xp + 0), x1 = __ldg(xp + 1), x2 = __ldg(xp + 2), x3 = __ldg(xp + 3);
            xi_loc[0]=x0.x; xi_loc[1]=x0.y; xi_loc[2]=x0.z; xi_loc[3]=x0.w;
            xi_loc[4]=x1.x; xi_loc[5]=x1.y; xi_loc[6]=x1.z; xi_loc[7]=x1.w;
            xi_loc[8]=x2.x; xi_loc[9]=x2.y; xi_loc[10]=x2.z; xi_loc[11]=x2.w;
            xi_loc[12]=x3.x; xi_loc[13]=x3.y;
            xi_loc[14]=(P_DIM==16)?x3.z:0.0f; xi_loc[15]=(P_DIM==16)?x3.w:0.0f;
            wi_loc = __ldg(&sw_in[i]);
        }
        #pragma unroll
        for (int c = 0; c < 16; ++c) sXi[la][c] = xi_loc[c];
        sWi[la] = wi_loc;
    }
    __syncwarp();

    if (!live) return;

    const float* xi = sXi[la];
    const float wi = sWi[la];
    const float rc2_2 = R2 * R2;
    const float inv_R2 = 1.0f / R2;

    float bi[P_DIM];
    #pragma unroll
    for (int c = 0; c < P_DIM; ++c) bi[c] = 0.0f;
    float fx = 0.f, fy = 0.f, fz = 0.f, wbar = 0.f;
    float w0 = 0.f, w1 = 0.f, w2 = 0.f, w3 = 0.f, w4 = 0.f, w5 = 0.f;

    const int e_beg = __ldg(&row2[i]);
    const int e_end = __ldg(&row2[i + 1]);

    #pragma unroll 1
    for (int e = e_beg + ln; e < e_end; e += LPA) {
        const uint32_t eid = __ldg(&col2[e]);
        const int j = (int)(eid >> 5);
        const float4 rj = __ldg(&pos_s[j]);
        const float4 sh = d_b2p_shifts[eid & 31u];
        const float dx = (rj.x + sh.x) - ri.x;
        const float dy = (rj.y + sh.y) - ri.y;
        const float dz = (rj.z + sh.z) - ri.z;
        const float rho = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
        if (rho <= 1e-12f || rho >= rc2_2) continue;

        const int spj = (int)__float_as_uint(rj.w);
        const float xf = rho * inv_du;
        const int lk = min(max((int)xf, 0), LUT_NI - 1);
        const float fxi = xf - (float)lk;
        const size_t lidx = ((size_t)sym_pair(spi, spj, S) * LUT_NI + lk) * 2;

        // Keep neighbor packet packed in 8 uint32 regs (u0, u1) when FP16_PKT=true to stay <= 80 regs!
        uint4 pk0 = make_uint4(0u, 0u, 0u, 0u), pk1 = pk0;
        float wj = 1.0f;
        if constexpr (FP16_PKT) {
            if constexpr (P_DIM == 14) {
                pk0 = __ldg(&pkt14[j].u0);
                pk1 = __ldg(&pkt14[j].u1);
                wj  = __uint_as_float(pk1.w);
            } else {
                pk0 = __ldg(&pkt16[j].u0);
                pk1 = __ldg(&pkt16[j].u1);
                wj  = __ldg(&sw_in[j]);
            }
        } else {
            wj = __ldg(&sw_in[j]);
        }

        auto get_xj = [&](int c) -> float {
            if constexpr (FP16_PKT) {
                uint32_t w32 = (c < 2) ? pk0.x : ((c < 4) ? pk0.y : ((c < 6) ? pk0.z : ((c < 8) ? pk0.w :
                               ((c < 10) ? pk1.x : ((c < 12) ? pk1.y : ((c < 14) ? pk1.z : pk1.w))))));
                float2 f2 = md_u2f2(w32);
                return (c & 1) ? f2.y : f2.x;
            } else {
                return __ldg(&X_f32[(size_t)j * 16 + c]);
            }
        };

        const float e_ij = (SW_MODE == B2P_SW_ARITH) ? (0.5f * (wi + wj)) : (wi * wj);

        float pair_u = 0.0f;
        float c_rad  = 0.0f;

        // ---- Phase A: Even channels (lut[0] -> f0, df0, f1, df1) ----
        {
            float f0, df0, f1, df1;
            md_eval_h2_lut(__ldg(&lut_h16[lidx + 0]), fxi, f0, df0, f1, df1);
            df0 *= inv_du; df1 *= inv_du;

            const float v00 = fmaf(xi[IV+0], get_xj(IV+0), fmaf(xi[IV+1], get_xj(IV+1), xi[IV+2]*get_xj(IV+2)));
            const float v01 = fmaf(xi[IV+0], get_xj(IV+3), fmaf(xi[IV+1], get_xj(IV+4), xi[IV+2]*get_xj(IV+5)))
                            + fmaf(xi[IV+3], get_xj(IV+0), fmaf(xi[IV+4], get_xj(IV+1), xi[IV+5]*get_xj(IV+2)));
            const float v11 = fmaf(xi[IV+3], get_xj(IV+3), fmaf(xi[IV+4], get_xj(IV+4), xi[IV+5]*get_xj(IV+5)));
            const float qdot = fmaf(xi[IQ+0], get_xj(IQ+0), fmaf(xi[IQ+1], get_xj(IQ+1),
                               fmaf(xi[IQ+2], get_xj(IQ+2), fmaf(xi[IQ+3], get_xj(IQ+3), xi[IQ+4]*get_xj(IQ+4)))));

            #pragma unroll 1
            for (int k = 0; k < 2; ++k) {
                const float fk  = (k == 0) ? f0  : f1;
                const float dfk = (k == 0) ? df0 : df1;
                const float efk = e_ij * fk;
                float uk = 0.0f;
                #pragma unroll
                for (int a = 0; a < NS; ++a) {
                    float rj_s = 0.0f;
                    #pragma unroll
                    for (int b = 0; b < NS; ++b) rj_s = fmaf(d_b2p_P.S[k][a][b], get_xj(b), rj_s);
                    uk = fmaf(xi[a], rj_s, uk);
                    bi[a] = fmaf(efk, rj_s, bi[a]);
                }
                const float vk00 = d_b2p_P.V[k][0][0], vk01 = d_b2p_P.V[k][0][1], vk11 = d_b2p_P.V[k][1][1];
                uk = fmaf(vk00, v00, fmaf(vk01, v01, fmaf(vk11, v11, fmaf(d_b2p_P.Q[k], qdot, uk))));
                pair_u = fmaf(uk, fk, pair_u);
                c_rad  = fmaf(uk, dfk, c_rad);

                #pragma unroll
                for (int d = 0; d < 3; ++d) {
                    const float xj0d = get_xj(IV+d), xj1d = get_xj(IV+3+d);
                    bi[IV + d]     = fmaf(efk, fmaf(vk00, xj0d, vk01 * xj1d), bi[IV + d]);
                    bi[IV + 3 + d] = fmaf(efk, fmaf(vk01, xj0d, vk11 * xj1d), bi[IV + 3 + d]);
                }
                const float efq = efk * d_b2p_P.Q[k];
                #pragma unroll
                for (int c = 0; c < 5; ++c) bi[IQ + c] = fmaf(efq, get_xj(IQ + c), bi[IQ + c]);
            }
        }

        // ---- Phase B: Odd channels (lut[1] -> g0, dg0, g1, dg1; 0 simultaneous h0/h1 live regs!) ----
        float ghx = 0.f, ghy = 0.f, ghz = 0.f;
        {
            float g0, dg0, g1, dg1;
            md_eval_h2_lut(__ldg(&lut_h16[lidx + 1]), fxi, g0, dg0, g1, dg1);
            dg0 *= inv_du; dg1 *= inv_du;

            const float tx = dx * inv_R2, ty = dy * inv_R2, tz = dz * inv_R2;
            const float vj0_t = fmaf(get_xj(IV+0), tx, fmaf(get_xj(IV+1), ty, get_xj(IV+2) * tz));
            const float vj1_t = fmaf(get_xj(IV+3), tx, fmaf(get_xj(IV+4), ty, get_xj(IV+5) * tz));

            // Combine scalar-vector odd into gh & c_rad one k at a time (saves 6 regs!)
            #pragma unroll 1
            for (int k = 0; k < 2; ++k) {
                const float gk = (k == 0) ? g0 : g1;
                const float dgk = (k == 0) ? dg0 : dg1;
                const float egk = e_ij * gk;
                float ci0 = 0.f, ci1 = 0.f, cj0 = 0.f, cj1 = 0.f;
                #pragma unroll
                for (int a = 0; a < NS; ++a) {
                    const float c0a = d_b2p_P.C[k][a][0], c1a = d_b2p_P.C[k][a][1];
                    ci0 = fmaf(c0a, xi[a], ci0); ci1 = fmaf(c1a, xi[a], ci1);
                    cj0 = fmaf(c0a, get_xj(a), cj0); cj1 = fmaf(c1a, get_xj(a), cj1);
                    bi[a] = fmaf(egk, fmaf(c0a, vj0_t, c1a * vj1_t), bi[a]);
                }
                const float hkx = ci0*get_xj(IV+0) + ci1*get_xj(IV+3) - cj0*xi[IV+0] - cj1*xi[IV+3];
                const float hky = ci0*get_xj(IV+1) + ci1*get_xj(IV+4) - cj0*xi[IV+1] - cj1*xi[IV+4];
                const float hkz = ci0*get_xj(IV+2) + ci1*get_xj(IV+5) - cj0*xi[IV+2] - cj1*xi[IV+5];
                const float hk_t = fmaf(hkx, tx, fmaf(hky, ty, hkz * tz));
                pair_u = fmaf(gk, hk_t, pair_u);
                c_rad  = fmaf(dgk, hk_t, c_rad);
                ghx = fmaf(gk, hkx, ghx); ghy = fmaf(gk, hky, ghy); ghz = fmaf(gk, hkz, ghz);

                bi[IV+0] = fmaf(-egk*cj0, tx, bi[IV+0]); bi[IV+1] = fmaf(-egk*cj0, ty, bi[IV+1]); bi[IV+2] = fmaf(-egk*cj0, tz, bi[IV+2]);
                bi[IV+3] = fmaf(-egk*cj1, tx, bi[IV+3]); bi[IV+4] = fmaf(-egk*cj1, ty, bi[IV+4]); bi[IV+5] = fmaf(-egk*cj1, tz, bi[IV+5]);
            }

            // Stream M(Q_j)*v_{ib} - M(Q_i)*v_{jb} directly into weighted (pair_u, c_rad, gh)!
            {
                const float gd0  = fmaf(g0,  d_b2p_P.D[0][0], g1  * d_b2p_P.D[1][0]);
                const float dgd0 = fmaf(dg0, d_b2p_P.D[0][0], dg1 * d_b2p_P.D[1][0]);
                const float gd1  = fmaf(g0,  d_b2p_P.D[0][1], g1  * d_b2p_P.D[1][1]);
                const float dgd1 = fmaf(dg0, d_b2p_P.D[0][1], dg1 * d_b2p_P.D[1][1]);

                float ax, ay, az, bx, by, bz;
                mq_mul_v(get_xj(IQ+0), get_xj(IQ+1), get_xj(IQ+2), get_xj(IQ+3), get_xj(IQ+4),
                         xi[IV+0], xi[IV+1], xi[IV+2], ax, ay, az);
                mq_mul_v(xi[IQ+0], xi[IQ+1], xi[IQ+2], xi[IQ+3], xi[IQ+4],
                         get_xj(IV+0), get_xj(IV+1), get_xj(IV+2), bx, by, bz);
                ax -= bx; ay -= by; az -= bz;
                const float dt0 = fmaf(ax, tx, fmaf(ay, ty, az * tz));
                pair_u = fmaf(gd0, dt0, pair_u); c_rad = fmaf(dgd0, dt0, c_rad);
                ghx = fmaf(gd0, ax, ghx); ghy = fmaf(gd0, ay, ghy); ghz = fmaf(gd0, az, ghz);

                mq_mul_v(get_xj(IQ+0), get_xj(IQ+1), get_xj(IQ+2), get_xj(IQ+3), get_xj(IQ+4),
                         xi[IV+3], xi[IV+4], xi[IV+5], ax, ay, az);
                mq_mul_v(xi[IQ+0], xi[IQ+1], xi[IQ+2], xi[IQ+3], xi[IQ+4],
                         get_xj(IV+3), get_xj(IV+4), get_xj(IV+5), bx, by, bz);
                ax -= bx; ay -= by; az -= bz;
                const float dt1 = fmaf(ax, tx, fmaf(ay, ty, az * tz));
                pair_u = fmaf(gd1, dt1, pair_u); c_rad = fmaf(dgd1, dt1, c_rad);
                ghx = fmaf(gd1, ax, ghx); ghy = fmaf(gd1, ay, ghy); ghz = fmaf(gd1, az, ghz);

                mq_mul_v(get_xj(IQ+0), get_xj(IQ+1), get_xj(IQ+2), get_xj(IQ+3), get_xj(IQ+4),
                         tx, ty, tz, ax, ay, az);
                const float ed0 = e_ij * gd0;
                const float ed1 = e_ij * gd1;
                bi[IV+0] = fmaf(ed0, ax, bi[IV+0]); bi[IV+1] = fmaf(ed0, ay, bi[IV+1]); bi[IV+2] = fmaf(ed0, az, bi[IV+2]);
                bi[IV+3] = fmaf(ed1, ax, bi[IV+3]); bi[IV+4] = fmaf(ed1, ay, bi[IV+4]); bi[IV+5] = fmaf(ed1, az, bi[IV+5]);

                const float vx = fmaf(ed0, get_xj(IV+0), ed1 * get_xj(IV+3));
                const float vy = fmaf(ed0, get_xj(IV+1), ed1 * get_xj(IV+4));
                const float vz = fmaf(ed0, get_xj(IV+2), ed1 * get_xj(IV+5));
                bi[IQ+0] = fmaf(-INV_SQRT2_F,  vx*tx - vy*ty, bi[IQ+0]);
                bi[IQ+1] = fmaf(-1.0f, (-INV_SQRT6_F) * (vx*tx + vy*ty) + TWO_ISQRT6_F * (vz*tz), bi[IQ+1]);
                bi[IQ+2] = fmaf(-INV_SQRT2_F,  vx*ty + vy*tx, bi[IQ+2]);
                bi[IQ+3] = fmaf(-INV_SQRT2_F,  vx*tz + vz*tx, bi[IQ+3]);
                bi[IQ+4] = fmaf(-INV_SQRT2_F,  vy*tz + vz*ty, bi[IQ+4]);
            }
        }

        wbar = fmaf((SW_MODE == B2P_SW_ARITH) ? 0.5f : wj, pair_u, wbar);
        const float cr2 = 2.0f * c_rad;
        const float gx = e_ij * fmaf(cr2, dx, inv_R2 * ghx);
        const float gy = e_ij * fmaf(cr2, dy, inv_R2 * ghy);
        const float gz = e_ij * fmaf(cr2, dz, inv_R2 * ghz);
        fx += gx; fy += gy; fz += gz;

        if constexpr (DO_VIRIAL) {
            w0 = fmaf(0.5f * gx, dx, w0); w1 = fmaf(0.5f * gy, dy, w1); w2 = fmaf(0.5f * gz, dz, w2);
            w3 = fmaf(0.5f * gx, dy, w3); w4 = fmaf(0.5f * gx, dz, w4); w5 = fmaf(0.5f * gy, dz, w5);
        }
    }

    // Sub-warp LPA-lane reduction
    #pragma unroll
    for (int off = LPA >> 1; off > 0; off >>= 1) {
        fx   += __shfl_down_sync(LF_FULL, fx, off, LPA);
        fy   += __shfl_down_sync(LF_FULL, fy, off, LPA);
        fz   += __shfl_down_sync(LF_FULL, fz, off, LPA);
        wbar += __shfl_down_sync(LF_FULL, wbar, off, LPA);
        #pragma unroll
        for (int c = 0; c < P_DIM; ++c) bi[c] += __shfl_down_sync(LF_FULL, bi[c], off, LPA);
        if constexpr (DO_VIRIAL) {
            w0 += __shfl_down_sync(LF_FULL, w0, off, LPA); w1 += __shfl_down_sync(LF_FULL, w1, off, LPA);
            w2 += __shfl_down_sync(LF_FULL, w2, off, LPA); w3 += __shfl_down_sync(LF_FULL, w3, off, LPA);
            w4 += __shfl_down_sync(LF_FULL, w4, off, LPA); w5 += __shfl_down_sync(LF_FULL, w5, off, LPA);
        }
    }

    if (ln == 0) {
        float ei = 0.0f;
        #pragma unroll
        for (int c = 0; c < P_DIM; ++c) {
            b_out[(size_t)i * P_DIM + c] = bi[c];
            ei = fmaf(xi[c], bi[c], ei);
        }
        E_atom_out[i] = 0.5f * ei;
        F_out[i] = make_float4(fx, fy, fz, 0.0f);
        wbar_out[i] = wbar;
        if constexpr (DO_VIRIAL) {
            atomicAdd(&W_out[0], (double)w0); atomicAdd(&W_out[1], (double)w1); atomicAdd(&W_out[2], (double)w2);
            atomicAdd(&W_out[3], (double)w3); atomicAdd(&W_out[4], (double)w4); atomicAdd(&W_out[5], (double)w5);
        }
    }
}

// ============================================================================
// 3. B2-P8 SIMT Baseline (8-wide: 2 scalars + 2 vectors, LPA=8, 256 thr/CTA)
//    Mirrors Loup-T B2-P (loupt_ws.cuh) for relative speed comparison.
// ============================================================================
template <int SW_MODE, bool DO_VIRIAL>
__global__ void __launch_bounds__(256, 3) k_b2p8_simt(
    int N, int S, float R2, float inv_du,
    const int* __restrict__ row2,
    const uint32_t* __restrict__ col2,
    const float4* __restrict__ pos_s,
    const uint4* __restrict__ lut_h16,
    const B2P8Packet* __restrict__ pkt8,
    const float* __restrict__ sw_in,
    float* __restrict__ E_atom_out,
    float4* __restrict__ F_out,
    float* __restrict__ b_out,
    float* __restrict__ wbar_out,
    double* __restrict__ W_out)
{
    constexpr int LPA = 8;
    constexpr int APB = 32;
    const int la = threadIdx.x >> 3;
    const int ln = threadIdx.x & 7;
    const int i = blockIdx.x * APB + la;
    if (i >= N) return;

    const float4 ri = __ldg(&pos_s[i]);
    const int spi = (int)__float_as_uint(ri.w);
    if (spi >= S) {
        if (ln == 0) { E_atom_out[i] = 0.f; F_out[i] = make_float4(0.f,0.f,0.f,0.f); wbar_out[i] = 0.f; }
        return;
    }

    const uint4 ui = __ldg(&pkt8[i].u0);
    float2 i0 = md_u2f2(ui.x), i1 = md_u2f2(ui.y), i2 = md_u2f2(ui.z), i3 = md_u2f2(ui.w);
    const float xi[8] = {i0.x, i0.y, i1.x, i1.y, i2.x, i2.y, i3.x, i3.y};
    const float wi = __ldg(&sw_in[i]);
    const float rc2_2 = R2 * R2, inv_R2 = 1.0f / R2;

    float bi[8] = {};
    float fx = 0.f, fy = 0.f, fz = 0.f, wbar = 0.f;
    float w0 = 0.f, w1 = 0.f, w2 = 0.f, w3 = 0.f, w4 = 0.f, w5 = 0.f;
    const int e_beg = __ldg(&row2[i]), e_end = __ldg(&row2[i + 1]);

    #pragma unroll 1
    for (int e = e_beg + ln; e < e_end; e += LPA) {
        const uint32_t eid = __ldg(&col2[e]);
        const int j = (int)(eid >> 5);
        const float4 rj = __ldg(&pos_s[j]);
        const float4 sh = d_b2p_shifts[eid & 31u];
        const float dx = (rj.x + sh.x) - ri.x, dy = (rj.y + sh.y) - ri.y, dz = (rj.z + sh.z) - ri.z;
        const float rho = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
        if (rho <= 1e-12f || rho >= rc2_2) continue;

        const int spj = (int)__float_as_uint(rj.w);
        const float xf = rho * inv_du;
        const int lk = min(max((int)xf, 0), LUT_NI - 1);
        const float fxi = xf - (float)lk;
        const size_t lidx = ((size_t)sym_pair(spi, spj, S) * LUT_NI + lk) * 2;
        float f0, df0, f1, df1, g0, dg0, g1, dg1;
        md_eval_h2_lut(__ldg(&lut_h16[lidx + 0]), fxi, f0, df0, f1, df1);
        md_eval_h2_lut(__ldg(&lut_h16[lidx + 1]), fxi, g0, dg0, g1, dg1);
        df0 *= inv_du; df1 *= inv_du; dg0 *= inv_du; dg1 *= inv_du;

        const uint4 uj = __ldg(&pkt8[j].u0);
        float2 j0 = md_u2f2(uj.x), j1 = md_u2f2(uj.y), j2 = md_u2f2(uj.z), j3 = md_u2f2(uj.w);
        const float xj[8] = {j0.x, j0.y, j1.x, j1.y, j2.x, j2.y, j3.x, j3.y};
        const float wj = __ldg(&sw_in[j]);
        const float e_ij = (SW_MODE == B2P_SW_ARITH) ? (0.5f * (wi + wj)) : (wi * wj);
        const float tx = dx * inv_R2, ty = dy * inv_R2, tz = dz * inv_R2;

        const float v00 = xi[2]*xj[2] + xi[3]*xj[3] + xi[4]*xj[4];
        const float v01 = xi[2]*xj[5] + xi[3]*xj[6] + xi[4]*xj[7];
        const float v10 = xi[5]*xj[2] + xi[6]*xj[3] + xi[7]*xj[4];
        const float v11 = xi[5]*xj[5] + xi[6]*xj[6] + xi[7]*xj[7];
        const float vj0_t = xj[2]*tx + xj[3]*ty + xj[4]*tz;
        const float vj1_t = xj[5]*tx + xj[6]*ty + xj[7]*tz;

        float u[2], h[2][3];
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const float efk = e_ij * ((k == 0) ? f0 : f1);
            const float s0j = d_b2p_P.S[k][0][0]*xj[0] + d_b2p_P.S[k][0][1]*xj[1];
            const float s1j = d_b2p_P.S[k][1][0]*xj[0] + d_b2p_P.S[k][1][1]*xj[1];
            u[k] = xi[0]*s0j + xi[1]*s1j
                 + d_b2p_P.V[k][0][0]*v00 + d_b2p_P.V[k][0][1]*(v01 + v10) + d_b2p_P.V[k][1][1]*v11;
            bi[0] = fmaf(efk, s0j, bi[0]); bi[1] = fmaf(efk, s1j, bi[1]);
            #pragma unroll
            for (int d = 0; d < 3; ++d) {
                bi[2+d] = fmaf(efk, fmaf(d_b2p_P.V[k][0][0], xj[2+d], d_b2p_P.V[k][0][1]*xj[5+d]), bi[2+d]);
                bi[5+d] = fmaf(efk, fmaf(d_b2p_P.V[k][0][1], xj[2+d], d_b2p_P.V[k][1][1]*xj[5+d]), bi[5+d]);
            }
            const float egk = e_ij * ((k == 0) ? g0 : g1);
            const float ci0 = d_b2p_P.C[k][0][0]*xi[0] + d_b2p_P.C[k][1][0]*xi[1];
            const float ci1 = d_b2p_P.C[k][0][1]*xi[0] + d_b2p_P.C[k][1][1]*xi[1];
            const float cj0 = d_b2p_P.C[k][0][0]*xj[0] + d_b2p_P.C[k][1][0]*xj[1];
            const float cj1 = d_b2p_P.C[k][0][1]*xj[0] + d_b2p_P.C[k][1][1]*xj[1];
            bi[0] = fmaf(egk, fmaf(d_b2p_P.C[k][0][0], vj0_t, d_b2p_P.C[k][0][1]*vj1_t), bi[0]);
            bi[1] = fmaf(egk, fmaf(d_b2p_P.C[k][1][0], vj0_t, d_b2p_P.C[k][1][1]*vj1_t), bi[1]);
            bi[2] = fmaf(-egk*cj0, tx, bi[2]); bi[3] = fmaf(-egk*cj0, ty, bi[3]); bi[4] = fmaf(-egk*cj0, tz, bi[4]);
            bi[5] = fmaf(-egk*cj1, tx, bi[5]); bi[6] = fmaf(-egk*cj1, ty, bi[6]); bi[7] = fmaf(-egk*cj1, tz, bi[7]);
            #pragma unroll
            for (int al = 0; al < 3; ++al)
                h[k][al] = ci0*xj[2+al] + ci1*xj[5+al] - cj0*xi[2+al] - cj1*xi[5+al];
        }
        const float h0_t = h[0][0]*tx + h[0][1]*ty + h[0][2]*tz;
        const float h1_t = h[1][0]*tx + h[1][1]*ty + h[1][2]*tz;
        const float pair_u = u[0]*f0 + u[1]*f1 + g0*h0_t + g1*h1_t;
        wbar = fmaf((SW_MODE == B2P_SW_ARITH) ? 0.5f : wj, pair_u, wbar);

        const float c_rad = 2.0f * (u[0]*df0 + u[1]*df1 + h0_t*dg0 + h1_t*dg1);
        const float gx = e_ij * (c_rad * dx + inv_R2 * (g0*h[0][0] + g1*h[1][0]));
        const float gy = e_ij * (c_rad * dy + inv_R2 * (g0*h[0][1] + g1*h[1][1]));
        const float gz = e_ij * (c_rad * dz + inv_R2 * (g0*h[0][2] + g1*h[1][2]));
        fx += gx; fy += gy; fz += gz;
        if constexpr (DO_VIRIAL) {
            w0 = fmaf(0.5f*gx, dx, w0); w1 = fmaf(0.5f*gy, dy, w1); w2 = fmaf(0.5f*gz, dz, w2);
            w3 = fmaf(0.5f*gx, dy, w3); w4 = fmaf(0.5f*gx, dz, w4); w5 = fmaf(0.5f*gy, dz, w5);
        }
    }

    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        fx += __shfl_down_sync(LF_FULL, fx, off, 8);
        fy += __shfl_down_sync(LF_FULL, fy, off, 8);
        fz += __shfl_down_sync(LF_FULL, fz, off, 8);
        wbar += __shfl_down_sync(LF_FULL, wbar, off, 8);
        #pragma unroll
        for (int c = 0; c < 8; ++c) bi[c] += __shfl_down_sync(LF_FULL, bi[c], off, 8);
        if constexpr (DO_VIRIAL) {
            w0 += __shfl_down_sync(LF_FULL, w0, off, 8); w1 += __shfl_down_sync(LF_FULL, w1, off, 8);
            w2 += __shfl_down_sync(LF_FULL, w2, off, 8); w3 += __shfl_down_sync(LF_FULL, w3, off, 8);
            w4 += __shfl_down_sync(LF_FULL, w4, off, 8); w5 += __shfl_down_sync(LF_FULL, w5, off, 8);
        }
    }
    if (ln == 0) {
        float ei = 0.0f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) { b_out[(size_t)i * 8 + c] = bi[c]; ei = fmaf(xi[c], bi[c], ei); }
        E_atom_out[i] = 0.5f * ei;
        F_out[i] = make_float4(fx, fy, fz, 0.0f);
        wbar_out[i] = wbar;
        if constexpr (DO_VIRIAL) {
            atomicAdd(&W_out[0], (double)w0); atomicAdd(&W_out[1], (double)w1); atomicAdd(&W_out[2], (double)w2);
            atomicAdd(&W_out[3], (double)w3); atomicAdd(&W_out[4], (double)w4); atomicAdd(&W_out[5], (double)w5);
        }
    }
}

} // namespace loup_f
