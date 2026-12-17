#pragma once
// ============================================================================
// b2p14_kernels.cuh — Gate 0A Production CUDA Kernels for Loup-F v2:
//   1. k_b2p_tc<P_DIM, SW_MODE, FP16_PKT>:
//      FP16 mma.sync.aligned.m16n8k16 (2 MMAs per 16-neighbor tile):
//        - MMA 1: H_i += X^T diag(e) A   (16x8x16, X^T via v3_ldsm_x4_t)
//        - MMA 2: Z    = X U_i           (16x8x16, X   via v3_ldsm_x4, U_i in regs!)
//      Stages X once into XOR-swizzled SMEM, byte-28 FP32 switch unpacked
//      before zeroing lane word so w_j never enters MMA, identical dequantized
//      packets at both endpoint roles, 0 B stack, 0 force atomics.
//   2. k_b2p_simt<P_DIM, SW_MODE, FP16_PKT, LPA>:
//      Register-lean SIMT kernel (LPA = 8 or 16 lanes/atom), zero tile-tail
//      waste at short neighbor lists (M_avg = 18..22), exact sparse T_m eval.
//   3. k_b2p8_simt<SW_MODE>:
//      8-wide (2,2,0,0) SIMT fast baseline mirroring loupt_ws.cuh B2-P FULL5.
//
// References:
//   - Loup_Foundation_Pareto.md §2, §3, §5
//   - LoupMD-tcunimp/src/tcunimp/tc_unimp_s2v3.cuh & tc_unimp_s2v5.cuh
//   - LoupMD-fasttiers/src/train/loupt/loupt_ws.cuh (L1880-2200)
// ============================================================================

#include "b2p14_math.cuh"
#include <type_traits>

namespace loup_f {

__constant__ B2PParamsF32 d_b2p_P;
__constant__ float d_b2p_joint[B2P_SCALAR_PARAMS]; // shared by mutually exclusive V40/V41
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
// 1. B2-P14+ / B2-P16 Tensor Core Kernel (1 warp/atom, 4 warps/CTA = 128 thr)
// ============================================================================
struct alignas(16) B2PTcWarp {
    int   q_j[48];
    float q_dx[48], q_dy[48], q_dz[48], q_r2[48]; // 960 B edge compaction queue
    float sXi[16];                                // 64 B receiver packet in SMEM (0 stack!)
    union {
        struct {
            __half sX[16][16]; // 512 B XOR-swizzled neighbor packet matrix
            __half sAe[16][8]; // 256 B weighted geometry matrix e_ij * a_ij
        } mma;
        __half sU[16][8];      // 256 B one-time staging for U_i -> u_frag[2]
        float  sZ[16][9];      // 576 B zero-bank-conflict Z = X U_i tile
        float  sH[16][9];      // 576 B epilogue H_i scatter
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

    // Build U_i[:, m] = T_m^T x_i once (lanes 0..7 each compute 1 column m = lane, 0 stack!)
    if (lane < 8) {
        float xi_r[16], col[16];
        #pragma unroll
        for (int c = 0; c < 16; ++c) xi_r[c] = w.sXi[c];
        apply_Tm_vec<P_DIM>(d_b2p_P, lane, xi_r, col);
        const float sgn = (lane < 2) ? 1.0f : -1.0f;
        #pragma unroll
        for (int c = 0; c < 16; ++c) w.u.sU[c][lane] = __float2half_rn(sgn * col[c]);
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

    auto process_tile = [&](int cnt) {
        const int e = lane & 15;
        float dx = 0.f, dy = 0.f, dz = 0.f;
        float tx = 0.f, ty = 0.f, tz = 0.f;
        float f0 = 0.f, df0 = 0.f, f1 = 0.f, df1 = 0.f;
        float g0 = 0.f, dg0 = 0.f, g1 = 0.f, dg1 = 0.f;
        float wj_shfl = 0.0f;
        bool active_e = (lane < 16) && (e < cnt);

        if (lane >= 16) {
            uint4 b0 = make_uint4(0u, 0u, 0u, 0u), b1 = b0;
            if (e < cnt) {
                const int j = w.q_j[e];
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
        // Pass w_j from lane (16 + e) to lane e in a single warp shuffle!
        const float wj = __shfl_xor_sync(LF_FULL, wj_shfl, 16);
        const float e_ij = (SW_MODE == B2P_SW_ARITH) ? (0.5f * (wi + wj)) : (wi * wj);

        if (lane < 16) {
            if (e < cnt) {
                dx = w.q_dx[e]; dy = w.q_dy[e]; dz = w.q_dz[e];
                const float rho = w.q_r2[e];
                const int j = w.q_j[e];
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
        lf_ldsm_x2_t(ae_f, &w.u.mma.sAe[lane & 15][0]);
        md_mma16816(H_acc, xT_f, ae_f[0], ae_f[1]);

        // MMA 2: Z (16x8) = X (16x16) * U_i (16x8, already in registers!)
        uint32_t x_f[4];
        v3_ldsm_x4(x_f, &w.u.mma.sX[ld_rc_r][ld_rc_c]);
        float Z_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        md_mma16816(Z_acc, x_f, u_frag[0], u_frag[1]);
        LF_WSYNC(); // sX / sAe dead -> reuse union for sZ

        w.u.sZ[gid][c0]     = Z_acc[0];
        w.u.sZ[gid][c0 + 1] = Z_acc[1];
        w.u.sZ[gid + 8][c0]     = Z_acc[2];
        w.u.sZ[gid + 8][c0 + 1] = Z_acc[3];
        LF_WSYNC();

        // Immediate consumption of Z (zero edge materialization)
        if (active_e) {
            const float u0  = w.u.sZ[e][0], u1  = w.u.sZ[e][1];
            const float h0x = w.u.sZ[e][2], h0y = w.u.sZ[e][3], h0z = w.u.sZ[e][4];
            const float h1x = w.u.sZ[e][5], h1y = w.u.sZ[e][6], h1z = w.u.sZ[e][7];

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
    };

    // Stream & compact active edges into 16-neighbor tiles (v2_stream_edges<16> pattern)
    const int e_beg = __ldg(&row2[i]);
    const int tot = __ldg(&row2[i + 1]) - e_beg;
    int nq = 0;
    for (int off = 0; off < tot; off += 32) {
        const int t = off + lane;
        bool act = false;
        int j = 0;
        float dx = 0.f, dy = 0.f, dz = 0.f, r2 = 0.f;
        if (t < tot) {
            const uint32_t eid = __ldg(&col2[e_beg + t]);
            j = (int)(eid >> 5);
            const float4 rj = __ldg(&pos_s[j]);
            const float4 sh = d_b2p_shifts[eid & 31u];
            dx = (rj.x + sh.x) - ri.x;
            dy = (rj.y + sh.y) - ri.y;
            dz = (rj.z + sh.z) - ri.z;
            r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
            act = (r2 > 1e-12f && r2 < rc2_2);
        }
        const uint32_t bm = __ballot_sync(LF_FULL, act);
        if (act) {
            const int d = nq + __popc(bm & ((1u << lane) - 1u));
            w.q_j[d] = j; w.q_dx[d] = dx; w.q_dy[d] = dy; w.q_dz[d] = dz; w.q_r2[d] = r2;
        }
        nq += __popc(bm);
        LF_WSYNC();
        while (nq >= 16) {
            process_tile(16);
            const int rem = nq - 16;
            int tj = 0; float tx = 0.f, ty = 0.f, tz = 0.f, tr = 0.f;
            if (lane < rem) {
                tj = w.q_j[16 + lane]; tx = w.q_dx[16 + lane]; ty = w.q_dy[16 + lane];
                tz = w.q_dz[16 + lane]; tr = w.q_r2[16 + lane];
            }
            LF_WSYNC();
            if (lane < rem) {
                w.q_j[lane] = tj; w.q_dx[lane] = tx; w.q_dy[lane] = ty; w.q_dz[lane] = tz; w.q_r2[lane] = tr;
            }
            LF_WSYNC();
            nq = rem;
        }
    }
    if (nq > 0) process_tile(nq);

    // Epilogue: scatter H_acc -> sH, contract b_i = sum_m T_m H[:, m]
    w.u.sH[gid][c0]     = H_acc[0];
    w.u.sH[gid][c0 + 1] = H_acc[1];
    w.u.sH[gid + 8][c0]     = H_acc[2];
    w.u.sH[gid + 8][c0 + 1] = H_acc[3];
    LF_WSYNC();

    // Reduce fx, fy, fz, wbar (and virial) across lanes 0..15 (lanes 16..31 hold 0)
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

    // Lanes 0..7 compute T_m * H[:, m] in parallel (8 columns -> warp-reduce into b_i!)
    // Actually: lane 0..P_DIM-1 or lane 0..7 -> even simpler, lane m < 8 computes tm[16], writes to sZ[m][c]
    // Wait: we can reuse q_dx/q_dy or compute directly in lane 0 with 212 FMAs, OR parallelize across 8 lanes!
    // Parallel across 8 lanes using sZ[16][9] (Wait: sH is in the same union as sZ!).
    // Load H_loc in lane m < 8, sync, write tm[16] into w.u.sZ[c][m] (which overwrites sH after read!), sync, reduce across m!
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
        float bc = w.u.sZ[lane][0] + w.u.sZ[lane][1] + w.u.sZ[lane][2] + w.u.sZ[lane][3]
                 + w.u.sZ[lane][4] + w.u.sZ[lane][5] + w.u.sZ[lane][6] + w.u.sZ[lane][7];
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
// 2. B2-P14+ / B2-P16 SIMT Kernel (LPA = 8 or 16 lanes/atom, 256 thr/CTA)
//    Direct sparse accumulation of b_i[P_DIM] — zero tile-tail waste, 0 B stack!
// ============================================================================
// Default: Gate 0 packed shifts + cubic LUT. Native MD can instead supply
// unbounded image vectors and an analytic radial evaluator, sharing the
// complete reciprocal contraction, force, adjoints and virial below.
struct PackedB2P {};
template <int P_DIM, int SW_MODE, bool FP16_PKT, int LPA, bool DO_VIRIAL, class Geometry = PackedB2P,
          int Context = 0>
__global__ void __launch_bounds__(256, 2) k_b2p_simt(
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
    double* __restrict__ W_out, Geometry geometry = {}, float2 axial = {})
{
    static_assert(!Context || P_DIM == 14);
    constexpr bool explicit_energy = Context & (B2P_CHEM | B2P_JOINT | B2P_SCALAR);
    constexpr bool native = !std::is_same_v<Geometry, PackedB2P>;
    constexpr int APB = 256 / LPA; // 32 atoms/CTA (LPA=8) or 16 atoms/CTA (LPA=16)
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
        if constexpr (native) spi = geometry.species[i];
        else {
            ri = __ldg(&pos_s[i]);
            spi = (int)__float_as_uint(ri.w);
        }
    }
    const bool live = valid && (spi < S);
    if (valid && !live && ln == 0) {
        E_atom_out[i] = 0.0f;
        F_out[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        wbar_out[i] = 0.0f;
    }

    if (live && ln == 0) {
        float xi[16];
        float wi = 1.0f;
        if constexpr (FP16_PKT) {
            if constexpr (P_DIM == 14) load_pkt14_f32(pkt14, i, xi, wi);
            else load_pkt16_f32(pkt16, sw_in, i, xi, wi);
        } else {
            const float4* xp = reinterpret_cast<const float4*>(X_f32 + (size_t)i * 16);
            float4 x0 = __ldg(xp + 0), x1 = __ldg(xp + 1), x2 = __ldg(xp + 2), x3 = __ldg(xp + 3);
            xi[0]=x0.x; xi[1]=x0.y; xi[2]=x0.z; xi[3]=x0.w;
            xi[4]=x1.x; xi[5]=x1.y; xi[6]=x1.z; xi[7]=x1.w;
            xi[8]=x2.x; xi[9]=x2.y; xi[10]=x2.z; xi[11]=x2.w;
            xi[12]=x3.x; xi[13]=x3.y; xi[14]=(P_DIM==16)?x3.z:0.0f; xi[15]=(P_DIM==16)?x3.w:0.0f;
            wi = __ldg(&sw_in[i]);
        }
        #pragma unroll
        for (int c = 0; c < 16; ++c) sXi[la][c] = xi[c];
        sWi[la] = wi;
    }
    __syncwarp();

    if (!live) return;

    const float wi = sWi[la];
    const float rc2_2 = R2 * R2;
    const float inv_R2 = 1.0f / R2;

    // Keep receiver x_i in SMEM (sXi[la]) to save 14-16 regs/thread -> 0 B stack!
    const float* xi = sXi[la];

    // Precompute M(Q_i) components once per lane (only 6 floats)
    const float qi0 = xi[IQ+0], qi1 = xi[IQ+1], qi2 = xi[IQ+2], qi3 = xi[IQ+3], qi4 = xi[IQ+4];
    const float mi00 =  INV_SQRT2_F * qi0 - INV_SQRT6_F * qi1;
    const float mi11 = -INV_SQRT2_F * qi0 - INV_SQRT6_F * qi1;
    const float mi22 =  TWO_ISQRT6_F * qi1;
    const float mi01 =  INV_SQRT2_F * qi2;
    const float mi02 =  INV_SQRT2_F * qi3;
    const float mi12 =  INV_SQRT2_F * qi4;

    float bi[P_DIM];
    #pragma unroll
    for (int c = 0; c < P_DIM; ++c) bi[c] = 0.0f;
    float pair_energy = 0.f;
    float fx = 0.f, fy = 0.f, fz = 0.f, wbar = 0.f;
    float w0 = 0.f, w1 = 0.f, w2 = 0.f, w3 = 0.f, w4 = 0.f, w5 = 0.f;

    const int e_beg = __ldg(&row2[i]);
    const int e_end = __ldg(&row2[i + 1]);

    #pragma unroll 1
    for (int e = e_beg + ln; e < e_end; e += LPA) {
        const uint32_t eid = __ldg(&col2[e]);
        const int j = native ? int(eid) : int(eid >> 5);
        float dx, dy, dz;
        int spj;
        if constexpr (native) {
            const float4 v = geometry.vec[e];
            dx = v.x; dy = v.y; dz = v.z;
            spj = geometry.species[j];
        } else {
            const float4 rj = __ldg(&pos_s[j]);
            const float4 sh = d_b2p_shifts[eid & 31u];
            dx = (rj.x + sh.x) - ri.x;
            dy = (rj.y + sh.y) - ri.y;
            dz = (rj.z + sh.z) - ri.z;
            spj = (int)__float_as_uint(rj.w);
        }
        const float rho = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
        if (rho <= 1e-12f || rho >= rc2_2) continue;

        float f0, df0, f1, df1, g0, dg0, g1, dg1;
        if constexpr (native) {
            float f[4], df[4];
            geometry.template radial<4>(spi, spj, rho, f, df);
            f0=f[0]; f1=f[1]; g0=f[2]; g1=f[3];
            df0=df[0]; df1=df[1]; dg0=df[2]; dg1=df[3];
        } else {
            const float xf = rho * inv_du;
            const int lk = min(max((int)xf, 0), LUT_NI - 1);
            const float fxi = xf - (float)lk;
            const size_t lidx = ((size_t)sym_pair(spi, spj, S) * LUT_NI + lk) * 2;
            md_eval_h2_lut(__ldg(&lut_h16[lidx + 0]), fxi, f0, df0, f1, df1);
            md_eval_h2_lut(__ldg(&lut_h16[lidx + 1]), fxi, g0, dg0, g1, dg1);
            df0 *= inv_du; df1 *= inv_du; dg0 *= inv_du; dg1 *= inv_du;
        }

        float xj[16], wj = 1.0f;
        if constexpr (FP16_PKT) {
            if constexpr (P_DIM == 14) load_pkt14_f32(pkt14, j, xj, wj);
            else load_pkt16_f32(pkt16, sw_in, j, xj, wj);
        } else {
            const float4* xp = reinterpret_cast<const float4*>(X_f32 + (size_t)j * 16);
            float4 x0 = __ldg(xp + 0), x1 = __ldg(xp + 1), x2 = __ldg(xp + 2), x3 = __ldg(xp + 3);
            xj[0]=x0.x; xj[1]=x0.y; xj[2]=x0.z; xj[3]=x0.w;
            xj[4]=x1.x; xj[5]=x1.y; xj[6]=x1.z; xj[7]=x1.w;
            xj[8]=x2.x; xj[9]=x2.y; xj[10]=x2.z; xj[11]=x2.w;
            xj[12]=x3.x; xj[13]=x3.y; xj[14]=(P_DIM==16)?x3.z:0.0f; xj[15]=(P_DIM==16)?x3.w:0.0f;
            wj = __ldg(&sw_in[j]);
        }

        const float e_ij = (SW_MODE == B2P_SW_ARITH) ? (0.5f * (wi + wj)) : (wi * wj);
        const float tx = dx * inv_R2, ty = dy * inv_R2, tz = dz * inv_R2;

        // Precompute M(Q_j)
        const float qj0 = xj[IQ+0], qj1 = xj[IQ+1], qj2 = xj[IQ+2], qj3 = xj[IQ+3], qj4 = xj[IQ+4];
        const float mj00 =  INV_SQRT2_F * qj0 - INV_SQRT6_F * qj1;
        const float mj11 = -INV_SQRT2_F * qj0 - INV_SQRT6_F * qj1;
        const float mj22 =  TWO_ISQRT6_F * qj1;
        const float mj01 =  INV_SQRT2_F * qj2;
        const float mj02 =  INV_SQRT2_F * qj3;
        const float mj12 =  INV_SQRT2_F * qj4;

        const float t[3] = {tx, ty, tz};
        float direct[3] = {};
        // 1. Even contractions u0, u1 and b_i even updates
        const float v00 = xi[IV+0]*xj[IV+0] + xi[IV+1]*xj[IV+1] + xi[IV+2]*xj[IV+2];
        const float v01 = xi[IV+0]*xj[IV+3] + xi[IV+1]*xj[IV+4] + xi[IV+2]*xj[IV+5];
        const float v10 = xi[IV+3]*xj[IV+0] + xi[IV+4]*xj[IV+1] + xi[IV+5]*xj[IV+2];
        const float v11 = xi[IV+3]*xj[IV+3] + xi[IV+4]*xj[IV+4] + xi[IV+5]*xj[IV+5];
        const float qdot = qi0*qj0 + qi1*qj1 + qi2*qj2 + qi3*qj3 + qi4*qj4;

        float u[2];
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const float fk = (k == 0) ? f0 : f1;
            const float gate = (Context & B2P_CHEM) ? chemical_gate(xi[k],xj[k]) : 1.f;
            const float efk = e_ij * fk * gate;
            float sk = 0.0f;
            #pragma unroll
            for (int a = 0; a < NS; ++a) {
                float row_j = 0.0f;
                #pragma unroll
                for (int b = 0; b < NS; ++b) row_j = fmaf(d_b2p_P.S[k][a][b], xj[b], row_j);
                sk = fmaf(xi[a], row_j, sk);
                bi[a] = fmaf(efk, row_j, bi[a]);
            }
            const float vk00 = d_b2p_P.V[k][0][0], vk01 = d_b2p_P.V[k][0][1], vk11 = d_b2p_P.V[k][1][1];
            sk += vk00 * v00 + vk01 * (v01 + v10) + vk11 * v11 + d_b2p_P.Q[k] * qdot;
            if constexpr (Context & B2P_AXIAL) {
                const int v = IV+3*k;
                const AxialTerm<float> bond(xi+v,xj+v,t);
                const float a = k == 0 ? axial.x : axial.y;
                sk += a*bond.value();
                #pragma unroll
                for (int d=0; d<3; ++d) {
                    bi[v+d] += efk*a*(bond.pj*t[d] - bond.trace*xj[v+d]);
                    direct[d] += fk*gate*a*bond.dt(xi[v+d],xj[v+d],t[d]);
                }
            }
            if constexpr (Context == B2P_SCALAR)
                scalar_joint<false,float,float>(k,xi,xj,d_b2p_joint+6*k,sk,efk,bi,nullptr,nullptr);
            if constexpr (Context & B2P_CHEM) bi[k] += 0.5f*e_ij*fk*sk;
            u[k] = gate*sk;

            #pragma unroll
            for (int d = 0; d < 3; ++d) {
                bi[IV + d]     = fmaf(efk, fmaf(vk00, xj[IV+d], vk01 * xj[IV+3+d]), bi[IV + d]);
                bi[IV + 3 + d] = fmaf(efk, fmaf(vk01, xj[IV+d], vk11 * xj[IV+3+d]), bi[IV + 3 + d]);
            }
            const float efq = efk * d_b2p_P.Q[k];
            bi[IQ+0] = fmaf(efq, qj0, bi[IQ+0]); bi[IQ+1] = fmaf(efq, qj1, bi[IQ+1]);
            bi[IQ+2] = fmaf(efq, qj2, bi[IQ+2]); bi[IQ+3] = fmaf(efq, qj3, bi[IQ+3]);
            bi[IQ+4] = fmaf(efq, qj4, bi[IQ+4]);
        }

        // 2. Odd contractions h0[3], h1[3] and b_i odd updates
        // M(Q_j) * v_{ib} and M(Q_i) * v_{jb}
        float mj_vi0[3] = {mj00*xi[IV+0]+mj01*xi[IV+1]+mj02*xi[IV+2],
                           mj01*xi[IV+0]+mj11*xi[IV+1]+mj12*xi[IV+2],
                           mj02*xi[IV+0]+mj12*xi[IV+1]+mj22*xi[IV+2]};
        float mj_vi1[3] = {mj00*xi[IV+3]+mj01*xi[IV+4]+mj02*xi[IV+5],
                           mj01*xi[IV+3]+mj11*xi[IV+4]+mj12*xi[IV+5],
                           mj02*xi[IV+3]+mj12*xi[IV+4]+mj22*xi[IV+5]};
        float mi_vj0[3] = {mi00*xj[IV+0]+mi01*xj[IV+1]+mi02*xj[IV+2],
                           mi01*xj[IV+0]+mi11*xj[IV+1]+mi12*xj[IV+2],
                           mi02*xj[IV+0]+mi12*xj[IV+1]+mi22*xj[IV+2]};
        float mi_vj1[3] = {mi00*xj[IV+3]+mi01*xj[IV+4]+mi02*xj[IV+5],
                           mi01*xj[IV+3]+mi11*xj[IV+4]+mi12*xj[IV+5],
                           mi02*xj[IV+3]+mi12*xj[IV+4]+mi22*xj[IV+5]};
        float mj_t[3] = {mj00*tx + mj01*ty + mj02*tz,
                         mj01*tx + mj11*ty + mj12*tz,
                         mj02*tx + mj12*ty + mj22*tz};
        const float vj0_t = xj[IV+0]*tx + xj[IV+1]*ty + xj[IV+2]*tz;
        const float vj1_t = xj[IV+3]*tx + xj[IV+4]*ty + xj[IV+5]*tz;

        float h[2][3];
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const float gk = (k == 0) ? g0 : g1;
            const float egk = e_ij * gk;
            float ci0 = 0.f, ci1 = 0.f, cj0 = 0.f, cj1 = 0.f;
            #pragma unroll
            for (int a = 0; a < NS; ++a) {
                const float c0a = d_b2p_P.C[k][a][0], c1a = d_b2p_P.C[k][a][1];
                ci0 = fmaf(c0a, xi[a], ci0); ci1 = fmaf(c1a, xi[a], ci1);
                cj0 = fmaf(c0a, xj[a], cj0); cj1 = fmaf(c1a, xj[a], cj1);
                bi[a] = fmaf(egk, fmaf(c0a, vj0_t, c1a * vj1_t), bi[a]);
            }
            const float dk0 = d_b2p_P.D[k][0], dk1 = d_b2p_P.D[k][1];
            #pragma unroll
            for (int al = 0; al < 3; ++al) {
                h[k][al] = ci0 * xj[IV+al] + ci1 * xj[IV+3+al]
                         - cj0 * xi[IV+al] - cj1 * xi[IV+3+al]
                         + dk0 * (mj_vi0[al] - mi_vj0[al])
                         + dk1 * (mj_vi1[al] - mi_vj1[al]);
            }
            // Vector b_i update: egk * (-cj_b * t + dk_b * M(Q_j) t)
            bi[IV+0] = fmaf(egk, fmaf(dk0, mj_t[0], -cj0 * tx), bi[IV+0]);
            bi[IV+1] = fmaf(egk, fmaf(dk0, mj_t[1], -cj0 * ty), bi[IV+1]);
            bi[IV+2] = fmaf(egk, fmaf(dk0, mj_t[2], -cj0 * tz), bi[IV+2]);
            bi[IV+3] = fmaf(egk, fmaf(dk1, mj_t[0], -cj1 * tx), bi[IV+3]);
            bi[IV+4] = fmaf(egk, fmaf(dk1, mj_t[1], -cj1 * ty), bi[IV+4]);
            bi[IV+5] = fmaf(egk, fmaf(dk1, mj_t[2], -cj1 * tz), bi[IV+5]);

            // Quadrupole b_i update: -egk * sum_b dk_b * d/dQ_i (v_{jb}^T M(Q_i) t)
            const float vx = dk0 * xj[IV+0] + dk1 * xj[IV+3];
            const float vy = dk0 * xj[IV+1] + dk1 * xj[IV+4];
            const float vz = dk0 * xj[IV+2] + dk1 * xj[IV+5];
            bi[IQ+0] = fmaf(-egk * INV_SQRT2_F,  vx*tx - vy*ty, bi[IQ+0]);
            bi[IQ+1] = fmaf(-egk, (-INV_SQRT6_F) * (vx*tx + vy*ty) + TWO_ISQRT6_F * (vz*tz), bi[IQ+1]);
            bi[IQ+2] = fmaf(-egk * INV_SQRT2_F,  vx*ty + vy*tx, bi[IQ+2]);
            bi[IQ+3] = fmaf(-egk * INV_SQRT2_F,  vx*tz + vz*tx, bi[IQ+3]);
            bi[IQ+4] = fmaf(-egk * INV_SQRT2_F,  vy*tz + vz*ty, bi[IQ+4]);
        }
        if constexpr (Context == B2P_JOINT)
            bond_joint<false,float,float>(xi,xj,t,d_b2p_joint,u,f0,f1,e_ij,bi,nullptr,direct,nullptr);

        const float h0_t = h[0][0]*tx + h[0][1]*ty + h[0][2]*tz;
        const float h1_t = h[1][0]*tx + h[1][1]*ty + h[1][2]*tz;
        const float pair_u = u[0]*f0 + u[1]*f1 + g0*h0_t + g1*h1_t;
        wbar = fmaf((SW_MODE == B2P_SW_ARITH) ? 0.5f : wj, pair_u, wbar);
        // A nonlinear gate invalidates recovery of energy via xi·bi.
        if constexpr (explicit_energy) pair_energy += e_ij*pair_u;

        const float c_rad = 2.0f * (u[0]*df0 + u[1]*df1 + h0_t*dg0 + h1_t*dg1);
        const float gx = e_ij * (c_rad * dx + inv_R2 * (g0 * h[0][0] + g1 * h[1][0] + direct[0]));
        const float gy = e_ij * (c_rad * dy + inv_R2 * (g0 * h[0][1] + g1 * h[1][1] + direct[1]));
        const float gz = e_ij * (c_rad * dz + inv_R2 * (g0 * h[0][2] + g1 * h[1][2] + direct[2]));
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
        if constexpr (explicit_energy) pair_energy += __shfl_down_sync(LF_FULL, pair_energy, off, LPA);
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
            b_out[(size_t)i * (native ? 16 : P_DIM) + c] = bi[c];
            if constexpr (!explicit_energy) ei = fmaf(xi[c], bi[c], ei);
        }
        E_atom_out[i] = 0.5f * (explicit_energy ? pair_energy : ei);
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
