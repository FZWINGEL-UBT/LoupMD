// Loup-T V5 Tensor-Core L=2 (Sp=0, C0=4) Kernels + Fused A3 Backward+dG
// Included inside namespace loupt::ws from loupt_ws.cuh.
#pragma once

WS_DEV void ws_gram_fwd_8(int g, int t, const float (&pq)[4], float (&glo)[9], float (&ghi)[9]) {
    const float v0 = __shfl_sync(0xffffffffu, pq[0], g * 4 + 0), v1 = __shfl_sync(0xffffffffu, pq[1], g * 4 + 0);
    const float v2 = __shfl_sync(0xffffffffu, pq[0], g * 4 + 1), v3 = __shfl_sync(0xffffffffu, pq[1], g * 4 + 1);
    const float v4 = __shfl_sync(0xffffffffu, pq[0], g * 4 + 2), v5 = __shfl_sync(0xffffffffu, pq[1], g * 4 + 2);
    const float v6 = __shfl_sync(0xffffffffu, pq[0], g * 4 + 3), v7 = __shfl_sync(0xffffffffu, pq[1], g * 4 + 3);
    const float u0 = __shfl_sync(0xffffffffu, pq[2], g * 4 + 0), u1 = __shfl_sync(0xffffffffu, pq[3], g * 4 + 0);
    const float u2 = __shfl_sync(0xffffffffu, pq[2], g * 4 + 1), u3 = __shfl_sync(0xffffffffu, pq[3], g * 4 + 1);
    const float u4 = __shfl_sync(0xffffffffu, pq[2], g * 4 + 2), u5 = __shfl_sync(0xffffffffu, pq[3], g * 4 + 2);
    const float u6 = __shfl_sync(0xffffffffu, pq[2], g * 4 + 3), u7 = __shfl_sync(0xffffffffu, pq[3], g * 4 + 3);
    auto acc = [&](int k, float a, float b, float ua, float ub) {
        glo[k] = fmaf(a, b, glo[k]);
        ghi[k] = fmaf(ua, ub, ghi[k]);
    };
    if (t == 0) {
        acc(0, v0, v0, u0, u0); acc(1, v0, v1, u0, u1); acc(2, v0, v2, u0, u2);
        acc(3, v0, v3, u0, u3); acc(4, v0, v4, u0, u4); acc(5, v0, v5, u0, u5);
        acc(6, v0, v6, u0, u6); acc(7, v0, v7, u0, u7); acc(8, v1, v1, u1, u1);
    } else if (t == 1) {
        acc(0, v1, v2, u1, u2); acc(1, v1, v3, u1, u3); acc(2, v1, v4, u1, u4);
        acc(3, v1, v5, u1, u5); acc(4, v1, v6, u1, u6); acc(5, v1, v7, u1, u7);
        acc(6, v2, v2, u2, u2); acc(7, v2, v3, u2, u3); acc(8, v2, v4, u2, u4);
    } else if (t == 2) {
        acc(0, v2, v5, u2, u5); acc(1, v2, v6, u2, u6); acc(2, v2, v7, u2, u7);
        acc(3, v3, v3, u3, u3); acc(4, v3, v4, u3, u4); acc(5, v3, v5, u3, u5);
        acc(6, v3, v6, u3, u6); acc(7, v3, v7, u3, u7); acc(8, v4, v4, u4, u4);
    } else {
        acc(0, v4, v5, u4, u5); acc(1, v4, v6, u4, u6); acc(2, v4, v7, u4, u7);
        acc(3, v5, v5, u5, u5); acc(4, v5, v6, u5, u6); acc(5, v5, v7, u5, u7);
        acc(6, v6, v6, u6, u6); acc(7, v6, v7, u6, u7); acc(8, v7, v7, u7, u7);
    }
}

template <int CHUNK4>
WS_DEV void ws_gram_scatter4(int t, float x0, float x1, float x2, float x3, float (&ra)[8], float (&rb)[8]) {
    if constexpr (CHUNK4 == 0) {
        if (t == 0)      { ra[0] = 2.0f * x0; ra[1] = x1; ra[2] = x2; ra[3] = x3; rb[0] = x1; }
        else if (t == 1) { ra[0] = x2; rb[0] = x3; }
    } else if constexpr (CHUNK4 == 1) {
        if (t == 0)      { ra[4] = x0; ra[5] = x1; ra[6] = x2; ra[7] = x3; }
        else if (t == 2) { ra[0] = x0; rb[0] = x1; }
        else if (t == 3) { ra[0] = x2; rb[0] = x3; }
    } else if constexpr (CHUNK4 == 2) {
        if (t == 0)      { rb[1] = 2.0f * x0; rb[2] = x1; rb[3] = x2; rb[4] = x3; }
        else if (t == 1) { ra[1] = x1; rb[1] = x2; }
        else if (t == 2) { ra[1] = x3; }
    } else if constexpr (CHUNK4 == 3) {
        if (t == 0)      { rb[5] = x0; rb[6] = x1; rb[7] = x2; }
        else if (t == 1) { ra[2] = 2.0f * x3; }
        else if (t == 2) { rb[1] = x0; }
        else             { ra[1] = x1; rb[1] = x2; }
    } else if constexpr (CHUNK4 == 4) {
        if (t == 1)      { ra[3] = x0; ra[4] = x1; ra[5] = x2; ra[6] = x3; rb[2] = x0; }
        else if (t == 2) { ra[2] = x1; rb[2] = x2; }
        else if (t == 3) { ra[2] = x3; }
    } else if constexpr (CHUNK4 == 5) {
        if (t == 1)      { ra[7] = x0; rb[3] = 2.0f * x1; rb[4] = x2; rb[5] = x3; }
        else if (t == 2) { ra[3] = x2; rb[3] = x3; }
        else if (t == 3) { rb[2] = x0; }
    } else if constexpr (CHUNK4 == 6) {
        if (t == 1)      { rb[6] = x0; rb[7] = x1; }
        else if (t == 2) { ra[4] = 2.0f * x2; ra[5] = x3; rb[4] = x3; }
        else if (t == 3) { ra[3] = x0; rb[3] = x1; }
    } else if constexpr (CHUNK4 == 7) {
        if (t == 2)      { ra[6] = x0; ra[7] = x1; rb[5] = 2.0f * x2; rb[6] = x3; }
        else if (t == 3) { ra[4] = x0; rb[4] = x1; ra[5] = x3; }
    } else {
        if (t == 2)      { rb[7] = x0; }
        else if (t == 3) { rb[5] = x0; ra[6] = 2.0f * x1; ra[7] = x2; rb[6] = x2; rb[7] = 2.0f * x3; }
    }
}

template <int CHUNK4, int HALF>
WS_DEV void ws_gram_feed_nt(int g, int t, const float (&dv)[4],
                            float (&ra_l)[8], float (&rb_l)[8],
                            float (&ra_h)[8], float (&rb_h)[8]) {
    constexpr int B = HALF * 2;
    const float xl0 = __shfl_sync(0xffffffffu, dv[0], g * 4 + B + 0);
    const float xl1 = __shfl_sync(0xffffffffu, dv[1], g * 4 + B + 0);
    const float xl2 = __shfl_sync(0xffffffffu, dv[0], g * 4 + B + 1);
    const float xl3 = __shfl_sync(0xffffffffu, dv[1], g * 4 + B + 1);
    ws_gram_scatter4<CHUNK4>(t, xl0, xl1, xl2, xl3, ra_l, rb_l);
    const float xh0 = __shfl_sync(0xffffffffu, dv[2], g * 4 + B + 0);
    const float xh1 = __shfl_sync(0xffffffffu, dv[3], g * 4 + B + 0);
    const float xh2 = __shfl_sync(0xffffffffu, dv[2], g * 4 + B + 1);
    const float xh3 = __shfl_sync(0xffffffffu, dv[3], g * 4 + B + 1);
    ws_gram_scatter4<CHUNK4>(t, xh0, xh1, xh2, xh3, ra_h, rb_h);
}

WS_DEV void ws_gram_bwd_8_reg(int g, const float (&vin)[4],
                              const float (&ra_l)[8], const float (&rb_l)[8],
                              const float (&ra_h)[8], const float (&rb_h)[8],
                              float (&dV)[4]) {
    const float v0 = __shfl_sync(0xffffffffu, vin[0], g * 4 + 0), v1 = __shfl_sync(0xffffffffu, vin[1], g * 4 + 0);
    const float v2 = __shfl_sync(0xffffffffu, vin[0], g * 4 + 1), v3 = __shfl_sync(0xffffffffu, vin[1], g * 4 + 1);
    const float v4 = __shfl_sync(0xffffffffu, vin[0], g * 4 + 2), v5 = __shfl_sync(0xffffffffu, vin[1], g * 4 + 2);
    const float v6 = __shfl_sync(0xffffffffu, vin[0], g * 4 + 3), v7 = __shfl_sync(0xffffffffu, vin[1], g * 4 + 3);
    const float u0 = __shfl_sync(0xffffffffu, vin[2], g * 4 + 0), u1 = __shfl_sync(0xffffffffu, vin[3], g * 4 + 0);
    const float u2 = __shfl_sync(0xffffffffu, vin[2], g * 4 + 1), u3 = __shfl_sync(0xffffffffu, vin[3], g * 4 + 1);
    const float u4 = __shfl_sync(0xffffffffu, vin[2], g * 4 + 2), u5 = __shfl_sync(0xffffffffu, vin[3], g * 4 + 2);
    const float u6 = __shfl_sync(0xffffffffu, vin[2], g * 4 + 3), u7 = __shfl_sync(0xffffffffu, vin[3], g * 4 + 3);
    dV[0] = fmaf(ra_l[0], v0, fmaf(ra_l[1], v1, fmaf(ra_l[2], v2, fmaf(ra_l[3], v3,
            fmaf(ra_l[4], v4, fmaf(ra_l[5], v5, fmaf(ra_l[6], v6, ra_l[7] * v7)))))));
    dV[1] = fmaf(rb_l[0], v0, fmaf(rb_l[1], v1, fmaf(rb_l[2], v2, fmaf(rb_l[3], v3,
            fmaf(rb_l[4], v4, fmaf(rb_l[5], v5, fmaf(rb_l[6], v6, rb_l[7] * v7)))))));
    dV[2] = fmaf(ra_h[0], u0, fmaf(ra_h[1], u1, fmaf(ra_h[2], u2, fmaf(ra_h[3], u3,
            fmaf(ra_h[4], u4, fmaf(ra_h[5], u5, fmaf(ra_h[6], u6, ra_h[7] * u7)))))));
    dV[3] = fmaf(rb_h[0], u0, fmaf(rb_h[1], u1, fmaf(rb_h[2], u2, fmaf(rb_h[3], u3,
            fmaf(rb_h[4], u4, fmaf(rb_h[5], u5, fmaf(rb_h[6], u6, rb_h[7] * u7)))))));
}

WS_DEV void ws_gram_bwd_8(int g, int t, const float (&vin)[4], const float* __restrict__ sDf, int off, float (&dV)[4]) {
    const float v0 = __shfl_sync(0xffffffffu, vin[0], g * 4 + 0), v1 = __shfl_sync(0xffffffffu, vin[1], g * 4 + 0);
    const float v2 = __shfl_sync(0xffffffffu, vin[0], g * 4 + 1), v3 = __shfl_sync(0xffffffffu, vin[1], g * 4 + 1);
    const float v4 = __shfl_sync(0xffffffffu, vin[0], g * 4 + 2), v5 = __shfl_sync(0xffffffffu, vin[1], g * 4 + 2);
    const float v6 = __shfl_sync(0xffffffffu, vin[0], g * 4 + 3), v7 = __shfl_sync(0xffffffffu, vin[1], g * 4 + 3);
    const float u0 = __shfl_sync(0xffffffffu, vin[2], g * 4 + 0), u1 = __shfl_sync(0xffffffffu, vin[3], g * 4 + 0);
    const float u2 = __shfl_sync(0xffffffffu, vin[2], g * 4 + 1), u3 = __shfl_sync(0xffffffffu, vin[3], g * 4 + 1);
    const float u4 = __shfl_sync(0xffffffffu, vin[2], g * 4 + 2), u5 = __shfl_sync(0xffffffffu, vin[3], g * 4 + 2);
    const float u6 = __shfl_sync(0xffffffffu, vin[2], g * 4 + 3), u7 = __shfl_sync(0xffffffffu, vin[3], g * 4 + 3);
    auto row = [&](int i0, int i1, int i2, int i3, int i4, int i5, int i6, int i7,
                   float f0, float f1, float f2, float f3, float f4, float f5, float f6, float f7, float& dl, float& dh) {
        dl = fmaf(f0 * sDf[(off + i0) * 16 + g],     v0, fmaf(f1 * sDf[(off + i1) * 16 + g],     v1,
             fmaf(f2 * sDf[(off + i2) * 16 + g],     v2, fmaf(f3 * sDf[(off + i3) * 16 + g],     v3,
             fmaf(f4 * sDf[(off + i4) * 16 + g],     v4, fmaf(f5 * sDf[(off + i5) * 16 + g],     v5,
             fmaf(f6 * sDf[(off + i6) * 16 + g],     v6, (f7 * sDf[(off + i7) * 16 + g])     * v7)))))));
        dh = fmaf(f0 * sDf[(off + i0) * 16 + g + 8], u0, fmaf(f1 * sDf[(off + i1) * 16 + g + 8], u1,
             fmaf(f2 * sDf[(off + i2) * 16 + g + 8], u2, fmaf(f3 * sDf[(off + i3) * 16 + g + 8], u3,
             fmaf(f4 * sDf[(off + i4) * 16 + g + 8], u4, fmaf(f5 * sDf[(off + i5) * 16 + g + 8], u5,
             fmaf(f6 * sDf[(off + i6) * 16 + g + 8], u6, (f7 * sDf[(off + i7) * 16 + g + 8]) * u7)))))));
    };
    if (t == 0) {
        row(0,  1,  2,  3,  4,  5,  6,  7, 2,1,1,1,1,1,1,1, dV[0], dV[2]);
        row(1,  8,  9, 10, 11, 12, 13, 14, 1,2,1,1,1,1,1,1, dV[1], dV[3]);
    } else if (t == 1) {
        row(2,  9, 15, 16, 17, 18, 19, 20, 1,1,2,1,1,1,1,1, dV[0], dV[2]);
        row(3, 10, 16, 21, 22, 23, 24, 25, 1,1,1,2,1,1,1,1, dV[1], dV[3]);
    } else if (t == 2) {
        row(4, 11, 17, 22, 26, 27, 28, 29, 1,1,1,1,2,1,1,1, dV[0], dV[2]);
        row(5, 12, 18, 23, 27, 30, 31, 32, 1,1,1,1,1,2,1,1, dV[1], dV[3]);
    } else {
        row(6, 13, 19, 24, 28, 31, 33, 34, 1,1,1,1,1,1,2,1, dV[0], dV[2]);
        row(7, 14, 20, 25, 29, 32, 34, 35, 1,1,1,1,1,1,1,2, dV[1], dV[3]);
    }
}

// =========================================================================
// V5 TENSOR-CORE (mma.sync.m16n8k16) L=2, Sp=0, C0=4 FORWARD (+ FUSED 1L BACKWARD!)
// - Phase 1: 1 thread/atom, 32-atom warp-striped float4 vec_ws (1x edge geometry!)
//            accumulating exact FP32 G into 0-bank-conflict sG[2][2 * 2320] (36.25 KB).
// - Phase 2: 1 warp per 16 atoms, pure mma.sync.m16n8k16 for C1_0/C1F_1/C1F_2/W1
//            (and W1^T/C1^T for 1L!), zero smem weights, dead-sG PQ reuse, 0 spills!
// =========================================================================
template <int C, int K2, int K3, int H, int SP, int C0, bool HAS_DIR, int B2P_CM, int B2P_CV, int DG_MODE, bool R2 = false, bool TWO_L = false, int NB = 4, int ANG_REPLAY = 0, bool L1_GRAM = false>
__global__ void __launch_bounds__(64) k_ws_l1_fwd_tc_l2(
    int Np, const int* __restrict__ blk_z, const int* __restrict__ orig_of,
    const int* __restrict__ w_off, const float4* __restrict__ vec_ws,
    const float* __restrict__ s0_in, const float4* __restrict__ sp0_in,
    const float* __restrict__ sw_in, const float* __restrict__ bez_in, const float* __restrict__ e0z,
    WsWeights W,
    float* __restrict__ Eml, float* __restrict__ Eg_zero, float* __restrict__ Eg_out,
    uint4* __restrict__ Hh16, uint4* __restrict__ send_q, uint32_t* __restrict__ send_vz, uint4* __restrict__ Vr16,
    uint2* __restrict__ Sd_tc, uint2* __restrict__ PQ1_tc, uint2* __restrict__ PQ2_tc,
    float* __restrict__ xm_out, float4* __restrict__ vs_out, uint4* __restrict__ b2p16_out,
    float4* __restrict__ dG_sp_f32, uint4* __restrict__ dG_sp_16,
    float4* __restrict__ dG_c0_f32, uint4* __restrict__ dG_c0_16) {
    constexpr int PREC = (DG_MODE == 0) ? 3 : ((DG_MODE == 2) ? 2 : 1);
    constexpr bool NEED_SAVE = TWO_L || (B2P_CM > 0);
    constexpr bool VAR_CM = (!TWO_L && B2P_CM > 0 && B2P_CV == 0);
    constexpr int WX_M = TWO_L ? 4 : ((B2P_CM > 0) ? B2P_CM : 1);
    constexpr bool DG_F32 = (DG_MODE == 0);
    constexpr bool STAGE_DG = (SP > 0 && !NEED_SAVE && !DG_F32);
    constexpr int NP1 = (L1_GRAM ? K2 : 2 * K2) + 2 * K3;
    constexpr int DIN = C + (L1_GRAM ? (K2 * (K2 + 1)) : (2 * K2)) + 2 * K3;
    constexpr int CT = C / 8, NPT = NP1 / 8, DT = DIN / 8, DK = (DIN + 15) / 16, HT = H / 8, HK = H / 16;
    constexpr int FC_K = (SP == 0) ? 16 : ((SP + C0) * NB);
    constexpr int SP_SLOTS = SP * (NB / 4);
    constexpr int FC_SLOTS = (SP + C0) * (NB / 4);
#ifdef LOUPT_WS_DISABLE_HALF_TILE
    constexpr bool HALF_TILE = false;
#else
    constexpr bool HALF_TILE = (SP > 0 && (FC_K > 12 || (L1_GRAM && FC_K > 8)) && NEED_SAVE);
#endif
    constexpr bool USE_L1F_RTAB = (HALF_TILE && !R2 && DG_MODE > 0);
    constexpr bool HAS_HI = (SP == 0) || (FC_K > 8);  // false iff SP==2 && C0==0 && NB==4 (cols 8..15 dead!)
    constexpr bool PACK8  = (NEED_SAVE && SP > 0 && FC_K <= 8);
    constexpr bool PACK12 = (!PACK8 && NEED_SAVE && SP > 0 && FC_K <= 12);
    constexpr int LM_STR = PACK8 ? 128 : (PACK12 ? 192 : 256);
    constexpr int PQ_STR = NEED_SAVE ? 128 : 256;
    constexpr int GRAM_OFF = 9 * LM_STR;
    constexpr int TILE_STR = L1_GRAM ? (GRAM_OFF + 1152) : (9 * LM_STR + 16);
    alignas(16) __shared__ float sG[2][(HALF_TILE ? 1 : 2) * TILE_STR];
    __shared__ uint2 sDg[STAGE_DG ? 2 : 1][STAGE_DG ? FC_SLOTS : 1][STAGE_DG ? 16 : 1][STAGE_DG ? 9 : 1];
    __shared__ float sAl[H], sU1[H];
    __shared__ float sWx[NEED_SAVE ? (WX_M * H) : 1];
    __shared__ float sBx[NEED_SAVE ? WX_M : 1];
    __shared__ float sE0z;
    __shared__ float4 sSh[kWsE4 ? 32 : 1];

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    if constexpr (kWsE4) { if (tid < 32) sSh[tid] = W.sh[tid]; }
    if (Eg_zero && blockIdx.x == 0 && tid == 0) *Eg_zero = 0.0f;
    const int zt = blk_z[blockIdx.x >> 1];
    const int cm_n = VAR_CM ? W.Cm : WX_M;
    if (tid < H) { sAl[tid] = W.alpha[zt * H + tid]; sU1[tid] = W.u1[zt * H + tid]; }
    if constexpr (NEED_SAVE) {
        for (int k = tid; k < cm_n * H; k += 64) sWx[k] = W.Wx[k];
        if (tid < cm_n) sBx[tid] = W.bx[zt * cm_n + tid];
    }
    if (tid == 0) sE0z = e0z ? e0z[zt] : 0.0f;
    __syncthreads();

    // ---- Phase 1: 1-thread-per-atom edge accumulation (or per-tile 2-thr/atom when HALF_TILE) ----
    if constexpr (!HALF_TILE) {
    const int i_edge = blockIdx.x * 64 + tid;
    const int tl_e = lane >> 4, a_e = lane & 15;
    float* g_my = sG[wid] + tl_e * TILE_STR;
    if constexpr (SP == 0) {
        for (int lm = 0; lm < 9; ++lm) {
#pragma unroll
            for (int k = 0; k < 16; ++k) g_my[lm * LM_STR + k * 16 + a_e] = 0.0f;
        }
        if (i_edge < Np && orig_of[i_edge] >= 0) {
            constexpr float S3 = 1.7320508075688772f, S5 = 2.23606797749979f, S15 = 3.872983346207417f;
            const int w = i_edge >> 5;
            const float4 pi = kWsE4 ? __ldg(W.pos_s + i_edge) : make_float4(0,0,0,0);
            const int e0 = w_off[2 * w], e1 = w_off[2 * w + 1];
#pragma unroll 1
            for (int r = e0; r < e1; ++r) {
                int j; float vx, vy, vz;
                if (!ws_load_edge<kWsE4>(vec_ws, W.eid1, (size_t)r * 32 + lane, pi, W.pos_s, sSh, j, vx, vy, vz)) continue;
                if constexpr (kWsStoCap) if (W.sto_cap) {
                    float r2c = vx * vx + vy * vy + vz * vz, cr;
                    const int sj_c = kWsE4 ? (int)__float_as_uint(__ldg(W.pos_s + j).w) : W.zs[j];
                    ws_sto_cap_fwd(zt, sj_c, W.sto_cap_w, vx, vy, vz, r2c, cr);
                }
                float ir, ux, uy, uz, phi[4], dp_u[4];
                float r2_c4 = 0.0f;
                if (W.l1_pair_rtab) {
                    r2_c4 = vx * vx + vy * vy + vz * vz;
                    if (r2_c4 >= W.rc1 * W.rc1) continue;
                    if constexpr (R2) { ir = W.irc1; ux = vx * ir; uy = vy * ir; uz = vz * ir; }
                    else              { ir = rsqrtf(r2_c4 + 1e-30f); ux = vx * ir; uy = vy * ir; uz = vz * ir; }
                } else {
                    if (!ws_edge_geo<4, false, R2, false>(vx, vy, vz, W.rc1, W.irc1, 0.0f, 0.0f, 0.0f, 0.0f, W.warp, ir, ux, uy, uz, phi, dp_u)) continue;
                }
                float w4[4];
                if constexpr (HAS_DIR) {
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const float4 sp = __ldg(sp0_in + (size_t)j * 4 + c);
                        w4[c] = fmaf(sp.x, ux, fmaf(sp.y, uy, fmaf(sp.z, uz, sp.w)));
                    }
                } else {
                    const float4 qv = __ldg(reinterpret_cast<const float4*>(s0_in + (size_t)j * 4));
                    w4[0] = qv.x; w4[1] = qv.y; w4[2] = qv.z; w4[3] = qv.w;
                }
                const float y[9] = { 1.0f, S3*ux, S3*uy, S3*uz,
                                     S15*(ux*uz), S15*(ux*uy), S5*(uy*uy - 0.5f*(ux*ux + uz*uz)),
                                     S15*(uy*uz), (0.5f*S15)*(uz*uz - ux*ux) };
                float wp[16];
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if (W.l1_pair_rtab) ws_eval_l1_rtab4<false, R2>(r2_c4, ir, W.l1rtab_f + ((size_t)zt * W.Fc + c) * 4 * WS_L1_PR_NI, W.l1_idu, 0.0f, phi, dp_u);
                    wp[c*4+0] = w4[c] * phi[0]; wp[c*4+1] = w4[c] * phi[1];
                    wp[c*4+2] = w4[c] * phi[2]; wp[c*4+3] = w4[c] * phi[3];
                }
#pragma unroll 1
                for (int lm = 0; lm < 9; ++lm) {
                    const float yl = y[lm];
                    float* gl = g_my + lm * LM_STR;
#pragma unroll
                    for (int k = 0; k < 16; ++k) gl[k * 16 + a_e] = fmaf(yl, wp[k], gl[k * 16 + a_e]);
                }
            }
        }
    } else {
        // V10/V14: Register-resident edge accumulation (eliminates 144 LDS/STS per edge!) + FFMA2 on sm_100!
        constexpr int K_DIM = PACK8 ? 8 : (PACK12 ? 12 : 16);
        if (i_edge < Np && orig_of[i_edge] >= 0) {
            constexpr float S3 = 1.7320508075688772f, S5 = 2.23606797749979f, S15 = 3.872983346207417f;
            const int w = i_edge >> 5;
            const float4 pi = kWsE4 ? __ldg(W.pos_s + i_edge) : make_float4(0,0,0,0);
            float b[C0 == 1 ? 9 : 1][4] = {};
            for (int s = 0; s < SP; ++s) {
                const int e0 = w_off[w * (SP + 1) + s], e1 = w_off[w * (SP + 1) + s + 1];
                float a[9][NB] = {};
#pragma unroll 1
                for (int r = e0; r < e1; ++r) {
                    int j; float vx, vy, vz;
                    if (!ws_load_edge<kWsE4>(vec_ws, W.eid1, (size_t)r * 32 + lane, pi, W.pos_s, sSh, j, vx, vy, vz)) continue;
                    if constexpr (kWsStoCap) if (W.sto_cap) {
                        float r2c = vx * vx + vy * vy + vz * vz, cr;
                        ws_sto_cap_fwd(zt, s, W.sto_cap_w, vx, vy, vz, r2c, cr);
                    }
                    float ir, ux, uy, uz, phi[NB], dp_u[NB];
                    float phi_c0[C0 == 1 ? 4 : 1];
                    if constexpr (NB == 4) {
                        if (W.l1_pair_rtab) {
                            const float r2 = vx * vx + vy * vy + vz * vz;
                            if (r2 >= W.rc1 * W.rc1) continue;
                            if constexpr (R2) { ir = W.irc1; ux = vx * ir; uy = vy * ir; uz = vz * ir; }
                            else              { ir = rsqrtf(r2 + 1e-30f); ux = vx * ir; uy = vy * ir; uz = vz * ir; }
                            float p4[4], dp4[4];
                            ws_eval_l1_rtab4<false, R2>(r2, ir, W.l1rtab_f + ((size_t)zt * W.Fc + s) * 4 * WS_L1_PR_NI, W.l1_idu, 0.0f, p4, dp4);
                            for (int n = 0; n < 4; ++n) phi[n] = p4[n];
                            if constexpr (C0 == 1) ws_eval_l1_rtab4<false, R2>(r2, ir, W.l1rtab_f + ((size_t)zt * W.Fc + SP) * 4 * WS_L1_PR_NI, W.l1_idu, 0.0f, phi_c0, dp4);
                        } else {
                            if (!ws_edge_geo<NB, false, R2, false>(vx, vy, vz, W.rc1, W.irc1, 0.0f, 0.0f, 0.0f, 0.0f, W.warp, ir, ux, uy, uz, phi, dp_u)) continue;
                            if constexpr (C0 == 1) { for (int n = 0; n < 4; ++n) phi_c0[n] = phi[n]; }
                        }
                    } else {
                        if (!ws_edge_geo<NB, false, R2, false>(vx, vy, vz, W.rc1, W.irc1, 0.0f, 0.0f, 0.0f, 0.0f, W.warp, ir, ux, uy, uz, phi, dp_u)) continue;
                        if constexpr (C0 == 1) { for (int n = 0; n < 4; ++n) phi_c0[n] = phi[n]; }
                    }
                    const float y[9] = { 1.0f, S3*ux, S3*uy, S3*uz,
                                         S15*(ux*uz), S15*(ux*uy), S5*(uy*uy - 0.5f*(ux*ux + uz*uz)),
                                         S15*(uy*uz), (0.5f*S15)*(uz*uz - ux*ux) };
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200 && !defined(LOUPT_NO_F32X2)
                    const float2 p01 = make_float2(phi[0], phi[1]), p23 = make_float2(phi[2], phi[3]);
#pragma unroll
                    for (int lm = 0; lm < 9; ++lm) {
                        const float2 yv = make_float2(y[lm], y[lm]);
                        const float2 t0 = __ffma2_rn(yv, p01, make_float2(a[lm][0], a[lm][1]));
                        const float2 t1 = __ffma2_rn(yv, p23, make_float2(a[lm][2], a[lm][3]));
                        a[lm][0] = t0.x; a[lm][1] = t0.y; a[lm][2] = t1.x; a[lm][3] = t1.y;
                        if constexpr (NB == 8) {
                            const float2 t2 = __ffma2_rn(yv, make_float2(phi[4], phi[5]), make_float2(a[lm][4], a[lm][5]));
                            const float2 t3 = __ffma2_rn(yv, make_float2(phi[6], phi[7]), make_float2(a[lm][6], a[lm][7]));
                            a[lm][4] = t2.x; a[lm][5] = t2.y; a[lm][6] = t3.x; a[lm][7] = t3.y;
                        }
                    }
                    if constexpr (C0 == 1) {
                        float qj;
                        if constexpr (HAS_DIR) {
                            const float4 sp = __ldg(sp0_in + j);
                            qj = fmaf(sp.x, ux, fmaf(sp.y, uy, fmaf(sp.z, uz, sp.w)));
                        } else {
                            qj = __ldg(s0_in + j);
                        }
                        if (W.l0quad) {
                            constexpr float IS5 = 0.44721359549995793928f;
                            float qv[5];
                            if constexpr (DG_MODE == 0) {
                                const float* qp = W.sq0_f + (size_t)j * 5;
                                qv[0]=qp[0]; qv[1]=qp[1]; qv[2]=qp[2]; qv[3]=qp[3]; qv[4]=qp[4];
                            } else {
                                const uint4 qu = __ldg(W.sq0_16 + j);
                                float dum;
                                unp_h2(qu.x, qv[0], qv[1]); unp_h2(qu.y, qv[2], qv[3]); unp_h2(qu.z, qv[4], dum);
                            }
                            const float qs = fmaf(qv[0], y[4], fmaf(qv[1], y[5], fmaf(qv[2], y[6], fmaf(qv[3], y[7], qv[4] * y[8]))));
                            qj = fmaf(IS5, qs, qj);
                        }
                        const float2 qp01 = __fmul2_rn(make_float2(qj, qj), make_float2(phi_c0[0], phi_c0[1]));
                        const float2 qp23 = __fmul2_rn(make_float2(qj, qj), make_float2(phi_c0[2], phi_c0[3]));
#pragma unroll
                        for (int lm = 0; lm < 9; ++lm) {
                            const float2 yv = make_float2(y[lm], y[lm]);
                            const float2 t0 = __ffma2_rn(yv, qp01, make_float2(b[lm][0], b[lm][1]));
                            const float2 t1 = __ffma2_rn(yv, qp23, make_float2(b[lm][2], b[lm][3]));
                            b[lm][0] = t0.x; b[lm][1] = t0.y; b[lm][2] = t1.x; b[lm][3] = t1.y;
                        }
                    }
#else
#pragma unroll
                    for (int lm = 0; lm < 9; ++lm)
#pragma unroll
                        for (int n = 0; n < NB; ++n) a[lm][n] = fmaf(y[lm], phi[n], a[lm][n]);
                    if constexpr (C0 == 1) {
                        float qj;
                        if constexpr (HAS_DIR) {
                            const float4 sp = __ldg(sp0_in + j);
                            qj = fmaf(sp.x, ux, fmaf(sp.y, uy, fmaf(sp.z, uz, sp.w)));
                        } else {
                            qj = __ldg(s0_in + j);
                        }
                        if (W.l0quad) {
                            constexpr float IS5 = 0.44721359549995793928f;
                            float qv[5];
                            if constexpr (DG_MODE == 0) {
                                const float* qp = W.sq0_f + (size_t)j * 5;
                                qv[0]=qp[0]; qv[1]=qp[1]; qv[2]=qp[2]; qv[3]=qp[3]; qv[4]=qp[4];
                            } else {
                                const uint4 qu = __ldg(W.sq0_16 + j);
                                float dum;
                                unp_h2(qu.x, qv[0], qv[1]); unp_h2(qu.y, qv[2], qv[3]); unp_h2(qu.z, qv[4], dum);
                            }
                            const float qs = fmaf(qv[0], y[4], fmaf(qv[1], y[5], fmaf(qv[2], y[6], fmaf(qv[3], y[7], qv[4] * y[8]))));
                            qj = fmaf(IS5, qs, qj);
                        }
#pragma unroll
                        for (int lm = 0; lm < 9; ++lm) {
                            const float qy = qj * y[lm];
#pragma unroll
                            for (int n = 0; n < 4; ++n) b[lm][n] = fmaf(qy, phi_c0[n], b[lm][n]);
                        }
                    }
#endif
                }
#pragma unroll
                for (int lm = 0; lm < 9; ++lm) {
                    float* gl = g_my + lm * LM_STR;
#pragma unroll
                    for (int n = 0; n < NB; ++n) gl[(s * NB + n) * 16 + a_e] = a[lm][n];
                }
            }
            if constexpr (C0 == 1) {
#pragma unroll
                for (int lm = 0; lm < 9; ++lm) {
                    float* gl = g_my + lm * LM_STR;
#pragma unroll
                    for (int n = 0; n < 4; ++n) gl[(SP * 4 + n) * 16 + a_e] = b[lm][n];
                }
            }
            if constexpr (FC_K < K_DIM) {
                for (int lm = 0; lm < 9; ++lm) {
                    float* gl = g_my + lm * LM_STR;
#pragma unroll
                    for (int k = FC_K; k < K_DIM; ++k) gl[k * 16 + a_e] = 0.0f;
                }
            }
        } else {
            for (int lm = 0; lm < 9; ++lm) {
                float* gl = g_my + lm * LM_STR;
#pragma unroll
                for (int k = 0; k < K_DIM; ++k) gl[k * 16 + a_e] = 0.0f;
            }
        }
    }
    __syncwarp();
    }  // !HALF_TILE

    // ---- Phase 2: Tensor-Core m16n8k16 Atom Stage (2 tiles of 16 atoms per warp!) ----
    const int g = lane >> 2, t = lane & 3;
    float e_warp = 0.0f;

    for (int tl = 0; tl < 2; ++tl) {
        const int atom_base = blockIdx.x * 64 + wid * 32 + tl * 16;
        const int tile_id = atom_base >> 4;
        const int ig = atom_base + g, ig8 = atom_base + g + 8;
        const bool ok_g  = (ig  < Np && orig_of[ig]  >= 0);
        const bool ok_g8 = (ig8 < Np && orig_of[ig8] >= 0);
        float* g_tl = sG[wid] + (HALF_TILE ? 0 : (tl * TILE_STR));

        if constexpr (HALF_TILE) {
            // V32-1/V32b: 2-thread-per-atom cooperative 16-atom Phase 1 -> 2x smaller sG (19.8 KB -> 2.5x occupancy!)
            const int hw = lane >> 4, a_e = lane & 15;
            const int i_edge = atom_base + a_e;
            const int lane_edge = tl * 16 + a_e;
            const int w = atom_base >> 5;
            const bool active_e = (i_edge < Np && orig_of[i_edge] >= 0);
            const float4 pi = (kWsE4 && active_e) ? __ldg(W.pos_s + i_edge) : make_float4(0,0,0,0);
            constexpr float S3 = 1.7320508075688772f, S5 = 2.23606797749979f, S15 = 3.872983346207417f;
            float b[C0 == 1 ? 9 : 1][4] = {};
            for (int s = 0; s < SP; ++s) {
                float a[9][NB] = {};
                if (active_e) {
                    const int e0 = w_off[w * (SP + 1) + s], e1 = w_off[w * (SP + 1) + s + 1];
#pragma unroll 1
                    for (int r = e0 + hw; r < e1; r += 2) {
                        int j; float vx, vy, vz;
                        if (!ws_load_edge<kWsE4>(vec_ws, W.eid1, (size_t)r * 32 + lane_edge, pi, W.pos_s, sSh, j, vx, vy, vz)) continue;
                        if constexpr (kWsStoCap) if (W.sto_cap) {
                            float r2c = vx * vx + vy * vy + vz * vz, cr;
                            ws_sto_cap_fwd(zt, s, W.sto_cap_w, vx, vy, vz, r2c, cr);
                        }
                        float ir, ux, uy, uz, phi[NB], dp_u[NB];
                        float phi_c0[C0 == 1 ? 4 : 1];
                        if constexpr (USE_L1F_RTAB) {
                            const float r2 = vx * vx + vy * vy + vz * vz;
                            if (r2 >= W.rc1 * W.rc1) continue;
                            ir = rsqrtf(r2 + 1e-30f);
                            ux = vx * ir; uy = vy * ir; uz = vz * ir;
                            if constexpr (NB == 4) {
                                if (W.l1_pair_rtab) {
                                    float p4[4], dp4[4];
                                    ws_eval_l1_rtab4<false, R2>(r2, ir, W.l1rtab_f + ((size_t)zt * W.Fc + s) * 4 * WS_L1_PR_NI, W.l1_idu, 0.0f, p4, dp4);
                                    for (int n = 0; n < 4; ++n) phi[n] = p4[n];
                                    if constexpr (C0 == 1) ws_eval_l1_rtab4<false, R2>(r2, ir, W.l1rtab_f + ((size_t)zt * W.Fc + SP) * 4 * WS_L1_PR_NI, W.l1_idu, 0.0f, phi_c0, dp4);
                                } else {
                                    const float tf = (r2 * ir) * W.l1_idu;
                                    const int idx = min((int)tf, 63);
                                    const float fr = tf - (float)idx;
#pragma unroll
                                    for (int n = 0; n < NB; ++n) {
                                        const float4 c = __ldg(W.l1rtab_f + n * 64 + idx);
                                        phi[n] = fmaf(fmaf(fmaf(c.w, fr, c.z), fr, c.y), fr, c.x);
                                    }
                                    if constexpr (C0 == 1) { for (int n = 0; n < 4; ++n) phi_c0[n] = phi[n]; }
                                }
                            } else {
                                const float tf = (r2 * ir) * W.l1_idu;
                                const int idx = min((int)tf, 63);
                                const float fr = tf - (float)idx;
#pragma unroll
                                for (int n = 0; n < NB; ++n) {
                                    const float4 c = __ldg(W.l1rtab_f + n * 64 + idx);
                                    phi[n] = fmaf(fmaf(fmaf(c.w, fr, c.z), fr, c.y), fr, c.x);
                                }
                                if constexpr (C0 == 1) { for (int n = 0; n < 4; ++n) phi_c0[n] = phi[n]; }
                            }
                        } else if constexpr (NB == 4) {
                            if (W.l1_pair_rtab) {
                                const float r2 = vx * vx + vy * vy + vz * vz;
                                if (r2 >= W.rc1 * W.rc1) continue;
                                if constexpr (R2) { ir = W.irc1; ux = vx * ir; uy = vy * ir; uz = vz * ir; }
                                else              { ir = rsqrtf(r2 + 1e-30f); ux = vx * ir; uy = vy * ir; uz = vz * ir; }
                                float p4[4], dp4[4];
                                ws_eval_l1_rtab4<false, R2>(r2, ir, W.l1rtab_f + ((size_t)zt * W.Fc + s) * 4 * WS_L1_PR_NI, W.l1_idu, 0.0f, p4, dp4);
                                for (int n = 0; n < 4; ++n) phi[n] = p4[n];
                                if constexpr (C0 == 1) ws_eval_l1_rtab4<false, R2>(r2, ir, W.l1rtab_f + ((size_t)zt * W.Fc + SP) * 4 * WS_L1_PR_NI, W.l1_idu, 0.0f, phi_c0, dp4);
                            } else {
                                if (!ws_edge_geo<NB, false, R2, false>(vx, vy, vz, W.rc1, W.irc1, 0.0f, 0.0f, 0.0f, 0.0f, W.warp, ir, ux, uy, uz, phi, dp_u)) continue;
                                if constexpr (C0 == 1) { for (int n = 0; n < 4; ++n) phi_c0[n] = phi[n]; }
                            }
                        } else {
                            if (!ws_edge_geo<NB, false, R2, false>(vx, vy, vz, W.rc1, W.irc1, 0.0f, 0.0f, 0.0f, 0.0f, W.warp, ir, ux, uy, uz, phi, dp_u)) continue;
                            if constexpr (C0 == 1) { for (int n = 0; n < 4; ++n) phi_c0[n] = phi[n]; }
                        }
                        const float y[9] = { 1.0f, S3*ux, S3*uy, S3*uz,
                                             S15*(ux*uz), S15*(ux*uy), S5*(uy*uy - 0.5f*(ux*ux + uz*uz)),
                                             S15*(uy*uz), (0.5f*S15)*(uz*uz - ux*ux) };
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200 && !defined(LOUPT_NO_F32X2)
                        const float2 p01 = make_float2(phi[0], phi[1]), p23 = make_float2(phi[2], phi[3]);
#pragma unroll
                        for (int lm = 0; lm < 9; ++lm) {
                            const float2 yv = make_float2(y[lm], y[lm]);
                            const float2 t0 = __ffma2_rn(yv, p01, make_float2(a[lm][0], a[lm][1]));
                            const float2 t1 = __ffma2_rn(yv, p23, make_float2(a[lm][2], a[lm][3]));
                            a[lm][0] = t0.x; a[lm][1] = t0.y; a[lm][2] = t1.x; a[lm][3] = t1.y;
                            if constexpr (NB == 8) {
                                const float2 t2 = __ffma2_rn(yv, make_float2(phi[4], phi[5]), make_float2(a[lm][4], a[lm][5]));
                                const float2 t3 = __ffma2_rn(yv, make_float2(phi[6], phi[7]), make_float2(a[lm][6], a[lm][7]));
                                a[lm][4] = t2.x; a[lm][5] = t2.y; a[lm][6] = t3.x; a[lm][7] = t3.y;
                            }
                        }
                        if constexpr (C0 == 1) {
                            float qj;
                            if constexpr (HAS_DIR) {
                                const float4 sp = __ldg(sp0_in + j);
                                qj = fmaf(sp.x, ux, fmaf(sp.y, uy, fmaf(sp.z, uz, sp.w)));
                            } else {
                                qj = __ldg(s0_in + j);
                            }
                            if (W.l0quad) {
                                constexpr float IS5 = 0.44721359549995793928f;
                                float qv[5];
                                if constexpr (DG_MODE == 0) {
                                    const float* qp = W.sq0_f + (size_t)j * 5;
                                    qv[0]=qp[0]; qv[1]=qp[1]; qv[2]=qp[2]; qv[3]=qp[3]; qv[4]=qp[4];
                                } else {
                                    const uint4 qu = __ldg(W.sq0_16 + j);
                                    float dum;
                                    unp_h2(qu.x, qv[0], qv[1]); unp_h2(qu.y, qv[2], qv[3]); unp_h2(qu.z, qv[4], dum);
                                }
                                const float qs = fmaf(qv[0], y[4], fmaf(qv[1], y[5], fmaf(qv[2], y[6], fmaf(qv[3], y[7], qv[4] * y[8]))));
                                qj = fmaf(IS5, qs, qj);
                            }
                            const float2 qp01 = __fmul2_rn(make_float2(qj, qj), make_float2(phi_c0[0], phi_c0[1]));
                            const float2 qp23 = __fmul2_rn(make_float2(qj, qj), make_float2(phi_c0[2], phi_c0[3]));
#pragma unroll
                            for (int lm = 0; lm < 9; ++lm) {
                                const float2 yv = make_float2(y[lm], y[lm]);
                                const float2 t0 = __ffma2_rn(yv, qp01, make_float2(b[lm][0], b[lm][1]));
                                const float2 t1 = __ffma2_rn(yv, qp23, make_float2(b[lm][2], b[lm][3]));
                                b[lm][0] = t0.x; b[lm][1] = t0.y; b[lm][2] = t1.x; b[lm][3] = t1.y;
                            }
                        }
#else
#pragma unroll
                        for (int lm = 0; lm < 9; ++lm)
#pragma unroll
                            for (int n = 0; n < NB; ++n) a[lm][n] = fmaf(y[lm], phi[n], a[lm][n]);
                        if constexpr (C0 == 1) {
                            float qj;
                            if constexpr (HAS_DIR) {
                                const float4 sp = __ldg(sp0_in + j);
                                qj = fmaf(sp.x, ux, fmaf(sp.y, uy, fmaf(sp.z, uz, sp.w)));
                            } else {
                                qj = __ldg(s0_in + j);
                            }
                            if (W.l0quad) {
                                constexpr float IS5 = 0.44721359549995793928f;
                                float qv[5];
                                if constexpr (DG_MODE == 0) {
                                    const float* qp = W.sq0_f + (size_t)j * 5;
                                    qv[0]=qp[0]; qv[1]=qp[1]; qv[2]=qp[2]; qv[3]=qp[3]; qv[4]=qp[4];
                                } else {
                                    const uint4 qu = __ldg(W.sq0_16 + j);
                                    float dum;
                                    unp_h2(qu.x, qv[0], qv[1]); unp_h2(qu.y, qv[2], qv[3]); unp_h2(qu.z, qv[4], dum);
                                }
                                const float qs = fmaf(qv[0], y[4], fmaf(qv[1], y[5], fmaf(qv[2], y[6], fmaf(qv[3], y[7], qv[4] * y[8]))));
                                qj = fmaf(IS5, qs, qj);
                            }
#pragma unroll
                            for (int lm = 0; lm < 9; ++lm) {
                                const float qy = qj * y[lm];
#pragma unroll
                                for (int n = 0; n < 4; ++n) b[lm][n] = fmaf(qy, phi_c0[n], b[lm][n]);
                            }
                        }
#endif
                    }
                }
#pragma unroll
                for (int lm = 0; lm < 9; ++lm) {
                    float* gl = g_tl + lm * LM_STR;
#pragma unroll
                    for (int n = 0; n < NB; ++n) {
                        const float sum = a[lm][n] + __shfl_xor_sync(0xffffffffu, a[lm][n], 16);
                        if (hw == 0) gl[(s * NB + n) * 16 + a_e] = sum;
                    }
                }
            }
            if constexpr (C0 == 1) {
#pragma unroll
                for (int lm = 0; lm < 9; ++lm) {
                    float* gl = g_tl + lm * LM_STR;
#pragma unroll
                    for (int n = 0; n < 4; ++n) {
                        const float sum = b[lm][n] + __shfl_xor_sync(0xffffffffu, b[lm][n], 16);
                        if (hw == 0) gl[(SP * 4 + n) * 16 + a_e] = sum;
                    }
                }
            }
            __syncwarp();
        }

        auto load_g_frag = [&](int lm, uint32_t (&ah)[4], uint32_t (&al)[4]) {
            const float* gl = g_tl + lm * LM_STR;
            const int k0 = 2 * t;
            ws_split<PREC>(gl[k0 * 16 + g],       gl[(k0 + 1) * 16 + g],       ah[0], al[0]);
            ws_split<PREC>(gl[k0 * 16 + g + 8],   gl[(k0 + 1) * 16 + g + 8],   ah[1], al[1]);
            if constexpr (!HAS_HI) {
                ah[2] = al[2] = ah[3] = al[3] = 0u;
            } else if constexpr (PACK12) {
                if (t < 2) {
                    ws_split<PREC>(gl[(k0+8) * 16 + g],   gl[(k0 + 9) * 16 + g],       ah[2], al[2]);
                    ws_split<PREC>(gl[(k0+8) * 16 + g+8], gl[(k0 + 9) * 16 + g + 8],   ah[3], al[3]);
                } else {
                    ah[2] = al[2] = ah[3] = al[3] = 0u;
                }
            } else {
                ws_split<PREC>(gl[(k0+8) * 16 + g],   gl[(k0 + 9) * 16 + g],       ah[2], al[2]);
                ws_split<PREC>(gl[(k0+8) * 16 + g+8], gl[(k0 + 9) * 16 + g + 8],   ah[3], al[3]);
            }
            __syncwarp();  // ensures all lanes finish reading g_tl[lm] before any lane reuses g_tl[lm]
        };

        constexpr int FEAT_T = L1_GRAM ? 4 : (DK * 2);
        float feat[FEAT_T][4];
#pragma unroll
        for (int f = 0; f < FEAT_T; ++f)
#pragma unroll
            for (int e = 0; e < 4; ++e) feat[f][e] = 0.0f;

        // 2a. l = 0: G[0] * C1_0[zt] -> feat[0..CT-1]
        {
            uint32_t ah[4], al[4];
            load_g_frag(0, ah, al);
#pragma unroll
            for (int nt = 0; nt < CT; ++nt) {
                float d[4] = {}, dx[4] = {};
                ws_mma_w<PREC>(d, dx, ah, al, ws_ldw<PREC>(W.tc_C0, ((size_t)zt * CT + nt) * 32 + lane));
#pragma unroll
                for (int e = 0; e < 4; ++e) feat[nt][e] = (PREC >= 2) ? fmaf(dx[e], 1.0f / 2048.0f, d[e]) : d[e];
            }
            if constexpr (C0 == 1 && !HAS_DIR) {
                if (W.l0vec) {
                    constexpr bool MULTI_V = (!TWO_L && B2P_CM == 0);
                    const int n_ch = MULTI_V ? ((int)W.l0vec_n + (int)W.l0s2_n) : 1;
                    for (int ch = 0; ch < n_ch; ++ch) {
                        const size_t g_off = (size_t)ch * 12 * Np;
                        const float4 g0_g  = ok_g  ? __ldg(W.Gvx + g_off + ig)  : make_float4(0,0,0,0);
                        const float4 g0_g8 = ok_g8 ? __ldg(W.Gvx + g_off + ig8) : make_float4(0,0,0,0);
                        const float ga[4]  = {g0_g.x,  g0_g.y,  g0_g.z,  g0_g.w};
                        const float ga8[4] = {g0_g8.x, g0_g8.y, g0_g8.z, g0_g8.w};
                        const float* cv0 = W.C1v_0 + ((size_t)ch * W.S + zt) * 4 * C;
#pragma unroll
                        for (int nt = 0; nt < CT; ++nt) {
                            const int c0 = 8 * nt + 2 * t, c1 = c0 + 1;
#pragma unroll
                            for (int n = 0; n < 4; ++n) {
                                const float w0 = __ldg(cv0 + n * C + c0), w1 = __ldg(cv0 + n * C + c1);
                                feat[nt][0] = fmaf(ga[n],  w0, feat[nt][0]);
                                feat[nt][1] = fmaf(ga[n],  w1, feat[nt][1]);
                                feat[nt][2] = fmaf(ga8[n], w0, feat[nt][2]);
                                feat[nt][3] = fmaf(ga8[n], w1, feat[nt][3]);
                            }
                        }
                    }
                }
            }
        }

        // 2b. l = 1 (m=0..2): G[1+m] * C1F_1[zt] -> PQ1 (stored in dead g_tl[m]), d1, optional vs/vr
        float d1[L1_GRAM ? 1 : 4] = {};
        float gram_lo[L1_GRAM ? 9 : 1] = {}, gram_hi[L1_GRAM ? 9 : 1] = {};
        float vs_m[3][2] = {};
        uint32_t vs_g[3] = {}, vs_g8[3] = {}, vr_g[3] = {}, vr_g8[3] = {}, vr2_g[3] = {}, vr2_g8[3] = {};
        for (int m = 0; m < 3; ++m) {
            uint32_t ah[4], al[4];
            load_g_frag(1 + m, ah, al);
            if constexpr (TWO_L && ANG_REPLAY == 1 && SP == 2 && C0 == 0 && NB == 4) {
                PQ1_tc[((size_t)tile_id * 3 + m) * 32 + lane] = make_uint2(ah[0], ah[1]);
                al[0] = al[1] = 0u;
            } else if constexpr (TWO_L && ANG_REPLAY == 2 && SP == 2 && C0 == 0 && NB == 4) {
                reinterpret_cast<uint4*>(PQ1_tc)[((size_t)tile_id * 3 + m) * 32 + lane] = make_uint4(ah[0], ah[1], al[0], al[1]);
            } else if constexpr (TWO_L && ANG_REPLAY == 1 && SP == 3 && C0 == 0 && NB == 4) {
                reinterpret_cast<uint4*>(PQ1_tc)[((size_t)tile_id * 3 + m) * 32 + lane] = make_uint4(ah[0], ah[1], ah[2], ah[3]);
                al[0] = al[1] = al[2] = al[3] = 0u;
            }
            float pq[NPT][4];
#pragma unroll
            for (int nt = 0; nt < NPT; ++nt) {
                float d[4] = {}, dx[4] = {};
                ws_mma_w<PREC>(d, dx, ah, al, ws_ldw<PREC>(W.tc_C1, ((size_t)zt * NPT + nt) * 32 + lane));
#pragma unroll
                for (int e = 0; e < 4; ++e) pq[nt][e] = (PREC >= 2) ? fmaf(dx[e], 1.0f / 2048.0f, d[e]) : d[e];
            }
            float ga_v[8], ga8_v[8];
            if constexpr (C0 == 1 && !HAS_DIR) {
                if (W.l0vec) {
                    constexpr bool MULTI_V = (!TWO_L && B2P_CM == 0);
                    const int nv = MULTI_V ? (int)W.l0vec_n : 1;
                    for (int v = 0; v < nv; ++v) {
                        const size_t gv_base = (size_t)v * 12 * Np;
                        const float4 g10_g  = ok_g  ? __ldg(W.Gvx + gv_base + (size_t)(1 + m) * Np + ig)  : make_float4(0,0,0,0);
                        const float4 g10_g8 = ok_g8 ? __ldg(W.Gvx + gv_base + (size_t)(1 + m) * Np + ig8) : make_float4(0,0,0,0);
                        const float4 g11_g  = ok_g  ? __ldg(W.Gvx + gv_base + (size_t)(4 + m) * Np + ig)  : make_float4(0,0,0,0);
                        const float4 g11_g8 = ok_g8 ? __ldg(W.Gvx + gv_base + (size_t)(4 + m) * Np + ig8) : make_float4(0,0,0,0);
                        float tv[8]  = {g10_g.x,  g10_g.y,  g10_g.z,  g10_g.w,  g11_g.x,  g11_g.y,  g11_g.z,  g11_g.w};
                        float tv8[8] = {g10_g8.x, g10_g8.y, g10_g8.z, g10_g8.w, g11_g8.x, g11_g8.y, g11_g8.z, g11_g8.w};
                        if constexpr (!MULTI_V) {
#pragma unroll
                            for (int r = 0; r < 8; ++r) { ga_v[r] = tv[r]; ga8_v[r] = tv8[r]; }
                        }
                        const float* cv1 = W.C1vF_1 + ((size_t)v * W.S + zt) * 8 * NP1;
#pragma unroll
                        for (int nt = 0; nt < NPT; ++nt) {
                            const int c0 = 8 * nt + 2 * t, c1 = c0 + 1;
#pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                const float w0 = __ldg(cv1 + r * NP1 + c0), w1 = __ldg(cv1 + r * NP1 + c1);
                                pq[nt][0] = fmaf(tv[r],  w0, pq[nt][0]);
                                pq[nt][1] = fmaf(tv[r],  w1, pq[nt][1]);
                                pq[nt][2] = fmaf(tv8[r], w0, pq[nt][2]);
                                pq[nt][3] = fmaf(tv8[r], w1, pq[nt][3]);
                            }
                        }
                    }
                    if constexpr (MULTI_V) {
                        if (W.l0s2_n) {
                            const size_t gs_base = (size_t)W.l0vec_n * 12 * Np;
                            const float4 gs_g  = ok_g  ? __ldg(W.Gvx + gs_base + (size_t)(1 + m) * Np + ig)  : make_float4(0,0,0,0);
                            const float4 gs_g8 = ok_g8 ? __ldg(W.Gvx + gs_base + (size_t)(1 + m) * Np + ig8) : make_float4(0,0,0,0);
                            const float ga[4]  = {gs_g.x,  gs_g.y,  gs_g.z,  gs_g.w};
                            const float ga8[4] = {gs_g8.x, gs_g8.y, gs_g8.z, gs_g8.w};
                            const float* cs1 = W.C1vF_1 + ((size_t)W.l0vec_n * W.S * 8 + (size_t)zt * 4) * NP1;
#pragma unroll
                            for (int nt = 0; nt < NPT; ++nt) {
                                const int c0 = 8 * nt + 2 * t, c1 = c0 + 1;
#pragma unroll
                                for (int n = 0; n < 4; ++n) {
                                    const float w0 = __ldg(cs1 + n * NP1 + c0), w1 = __ldg(cs1 + n * NP1 + c1);
                                    pq[nt][0] = fmaf(ga[n],  w0, pq[nt][0]);
                                    pq[nt][1] = fmaf(ga[n],  w1, pq[nt][1]);
                                    pq[nt][2] = fmaf(ga8[n], w0, pq[nt][2]);
                                    pq[nt][3] = fmaf(ga8[n], w1, pq[nt][3]);
                                }
                            }
                        }
                    }
                }
            }
            if constexpr (TWO_L) {
                float d[4] = {}, dx[4] = {};
                ws_mma_w<PREC>(d, dx, ah, al, ws_ldw<PREC>(W.tc_C1V, (size_t)zt * 32 + lane));
                float v[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) v[e] = (PREC >= 2) ? fmaf(dx[e], 1.0f / 2048.0f, d[e]) : d[e];
                if constexpr (C0 == 1 && !HAS_DIR) {
                    if (W.l0vec && t < 2) {
                        const float* cvv = W.C1vV + (size_t)zt * 8 * 4;
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const float w0 = __ldg(cvv + r * 4 + 2 * t), w1 = __ldg(cvv + r * 4 + 2 * t + 1);
                            v[0] = fmaf(ga_v[r],  w0, v[0]); v[1] = fmaf(ga_v[r],  w1, v[1]);
                            v[2] = fmaf(ga8_v[r], w0, v[2]); v[3] = fmaf(ga8_v[r], w1, v[3]);
                        }
                    }
                }
                if (t == 0) { vs_g[m] = pk_h2(v[0], v[1]); vs_g8[m] = pk_h2(v[2], v[3]); }
                if (t == 1) { vr_g[m] = pk_h2(v[0], v[1]); vr_g8[m] = pk_h2(v[2], v[3]); }
                if (t == 2) { vr2_g[m] = pk_h2(v[0], v[1]); vr2_g8[m] = pk_h2(v[2], v[3]); }
                if (W.l1_eqgate) {
                    float de[4] = {}, dex[4] = {};
                    ws_mma_w<PREC>(de, dex, ah, al, ws_ldw<PREC>(W.tc_C1Ev, (size_t)zt * 32 + lane));
                    const float e0 = (PREC >= 2) ? fmaf(dex[0], 1.0f / 2048.0f, de[0]) : de[0];
                    const float e1 = (PREC >= 2) ? fmaf(dex[1], 1.0f / 2048.0f, de[1]) : de[1];
                    const float e2 = (PREC >= 2) ? fmaf(dex[2], 1.0f / 2048.0f, de[2]) : de[2];
                    const float e3 = (PREC >= 2) ? fmaf(dex[3], 1.0f / 2048.0f, de[3]) : de[3];
                    const uint32_t pg  = pk_h2(e0, e1), pg8 = pk_h2(e2, e3);
                    const uint32_t pg_hi  = __shfl_xor_sync(0xffffffffu, pg,  1);
                    const uint32_t pg8_hi = __shfl_xor_sync(0xffffffffu, pg8, 1);
                    if (t == 0) {
                        if (ok_g)  W.eq_ev16[(size_t)m * Np + ig]  = make_uint2(pg,  pg_hi);
                        if (ok_g8) W.eq_ev16[(size_t)m * Np + ig8] = make_uint2(pg8, pg8_hi);
                    }
                }
            } else if constexpr (B2P_CV > 0) {
                float d[4] = {}, dx[4] = {};
                ws_mma_w<PREC>(d, dx, ah, al, ws_ldw<PREC>(W.tc_C1V, (size_t)zt * 32 + lane));
                vs_m[m][0] = (PREC >= 2) ? fmaf(dx[0], 1.0f / 2048.0f, d[0]) : d[0];
                vs_m[m][1] = (PREC >= 2) ? fmaf(dx[2], 1.0f / 2048.0f, d[2]) : d[2];
                if constexpr (C0 == 1 && !HAS_DIR) {
                    if (W.l0vec && t == 0) {
                        const float* cvv = W.C1vV + (size_t)zt * 8 * 4;
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const float w0 = __ldg(cvv + r * 4);
                            vs_m[m][0] = fmaf(ga_v[r],  w0, vs_m[m][0]);
                            vs_m[m][1] = fmaf(ga8_v[r], w0, vs_m[m][1]);
                        }
                    }
                }
            }
            if constexpr (L1_GRAM) {
                ws_gram_fwd_8(g, t, pq[0], gram_lo, gram_hi);
            } else if constexpr (C == 16) {
#pragma unroll
                for (int e = 0; e < 4; ++e) d1[e] = fmaf(pq[0][e], pq[1][e], d1[e]);
            } else {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float p_sh = __shfl_xor_sync(0xffffffffu, pq[0][e], 2);
                    if (t < 2) d1[e] = fmaf(pq[0][e], p_sh, d1[e]);
                }
            }
            uint2* dst_s = reinterpret_cast<uint2*>(g_tl + m * PQ_STR);
#pragma unroll
            for (int nt = 0; nt < NPT; ++nt) {
                const uint2 pk = make_uint2(pk_h2(pq[nt][0], pq[nt][1]), pk_h2(pq[nt][2], pq[nt][3]));
                if constexpr (NEED_SAVE) {
                    if constexpr (L1_GRAM) { if (nt >= 1) dst_s[(nt - 1) * 32 + lane] = pk; }
                    else if constexpr (C == 16) { if (nt >= 2) dst_s[(nt - 2) * 32 + lane] = pk; }
                    else                        { if (nt == 1) dst_s[lane] = pk; }
                    if constexpr (ANG_REPLAY == 0) PQ1_tc[(((size_t)tile_id * 3 + m) * NPT + nt) * 32 + lane] = pk;
                } else {
                    dst_s[nt * 32 + lane] = pk;
                }
            }
        }
        if constexpr (L1_GRAM) {
#pragma unroll
            for (int k = 0; k < 9; ++k) {
                g_tl[GRAM_OFF + (t * 9 + k) * 16 + g]     = gram_lo[k];
                g_tl[GRAM_OFF + (t * 9 + k) * 16 + g + 8] = gram_hi[k];
                gram_lo[k] = 0.0f; gram_hi[k] = 0.0f;
            }
        }
        if constexpr (TWO_L) {
            if ((!W.b2r || W.b2r_vr) && t == 1) {
                if (ok_g)  Vr16[ig]  = make_uint4(vr_g[0],  vr_g[1],  vr_g[2],  0u);
                if (ok_g8) Vr16[ig8] = make_uint4(vr_g8[0], vr_g8[1], vr_g8[2], 0u);
            }
            if ((!W.b2r || W.b2r_vr) && W.Crv > 2 && t == 2) {
                if (ok_g)  Vr16[(size_t)Np + ig]  = make_uint4(vr2_g[0],  vr2_g[1],  vr2_g[2],  0u);
                if (ok_g8) Vr16[(size_t)Np + ig8] = make_uint4(vr2_g8[0], vr2_g8[1], vr2_g8[2], 0u);
            }
        } else if constexpr (B2P_CV > 0) {
            if (t == 0) {
                if (b2p16_out) {
                    if (ok_g)  reinterpret_cast<uint2*>(b2p16_out + ig )[0] = make_uint2(pk_h2(vs_m[0][0], vs_m[1][0]), pk_h2(vs_m[2][0], 0.0f));
                    if (ok_g8) reinterpret_cast<uint2*>(b2p16_out + ig8)[0] = make_uint2(pk_h2(vs_m[0][1], vs_m[1][1]), pk_h2(vs_m[2][1], 0.0f));
                } else {
                    if (ok_g)  vs_out[ig]  = make_float4(vs_m[0][0], vs_m[1][0], vs_m[2][0], 0.0f);
                    if (ok_g8) vs_out[ig8] = make_float4(vs_m[0][1], vs_m[1][1], vs_m[2][1], 0.0f);
                }
            }
        }

        // 2c. l = 2 (m=0..4): G[4+m] * C1F_2[zt] -> PQ2 (stored in dead g_tl[3+m]), d2 (+ B2-R Cq==1 qs -> W.b2r_sendQ & qr -> W.b2r_Qr!)
        float d2[L1_GRAM ? 1 : 4] = {};
        float qs_m[TWO_L ? 5 : 1][2] = {};
        float qr_m[TWO_L ? 5 : 1][2] = {};
        for (int m = 0; m < 5; ++m) {
            uint32_t ah[4], al[4];
            load_g_frag(4 + m, ah, al);
            if constexpr (TWO_L && ANG_REPLAY == 1 && SP == 2 && C0 == 0 && NB == 4) {
                PQ2_tc[((size_t)tile_id * 5 + m) * 32 + lane] = make_uint2(ah[0], ah[1]);
                al[0] = al[1] = 0u;
            } else if constexpr (TWO_L && ANG_REPLAY == 2 && SP == 2 && C0 == 0 && NB == 4) {
                reinterpret_cast<uint4*>(PQ2_tc)[((size_t)tile_id * 5 + m) * 32 + lane] = make_uint4(ah[0], ah[1], al[0], al[1]);
            } else if constexpr (TWO_L && ANG_REPLAY == 1 && SP == 3 && C0 == 0 && NB == 4) {
                reinterpret_cast<uint4*>(PQ2_tc)[((size_t)tile_id * 5 + m) * 32 + lane] = make_uint4(ah[0], ah[1], ah[2], ah[3]);
                al[0] = al[1] = al[2] = al[3] = 0u;
            }
            float pq[NPT][4];
#pragma unroll
            for (int nt = 0; nt < NPT; ++nt) {
                float d[4] = {}, dx[4] = {};
                ws_mma_w<PREC>(d, dx, ah, al, ws_ldw<PREC>(W.tc_C2, ((size_t)zt * NPT + nt) * 32 + lane));
#pragma unroll
                for (int e = 0; e < 4; ++e) pq[nt][e] = (PREC >= 2) ? fmaf(dx[e], 1.0f / 2048.0f, d[e]) : d[e];
            }
            if constexpr (TWO_L) {
                if (W.Cq == 1 || W.b2r_use_qr || W.l1_eqgate) {
                    float d[4] = {}, dx[4] = {};
                    ws_mma_w<PREC>(d, dx, ah, al, ws_ldw<PREC>(W.tc_C2Q, (size_t)zt * 32 + lane));
                    if (t == 0) {
                        if (W.Cq == 1) {
                            qs_m[m][0] = (PREC >= 2) ? fmaf(dx[0], 1.0f / 2048.0f, d[0]) : d[0];
                            qs_m[m][1] = (PREC >= 2) ? fmaf(dx[2], 1.0f / 2048.0f, d[2]) : d[2];
                        }
                        if (W.b2r_use_qr) {
                            qr_m[m][0] = (PREC >= 2) ? fmaf(dx[1], 1.0f / 2048.0f, d[1]) : d[1];
                            qr_m[m][1] = (PREC >= 2) ? fmaf(dx[3], 1.0f / 2048.0f, d[3]) : d[3];
                        }
                    } else if (t == 1 && W.b2r_use_qr && W.Crq > 1) {
                        qs_m[m][0] = (PREC >= 2) ? fmaf(dx[0], 1.0f / 2048.0f, d[0]) : d[0];
                        qs_m[m][1] = (PREC >= 2) ? fmaf(dx[2], 1.0f / 2048.0f, d[2]) : d[2];
                        if (W.Crq > 2) {
                            qr_m[m][0] = (PREC >= 2) ? fmaf(dx[1], 1.0f / 2048.0f, d[1]) : d[1];
                            qr_m[m][1] = (PREC >= 2) ? fmaf(dx[3], 1.0f / 2048.0f, d[3]) : d[3];
                        }
                    } else if (t == 2 && W.l1_eqgate) {
                        const float q0 = (PREC >= 2) ? fmaf(dx[0], 1.0f / 2048.0f, d[0]) : d[0];
                        const float q1 = (PREC >= 2) ? fmaf(dx[1], 1.0f / 2048.0f, d[1]) : d[1];
                        const float q2 = (PREC >= 2) ? fmaf(dx[2], 1.0f / 2048.0f, d[2]) : d[2];
                        const float q3 = (PREC >= 2) ? fmaf(dx[3], 1.0f / 2048.0f, d[3]) : d[3];
                        if (ok_g)  W.eq_eq16[(size_t)m * Np + ig]  = pk_h2(q0, q1);
                        if (ok_g8) W.eq_eq16[(size_t)m * Np + ig8] = pk_h2(q2, q3);
                    }
                }
            }
            if constexpr (C0 == 1 && !HAS_DIR) {
                if (W.l0vec) {
                    constexpr bool MULTI_V = (!TWO_L && B2P_CM == 0);
                    const int n_ch = MULTI_V ? ((int)W.l0vec_n + (int)W.l0s2_n) : 1;
                    for (int ch = 0; ch < n_ch; ++ch) {
                        const int sl2 = (!MULTI_V || ch < (int)W.l0vec_n) ? (7 + m) : (4 + m);
                        const size_t g_off = (size_t)ch * 12 * Np + (size_t)sl2 * Np;
                        const float4 g2_g  = ok_g  ? __ldg(W.Gvx + g_off + ig)  : make_float4(0,0,0,0);
                        const float4 g2_g8 = ok_g8 ? __ldg(W.Gvx + g_off + ig8) : make_float4(0,0,0,0);
                        const float ga[4]  = {g2_g.x,  g2_g.y,  g2_g.z,  g2_g.w};
                        const float ga8[4] = {g2_g8.x, g2_g8.y, g2_g8.z, g2_g8.w};
                        const float* cv2 = W.C1vF_2 + ((size_t)ch * W.S + zt) * 4 * NP1;
#pragma unroll
                        for (int nt = 0; nt < NPT; ++nt) {
                            const int c0 = 8 * nt + 2 * t, c1 = c0 + 1;
#pragma unroll
                            for (int n = 0; n < 4; ++n) {
                                const float w0 = __ldg(cv2 + n * NP1 + c0), w1 = __ldg(cv2 + n * NP1 + c1);
                                pq[nt][0] = fmaf(ga[n],  w0, pq[nt][0]);
                                pq[nt][1] = fmaf(ga[n],  w1, pq[nt][1]);
                                pq[nt][2] = fmaf(ga8[n], w0, pq[nt][2]);
                                pq[nt][3] = fmaf(ga8[n], w1, pq[nt][3]);
                            }
                        }
                    }
                }
            }
            if constexpr (L1_GRAM) {
                ws_gram_fwd_8(g, t, pq[0], gram_lo, gram_hi);
            } else if constexpr (C == 16) {
#pragma unroll
                for (int e = 0; e < 4; ++e) d2[e] = fmaf(pq[0][e], pq[1][e], d2[e]);
            } else {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float p_sh = __shfl_xor_sync(0xffffffffu, pq[0][e], 2);
                    if (t < 2) d2[e] = fmaf(pq[0][e], p_sh, d2[e]);
                }
            }
            uint2* dst_s = reinterpret_cast<uint2*>(g_tl + (3 + m) * PQ_STR);
#pragma unroll
            for (int nt = 0; nt < NPT; ++nt) {
                const uint2 pk = make_uint2(pk_h2(pq[nt][0], pq[nt][1]), pk_h2(pq[nt][2], pq[nt][3]));
                if constexpr (NEED_SAVE) {
                    if constexpr (L1_GRAM) { if (nt >= 1) dst_s[(nt - 1) * 32 + lane] = pk; }
                    else if constexpr (C == 16) { if (nt >= 2) dst_s[(nt - 2) * 32 + lane] = pk; }
                    else                        { if (nt == 1) dst_s[lane] = pk; }
                    if constexpr (ANG_REPLAY == 0) PQ2_tc[(((size_t)tile_id * 5 + m) * NPT + nt) * 32 + lane] = pk;
                } else {
                    dst_s[nt * 32 + lane] = pk;
                }
            }
        }
        if constexpr (L1_GRAM) {
#pragma unroll
            for (int k = 0; k < 9; ++k) {
                g_tl[GRAM_OFF + 576 + (t * 9 + k) * 16 + g]     = gram_lo[k];
                g_tl[GRAM_OFF + 576 + (t * 9 + k) * 16 + g + 8] = gram_hi[k];
            }
        }
        if constexpr (TWO_L) {
            if (t == 0) {
                if (W.Cq == 1) {
                    if (ok_g)  send_q[(size_t)2 * ig  + 1] = make_uint4(pk_h2(qs_m[0][0], qs_m[1][0]), pk_h2(qs_m[2][0], qs_m[3][0]), pk_h2(qs_m[4][0], 0.0f), vs_g[2]);
                    if (ok_g8) send_q[(size_t)2 * ig8 + 1] = make_uint4(pk_h2(qs_m[0][1], qs_m[1][1]), pk_h2(qs_m[2][1], qs_m[3][1]), pk_h2(qs_m[4][1], 0.0f), vs_g8[2]);
                }
                if (W.b2r_use_qr) {
                    if (ok_g)  W.b2r_Qr[ig]  = make_uint4(pk_h2(qr_m[0][0], qr_m[1][0]), pk_h2(qr_m[2][0], qr_m[3][0]), pk_h2(qr_m[4][0], 0.0f), 0u);
                    if (ok_g8) W.b2r_Qr[ig8] = make_uint4(pk_h2(qr_m[0][1], qr_m[1][1]), pk_h2(qr_m[2][1], qr_m[3][1]), pk_h2(qr_m[4][1], 0.0f), 0u);
                }
            } else if (t == 1 && W.b2r_use_qr && W.Crq > 1) {
                if (ok_g)  W.b2r_Qr[(size_t)Np + ig]  = make_uint4(pk_h2(qs_m[0][0], qs_m[1][0]), pk_h2(qs_m[2][0], qs_m[3][0]), pk_h2(qs_m[4][0], 0.0f), 0u);
                if (ok_g8) W.b2r_Qr[(size_t)Np + ig8] = make_uint4(pk_h2(qs_m[0][1], qs_m[1][1]), pk_h2(qs_m[2][1], qs_m[3][1]), pk_h2(qs_m[4][1], 0.0f), 0u);
                if (W.Crq > 2) {
                    if (ok_g)  W.b2r_Qr[(size_t)2 * Np + ig]  = make_uint4(pk_h2(qr_m[0][0], qr_m[1][0]), pk_h2(qr_m[2][0], qr_m[3][0]), pk_h2(qr_m[4][0], 0.0f), 0u);
                    if (ok_g8) W.b2r_Qr[(size_t)2 * Np + ig8] = make_uint4(pk_h2(qr_m[0][1], qr_m[1][1]), pk_h2(qr_m[2][1], qr_m[3][1]), pk_h2(qr_m[4][1], 0.0f), 0u);
                }
            }
        }
        if constexpr (!L1_GRAM) {
            if constexpr (C == 16) {
#pragma unroll
                for (int e = 0; e < 4; ++e) { feat[2][e] = d1[e]; feat[3][e] = d2[e]; }
            } else {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float d2_hi = __shfl_xor_sync(0xffffffffu, d2[e], 2);
                    feat[1][e] = (t < 2) ? d1[e] : d2_hi;
                }
            }
        }

        // 2d. K3 in-lane contractions (reading PQ1/PQ2 from g_tl[0..7])
        auto rd_spq = [&](int slot, int nt, float (&v)[4]) {
            const int s_nt = NEED_SAVE ? (L1_GRAM ? (nt - 1) : ((C == 16) ? (nt - 2) : (nt - 1))) : nt;
            const uint2 u = reinterpret_cast<const uint2*>(g_tl + slot * PQ_STR)[s_nt * 32 + lane];
            unp_h2(u.x, v[0], v[1]); unp_h2(u.y, v[2], v[3]);
        };
        if constexpr (C == 16) {
            float p1[3][4], q1[3][4], r2[5][4], a2[5][4];
#pragma unroll
            for (int m = 0; m < 3; ++m) { rd_spq(m, L1_GRAM ? 1 : 2, p1[m]); rd_spq(m, L1_GRAM ? 2 : 3, q1[m]); }
#pragma unroll
            for (int m = 0; m < 5; ++m) { rd_spq(3 + m, L1_GRAM ? 1 : 2, r2[m]); rd_spq(3 + m, L1_GRAM ? 2 : 3, a2[m]); }
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float rv[5] = {r2[0][e], r2[1][e], r2[2][e], r2[3][e], r2[4][e]};
                float M[9]; ws_l2mat(rv, M);
                const float pp[3] = {p1[0][e], p1[1][e], p1[2][e]}, qq[3] = {q1[0][e], q1[1][e], q1[2][e]};
                feat[L1_GRAM ? 2 : 4][e] = pp[0]*(M[0]*qq[0]+M[1]*qq[1]+M[2]*qq[2]) +
                                           pp[1]*(M[3]*qq[0]+M[4]*qq[1]+M[5]*qq[2]) +
                                           pp[2]*(M[6]*qq[0]+M[7]*qq[1]+M[8]*qq[2]);
                const float av[5] = {a2[0][e], a2[1][e], a2[2][e], a2[3][e], a2[4][e]};
                float MA[9]; ws_l2mat(av, MA);
                float tr = 0.0f;
#pragma unroll
                for (int a_ = 0; a_ < 3; ++a_)
#pragma unroll
                    for (int b_ = 0; b_ < 3; ++b_) {
                        const float sq = MA[3*a_+0]*MA[0+b_] + MA[3*a_+1]*MA[3+b_] + MA[3*a_+2]*MA[6+b_];
                        tr = fmaf(sq, MA[3*b_+a_], tr);
                    }
                feat[L1_GRAM ? 3 : 5][e] = tr;
            }
        } else {
            float p1[3][4], q1[3][4], ra[5][4];
#pragma unroll
            for (int m = 0; m < 3; ++m) {
                rd_spq(m, 1, p1[m]);
#pragma unroll
                for (int e = 0; e < 4; ++e) q1[m][e] = __shfl_xor_sync(0xffffffffu, p1[m][e], 2);
            }
#pragma unroll
            for (int m = 0; m < 5; ++m) rd_spq(3 + m, 1, ra[m]);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                if (t < 2) {
                    const float rv[5] = {ra[0][e], ra[1][e], ra[2][e], ra[3][e], ra[4][e]};
                    float M[9]; ws_l2mat(rv, M);
                    const float pp[3] = {p1[0][e], p1[1][e], p1[2][e]}, qq[3] = {q1[0][e], q1[1][e], q1[2][e]};
                    feat[2][e] = pp[0]*(M[0]*qq[0]+M[1]*qq[1]+M[2]*qq[2]) +
                                 pp[1]*(M[3]*qq[0]+M[4]*qq[1]+M[5]*qq[2]) +
                                 pp[2]*(M[6]*qq[0]+M[7]*qq[1]+M[8]*qq[2]);
                } else {
                    const float av[5] = {ra[0][e], ra[1][e], ra[2][e], ra[3][e], ra[4][e]};
                    float MA[9]; ws_l2mat(av, MA);
                    float tr = 0.0f;
#pragma unroll
                    for (int a_ = 0; a_ < 3; ++a_)
#pragma unroll
                        for (int b_ = 0; b_ < 3; ++b_) {
                            const float sq = MA[3*a_+0]*MA[0+b_] + MA[3*a_+1]*MA[3+b_] + MA[3*a_+2]*MA[6+b_];
                            tr = fmaf(sq, MA[3*b_+a_], tr);
                        }
                    feat[2][e] = tr;
                }
            }
        }

        // 2e. W1 MLP: feat[0..DK*2-1] * W1 -> z[0..HT-1] -> SiLU -> E1, xm, Sd
        if constexpr (L1_GRAM) __syncwarp();
        float z[HT][4] = {}, zx[HT][4] = {};
#pragma unroll
        for (int ks = 0; ks < DK; ++ks) {
            uint32_t ah[4], al[4];
            if constexpr (L1_GRAM) {
                auto load_g8 = [&](int col0, float (&out)[4]) {
                    const int b = GRAM_OFF + (col0 - 16 + 2 * t) * 16;
                    out[0] = g_tl[b + g];      out[1] = g_tl[b + 16 + g];
                    out[2] = g_tl[b + g + 8];  out[3] = g_tl[b + 16 + g + 8];
                };
                if (ks == 0) {
                    ws_frag<PREC>(feat[0], feat[1], ah, al);
                } else if (ks < 5) {
                    float f_lo[4], f_hi[4];
                    load_g8(16 * ks, f_lo);
                    load_g8(16 * ks + 8, f_hi);
                    ws_frag<PREC>(f_lo, f_hi, ah, al);
                } else if (ks == 5) {
                    float f_lo[4];
                    load_g8(80, f_lo);
                    ws_frag<PREC>(f_lo, feat[2], ah, al);
                } else {
                    float z4[4] = {};
                    ws_frag<PREC>(feat[3], z4, ah, al);
                }
            } else {
                ws_frag<PREC>(feat[2 * ks], feat[2 * ks + 1], ah, al);
            }
#pragma unroll
            for (int nt = 0; nt < HT; ++nt)
                ws_mma_w<PREC>(z[nt], zx[nt], ah, al, ws_ldw<PREC>(W.tc_W1, ((size_t)ks * HT + nt) * 32 + lane));
        }
        float e_g = 0.0f, e_g8 = 0.0f;
        float xm_g[WX_M] = {}, xm_g8[WX_M] = {};
        float sd_r[HT][4];
#pragma unroll
        for (int nt = 0; nt < HT; ++nt) {
            const int h0 = 8 * nt + 2 * t, h1 = h0 + 1;
            const float al0 = sAl[h0], al1 = sAl[h1], u0 = sU1[h0], u1 = sU1[h1];
            float a_v[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float zv = ((PREC >= 2) ? fmaf(zx[nt][e], 1.0f / 2048.0f, z[nt][e]) : z[nt][e]) + ((e & 1) ? al1 : al0);
                const float sg = 1.0f / (1.0f + __expf(-zv)), a = zv * sg;
                a_v[e] = a;
                sd_r[nt][e] = sg + a * (1.0f - sg);
                if (e < 2) e_g  = fmaf(a, (e & 1) ? u1 : u0, e_g);
                else       e_g8 = fmaf(a, (e & 1) ? u1 : u0, e_g8);
                if constexpr (NEED_SAVE) {
                    const int hh = (e & 1) ? h1 : h0;
                    if constexpr (VAR_CM) {
#pragma unroll
                        for (int cm = 0; cm < 4; ++cm) {
                            if (cm < cm_n) {
                                const float wx = sWx[cm * H + hh];
                                if (e < 2) xm_g[cm]  = fmaf(a, wx, xm_g[cm]);
                                else       xm_g8[cm] = fmaf(a, wx, xm_g8[cm]);
                            }
                        }
                    } else {
#pragma unroll
                        for (int cm = 0; cm < WX_M; ++cm) {
                            const float wx = sWx[cm * H + hh];
                            if (e < 2) xm_g[cm]  = fmaf(a, wx, xm_g[cm]);
                            else       xm_g8[cm] = fmaf(a, wx, xm_g8[cm]);
                        }
                    }
                }
            }
            if constexpr (TWO_L) {
                const uint32_t ag = pk_h2(a_v[0], a_v[1]), ag8 = pk_h2(a_v[2], a_v[3]);
                const uint32_t g0 = __shfl_sync(0xffffffffu, ag,  (g << 2) | 0);
                const uint32_t g1 = __shfl_sync(0xffffffffu, ag,  (g << 2) | 1);
                const uint32_t g2 = __shfl_sync(0xffffffffu, ag,  (g << 2) | 2);
                const uint32_t g3 = __shfl_sync(0xffffffffu, ag,  (g << 2) | 3);
                const uint32_t h0u = __shfl_sync(0xffffffffu, ag8, (g << 2) | 0);
                const uint32_t h1u = __shfl_sync(0xffffffffu, ag8, (g << 2) | 1);
                const uint32_t h2u = __shfl_sync(0xffffffffu, ag8, (g << 2) | 2);
                const uint32_t h3u = __shfl_sync(0xffffffffu, ag8, (g << 2) | 3);
                if (t == 0 && ok_g)  Hh16[(size_t)nt * Np + ig]  = make_uint4(g0, g1, g2, g3);
                if (t == 1 && ok_g8) Hh16[(size_t)nt * Np + ig8] = make_uint4(h0u, h1u, h2u, h3u);
            }
            if constexpr (NEED_SAVE)
                Sd_tc[((size_t)tile_id * HT + nt) * 32 + lane] = make_uint2(pk_h2(sd_r[nt][0], sd_r[nt][1]), pk_h2(sd_r[nt][2], sd_r[nt][3]));
        }
        e_g  += __shfl_xor_sync(0xffffffffu, e_g,  1); e_g  += __shfl_xor_sync(0xffffffffu, e_g,  2);
        e_g8 += __shfl_xor_sync(0xffffffffu, e_g8, 1); e_g8 += __shfl_xor_sync(0xffffffffu, e_g8, 2);
        if constexpr (NEED_SAVE) {
            if constexpr (VAR_CM) {
#pragma unroll
                for (int cm = 0; cm < 4; ++cm) {
                    if (cm < cm_n) {
                        xm_g[cm]  += __shfl_xor_sync(0xffffffffu, xm_g[cm],  1); xm_g[cm]  += __shfl_xor_sync(0xffffffffu, xm_g[cm],  2);
                        xm_g8[cm] += __shfl_xor_sync(0xffffffffu, xm_g8[cm], 1); xm_g8[cm] += __shfl_xor_sync(0xffffffffu, xm_g8[cm], 2);
                    }
                }
            } else {
#pragma unroll
                for (int cm = 0; cm < WX_M; ++cm) {
                    xm_g[cm]  += __shfl_xor_sync(0xffffffffu, xm_g[cm],  1); xm_g[cm]  += __shfl_xor_sync(0xffffffffu, xm_g[cm],  2);
                    xm_g8[cm] += __shfl_xor_sync(0xffffffffu, xm_g8[cm], 1); xm_g8[cm] += __shfl_xor_sync(0xffffffffu, xm_g8[cm], 2);
                }
            }
            if (t == 0) {
                if (ok_g) {
                    Eml[ig] = W.scale * e_g;
                    if constexpr (TWO_L) {
                        ws_store_send(W, ig, pk_h2(xm_g[0] + sBx[0], xm_g[1] + sBx[1]),
                                      pk_h2(xm_g[2] + sBx[2], xm_g[3] + sBx[3]),
                                      vs_g[0], vs_g[1], vs_g[2], send_q, send_vz);
                    } else if constexpr (B2P_CM == 2 && B2P_CV == 1) {
                        if (b2p16_out) reinterpret_cast<uint2*>(b2p16_out + ig)[1] = make_uint2(pk_h2(xm_g[0] + sBx[0], xm_g[1] + sBx[1]), 0u);
                        else { xm_out[(size_t)ig * 2 + 0] = xm_g[0] + sBx[0]; xm_out[(size_t)ig * 2 + 1] = xm_g[1] + sBx[1]; }
                    } else {
#pragma unroll
                        for (int cm = 0; cm < 4; ++cm) if (cm < cm_n) xm_out[(size_t)ig * cm_n + cm] = xm_g[cm] + sBx[cm];
                    }
                }
                if (ok_g8) {
                    Eml[ig8] = W.scale * e_g8;
                    if constexpr (TWO_L) {
                        ws_store_send(W, ig8, pk_h2(xm_g8[0] + sBx[0], xm_g8[1] + sBx[1]),
                                      pk_h2(xm_g8[2] + sBx[2], xm_g8[3] + sBx[3]),
                                      vs_g8[0], vs_g8[1], vs_g8[2], send_q, send_vz);
                    } else if constexpr (B2P_CM == 2 && B2P_CV == 1) {
                        if (b2p16_out) reinterpret_cast<uint2*>(b2p16_out + ig8)[1] = make_uint2(pk_h2(xm_g8[0] + sBx[0], xm_g8[1] + sBx[1]), 0u);
                        else { xm_out[(size_t)ig8 * 2 + 0] = xm_g8[0] + sBx[0]; xm_out[(size_t)ig8 * 2 + 1] = xm_g8[1] + sBx[1]; }
                    } else {
#pragma unroll
                        for (int cm = 0; cm < 4; ++cm) if (cm < cm_n) xm_out[(size_t)ig8 * cm_n + cm] = xm_g8[cm] + sBx[cm];
                    }
                }
            }
        } else {
            if (t == 0) {
                if (ok_g) {
                    const float e1 = W.scale * e_g;
                    if (Eg_out) e_warp += __ldg(sw_in + ig) * e1 + __ldg(bez_in + ig) + sE0z;
                    else        Eml[ig] = e1;
                }
                if (ok_g8) {
                    const float e1 = W.scale * e_g8;
                    if (Eg_out) e_warp += __ldg(sw_in + ig8) * e1 + __ldg(bez_in + ig8) + sE0z;
                    else        Eml[ig8] = e1;
                }
            }

            // ---- 2f. 1L FUSED TENSOR-CORE BACKWARD (W1^T -> K2/K3 adj -> C1^T -> coalesced dG!) ----
            const float sc_g  = ok_g  ? (W.scale * __ldg(sw_in + ig))  : 0.0f;
            const float sc_g8 = ok_g8 ? (W.scale * __ldg(sw_in + ig8)) : 0.0f;
            float dz[HT][4];
#pragma unroll
            for (int nt = 0; nt < HT; ++nt) {
                const int h0 = 8 * nt + 2 * t, h1 = h0 + 1;
                const float u0 = sU1[h0], u1 = sU1[h1];
                dz[nt][0] = sc_g  * u0 * sd_r[nt][0]; dz[nt][1] = sc_g  * u1 * sd_r[nt][1];
                dz[nt][2] = sc_g8 * u0 * sd_r[nt][2]; dz[nt][3] = sc_g8 * u1 * sd_r[nt][3];
            }
            float df[DT][4] = {}, dfx[DT][4] = {};
#pragma unroll
            for (int ks = 0; ks < HK; ++ks) {
                uint32_t ah[4], al[4];
                ws_frag<PREC>(dz[2 * ks], dz[2 * ks + 1], ah, al);
#pragma unroll
                for (int nt = 0; nt < DT; ++nt)
                    ws_mma_w<PREC>(df[nt], dfx[nt], ah, al, ws_ldw<PREC>(W.tc_W1T, ((size_t)ks * DT + nt) * 32 + lane));
            }
            if constexpr (PREC >= 2) {
#pragma unroll
                for (int nt = 0; nt < DT; ++nt)
#pragma unroll
                    for (int e = 0; e < 4; ++e) df[nt][e] = fmaf(dfx[nt][e], 1.0f / 2048.0f, df[nt][e]);
            }

            float* sOut = g_tl + 8 * 256;  // dead 9th slice = 16x16 staging buffer!
            auto store_dg = [&](int lm, const float (&d0)[4], const float (&d1v)[4]) {
                sOut[g * 16 + 2 * t]     = d0[0];  sOut[g * 16 + 2 * t + 1]     = d0[1];
                sOut[(g+8) * 16 + 2 * t] = d0[2];  sOut[(g+8) * 16 + 2 * t + 1] = d0[3];
                if constexpr (HAS_HI) {
                    sOut[g * 16 + 8 + 2 * t]     = d1v[0]; sOut[g * 16 + 8 + 2 * t + 1]     = d1v[1];
                    sOut[(g+8) * 16 + 8 + 2 * t] = d1v[2]; sOut[(g+8) * 16 + 8 + 2 * t + 1] = d1v[3];
                }
                __syncwarp();
                const int a_w = lane >> 1, h_w = lane & 1, ia = atom_base + a_w;
                const bool ok_a = (ia < Np && orig_of[ia] >= 0);
                if constexpr (SP == 0) {
                    const float* p = sOut + a_w * 16 + h_w * 8;
                    if constexpr (DG_MODE == 0) {
                        dG_c0_f32[((size_t)ia * 9 + lm) * 4 + h_w * 2 + 0] = ok_a ? make_float4(p[0], p[1], p[2], p[3]) : make_float4(0,0,0,0);
                        dG_c0_f32[((size_t)ia * 9 + lm) * 4 + h_w * 2 + 1] = ok_a ? make_float4(p[4], p[5], p[6], p[7]) : make_float4(0,0,0,0);
                    } else {
                        dG_c0_16[((size_t)ia * 9 + lm) * 2 + h_w] = ok_a ?
                            make_uint4(pk_h2(p[0],p[1]), pk_h2(p[2],p[3]), pk_h2(p[4],p[5]), pk_h2(p[6],p[7])) : make_uint4(0,0,0,0);
                    }
                } else {
#pragma unroll
                    for (int f = 0; f < 2; ++f) {
                        const int fc = h_w * 2 + f;
                        if (fc >= FC_SLOTS) continue;
                        const float* q = sOut + a_w * 16 + fc * 4;
                        if constexpr (DG_F32) {
                            const float4 fv = ok_a ? make_float4(q[0], q[1], q[2], q[3]) : make_float4(0,0,0,0);
                            if (fc < SP_SLOTS) dG_sp_f32[((size_t)fc * Np + ia) * 9 + lm] = fv;
                            else               dG_c0_f32[(size_t)ia * 9 + lm] = fv;
                        } else {
                            const uint2 uv = ok_a ? make_uint2(pk_h2(q[0], q[1]), pk_h2(q[2], q[3])) : make_uint2(0u, 0u);
                            if constexpr (STAGE_DG) {
                                sDg[wid][fc][a_w][lm] = uv;
                            } else {
                                if (fc < SP_SLOTS) reinterpret_cast<uint2*>(dG_sp_16 + ((size_t)fc * Np + ia) * 5)[lm] = uv;
                                else               reinterpret_cast<uint2*>(dG_c0_16 + (size_t)ia * 5)[lm] = uv;
                            }
                        }
                    }
                }
                __syncwarp();
            };

            // lm = 0 -> C1_0^T
            auto red4_dgvx_ch = [&](int ch, int sl, float (&sg)[4], float (&sg8)[4]) {
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    sg[n]  += __shfl_xor_sync(0xffffffffu, sg[n],  1);
                    sg[n]  += __shfl_xor_sync(0xffffffffu, sg[n],  2);
                    sg8[n] += __shfl_xor_sync(0xffffffffu, sg8[n], 1);
                    sg8[n] += __shfl_xor_sync(0xffffffffu, sg8[n], 2);
                }
                if (t == 0) {
                    const bool is_s2 = (ch >= (int)W.l0vec_n);
                    const int st_f = is_s2 ? 9 : 12;
                    const int st_q = is_s2 ? 5 : 6;
                    if constexpr (DG_MODE == 0) {
                        float4* bf = W.dGvx_f + (size_t)ch * 12 * Np;
                        if (ok_g)  bf[(size_t)ig  * st_f + sl] = make_float4(sg[0],  sg[1],  sg[2],  sg[3]);
                        if (ok_g8) bf[(size_t)ig8 * st_f + sl] = make_float4(sg8[0], sg8[1], sg8[2], sg8[3]);
                    } else {
                        uint4* b16 = W.dGvx_16 + (size_t)ch * 6 * Np;
                        if (is_s2 && DG_MODE == 2) {
                            if (ok_g)  reinterpret_cast<uint2*>(b16 + (size_t)ig  * st_q)[sl] = make_uint2(pk_bf2(sg[0],  sg[1]),  pk_bf2(sg[2],  sg[3]));
                            if (ok_g8) reinterpret_cast<uint2*>(b16 + (size_t)ig8 * st_q)[sl] = make_uint2(pk_bf2(sg8[0], sg8[1]), pk_bf2(sg8[2], sg8[3]));
                        } else {
                            if (ok_g)  reinterpret_cast<uint2*>(b16 + (size_t)ig  * st_q)[sl] = make_uint2(pk_h2(sg[0],  sg[1]),  pk_h2(sg[2],  sg[3]));
                            if (ok_g8) reinterpret_cast<uint2*>(b16 + (size_t)ig8 * st_q)[sl] = make_uint2(pk_h2(sg8[0], sg8[1]), pk_h2(sg8[2], sg8[3]));
                        }
                    }
                }
            };
            {
                uint32_t ah[4], al[4];
                float z0[4] = {};
                if constexpr (C == 16) ws_frag<PREC>(df[0], df[1], ah, al);
                else                   ws_frag<PREC>(df[0], z0,    ah, al);
                float d0[4] = {}, d0x[4] = {}, d1v[4] = {}, d1x[4] = {};
                ws_mma_w<PREC>(d0,  d0x, ah, al, ws_ldw<PREC>(W.tc_C0T, ((size_t)zt * 2 + 0) * 32 + lane));
                if constexpr (HAS_HI)
                    ws_mma_w<PREC>(d1v, d1x, ah, al, ws_ldw<PREC>(W.tc_C0T, ((size_t)zt * 2 + 1) * 32 + lane));
                if constexpr (PREC >= 2) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        d0[e] = fmaf(d0x[e], 1.0f/2048.0f, d0[e]);
                        if constexpr (HAS_HI) d1v[e] = fmaf(d1x[e], 1.0f/2048.0f, d1v[e]);
                    }
                }
                store_dg(0, d0, d1v);
                if constexpr (C0 == 1 && !HAS_DIR) {
                    if (W.l0vec) {
                        const int n_ch = (int)W.l0vec_n + (int)W.l0s2_n;
                        for (int ch = 0; ch < n_ch; ++ch) {
                            float sg[4] = {}, sg8[4] = {};
                            const float* cv0 = W.C1v_0 + ((size_t)ch * W.S + zt) * 4 * C;
#pragma unroll
                            for (int nt = 0; nt < CT; ++nt) {
                                const int c0 = 8 * nt + 2 * t, c1 = c0 + 1;
#pragma unroll
                                for (int n = 0; n < 4; ++n) {
                                    const float w0 = __ldg(cv0 + n * C + c0), w1 = __ldg(cv0 + n * C + c1);
                                    sg[n]  = fmaf(df[nt][0], w0, fmaf(df[nt][1], w1, sg[n]));
                                    sg8[n] = fmaf(df[nt][2], w0, fmaf(df[nt][3], w1, sg8[n]));
                                }
                            }
                            red4_dgvx_ch(ch, 0, sg, sg8);
                        }
                    }
                }
            }

            // K3 adjoints computed in-lane and written back to dead K3 slots of g_tl[0..7]!
            auto wr_spq = [&](int slot, int nt, const float (&v)[4]) {
                reinterpret_cast<uint2*>(g_tl + slot * 256)[nt * 32 + lane] = make_uint2(pk_h2(v[0], v[1]), pk_h2(v[2], v[3]));
            };
            if constexpr (C == 16) {
                float p1[3][4], q1[3][4], r2[5][4], a2[5][4];
                float dp1[3][4], dq1[3][4], dr2[5][4], da2[5][4];
#pragma unroll
                for (int m = 0; m < 3; ++m) { rd_spq(m, 2, p1[m]); rd_spq(m, 3, q1[m]); }
#pragma unroll
                for (int m = 0; m < 5; ++m) { rd_spq(3 + m, 2, r2[m]); rd_spq(3 + m, 3, a2[m]); }
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float rv[5] = {r2[0][e], r2[1][e], r2[2][e], r2[3][e], r2[4][e]};
                    float M[9]; ws_l2mat(rv, M);
                    const float xb0 = df[4][e];
                    const float pp[3] = {p1[0][e], p1[1][e], p1[2][e]}, qq[3] = {q1[0][e], q1[1][e], q1[2][e]};
#pragma unroll
                    for (int a_ = 0; a_ < 3; ++a_) {
                        dp1[a_][e] = xb0 * (M[3*a_+0]*qq[0] + M[3*a_+1]*qq[1] + M[3*a_+2]*qq[2]);
                        dq1[a_][e] = xb0 * (M[0+a_]*pp[0]   + M[3+a_]*pp[1]   + M[6+a_]*pp[2]);
                    }
                    float dM[9];
#pragma unroll
                    for (int a_ = 0; a_ < 3; ++a_)
#pragma unroll
                        for (int b_ = 0; b_ < 3; ++b_) dM[3*a_+b_] = xb0 * pp[a_] * qq[b_];
                    float dr5[5]; ws_l2mat_adj(dM, dr5);
                    const float av[5] = {a2[0][e], a2[1][e], a2[2][e], a2[3][e], a2[4][e]};
                    float MA[9], dMA[9]; ws_l2mat(av, MA);
                    const float xb1 = 3.0f * df[5][e];
#pragma unroll
                    for (int a_ = 0; a_ < 3; ++a_)
#pragma unroll
                        for (int b_ = 0; b_ < 3; ++b_)
                            dMA[3*a_+b_] = xb1 * (MA[3*a_+0]*MA[0+b_] + MA[3*a_+1]*MA[3+b_] + MA[3*a_+2]*MA[6+b_]);
                    float da5[5]; ws_l2mat_adj(dMA, da5);
#pragma unroll
                    for (int m = 0; m < 5; ++m) { dr2[m][e] = dr5[m]; da2[m][e] = da5[m]; }
                }
#pragma unroll
                for (int m = 0; m < 3; ++m) { wr_spq(m, 2, dp1[m]); wr_spq(m, 3, dq1[m]); }
#pragma unroll
                for (int m = 0; m < 5; ++m) { wr_spq(3 + m, 2, dr2[m]); wr_spq(3 + m, 3, da2[m]); }
            } else {
                float p1[3][4], q1[3][4], ra[5][4];
                float dp1[3][4] = {}, dq1_loc[3][4] = {}, dra[5][4] = {};
#pragma unroll
                for (int m = 0; m < 3; ++m) {
                    rd_spq(m, 1, p1[m]);
#pragma unroll
                    for (int e = 0; e < 4; ++e) q1[m][e] = __shfl_xor_sync(0xffffffffu, p1[m][e], 2);
                }
#pragma unroll
                for (int m = 0; m < 5; ++m) rd_spq(3 + m, 1, ra[m]);
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    if (t < 2) {
                        const float rv[5] = {ra[0][e], ra[1][e], ra[2][e], ra[3][e], ra[4][e]};
                        float M[9]; ws_l2mat(rv, M);
                        const float xb0 = df[2][e];
                        const float pp[3] = {p1[0][e], p1[1][e], p1[2][e]}, qq[3] = {q1[0][e], q1[1][e], q1[2][e]};
#pragma unroll
                        for (int a_ = 0; a_ < 3; ++a_) {
                            dp1[a_][e]     = xb0 * (M[3*a_+0]*qq[0] + M[3*a_+1]*qq[1] + M[3*a_+2]*qq[2]);
                            dq1_loc[a_][e] = xb0 * (M[0+a_]*pp[0]   + M[3+a_]*pp[1]   + M[6+a_]*pp[2]);
                        }
                        float dM[9];
#pragma unroll
                        for (int a_ = 0; a_ < 3; ++a_)
#pragma unroll
                            for (int b_ = 0; b_ < 3; ++b_) dM[3*a_+b_] = xb0 * pp[a_] * qq[b_];
                        float dr5[5]; ws_l2mat_adj(dM, dr5);
#pragma unroll
                        for (int m = 0; m < 5; ++m) dra[m][e] = dr5[m];
                    } else {
                        const float av[5] = {ra[0][e], ra[1][e], ra[2][e], ra[3][e], ra[4][e]};
                        float MA[9], dMA[9]; ws_l2mat(av, MA);
                        const float xb1 = 3.0f * df[2][e];
#pragma unroll
                        for (int a_ = 0; a_ < 3; ++a_)
#pragma unroll
                            for (int b_ = 0; b_ < 3; ++b_)
                                dMA[3*a_+b_] = xb1 * (MA[3*a_+0]*MA[0+b_] + MA[3*a_+1]*MA[3+b_] + MA[3*a_+2]*MA[6+b_]);
                        float da5[5]; ws_l2mat_adj(dMA, da5);
#pragma unroll
                        for (int m = 0; m < 5; ++m) dra[m][e] = da5[m];
                    }
                }
#pragma unroll
                for (int m = 0; m < 3; ++m) {
                    float outm[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float dq_hi = __shfl_xor_sync(0xffffffffu, dq1_loc[m][e], 2);
                        outm[e] = (t < 2) ? dp1[m][e] : dq_hi;
                    }
                    wr_spq(m, 1, outm);
                }
#pragma unroll
                for (int m = 0; m < 5; ++m) wr_spq(3 + m, 1, dra[m]);
            }

            // lm = 1..3 -> C1F_1^T
            float df1_l[4], df2_l[4];
            if constexpr (C == 16) {
#pragma unroll
                for (int e = 0; e < 4; ++e) { df1_l[e] = df[2][e]; df2_l[e] = df[3][e]; }
            } else {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float sh = __shfl_xor_sync(0xffffffffu, df[1][e], 2);
                    df1_l[e] = (t < 2) ? df[1][e] : sh;
                    df2_l[e] = (t >= 2) ? df[1][e] : sh;
                }
            }
            for (int m = 0; m < 3; ++m) {
                float d0[4] = {}, d0x[4] = {}, d1v[4] = {}, d1x[4] = {};
                if constexpr (C == 16) {
                    float p0[4], q0[4], p3[4], q3[4];
                    rd_spq(m, 0, p0); rd_spq(m, 1, q0); rd_spq(m, 2, p3); rd_spq(m, 3, q3);
                    float dp0[4], dq0[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) { dp0[e] = df1_l[e] * q0[e]; dq0[e] = df1_l[e] * p0[e]; }
                    uint32_t ah[4], al[4];
                    ws_frag<PREC>(dp0, dq0, ah, al);
                    ws_mma_w<PREC>(d0,  d0x, ah, al, ws_ldw<PREC>(W.tc_C1T, ((size_t)zt * 4 + 0) * 32 + lane));
                    if constexpr (HAS_HI) ws_mma_w<PREC>(d1v, d1x, ah, al, ws_ldw<PREC>(W.tc_C1T, ((size_t)zt * 4 + 1) * 32 + lane));
                    ws_frag<PREC>(p3, q3, ah, al);
                    ws_mma_w<PREC>(d0,  d0x, ah, al, ws_ldw<PREC>(W.tc_C1T, ((size_t)zt * 4 + 2) * 32 + lane));
                    if constexpr (HAS_HI) ws_mma_w<PREC>(d1v, d1x, ah, al, ws_ldw<PREC>(W.tc_C1T, ((size_t)zt * 4 + 3) * 32 + lane));
                    if constexpr (C0 == 1 && !HAS_DIR) {
                        if (W.l0vec) {
                            const int c0 = 2 * t, c1 = c0 + 1;
                            for (int v = 0; v < (int)W.l0vec_n; ++v) {
                                const float* cv1 = W.C1vF_1 + ((size_t)v * W.S + zt) * 8 * NP1;
                                for (int blk = 0; blk < 2; ++blk) {
                                    float sg[4] = {}, sg8[4] = {};
#pragma unroll
                                    for (int n = 0; n < 4; ++n) {
                                        const float* rw = cv1 + (blk * 4 + n) * NP1;
                                        sg[n]  = fmaf(dp0[0], __ldg(rw + 0  + c0), fmaf(dp0[1], __ldg(rw + 0  + c1),
                                                 fmaf(dq0[0], __ldg(rw + 8  + c0), fmaf(dq0[1], __ldg(rw + 8  + c1),
                                                 fmaf(p3[0],  __ldg(rw + 16 + c0), fmaf(p3[1],  __ldg(rw + 16 + c1),
                                                 fmaf(q3[0],  __ldg(rw + 24 + c0), q3[1] * __ldg(rw + 24 + c1))))))));
                                        sg8[n] = fmaf(dp0[2], __ldg(rw + 0  + c0), fmaf(dp0[3], __ldg(rw + 0  + c1),
                                                 fmaf(dq0[2], __ldg(rw + 8  + c0), fmaf(dq0[3], __ldg(rw + 8  + c1),
                                                 fmaf(p3[2],  __ldg(rw + 16 + c0), fmaf(p3[3],  __ldg(rw + 16 + c1),
                                                 fmaf(q3[2],  __ldg(rw + 24 + c0), q3[3] * __ldg(rw + 24 + c1))))))));
                                    }
                                    red4_dgvx_ch(v, (blk == 0 ? 1 : 4) + m, sg, sg8);
                                }
                            }
                            if (W.l0s2_n) {
                                const float* cs1 = W.C1vF_1 + ((size_t)W.l0vec_n * W.S * 8 + (size_t)zt * 4) * NP1;
                                float sg[4] = {}, sg8[4] = {};
#pragma unroll
                                for (int n = 0; n < 4; ++n) {
                                    const float* rw = cs1 + n * NP1;
                                    sg[n]  = fmaf(dp0[0], __ldg(rw + 0  + c0), fmaf(dp0[1], __ldg(rw + 0  + c1),
                                             fmaf(dq0[0], __ldg(rw + 8  + c0), fmaf(dq0[1], __ldg(rw + 8  + c1),
                                             fmaf(p3[0],  __ldg(rw + 16 + c0), fmaf(p3[1],  __ldg(rw + 16 + c1),
                                             fmaf(q3[0],  __ldg(rw + 24 + c0), q3[1] * __ldg(rw + 24 + c1))))))));
                                    sg8[n] = fmaf(dp0[2], __ldg(rw + 0  + c0), fmaf(dp0[3], __ldg(rw + 0  + c1),
                                             fmaf(dq0[2], __ldg(rw + 8  + c0), fmaf(dq0[3], __ldg(rw + 8  + c1),
                                             fmaf(p3[2],  __ldg(rw + 16 + c0), fmaf(p3[3],  __ldg(rw + 16 + c1),
                                             fmaf(q3[2],  __ldg(rw + 24 + c0), q3[3] * __ldg(rw + 24 + c1))))))));
                                }
                                red4_dgvx_ch((int)W.l0vec_n, 1 + m, sg, sg8);
                            }
                        }
                    }
                } else {
                    float pq0[4], pq1[4], dpq0[4];
                    rd_spq(m, 0, pq0); rd_spq(m, 1, pq1);
#pragma unroll
                    for (int e = 0; e < 4; ++e) dpq0[e] = df1_l[e] * __shfl_xor_sync(0xffffffffu, pq0[e], 2);
                    uint32_t ah[4], al[4];
                    ws_frag<PREC>(dpq0, pq1, ah, al);
                    ws_mma_w<PREC>(d0,  d0x, ah, al, ws_ldw<PREC>(W.tc_C1T, ((size_t)zt * 2 + 0) * 32 + lane));
                    if constexpr (HAS_HI) ws_mma_w<PREC>(d1v, d1x, ah, al, ws_ldw<PREC>(W.tc_C1T, ((size_t)zt * 2 + 1) * 32 + lane));
                    if constexpr (C0 == 1 && !HAS_DIR) {
                        if (W.l0vec) {
                            const int c0 = 2 * t, c1 = c0 + 1;
                            for (int v = 0; v < (int)W.l0vec_n; ++v) {
                                const float* cv1 = W.C1vF_1 + ((size_t)v * W.S + zt) * 8 * NP1;
                                for (int blk = 0; blk < 2; ++blk) {
                                    float sg[4] = {}, sg8[4] = {};
#pragma unroll
                                    for (int n = 0; n < 4; ++n) {
                                        const float* rw = cv1 + (blk * 4 + n) * NP1;
                                        sg[n]  = fmaf(dpq0[0], __ldg(rw + 0 + c0), fmaf(dpq0[1], __ldg(rw + 0 + c1),
                                                 fmaf(pq1[0],  __ldg(rw + 8 + c0), pq1[1] * __ldg(rw + 8 + c1))));
                                        sg8[n] = fmaf(dpq0[2], __ldg(rw + 0 + c0), fmaf(dpq0[3], __ldg(rw + 0 + c1),
                                                 fmaf(pq1[2],  __ldg(rw + 8 + c0), pq1[3] * __ldg(rw + 8 + c1))));
                                    }
                                    red4_dgvx_ch(v, (blk == 0 ? 1 : 4) + m, sg, sg8);
                                }
                            }
                            if (W.l0s2_n) {
                                const float* cs1 = W.C1vF_1 + ((size_t)W.l0vec_n * W.S * 8 + (size_t)zt * 4) * NP1;
                                float sg[4] = {}, sg8[4] = {};
#pragma unroll
                                for (int n = 0; n < 4; ++n) {
                                    const float* rw = cs1 + n * NP1;
                                    sg[n]  = fmaf(dpq0[0], __ldg(rw + 0 + c0), fmaf(dpq0[1], __ldg(rw + 0 + c1),
                                             fmaf(pq1[0],  __ldg(rw + 8 + c0), pq1[1] * __ldg(rw + 8 + c1))));
                                    sg8[n] = fmaf(dpq0[2], __ldg(rw + 0 + c0), fmaf(dpq0[3], __ldg(rw + 0 + c1),
                                             fmaf(pq1[2],  __ldg(rw + 8 + c0), pq1[3] * __ldg(rw + 8 + c1))));
                                }
                                red4_dgvx_ch((int)W.l0vec_n, 1 + m, sg, sg8);
                            }
                        }
                    }
                }
                if constexpr (PREC >= 2) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        d0[e] = fmaf(d0x[e], 1.0f/2048.0f, d0[e]);
                        if constexpr (HAS_HI) d1v[e] = fmaf(d1x[e], 1.0f/2048.0f, d1v[e]);
                    }
                }
                store_dg(1 + m, d0, d1v);
            }

            // lm = 4..8 -> C1F_2^T
            for (int m = 0; m < 5; ++m) {
                float d0[4] = {}, d0x[4] = {}, d1v[4] = {}, d1x[4] = {};
                if constexpr (C == 16) {
                    float p0[4], q0[4], r3[4], a3[4];
                    rd_spq(3 + m, 0, p0); rd_spq(3 + m, 1, q0); rd_spq(3 + m, 2, r3); rd_spq(3 + m, 3, a3);
                    float dp0[4], dq0[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) { dp0[e] = df2_l[e] * q0[e]; dq0[e] = df2_l[e] * p0[e]; }
                    uint32_t ah[4], al[4];
                    ws_frag<PREC>(dp0, dq0, ah, al);
                    ws_mma_w<PREC>(d0,  d0x, ah, al, ws_ldw<PREC>(W.tc_C2T, ((size_t)zt * 4 + 0) * 32 + lane));
                    if constexpr (HAS_HI) ws_mma_w<PREC>(d1v, d1x, ah, al, ws_ldw<PREC>(W.tc_C2T, ((size_t)zt * 4 + 1) * 32 + lane));
                    ws_frag<PREC>(r3, a3, ah, al);
                    ws_mma_w<PREC>(d0,  d0x, ah, al, ws_ldw<PREC>(W.tc_C2T, ((size_t)zt * 4 + 2) * 32 + lane));
                    if constexpr (HAS_HI) ws_mma_w<PREC>(d1v, d1x, ah, al, ws_ldw<PREC>(W.tc_C2T, ((size_t)zt * 4 + 3) * 32 + lane));
                    if constexpr (C0 == 1 && !HAS_DIR) {
                        if (W.l0vec) {
                            const int n_ch = (int)W.l0vec_n + (int)W.l0s2_n;
                            const int c0 = 2 * t, c1 = c0 + 1;
                            for (int ch = 0; ch < n_ch; ++ch) {
                                const float* cv2 = W.C1vF_2 + ((size_t)ch * W.S + zt) * 4 * NP1;
                                float sg[4] = {}, sg8[4] = {};
#pragma unroll
                                for (int n = 0; n < 4; ++n) {
                                    const float* rw = cv2 + n * NP1;
                                    sg[n]  = fmaf(dp0[0], __ldg(rw + 0  + c0), fmaf(dp0[1], __ldg(rw + 0  + c1),
                                             fmaf(dq0[0], __ldg(rw + 8  + c0), fmaf(dq0[1], __ldg(rw + 8  + c1),
                                             fmaf(r3[0],  __ldg(rw + 16 + c0), fmaf(r3[1],  __ldg(rw + 16 + c1),
                                             fmaf(a3[0],  __ldg(rw + 24 + c0), a3[1] * __ldg(rw + 24 + c1))))))));
                                    sg8[n] = fmaf(dp0[2], __ldg(rw + 0  + c0), fmaf(dp0[3], __ldg(rw + 0  + c1),
                                             fmaf(dq0[2], __ldg(rw + 8  + c0), fmaf(dq0[3], __ldg(rw + 8  + c1),
                                             fmaf(r3[2],  __ldg(rw + 16 + c0), fmaf(r3[3],  __ldg(rw + 16 + c1),
                                             fmaf(a3[2],  __ldg(rw + 24 + c0), a3[3] * __ldg(rw + 24 + c1))))))));
                                }
                                red4_dgvx_ch(ch, (ch < (int)W.l0vec_n) ? (7 + m) : (4 + m), sg, sg8);
                            }
                        }
                    }
                } else {
                    float pq0[4], pq1[4], dpq0[4];
                    rd_spq(3 + m, 0, pq0); rd_spq(3 + m, 1, pq1);
#pragma unroll
                    for (int e = 0; e < 4; ++e) dpq0[e] = df2_l[e] * __shfl_xor_sync(0xffffffffu, pq0[e], 2);
                    uint32_t ah[4], al[4];
                    ws_frag<PREC>(dpq0, pq1, ah, al);
                    ws_mma_w<PREC>(d0,  d0x, ah, al, ws_ldw<PREC>(W.tc_C2T, ((size_t)zt * 2 + 0) * 32 + lane));
                    if constexpr (HAS_HI) ws_mma_w<PREC>(d1v, d1x, ah, al, ws_ldw<PREC>(W.tc_C2T, ((size_t)zt * 2 + 1) * 32 + lane));
                    if constexpr (C0 == 1 && !HAS_DIR) {
                        if (W.l0vec) {
                            const int n_ch = (int)W.l0vec_n + (int)W.l0s2_n;
                            const int c0 = 2 * t, c1 = c0 + 1;
                            for (int ch = 0; ch < n_ch; ++ch) {
                                const float* cv2 = W.C1vF_2 + ((size_t)ch * W.S + zt) * 4 * NP1;
                                float sg[4] = {}, sg8[4] = {};
#pragma unroll
                                for (int n = 0; n < 4; ++n) {
                                    const float* rw = cv2 + n * NP1;
                                    sg[n]  = fmaf(dpq0[0], __ldg(rw + 0 + c0), fmaf(dpq0[1], __ldg(rw + 0 + c1),
                                             fmaf(pq1[0],  __ldg(rw + 8 + c0), pq1[1] * __ldg(rw + 8 + c1))));
                                    sg8[n] = fmaf(dpq0[2], __ldg(rw + 0 + c0), fmaf(dpq0[3], __ldg(rw + 0 + c1),
                                             fmaf(pq1[2],  __ldg(rw + 8 + c0), pq1[3] * __ldg(rw + 8 + c1))));
                                }
                                red4_dgvx_ch(ch, (ch < (int)W.l0vec_n) ? (7 + m) : (4 + m), sg, sg8);
                            }
                        }
                    }
                }
                if constexpr (PREC >= 2) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        d0[e] = fmaf(d0x[e], 1.0f/2048.0f, d0[e]);
                        if constexpr (HAS_HI) d1v[e] = fmaf(d1x[e], 1.0f/2048.0f, d1v[e]);
                    }
                }
                store_dg(4 + m, d0, d1v);
            }
            if constexpr (STAGE_DG) {
#pragma unroll
                for (int fc = 0; fc < FC_SLOTS; ++fc) {
                    for (int idx = lane; idx < 80; idx += 32) {
                        const int a_w = idx / 5, p5 = idx - a_w * 5;
                        const uint2 u0 = sDg[wid][fc][a_w][2 * p5];
                        const uint2 u1 = (p5 < 4) ? sDg[wid][fc][a_w][2 * p5 + 1] : make_uint2(0u, 0u);
                        const uint4 v4 = make_uint4(u0.x, u0.y, u1.x, u1.y);
                        if (fc < SP_SLOTS) dG_sp_16[((size_t)fc * Np + atom_base) * 5 + idx] = v4;
                        else               dG_c0_16[(size_t)atom_base * 5 + idx] = v4;
                    }
                }
                __syncwarp();
            }
        }
        if constexpr (HALF_TILE) __syncwarp();
    }

    if constexpr (!NEED_SAVE) {
        if (Eg_out) {
            for (int off = 16; off > 0; off >>= 1) e_warp += __shfl_down_sync(0xffffffffu, e_warp, off);
            __shared__ float sEg[2];
            if (lane == 0) sEg[wid] = e_warp;
            __syncthreads();
            if (tid == 0) atomicAdd(Eg_out, sEg[0] + sEg[1]);
        }
    }
}

// Zero-SMEM L1_GRAM specialization of k_ws_l1_dG_tc_l2:
// Eliminates sDfGram[4][72][16] (18 KB) via on-demand W1^T + warp-shuffle symmetric Gram adjoint.
template <int C, int K2, int K3, int H, int SP, int C0, int DG_MODE, int NB, bool HAS_EXT>
WS_DEV void ws_l1_dG_tc_l2_gram(
    int Np, const int* __restrict__ blk_z, const int* __restrict__ orig_of,
    const uint2* __restrict__ Sd_tc, const uint2* __restrict__ PQ1_tc, const uint2* __restrict__ PQ2_tc,
    const uint4* __restrict__ dHh16, const uint4* __restrict__ dSend_q, const uint32_t* __restrict__ dSend_vz, const uint4* __restrict__ dVr16,
    WsWeights W,
    float4* __restrict__ dG_sp_f32, uint4* __restrict__ dG_sp_16,
    float4* __restrict__ dG_c0_f32, uint4* __restrict__ dG_c0_16) {
    static_assert(C == 16 && K2 == 8 && K3 == 8 && H == 32 && SP > 0, "L1_GRAM requires C=16,K2=8,K3=8,H=32,SP>0");
    constexpr int PREC = (DG_MODE == 0) ? 3 : ((DG_MODE == 2) ? 2 : 1);
    constexpr int SNc = (SP + C0) * NB;
    constexpr int SP_SLOTS = SP * (NB / 4);
    constexpr int FC_SLOTS = (SP + C0) * (NB / 4);
    constexpr bool HAS_HI = (SP == 0) || (SNc > 8);
    constexpr bool DG_F32 = (DG_MODE == 0);
    constexpr bool DG_I16 = (SP > 0 && DG_MODE == 2 && NB == 8);
    constexpr bool STAGE_DG = (SP > 0 && !DG_F32 && !DG_I16);
    constexpr bool STAGE_DG_F32 = (SP > 0 && ((DG_F32 && NB == 8) || DG_I16));
    constexpr bool PACK_F16 = (PREC == 1 && C0 == 0);
    constexpr int NP1 = K2 + 2 * K3;
    constexpr int DIN = C + K2 * (K2 + 1) + 2 * K3;
    constexpr int NPT = NP1 / 8, DT = DIN / 8, HT = H / 8, HK = H / 16;

    __shared__ float sWx[4 * H], sC1V[16 * 4];
    __shared__ float sC1Vr2[HAS_EXT ? 32 : 1], sC1Q[HAS_EXT ? 16 : 1], sC1Qr[HAS_EXT ? 16 : 1], sC1Qr2[HAS_EXT ? 32 : 1];
    __shared__ float sC1Ev[HAS_EXT ? 64 : 1], sC1Eq[HAS_EXT ? 32 : 1];
    __shared__ float sOut[4][256];
    __shared__ uint2 sDg[STAGE_DG ? 4 : 1][STAGE_DG ? FC_SLOTS : 1][STAGE_DG ? 16 : 1][STAGE_DG ? 8 : 1];
    __shared__ float4 sDg_f32[STAGE_DG_F32 ? 4 : 1][STAGE_DG_F32 ? FC_SLOTS : 1][STAGE_DG_F32 ? 16 : 1][STAGE_DG_F32 ? 4 : 1];
    __shared__ float sDgScale[DG_I16 ? 4 : 1][DG_I16 ? FC_SLOTS : 1][DG_I16 ? 16 : 1];

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int zt = blk_z[blockIdx.x >> 1];
    sWx[tid] = W.Wx[tid];
    if (tid < 64) {
        const int q = tid >> 4, sn = tid & 15;
        sC1V[tid] = (sn < SNc) ? W.C1V[((size_t)zt * SNc + sn) * 4 + q] : 0.0f;
    }
    if constexpr (HAS_EXT) {
        if ((!W.b2r || W.b2r_vr) && W.Crv > 2 && tid < 32) {
            const int q = tid >> 4, sn = tid & 15;
            sC1Vr2[tid] = (sn < SNc) ? W.C1Vr2[((size_t)zt * SNc + sn) * 2 + q] : 0.0f;
        }
        if (W.Cq == 1 && tid < 16)
            sC1Q[tid] = (tid < SNc) ? W.C1Q[(size_t)zt * SNc + tid] : 0.0f;
        if (W.b2r_use_qr && tid < 16)
            sC1Qr[tid] = (tid < SNc) ? W.C1Qr[(size_t)zt * SNc + tid] : 0.0f;
        if (W.b2r_use_qr && W.Crq > 1 && tid < 32) {
            const int q = tid >> 4, sn = tid & 15;
            sC1Qr2[tid] = (sn < SNc) ? W.C1Qr2[((size_t)zt * SNc + sn) * 2 + q] : 0.0f;
        }
        if (W.l1_eqgate) {
            if (tid < 64) {
                const int q = tid >> 4, sn = tid & 15;
                sC1Ev[tid] = (sn < SNc) ? W.C1Ev[((size_t)zt * SNc + sn) * 4 + q] : 0.0f;
            }
            if (tid < 32) {
                const int q = tid >> 4, sn = tid & 15;
                sC1Eq[tid] = (sn < SNc) ? W.C1Eq[((size_t)zt * SNc + sn) * 2 + q] : 0.0f;
            }
        }
    }
    __syncthreads();

    const int atom_base = blockIdx.x * 64 + wid * 16;
    const int tile_id = atom_base >> 4;
    const int g = lane >> 2, t = lane & 3;
    const int ig = atom_base + g, ig8 = atom_base + g + 8;
    const bool ok_g  = (ig  < Np && orig_of[ig]  >= 0);
    const bool ok_g8 = (ig8 < Np && orig_of[ig8] >= 0);

    float dsm_g[4] = {}, dsm_g8[4] = {};
    if (ok_g) {
        const uint4 dsq = __ldg(dSend_q + ig);
        unp_h2(dsq.x, dsm_g[0], dsm_g[1]); unp_h2(dsq.y, dsm_g[2], dsm_g[3]);
    }
    if (ok_g8) {
        const uint4 dsq = __ldg(dSend_q + ig8);
        unp_h2(dsq.x, dsm_g8[0], dsm_g8[1]); unp_h2(dsq.y, dsm_g8[2], dsm_g8[3]);
    }

    uint32_t dz_h[HK][4];
    uint32_t dz_l[PREC >= 2 ? HK : 1][4];
    {
        float dz[HT][4];
#pragma unroll
        for (int nt = 0; nt < HT; ++nt) {
            const uint2 su = __ldg(Sd_tc + ((size_t)tile_id * HT + nt) * 32 + lane);
            float sd[4]; unp_h2(su.x, sd[0], sd[1]); unp_h2(su.y, sd[2], sd[3]);
            const int h0 = 8 * nt + 2 * t, h1 = h0 + 1;
            float dh0 = 0.0f, dh1 = 0.0f, dh2 = 0.0f, dh3 = 0.0f;
            if (ok_g)  unp_h2(__ldg(reinterpret_cast<const uint32_t*>(dHh16 + (size_t)nt * Np + ig)  + t), dh0, dh1);
            if (ok_g8) unp_h2(__ldg(reinterpret_cast<const uint32_t*>(dHh16 + (size_t)nt * Np + ig8) + t), dh2, dh3);
#pragma unroll
            for (int cm = 0; cm < 4; ++cm) {
                const float wx0 = sWx[cm * H + h0], wx1 = sWx[cm * H + h1];
                dh0 = fmaf(dsm_g[cm],  wx0, dh0); dh1 = fmaf(dsm_g[cm],  wx1, dh1);
                dh2 = fmaf(dsm_g8[cm], wx0, dh2); dh3 = fmaf(dsm_g8[cm], wx1, dh3);
            }
            dz[nt][0] = dh0 * sd[0]; dz[nt][1] = dh1 * sd[1];
            dz[nt][2] = dh2 * sd[2]; dz[nt][3] = dh3 * sd[3];
        }
#pragma unroll
        for (int ks = 0; ks < HK; ++ks) {
            uint32_t al_tmp[4];
            ws_frag<PREC>(dz[2 * ks], dz[2 * ks + 1], dz_h[ks], al_tmp);
            if constexpr (PREC >= 2) {
#pragma unroll
                for (int e = 0; e < 4; ++e) dz_l[ks][e] = al_tmp[e];
            }
        }
    }

    auto w1t_nt = [&](int nt, float (&dv)[4]) {
        float dvx[4] = {};
        dv[0] = dv[1] = dv[2] = dv[3] = 0.0f;
#pragma unroll
        for (int ks = 0; ks < HK; ++ks) {
            uint32_t al_z[4] = {};
            if constexpr (PREC >= 2) {
#pragma unroll
                for (int e = 0; e < 4; ++e) al_z[e] = dz_l[ks][e];
            }
            ws_mma_w<PREC>(dv, dvx, dz_h[ks], al_z, ws_ldw<PREC>(W.tc_W1T, ((size_t)ks * DT + nt) * 32 + lane));
        }
        if constexpr (PREC >= 2) {
#pragma unroll
            for (int e = 0; e < 4; ++e) dv[e] = fmaf(dvx[e], 1.0f / 2048.0f, dv[e]);
        }
    };
    auto rd_pq1 = [&](int m, int nt, float (&v)[4]) {
        const uint2 u = __ldg(PQ1_tc + (((size_t)tile_id * 3 + m) * NPT + nt) * 32 + lane);
        unp_h2(u.x, v[0], v[1]); unp_h2(u.y, v[2], v[3]);
    };
    auto rd_pq2 = [&](int m, int nt, float (&v)[4]) {
        const uint2 u = __ldg(PQ2_tc + (((size_t)tile_id * 5 + m) * NPT + nt) * 32 + lane);
        unp_h2(u.x, v[0], v[1]); unp_h2(u.y, v[2], v[3]);
    };

    float* so = sOut[wid];
    auto store_dg = [&](int lm, const float (&d0)[4], const float (&d1v)[4]) {
        so[g * 16 + 2 * t]     = d0[0];  so[g * 16 + 2 * t + 1]     = d0[1];
        so[(g+8) * 16 + 2 * t] = d0[2];  so[(g+8) * 16 + 2 * t + 1] = d0[3];
        if constexpr (HAS_HI) {
            so[g * 16 + 8 + 2 * t]     = d1v[0]; so[g * 16 + 8 + 2 * t + 1]     = d1v[1];
            so[(g+8) * 16 + 8 + 2 * t] = d1v[2]; so[(g+8) * 16 + 8 + 2 * t + 1] = d1v[3];
        }
        __syncwarp();
        const int a_w = lane >> 1, h_w = lane & 1, ia = atom_base + a_w;
        const bool ok_a = (ia < Np && orig_of[ia] >= 0);
#pragma unroll
        for (int f = 0; f < 2; ++f) {
            const int fc = h_w * 2 + f;
            if (fc >= FC_SLOTS) continue;
            const float* q = so + a_w * 16 + fc * 4;
            if constexpr (DG_F32 || DG_I16) {
                const float4 fv = ok_a ? make_float4(q[0], q[1], q[2], q[3]) : make_float4(0,0,0,0);
                if constexpr (DG_I16) {
                    if (lm < 8) sDg_f32[wid][fc][a_w][lm & 3] = fv;
                } else if constexpr (STAGE_DG_F32) {
                    if (lm < 8) {
                        sDg_f32[wid][fc][a_w][lm & 3] = fv;
                    } else {
                        if (fc < SP_SLOTS) dG_sp_f32[((size_t)fc * Np + ia) * 9 + 8] = fv;
                        else               dG_c0_f32[(size_t)ia * 9 + 8] = fv;
                    }
                } else {
                    if (fc < SP_SLOTS) dG_sp_f32[((size_t)fc * Np + ia) * 9 + lm] = fv;
                    else               dG_c0_f32[(size_t)ia * 9 + lm] = fv;
                }
            } else {
                if constexpr (STAGE_DG) {
                    if (lm < 8) {
                        const uint2 uv = ok_a
                            ? make_uint2(pk_h2(q[0], q[1]), pk_h2(q[2], q[3]))
                            : make_uint2(0u, 0u);
                        sDg[wid][fc][a_w][lm] = uv;
                    }
                } else {
                    const uint2 uv = ok_a
                        ? make_uint2(pk_h2(q[0], q[1]), pk_h2(q[2], q[3]))
                        : make_uint2(0u, 0u);
                    if (fc < SP_SLOTS) reinterpret_cast<uint2*>(dG_sp_16 + ((size_t)fc * Np + ia) * 5)[lm] = uv;
                    else               reinterpret_cast<uint2*>(dG_c0_16 + (size_t)ia * 5)[lm] = uv;
                }
            }
        }
        if constexpr (DG_I16) {
            if (lm == 3) {
                __syncwarp();
                const int a_f = lane & 15, f_off = lane >> 4;
#pragma unroll
                for (int f2 = 0; f2 < SP_SLOTS; f2 += 2) {
                    const int fc = f2 + f_off;
                    float mx = 0.0f;
#pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const float4 vl = sDg_f32[wid][fc][a_f][l];
                        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(vl.x), fabsf(vl.y)), fmaxf(fabsf(vl.z), fabsf(vl.w))));
                    }
                    const float sc0 = mx * (1.0f / 32767.0f);
                    const float isc = (mx > 0.0f) ? (32767.0f / mx) : 0.0f;
                    sDgScale[wid][fc][a_f] = sc0;
                    const size_t dst = ((size_t)fc * Np + atom_base + a_f) * 5;
                    {
                        const float4 v0 = sDg_f32[wid][fc][a_f][0], v1 = sDg_f32[wid][fc][a_f][1];
                        dG_sp_16[dst + 0] = make_uint4(pk_i16(v0.x, v0.y, isc), pk_i16(v0.z, v0.w, isc),
                                                       pk_i16(v1.x, v1.y, isc), pk_i16(v1.z, v1.w, isc));
                    }
                    {
                        const float4 v2 = sDg_f32[wid][fc][a_f][2], v3 = sDg_f32[wid][fc][a_f][3];
                        dG_sp_16[dst + 1] = make_uint4(pk_i16(v2.x, v2.y, isc), pk_i16(v2.z, v2.w, isc),
                                                       pk_i16(v3.x, v3.y, isc), pk_i16(v3.z, v3.w, isc));
                    }
                }
            } else if (lm == 8) {
                const int a_f = lane & 15, f_off = lane >> 4;
                const int ia = atom_base + a_f;
                const bool ok_f = (ia < Np && orig_of[ia] >= 0);
#pragma unroll
                for (int f2 = 0; f2 < SP_SLOTS; f2 += 2) {
                    const int fc = f2 + f_off;
                    const float* q = so + a_f * 16 + fc * 4;
                    const float4 v4 = ok_f ? make_float4(q[0], q[1], q[2], q[3]) : make_float4(0,0,0,0);
                    float mx = fmaxf(fmaxf(fabsf(v4.x), fabsf(v4.y)), fmaxf(fabsf(v4.z), fabsf(v4.w)));
#pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const float4 vl = sDg_f32[wid][fc][a_f][l];
                        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(vl.x), fabsf(vl.y)), fmaxf(fabsf(vl.z), fabsf(vl.w))));
                    }
                    const float sc1 = mx * (1.0f / 32767.0f);
                    const float isc = (mx > 0.0f) ? (32767.0f / mx) : 0.0f;
                    const float sc0 = sDgScale[wid][fc][a_f];
                    const size_t dst = ((size_t)fc * Np + atom_base + a_f) * 5;
                    {
                        const float4 v0 = sDg_f32[wid][fc][a_f][0], v1 = sDg_f32[wid][fc][a_f][1];
                        dG_sp_16[dst + 2] = make_uint4(pk_i16(v0.x, v0.y, isc), pk_i16(v0.z, v0.w, isc),
                                                       pk_i16(v1.x, v1.y, isc), pk_i16(v1.z, v1.w, isc));
                    }
                    {
                        const float4 v2 = sDg_f32[wid][fc][a_f][2], v3 = sDg_f32[wid][fc][a_f][3];
                        dG_sp_16[dst + 3] = make_uint4(pk_i16(v2.x, v2.y, isc), pk_i16(v2.z, v2.w, isc),
                                                       pk_i16(v3.x, v3.y, isc), pk_i16(v3.z, v3.w, isc));
                    }
                    dG_sp_16[dst + 4] = make_uint4(pk_i16(v4.x, v4.y, isc), pk_i16(v4.z, v4.w, isc),
                                                   __float_as_uint(sc0), __float_as_uint(sc1));
                }
            }
        } else if constexpr (STAGE_DG_F32) {
            if (lm == 3 || lm == 7) {
                __syncwarp();
                const int lm_base = lm - 3;
#pragma unroll
                for (int fc = 0; fc < SP_SLOTS; ++fc) {
                    for (int idx = lane; idx < 64; idx += 32) {
                        const int a_f = idx >> 2, l_f = idx & 3;
                        dG_sp_f32[((size_t)fc * Np + atom_base + a_f) * 9 + lm_base + l_f] = sDg_f32[wid][fc][a_f][l_f];
                    }
                }
            }
        }
        __syncwarp();
    };
    auto red4_dgvx = [&](int sl, float (&sg)[4], float (&sg8)[4]) {
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            sg[n]  += __shfl_xor_sync(0xffffffffu, sg[n],  1);
            sg[n]  += __shfl_xor_sync(0xffffffffu, sg[n],  2);
            sg8[n] += __shfl_xor_sync(0xffffffffu, sg8[n], 1);
            sg8[n] += __shfl_xor_sync(0xffffffffu, sg8[n], 2);
        }
        if (t == 0) {
            if constexpr (DG_MODE == 0) {
                if (ok_g)  W.dGvx_f[(size_t)ig  * 12 + sl] = make_float4(sg[0],  sg[1],  sg[2],  sg[3]);
                if (ok_g8) W.dGvx_f[(size_t)ig8 * 12 + sl] = make_float4(sg8[0], sg8[1], sg8[2], sg8[3]);
            } else {
                if (ok_g)  reinterpret_cast<uint2*>(W.dGvx_16 + (size_t)ig  * 6)[sl] = make_uint2(pk_h2(sg[0],  sg[1]),  pk_h2(sg[2],  sg[3]));
                if (ok_g8) reinterpret_cast<uint2*>(W.dGvx_16 + (size_t)ig8 * 6)[sl] = make_uint2(pk_h2(sg8[0], sg8[1]), pk_h2(sg8[2], sg8[3]));
            }
        }
    };

    // lm = 0 -> C1_0^T
    {
        float df0[4], df1[4];
        w1t_nt(0, df0); w1t_nt(1, df1);
        uint32_t ah[4], al[4];
        ws_frag<PREC>(df0, df1, ah, al);
        float d0[4] = {}, d0x[4] = {}, d1v[4] = {}, d1x[4] = {};
        ws_mma_w<PREC>(d0,  d0x, ah, al, ws_ldw<PREC>(W.tc_C0T, ((size_t)zt * 2 + 0) * 32 + lane));
        if constexpr (HAS_HI)
            ws_mma_w<PREC>(d1v, d1x, ah, al, ws_ldw<PREC>(W.tc_C0T, ((size_t)zt * 2 + 1) * 32 + lane));
        if constexpr (PREC >= 2) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                d0[e] = fmaf(d0x[e], 1.0f / 2048.0f, d0[e]);
                if constexpr (HAS_HI) d1v[e] = fmaf(d1x[e], 1.0f / 2048.0f, d1v[e]);
            }
        }
        store_dg(0, d0, d1v);
        if constexpr (C0 == 1) {
            if (W.l0vec) {
                float sg[4] = {}, sg8[4] = {};
                const float* cv0 = W.C1v_0 + (size_t)zt * 4 * C;
                const int c0 = 2 * t, c1 = c0 + 1;
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const float w0 = __ldg(cv0 + n * C + c0),     w1 = __ldg(cv0 + n * C + c1);
                    const float w8 = __ldg(cv0 + n * C + 8 + c0), w9 = __ldg(cv0 + n * C + 8 + c1);
                    sg[n]  = fmaf(df0[0], w0, fmaf(df0[1], w1, fmaf(df1[0], w8, df1[1] * w9)));
                    sg8[n] = fmaf(df0[2], w0, fmaf(df0[3], w1, fmaf(df1[2], w8, df1[3] * w9)));
                }
                red4_dgvx(0, sg, sg8);
            }
        }
    }

    auto mkf4 = [](const float (&v)[4]) -> float4 { return make_float4(v[0], v[1], v[2], v[3]); };
    auto unf4 = [](float4 a, float (&out)[4]) { out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w; };
    auto sel3f = [](int m, float4 a0, float4 a1, float4 a2) -> float4 {
        return (m == 0) ? a0 : ((m == 1) ? a1 : a2);
    };
    auto sel5f = [](int m, float4 a0, float4 a1, float4 a2, float4 a3, float4 a4) -> float4 {
        return (m == 0) ? a0 : ((m == 1) ? a1 : ((m == 2) ? a2 : ((m == 3) ? a3 : a4)));
    };
    auto sel3h = [](int m, uint2 a0, uint2 a1, uint2 a2) -> uint2 {
        return (m == 0) ? a0 : ((m == 1) ? a1 : a2);
    };
    auto sel5h = [](int m, uint2 a0, uint2 a1, uint2 a2, uint2 a3, uint2 a4) -> uint2 {
        return (m == 0) ? a0 : ((m == 1) ? a1 : ((m == 2) ? a2 : ((m == 3) ? a3 : a4)));
    };

    // ---- Phase 1 (lm = 1..3): zero-SMEM l=1 Gram adjoint + K3 dp1/dq1 ----
    {
        float4 dV1_0{}, dV1_1{}, dV1_2{}, dp1_0{}, dp1_1{}, dp1_2{}, dq1_0{}, dq1_1{}, dq1_2{};
        uint2 dV1_h0{}, dV1_h1{}, dV1_h2{}, dp1_h0{}, dp1_h1{}, dp1_h2{}, dq1_h0{}, dq1_h1{}, dq1_h2{};
        {
            float ra_l[8], rb_l[8], ra_h[8], rb_h[8];
#pragma unroll 1
            for (int k = 0; k < 5; ++k) {
                float dv[4];
                w1t_nt(2 + k, dv);
                if (k == 0)      { ws_gram_feed_nt<0, 0>(g, t, dv, ra_l, rb_l, ra_h, rb_h); ws_gram_feed_nt<1, 1>(g, t, dv, ra_l, rb_l, ra_h, rb_h); }
                else if (k == 1) { ws_gram_feed_nt<2, 0>(g, t, dv, ra_l, rb_l, ra_h, rb_h); ws_gram_feed_nt<3, 1>(g, t, dv, ra_l, rb_l, ra_h, rb_h); }
                else if (k == 2) { ws_gram_feed_nt<4, 0>(g, t, dv, ra_l, rb_l, ra_h, rb_h); ws_gram_feed_nt<5, 1>(g, t, dv, ra_l, rb_l, ra_h, rb_h); }
                else if (k == 3) { ws_gram_feed_nt<6, 0>(g, t, dv, ra_l, rb_l, ra_h, rb_h); ws_gram_feed_nt<7, 1>(g, t, dv, ra_l, rb_l, ra_h, rb_h); }
                else             { ws_gram_feed_nt<8, 0>(g, t, dv, ra_l, rb_l, ra_h, rb_h); }
            }
#pragma unroll 1
            for (int m = 0; m < 3; ++m) {
                float p0[4], tv[4]; rd_pq1(m, 0, p0);
                ws_gram_bwd_8_reg(g, p0, ra_l, rb_l, ra_h, rb_h, tv);
                if constexpr (PACK_F16) {
                    const uint2 pk = make_uint2(pk_h2(tv[0], tv[1]), pk_h2(tv[2], tv[3]));
                    if (m == 0) dV1_h0 = pk; else if (m == 1) dV1_h1 = pk; else dV1_h2 = pk;
                } else {
                    const float4 fv = mkf4(tv);
                    if (m == 0) dV1_0 = fv; else if (m == 1) dV1_1 = fv; else dV1_2 = fv;
                }
            }
        }
        {
            float xb0_v[4], p1[3][4], q1[3][4], r2[5][4];
            w1t_nt(11, xb0_v);
#pragma unroll
            for (int m = 0; m < 3; ++m) { rd_pq1(m, 1, p1[m]); rd_pq1(m, 2, q1[m]); }
#pragma unroll
            for (int m = 0; m < 5; ++m) rd_pq2(m, 1, r2[m]);
            float tp[3][4], tq[3][4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float rv[5] = {r2[0][e], r2[1][e], r2[2][e], r2[3][e], r2[4][e]};
                float M[9]; ws_l2mat(rv, M);
                const float xb0 = xb0_v[e];
                const float pp[3] = {p1[0][e], p1[1][e], p1[2][e]}, qq[3] = {q1[0][e], q1[1][e], q1[2][e]};
#pragma unroll
                for (int a_ = 0; a_ < 3; ++a_) {
                    tp[a_][e] = xb0 * (M[3*a_+0]*qq[0] + M[3*a_+1]*qq[1] + M[3*a_+2]*qq[2]);
                    tq[a_][e] = xb0 * (M[0+a_]*pp[0]   + M[3+a_]*pp[1]   + M[6+a_]*pp[2]);
                }
            }
            if constexpr (PACK_F16) {
                dp1_h0 = make_uint2(pk_h2(tp[0][0], tp[0][1]), pk_h2(tp[0][2], tp[0][3]));
                dp1_h1 = make_uint2(pk_h2(tp[1][0], tp[1][1]), pk_h2(tp[1][2], tp[1][3]));
                dp1_h2 = make_uint2(pk_h2(tp[2][0], tp[2][1]), pk_h2(tp[2][2], tp[2][3]));
                dq1_h0 = make_uint2(pk_h2(tq[0][0], tq[0][1]), pk_h2(tq[0][2], tq[0][3]));
                dq1_h1 = make_uint2(pk_h2(tq[1][0], tq[1][1]), pk_h2(tq[1][2], tq[1][3]));
                dq1_h2 = make_uint2(pk_h2(tq[2][0], tq[2][1]), pk_h2(tq[2][2], tq[2][3]));
            } else {
                dp1_0 = mkf4(tp[0]); dp1_1 = mkf4(tp[1]); dp1_2 = mkf4(tp[2]);
                dq1_0 = mkf4(tq[0]); dq1_1 = mkf4(tq[1]); dq1_2 = mkf4(tq[2]);
            }
        }
        auto do_l1_m = [&](int m) {
            float d0[4] = {}, d0x[4] = {}, d1v[4] = {}, d1x[4] = {};
            float sg_v[C0 == 1 ? 2 : 1][4] = {}, sg8_v[C0 == 1 ? 2 : 1][4] = {};
            uint32_t ah[4], al[4] = {};
            if constexpr (PACK_F16) {
                const uint2 v_m = sel3h(m, dV1_h0, dV1_h1, dV1_h2);
                const uint2 p_m = sel3h(m, dp1_h0, dp1_h1, dp1_h2);
                const uint2 q_m = sel3h(m, dq1_h0, dq1_h1, dq1_h2);
                ah[0] = v_m.x; ah[1] = v_m.y; ah[2] = p_m.x; ah[3] = p_m.y;
                ws_mma_w<PREC>(d0,  d0x, ah, al, ws_ldw<PREC>(W.tc_C1T, ((size_t)zt * 4 + 0) * 32 + lane));
                if constexpr (HAS_HI) ws_mma_w<PREC>(d1v, d1x, ah, al, ws_ldw<PREC>(W.tc_C1T, ((size_t)zt * 4 + 1) * 32 + lane));
                ah[0] = q_m.x; ah[1] = q_m.y; ah[2] = 0u; ah[3] = 0u;
                ws_mma_w<PREC>(d0,  d0x, ah, al, ws_ldw<PREC>(W.tc_C1T, ((size_t)zt * 4 + 2) * 32 + lane));
                if constexpr (HAS_HI) ws_mma_w<PREC>(d1v, d1x, ah, al, ws_ldw<PREC>(W.tc_C1T, ((size_t)zt * 4 + 3) * 32 + lane));
            } else {
                float v_m[4], p_m[4], q_m[4], zero4[4] = {};
                unf4(sel3f(m, dV1_0, dV1_1, dV1_2), v_m);
                unf4(sel3f(m, dp1_0, dp1_1, dp1_2), p_m);
                unf4(sel3f(m, dq1_0, dq1_1, dq1_2), q_m);
                ws_frag<PREC>(v_m, p_m, ah, al);
                ws_mma_w<PREC>(d0,  d0x, ah, al, ws_ldw<PREC>(W.tc_C1T, ((size_t)zt * 4 + 0) * 32 + lane));
                if constexpr (HAS_HI) ws_mma_w<PREC>(d1v, d1x, ah, al, ws_ldw<PREC>(W.tc_C1T, ((size_t)zt * 4 + 1) * 32 + lane));
                ws_frag<PREC>(q_m, zero4, ah, al);
                ws_mma_w<PREC>(d0,  d0x, ah, al, ws_ldw<PREC>(W.tc_C1T, ((size_t)zt * 4 + 2) * 32 + lane));
                if constexpr (HAS_HI) ws_mma_w<PREC>(d1v, d1x, ah, al, ws_ldw<PREC>(W.tc_C1T, ((size_t)zt * 4 + 3) * 32 + lane));
                if constexpr (C0 == 1) {
                    if (W.l0vec) {
                        const float* cv1 = W.C1vF_1 + (size_t)zt * 8 * NP1;
                        const int c0 = 2 * t, c1 = c0 + 1;
                        for (int blk = 0; blk < 2; ++blk) {
#pragma unroll
                            for (int n = 0; n < 4; ++n) {
                                const float* rw = cv1 + (blk * 4 + n) * NP1;
                                sg_v[blk][n]  = fmaf(v_m[0], __ldg(rw + 0  + c0), fmaf(v_m[1], __ldg(rw + 0  + c1),
                                                fmaf(p_m[0], __ldg(rw + 8  + c0), fmaf(p_m[1], __ldg(rw + 8  + c1),
                                                fmaf(q_m[0], __ldg(rw + 16 + c0), q_m[1] * __ldg(rw + 16 + c1))))));
                                sg8_v[blk][n] = fmaf(v_m[2], __ldg(rw + 0  + c0), fmaf(v_m[3], __ldg(rw + 0  + c1),
                                                fmaf(p_m[2], __ldg(rw + 8  + c0), fmaf(p_m[3], __ldg(rw + 8  + c1),
                                                fmaf(q_m[2], __ldg(rw + 16 + c0), q_m[3] * __ldg(rw + 16 + c1))))));
                            }
                        }
                    }
                }
            }
            if constexpr (PREC >= 2) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    d0[e] = fmaf(d0x[e], 1.0f / 2048.0f, d0[e]);
                    if constexpr (HAS_HI) d1v[e] = fmaf(d1x[e], 1.0f / 2048.0f, d1v[e]);
                }
            }
            float vg_l[4] = {}, vg8_l[4] = {};
            if (ok_g) {
                const uint32_t vs_u = (m == 0) ? __ldg(dSend_q + ig).z : ((m == 1) ? __ldg(dSend_q + ig).w : __ldg(dSend_vz + ig));
                unp_h2(vs_u, vg_l[0], vg_l[1]);
                if (!W.b2r || W.b2r_vr) {
                    const uint4 dvr_u = __ldg(dVr16 + ig);
                    const uint32_t vr_u = (m == 0) ? dvr_u.x : ((m == 1) ? dvr_u.y : dvr_u.z);
                    unp_h2(vr_u, vg_l[2], vg_l[3]);
                }
            }
            if (ok_g8) {
                const uint32_t vs_u = (m == 0) ? __ldg(dSend_q + ig8).z : ((m == 1) ? __ldg(dSend_q + ig8).w : __ldg(dSend_vz + ig8));
                unp_h2(vs_u, vg8_l[0], vg8_l[1]);
                if (!W.b2r || W.b2r_vr) {
                    const uint4 dvr_u = __ldg(dVr16 + ig8);
                    const uint32_t vr_u = (m == 0) ? dvr_u.x : ((m == 1) ? dvr_u.y : dvr_u.z);
                    unp_h2(vr_u, vg8_l[2], vg8_l[3]);
                }
            }
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float c0 = sC1V[q * 16 + 2 * t], c1 = sC1V[q * 16 + 2 * t + 1];
                d0[0] = fmaf(vg_l[q],  c0, d0[0]); d0[1] = fmaf(vg_l[q],  c1, d0[1]);
                d0[2] = fmaf(vg8_l[q], c0, d0[2]); d0[3] = fmaf(vg8_l[q], c1, d0[3]);
                if constexpr (HAS_HI) {
                    const float c8 = sC1V[q * 16 + 8 + 2 * t], c9 = sC1V[q * 16 + 8 + 2 * t + 1];
                    d1v[0] = fmaf(vg_l[q],  c8, d1v[0]); d1v[1] = fmaf(vg_l[q],  c9, d1v[1]);
                    d1v[2] = fmaf(vg8_l[q], c8, d1v[2]); d1v[3] = fmaf(vg8_l[q], c9, d1v[3]);
                }
            }
            if constexpr (HAS_EXT) {
                if ((!W.b2r || W.b2r_vr) && W.Crv > 2) {
                    if (ok_g) {
                        const uint4 dvr2_u = __ldg(dVr16 + (size_t)Np + ig);
                        unp_h2((m == 0) ? dvr2_u.x : ((m == 1) ? dvr2_u.y : dvr2_u.z), vg_l[0], vg_l[1]);
                    } else { vg_l[0] = 0.0f; vg_l[1] = 0.0f; }
                    if (ok_g8) {
                        const uint4 dvr2_u = __ldg(dVr16 + (size_t)Np + ig8);
                        unp_h2((m == 0) ? dvr2_u.x : ((m == 1) ? dvr2_u.y : dvr2_u.z), vg8_l[0], vg8_l[1]);
                    } else { vg8_l[0] = 0.0f; vg8_l[1] = 0.0f; }
#pragma unroll 1
                    for (int q = 0; q < 2; ++q) {
                        const float c0 = sC1Vr2[q * 16 + 2 * t], c1 = sC1Vr2[q * 16 + 2 * t + 1];
                        const float v0 = (q == 0) ? vg_l[0] : vg_l[1];
                        const float v8 = (q == 0) ? vg8_l[0] : vg8_l[1];
                        d0[0] = fmaf(v0, c0, d0[0]); d0[1] = fmaf(v0, c1, d0[1]);
                        d0[2] = fmaf(v8, c0, d0[2]); d0[3] = fmaf(v8, c1, d0[3]);
                        if constexpr (HAS_HI) {
                            const float c8 = sC1Vr2[q * 16 + 8 + 2 * t], c9 = sC1Vr2[q * 16 + 8 + 2 * t + 1];
                            d1v[0] = fmaf(v0, c8, d1v[0]); d1v[1] = fmaf(v0, c9, d1v[1]);
                            d1v[2] = fmaf(v8, c8, d1v[2]); d1v[3] = fmaf(v8, c9, d1v[3]);
                        }
                    }
                }
                if (W.l1_eqgate) {
                    if (ok_g) {
                        const uint2 eu = __ldg(W.eq_evb16 + (size_t)m * Np + ig);
                        unp_h2(eu.x, vg_l[0], vg_l[1]); unp_h2(eu.y, vg_l[2], vg_l[3]);
                    } else { vg_l[0] = vg_l[1] = vg_l[2] = vg_l[3] = 0.0f; }
                    if (ok_g8) {
                        const uint2 eu = __ldg(W.eq_evb16 + (size_t)m * Np + ig8);
                        unp_h2(eu.x, vg8_l[0], vg8_l[1]); unp_h2(eu.y, vg8_l[2], vg8_l[3]);
                    } else { vg8_l[0] = vg8_l[1] = vg8_l[2] = vg8_l[3] = 0.0f; }
#pragma unroll 1
                    for (int q = 0; q < 4; ++q) {
                        const float c0 = sC1Ev[q * 16 + 2 * t], c1 = sC1Ev[q * 16 + 2 * t + 1];
                        const float v0 = (q == 0) ? vg_l[0] : ((q == 1) ? vg_l[1] : ((q == 2) ? vg_l[2] : vg_l[3]));
                        const float v8 = (q == 0) ? vg8_l[0] : ((q == 1) ? vg8_l[1] : ((q == 2) ? vg8_l[2] : vg8_l[3]));
                        d0[0] = fmaf(v0, c0, d0[0]); d0[1] = fmaf(v0, c1, d0[1]);
                        d0[2] = fmaf(v8, c0, d0[2]); d0[3] = fmaf(v8, c1, d0[3]);
                        if constexpr (HAS_HI) {
                            const float c8 = sC1Ev[q * 16 + 8 + 2 * t], c9 = sC1Ev[q * 16 + 8 + 2 * t + 1];
                            d1v[0] = fmaf(v0, c8, d1v[0]); d1v[1] = fmaf(v0, c9, d1v[1]);
                            d1v[2] = fmaf(v8, c8, d1v[2]); d1v[3] = fmaf(v8, c9, d1v[3]);
                        }
                    }
                }
            }
            store_dg(1 + m, d0, d1v);
            if constexpr (C0 == 1) {
                if (W.l0vec) {
                    const float* cvv = W.C1vV + (size_t)zt * 8 * 4;
                    for (int blk = 0; blk < 2; ++blk) {
#pragma unroll
                        for (int n = 0; n < 4; ++n) {
                            sg_v[blk][n]  += __shfl_xor_sync(0xffffffffu, sg_v[blk][n],  1);
                            sg_v[blk][n]  += __shfl_xor_sync(0xffffffffu, sg_v[blk][n],  2);
                            sg8_v[blk][n] += __shfl_xor_sync(0xffffffffu, sg8_v[blk][n], 1);
                            sg8_v[blk][n] += __shfl_xor_sync(0xffffffffu, sg8_v[blk][n], 2);
                        }
                        if (t == 0) {
#pragma unroll
                            for (int n = 0; n < 4; ++n) {
                                const float* rvv = cvv + (blk * 4 + n) * 4;
#pragma unroll
                                for (int q = 0; q < 4; ++q) {
                                    const float cvq = __ldg(rvv + q);
                                    sg_v[blk][n]  = fmaf(vg_l[q],  cvq, sg_v[blk][n]);
                                    sg8_v[blk][n] = fmaf(vg8_l[q], cvq, sg8_v[blk][n]);
                                }
                            }
                            const int sl = (blk == 0 ? 1 : 4) + m;
                            if constexpr (DG_MODE == 0) {
                                if (ok_g)  W.dGvx_f[(size_t)ig  * 12 + sl] = make_float4(sg_v[blk][0],  sg_v[blk][1],  sg_v[blk][2],  sg_v[blk][3]);
                                if (ok_g8) W.dGvx_f[(size_t)ig8 * 12 + sl] = make_float4(sg8_v[blk][0], sg8_v[blk][1], sg8_v[blk][2], sg8_v[blk][3]);
                            } else {
                                if (ok_g)  reinterpret_cast<uint2*>(W.dGvx_16 + (size_t)ig  * 6)[sl] = make_uint2(pk_h2(sg_v[blk][0],  sg_v[blk][1]),  pk_h2(sg_v[blk][2],  sg_v[blk][3]));
                                if (ok_g8) reinterpret_cast<uint2*>(W.dGvx_16 + (size_t)ig8 * 6)[sl] = make_uint2(pk_h2(sg8_v[blk][0], sg8_v[blk][1]), pk_h2(sg8_v[blk][2], sg8_v[blk][3]));
                            }
                        }
                    }
                }
            }
        };
        if constexpr (PACK_F16) {
#pragma unroll 1
            for (int m = 0; m < 3; ++m) do_l1_m(m);
        } else {
            for (int m = 0; m < 3; ++m) do_l1_m(m);
        }
    }

    // ---- Phase 2 (lm = 4..8): zero-SMEM l=2 Gram adjoint + deferred dr2 & da2 ----
    {
        float4 dV2_0{}, dV2_1{}, dV2_2{}, dV2_3{}, dV2_4{};
        float4 dr2_0{}, dr2_1{}, dr2_2{}, dr2_3{}, dr2_4{};
        float4 da2_0{}, da2_1{}, da2_2{}, da2_3{}, da2_4{};
        uint2 dV2_h0{}, dV2_h1{}, dV2_h2{}, dV2_h3{}, dV2_h4{};
        uint2 dr2_h0{}, dr2_h1{}, dr2_h2{}, dr2_h3{}, dr2_h4{};
        uint2 da2_h0{}, da2_h1{}, da2_h2{}, da2_h3{}, da2_h4{};
        {
            float ra_l[8], rb_l[8], ra_h[8], rb_h[8];
#pragma unroll 1
            for (int k = 0; k < 5; ++k) {
                float dv[4];
                w1t_nt(6 + k, dv);
                if (k == 0)      { ws_gram_feed_nt<0, 1>(g, t, dv, ra_l, rb_l, ra_h, rb_h); }
                else if (k == 1) { ws_gram_feed_nt<1, 0>(g, t, dv, ra_l, rb_l, ra_h, rb_h); ws_gram_feed_nt<2, 1>(g, t, dv, ra_l, rb_l, ra_h, rb_h); }
                else if (k == 2) { ws_gram_feed_nt<3, 0>(g, t, dv, ra_l, rb_l, ra_h, rb_h); ws_gram_feed_nt<4, 1>(g, t, dv, ra_l, rb_l, ra_h, rb_h); }
                else if (k == 3) { ws_gram_feed_nt<5, 0>(g, t, dv, ra_l, rb_l, ra_h, rb_h); ws_gram_feed_nt<6, 1>(g, t, dv, ra_l, rb_l, ra_h, rb_h); }
                else             { ws_gram_feed_nt<7, 0>(g, t, dv, ra_l, rb_l, ra_h, rb_h); ws_gram_feed_nt<8, 1>(g, t, dv, ra_l, rb_l, ra_h, rb_h); }
            }
#pragma unroll 1
            for (int m = 0; m < 5; ++m) {
                float p0[4], tv[4]; rd_pq2(m, 0, p0);
                ws_gram_bwd_8_reg(g, p0, ra_l, rb_l, ra_h, rb_h, tv);
                if constexpr (PACK_F16) {
                    const uint2 pk = make_uint2(pk_h2(tv[0], tv[1]), pk_h2(tv[2], tv[3]));
                    if (m == 0) dV2_h0 = pk; else if (m == 1) dV2_h1 = pk; else if (m == 2) dV2_h2 = pk; else if (m == 3) dV2_h3 = pk; else dV2_h4 = pk;
                } else {
                    const float4 fv = mkf4(tv);
                    if (m == 0) dV2_0 = fv; else if (m == 1) dV2_1 = fv; else if (m == 2) dV2_2 = fv; else if (m == 3) dV2_3 = fv; else dV2_4 = fv;
                }
            }
        }
        {
            float xb0_v[4], p1[3][4], q1[3][4], tr[5][4];
            w1t_nt(11, xb0_v);
#pragma unroll
            for (int m = 0; m < 3; ++m) { rd_pq1(m, 1, p1[m]); rd_pq1(m, 2, q1[m]); }
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float xb0 = xb0_v[e];
                const float pp[3] = {p1[0][e], p1[1][e], p1[2][e]}, qq[3] = {q1[0][e], q1[1][e], q1[2][e]};
                float dM[9];
#pragma unroll
                for (int a_ = 0; a_ < 3; ++a_)
#pragma unroll
                    for (int b_ = 0; b_ < 3; ++b_) dM[3*a_+b_] = xb0 * pp[a_] * qq[b_];
                float dr5[5]; ws_l2mat_adj(dM, dr5);
#pragma unroll
                for (int m = 0; m < 5; ++m) tr[m][e] = dr5[m];
            }
            if constexpr (PACK_F16) {
                dr2_h0 = make_uint2(pk_h2(tr[0][0], tr[0][1]), pk_h2(tr[0][2], tr[0][3]));
                dr2_h1 = make_uint2(pk_h2(tr[1][0], tr[1][1]), pk_h2(tr[1][2], tr[1][3]));
                dr2_h2 = make_uint2(pk_h2(tr[2][0], tr[2][1]), pk_h2(tr[2][2], tr[2][3]));
                dr2_h3 = make_uint2(pk_h2(tr[3][0], tr[3][1]), pk_h2(tr[3][2], tr[3][3]));
                dr2_h4 = make_uint2(pk_h2(tr[4][0], tr[4][1]), pk_h2(tr[4][2], tr[4][3]));
            } else {
                dr2_0 = mkf4(tr[0]); dr2_1 = mkf4(tr[1]); dr2_2 = mkf4(tr[2]); dr2_3 = mkf4(tr[3]); dr2_4 = mkf4(tr[4]);
            }
        }
        {
            float xb1_v[4], a2[5][4], ta[5][4];
            w1t_nt(12, xb1_v);
#pragma unroll
            for (int m = 0; m < 5; ++m) rd_pq2(m, 2, a2[m]);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float av[5] = {a2[0][e], a2[1][e], a2[2][e], a2[3][e], a2[4][e]};
                float MA[9], dMA[9]; ws_l2mat(av, MA);
                const float xb1 = 3.0f * xb1_v[e];
#pragma unroll
                for (int a_ = 0; a_ < 3; ++a_)
#pragma unroll
                    for (int b_ = 0; b_ < 3; ++b_)
                        dMA[3*a_+b_] = xb1 * (MA[3*a_+0]*MA[0+b_] + MA[3*a_+1]*MA[3+b_] + MA[3*a_+2]*MA[6+b_]);
                float da5[5]; ws_l2mat_adj(dMA, da5);
#pragma unroll
                for (int m = 0; m < 5; ++m) ta[m][e] = da5[m];
            }
            if constexpr (PACK_F16) {
                da2_h0 = make_uint2(pk_h2(ta[0][0], ta[0][1]), pk_h2(ta[0][2], ta[0][3]));
                da2_h1 = make_uint2(pk_h2(ta[1][0], ta[1][1]), pk_h2(ta[1][2], ta[1][3]));
                da2_h2 = make_uint2(pk_h2(ta[2][0], ta[2][1]), pk_h2(ta[2][2], ta[2][3]));
                da2_h3 = make_uint2(pk_h2(ta[3][0], ta[3][1]), pk_h2(ta[3][2], ta[3][3]));
                da2_h4 = make_uint2(pk_h2(ta[4][0], ta[4][1]), pk_h2(ta[4][2], ta[4][3]));
            } else {
                da2_0 = mkf4(ta[0]); da2_1 = mkf4(ta[1]); da2_2 = mkf4(ta[2]); da2_3 = mkf4(ta[3]); da2_4 = mkf4(ta[4]);
            }
        }
        auto do_l2_m = [&](int m) {
            float d0[4] = {}, d0x[4] = {}, d1v[4] = {}, d1x[4] = {};
            uint32_t ah[4], al[4] = {};
            if constexpr (PACK_F16) {
                const uint2 v_m = sel5h(m, dV2_h0, dV2_h1, dV2_h2, dV2_h3, dV2_h4);
                const uint2 r_m = sel5h(m, dr2_h0, dr2_h1, dr2_h2, dr2_h3, dr2_h4);
                const uint2 a_m = sel5h(m, da2_h0, da2_h1, da2_h2, da2_h3, da2_h4);
                ah[0] = v_m.x; ah[1] = v_m.y; ah[2] = r_m.x; ah[3] = r_m.y;
                ws_mma_w<PREC>(d0,  d0x, ah, al, ws_ldw<PREC>(W.tc_C2T, ((size_t)zt * 4 + 0) * 32 + lane));
                if constexpr (HAS_HI) ws_mma_w<PREC>(d1v, d1x, ah, al, ws_ldw<PREC>(W.tc_C2T, ((size_t)zt * 4 + 1) * 32 + lane));
                ah[0] = a_m.x; ah[1] = a_m.y; ah[2] = 0u; ah[3] = 0u;
                ws_mma_w<PREC>(d0,  d0x, ah, al, ws_ldw<PREC>(W.tc_C2T, ((size_t)zt * 4 + 2) * 32 + lane));
                if constexpr (HAS_HI) ws_mma_w<PREC>(d1v, d1x, ah, al, ws_ldw<PREC>(W.tc_C2T, ((size_t)zt * 4 + 3) * 32 + lane));
            } else {
                float v_m[4], r_m[4], a_m[4], zero4[4] = {};
                unf4(sel5f(m, dV2_0, dV2_1, dV2_2, dV2_3, dV2_4), v_m);
                unf4(sel5f(m, dr2_0, dr2_1, dr2_2, dr2_3, dr2_4), r_m);
                unf4(sel5f(m, da2_0, da2_1, da2_2, da2_3, da2_4), a_m);
                ws_frag<PREC>(v_m, r_m, ah, al);
                ws_mma_w<PREC>(d0,  d0x, ah, al, ws_ldw<PREC>(W.tc_C2T, ((size_t)zt * 4 + 0) * 32 + lane));
                if constexpr (HAS_HI) ws_mma_w<PREC>(d1v, d1x, ah, al, ws_ldw<PREC>(W.tc_C2T, ((size_t)zt * 4 + 1) * 32 + lane));
                ws_frag<PREC>(a_m, zero4, ah, al);
                ws_mma_w<PREC>(d0,  d0x, ah, al, ws_ldw<PREC>(W.tc_C2T, ((size_t)zt * 4 + 2) * 32 + lane));
                if constexpr (HAS_HI) ws_mma_w<PREC>(d1v, d1x, ah, al, ws_ldw<PREC>(W.tc_C2T, ((size_t)zt * 4 + 3) * 32 + lane));
                if constexpr (C0 == 1) {
                    if (W.l0vec) {
                        const float* cv2 = W.C1vF_2 + (size_t)zt * 4 * NP1;
                        const int c0 = 2 * t, c1 = c0 + 1;
                        float sg[4] = {}, sg8[4] = {};
#pragma unroll
                        for (int n = 0; n < 4; ++n) {
                            const float* rw = cv2 + n * NP1;
                            sg[n]  = fmaf(v_m[0], __ldg(rw + 0  + c0), fmaf(v_m[1], __ldg(rw + 0  + c1),
                                     fmaf(r_m[0], __ldg(rw + 8  + c0), fmaf(r_m[1], __ldg(rw + 8  + c1),
                                     fmaf(a_m[0], __ldg(rw + 16 + c0), a_m[1] * __ldg(rw + 16 + c1))))));
                            sg8[n] = fmaf(v_m[2], __ldg(rw + 0  + c0), fmaf(v_m[3], __ldg(rw + 0  + c1),
                                     fmaf(r_m[2], __ldg(rw + 8  + c0), fmaf(r_m[3], __ldg(rw + 8  + c1),
                                     fmaf(a_m[2], __ldg(rw + 16 + c0), a_m[3] * __ldg(rw + 16 + c1))))));
                        }
                        red4_dgvx(7 + m, sg, sg8);
                    }
                }
            }
            if constexpr (PREC >= 2) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    d0[e] = fmaf(d0x[e], 1.0f / 2048.0f, d0[e]);
                    if constexpr (HAS_HI) d1v[e] = fmaf(d1x[e], 1.0f / 2048.0f, d1v[e]);
                }
            }
            if constexpr (HAS_EXT) {
                if (W.Cq == 1) {
                    auto ld_q_m = [&](bool ok, int idx_a) -> float {
                        if (!ok) return 0.0f;
                        const uint32_t w = __ldg(reinterpret_cast<const uint32_t*>(W.b2r_dSendQ + idx_a) + (m >> 1));
                        float a, b; unp_h2(w, a, b);
                        return (m & 1) ? b : a;
                    };
                    const float q0 = ld_q_m(ok_g, ig), q8 = ld_q_m(ok_g8, ig8);
                    const float c0 = sC1Q[2 * t], c1 = sC1Q[2 * t + 1];
                    d0[0] = fmaf(q0, c0, d0[0]); d0[1] = fmaf(q0, c1, d0[1]);
                    d0[2] = fmaf(q8, c0, d0[2]); d0[3] = fmaf(q8, c1, d0[3]);
                    if constexpr (HAS_HI) {
                        const float c8 = sC1Q[8 + 2 * t], c9 = sC1Q[8 + 2 * t + 1];
                        d1v[0] = fmaf(q0, c8, d1v[0]); d1v[1] = fmaf(q0, c9, d1v[1]);
                        d1v[2] = fmaf(q8, c8, d1v[2]); d1v[3] = fmaf(q8, c9, d1v[3]);
                    }
                }
                if (W.b2r_use_qr) {
                    auto ld_qr_m = [&](bool ok, int q_idx, int idx_a) -> float {
                        if (!ok) return 0.0f;
                        const uint32_t w = __ldg(reinterpret_cast<const uint32_t*>(W.b2r_dQr + (size_t)q_idx * Np + idx_a) + (m >> 1));
                        float a, b; unp_h2(w, a, b);
                        return (m & 1) ? b : a;
                    };
#pragma unroll 1
                    for (int q_idx = 0; q_idx < W.Crq; ++q_idx) {
                        const float rq0 = ld_qr_m(ok_g, q_idx, ig), rq8 = ld_qr_m(ok_g8, q_idx, ig8);
                        const float* sr = (q_idx == 0) ? sC1Qr : (sC1Qr2 + (q_idx - 1) * 16);
                        const float r0 = sr[2 * t], r1 = sr[2 * t + 1];
                        d0[0] = fmaf(rq0, r0, d0[0]); d0[1] = fmaf(rq0, r1, d0[1]);
                        d0[2] = fmaf(rq8, r0, d0[2]); d0[3] = fmaf(rq8, r1, d0[3]);
                        if constexpr (HAS_HI) {
                            const float r8 = sr[8 + 2 * t], r9 = sr[8 + 2 * t + 1];
                            d1v[0] = fmaf(rq0, r8, d1v[0]); d1v[1] = fmaf(rq0, r9, d1v[1]);
                            d1v[2] = fmaf(rq8, r8, d1v[2]); d1v[3] = fmaf(rq8, r9, d1v[3]);
                        }
                    }
                }
                if (W.l1_eqgate) {
                    const uint32_t eu0 = ok_g  ? __ldg(W.eq_eqb16 + (size_t)m * Np + ig)  : 0u;
                    const uint32_t eu8 = ok_g8 ? __ldg(W.eq_eqb16 + (size_t)m * Np + ig8) : 0u;
#pragma unroll 1
                    for (int q = 0; q < 2; ++q) {
                        const float r0 = sC1Eq[q * 16 + 2 * t], r1 = sC1Eq[q * 16 + 2 * t + 1];
                        const float v0 = ok_g  ? h2_lane(eu0, q) : 0.0f;
                        const float v8 = ok_g8 ? h2_lane(eu8, q) : 0.0f;
                        d0[0] = fmaf(v0, r0, d0[0]); d0[1] = fmaf(v0, r1, d0[1]);
                        d0[2] = fmaf(v8, r0, d0[2]); d0[3] = fmaf(v8, r1, d0[3]);
                        if constexpr (HAS_HI) {
                            const float r8 = sC1Eq[q * 16 + 8 + 2 * t], r9 = sC1Eq[q * 16 + 8 + 2 * t + 1];
                            d1v[0] = fmaf(v0, r8, d1v[0]); d1v[1] = fmaf(v0, r9, d1v[1]);
                            d1v[2] = fmaf(v8, r8, d1v[2]); d1v[3] = fmaf(v8, r9, d1v[3]);
                        }
                    }
                }
            }
            store_dg(4 + m, d0, d1v);
        };
        if constexpr (PACK_F16) {
#pragma unroll 1
            for (int m = 0; m < 5; ++m) do_l2_m(m);
        } else {
            for (int m = 0; m < 5; ++m) do_l2_m(m);
        }
    }

    if constexpr (STAGE_DG) {
#pragma unroll
        for (int fc = 0; fc < FC_SLOTS; ++fc) {
            for (int idx = lane; idx < 80; idx += 32) {
                const int a_w = idx / 5, p5 = idx - a_w * 5;
                uint2 u0, u1;
                if (p5 < 4) {
                    u0 = sDg[wid][fc][a_w][2 * p5];
                    u1 = sDg[wid][fc][a_w][2 * p5 + 1];
                } else {
                    const int ia = atom_base + a_w;
                    const bool ok_a = (ia < Np && orig_of[ia] >= 0);
                    const float* q = sOut[wid] + a_w * 16 + fc * 4;
                    u0 = ok_a ? make_uint2(pk_h2(q[0], q[1]), pk_h2(q[2], q[3])) : make_uint2(0u, 0u);
                    u1 = make_uint2(0u, 0u);
                }
                const uint4 v4 = make_uint4(u0.x, u0.y, u1.x, u1.y);
                if (fc < SP_SLOTS) dG_sp_16[((size_t)fc * Np + atom_base) * 5 + idx] = v4;
                else               dG_c0_16[(size_t)atom_base * 5 + idx] = v4;
            }
        }
    }
}

// =========================================================================
// V5 TENSOR-CORE (mma.sync.m16n8k16) L=2, Sp=0, C0=4 dG KERNEL FOR B2-P!
// 128 threads = 4 warps = 64 atoms/block (1 warp per 16 atoms), only 4.5 KB smem!
// =========================================================================
template <int C, int K2, int K3, int H, int SP, int C0, int B2P_CM, int B2P_CV, int DG_MODE, bool TWO_L = false, int NB = 4, bool HAS_EXT = true, int ANG_REPLAY = 0, bool L1_GRAM = false>
__global__ void __launch_bounds__(128, 4) k_ws_l1_dG_tc_l2(
    int Np, const int* __restrict__ blk_z, const int* __restrict__ orig_of,
    const uint2* __restrict__ Sd_tc, const uint2* __restrict__ PQ1_tc, const uint2* __restrict__ PQ2_tc,
    const uint4* __restrict__ dHh16, const uint4* __restrict__ dSend_q, const uint32_t* __restrict__ dSend_vz, const uint4* __restrict__ dVr16,
    const float* __restrict__ sw_in, const float* __restrict__ dXm_in, const float4* __restrict__ dVs_in,
    WsWeights W,
    float4* __restrict__ dG_sp_f32, uint4* __restrict__ dG_sp_16,
    float4* __restrict__ dG_c0_f32, uint4* __restrict__ dG_c0_16) {
    if constexpr (L1_GRAM) {
        ws_l1_dG_tc_l2_gram<C, K2, K3, H, SP, C0, DG_MODE, NB, HAS_EXT>(
            Np, blk_z, orig_of, Sd_tc, PQ1_tc, PQ2_tc, dHh16, dSend_q, dSend_vz, dVr16,
            W, dG_sp_f32, dG_sp_16, dG_c0_f32, dG_c0_16);
    } else {
    constexpr int PREC = (DG_MODE == 0) ? 3 : ((DG_MODE == 2) ? 2 : 1);
    constexpr int SNc = (SP + C0) * NB;
    constexpr int SP_SLOTS = SP * (NB / 4);
    constexpr int FC_SLOTS = (SP + C0) * (NB / 4);
    constexpr bool VAR_CM = (!TWO_L && B2P_CM > 0 && B2P_CV == 0);
    constexpr bool HAS_HI = (SP == 0) || (SNc > 8);  // false iff SP==2 && C0==0 && NB==4 (skips 50% of C^T MMAs!)
    constexpr int WX_M = TWO_L ? 4 : B2P_CM;
    constexpr int C1V_C = TWO_L ? 4 : ((B2P_CV > 0) ? 1 : 0);
    constexpr bool DG_F32 = (DG_MODE == 0);
    constexpr bool DG_I16 = (SP > 0 && DG_MODE == 2 && NB == 8);
    constexpr bool STAGE_DG = (SP > 0 && !DG_F32 && !DG_I16);
    constexpr bool STAGE_DG_F32 = (SP > 0 && ((DG_F32 && NB == 8) || DG_I16));
    constexpr bool STAGE_DR2 = (C == 16 && PREC >= 2);
    constexpr int NP1 = 2 * K2 + 2 * K3;
    constexpr int DIN = C + 2 * K2 + 2 * K3;
    constexpr int NPT = NP1 / 8, DT = DIN / 8, HT = H / 8, HK = H / 16;
    __shared__ float sU1[TWO_L ? 1 : H], sWx[WX_M * H], sC1V[C1V_C > 0 ? (16 * C1V_C) : 1];
    __shared__ float sC1Vr2[(TWO_L && HAS_EXT) ? 32 : 1], sC1Q[(TWO_L && HAS_EXT) ? 16 : 1], sC1Qr[(TWO_L && HAS_EXT) ? 16 : 1], sC1Qr2[(TWO_L && HAS_EXT) ? 32 : 1];
    __shared__ float sC1Ev[(TWO_L && HAS_EXT) ? 64 : 1], sC1Eq[(TWO_L && HAS_EXT) ? 32 : 1];
    __shared__ float sOut[4][256];  // 4 KB total!
    __shared__ uint2 sDg[STAGE_DG ? 4 : 1][STAGE_DG ? FC_SLOTS : 1][STAGE_DG ? 16 : 1][STAGE_DG ? 8 : 1];  // V32-2: lm 0..7 only (lm 8 stays in sOut!)
    __shared__ float4 sDg_f32[STAGE_DG_F32 ? 4 : 1][STAGE_DG_F32 ? FC_SLOTS : 1][STAGE_DG_F32 ? 16 : 1][STAGE_DG_F32 ? 4 : 1];  // 16 KB (DG_F32 NB=8 or DG_I16!)
    __shared__ float sDgScale[DG_I16 ? 4 : 1][DG_I16 ? FC_SLOTS : 1][DG_I16 ? 16 : 1];  // 1 KB: lm=0..3 block scale for DG_I16!
    __shared__ float sDr2[STAGE_DR2 ? 4 : 1][STAGE_DR2 ? 5 : 1][STAGE_DR2 ? 4 : 1][STAGE_DR2 ? 32 : 1];  // 10 KB, 0 bank conflicts, 0 syncs!

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int zt = blk_z[blockIdx.x >> 1];
    const int cm_n = VAR_CM ? W.Cm : WX_M;
    if constexpr (!TWO_L) {
        if (tid < H) sU1[tid] = W.u1[zt * H + tid];
    }
    for (int k = tid; k < cm_n * H; k += 128) sWx[k] = W.Wx[k];
    if constexpr (TWO_L) {
        if (tid < 64) {
            const int q = tid >> 4, sn = tid & 15;
            sC1V[tid] = (sn < SNc) ? W.C1V[((size_t)zt * SNc + sn) * 4 + q] : 0.0f;
        }
        if constexpr (HAS_EXT) {
            if ((!W.b2r || W.b2r_vr) && W.Crv > 2 && tid < 32) {
                const int q = tid >> 4, sn = tid & 15;
                sC1Vr2[tid] = (sn < SNc) ? W.C1Vr2[((size_t)zt * SNc + sn) * 2 + q] : 0.0f;
            }
            if (W.Cq == 1 && tid < 16) {
                sC1Q[tid] = (tid < SNc) ? W.C1Q[(size_t)zt * SNc + tid] : 0.0f;
            }
            if (W.b2r_use_qr && tid < 16) {
                sC1Qr[tid] = (tid < SNc) ? W.C1Qr[(size_t)zt * SNc + tid] : 0.0f;
            }
            if (W.b2r_use_qr && W.Crq > 1 && tid < 32) {
                const int q = tid >> 4, sn = tid & 15;
                sC1Qr2[tid] = (sn < SNc) ? W.C1Qr2[((size_t)zt * SNc + sn) * 2 + q] : 0.0f;
            }
            if (W.l1_eqgate) {
                if (tid < 64) {
                    const int q = tid >> 4, sn = tid & 15;
                    sC1Ev[tid] = (sn < SNc) ? W.C1Ev[((size_t)zt * SNc + sn) * 4 + q] : 0.0f;
                }
                if (tid < 32) {
                    const int q = tid >> 4, sn = tid & 15;
                    sC1Eq[tid] = (sn < SNc) ? W.C1Eq[((size_t)zt * SNc + sn) * 2 + q] : 0.0f;
                }
            }
        }
    } else if constexpr (B2P_CV > 0) {
        if (tid < SNc) sC1V[tid] = W.C1V[(size_t)zt * SNc + tid];
        else if (tid < 16) sC1V[tid] = 0.0f;
    }
    __syncthreads();

    const int atom_base = blockIdx.x * 64 + wid * 16;
    const int tile_id = atom_base >> 4;
    const int g = lane >> 2, t = lane & 3;
    const int ig = atom_base + g, ig8 = atom_base + g + 8;
    const bool ok_g  = (ig  < Np && orig_of[ig]  >= 0);
    const bool ok_g8 = (ig8 < Np && orig_of[ig8] >= 0);

    const float sc_g  = (!TWO_L && ok_g)  ? (W.scale * __ldg(sw_in + ig))  : 0.0f;
    const float sc_g8 = (!TWO_L && ok_g8) ? (W.scale * __ldg(sw_in + ig8)) : 0.0f;
    float dsm_g[WX_M] = {}, dsm_g8[WX_M] = {};
    if constexpr (TWO_L) {
        if (ok_g) {
            const uint4 dsq = __ldg(dSend_q + ig);
            unp_h2(dsq.x, dsm_g[0], dsm_g[1]); unp_h2(dsq.y, dsm_g[2], dsm_g[3]);
        }
        if (ok_g8) {
            const uint4 dsq = __ldg(dSend_q + ig8);
            unp_h2(dsq.x, dsm_g8[0], dsm_g8[1]); unp_h2(dsq.y, dsm_g8[2], dsm_g8[3]);
        }
    } else if constexpr (VAR_CM) {
#pragma unroll
        for (int cm = 0; cm < 4; ++cm) {
            if (cm < cm_n) {
                dsm_g[cm]  = ok_g  ? __ldg(dXm_in + (size_t)ig  * cm_n + cm) : 0.0f;
                dsm_g8[cm] = ok_g8 ? __ldg(dXm_in + (size_t)ig8 * cm_n + cm) : 0.0f;
            }
        }
    } else {
#pragma unroll
        for (int cm = 0; cm < B2P_CM; ++cm) {
            dsm_g[cm]  = ok_g  ? __ldg(dXm_in + (size_t)ig  * B2P_CM + cm) : 0.0f;
            dsm_g8[cm] = ok_g8 ? __ldg(dXm_in + (size_t)ig8 * B2P_CM + cm) : 0.0f;
        }
    }
    const float4 dvs_g  = (!TWO_L && B2P_CV > 0 && ok_g)  ? __ldg(dVs_in + ig)  : make_float4(0,0,0,0);
    const float4 dvs_g8 = (!TWO_L && B2P_CV > 0 && ok_g8) ? __ldg(dVs_in + ig8) : make_float4(0,0,0,0);

    float dz[HT][4];
#pragma unroll
    for (int nt = 0; nt < HT; ++nt) {
        const uint2 su = __ldg(Sd_tc + ((size_t)tile_id * HT + nt) * 32 + lane);
        float sd[4]; unp_h2(su.x, sd[0], sd[1]); unp_h2(su.y, sd[2], sd[3]);
        const int h0 = 8 * nt + 2 * t, h1 = h0 + 1;
        float dh0 = 0.0f, dh1 = 0.0f, dh2 = 0.0f, dh3 = 0.0f;
        if constexpr (TWO_L) {
            if (ok_g)  unp_h2(__ldg(reinterpret_cast<const uint32_t*>(dHh16 + (size_t)nt * Np + ig)  + t), dh0, dh1);
            if (ok_g8) unp_h2(__ldg(reinterpret_cast<const uint32_t*>(dHh16 + (size_t)nt * Np + ig8) + t), dh2, dh3);
        } else {
            dh0 = sc_g  * sU1[h0]; dh1 = sc_g  * sU1[h1];
            dh2 = sc_g8 * sU1[h0]; dh3 = sc_g8 * sU1[h1];
        }
        if constexpr (VAR_CM) {
#pragma unroll
            for (int cm = 0; cm < 4; ++cm) {
                if (cm < cm_n) {
                    const float wx0 = sWx[cm * H + h0], wx1 = sWx[cm * H + h1];
                    dh0 = fmaf(dsm_g[cm],  wx0, dh0); dh1 = fmaf(dsm_g[cm],  wx1, dh1);
                    dh2 = fmaf(dsm_g8[cm], wx0, dh2); dh3 = fmaf(dsm_g8[cm], wx1, dh3);
                }
            }
        } else {
#pragma unroll
            for (int cm = 0; cm < WX_M; ++cm) {
                const float wx0 = sWx[cm * H + h0], wx1 = sWx[cm * H + h1];
                dh0 = fmaf(dsm_g[cm],  wx0, dh0); dh1 = fmaf(dsm_g[cm],  wx1, dh1);
                dh2 = fmaf(dsm_g8[cm], wx0, dh2); dh3 = fmaf(dsm_g8[cm], wx1, dh3);
            }
        }
        dz[nt][0] = dh0 * sd[0]; dz[nt][1] = dh1 * sd[1];
        dz[nt][2] = dh2 * sd[2]; dz[nt][3] = dh3 * sd[3];
    }

    float df[DT][4] = {};
    float dfx[DT][4] = {};
#pragma unroll
    for (int ks = 0; ks < HK; ++ks) {
        uint32_t ah[4], al[4];
        ws_frag<PREC>(dz[2 * ks], dz[2 * ks + 1], ah, al);
#pragma unroll
        for (int nt = 0; nt < DT; ++nt)
            ws_mma_w<PREC>(df[nt], dfx[nt], ah, al, ws_ldw<PREC>(W.tc_W1T, ((size_t)ks * DT + nt) * 32 + lane));
    }
    if constexpr (PREC >= 2) {
#pragma unroll
        for (int nt = 0; nt < DT; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) df[nt][e] = fmaf(dfx[nt][e], 1.0f / 2048.0f, df[nt][e]);
    }

    float* so = sOut[wid];
    auto store_dg = [&](int lm, const float (&d0)[4], const float (&d1v)[4]) {
        so[g * 16 + 2 * t]     = d0[0];  so[g * 16 + 2 * t + 1]     = d0[1];
        so[(g+8) * 16 + 2 * t] = d0[2];  so[(g+8) * 16 + 2 * t + 1] = d0[3];
        if constexpr (HAS_HI) {
            so[g * 16 + 8 + 2 * t]     = d1v[0]; so[g * 16 + 8 + 2 * t + 1]     = d1v[1];
            so[(g+8) * 16 + 8 + 2 * t] = d1v[2]; so[(g+8) * 16 + 8 + 2 * t + 1] = d1v[3];
        }
        __syncwarp();
        const int a_w = lane >> 1, h_w = lane & 1, ia = atom_base + a_w;
        const bool ok_a = (ia < Np && orig_of[ia] >= 0);
        if constexpr (SP == 0) {
            const float* p = so + a_w * 16 + h_w * 8;
            if constexpr (DG_MODE == 0) {
                dG_c0_f32[((size_t)ia * 9 + lm) * 4 + h_w * 2 + 0] = ok_a ? make_float4(p[0], p[1], p[2], p[3]) : make_float4(0,0,0,0);
                dG_c0_f32[((size_t)ia * 9 + lm) * 4 + h_w * 2 + 1] = ok_a ? make_float4(p[4], p[5], p[6], p[7]) : make_float4(0,0,0,0);
            } else {
                dG_c0_16[((size_t)ia * 9 + lm) * 2 + h_w] = ok_a ?
                    make_uint4(pk_h2(p[0],p[1]), pk_h2(p[2],p[3]), pk_h2(p[4],p[5]), pk_h2(p[6],p[7])) : make_uint4(0,0,0,0);
            }
        } else {
#pragma unroll
            for (int f = 0; f < 2; ++f) {
                const int fc = h_w * 2 + f;
                if (fc >= FC_SLOTS) continue;
                const float* q = so + a_w * 16 + fc * 4;
                if constexpr (DG_F32 || DG_I16) {
                    const float4 fv = ok_a ? make_float4(q[0], q[1], q[2], q[3]) : make_float4(0,0,0,0);
                    if constexpr (DG_I16) {
                        if (lm < 8) sDg_f32[wid][fc][a_w][lm & 3] = fv;
                    } else if constexpr (STAGE_DG_F32) {
                        if (lm < 8) {
                            sDg_f32[wid][fc][a_w][lm & 3] = fv;
                        } else {
                            if (fc < SP_SLOTS) dG_sp_f32[((size_t)fc * Np + ia) * 9 + 8] = fv;
                            else               dG_c0_f32[(size_t)ia * 9 + 8] = fv;
                        }
                    } else {
                        if (fc < SP_SLOTS) dG_sp_f32[((size_t)fc * Np + ia) * 9 + lm] = fv;
                        else               dG_c0_f32[(size_t)ia * 9 + lm] = fv;
                    }
                } else {
                    if constexpr (STAGE_DG) {
                        if (lm < 8) {
                            const uint2 uv = ok_a
                                ? make_uint2(pk_h2(q[0], q[1]), pk_h2(q[2], q[3]))
                                : make_uint2(0u, 0u);
                            sDg[wid][fc][a_w][lm] = uv;
                        }
                    } else {
                        const uint2 uv = ok_a
                            ? make_uint2(pk_h2(q[0], q[1]), pk_h2(q[2], q[3]))
                            : make_uint2(0u, 0u);
                        if (fc < SP_SLOTS) reinterpret_cast<uint2*>(dG_sp_16 + ((size_t)fc * Np + ia) * 5)[lm] = uv;
                        else               reinterpret_cast<uint2*>(dG_c0_16 + (size_t)ia * 5)[lm] = uv;
                    }
                }
            }
            if constexpr (DG_I16) {
                if (lm == 3) {
                    __syncwarp();
                    const int a_f = lane & 15, f_off = lane >> 4;
#pragma unroll
                    for (int f2 = 0; f2 < SP_SLOTS; f2 += 2) {
                        const int fc = f2 + f_off;
                        float mx = 0.0f;
#pragma unroll
                        for (int l = 0; l < 4; ++l) {
                            const float4 vl = sDg_f32[wid][fc][a_f][l];
                            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(vl.x), fabsf(vl.y)), fmaxf(fabsf(vl.z), fabsf(vl.w))));
                        }
                        const float sc0 = mx * (1.0f / 32767.0f);
                        const float isc = (mx > 0.0f) ? (32767.0f / mx) : 0.0f;
                        sDgScale[wid][fc][a_f] = sc0;
                        const size_t dst = ((size_t)fc * Np + atom_base + a_f) * 5;
                        {
                            const float4 v0 = sDg_f32[wid][fc][a_f][0], v1 = sDg_f32[wid][fc][a_f][1];
                            dG_sp_16[dst + 0] = make_uint4(pk_i16(v0.x, v0.y, isc), pk_i16(v0.z, v0.w, isc),
                                                           pk_i16(v1.x, v1.y, isc), pk_i16(v1.z, v1.w, isc));
                        }
                        {
                            const float4 v2 = sDg_f32[wid][fc][a_f][2], v3 = sDg_f32[wid][fc][a_f][3];
                            dG_sp_16[dst + 1] = make_uint4(pk_i16(v2.x, v2.y, isc), pk_i16(v2.z, v2.w, isc),
                                                           pk_i16(v3.x, v3.y, isc), pk_i16(v3.z, v3.w, isc));
                        }
                    }
                } else if (lm == 8) {
                    const int a_f = lane & 15, f_off = lane >> 4;
                    const int ia = atom_base + a_f;
                    const bool ok_f = (ia < Np && orig_of[ia] >= 0);
#pragma unroll
                    for (int f2 = 0; f2 < SP_SLOTS; f2 += 2) {
                        const int fc = f2 + f_off;
                        const float* q = so + a_f * 16 + fc * 4;
                        const float4 v4 = ok_f ? make_float4(q[0], q[1], q[2], q[3]) : make_float4(0,0,0,0);
                        float mx = fmaxf(fmaxf(fabsf(v4.x), fabsf(v4.y)), fmaxf(fabsf(v4.z), fabsf(v4.w)));
#pragma unroll
                        for (int l = 0; l < 4; ++l) {
                            const float4 vl = sDg_f32[wid][fc][a_f][l];
                            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(vl.x), fabsf(vl.y)), fmaxf(fabsf(vl.z), fabsf(vl.w))));
                        }
                        const float sc1 = mx * (1.0f / 32767.0f);
                        const float isc = (mx > 0.0f) ? (32767.0f / mx) : 0.0f;
                        const float sc0 = sDgScale[wid][fc][a_f];
                        const size_t dst = ((size_t)fc * Np + atom_base + a_f) * 5;
                        {
                            const float4 v0 = sDg_f32[wid][fc][a_f][0], v1 = sDg_f32[wid][fc][a_f][1];
                            dG_sp_16[dst + 2] = make_uint4(pk_i16(v0.x, v0.y, isc), pk_i16(v0.z, v0.w, isc),
                                                           pk_i16(v1.x, v1.y, isc), pk_i16(v1.z, v1.w, isc));
                        }
                        {
                            const float4 v2 = sDg_f32[wid][fc][a_f][2], v3 = sDg_f32[wid][fc][a_f][3];
                            dG_sp_16[dst + 3] = make_uint4(pk_i16(v2.x, v2.y, isc), pk_i16(v2.z, v2.w, isc),
                                                           pk_i16(v3.x, v3.y, isc), pk_i16(v3.z, v3.w, isc));
                        }
                        dG_sp_16[dst + 4] = make_uint4(pk_i16(v4.x, v4.y, isc), pk_i16(v4.z, v4.w, isc),
                                                       __float_as_uint(sc0), __float_as_uint(sc1));
                    }
                }
            } else if constexpr (STAGE_DG_F32) {
                if (lm == 3 || lm == 7) {
                    __syncwarp();
                    const int lm_base = lm - 3;
#pragma unroll
                    for (int fc = 0; fc < SP_SLOTS; ++fc) {
                        for (int idx = lane; idx < 64; idx += 32) {
                            const int a_f = idx >> 2, l_f = idx & 3;
                            dG_sp_f32[((size_t)fc * Np + atom_base + a_f) * 9 + lm_base + l_f] = sDg_f32[wid][fc][a_f][l_f];
                        }
                    }
                }
            }
        }
        __syncwarp();
    };

    auto red4_dgvx = [&](int sl, float (&sg)[4], float (&sg8)[4]) {
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            sg[n]  += __shfl_xor_sync(0xffffffffu, sg[n],  1);
            sg[n]  += __shfl_xor_sync(0xffffffffu, sg[n],  2);
            sg8[n] += __shfl_xor_sync(0xffffffffu, sg8[n], 1);
            sg8[n] += __shfl_xor_sync(0xffffffffu, sg8[n], 2);
        }
        if (t == 0) {
            if constexpr (DG_MODE == 0) {
                if (ok_g)  W.dGvx_f[(size_t)ig  * 12 + sl] = make_float4(sg[0],  sg[1],  sg[2],  sg[3]);
                if (ok_g8) W.dGvx_f[(size_t)ig8 * 12 + sl] = make_float4(sg8[0], sg8[1], sg8[2], sg8[3]);
            } else {
                if (ok_g)  reinterpret_cast<uint2*>(W.dGvx_16 + (size_t)ig  * 6)[sl] = make_uint2(pk_h2(sg[0],  sg[1]),  pk_h2(sg[2],  sg[3]));
                if (ok_g8) reinterpret_cast<uint2*>(W.dGvx_16 + (size_t)ig8 * 6)[sl] = make_uint2(pk_h2(sg8[0], sg8[1]), pk_h2(sg8[2], sg8[3]));
            }
        }
    };

    // lm = 0 -> C1_0^T
    {
        uint32_t ah[4], al[4];
        float z0[4] = {};
        if constexpr (C == 16) ws_frag<PREC>(df[0], df[1], ah, al);
        else                   ws_frag<PREC>(df[0], z0,    ah, al);
        float d0[4] = {}, d0x[4] = {}, d1v[4] = {}, d1x[4] = {};
        ws_mma_w<PREC>(d0,  d0x, ah, al, ws_ldw<PREC>(W.tc_C0T, ((size_t)zt * 2 + 0) * 32 + lane));
        if constexpr (HAS_HI)
            ws_mma_w<PREC>(d1v, d1x, ah, al, ws_ldw<PREC>(W.tc_C0T, ((size_t)zt * 2 + 1) * 32 + lane));
        if constexpr (PREC >= 2) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                d0[e] = fmaf(d0x[e], 1.0f/2048.0f, d0[e]);
                if constexpr (HAS_HI) d1v[e] = fmaf(d1x[e], 1.0f/2048.0f, d1v[e]);
            }
        }
        store_dg(0, d0, d1v);
        if constexpr (C0 == 1) {
            if (W.l0vec) {
                float sg[4] = {}, sg8[4] = {};
                const float* cv0 = W.C1v_0 + (size_t)zt * 4 * C;
                constexpr int CT = C / 8;
#pragma unroll
                for (int nt = 0; nt < CT; ++nt) {
                    const int c0 = 8 * nt + 2 * t, c1 = c0 + 1;
#pragma unroll
                    for (int n = 0; n < 4; ++n) {
                        const float w0 = __ldg(cv0 + n * C + c0), w1 = __ldg(cv0 + n * C + c1);
                        sg[n]  = fmaf(df[nt][0], w0, fmaf(df[nt][1], w1, sg[n]));
                        sg8[n] = fmaf(df[nt][2], w0, fmaf(df[nt][3], w1, sg8[n]));
                    }
                }
                red4_dgvx(0, sg, sg8);
            }
        }
    }

    auto rd_pq1 = [&](int m, int nt, float (&v)[4]) {
        if constexpr (TWO_L && ANG_REPLAY > 0 && C0 == 0 && NB == 4 && (SP == 2 || SP == 3)) {
            uint32_t ah[4] = {}, al[4] = {};
            if constexpr (ANG_REPLAY == 1 && SP == 2) {
                const uint2 raw = __ldg(PQ1_tc + ((size_t)tile_id * 3 + m) * 32 + lane);
                ah[0] = raw.x; ah[1] = raw.y;
            } else if constexpr (ANG_REPLAY == 2 && SP == 2) {
                const uint4 raw = __ldg(reinterpret_cast<const uint4*>(PQ1_tc) + ((size_t)tile_id * 3 + m) * 32 + lane);
                ah[0] = raw.x; ah[1] = raw.y; al[0] = raw.z; al[1] = raw.w;
            } else if constexpr (ANG_REPLAY == 1 && SP == 3) {
                const uint4 raw = __ldg(reinterpret_cast<const uint4*>(PQ1_tc) + ((size_t)tile_id * 3 + m) * 32 + lane);
                ah[0] = raw.x; ah[1] = raw.y; ah[2] = raw.z; ah[3] = raw.w;
            }
            float d[4] = {}, dx[4] = {};
            ws_mma_w<PREC>(d, dx, ah, al, ws_ldw<PREC>(W.tc_C1, ((size_t)zt * NPT + nt) * 32 + lane));
#pragma unroll
            for (int e = 0; e < 4; ++e) v[e] = (PREC >= 2) ? fmaf(dx[e], 1.0f / 2048.0f, d[e]) : d[e];
        } else {
            const uint2 u = __ldg(PQ1_tc + (((size_t)tile_id * 3 + m) * NPT + nt) * 32 + lane);
            unp_h2(u.x, v[0], v[1]); unp_h2(u.y, v[2], v[3]);
        }
    };
    auto rd_pq2 = [&](int m, int nt, float (&v)[4]) {
        if constexpr (TWO_L && ANG_REPLAY > 0 && C0 == 0 && NB == 4 && (SP == 2 || SP == 3)) {
            uint32_t ah[4] = {}, al[4] = {};
            if constexpr (ANG_REPLAY == 1 && SP == 2) {
                const uint2 raw = __ldg(PQ2_tc + ((size_t)tile_id * 5 + m) * 32 + lane);
                ah[0] = raw.x; ah[1] = raw.y;
            } else if constexpr (ANG_REPLAY == 2 && SP == 2) {
                const uint4 raw = __ldg(reinterpret_cast<const uint4*>(PQ2_tc) + ((size_t)tile_id * 5 + m) * 32 + lane);
                ah[0] = raw.x; ah[1] = raw.y; al[0] = raw.z; al[1] = raw.w;
            } else if constexpr (ANG_REPLAY == 1 && SP == 3) {
                const uint4 raw = __ldg(reinterpret_cast<const uint4*>(PQ2_tc) + ((size_t)tile_id * 5 + m) * 32 + lane);
                ah[0] = raw.x; ah[1] = raw.y; ah[2] = raw.z; ah[3] = raw.w;
            }
            float d[4] = {}, dx[4] = {};
            ws_mma_w<PREC>(d, dx, ah, al, ws_ldw<PREC>(W.tc_C2, ((size_t)zt * NPT + nt) * 32 + lane));
#pragma unroll
            for (int e = 0; e < 4; ++e) v[e] = (PREC >= 2) ? fmaf(dx[e], 1.0f / 2048.0f, d[e]) : d[e];
        } else {
            const uint2 u = __ldg(PQ2_tc + (((size_t)tile_id * 5 + m) * NPT + nt) * 32 + lane);
            unp_h2(u.x, v[0], v[1]); unp_h2(u.y, v[2], v[3]);
        }
    };

    float df1_l[4], df2_l[4];
    if constexpr (C == 16) {
#pragma unroll
        for (int e = 0; e < 4; ++e) { df1_l[e] = df[2][e]; df2_l[e] = df[3][e]; }
    } else {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float sh = __shfl_xor_sync(0xffffffffu, df[1][e], 2);
            df1_l[e] = (t < 2) ? df[1][e] : sh;
            df2_l[e] = (t >= 2) ? df[1][e] : sh;
        }
    }

    // Compute K3 path-0 adjoints in-lane (for C==16, defer a2->da2 and stage dr2 in 0-bank-conflict sDr2 -> REG<=128, STACK:0 at 4 blk/SM!)
    float dp1[3][4] = {}, dq1[3][4] = {}, dr2[STAGE_DR2 ? 1 : 5][4] = {};
    if constexpr (C == 16) {
        float p1[3][4], q1[3][4], r2[5][4];
#pragma unroll
        for (int m = 0; m < 3; ++m) { rd_pq1(m, 2, p1[m]); rd_pq1(m, 3, q1[m]); }
#pragma unroll
        for (int m = 0; m < 5; ++m) rd_pq2(m, 2, r2[m]);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float rv[5] = {r2[0][e], r2[1][e], r2[2][e], r2[3][e], r2[4][e]};
            float M[9]; ws_l2mat(rv, M);
            const float xb0 = df[4][e];
            const float pp[3] = {p1[0][e], p1[1][e], p1[2][e]}, qq[3] = {q1[0][e], q1[1][e], q1[2][e]};
#pragma unroll
            for (int a_ = 0; a_ < 3; ++a_) {
                dp1[a_][e] = xb0 * (M[3*a_+0]*qq[0] + M[3*a_+1]*qq[1] + M[3*a_+2]*qq[2]);
                dq1[a_][e] = xb0 * (M[0+a_]*pp[0]   + M[3+a_]*pp[1]   + M[6+a_]*pp[2]);
            }
            float dM[9];
#pragma unroll
            for (int a_ = 0; a_ < 3; ++a_)
#pragma unroll
                for (int b_ = 0; b_ < 3; ++b_) dM[3*a_+b_] = xb0 * pp[a_] * qq[b_];
            float dr5[5]; ws_l2mat_adj(dM, dr5);
#pragma unroll
            for (int m = 0; m < 5; ++m) {
                if constexpr (STAGE_DR2) sDr2[wid][m][e][lane] = dr5[m];
                else                     dr2[m][e] = dr5[m];
            }
        }
    } else {
        float p1[3][4], q1[3][4], ra[5][4];
#pragma unroll
        for (int m = 0; m < 3; ++m) {
            rd_pq1(m, 1, p1[m]);
#pragma unroll
            for (int e = 0; e < 4; ++e) q1[m][e] = __shfl_xor_sync(0xffffffffu, p1[m][e], 2);
        }
#pragma unroll
        for (int m = 0; m < 5; ++m) rd_pq2(m, 1, ra[m]);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            if (t < 2) {
                const float rv[5] = {ra[0][e], ra[1][e], ra[2][e], ra[3][e], ra[4][e]};
                float M[9]; ws_l2mat(rv, M);
                const float xb0 = df[2][e];
                const float pp[3] = {p1[0][e], p1[1][e], p1[2][e]}, qq[3] = {q1[0][e], q1[1][e], q1[2][e]};
#pragma unroll
                for (int a_ = 0; a_ < 3; ++a_) {
                    dp1[a_][e] = xb0 * (M[3*a_+0]*qq[0] + M[3*a_+1]*qq[1] + M[3*a_+2]*qq[2]);
                    dq1[a_][e] = xb0 * (M[0+a_]*pp[0]   + M[3+a_]*pp[1]   + M[6+a_]*pp[2]);
                }
                float dM[9];
#pragma unroll
                for (int a_ = 0; a_ < 3; ++a_)
#pragma unroll
                    for (int b_ = 0; b_ < 3; ++b_) dM[3*a_+b_] = xb0 * pp[a_] * qq[b_];
                float dr5[5]; ws_l2mat_adj(dM, dr5);
#pragma unroll
                for (int m = 0; m < 5; ++m) dr2[m][e] = dr5[m];
            } else {
                const float av[5] = {ra[0][e], ra[1][e], ra[2][e], ra[3][e], ra[4][e]};
                float MA[9], dMA[9]; ws_l2mat(av, MA);
                const float xb1 = 3.0f * df[2][e];
#pragma unroll
                for (int a_ = 0; a_ < 3; ++a_)
#pragma unroll
                    for (int b_ = 0; b_ < 3; ++b_)
                        dMA[3*a_+b_] = xb1 * (MA[3*a_+0]*MA[0+b_] + MA[3*a_+1]*MA[3+b_] + MA[3*a_+2]*MA[6+b_]);
                float da5[5]; ws_l2mat_adj(dMA, da5);
#pragma unroll
                for (int m = 0; m < 5; ++m) dr2[m][e] = da5[m];
            }
        }
#pragma unroll
        for (int m = 0; m < 3; ++m) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float dq_hi = __shfl_xor_sync(0xffffffffu, dq1[m][e], 2);
                dp1[m][e] = (t < 2) ? dp1[m][e] : dq_hi;
            }
        }
    }

    // lm = 1..3 -> C1F_1^T (+ optional dVs * C1V!)
    for (int m = 0; m < 3; ++m) {
        float d0[4] = {}, d0x[4] = {}, d1v[4] = {}, d1x[4] = {};
        float sg_v[C0 == 1 ? 2 : 1][4] = {}, sg8_v[C0 == 1 ? 2 : 1][4] = {};
        if constexpr (C == 16) {
            float p0[4], q0[4], dp0[4], dq0[4];
            rd_pq1(m, 0, p0); rd_pq1(m, 1, q0);
#pragma unroll
            for (int e = 0; e < 4; ++e) { dp0[e] = df1_l[e] * q0[e]; dq0[e] = df1_l[e] * p0[e]; }
            uint32_t ah[4], al[4];
            ws_frag<PREC>(dp0, dq0, ah, al);
            ws_mma_w<PREC>(d0,  d0x, ah, al, ws_ldw<PREC>(W.tc_C1T, ((size_t)zt * 4 + 0) * 32 + lane));
            if constexpr (HAS_HI) ws_mma_w<PREC>(d1v, d1x, ah, al, ws_ldw<PREC>(W.tc_C1T, ((size_t)zt * 4 + 1) * 32 + lane));
            ws_frag<PREC>(dp1[m], dq1[m], ah, al);
            ws_mma_w<PREC>(d0,  d0x, ah, al, ws_ldw<PREC>(W.tc_C1T, ((size_t)zt * 4 + 2) * 32 + lane));
            if constexpr (HAS_HI) ws_mma_w<PREC>(d1v, d1x, ah, al, ws_ldw<PREC>(W.tc_C1T, ((size_t)zt * 4 + 3) * 32 + lane));
            if constexpr (C0 == 1) {
                if (W.l0vec) {
                    const float* cv1 = W.C1vF_1 + (size_t)zt * 8 * NP1;
                    const int c0 = 2 * t, c1 = c0 + 1;
                    for (int blk = 0; blk < 2; ++blk) {
#pragma unroll
                        for (int n = 0; n < 4; ++n) {
                            const float* rw = cv1 + (blk * 4 + n) * NP1;
                            sg_v[blk][n]  = fmaf(dp0[0],    __ldg(rw + 0  + c0), fmaf(dp0[1],    __ldg(rw + 0  + c1),
                                            fmaf(dq0[0],    __ldg(rw + 8  + c0), fmaf(dq0[1],    __ldg(rw + 8  + c1),
                                            fmaf(dp1[m][0], __ldg(rw + 16 + c0), fmaf(dp1[m][1], __ldg(rw + 16 + c1),
                                            fmaf(dq1[m][0], __ldg(rw + 24 + c0), dq1[m][1] * __ldg(rw + 24 + c1))))))));
                            sg8_v[blk][n] = fmaf(dp0[2],    __ldg(rw + 0  + c0), fmaf(dp0[3],    __ldg(rw + 0  + c1),
                                            fmaf(dq0[2],    __ldg(rw + 8  + c0), fmaf(dq0[3],    __ldg(rw + 8  + c1),
                                            fmaf(dp1[m][2], __ldg(rw + 16 + c0), fmaf(dp1[m][3], __ldg(rw + 16 + c1),
                                            fmaf(dq1[m][2], __ldg(rw + 24 + c0), dq1[m][3] * __ldg(rw + 24 + c1))))))));
                        }
                    }
                }
            }
        } else {
            float pq0[4], dpq0[4];
            rd_pq1(m, 0, pq0);
#pragma unroll
            for (int e = 0; e < 4; ++e) dpq0[e] = df1_l[e] * __shfl_xor_sync(0xffffffffu, pq0[e], 2);
            uint32_t ah[4], al[4];
            ws_frag<PREC>(dpq0, dp1[m], ah, al);
            ws_mma_w<PREC>(d0,  d0x, ah, al, ws_ldw<PREC>(W.tc_C1T, ((size_t)zt * 2 + 0) * 32 + lane));
            if constexpr (HAS_HI) ws_mma_w<PREC>(d1v, d1x, ah, al, ws_ldw<PREC>(W.tc_C1T, ((size_t)zt * 2 + 1) * 32 + lane));
            if constexpr (C0 == 1) {
                if (W.l0vec) {
                    const float* cv1 = W.C1vF_1 + (size_t)zt * 8 * NP1;
                    const int c0 = 2 * t, c1 = c0 + 1;
                    for (int blk = 0; blk < 2; ++blk) {
#pragma unroll
                        for (int n = 0; n < 4; ++n) {
                            const float* rw = cv1 + (blk * 4 + n) * NP1;
                            sg_v[blk][n]  = fmaf(dpq0[0],   __ldg(rw + 0 + c0), fmaf(dpq0[1],   __ldg(rw + 0 + c1),
                                            fmaf(dp1[m][0], __ldg(rw + 8 + c0), dp1[m][1] * __ldg(rw + 8 + c1))));
                            sg8_v[blk][n] = fmaf(dpq0[2],   __ldg(rw + 0 + c0), fmaf(dpq0[3],   __ldg(rw + 0 + c1),
                                            fmaf(dp1[m][2], __ldg(rw + 8 + c0), dp1[m][3] * __ldg(rw + 8 + c1))));
                        }
                    }
                }
            }
        }
        if constexpr (PREC >= 2) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                d0[e] = fmaf(d0x[e], 1.0f/2048.0f, d0[e]);
                if constexpr (HAS_HI) d1v[e] = fmaf(d1x[e], 1.0f/2048.0f, d1v[e]);
            }
        }
        float vg_l[4] = {}, vg8_l[4] = {};
        if constexpr (TWO_L) {
            if (ok_g) {
                const uint32_t vs_u = (m == 0) ? __ldg(dSend_q + ig).z : ((m == 1) ? __ldg(dSend_q + ig).w : __ldg(dSend_vz + ig));
                unp_h2(vs_u, vg_l[0], vg_l[1]);
                if (!W.b2r || W.b2r_vr) {
                    const uint4 dvr_u = __ldg(dVr16 + ig);
                    const uint32_t vr_u = (m == 0) ? dvr_u.x : ((m == 1) ? dvr_u.y : dvr_u.z);
                    unp_h2(vr_u, vg_l[2], vg_l[3]);
                }
            }
            if (ok_g8) {
                const uint32_t vs_u = (m == 0) ? __ldg(dSend_q + ig8).z : ((m == 1) ? __ldg(dSend_q + ig8).w : __ldg(dSend_vz + ig8));
                unp_h2(vs_u, vg8_l[0], vg8_l[1]);
                if (!W.b2r || W.b2r_vr) {
                    const uint4 dvr_u = __ldg(dVr16 + ig8);
                    const uint32_t vr_u = (m == 0) ? dvr_u.x : ((m == 1) ? dvr_u.y : dvr_u.z);
                    unp_h2(vr_u, vg8_l[2], vg8_l[3]);
                }
            }
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float c0 = sC1V[q * 16 + 2 * t],     c1 = sC1V[q * 16 + 2 * t + 1];
                d0[0]  = fmaf(vg_l[q],  c0, d0[0]);  d0[1]  = fmaf(vg_l[q],  c1, d0[1]);
                d0[2]  = fmaf(vg8_l[q], c0, d0[2]);  d0[3]  = fmaf(vg8_l[q], c1, d0[3]);
                if constexpr (HAS_HI) {
                    const float c8 = sC1V[q * 16 + 8 + 2 * t], c9 = sC1V[q * 16 + 8 + 2 * t + 1];
                    d1v[0] = fmaf(vg_l[q],  c8, d1v[0]); d1v[1] = fmaf(vg_l[q],  c9, d1v[1]);
                    d1v[2] = fmaf(vg8_l[q], c8, d1v[2]); d1v[3] = fmaf(vg8_l[q], c9, d1v[3]);
                }
            }
            if constexpr (HAS_EXT) {
                if ((!W.b2r || W.b2r_vr) && W.Crv > 2) {
                    if (ok_g) {
                        const uint4 dvr2_u = __ldg(dVr16 + (size_t)Np + ig);
                        unp_h2((m == 0) ? dvr2_u.x : ((m == 1) ? dvr2_u.y : dvr2_u.z), vg_l[0], vg_l[1]);
                    } else {
                        vg_l[0] = 0.0f; vg_l[1] = 0.0f;
                    }
                    if (ok_g8) {
                        const uint4 dvr2_u = __ldg(dVr16 + (size_t)Np + ig8);
                        unp_h2((m == 0) ? dvr2_u.x : ((m == 1) ? dvr2_u.y : dvr2_u.z), vg8_l[0], vg8_l[1]);
                    } else {
                        vg8_l[0] = 0.0f; vg8_l[1] = 0.0f;
                    }
#pragma unroll 1
                    for (int q = 0; q < 2; ++q) {
                        const float c0 = sC1Vr2[q * 16 + 2 * t], c1 = sC1Vr2[q * 16 + 2 * t + 1];
                        const float v0 = (q == 0) ? vg_l[0] : vg_l[1];
                        const float v8 = (q == 0) ? vg8_l[0] : vg8_l[1];
                        d0[0] = fmaf(v0, c0, d0[0]); d0[1] = fmaf(v0, c1, d0[1]);
                        d0[2] = fmaf(v8, c0, d0[2]); d0[3] = fmaf(v8, c1, d0[3]);
                        if constexpr (HAS_HI) {
                            const float c8 = sC1Vr2[q * 16 + 8 + 2 * t], c9 = sC1Vr2[q * 16 + 8 + 2 * t + 1];
                            d1v[0] = fmaf(v0, c8, d1v[0]); d1v[1] = fmaf(v0, c9, d1v[1]);
                            d1v[2] = fmaf(v8, c8, d1v[2]); d1v[3] = fmaf(v8, c9, d1v[3]);
                        }
                    }
                }
                if (W.l1_eqgate) {
                    if (ok_g) {
                        const uint2 eu = __ldg(W.eq_evb16 + (size_t)m * Np + ig);
                        unp_h2(eu.x, vg_l[0], vg_l[1]); unp_h2(eu.y, vg_l[2], vg_l[3]);
                    } else {
                        vg_l[0] = 0.0f; vg_l[1] = 0.0f; vg_l[2] = 0.0f; vg_l[3] = 0.0f;
                    }
                    if (ok_g8) {
                        const uint2 eu = __ldg(W.eq_evb16 + (size_t)m * Np + ig8);
                        unp_h2(eu.x, vg8_l[0], vg8_l[1]); unp_h2(eu.y, vg8_l[2], vg8_l[3]);
                    } else {
                        vg8_l[0] = 0.0f; vg8_l[1] = 0.0f; vg8_l[2] = 0.0f; vg8_l[3] = 0.0f;
                    }
#pragma unroll 1
                    for (int q = 0; q < 4; ++q) {
                        const float c0 = sC1Ev[q * 16 + 2 * t], c1 = sC1Ev[q * 16 + 2 * t + 1];
                        const float v0 = (q == 0) ? vg_l[0] : ((q == 1) ? vg_l[1] : ((q == 2) ? vg_l[2] : vg_l[3]));
                        const float v8 = (q == 0) ? vg8_l[0] : ((q == 1) ? vg8_l[1] : ((q == 2) ? vg8_l[2] : vg8_l[3]));
                        d0[0] = fmaf(v0, c0, d0[0]); d0[1] = fmaf(v0, c1, d0[1]);
                        d0[2] = fmaf(v8, c0, d0[2]); d0[3] = fmaf(v8, c1, d0[3]);
                        if constexpr (HAS_HI) {
                            const float c8 = sC1Ev[q * 16 + 8 + 2 * t], c9 = sC1Ev[q * 16 + 8 + 2 * t + 1];
                            d1v[0] = fmaf(v0, c8, d1v[0]); d1v[1] = fmaf(v0, c9, d1v[1]);
                            d1v[2] = fmaf(v8, c8, d1v[2]); d1v[3] = fmaf(v8, c9, d1v[3]);
                        }
                    }
                }
            }
        } else if constexpr (B2P_CV > 0) {
            const float dv_g  = (m == 0) ? dvs_g.x  : ((m == 1) ? dvs_g.y  : dvs_g.z);
            const float dv_g8 = (m == 0) ? dvs_g8.x : ((m == 1) ? dvs_g8.y : dvs_g8.z);
            vg_l[0] = dv_g; vg8_l[0] = dv_g8;
            const float c0 = sC1V[2 * t], c1 = sC1V[2 * t + 1];
            d0[0]  = fmaf(dv_g,  c0, d0[0]);  d0[1]  = fmaf(dv_g,  c1, d0[1]);
            d0[2]  = fmaf(dv_g8, c0, d0[2]);  d0[3]  = fmaf(dv_g8, c1, d0[3]);
            if constexpr (HAS_HI) {
                const float c8 = sC1V[8 + 2 * t], c9 = sC1V[8 + 2 * t + 1];
                d1v[0] = fmaf(dv_g,  c8, d1v[0]); d1v[1] = fmaf(dv_g,  c9, d1v[1]);
                d1v[2] = fmaf(dv_g8, c8, d1v[2]); d1v[3] = fmaf(dv_g8, c9, d1v[3]);
            }
        }
        store_dg(1 + m, d0, d1v);
        if constexpr (C0 == 1) {
            if (W.l0vec) {
                const float* cvv = (TWO_L || B2P_CV > 0) ? (W.C1vV + (size_t)zt * 8 * 4) : nullptr;
                for (int blk = 0; blk < 2; ++blk) {
#pragma unroll
                    for (int n = 0; n < 4; ++n) {
                        sg_v[blk][n]  += __shfl_xor_sync(0xffffffffu, sg_v[blk][n],  1);
                        sg_v[blk][n]  += __shfl_xor_sync(0xffffffffu, sg_v[blk][n],  2);
                        sg8_v[blk][n] += __shfl_xor_sync(0xffffffffu, sg8_v[blk][n], 1);
                        sg8_v[blk][n] += __shfl_xor_sync(0xffffffffu, sg8_v[blk][n], 2);
                    }
                    if (t == 0) {
                        if constexpr (TWO_L) {
#pragma unroll
                            for (int n = 0; n < 4; ++n) {
                                const float* rvv = cvv + (blk * 4 + n) * 4;
#pragma unroll
                                for (int q = 0; q < 4; ++q) {
                                    const float cvq = __ldg(rvv + q);
                                    sg_v[blk][n]  = fmaf(vg_l[q],  cvq, sg_v[blk][n]);
                                    sg8_v[blk][n] = fmaf(vg8_l[q], cvq, sg8_v[blk][n]);
                                }
                            }
                        } else if constexpr (B2P_CV > 0) {
#pragma unroll
                            for (int n = 0; n < 4; ++n) {
                                const float cv0 = __ldg(cvv + (blk * 4 + n) * 4);
                                sg_v[blk][n]  = fmaf(vg_l[0],  cv0, sg_v[blk][n]);
                                sg8_v[blk][n] = fmaf(vg8_l[0], cv0, sg8_v[blk][n]);
                            }
                        }
                        const int sl = (blk == 0 ? 1 : 4) + m;
                        if constexpr (DG_MODE == 0) {
                            if (ok_g)  W.dGvx_f[(size_t)ig  * 12 + sl] = make_float4(sg_v[blk][0],  sg_v[blk][1],  sg_v[blk][2],  sg_v[blk][3]);
                            if (ok_g8) W.dGvx_f[(size_t)ig8 * 12 + sl] = make_float4(sg8_v[blk][0], sg8_v[blk][1], sg8_v[blk][2], sg8_v[blk][3]);
                        } else {
                            if (ok_g)  reinterpret_cast<uint2*>(W.dGvx_16 + (size_t)ig  * 6)[sl] = make_uint2(pk_h2(sg_v[blk][0],  sg_v[blk][1]),  pk_h2(sg_v[blk][2],  sg_v[blk][3]));
                            if (ok_g8) reinterpret_cast<uint2*>(W.dGvx_16 + (size_t)ig8 * 6)[sl] = make_uint2(pk_h2(sg8_v[blk][0], sg8_v[blk][1]), pk_h2(sg8_v[blk][2], sg8_v[blk][3]));
                        }
                    }
                }
            }
        }
    }

    // lm = 4..8 -> C1F_2^T (compute deferred a2->da2 now that dp1/dq1/df1_l/dVs are dead!)
    float da2[C == 16 ? 5 : 1][4] = {};
    if constexpr (C == 16) {
        float a2[5][4];
#pragma unroll
        for (int m = 0; m < 5; ++m) rd_pq2(m, 3, a2[m]);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float av[5] = {a2[0][e], a2[1][e], a2[2][e], a2[3][e], a2[4][e]};
            float MA[9], dMA[9]; ws_l2mat(av, MA);
            const float xb1 = 3.0f * df[5][e];
#pragma unroll
            for (int a_ = 0; a_ < 3; ++a_)
#pragma unroll
                for (int b_ = 0; b_ < 3; ++b_)
                    dMA[3*a_+b_] = xb1 * (MA[3*a_+0]*MA[0+b_] + MA[3*a_+1]*MA[3+b_] + MA[3*a_+2]*MA[6+b_]);
            float da5[5]; ws_l2mat_adj(dMA, da5);
#pragma unroll
            for (int m = 0; m < 5; ++m) da2[m][e] = da5[m];
        }
    }
    for (int m = 0; m < 5; ++m) {
        float d0[4] = {}, d0x[4] = {}, d1v[4] = {}, d1x[4] = {};
        if constexpr (C == 16) {
            float dr_loc[4];
            if constexpr (STAGE_DR2) {
                dr_loc[0] = sDr2[wid][m][0][lane]; dr_loc[1] = sDr2[wid][m][1][lane];
                dr_loc[2] = sDr2[wid][m][2][lane]; dr_loc[3] = sDr2[wid][m][3][lane];
            } else {
                dr_loc[0] = dr2[m][0]; dr_loc[1] = dr2[m][1]; dr_loc[2] = dr2[m][2]; dr_loc[3] = dr2[m][3];
            }
            float p0[4], q0[4], dp0[4], dq0[4];
            rd_pq2(m, 0, p0); rd_pq2(m, 1, q0);
#pragma unroll
            for (int e = 0; e < 4; ++e) { dp0[e] = df2_l[e] * q0[e]; dq0[e] = df2_l[e] * p0[e]; }
            uint32_t ah[4], al[4];
            ws_frag<PREC>(dp0, dq0, ah, al);
            ws_mma_w<PREC>(d0,  d0x, ah, al, ws_ldw<PREC>(W.tc_C2T, ((size_t)zt * 4 + 0) * 32 + lane));
            if constexpr (HAS_HI) ws_mma_w<PREC>(d1v, d1x, ah, al, ws_ldw<PREC>(W.tc_C2T, ((size_t)zt * 4 + 1) * 32 + lane));
            ws_frag<PREC>(dr_loc, da2[m], ah, al);
            ws_mma_w<PREC>(d0,  d0x, ah, al, ws_ldw<PREC>(W.tc_C2T, ((size_t)zt * 4 + 2) * 32 + lane));
            if constexpr (HAS_HI) ws_mma_w<PREC>(d1v, d1x, ah, al, ws_ldw<PREC>(W.tc_C2T, ((size_t)zt * 4 + 3) * 32 + lane));
            if constexpr (C0 == 1) {
                if (W.l0vec) {
                    const float* cv2 = W.C1vF_2 + (size_t)zt * 4 * NP1;
                    const int c0 = 2 * t, c1 = c0 + 1;
                    float sg[4] = {}, sg8[4] = {};
#pragma unroll
                    for (int n = 0; n < 4; ++n) {
                        const float* rw = cv2 + n * NP1;
                        sg[n]  = fmaf(dp0[0],    __ldg(rw + 0  + c0), fmaf(dp0[1],    __ldg(rw + 0  + c1),
                                 fmaf(dq0[0],    __ldg(rw + 8  + c0), fmaf(dq0[1],    __ldg(rw + 8  + c1),
                                 fmaf(dr_loc[0], __ldg(rw + 16 + c0), fmaf(dr_loc[1], __ldg(rw + 16 + c1),
                                 fmaf(da2[m][0], __ldg(rw + 24 + c0), da2[m][1] * __ldg(rw + 24 + c1))))))));
                        sg8[n] = fmaf(dp0[2],    __ldg(rw + 0  + c0), fmaf(dp0[3],    __ldg(rw + 0  + c1),
                                 fmaf(dq0[2],    __ldg(rw + 8  + c0), fmaf(dq0[3],    __ldg(rw + 8  + c1),
                                 fmaf(dr_loc[2], __ldg(rw + 16 + c0), fmaf(dr_loc[3], __ldg(rw + 16 + c1),
                                 fmaf(da2[m][2], __ldg(rw + 24 + c0), da2[m][3] * __ldg(rw + 24 + c1))))))));
                    }
                    red4_dgvx(7 + m, sg, sg8);
                }
            }
        } else {
            float pq0[4], dpq0[4];
            rd_pq2(m, 0, pq0);
#pragma unroll
            for (int e = 0; e < 4; ++e) dpq0[e] = df2_l[e] * __shfl_xor_sync(0xffffffffu, pq0[e], 2);
            uint32_t ah[4], al[4];
            ws_frag<PREC>(dpq0, dr2[m], ah, al);
            ws_mma_w<PREC>(d0,  d0x, ah, al, ws_ldw<PREC>(W.tc_C2T, ((size_t)zt * 2 + 0) * 32 + lane));
            if constexpr (HAS_HI) ws_mma_w<PREC>(d1v, d1x, ah, al, ws_ldw<PREC>(W.tc_C2T, ((size_t)zt * 2 + 1) * 32 + lane));
            if constexpr (C0 == 1) {
                if (W.l0vec) {
                    const float* cv2 = W.C1vF_2 + (size_t)zt * 4 * NP1;
                    const int c0 = 2 * t, c1 = c0 + 1;
                    float sg[4] = {}, sg8[4] = {};
#pragma unroll
                    for (int n = 0; n < 4; ++n) {
                        const float* rw = cv2 + n * NP1;
                        sg[n]  = fmaf(dpq0[0],   __ldg(rw + 0 + c0), fmaf(dpq0[1],   __ldg(rw + 0 + c1),
                                 fmaf(dr2[m][0], __ldg(rw + 8 + c0), dr2[m][1] * __ldg(rw + 8 + c1))));
                        sg8[n] = fmaf(dpq0[2],   __ldg(rw + 0 + c0), fmaf(dpq0[3],   __ldg(rw + 0 + c1),
                                 fmaf(dr2[m][2], __ldg(rw + 8 + c0), dr2[m][3] * __ldg(rw + 8 + c1))));
                    }
                    red4_dgvx(7 + m, sg, sg8);
                }
            }
        }
        if constexpr (PREC >= 2) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                d0[e] = fmaf(d0x[e], 1.0f/2048.0f, d0[e]);
                if constexpr (HAS_HI) d1v[e] = fmaf(d1x[e], 1.0f/2048.0f, d1v[e]);
            }
        }
        if constexpr (TWO_L && HAS_EXT) {
            if (W.Cq == 1) {
                auto ld_q_m = [&](bool ok, int idx_a) -> float {
                    if (!ok) return 0.0f;
                    const uint32_t w = __ldg(reinterpret_cast<const uint32_t*>(W.b2r_dSendQ + idx_a) + (m >> 1));
                    float a, b; unp_h2(w, a, b);
                    return (m & 1) ? b : a;
                };
                const float q0 = ld_q_m(ok_g, ig), q8 = ld_q_m(ok_g8, ig8);
                const float c0 = sC1Q[2 * t], c1 = sC1Q[2 * t + 1];
                d0[0] = fmaf(q0, c0, d0[0]); d0[1] = fmaf(q0, c1, d0[1]);
                d0[2] = fmaf(q8, c0, d0[2]); d0[3] = fmaf(q8, c1, d0[3]);
                if constexpr (HAS_HI) {
                    const float c8 = sC1Q[8 + 2 * t], c9 = sC1Q[8 + 2 * t + 1];
                    d1v[0] = fmaf(q0, c8, d1v[0]); d1v[1] = fmaf(q0, c9, d1v[1]);
                    d1v[2] = fmaf(q8, c8, d1v[2]); d1v[3] = fmaf(q8, c9, d1v[3]);
                }
            }
            if (W.b2r_use_qr) {
                auto ld_qr_m = [&](bool ok, int q_idx, int idx_a) -> float {
                    if (!ok) return 0.0f;
                    const uint32_t w = __ldg(reinterpret_cast<const uint32_t*>(W.b2r_dQr + (size_t)q_idx * Np + idx_a) + (m >> 1));
                    float a, b; unp_h2(w, a, b);
                    return (m & 1) ? b : a;
                };
#pragma unroll 1
                for (int q_idx = 0; q_idx < W.Crq; ++q_idx) {
                    const float rq0 = ld_qr_m(ok_g, q_idx, ig), rq8 = ld_qr_m(ok_g8, q_idx, ig8);
                    const float* sr = (q_idx == 0) ? sC1Qr : (sC1Qr2 + (q_idx - 1) * 16);
                    const float r0 = sr[2 * t], r1 = sr[2 * t + 1];
                    d0[0] = fmaf(rq0, r0, d0[0]); d0[1] = fmaf(rq0, r1, d0[1]);
                    d0[2] = fmaf(rq8, r0, d0[2]); d0[3] = fmaf(rq8, r1, d0[3]);
                    if constexpr (HAS_HI) {
                        const float r8 = sr[8 + 2 * t], r9 = sr[8 + 2 * t + 1];
                        d1v[0] = fmaf(rq0, r8, d1v[0]); d1v[1] = fmaf(rq0, r9, d1v[1]);
                        d1v[2] = fmaf(rq8, r8, d1v[2]); d1v[3] = fmaf(rq8, r9, d1v[3]);
                    }
                }
            }
            if (W.l1_eqgate) {
                const uint32_t eu0 = ok_g  ? __ldg(W.eq_eqb16 + (size_t)m * Np + ig)  : 0u;
                const uint32_t eu8 = ok_g8 ? __ldg(W.eq_eqb16 + (size_t)m * Np + ig8) : 0u;
#pragma unroll 1
                for (int q = 0; q < 2; ++q) {
                    const float r0 = sC1Eq[q * 16 + 2 * t], r1 = sC1Eq[q * 16 + 2 * t + 1];
                    const float v0 = ok_g  ? h2_lane(eu0, q) : 0.0f;
                    const float v8 = ok_g8 ? h2_lane(eu8, q) : 0.0f;
                    d0[0] = fmaf(v0, r0, d0[0]); d0[1] = fmaf(v0, r1, d0[1]);
                    d0[2] = fmaf(v8, r0, d0[2]); d0[3] = fmaf(v8, r1, d0[3]);
                    if constexpr (HAS_HI) {
                        const float r8 = sC1Eq[q * 16 + 8 + 2 * t], r9 = sC1Eq[q * 16 + 8 + 2 * t + 1];
                        d1v[0] = fmaf(v0, r8, d1v[0]); d1v[1] = fmaf(v0, r9, d1v[1]);
                        d1v[2] = fmaf(v8, r8, d1v[2]); d1v[3] = fmaf(v8, r9, d1v[3]);
                    }
                }
            }
        }
        store_dg(4 + m, d0, d1v);
    }
    if constexpr (STAGE_DG) {
#pragma unroll
        for (int fc = 0; fc < FC_SLOTS; ++fc) {
            for (int idx = lane; idx < 80; idx += 32) {
                const int a_w = idx / 5, p5 = idx - a_w * 5;
                uint2 u0, u1;
                if (p5 < 4) {
                    u0 = sDg[wid][fc][a_w][2 * p5];
                    u1 = sDg[wid][fc][a_w][2 * p5 + 1];
                } else {
                    const int ia = atom_base + a_w;
                    const bool ok_a = (ia < Np && orig_of[ia] >= 0);
                    const float* q = sOut[wid] + a_w * 16 + fc * 4;
                    u0 = ok_a ? make_uint2(pk_h2(q[0], q[1]), pk_h2(q[2], q[3])) : make_uint2(0u, 0u);
                    u1 = make_uint2(0u, 0u);
                }
                const uint4 v4 = make_uint4(u0.x, u0.y, u1.x, u1.y);
                if (fc < SP_SLOTS) dG_sp_16[((size_t)fc * Np + atom_base) * 5 + idx] = v4;
                else               dG_c0_16[(size_t)atom_base * 5 + idx] = v4;
            }
        }
    }
    }
}

// =========================================================================
// V5 1-THREAD-PER-ATOM L=2, Sp=0, C0=4 EDGE BACKWARD (128 threads/block, 0 STACK SPILLS!)
// - Fastest on sm_100 HAS_DIR=0 (float2 __ffma2_rn, -27% vs V5b, 1.81 meV/A dev)
//   AND fastest on sm_80 ALL (HAS_DIR=0/1: -1.87 ns on Water s6n15w, 2.77 meV/A dev!).
// =========================================================================
template <bool HAS_DIR, int DG_MODE, bool R2 = false, bool PAIR_RTAB = false>
__global__ void __launch_bounds__(128) k_ws_l1_bwd_l2_c04(
    int Np, const int* __restrict__ orig_of,
    const int* __restrict__ w_off, const float4* __restrict__ vec_ws,
    const float* __restrict__ s0_in, const float4* __restrict__ sp0_in,
    const float4* __restrict__ dG_c0_f32, const uint4* __restrict__ dG_c0_16,
    WsWeights W, const float* __restrict__ Finit,
    float* __restrict__ F, float* __restrict__ dS0_out,
    float4* __restrict__ dSP0_out, uint4* __restrict__ dSP0_16_out) {
    __shared__ float4 sSpi[HAS_DIR ? 4 : 1][HAS_DIR ? 128 : 1];  // 2 KB, 0 bank conflicts
    __shared__ float4 sSh[kWsE4 ? 32 : 1];
    const int tid = threadIdx.x;
    if constexpr (kWsE4) {
        if (tid < 32) sSh[tid] = W.sh[tid];
        __syncthreads();
    }
    const int i = blockIdx.x * 128 + tid;
    if (i >= Np || orig_of[i] < 0) return;
    const int zt = (PAIR_RTAB || (kWsStoCap && W.sto_cap)) ? (kWsE4 ? (int)__float_as_uint(__ldg(W.pos_s + i).w) : W.zs[i]) : 0;
    const int w = i >> 5, lane = i & 31;
    const float4 pi = kWsE4 ? __ldg(W.pos_s + i) : make_float4(0,0,0,0);
    constexpr float S3 = 1.7320508075688772f, S5 = 2.23606797749979f, S15 = 3.872983346207417f;

    float qi[4];
    if constexpr (HAS_DIR) {
#pragma unroll
        for (int c = 0; c < 4; ++c) sSpi[c][tid] = __ldg(sp0_in + (size_t)i * 4 + c);
    } else {
        const float4 qv = __ldg(reinterpret_cast<const float4*>(s0_in + (size_t)i * 4));
        qi[0] = qv.x; qi[1] = qv.y; qi[2] = qv.z; qi[3] = qv.w;
    }

    float fx = 0.0f, fy = 0.0f, fz = 0.0f;
    float dsi[4] = {}, dpix[4] = {}, dpiy[4] = {}, dpiz[4] = {};
    const int e0 = w_off[2 * w], e1 = w_off[2 * w + 1];
#pragma unroll 1
    for (int r = e0; r < e1; ++r) {
        int j; float vx, vy, vz;
        if (!ws_load_edge<kWsE4>(vec_ws, W.eid1, (size_t)r * 32 + lane, pi, W.pos_s, sSh, j, vx, vy, vz)) continue;
        [[maybe_unused]] float cap_r = 0.0f;
        if constexpr (kWsStoCap) if (W.sto_cap) {
            float r2c = vx * vx + vy * vy + vz * vz;
            const int sj_c = kWsE4 ? (int)__float_as_uint(__ldg(W.pos_s + j).w) : W.zs[j];
            ws_sto_cap_fwd(zt, sj_c, W.sto_cap_w, vx, vy, vz, r2c, cap_r);
        }
        float ir, ux, uy, uz, phi[4] = {}, dphi[4] = {};
        float r2_c04 = 0.0f, dsc_c04 = 0.0f;
        int sj_c04 = zt;
        if constexpr (PAIR_RTAB) {
            r2_c04 = vx * vx + vy * vy + vz * vz;
            if (r2_c04 >= W.rc1 * W.rc1) continue;
            if constexpr (R2) { ir = W.irc1; ux = vx * ir; uy = vy * ir; uz = vz * ir; dsc_c04 = (2.0f * WS_L1_PR_NI) * W.irc1; }
            else              { ir = rsqrtf(r2_c04 + 1e-30f); ux = vx * ir; uy = vy * ir; uz = vz * ir; dsc_c04 = W.l1_idu; }
            sj_c04 = W.zs[j];
        } else {
            if (!ws_edge_geo<4, true, R2, false>(vx, vy, vz, W.rc1, W.irc1, 0.0f, 0.0f, 0.0f, 0.0f, W.warp, ir, ux, uy, uz, phi, dphi)) continue;
        }

        float wi[4], wj[4];
        if constexpr (HAS_DIR) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float4 pi_c = sSpi[c][tid];
                const float4 pj_c = __ldg(sp0_in + (size_t)j * 4 + c);
                wi[c] = pi_c.w - (pi_c.x * ux + pi_c.y * uy + pi_c.z * uz);
                wj[c] = pj_c.w + (pj_c.x * ux + pj_c.y * uy + pj_c.z * uz);
            }
        } else {
            const float4 qjv = __ldg(reinterpret_cast<const float4*>(s0_in + (size_t)j * 4));
            wi[0] = qi[0]; wi[1] = qi[1]; wi[2] = qi[2]; wi[3] = qi[3];
            wj[0] = qjv.x; wj[1] = qjv.y; wj[2] = qjv.z; wj[3] = qjv.w;
        }

        float B = 0.0f, al_i[4] = {}, al_j[4] = {};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200 && !defined(LOUPT_NO_F32X2)
        const float2 p01 = make_float2(phi[0], phi[1]), p23 = make_float2(phi[2], phi[3]);
        const float2 dp01 = make_float2(dphi[0], dphi[1]), dp23 = make_float2(dphi[2], dphi[3]);
#endif
        auto dot_f2 = [&](uint32_t a, uint32_t b, float& dp, float& ddp) {
            const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&a));
            const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&b));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200 && !defined(LOUPT_NO_F32X2)
            const float2 r1 = __ffma2_rn(f23, p23,  __fmul2_rn(f01, p01));
            const float2 r2 = __ffma2_rn(f23, dp23, __fmul2_rn(f01, dp01));
            dp = r1.x + r1.y; ddp = r2.x + r2.y;
#else
            dp  = f01.x * phi[0]  + f01.y * phi[1]  + f23.x * phi[2]  + f23.y * phi[3];
            ddp = f01.x * dphi[0] + f01.y * dphi[1] + f23.x * dphi[2] + f23.y * dphi[3];
#endif
        };
        auto eval_lm = [&](int lm, float sg, float yl) -> float {
            const float sg_yl = sg * yl;
            float tl_sum = 0.0f, bl_sum = 0.0f;
            if constexpr (DG_MODE == 0) {
                const size_t bi = ((size_t)i * 9 + lm) * 4, bj = ((size_t)j * 9 + lm) * 4;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float4 gi = __ldg(dG_c0_f32 + bi + c);
                    const float4 gj = __ldg(dG_c0_f32 + bj + c);
                    float ip, idp, jp, jdp;
                    if constexpr (PAIR_RTAB) {
                        float phi_i[4], dphi_i[4], phi_j[4], dphi_j[4];
                        ws_eval_l1_rtab4<true, R2>(r2_c04, ir, W.l1rtab_f + ((size_t)zt * 4 + c) * 4 * WS_L1_PR_NI, W.l1_idu, dsc_c04, phi_i, dphi_i);
                        if (sj_c04 != zt) ws_eval_l1_rtab4<true, R2>(r2_c04, ir, W.l1rtab_f + ((size_t)sj_c04 * 4 + c) * 4 * WS_L1_PR_NI, W.l1_idu, dsc_c04, phi_j, dphi_j);
                        else { for (int n = 0; n < 4; ++n) { phi_j[n] = phi_i[n]; dphi_j[n] = dphi_i[n]; } }
                        ip  = gi.x*phi_i[0]  + gi.y*phi_i[1]  + gi.z*phi_i[2]  + gi.w*phi_i[3];
                        idp = gi.x*dphi_i[0] + gi.y*dphi_i[1] + gi.z*dphi_i[2] + gi.w*dphi_i[3];
                        jp  = gj.x*phi_j[0]  + gj.y*phi_j[1]  + gj.z*phi_j[2]  + gj.w*phi_j[3];
                        jdp = gj.x*dphi_j[0] + gj.y*dphi_j[1] + gj.z*dphi_j[2] + gj.w*dphi_j[3];
                    } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200 && !defined(LOUPT_NO_F32X2)
                        const float2 gi01 = make_float2(gi.x, gi.y), gi23 = make_float2(gi.z, gi.w);
                        const float2 gj01 = make_float2(gj.x, gj.y), gj23 = make_float2(gj.z, gj.w);
                        const float2 ip2  = __ffma2_rn(gi23, p23,  __fmul2_rn(gi01, p01));
                        const float2 idp2 = __ffma2_rn(gi23, dp23, __fmul2_rn(gi01, dp01));
                        const float2 jp2  = __ffma2_rn(gj23, p23,  __fmul2_rn(gj01, p01));
                        const float2 jdp2 = __ffma2_rn(gj23, dp23, __fmul2_rn(gj01, dp01));
                        ip = ip2.x + ip2.y; idp = idp2.x + idp2.y; jp = jp2.x + jp2.y; jdp = jdp2.x + jdp2.y;
#else
                        ip  = gi.x*phi[0]  + gi.y*phi[1]  + gi.z*phi[2]  + gi.w*phi[3];
                        idp = gi.x*dphi[0] + gi.y*dphi[1] + gi.z*dphi[2] + gi.w*dphi[3];
                        jp  = gj.x*phi[0]  + gj.y*phi[1]  + gj.z*phi[2]  + gj.w*phi[3];
                        jdp = gj.x*dphi[0] + gj.y*dphi[1] + gj.z*dphi[2] + gj.w*dphi[3];
#endif
                    }
                    if constexpr (HAS_DIR) al_i[c] = fmaf(yl, ip, al_i[c]);
                    al_j[c] = fmaf(sg_yl, jp, al_j[c]);
                    tl_sum  = fmaf(wj[c], ip,  fmaf(sg * wi[c], jp,  tl_sum));
                    bl_sum  = fmaf(wj[c], idp, fmaf(sg * wi[c], jdp, bl_sum));
                }
            } else {
                const size_t bi = ((size_t)i * 9 + lm) * 2, bj = ((size_t)j * 9 + lm) * 2;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const uint4 ui = __ldg(dG_c0_16 + bi + h);
                    const uint4 uj = __ldg(dG_c0_16 + bj + h);
                    const int c0 = h * 2, c1 = h * 2 + 1;
                    float ip0, idp0, jp0, jdp0, ip1, idp1, jp1, jdp1;
                    if constexpr (PAIR_RTAB) {
                        auto eval_c = [&](int c, uint32_t a, uint32_t b, uint32_t ja, uint32_t jb,
                                          float& ip, float& idp, float& jp, float& jdp) {
                            float pi_c[4], dpi_c[4], pj_c[4], dpj_c[4];
                            ws_eval_l1_rtab4<true, R2>(r2_c04, ir, W.l1rtab_f + ((size_t)zt * 4 + c) * 4 * WS_L1_PR_NI, W.l1_idu, dsc_c04, pi_c, dpi_c);
                            if (sj_c04 != zt) ws_eval_l1_rtab4<true, R2>(r2_c04, ir, W.l1rtab_f + ((size_t)sj_c04 * 4 + c) * 4 * WS_L1_PR_NI, W.l1_idu, dsc_c04, pj_c, dpj_c);
                            else { for (int n = 0; n < 4; ++n) { pj_c[n] = pi_c[n]; dpj_c[n] = dpi_c[n]; } }
                            float2 i01 = __half22float2(*reinterpret_cast<const __half2*>(&a)), i23 = __half22float2(*reinterpret_cast<const __half2*>(&b));
                            float2 j01 = __half22float2(*reinterpret_cast<const __half2*>(&ja)), j23 = __half22float2(*reinterpret_cast<const __half2*>(&jb));
                            ip  = i01.x*pi_c[0]  + i01.y*pi_c[1]  + i23.x*pi_c[2]  + i23.y*pi_c[3];
                            idp = i01.x*dpi_c[0] + i01.y*dpi_c[1] + i23.x*dpi_c[2] + i23.y*dpi_c[3];
                            jp  = j01.x*pj_c[0]  + j01.y*pj_c[1]  + j23.x*pj_c[2]  + j23.y*pj_c[3];
                            jdp = j01.x*dpj_c[0] + j01.y*dpj_c[1] + j23.x*dpj_c[2] + j23.y*dpj_c[3];
                        };
                        eval_c(c0, ui.x, ui.y, uj.x, uj.y, ip0, idp0, jp0, jdp0);
                        eval_c(c1, ui.z, ui.w, uj.z, uj.w, ip1, idp1, jp1, jdp1);
                    } else {
                        dot_f2(ui.x, ui.y, ip0, idp0); dot_f2(uj.x, uj.y, jp0, jdp0);
                        dot_f2(ui.z, ui.w, ip1, idp1); dot_f2(uj.z, uj.w, jp1, jdp1);
                    }
                    if constexpr (HAS_DIR) { al_i[c0] = fmaf(yl, ip0, al_i[c0]); al_i[c1] = fmaf(yl, ip1, al_i[c1]); }
                    al_j[c0] = fmaf(sg_yl, jp0, al_j[c0]); al_j[c1] = fmaf(sg_yl, jp1, al_j[c1]);
                    tl_sum = fmaf(wj[c0], ip0, fmaf(sg * wi[c0], jp0, fmaf(wj[c1], ip1, fmaf(sg * wi[c1], jp1, tl_sum))));
                    bl_sum = fmaf(wj[c0], idp0, fmaf(sg * wi[c0], jdp0, fmaf(wj[c1], idp1, fmaf(sg * wi[c1], jdp1, bl_sum))));
                }
            }
            B = fmaf(yl, bl_sum, B);
            return tl_sum;
        };

        (void)eval_lm(0, 1.0f, 1.0f);
        float gx = S3 * eval_lm(1, -1.0f, S3 * ux);
        float gy = S3 * eval_lm(2, -1.0f, S3 * uy);
        float gz = S3 * eval_lm(3, -1.0f, S3 * uz);
        {
            const float t4 = eval_lm(4, 1.0f, S15 * (ux * uz));
            gx = fmaf(S15 * uz, t4, gx); gz = fmaf(S15 * ux, t4, gz);
        }
        {
            const float t5 = eval_lm(5, 1.0f, S15 * (ux * uy));
            gx = fmaf(S15 * uy, t5, gx); gy = fmaf(S15 * ux, t5, gy);
        }
        {
            const float t6 = eval_lm(6, 1.0f, S5 * (uy * uy - 0.5f * (ux * ux + uz * uz)));
            gx = fmaf(-S5 * ux, t6, gx); gy = fmaf(2.0f * S5 * uy, t6, gy); gz = fmaf(-S5 * uz, t6, gz);
        }
        {
            const float t7 = eval_lm(7, 1.0f, S15 * (uy * uz));
            gy = fmaf(S15 * uz, t7, gy); gz = fmaf(S15 * uy, t7, gz);
        }
        {
            const float t8 = eval_lm(8, 1.0f, (0.5f * S15) * (uz * uz - ux * ux));
            gx = fmaf(-S15 * ux, t8, gx); gz = fmaf(S15 * uz, t8, gz);
        }

#pragma unroll
        for (int c = 0; c < 4; ++c) {
            dsi[c] += al_j[c];
            if constexpr (HAS_DIR) {
                const float4 pi_c = sSpi[c][tid];
                const float4 pj_c = __ldg(sp0_in + (size_t)j * 4 + c);
                dpix[c] = fmaf(-al_j[c], ux, dpix[c]);
                dpiy[c] = fmaf(-al_j[c], uy, dpiy[c]);
                dpiz[c] = fmaf(-al_j[c], uz, dpiz[c]);
                gx -= fmaf(al_j[c], pi_c.x, -al_i[c] * pj_c.x);
                gy -= fmaf(al_j[c], pi_c.y, -al_i[c] * pj_c.y);
                gz -= fmaf(al_j[c], pi_c.z, -al_i[c] * pj_c.z);
            }
        }
        float efx, efy, efz;
        if constexpr (R2) {
            efx = -ir * gx - B * ux;
            efy = -ir * gy - B * uy;
            efz = -ir * gz - B * uz;
        } else {
            const float sl = ux * gx + uy * gy + uz * gz;
            const float cu = B - ir * sl;
            efx = -ir * gx - cu * ux;
            efy = -ir * gy - cu * uy;
            efz = -ir * gz - cu * uz;
        }
        if constexpr (kWsStoCap) if (cap_r > 0.0f) {
            const int sj_c = kWsE4 ? (int)__float_as_uint(__ldg(W.pos_s + j).w) : W.zs[j];
            ws_sto_cap_bwd(zt, sj_c, W.sto_cap_w, cap_r, vx, vy, vz, efx, efy, efz);
        }
        fx += efx; fy += efy; fz += efz;
    }
    if (Finit) { F[3 * i + 0] = Finit[3 * i + 0] + fx; F[3 * i + 1] = Finit[3 * i + 1] + fy; F[3 * i + 2] = Finit[3 * i + 2] + fz; }
    else       { F[3 * i + 0] += fx; F[3 * i + 1] += fy; F[3 * i + 2] += fz; }
    if constexpr (HAS_DIR) {
        if constexpr (DG_MODE == 0) {
#pragma unroll
            for (int c = 0; c < 4; ++c) dSP0_out[(size_t)i * 4 + c] = make_float4(dpix[c], dpiy[c], dpiz[c], dsi[c]);
        } else {
            dSP0_16_out[(size_t)i * 2 + 0] = make_uint4(pk_h2(dpix[0], dpiy[0]), pk_h2(dpiz[0], dsi[0]),
                                                        pk_h2(dpix[1], dpiy[1]), pk_h2(dpiz[1], dsi[1]));
            dSP0_16_out[(size_t)i * 2 + 1] = make_uint4(pk_h2(dpix[2], dpiy[2]), pk_h2(dpiz[2], dsi[2]),
                                                        pk_h2(dpix[3], dpiy[3]), pk_h2(dpiz[3], dsi[3]));
        }
    } else {
#pragma unroll
        for (int c = 0; c < 4; ++c) dS0_out[(size_t)i * 4 + c] = dsi[c];
    }
}

// =========================================================================
// V5b 1-THREAD-PER-ATOM L=2, Sp=0, C0=4, HAS_DIR=true, DG>0 EDGE BACKWARD (64 threads/block, 0 STACK SPILLS!)
// - Dispatched on sm_100+ (Blackwell B200) where sGi[9][8][64] (18 KB) + __hfma2 cuts l1b by -26%!
// =========================================================================
template <bool R2 = false, bool PAIR_RTAB = false>
__global__ void __launch_bounds__(64, 8) k_ws_l1_bwd_l2_c04_sgi(
    int Np, const int* __restrict__ orig_of,
    const int* __restrict__ w_off, const float4* __restrict__ vec_ws,
    const float4* __restrict__ sp0_in, const uint4* __restrict__ dG_c0_16,
    WsWeights W, const float* __restrict__ Finit,
    float* __restrict__ F, uint4* __restrict__ dSP0_16_out) {
    __shared__ float4 sSpi[4][64];          // 1 KB, 0 bank conflicts
    __shared__ uint32_t sGi[9][8][64];      // 18 KB, 0 bank conflicts
    __shared__ float4 sSh[kWsE4 ? 32 : 1];
    const int tid = threadIdx.x;
    if constexpr (kWsE4) {
        if (tid < 32) sSh[tid] = W.sh[tid];
        __syncthreads();
    }
    const int i = blockIdx.x * 64 + tid;
    if (i >= Np || orig_of[i] < 0) return;
    const int zt = (PAIR_RTAB || (kWsStoCap && W.sto_cap)) ? (kWsE4 ? (int)__float_as_uint(__ldg(W.pos_s + i).w) : W.zs[i]) : 0;
    const int w = i >> 5, lane = i & 31;
    const float4 pi = kWsE4 ? __ldg(W.pos_s + i) : make_float4(0,0,0,0);
    constexpr float S3 = 1.7320508075688772f, S5 = 2.23606797749979f, S15 = 3.872983346207417f;

#pragma unroll
    for (int c = 0; c < 4; ++c) sSpi[c][tid] = __ldg(sp0_in + (size_t)i * 4 + c);
#pragma unroll
    for (int lm = 0; lm < 9; ++lm) {
        const uint4 u0 = __ldg(dG_c0_16 + ((size_t)i * 9 + lm) * 2 + 0);
        const uint4 u1 = __ldg(dG_c0_16 + ((size_t)i * 9 + lm) * 2 + 1);
        sGi[lm][0][tid] = u0.x; sGi[lm][1][tid] = u0.y; sGi[lm][2][tid] = u0.z; sGi[lm][3][tid] = u0.w;
        sGi[lm][4][tid] = u1.x; sGi[lm][5][tid] = u1.y; sGi[lm][6][tid] = u1.z; sGi[lm][7][tid] = u1.w;
    }

    float fx = 0.0f, fy = 0.0f, fz = 0.0f;
    float dsi[4] = {}, dpix[4] = {}, dpiy[4] = {}, dpiz[4] = {};
    const int e0 = w_off[2 * w], e1 = w_off[2 * w + 1];
#pragma unroll 1
    for (int r = e0; r < e1; ++r) {
        int j; float vx, vy, vz;
        if (!ws_load_edge<kWsE4>(vec_ws, W.eid1, (size_t)r * 32 + lane, pi, W.pos_s, sSh, j, vx, vy, vz)) continue;
        [[maybe_unused]] float cap_r = 0.0f;
        if constexpr (kWsStoCap) if (W.sto_cap) {
            float r2c = vx * vx + vy * vy + vz * vz;
            const int sj_c = kWsE4 ? (int)__float_as_uint(__ldg(W.pos_s + j).w) : W.zs[j];
            ws_sto_cap_fwd(zt, sj_c, W.sto_cap_w, vx, vy, vz, r2c, cap_r);
        }
        float ir, ux, uy, uz, phi[4] = {}, dphi[4] = {};
        float r2_c04 = 0.0f, dsc_c04 = 0.0f;
        int sj_c04 = zt;
        if constexpr (PAIR_RTAB) {
            r2_c04 = vx * vx + vy * vy + vz * vz;
            if (r2_c04 >= W.rc1 * W.rc1) continue;
            if constexpr (R2) { ir = W.irc1; ux = vx * ir; uy = vy * ir; uz = vz * ir; dsc_c04 = (2.0f * WS_L1_PR_NI) * W.irc1; }
            else              { ir = rsqrtf(r2_c04 + 1e-30f); ux = vx * ir; uy = vy * ir; uz = vz * ir; dsc_c04 = W.l1_idu; }
            sj_c04 = W.zs[j];
        } else {
            if (!ws_edge_geo<4, true, R2, false>(vx, vy, vz, W.rc1, W.irc1, 0.0f, 0.0f, 0.0f, 0.0f, W.warp, ir, ux, uy, uz, phi, dphi)) continue;
        }

        float wi[4], wj[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float4 pi_c = sSpi[c][tid];
            const float4 pj_c = __ldg(sp0_in + (size_t)j * 4 + c);
            wi[c] = pi_c.w - (pi_c.x * ux + pi_c.y * uy + pi_c.z * uz);
            wj[c] = pj_c.w + (pj_c.x * ux + pj_c.y * uy + pj_c.z * uz);
        }

        float B = 0.0f, al_i[4] = {}, al_j[4] = {};
        const __half2 ph01  = PAIR_RTAB ? __half2{} : __floats2half2_rn(phi[0],  phi[1]);
        const __half2 ph23  = PAIR_RTAB ? __half2{} : __floats2half2_rn(phi[2],  phi[3]);
        const __half2 dph01 = PAIR_RTAB ? __half2{} : __floats2half2_rn(dphi[0], dphi[1]);
        const __half2 dph23 = PAIR_RTAB ? __half2{} : __floats2half2_rn(dphi[2], dphi[3]);
        auto dot_h2 = [](uint32_t a, uint32_t b, __half2 p01, __half2 p23) -> float {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            const __half2 ha = *reinterpret_cast<const __half2*>(&a);
            const __half2 hb = *reinterpret_cast<const __half2*>(&b);
            const float2 f = __half22float2(__hfma2(hb, p23, __hmul2(ha, p01)));
            return f.x + f.y;
#else
            float a0, a1, b0, b1; unp_h2(a, a0, a1); unp_h2(b, b0, b1);
            float2 fp01 = __half22float2(p01), fp23 = __half22float2(p23);
            return a0 * fp01.x + a1 * fp01.y + b0 * fp23.x + b1 * fp23.y;
#endif
        };
        auto eval_lm = [&](int lm, float sg, float yl) -> float {
            const float sg_yl = sg * yl;
            float tl_sum = 0.0f, bl_sum = 0.0f;
            const size_t bj = ((size_t)j * 9 + lm) * 2;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t ix = sGi[lm][h * 4 + 0][tid], iy = sGi[lm][h * 4 + 1][tid];
                const uint32_t iz = sGi[lm][h * 4 + 2][tid], iw = sGi[lm][h * 4 + 3][tid];
                const uint4 uj = __ldg(dG_c0_16 + bj + h);
                const int c0 = h * 2, c1 = h * 2 + 1;
                float ip0, idp0, jp0, jdp0, ip1, idp1, jp1, jdp1;
                if constexpr (PAIR_RTAB) {
                    auto eval_c2 = [&](int c, uint32_t a, uint32_t b, uint32_t ja, uint32_t jb,
                                       float& ip, float& idp, float& jp, float& jdp) {
                        float pi_c[4], dpi_c[4], pj_c[4], dpj_c[4];
                        ws_eval_l1_rtab4<true, R2>(r2_c04, ir, W.l1rtab_f + ((size_t)zt * 4 + c) * 4 * WS_L1_PR_NI, W.l1_idu, dsc_c04, pi_c, dpi_c);
                        if (sj_c04 != zt) ws_eval_l1_rtab4<true, R2>(r2_c04, ir, W.l1rtab_f + ((size_t)sj_c04 * 4 + c) * 4 * WS_L1_PR_NI, W.l1_idu, dsc_c04, pj_c, dpj_c);
                        else { for (int n = 0; n < 4; ++n) { pj_c[n] = pi_c[n]; dpj_c[n] = dpi_c[n]; } }
                        float2 i01 = __half22float2(*reinterpret_cast<const __half2*>(&a)), i23 = __half22float2(*reinterpret_cast<const __half2*>(&b));
                        float2 j01 = __half22float2(*reinterpret_cast<const __half2*>(&ja)), j23 = __half22float2(*reinterpret_cast<const __half2*>(&jb));
                        ip  = i01.x*pi_c[0]  + i01.y*pi_c[1]  + i23.x*pi_c[2]  + i23.y*pi_c[3];
                        idp = i01.x*dpi_c[0] + i01.y*dpi_c[1] + i23.x*dpi_c[2] + i23.y*dpi_c[3];
                        jp  = j01.x*pj_c[0]  + j01.y*pj_c[1]  + j23.x*pj_c[2]  + j23.y*pj_c[3];
                        jdp = j01.x*dpj_c[0] + j01.y*dpj_c[1] + j23.x*dpj_c[2] + j23.y*dpj_c[3];
                    };
                    eval_c2(c0, ix, iy, uj.x, uj.y, ip0, idp0, jp0, jdp0);
                    eval_c2(c1, iz, iw, uj.z, uj.w, ip1, idp1, jp1, jdp1);
                } else {
                    ip0  = dot_h2(ix, iy, ph01, ph23);
                    idp0 = dot_h2(ix, iy, dph01, dph23);
                    jp0  = dot_h2(uj.x, uj.y, ph01, ph23);
                    jdp0 = dot_h2(uj.x, uj.y, dph01, dph23);
                    ip1  = dot_h2(iz, iw, ph01, ph23);
                    idp1 = dot_h2(iz, iw, dph01, dph23);
                    jp1  = dot_h2(uj.z, uj.w, ph01, ph23);
                    jdp1 = dot_h2(uj.z, uj.w, dph01, dph23);
                }
                al_i[c0] = fmaf(yl, ip0, al_i[c0]); al_i[c1] = fmaf(yl, ip1, al_i[c1]);
                al_j[c0] = fmaf(sg_yl, jp0, al_j[c0]); al_j[c1] = fmaf(sg_yl, jp1, al_j[c1]);
                tl_sum = fmaf(wj[c0], ip0, fmaf(sg * wi[c0], jp0, fmaf(wj[c1], ip1, fmaf(sg * wi[c1], jp1, tl_sum))));
                bl_sum = fmaf(wj[c0], idp0, fmaf(sg * wi[c0], jdp0, fmaf(wj[c1], idp1, fmaf(sg * wi[c1], jdp1, bl_sum))));
            }
            B = fmaf(yl, bl_sum, B);
            return tl_sum;
        };

        (void)eval_lm(0, 1.0f, 1.0f);
        float gx = S3 * eval_lm(1, -1.0f, S3 * ux);
        float gy = S3 * eval_lm(2, -1.0f, S3 * uy);
        float gz = S3 * eval_lm(3, -1.0f, S3 * uz);
        {
            const float t4 = eval_lm(4, 1.0f, S15 * (ux * uz));
            gx = fmaf(S15 * uz, t4, gx); gz = fmaf(S15 * ux, t4, gz);
        }
        {
            const float t5 = eval_lm(5, 1.0f, S15 * (ux * uy));
            gx = fmaf(S15 * uy, t5, gx); gy = fmaf(S15 * ux, t5, gy);
        }
        {
            const float t6 = eval_lm(6, 1.0f, S5 * (uy * uy - 0.5f * (ux * ux + uz * uz)));
            gx = fmaf(-S5 * ux, t6, gx); gy = fmaf(2.0f * S5 * uy, t6, gy); gz = fmaf(-S5 * uz, t6, gz);
        }
        {
            const float t7 = eval_lm(7, 1.0f, S15 * (uy * uz));
            gy = fmaf(S15 * uz, t7, gy); gz = fmaf(S15 * uy, t7, gz);
        }
        {
            const float t8 = eval_lm(8, 1.0f, (0.5f * S15) * (uz * uz - ux * ux));
            gx = fmaf(-S15 * ux, t8, gx); gz = fmaf(S15 * uz, t8, gz);
        }

#pragma unroll
        for (int c = 0; c < 4; ++c) {
            dsi[c] += al_j[c];
            const float4 pi_c = sSpi[c][tid];
            const float4 pj_c = __ldg(sp0_in + (size_t)j * 4 + c);
            dpix[c] = fmaf(-al_j[c], ux, dpix[c]);
            dpiy[c] = fmaf(-al_j[c], uy, dpiy[c]);
            dpiz[c] = fmaf(-al_j[c], uz, dpiz[c]);
            gx -= fmaf(al_j[c], pi_c.x, -al_i[c] * pj_c.x);
            gy -= fmaf(al_j[c], pi_c.y, -al_i[c] * pj_c.y);
            gz -= fmaf(al_j[c], pi_c.z, -al_i[c] * pj_c.z);
        }
        float efx, efy, efz;
        if constexpr (R2) {
            efx = -ir * gx - B * ux;
            efy = -ir * gy - B * uy;
            efz = -ir * gz - B * uz;
        } else {
            const float sl = ux * gx + uy * gy + uz * gz;
            const float cu = B - ir * sl;
            efx = -ir * gx - cu * ux;
            efy = -ir * gy - cu * uy;
            efz = -ir * gz - cu * uz;
        }
        if constexpr (kWsStoCap) if (cap_r > 0.0f) {
            const int sj_c = kWsE4 ? (int)__float_as_uint(__ldg(W.pos_s + j).w) : W.zs[j];
            ws_sto_cap_bwd(zt, sj_c, W.sto_cap_w, cap_r, vx, vy, vz, efx, efy, efz);
        }
        fx += efx; fy += efy; fz += efz;
    }
    if (Finit) { F[3 * i + 0] = Finit[3 * i + 0] + fx; F[3 * i + 1] = Finit[3 * i + 1] + fy; F[3 * i + 2] = Finit[3 * i + 2] + fz; }
    else       { F[3 * i + 0] += fx; F[3 * i + 1] += fy; F[3 * i + 2] += fz; }
    dSP0_16_out[(size_t)i * 2 + 0] = make_uint4(pk_h2(dpix[0], dpiy[0]), pk_h2(dpiz[0], dsi[0]),
                                                pk_h2(dpix[1], dpiy[1]), pk_h2(dpiz[1], dsi[1]));
    dSP0_16_out[(size_t)i * 2 + 1] = make_uint4(pk_h2(dpix[2], dpiy[2]), pk_h2(dpiz[2], dsi[2]),
                                                pk_h2(dpix[3], dpiy[3]), pk_h2(dpiz[3], dsi[3]));
}
