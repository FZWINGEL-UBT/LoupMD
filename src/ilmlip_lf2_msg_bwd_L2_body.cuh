// Body of ilmlip_l1_node_bwd_lf2_msg_L2_kernel and of its ZBL-fold twin ilmlip_l1_node_bwd_lf2_msg_L2_zf_kernel (p45), included inside
// both kernels in ilmlip_lf2_kernels.cuh: no include guard. LOUP_ZF_BODY (set by the including kernel) turns
// on the fold blocks; the plain kernel compiles exactly as before p45.
    extern __shared__ float s_W[];
    constexpr int APB = NL16 ? 8 : 4;
    __shared__ float s_dI0[HAS_W0 ? APB : 1][QMAX];
    __shared__ float s_dI1[APB][3][QMAX];
    __shared__ float s_dI2[LMSG >= 2 ? APB : 1][LMSG >= 2 ? 5 : 1][QMAX];
    const int m0d = msg_in_dim.v[0], m1d = msg_in_dim.v[1], m2d = msg_in_dim.v[2];
    float* s_W0 = s_W;
    float* s_W1 = s_W0 + (HAS_W0 ? n_msg * m0d : 0);
    float* s_W2 = s_W1 + n_msg * m1d;
    const int tid = threadIdx.y * (NL16 ? 16 : 32) + threadIdx.x;
    if constexpr (HAS_W0) {
        for (int idx = tid; idx < n_msg * m0d; idx += 128) s_W0[idx] = __ldg(W0T + idx);
    }
    for (int idx = tid; idx < n_msg * m1d; idx += 128) s_W1[idx] = __ldg(W1T + idx);
    if constexpr (LMSG >= 2) {
        for (int idx = tid; idx < n_msg * m2d; idx += 128) s_W2[idx] = __ldg(W2T + idx);
    }
#if LOUP_ZF_BODY
    __shared__ int s_zf;  // p45: the ZBL flag, read once per block
    if (tid == 0) s_zf = (zf.flag != nullptr) ? __ldcg(zf.flag) : 0;
#endif
    __syncthreads();
    const int lx = threadIdx.x, ay = threadIdx.y;
    const unsigned rmask = NL16 ? ((ay & 1) ? 0xffff0000u : 0x0000ffffu) : 0xffffffffu;
    const int c = lx;
    const int i = blockIdx.x * APB + ay;
    if (i >= N) return;
    if (lx < QMAX) {
        if (lx < n_msg) {
            if constexpr (HAS_W0) s_dI0[ay][lx] = __ldg(dI.p[0] + (int64_t)i * n_msg + lx);
            const float* p1 = dI.p[1] + (int64_t)i * 3 * n_msg + lx;
            s_dI1[ay][0][lx] = __ldg(p1); s_dI1[ay][1][lx] = __ldg(p1 + n_msg); s_dI1[ay][2][lx] = __ldg(p1 + 2 * n_msg);
            if constexpr (LMSG >= 2) {
                const float* p2 = dI.p[2] + (int64_t)i * 5 * n_msg + lx;
                s_dI2[ay][0][lx] = __ldg(p2); s_dI2[ay][1][lx] = __ldg(p2 + n_msg); s_dI2[ay][2][lx] = __ldg(p2 + 2 * n_msg);
                s_dI2[ay][3][lx] = __ldg(p2 + 3 * n_msg); s_dI2[ay][4][lx] = __ldg(p2 + 4 * n_msg);
            }
        } else {
            if constexpr (HAS_W0) s_dI0[ay][lx] = 0.0f;
            s_dI1[ay][0][lx] = 0.0f; s_dI1[ay][1][lx] = 0.0f; s_dI1[ay][2][lx] = 0.0f;
            if constexpr (LMSG >= 2) { for (int m = 0; m < 5; ++m) s_dI2[ay][m][lx] = 0.0f; }
        }
    }
    loup_sync32_mask(rmask);
    const int nl0 = n_l.v[0], nl1 = n_l.v[1], nl2 = n_l.v[2], nl3 = n_l.v[3];
    const float* dxi = dx + (int64_t)i * n_feat_pad;
    auto load_g0 = [&](int off) -> float {
        const int f = off + c;
        float g = dxi[f];
        if constexpr (SCALE_DX) g *= __ldg(inv_std_x + f);
        if constexpr (HAS_W0) {
            #pragma unroll
            for (int q = 0; q < QMAX; ++q) { if (q < n_msg) g = fmaf(s_dI0[ay][q], s_W0[q * m0d + f], g); }
        }
        return g;
    };
    auto load_g1 = [&](int off, float& g0, float& g1, float& g2) {
        const int f = off + c; g0 = 0.0f; g1 = 0.0f; g2 = 0.0f;
        #pragma unroll
        for (int q = 0; q < QMAX; ++q) { if (q < n_msg) {
            const float w = s_W1[q * m1d + f];
            g0 = fmaf(s_dI1[ay][0][q], w, g0); g1 = fmaf(s_dI1[ay][1][q], w, g1); g2 = fmaf(s_dI1[ay][2][q], w, g2);
        } }
    };
    auto load_g2 = [&](int off, float& g0, float& g1, float& g2, float& g3, float& g4) {
        g0 = g1 = g2 = g3 = g4 = 0.0f;
        if constexpr (LMSG >= 2) {
            const int f = off + c;
            #pragma unroll
            for (int q = 0; q < QMAX; ++q) { if (q < n_msg) {
                const float w = s_W2[q * m2d + f];
                g0 = fmaf(s_dI2[ay][0][q], w, g0); g1 = fmaf(s_dI2[ay][1][q], w, g1); g2 = fmaf(s_dI2[ay][2][q], w, g2);
                g3 = fmaf(s_dI2[ay][3][q], w, g3); g4 = fmaf(s_dI2[ay][4][q], w, g4);
            } }
        }
    };
    const float a0_0 = (c < nl0) ? A1.p[0][(int64_t)i * nl0 + c] : 0.0f;
    float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f;
    if (c < nl1) { const float* s1 = A1.p[1] + (int64_t)i * 3 * nl1 + c; a1_0 = s1[0]; a1_1 = s1[nl1]; a1_2 = s1[2 * nl1]; }
    float a2_0 = 0.0f, a2_1 = 0.0f, a2_2 = 0.0f, a2_3 = 0.0f, a2_4 = 0.0f;
    if (c < nl2) { const float* s2 = A1.p[2] + (int64_t)i * 5 * nl2 + c; a2_0 = s2[0]; a2_1 = s2[nl2]; a2_2 = s2[2 * nl2]; a2_3 = s2[3 * nl2]; a2_4 = s2[4 * nl2]; }
    float da0_0 = (c < nl0) ? load_g0(0) : 0.0f;
    float da1_0 = 0.0f, da1_1 = 0.0f, da1_2 = 0.0f;
    if (c < nl1) load_g1(0, da1_0, da1_1, da1_2);
    float da2_0 = 0.0f, da2_1 = 0.0f, da2_2 = 0.0f, da2_3 = 0.0f, da2_4 = 0.0f;
    if constexpr (LMSG >= 2) { if (c < nl2) load_g2(0, da2_0, da2_1, da2_2, da2_3, da2_4); }
    const int cp_0 = nl0;
    const int cp_1 = (nl0 < nl1 ? nl0 : nl1);
    const int cp_2 = (nl0 < nl2 ? nl0 : nl2);
    const int cp_3 = nl1;
    const int cp_4 = nl1;
    const int cp_5 = (nl1 < nl2 ? nl1 : nl2);
    const int cp_6 = nl2;
    const int cp_7 = nl2;
    const int cq_0 = nl0;
    const int cq_1 = (nl0 < nl1 ? nl0 : nl1);
    const int cq_2 = (nl0 < nl2 ? nl0 : nl2);
    const int cq_3 = (nl1 < nl2 ? nl1 : nl2);
    const int cq_4 = nl2;
    const int cq_5 = (nl0 < nl1 ? nl0 : nl1);
    const int cq_6 = ((nl0 < nl1 ? nl0 : nl1) < nl2 ? (nl0 < nl1 ? nl0 : nl1) : nl2);
    const int cq_7 = nl1;
    const int cq_8 = (nl1 < nl2 ? nl1 : nl2);
    const int cq_9 = (nl1 < nl2 ? nl1 : nl2);
    const int cq_10 = (nl0 < nl2 ? nl0 : nl2);
    const int cq_11 = (nl0 < nl1 ? nl0 : nl1);
    const int cq_12 = (nl0 < nl2 ? nl0 : nl2);
    const int cq_13 = (nl1 < nl2 ? nl1 : nl2);
    const int cq_14 = (nl1 < nl2 ? nl1 : nl2);
    const int cq_15 = nl2;
    int b0_cur = nl0, b1_cur = nl1, b2_cur = nl2;
    const int off_p0 = b0_cur; b0_cur += cp_0;
    const int off_p1 = b1_cur; b1_cur += cp_1;
    const int off_p2 = b2_cur; if constexpr (LMSG >= 2) b2_cur += cp_2;
    const int off_p3 = b0_cur; b0_cur += cp_3;
    const int off_p4 = b2_cur; if constexpr (LMSG >= 2) b2_cur += cp_4;
    const int off_p5 = b1_cur; b1_cur += cp_5;
    const int off_p6 = b0_cur; b0_cur += cp_6;
    const int off_p7 = b2_cur; if constexpr (LMSG >= 2) b2_cur += cp_7;
    const int off_q0 = b0_cur; b0_cur += cq_0;
    const int off_q1 = b0_cur; b0_cur += cq_1;
    const int off_q2 = b0_cur; b0_cur += cq_2;
    const int off_q3 = b0_cur; b0_cur += cq_3;
    const int off_q4 = b0_cur; b0_cur += cq_4;
    const int off_q5 = b1_cur; b1_cur += cq_5;
    const int off_q6 = b1_cur; b1_cur += cq_6;
    const int off_q7 = b1_cur; b1_cur += cq_7;
    const int off_q8 = b1_cur; b1_cur += cq_8;
    const int off_q9 = b1_cur; b1_cur += cq_9;
    const int off_q10 = b2_cur; if constexpr (LMSG >= 2) b2_cur += cq_10;
    const int off_q11 = b2_cur; if constexpr (LMSG >= 2) b2_cur += cq_11;
    const int off_q12 = b2_cur; if constexpr (LMSG >= 2) b2_cur += cq_12;
    const int off_q13 = b2_cur; if constexpr (LMSG >= 2) b2_cur += cq_13;
    const int off_q14 = b2_cur; if constexpr (LMSG >= 2) b2_cur += cq_14;
    const int off_q15 = b2_cur; if constexpr (LMSG >= 2) b2_cur += cq_15;
    // p41 (cc 8.0 / 9.0): each block's load_g0 (the dx read) issued here under the block's own guard
    constexpr bool kP41 = LOUP_ON_BIG && LOUP_P41_LF2;
    const float p41_p0 = (kP41 && c < cp_0) ? load_g0(off_p0) : 0.0f;
    const float p41_q0 = (kP41 && c < cq_0) ? load_g0(off_q0) : 0.0f;
    const float p41_q1 = (kP41 && c < cq_1) ? load_g0(off_q1) : 0.0f;
    const float p41_q2 = (kP41 && c < cq_2) ? load_g0(off_q2) : 0.0f;
    const float p41_p3 = (kP41 && c < cp_3) ? load_g0(off_p3) : 0.0f;
    const float p41_q3 = (kP41 && c < cq_3) ? load_g0(off_q3) : 0.0f;
    const float p41_p6 = (kP41 && c < cp_6) ? load_g0(off_p6) : 0.0f;
    const float p41_q4 = (kP41 && c < cq_4) ? load_g0(off_q4) : 0.0f;
    if (c < cp_0) {
        float v0;
        v0 = (a0_0 * a0_0);
        float dv0 = 0.0f;
        dv0 = (kP41 ? p41_p0 : load_g0(off_p0));
        if (c < cq_0) {
            const float g0 = (kP41 ? p41_q0 : load_g0(off_q0));
            dv0 = fmaf(g0, a0_0, dv0);
            da0_0 = fmaf(g0, v0, da0_0);
        }
        if (c < cq_5) {
            float g0, g1, g2; load_g1(off_q5, g0, g1, g2);
            dv0 = fmaf(g0, a1_0, dv0);
            dv0 = fmaf(g1, a1_1, dv0);
            dv0 = fmaf(g2, a1_2, dv0);
            da1_0 = fmaf(g0, v0, da1_0);
            da1_1 = fmaf(g1, v0, da1_1);
            da1_2 = fmaf(g2, v0, da1_2);
        }
        if constexpr (LMSG >= 2) if (c < cq_10) {
            float g0, g1, g2, g3, g4; load_g2(off_q10, g0, g1, g2, g3, g4);
            dv0 = fmaf(g0, a2_0, dv0);
            dv0 = fmaf(g1, a2_1, dv0);
            dv0 = fmaf(g2, a2_2, dv0);
            dv0 = fmaf(g3, a2_3, dv0);
            dv0 = fmaf(g4, a2_4, dv0);
            da2_0 = fmaf(g0, v0, da2_0);
            da2_1 = fmaf(g1, v0, da2_1);
            da2_2 = fmaf(g2, v0, da2_2);
            da2_3 = fmaf(g3, v0, da2_3);
            da2_4 = fmaf(g4, v0, da2_4);
        }
        da0_0 = fmaf(dv0, a0_0, da0_0);
        da0_0 = fmaf(dv0, a0_0, da0_0);
    }
    if (c < cp_1) {
        float v0, v1, v2;
        v0 = (a0_0 * a1_0);
        v1 = (a0_0 * a1_1);
        v2 = (a0_0 * a1_2);
        float dv0 = 0.0f, dv1 = 0.0f, dv2 = 0.0f;
        load_g1(off_p1, dv0, dv1, dv2);
        if (c < cq_1) {
            const float g0 = (kP41 ? p41_q1 : load_g0(off_q1));
            dv0 = fmaf(0.577350269f, g0 * a1_0, dv0);
            dv1 = fmaf(0.577350269f, g0 * a1_1, dv1);
            dv2 = fmaf(0.577350269f, g0 * a1_2, dv2);
            da1_0 = fmaf(0.577350269f, g0 * v0, da1_0);
            da1_1 = fmaf(0.577350269f, g0 * v1, da1_1);
            da1_2 = fmaf(0.577350269f, g0 * v2, da1_2);
        }
        if (c < cq_6) {
            float g0, g1, g2; load_g1(off_q6, g0, g1, g2);
            dv0 = fmaf(0.547722558f, g2 * a2_0, dv0);
            dv0 = fmaf(0.547722558f, g1 * a2_1, dv0);
            dv0 = fmaf(-0.316227766f, g0 * a2_2, dv0);
            dv0 = fmaf(-0.547722558f, g0 * a2_4, dv0);
            dv1 = fmaf(0.547722558f, g0 * a2_1, dv1);
            dv1 = fmaf(0.632455532f, g1 * a2_2, dv1);
            dv1 = fmaf(0.547722558f, g2 * a2_3, dv1);
            dv2 = fmaf(0.547722558f, g0 * a2_0, dv2);
            dv2 = fmaf(-0.316227766f, g2 * a2_2, dv2);
            dv2 = fmaf(0.547722558f, g1 * a2_3, dv2);
            dv2 = fmaf(0.547722558f, g2 * a2_4, dv2);
            da2_0 = fmaf(0.547722558f, g2 * v0, da2_0);
            da2_0 = fmaf(0.547722558f, g0 * v2, da2_0);
            da2_1 = fmaf(0.547722558f, g1 * v0, da2_1);
            da2_1 = fmaf(0.547722558f, g0 * v1, da2_1);
            da2_2 = fmaf(-0.316227766f, g0 * v0, da2_2);
            da2_2 = fmaf(0.632455532f, g1 * v1, da2_2);
            da2_2 = fmaf(-0.316227766f, g2 * v2, da2_2);
            da2_3 = fmaf(0.547722558f, g2 * v1, da2_3);
            da2_3 = fmaf(0.547722558f, g1 * v2, da2_3);
            da2_4 = fmaf(-0.547722558f, g0 * v0, da2_4);
            da2_4 = fmaf(0.547722558f, g2 * v2, da2_4);
        }
        if constexpr (LMSG >= 2) if (c < cq_11) {
            float g0, g1, g2, g3, g4; load_g2(off_q11, g0, g1, g2, g3, g4);
            dv0 = fmaf(-0.40824829f, g2 * a1_0, dv0);
            dv0 = fmaf(-0.707106781f, g4 * a1_0, dv0);
            dv0 = fmaf(0.707106781f, g1 * a1_1, dv0);
            dv0 = fmaf(0.707106781f, g0 * a1_2, dv0);
            dv1 = fmaf(0.707106781f, g1 * a1_0, dv1);
            dv1 = fmaf(0.816496581f, g2 * a1_1, dv1);
            dv1 = fmaf(0.707106781f, g3 * a1_2, dv1);
            dv2 = fmaf(0.707106781f, g0 * a1_0, dv2);
            dv2 = fmaf(0.707106781f, g3 * a1_1, dv2);
            dv2 = fmaf(-0.40824829f, g2 * a1_2, dv2);
            dv2 = fmaf(0.707106781f, g4 * a1_2, dv2);
            da1_0 = fmaf(-0.40824829f, g2 * v0, da1_0);
            da1_0 = fmaf(-0.707106781f, g4 * v0, da1_0);
            da1_0 = fmaf(0.707106781f, g1 * v1, da1_0);
            da1_0 = fmaf(0.707106781f, g0 * v2, da1_0);
            da1_1 = fmaf(0.707106781f, g1 * v0, da1_1);
            da1_1 = fmaf(0.816496581f, g2 * v1, da1_1);
            da1_1 = fmaf(0.707106781f, g3 * v2, da1_1);
            da1_2 = fmaf(0.707106781f, g0 * v0, da1_2);
            da1_2 = fmaf(0.707106781f, g3 * v1, da1_2);
            da1_2 = fmaf(-0.40824829f, g2 * v2, da1_2);
            da1_2 = fmaf(0.707106781f, g4 * v2, da1_2);
        }
        da0_0 = fmaf(dv0, a1_0, da0_0);
        da0_0 = fmaf(dv1, a1_1, da0_0);
        da0_0 = fmaf(dv2, a1_2, da0_0);
        da1_0 = fmaf(dv0, a0_0, da1_0);
        da1_1 = fmaf(dv1, a0_0, da1_1);
        da1_2 = fmaf(dv2, a0_0, da1_2);
    }
    if (c < cp_2) {
        float v0, v1, v2, v3, v4;
        v0 = (a0_0 * a2_0);
        v1 = (a0_0 * a2_1);
        v2 = (a0_0 * a2_2);
        v3 = (a0_0 * a2_3);
        v4 = (a0_0 * a2_4);
        float dv0 = 0.0f, dv1 = 0.0f, dv2 = 0.0f, dv3 = 0.0f, dv4 = 0.0f;
        if constexpr (LMSG >= 2) load_g2(off_p2, dv0, dv1, dv2, dv3, dv4);
        if (c < cq_2) {
            const float g0 = (kP41 ? p41_q2 : load_g0(off_q2));
            dv0 = fmaf(0.447213595f, g0 * a2_0, dv0);
            dv1 = fmaf(0.447213595f, g0 * a2_1, dv1);
            dv2 = fmaf(0.447213595f, g0 * a2_2, dv2);
            dv3 = fmaf(0.447213595f, g0 * a2_3, dv3);
            dv4 = fmaf(0.447213595f, g0 * a2_4, dv4);
            da2_0 = fmaf(0.447213595f, g0 * v0, da2_0);
            da2_1 = fmaf(0.447213595f, g0 * v1, da2_1);
            da2_2 = fmaf(0.447213595f, g0 * v2, da2_2);
            da2_3 = fmaf(0.447213595f, g0 * v3, da2_3);
            da2_4 = fmaf(0.447213595f, g0 * v4, da2_4);
        }
        if constexpr (LMSG >= 2) if (c < cq_12) {
            float g0, g1, g2, g3, g4; load_g2(off_q12, g0, g1, g2, g3, g4);
            dv0 = fmaf(-0.534522484f, g2 * a2_0, dv0);
            dv0 = fmaf(0.46291005f, g3 * a2_1, dv0);
            dv0 = fmaf(-0.534522484f, g0 * a2_2, dv0);
            dv0 = fmaf(0.46291005f, g1 * a2_3, dv0);
            dv1 = fmaf(0.46291005f, g3 * a2_0, dv1);
            dv1 = fmaf(0.267261242f, g2 * a2_1, dv1);
            dv1 = fmaf(-0.46291005f, g4 * a2_1, dv1);
            dv1 = fmaf(0.267261242f, g1 * a2_2, dv1);
            dv1 = fmaf(0.46291005f, g0 * a2_3, dv1);
            dv1 = fmaf(-0.46291005f, g1 * a2_4, dv1);
            dv2 = fmaf(-0.534522484f, g0 * a2_0, dv2);
            dv2 = fmaf(0.267261242f, g1 * a2_1, dv2);
            dv2 = fmaf(0.534522484f, g2 * a2_2, dv2);
            dv2 = fmaf(0.267261242f, g3 * a2_3, dv2);
            dv2 = fmaf(-0.534522484f, g4 * a2_4, dv2);
            dv3 = fmaf(0.46291005f, g1 * a2_0, dv3);
            dv3 = fmaf(0.46291005f, g0 * a2_1, dv3);
            dv3 = fmaf(0.267261242f, g3 * a2_2, dv3);
            dv3 = fmaf(0.267261242f, g2 * a2_3, dv3);
            dv3 = fmaf(0.46291005f, g4 * a2_3, dv3);
            dv3 = fmaf(0.46291005f, g3 * a2_4, dv3);
            dv4 = fmaf(-0.46291005f, g1 * a2_1, dv4);
            dv4 = fmaf(-0.534522484f, g4 * a2_2, dv4);
            dv4 = fmaf(0.46291005f, g3 * a2_3, dv4);
            dv4 = fmaf(-0.534522484f, g2 * a2_4, dv4);
            da2_0 = fmaf(-0.534522484f, g2 * v0, da2_0);
            da2_0 = fmaf(0.46291005f, g3 * v1, da2_0);
            da2_0 = fmaf(-0.534522484f, g0 * v2, da2_0);
            da2_0 = fmaf(0.46291005f, g1 * v3, da2_0);
            da2_1 = fmaf(0.46291005f, g3 * v0, da2_1);
            da2_1 = fmaf(0.267261242f, g2 * v1, da2_1);
            da2_1 = fmaf(-0.46291005f, g4 * v1, da2_1);
            da2_1 = fmaf(0.267261242f, g1 * v2, da2_1);
            da2_1 = fmaf(0.46291005f, g0 * v3, da2_1);
            da2_1 = fmaf(-0.46291005f, g1 * v4, da2_1);
            da2_2 = fmaf(-0.534522484f, g0 * v0, da2_2);
            da2_2 = fmaf(0.267261242f, g1 * v1, da2_2);
            da2_2 = fmaf(0.534522484f, g2 * v2, da2_2);
            da2_2 = fmaf(0.267261242f, g3 * v3, da2_2);
            da2_2 = fmaf(-0.534522484f, g4 * v4, da2_2);
            da2_3 = fmaf(0.46291005f, g1 * v0, da2_3);
            da2_3 = fmaf(0.46291005f, g0 * v1, da2_3);
            da2_3 = fmaf(0.267261242f, g3 * v2, da2_3);
            da2_3 = fmaf(0.267261242f, g2 * v3, da2_3);
            da2_3 = fmaf(0.46291005f, g4 * v3, da2_3);
            da2_3 = fmaf(0.46291005f, g3 * v4, da2_3);
            da2_4 = fmaf(-0.46291005f, g1 * v1, da2_4);
            da2_4 = fmaf(-0.534522484f, g4 * v2, da2_4);
            da2_4 = fmaf(0.46291005f, g3 * v3, da2_4);
            da2_4 = fmaf(-0.534522484f, g2 * v4, da2_4);
        }
        da0_0 = fmaf(dv0, a2_0, da0_0);
        da0_0 = fmaf(dv1, a2_1, da0_0);
        da0_0 = fmaf(dv2, a2_2, da0_0);
        da0_0 = fmaf(dv3, a2_3, da0_0);
        da0_0 = fmaf(dv4, a2_4, da0_0);
        da2_0 = fmaf(dv0, a0_0, da2_0);
        da2_1 = fmaf(dv1, a0_0, da2_1);
        da2_2 = fmaf(dv2, a0_0, da2_2);
        da2_3 = fmaf(dv3, a0_0, da2_3);
        da2_4 = fmaf(dv4, a0_0, da2_4);
    }
    if (c < cp_3) {
        float v0;
        v0 = fmaf(0.577350269f, a1_2 * a1_2, fmaf(0.577350269f, a1_1 * a1_1, 0.577350269f * (a1_0 * a1_0)));
        float dv0 = 0.0f;
        dv0 = (kP41 ? p41_p3 : load_g0(off_p3));
        if (c < cq_7) {
            float g0, g1, g2; load_g1(off_q7, g0, g1, g2);
            dv0 = fmaf(g0, a1_0, dv0);
            dv0 = fmaf(g1, a1_1, dv0);
            dv0 = fmaf(g2, a1_2, dv0);
            da1_0 = fmaf(g0, v0, da1_0);
            da1_1 = fmaf(g1, v0, da1_1);
            da1_2 = fmaf(g2, v0, da1_2);
        }
        if constexpr (LMSG >= 2) if (c < cq_13) {
            float g0, g1, g2, g3, g4; load_g2(off_q13, g0, g1, g2, g3, g4);
            dv0 = fmaf(g0, a2_0, dv0);
            dv0 = fmaf(g1, a2_1, dv0);
            dv0 = fmaf(g2, a2_2, dv0);
            dv0 = fmaf(g3, a2_3, dv0);
            dv0 = fmaf(g4, a2_4, dv0);
            da2_0 = fmaf(g0, v0, da2_0);
            da2_1 = fmaf(g1, v0, da2_1);
            da2_2 = fmaf(g2, v0, da2_2);
            da2_3 = fmaf(g3, v0, da2_3);
            da2_4 = fmaf(g4, v0, da2_4);
        }
        da1_0 = fmaf(0.577350269f, dv0 * a1_0, da1_0);
        da1_1 = fmaf(0.577350269f, dv0 * a1_1, da1_1);
        da1_2 = fmaf(0.577350269f, dv0 * a1_2, da1_2);
        da1_0 = fmaf(0.577350269f, dv0 * a1_0, da1_0);
        da1_1 = fmaf(0.577350269f, dv0 * a1_1, da1_1);
        da1_2 = fmaf(0.577350269f, dv0 * a1_2, da1_2);
    }
    if (c < cp_4) {
        float v0, v1, v2, v3, v4;
        v0 = fmaf(0.707106781f, a1_2 * a1_0, 0.707106781f * (a1_0 * a1_2));
        v1 = fmaf(0.707106781f, a1_1 * a1_0, 0.707106781f * (a1_0 * a1_1));
        v2 = fmaf(-0.40824829f, a1_2 * a1_2, fmaf(0.816496581f, a1_1 * a1_1, -0.40824829f * (a1_0 * a1_0)));
        v3 = fmaf(0.707106781f, a1_2 * a1_1, 0.707106781f * (a1_1 * a1_2));
        v4 = fmaf(0.707106781f, a1_2 * a1_2, -0.707106781f * (a1_0 * a1_0));
        float dv0 = 0.0f, dv1 = 0.0f, dv2 = 0.0f, dv3 = 0.0f, dv4 = 0.0f;
        if constexpr (LMSG >= 2) load_g2(off_p4, dv0, dv1, dv2, dv3, dv4);
        if (c < cq_3) {
            const float g0 = (kP41 ? p41_q3 : load_g0(off_q3));
            dv0 = fmaf(0.447213595f, g0 * a2_0, dv0);
            dv1 = fmaf(0.447213595f, g0 * a2_1, dv1);
            dv2 = fmaf(0.447213595f, g0 * a2_2, dv2);
            dv3 = fmaf(0.447213595f, g0 * a2_3, dv3);
            dv4 = fmaf(0.447213595f, g0 * a2_4, dv4);
            da2_0 = fmaf(0.447213595f, g0 * v0, da2_0);
            da2_1 = fmaf(0.447213595f, g0 * v1, da2_1);
            da2_2 = fmaf(0.447213595f, g0 * v2, da2_2);
            da2_3 = fmaf(0.447213595f, g0 * v3, da2_3);
            da2_4 = fmaf(0.447213595f, g0 * v4, da2_4);
        }
        if constexpr (LMSG >= 2) if (c < cq_14) {
            float g0, g1, g2, g3, g4; load_g2(off_q14, g0, g1, g2, g3, g4);
            dv0 = fmaf(-0.534522484f, g2 * a2_0, dv0);
            dv0 = fmaf(0.46291005f, g3 * a2_1, dv0);
            dv0 = fmaf(-0.534522484f, g0 * a2_2, dv0);
            dv0 = fmaf(0.46291005f, g1 * a2_3, dv0);
            dv1 = fmaf(0.46291005f, g3 * a2_0, dv1);
            dv1 = fmaf(0.267261242f, g2 * a2_1, dv1);
            dv1 = fmaf(-0.46291005f, g4 * a2_1, dv1);
            dv1 = fmaf(0.267261242f, g1 * a2_2, dv1);
            dv1 = fmaf(0.46291005f, g0 * a2_3, dv1);
            dv1 = fmaf(-0.46291005f, g1 * a2_4, dv1);
            dv2 = fmaf(-0.534522484f, g0 * a2_0, dv2);
            dv2 = fmaf(0.267261242f, g1 * a2_1, dv2);
            dv2 = fmaf(0.534522484f, g2 * a2_2, dv2);
            dv2 = fmaf(0.267261242f, g3 * a2_3, dv2);
            dv2 = fmaf(-0.534522484f, g4 * a2_4, dv2);
            dv3 = fmaf(0.46291005f, g1 * a2_0, dv3);
            dv3 = fmaf(0.46291005f, g0 * a2_1, dv3);
            dv3 = fmaf(0.267261242f, g3 * a2_2, dv3);
            dv3 = fmaf(0.267261242f, g2 * a2_3, dv3);
            dv3 = fmaf(0.46291005f, g4 * a2_3, dv3);
            dv3 = fmaf(0.46291005f, g3 * a2_4, dv3);
            dv4 = fmaf(-0.46291005f, g1 * a2_1, dv4);
            dv4 = fmaf(-0.534522484f, g4 * a2_2, dv4);
            dv4 = fmaf(0.46291005f, g3 * a2_3, dv4);
            dv4 = fmaf(-0.534522484f, g2 * a2_4, dv4);
            da2_0 = fmaf(-0.534522484f, g2 * v0, da2_0);
            da2_0 = fmaf(0.46291005f, g3 * v1, da2_0);
            da2_0 = fmaf(-0.534522484f, g0 * v2, da2_0);
            da2_0 = fmaf(0.46291005f, g1 * v3, da2_0);
            da2_1 = fmaf(0.46291005f, g3 * v0, da2_1);
            da2_1 = fmaf(0.267261242f, g2 * v1, da2_1);
            da2_1 = fmaf(-0.46291005f, g4 * v1, da2_1);
            da2_1 = fmaf(0.267261242f, g1 * v2, da2_1);
            da2_1 = fmaf(0.46291005f, g0 * v3, da2_1);
            da2_1 = fmaf(-0.46291005f, g1 * v4, da2_1);
            da2_2 = fmaf(-0.534522484f, g0 * v0, da2_2);
            da2_2 = fmaf(0.267261242f, g1 * v1, da2_2);
            da2_2 = fmaf(0.534522484f, g2 * v2, da2_2);
            da2_2 = fmaf(0.267261242f, g3 * v3, da2_2);
            da2_2 = fmaf(-0.534522484f, g4 * v4, da2_2);
            da2_3 = fmaf(0.46291005f, g1 * v0, da2_3);
            da2_3 = fmaf(0.46291005f, g0 * v1, da2_3);
            da2_3 = fmaf(0.267261242f, g3 * v2, da2_3);
            da2_3 = fmaf(0.267261242f, g2 * v3, da2_3);
            da2_3 = fmaf(0.46291005f, g4 * v3, da2_3);
            da2_3 = fmaf(0.46291005f, g3 * v4, da2_3);
            da2_4 = fmaf(-0.46291005f, g1 * v1, da2_4);
            da2_4 = fmaf(-0.534522484f, g4 * v2, da2_4);
            da2_4 = fmaf(0.46291005f, g3 * v3, da2_4);
            da2_4 = fmaf(-0.534522484f, g2 * v4, da2_4);
        }
        da1_0 = fmaf(-0.40824829f, dv2 * a1_0, da1_0);
        da1_0 = fmaf(-0.707106781f, dv4 * a1_0, da1_0);
        da1_0 = fmaf(0.707106781f, dv1 * a1_1, da1_0);
        da1_0 = fmaf(0.707106781f, dv0 * a1_2, da1_0);
        da1_1 = fmaf(0.707106781f, dv1 * a1_0, da1_1);
        da1_1 = fmaf(0.816496581f, dv2 * a1_1, da1_1);
        da1_1 = fmaf(0.707106781f, dv3 * a1_2, da1_1);
        da1_2 = fmaf(0.707106781f, dv0 * a1_0, da1_2);
        da1_2 = fmaf(0.707106781f, dv3 * a1_1, da1_2);
        da1_2 = fmaf(-0.40824829f, dv2 * a1_2, da1_2);
        da1_2 = fmaf(0.707106781f, dv4 * a1_2, da1_2);
        da1_0 = fmaf(-0.40824829f, dv2 * a1_0, da1_0);
        da1_0 = fmaf(-0.707106781f, dv4 * a1_0, da1_0);
        da1_0 = fmaf(0.707106781f, dv1 * a1_1, da1_0);
        da1_0 = fmaf(0.707106781f, dv0 * a1_2, da1_0);
        da1_1 = fmaf(0.707106781f, dv1 * a1_0, da1_1);
        da1_1 = fmaf(0.816496581f, dv2 * a1_1, da1_1);
        da1_1 = fmaf(0.707106781f, dv3 * a1_2, da1_1);
        da1_2 = fmaf(0.707106781f, dv0 * a1_0, da1_2);
        da1_2 = fmaf(0.707106781f, dv3 * a1_1, da1_2);
        da1_2 = fmaf(-0.40824829f, dv2 * a1_2, da1_2);
        da1_2 = fmaf(0.707106781f, dv4 * a1_2, da1_2);
    }
    if (c < cp_5) {
        float v0, v1, v2;
        v0 = fmaf(0.547722558f, a1_2 * a2_0, fmaf(0.547722558f, a1_1 * a2_1, fmaf(-0.547722558f, a1_0 * a2_4, -0.316227766f * (a1_0 * a2_2))));
        v1 = fmaf(0.547722558f, a1_2 * a2_3, fmaf(0.632455532f, a1_1 * a2_2, 0.547722558f * (a1_0 * a2_1)));
        v2 = fmaf(0.547722558f, a1_2 * a2_4, fmaf(-0.316227766f, a1_2 * a2_2, fmaf(0.547722558f, a1_1 * a2_3, 0.547722558f * (a1_0 * a2_0))));
        float dv0 = 0.0f, dv1 = 0.0f, dv2 = 0.0f;
        load_g1(off_p5, dv0, dv1, dv2);
        if (c < cq_8) {
            float g0, g1, g2; load_g1(off_q8, g0, g1, g2);
            dv0 = fmaf(0.547722558f, g2 * a2_0, dv0);
            dv0 = fmaf(0.547722558f, g1 * a2_1, dv0);
            dv0 = fmaf(-0.316227766f, g0 * a2_2, dv0);
            dv0 = fmaf(-0.547722558f, g0 * a2_4, dv0);
            dv1 = fmaf(0.547722558f, g0 * a2_1, dv1);
            dv1 = fmaf(0.632455532f, g1 * a2_2, dv1);
            dv1 = fmaf(0.547722558f, g2 * a2_3, dv1);
            dv2 = fmaf(0.547722558f, g0 * a2_0, dv2);
            dv2 = fmaf(-0.316227766f, g2 * a2_2, dv2);
            dv2 = fmaf(0.547722558f, g1 * a2_3, dv2);
            dv2 = fmaf(0.547722558f, g2 * a2_4, dv2);
            da2_0 = fmaf(0.547722558f, g2 * v0, da2_0);
            da2_0 = fmaf(0.547722558f, g0 * v2, da2_0);
            da2_1 = fmaf(0.547722558f, g1 * v0, da2_1);
            da2_1 = fmaf(0.547722558f, g0 * v1, da2_1);
            da2_2 = fmaf(-0.316227766f, g0 * v0, da2_2);
            da2_2 = fmaf(0.632455532f, g1 * v1, da2_2);
            da2_2 = fmaf(-0.316227766f, g2 * v2, da2_2);
            da2_3 = fmaf(0.547722558f, g2 * v1, da2_3);
            da2_3 = fmaf(0.547722558f, g1 * v2, da2_3);
            da2_4 = fmaf(-0.547722558f, g0 * v0, da2_4);
            da2_4 = fmaf(0.547722558f, g2 * v2, da2_4);
        }
        da1_0 = fmaf(0.547722558f, dv2 * a2_0, da1_0);
        da1_0 = fmaf(0.547722558f, dv1 * a2_1, da1_0);
        da1_0 = fmaf(-0.316227766f, dv0 * a2_2, da1_0);
        da1_0 = fmaf(-0.547722558f, dv0 * a2_4, da1_0);
        da1_1 = fmaf(0.547722558f, dv0 * a2_1, da1_1);
        da1_1 = fmaf(0.632455532f, dv1 * a2_2, da1_1);
        da1_1 = fmaf(0.547722558f, dv2 * a2_3, da1_1);
        da1_2 = fmaf(0.547722558f, dv0 * a2_0, da1_2);
        da1_2 = fmaf(-0.316227766f, dv2 * a2_2, da1_2);
        da1_2 = fmaf(0.547722558f, dv1 * a2_3, da1_2);
        da1_2 = fmaf(0.547722558f, dv2 * a2_4, da1_2);
        da2_0 = fmaf(0.547722558f, dv2 * a1_0, da2_0);
        da2_0 = fmaf(0.547722558f, dv0 * a1_2, da2_0);
        da2_1 = fmaf(0.547722558f, dv1 * a1_0, da2_1);
        da2_1 = fmaf(0.547722558f, dv0 * a1_1, da2_1);
        da2_2 = fmaf(-0.316227766f, dv0 * a1_0, da2_2);
        da2_2 = fmaf(0.632455532f, dv1 * a1_1, da2_2);
        da2_2 = fmaf(-0.316227766f, dv2 * a1_2, da2_2);
        da2_3 = fmaf(0.547722558f, dv2 * a1_1, da2_3);
        da2_3 = fmaf(0.547722558f, dv1 * a1_2, da2_3);
        da2_4 = fmaf(-0.547722558f, dv0 * a1_0, da2_4);
        da2_4 = fmaf(0.547722558f, dv2 * a1_2, da2_4);
    }
    if (c < cp_6) {
        float v0;
        v0 = fmaf(0.447213595f, a2_4 * a2_4, fmaf(0.447213595f, a2_3 * a2_3, fmaf(0.447213595f, a2_2 * a2_2, fmaf(0.447213595f, a2_1 * a2_1, 0.447213595f * (a2_0 * a2_0)))));
        float dv0 = 0.0f;
        dv0 = (kP41 ? p41_p6 : load_g0(off_p6));
        if (c < cq_9) {
            float g0, g1, g2; load_g1(off_q9, g0, g1, g2);
            dv0 = fmaf(g0, a1_0, dv0);
            dv0 = fmaf(g1, a1_1, dv0);
            dv0 = fmaf(g2, a1_2, dv0);
            da1_0 = fmaf(g0, v0, da1_0);
            da1_1 = fmaf(g1, v0, da1_1);
            da1_2 = fmaf(g2, v0, da1_2);
        }
        if constexpr (LMSG >= 2) if (c < cq_15) {
            float g0, g1, g2, g3, g4; load_g2(off_q15, g0, g1, g2, g3, g4);
            dv0 = fmaf(g0, a2_0, dv0);
            dv0 = fmaf(g1, a2_1, dv0);
            dv0 = fmaf(g2, a2_2, dv0);
            dv0 = fmaf(g3, a2_3, dv0);
            dv0 = fmaf(g4, a2_4, dv0);
            da2_0 = fmaf(g0, v0, da2_0);
            da2_1 = fmaf(g1, v0, da2_1);
            da2_2 = fmaf(g2, v0, da2_2);
            da2_3 = fmaf(g3, v0, da2_3);
            da2_4 = fmaf(g4, v0, da2_4);
        }
        da2_0 = fmaf(0.447213595f, dv0 * a2_0, da2_0);
        da2_1 = fmaf(0.447213595f, dv0 * a2_1, da2_1);
        da2_2 = fmaf(0.447213595f, dv0 * a2_2, da2_2);
        da2_3 = fmaf(0.447213595f, dv0 * a2_3, da2_3);
        da2_4 = fmaf(0.447213595f, dv0 * a2_4, da2_4);
        da2_0 = fmaf(0.447213595f, dv0 * a2_0, da2_0);
        da2_1 = fmaf(0.447213595f, dv0 * a2_1, da2_1);
        da2_2 = fmaf(0.447213595f, dv0 * a2_2, da2_2);
        da2_3 = fmaf(0.447213595f, dv0 * a2_3, da2_3);
        da2_4 = fmaf(0.447213595f, dv0 * a2_4, da2_4);
    }
    if (c < cp_7) {
        float v0, v1, v2, v3, v4;
        v0 = fmaf(0.46291005f, a2_3 * a2_1, fmaf(-0.534522484f, a2_2 * a2_0, fmaf(0.46291005f, a2_1 * a2_3, -0.534522484f * (a2_0 * a2_2))));
        v1 = fmaf(-0.46291005f, a2_4 * a2_1, fmaf(0.46291005f, a2_3 * a2_0, fmaf(0.267261242f, a2_2 * a2_1, fmaf(-0.46291005f, a2_1 * a2_4, fmaf(0.267261242f, a2_1 * a2_2, 0.46291005f * (a2_0 * a2_3))))));
        v2 = fmaf(-0.534522484f, a2_4 * a2_4, fmaf(0.267261242f, a2_3 * a2_3, fmaf(0.534522484f, a2_2 * a2_2, fmaf(0.267261242f, a2_1 * a2_1, -0.534522484f * (a2_0 * a2_0)))));
        v3 = fmaf(0.46291005f, a2_4 * a2_3, fmaf(0.46291005f, a2_3 * a2_4, fmaf(0.267261242f, a2_3 * a2_2, fmaf(0.267261242f, a2_2 * a2_3, fmaf(0.46291005f, a2_1 * a2_0, 0.46291005f * (a2_0 * a2_1))))));
        v4 = fmaf(-0.534522484f, a2_4 * a2_2, fmaf(0.46291005f, a2_3 * a2_3, fmaf(-0.534522484f, a2_2 * a2_4, -0.46291005f * (a2_1 * a2_1))));
        float dv0 = 0.0f, dv1 = 0.0f, dv2 = 0.0f, dv3 = 0.0f, dv4 = 0.0f;
        if constexpr (LMSG >= 2) load_g2(off_p7, dv0, dv1, dv2, dv3, dv4);
        if (c < cq_4) {
            const float g0 = (kP41 ? p41_q4 : load_g0(off_q4));
            dv0 = fmaf(0.447213595f, g0 * a2_0, dv0);
            dv1 = fmaf(0.447213595f, g0 * a2_1, dv1);
            dv2 = fmaf(0.447213595f, g0 * a2_2, dv2);
            dv3 = fmaf(0.447213595f, g0 * a2_3, dv3);
            dv4 = fmaf(0.447213595f, g0 * a2_4, dv4);
            da2_0 = fmaf(0.447213595f, g0 * v0, da2_0);
            da2_1 = fmaf(0.447213595f, g0 * v1, da2_1);
            da2_2 = fmaf(0.447213595f, g0 * v2, da2_2);
            da2_3 = fmaf(0.447213595f, g0 * v3, da2_3);
            da2_4 = fmaf(0.447213595f, g0 * v4, da2_4);
        }
        da2_0 = fmaf(-0.534522484f, dv2 * a2_0, da2_0);
        da2_0 = fmaf(0.46291005f, dv3 * a2_1, da2_0);
        da2_0 = fmaf(-0.534522484f, dv0 * a2_2, da2_0);
        da2_0 = fmaf(0.46291005f, dv1 * a2_3, da2_0);
        da2_1 = fmaf(0.46291005f, dv3 * a2_0, da2_1);
        da2_1 = fmaf(0.267261242f, dv2 * a2_1, da2_1);
        da2_1 = fmaf(-0.46291005f, dv4 * a2_1, da2_1);
        da2_1 = fmaf(0.267261242f, dv1 * a2_2, da2_1);
        da2_1 = fmaf(0.46291005f, dv0 * a2_3, da2_1);
        da2_1 = fmaf(-0.46291005f, dv1 * a2_4, da2_1);
        da2_2 = fmaf(-0.534522484f, dv0 * a2_0, da2_2);
        da2_2 = fmaf(0.267261242f, dv1 * a2_1, da2_2);
        da2_2 = fmaf(0.534522484f, dv2 * a2_2, da2_2);
        da2_2 = fmaf(0.267261242f, dv3 * a2_3, da2_2);
        da2_2 = fmaf(-0.534522484f, dv4 * a2_4, da2_2);
        da2_3 = fmaf(0.46291005f, dv1 * a2_0, da2_3);
        da2_3 = fmaf(0.46291005f, dv0 * a2_1, da2_3);
        da2_3 = fmaf(0.267261242f, dv3 * a2_2, da2_3);
        da2_3 = fmaf(0.267261242f, dv2 * a2_3, da2_3);
        da2_3 = fmaf(0.46291005f, dv4 * a2_3, da2_3);
        da2_3 = fmaf(0.46291005f, dv3 * a2_4, da2_3);
        da2_4 = fmaf(-0.46291005f, dv1 * a2_1, da2_4);
        da2_4 = fmaf(-0.534522484f, dv4 * a2_2, da2_4);
        da2_4 = fmaf(0.46291005f, dv3 * a2_3, da2_4);
        da2_4 = fmaf(-0.534522484f, dv2 * a2_4, da2_4);
        da2_0 = fmaf(-0.534522484f, dv2 * a2_0, da2_0);
        da2_0 = fmaf(0.46291005f, dv3 * a2_1, da2_0);
        da2_0 = fmaf(-0.534522484f, dv0 * a2_2, da2_0);
        da2_0 = fmaf(0.46291005f, dv1 * a2_3, da2_0);
        da2_1 = fmaf(0.46291005f, dv3 * a2_0, da2_1);
        da2_1 = fmaf(0.267261242f, dv2 * a2_1, da2_1);
        da2_1 = fmaf(-0.46291005f, dv4 * a2_1, da2_1);
        da2_1 = fmaf(0.267261242f, dv1 * a2_2, da2_1);
        da2_1 = fmaf(0.46291005f, dv0 * a2_3, da2_1);
        da2_1 = fmaf(-0.46291005f, dv1 * a2_4, da2_1);
        da2_2 = fmaf(-0.534522484f, dv0 * a2_0, da2_2);
        da2_2 = fmaf(0.267261242f, dv1 * a2_1, da2_2);
        da2_2 = fmaf(0.534522484f, dv2 * a2_2, da2_2);
        da2_2 = fmaf(0.267261242f, dv3 * a2_3, da2_2);
        da2_2 = fmaf(-0.534522484f, dv4 * a2_4, da2_2);
        da2_3 = fmaf(0.46291005f, dv1 * a2_0, da2_3);
        da2_3 = fmaf(0.46291005f, dv0 * a2_1, da2_3);
        da2_3 = fmaf(0.267261242f, dv3 * a2_2, da2_3);
        da2_3 = fmaf(0.267261242f, dv2 * a2_3, da2_3);
        da2_3 = fmaf(0.46291005f, dv4 * a2_3, da2_3);
        da2_3 = fmaf(0.46291005f, dv3 * a2_4, da2_3);
        da2_4 = fmaf(-0.46291005f, dv1 * a2_1, da2_4);
        da2_4 = fmaf(-0.534522484f, dv4 * a2_2, da2_4);
        da2_4 = fmaf(0.46291005f, dv3 * a2_3, da2_4);
        da2_4 = fmaf(-0.534522484f, dv2 * a2_4, da2_4);
    }
    if (c < nl0) dA1.p[0][(int64_t)i * nl0 + c] = da0_0;
    if (c < nl1) { float* d1 = dA1.p[1] + (int64_t)i * 3 * nl1 + c; d1[0] = da1_0; d1[nl1] = da1_1; d1[2 * nl1] = da1_2; }
    if (c < nl2) { float* d2 = dA1.p[2] + (int64_t)i * 5 * nl2 + c; d2[0] = da2_0; d2[nl2] = da2_1; d2[2 * nl2] = da2_2; d2[3 * nl2] = da2_3; d2[4 * nl2] = da2_4; }
#if LOUP_ZF_BODY
    if (zf.flag != nullptr && s_zf != 0) zbl_node_bwd_row<NL16 ? 16 : 32>(zf, i, lx, rmask);  // p45
#endif
