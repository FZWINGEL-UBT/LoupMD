// Body of ilmlip_l1_node_fwd_lf2_msg_L3_kernel and of its ZBL-fold twin ilmlip_l1_node_fwd_lf2_msg_L3_zf_kernel (p45), included inside
// both kernels in ilmlip_lf2_kernels.cuh: no include guard. LOUP_ZF_BODY (set by the including kernel) turns
// on the fold blocks; the plain kernel compiles exactly as before p45.
    extern __shared__ float s_W[];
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
    const int i = blockIdx.x * (NL16 ? 8 : 4) + ay;
    if (i >= N) return;
    const int nl0 = n_l.v[0], nl1 = n_l.v[1], nl2 = n_l.v[2], nl3 = n_l.v[3];
    float* xi = x_out + (int64_t)i * n_feat_pad;
    float am = 0.0f;
    float acc0[HAS_W0 ? QMAX : 1];
    float acc1_0[QMAX], acc1_1[QMAX], acc1_2[QMAX];
    float acc2_0[LMSG >= 2 ? QMAX : 1], acc2_1[LMSG >= 2 ? QMAX : 1], acc2_2[LMSG >= 2 ? QMAX : 1];
    float acc2_3[LMSG >= 2 ? QMAX : 1], acc2_4[LMSG >= 2 ? QMAX : 1];
    #pragma unroll
    for (int k = 0; k < QMAX; ++k) {
        if constexpr (HAS_W0) acc0[k] = 0.0f;
        acc1_0[k] = 0.0f; acc1_1[k] = 0.0f; acc1_2[k] = 0.0f;
        if constexpr (LMSG >= 2) { acc2_0[k] = 0.0f; acc2_1[k] = 0.0f; acc2_2[k] = 0.0f; acc2_3[k] = 0.0f; acc2_4[k] = 0.0f; }
    }
    auto emit0 = [&](int off, float v0) {
        const int f = off + c;
        if constexpr (NORM) { const float vn = (v0 - __ldg(mu_x + f)) * __ldg(inv_std_x + f); xi[f] = vn; am = fmaxf(am, fabsf(vn)); }
        else { xi[f] = v0; }
        if constexpr (HAS_W0) {
            #pragma unroll
            for (int q = 0; q < QMAX; ++q) {
                if (q < n_msg) acc0[q] = fmaf(v0, s_W0[q * m0d + f], acc0[q]);
            }
        }
    };
    auto emit1 = [&](int off, float v0, float v1, float v2) {
        const int f = off + c;
        #pragma unroll
        for (int q = 0; q < QMAX; ++q) {
            if (q < n_msg) {
                const float w = s_W1[q * m1d + f];
                acc1_0[q] = fmaf(v0, w, acc1_0[q]); acc1_1[q] = fmaf(v1, w, acc1_1[q]); acc1_2[q] = fmaf(v2, w, acc1_2[q]);
            }
        }
    };
    auto emit2 = [&](int off, float v0, float v1, float v2, float v3, float v4) {
        if constexpr (LMSG >= 2) {
            const int f = off + c;
            #pragma unroll
            for (int q = 0; q < QMAX; ++q) {
                if (q < n_msg) {
                    const float w = s_W2[q * m2d + f];
                    acc2_0[q] = fmaf(v0, w, acc2_0[q]); acc2_1[q] = fmaf(v1, w, acc2_1[q]); acc2_2[q] = fmaf(v2, w, acc2_2[q]);
                    acc2_3[q] = fmaf(v3, w, acc2_3[q]); acc2_4[q] = fmaf(v4, w, acc2_4[q]);
                }
            }
        }
    };
    const float a0_0 = (c < nl0) ? A1.p[0][(int64_t)i * nl0 + c] : 0.0f;
    float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f;
    if (c < nl1) { const float* s1 = A1.p[1] + (int64_t)i * 3 * nl1 + c; a1_0 = s1[0]; a1_1 = s1[nl1]; a1_2 = s1[2 * nl1]; }
    float a2_0 = 0.0f, a2_1 = 0.0f, a2_2 = 0.0f, a2_3 = 0.0f, a2_4 = 0.0f;
    if (c < nl2) { const float* s2 = A1.p[2] + (int64_t)i * 5 * nl2 + c; a2_0 = s2[0]; a2_1 = s2[nl2]; a2_2 = s2[2 * nl2]; a2_3 = s2[3 * nl2]; a2_4 = s2[4 * nl2]; }
    float a3_0 = 0.0f, a3_1 = 0.0f, a3_2 = 0.0f, a3_3 = 0.0f, a3_4 = 0.0f, a3_5 = 0.0f, a3_6 = 0.0f;
    if (c < nl3) { const float* s3 = A1.p[3] + (int64_t)i * 7 * nl3 + c; a3_0 = s3[0]; a3_1 = s3[nl3]; a3_2 = s3[2 * nl3]; a3_3 = s3[3 * nl3]; a3_4 = s3[4 * nl3]; a3_5 = s3[5 * nl3]; a3_6 = s3[6 * nl3]; }
    if (c < nl0) emit0(0, a0_0);
    if (c < nl1) emit1(0, a1_0, a1_1, a1_2);
    if constexpr (LMSG >= 2) { if (c < nl2) emit2(0, a2_0, a2_1, a2_2, a2_3, a2_4); }
    const int cp_0 = nl0;
    const int cp_1 = (nl0 < nl1 ? nl0 : nl1);
    const int cp_2 = (nl0 < nl2 ? nl0 : nl2);
    const int cp_3 = nl1;
    const int cp_4 = nl1;
    const int cp_5 = (nl1 < nl2 ? nl1 : nl2);
    const int cp_6 = (nl1 < nl3 ? nl1 : nl3);
    const int cp_7 = nl2;
    const int cp_8 = nl2;
    const int cp_9 = (nl2 < nl3 ? nl2 : nl3);
    const int cp_10 = nl3;
    const int cp_11 = nl3;
    const int cq_0 = nl0;
    const int cq_1 = (nl0 < nl1 ? nl0 : nl1);
    const int cq_2 = (nl0 < nl2 ? nl0 : nl2);
    const int cq_3 = (nl1 < nl2 ? nl1 : nl2);
    const int cq_4 = ((nl1 < nl2 ? nl1 : nl2) < nl3 ? (nl1 < nl2 ? nl1 : nl2) : nl3);
    const int cq_5 = nl2;
    const int cq_6 = (nl0 < nl3 ? nl0 : nl3);
    const int cq_7 = (nl2 < nl3 ? nl2 : nl3);
    const int cq_8 = (nl0 < nl1 ? nl0 : nl1);
    const int cq_9 = ((nl0 < nl1 ? nl0 : nl1) < nl2 ? (nl0 < nl1 ? nl0 : nl1) : nl2);
    const int cq_10 = nl1;
    const int cq_11 = (nl1 < nl2 ? nl1 : nl2);
    const int cq_12 = (nl1 < nl3 ? nl1 : nl3);
    const int cq_13 = (nl1 < nl2 ? nl1 : nl2);
    const int cq_14 = ((nl0 < nl2 ? nl0 : nl2) < nl3 ? (nl0 < nl2 ? nl0 : nl2) : nl3);
    const int cq_15 = (nl2 < nl3 ? nl2 : nl3);
    const int cq_16 = (nl1 < nl3 ? nl1 : nl3);
    const int cq_17 = (nl1 < nl3 ? nl1 : nl3);
    const int cq_18 = (nl0 < nl2 ? nl0 : nl2);
    const int cq_19 = (nl0 < nl1 ? nl0 : nl1);
    const int cq_20 = (nl0 < nl2 ? nl0 : nl2);
    const int cq_21 = (nl1 < nl2 ? nl1 : nl2);
    const int cq_22 = (nl1 < nl2 ? nl1 : nl2);
    const int cq_23 = ((nl0 < nl1 ? nl0 : nl1) < nl3 ? (nl0 < nl1 ? nl0 : nl1) : nl3);
    const int cq_24 = ((nl1 < nl2 ? nl1 : nl2) < nl3 ? (nl1 < nl2 ? nl1 : nl2) : nl3);
    const int cq_25 = nl2;
    const int cq_26 = ((nl1 < nl2 ? nl1 : nl2) < nl3 ? (nl1 < nl2 ? nl1 : nl2) : nl3);
    const int cq_27 = (nl2 < nl3 ? nl2 : nl3);
    const int cq_28 = (nl0 < nl3 ? nl0 : nl3);
    const int cq_29 = (nl2 < nl3 ? nl2 : nl3);
    int b0_cur = nl0, b1_cur = nl1, b2_cur = nl2;
    const int off_p0 = b0_cur; b0_cur += cp_0;
    const int off_p1 = b1_cur; b1_cur += cp_1;
    const int off_p2 = b2_cur; if constexpr (LMSG >= 2) b2_cur += cp_2;
    const int off_p3 = b0_cur; b0_cur += cp_3;
    const int off_p4 = b2_cur; if constexpr (LMSG >= 2) b2_cur += cp_4;
    const int off_p5 = b1_cur; b1_cur += cp_5;
    const int off_p6 = b2_cur; if constexpr (LMSG >= 2) b2_cur += cp_6;
    const int off_p7 = b0_cur; b0_cur += cp_7;
    const int off_p8 = b2_cur; if constexpr (LMSG >= 2) b2_cur += cp_8;
    const int off_p9 = b1_cur; b1_cur += cp_9;
    const int off_p10 = b0_cur; b0_cur += cp_10;
    const int off_p11 = b2_cur; if constexpr (LMSG >= 2) b2_cur += cp_11;
    const int off_q0 = b0_cur; b0_cur += cq_0;
    const int off_q1 = b0_cur; b0_cur += cq_1;
    const int off_q2 = b0_cur; b0_cur += cq_2;
    const int off_q3 = b0_cur; b0_cur += cq_3;
    const int off_q4 = b0_cur; b0_cur += cq_4;
    const int off_q5 = b0_cur; b0_cur += cq_5;
    const int off_q6 = b0_cur; b0_cur += cq_6;
    const int off_q7 = b0_cur; b0_cur += cq_7;
    const int off_q8 = b1_cur; b1_cur += cq_8;
    const int off_q9 = b1_cur; b1_cur += cq_9;
    const int off_q10 = b1_cur; b1_cur += cq_10;
    const int off_q11 = b1_cur; b1_cur += cq_11;
    const int off_q12 = b1_cur; b1_cur += cq_12;
    const int off_q13 = b1_cur; b1_cur += cq_13;
    const int off_q14 = b1_cur; b1_cur += cq_14;
    const int off_q15 = b1_cur; b1_cur += cq_15;
    const int off_q16 = b1_cur; b1_cur += cq_16;
    const int off_q17 = b1_cur; b1_cur += cq_17;
    const int off_q18 = b2_cur; if constexpr (LMSG >= 2) b2_cur += cq_18;
    const int off_q19 = b2_cur; if constexpr (LMSG >= 2) b2_cur += cq_19;
    const int off_q20 = b2_cur; if constexpr (LMSG >= 2) b2_cur += cq_20;
    const int off_q21 = b2_cur; if constexpr (LMSG >= 2) b2_cur += cq_21;
    const int off_q22 = b2_cur; if constexpr (LMSG >= 2) b2_cur += cq_22;
    const int off_q23 = b2_cur; if constexpr (LMSG >= 2) b2_cur += cq_23;
    const int off_q24 = b2_cur; if constexpr (LMSG >= 2) b2_cur += cq_24;
    const int off_q25 = b2_cur; if constexpr (LMSG >= 2) b2_cur += cq_25;
    const int off_q26 = b2_cur; if constexpr (LMSG >= 2) b2_cur += cq_26;
    const int off_q27 = b2_cur; if constexpr (LMSG >= 2) b2_cur += cq_27;
    const int off_q28 = b2_cur; if constexpr (LMSG >= 2) b2_cur += cq_28;
    const int off_q29 = b2_cur; if constexpr (LMSG >= 2) b2_cur += cq_29;
    if (c < cp_0) {
        float v0;
        v0 = (a0_0 * a0_0);
        emit0(off_p0, v0);
        if (c < cq_0) {
            float u0;
            u0 = (v0 * a0_0);
            emit0(off_q0, u0);
        }
        if (c < cq_8) {
            float u0, u1, u2;
            u0 = (v0 * a1_0);
            u1 = (v0 * a1_1);
            u2 = (v0 * a1_2);
            emit1(off_q8, u0, u1, u2);
        }
        if constexpr (LMSG >= 2) if (c < cq_18) {
            float u0, u1, u2, u3, u4;
            u0 = (v0 * a2_0);
            u1 = (v0 * a2_1);
            u2 = (v0 * a2_2);
            u3 = (v0 * a2_3);
            u4 = (v0 * a2_4);
            emit2(off_q18, u0, u1, u2, u3, u4);
        }
    }
    if (c < cp_1) {
        float v0, v1, v2;
        v0 = (a0_0 * a1_0);
        v1 = (a0_0 * a1_1);
        v2 = (a0_0 * a1_2);
        emit1(off_p1, v0, v1, v2);
        if (c < cq_1) {
            float u0;
            u0 = fmaf(0.577350269f, v2 * a1_2, fmaf(0.577350269f, v1 * a1_1, 0.577350269f * (v0 * a1_0)));
            emit0(off_q1, u0);
        }
        if (c < cq_9) {
            float u0, u1, u2;
            u0 = fmaf(0.547722558f, v2 * a2_0, fmaf(0.547722558f, v1 * a2_1, fmaf(-0.547722558f, v0 * a2_4, -0.316227766f * (v0 * a2_2))));
            u1 = fmaf(0.547722558f, v2 * a2_3, fmaf(0.632455532f, v1 * a2_2, 0.547722558f * (v0 * a2_1)));
            u2 = fmaf(0.547722558f, v2 * a2_4, fmaf(-0.316227766f, v2 * a2_2, fmaf(0.547722558f, v1 * a2_3, 0.547722558f * (v0 * a2_0))));
            emit1(off_q9, u0, u1, u2);
        }
        if constexpr (LMSG >= 2) if (c < cq_19) {
            float u0, u1, u2, u3, u4;
            u0 = fmaf(0.707106781f, v2 * a1_0, 0.707106781f * (v0 * a1_2));
            u1 = fmaf(0.707106781f, v1 * a1_0, 0.707106781f * (v0 * a1_1));
            u2 = fmaf(-0.40824829f, v2 * a1_2, fmaf(0.816496581f, v1 * a1_1, -0.40824829f * (v0 * a1_0)));
            u3 = fmaf(0.707106781f, v2 * a1_1, 0.707106781f * (v1 * a1_2));
            u4 = fmaf(0.707106781f, v2 * a1_2, -0.707106781f * (v0 * a1_0));
            emit2(off_q19, u0, u1, u2, u3, u4);
        }
    }
    if (c < cp_2) {
        float v0, v1, v2, v3, v4;
        v0 = (a0_0 * a2_0);
        v1 = (a0_0 * a2_1);
        v2 = (a0_0 * a2_2);
        v3 = (a0_0 * a2_3);
        v4 = (a0_0 * a2_4);
        if constexpr (LMSG >= 2) emit2(off_p2, v0, v1, v2, v3, v4);
        if (c < cq_2) {
            float u0;
            u0 = fmaf(0.447213595f, v4 * a2_4, fmaf(0.447213595f, v3 * a2_3, fmaf(0.447213595f, v2 * a2_2, fmaf(0.447213595f, v1 * a2_1, 0.447213595f * (v0 * a2_0)))));
            emit0(off_q2, u0);
        }
        if constexpr (LMSG >= 2) if (c < cq_20) {
            float u0, u1, u2, u3, u4;
            u0 = fmaf(0.46291005f, v3 * a2_1, fmaf(-0.534522484f, v2 * a2_0, fmaf(0.46291005f, v1 * a2_3, -0.534522484f * (v0 * a2_2))));
            u1 = fmaf(-0.46291005f, v4 * a2_1, fmaf(0.46291005f, v3 * a2_0, fmaf(0.267261242f, v2 * a2_1, fmaf(-0.46291005f, v1 * a2_4, fmaf(0.267261242f, v1 * a2_2, 0.46291005f * (v0 * a2_3))))));
            u2 = fmaf(-0.534522484f, v4 * a2_4, fmaf(0.267261242f, v3 * a2_3, fmaf(0.534522484f, v2 * a2_2, fmaf(0.267261242f, v1 * a2_1, -0.534522484f * (v0 * a2_0)))));
            u3 = fmaf(0.46291005f, v4 * a2_3, fmaf(0.46291005f, v3 * a2_4, fmaf(0.267261242f, v3 * a2_2, fmaf(0.267261242f, v2 * a2_3, fmaf(0.46291005f, v1 * a2_0, 0.46291005f * (v0 * a2_1))))));
            u4 = fmaf(-0.534522484f, v4 * a2_2, fmaf(0.46291005f, v3 * a2_3, fmaf(-0.534522484f, v2 * a2_4, -0.46291005f * (v1 * a2_1))));
            emit2(off_q20, u0, u1, u2, u3, u4);
        }
    }
    if (c < cp_3) {
        float v0;
        v0 = fmaf(0.577350269f, a1_2 * a1_2, fmaf(0.577350269f, a1_1 * a1_1, 0.577350269f * (a1_0 * a1_0)));
        emit0(off_p3, v0);
        if (c < cq_10) {
            float u0, u1, u2;
            u0 = (v0 * a1_0);
            u1 = (v0 * a1_1);
            u2 = (v0 * a1_2);
            emit1(off_q10, u0, u1, u2);
        }
        if constexpr (LMSG >= 2) if (c < cq_21) {
            float u0, u1, u2, u3, u4;
            u0 = (v0 * a2_0);
            u1 = (v0 * a2_1);
            u2 = (v0 * a2_2);
            u3 = (v0 * a2_3);
            u4 = (v0 * a2_4);
            emit2(off_q21, u0, u1, u2, u3, u4);
        }
    }
    if (c < cp_4) {
        float v0, v1, v2, v3, v4;
        v0 = fmaf(0.707106781f, a1_2 * a1_0, 0.707106781f * (a1_0 * a1_2));
        v1 = fmaf(0.707106781f, a1_1 * a1_0, 0.707106781f * (a1_0 * a1_1));
        v2 = fmaf(-0.40824829f, a1_2 * a1_2, fmaf(0.816496581f, a1_1 * a1_1, -0.40824829f * (a1_0 * a1_0)));
        v3 = fmaf(0.707106781f, a1_2 * a1_1, 0.707106781f * (a1_1 * a1_2));
        v4 = fmaf(0.707106781f, a1_2 * a1_2, -0.707106781f * (a1_0 * a1_0));
        if constexpr (LMSG >= 2) emit2(off_p4, v0, v1, v2, v3, v4);
        if (c < cq_3) {
            float u0;
            u0 = fmaf(0.447213595f, v4 * a2_4, fmaf(0.447213595f, v3 * a2_3, fmaf(0.447213595f, v2 * a2_2, fmaf(0.447213595f, v1 * a2_1, 0.447213595f * (v0 * a2_0)))));
            emit0(off_q3, u0);
        }
        if constexpr (LMSG >= 2) if (c < cq_22) {
            float u0, u1, u2, u3, u4;
            u0 = fmaf(0.46291005f, v3 * a2_1, fmaf(-0.534522484f, v2 * a2_0, fmaf(0.46291005f, v1 * a2_3, -0.534522484f * (v0 * a2_2))));
            u1 = fmaf(-0.46291005f, v4 * a2_1, fmaf(0.46291005f, v3 * a2_0, fmaf(0.267261242f, v2 * a2_1, fmaf(-0.46291005f, v1 * a2_4, fmaf(0.267261242f, v1 * a2_2, 0.46291005f * (v0 * a2_3))))));
            u2 = fmaf(-0.534522484f, v4 * a2_4, fmaf(0.267261242f, v3 * a2_3, fmaf(0.534522484f, v2 * a2_2, fmaf(0.267261242f, v1 * a2_1, -0.534522484f * (v0 * a2_0)))));
            u3 = fmaf(0.46291005f, v4 * a2_3, fmaf(0.46291005f, v3 * a2_4, fmaf(0.267261242f, v3 * a2_2, fmaf(0.267261242f, v2 * a2_3, fmaf(0.46291005f, v1 * a2_0, 0.46291005f * (v0 * a2_1))))));
            u4 = fmaf(-0.534522484f, v4 * a2_2, fmaf(0.46291005f, v3 * a2_3, fmaf(-0.534522484f, v2 * a2_4, -0.46291005f * (v1 * a2_1))));
            emit2(off_q22, u0, u1, u2, u3, u4);
        }
    }
    if (c < cp_5) {
        float v0, v1, v2;
        v0 = fmaf(0.547722558f, a1_2 * a2_0, fmaf(0.547722558f, a1_1 * a2_1, fmaf(-0.547722558f, a1_0 * a2_4, -0.316227766f * (a1_0 * a2_2))));
        v1 = fmaf(0.547722558f, a1_2 * a2_3, fmaf(0.632455532f, a1_1 * a2_2, 0.547722558f * (a1_0 * a2_1)));
        v2 = fmaf(0.547722558f, a1_2 * a2_4, fmaf(-0.316227766f, a1_2 * a2_2, fmaf(0.547722558f, a1_1 * a2_3, 0.547722558f * (a1_0 * a2_0))));
        emit1(off_p5, v0, v1, v2);
        if (c < cq_11) {
            float u0, u1, u2;
            u0 = fmaf(0.547722558f, v2 * a2_0, fmaf(0.547722558f, v1 * a2_1, fmaf(-0.547722558f, v0 * a2_4, -0.316227766f * (v0 * a2_2))));
            u1 = fmaf(0.547722558f, v2 * a2_3, fmaf(0.632455532f, v1 * a2_2, 0.547722558f * (v0 * a2_1)));
            u2 = fmaf(0.547722558f, v2 * a2_4, fmaf(-0.316227766f, v2 * a2_2, fmaf(0.547722558f, v1 * a2_3, 0.547722558f * (v0 * a2_0))));
            emit1(off_q11, u0, u1, u2);
        }
    }
    if (c < cp_6) {
        float v0, v1, v2, v3, v4;
        v0 = fmaf(-0.15430335f, a1_2 * a3_2, fmaf(0.597614305f, a1_2 * a3_0, fmaf(0.487950036f, a1_1 * a3_1, fmaf(-0.597614305f, a1_0 * a3_6, -0.15430335f * (a1_0 * a3_4)))));
        v1 = fmaf(0.487950036f, a1_2 * a3_1, fmaf(0.6172134f, a1_1 * a3_2, fmaf(-0.487950036f, a1_0 * a3_5, -0.377964473f * (a1_0 * a3_3))));
        v2 = fmaf(0.534522484f, a1_2 * a3_4, fmaf(0.654653671f, a1_1 * a3_3, 0.534522484f * (a1_0 * a3_2)));
        v3 = fmaf(0.487950036f, a1_2 * a3_5, fmaf(-0.377964473f, a1_2 * a3_3, fmaf(0.6172134f, a1_1 * a3_4, 0.487950036f * (a1_0 * a3_1))));
        v4 = fmaf(0.597614305f, a1_2 * a3_6, fmaf(-0.15430335f, a1_2 * a3_4, fmaf(0.487950036f, a1_1 * a3_5, fmaf(0.15430335f, a1_0 * a3_2, 0.597614305f * (a1_0 * a3_0)))));
        if constexpr (LMSG >= 2) emit2(off_p6, v0, v1, v2, v3, v4);
        if (c < cq_4) {
            float u0;
            u0 = fmaf(0.447213595f, v4 * a2_4, fmaf(0.447213595f, v3 * a2_3, fmaf(0.447213595f, v2 * a2_2, fmaf(0.447213595f, v1 * a2_1, 0.447213595f * (v0 * a2_0)))));
            emit0(off_q4, u0);
        }
        if (c < cq_12) {
            float u0, u1, u2;
            u0 = fmaf(-0.547722558f, v4 * a1_0, fmaf(-0.316227766f, v2 * a1_0, fmaf(0.547722558f, v1 * a1_1, 0.547722558f * (v0 * a1_2))));
            u1 = fmaf(0.547722558f, v3 * a1_2, fmaf(0.632455532f, v2 * a1_1, 0.547722558f * (v1 * a1_0)));
            u2 = fmaf(0.547722558f, v4 * a1_2, fmaf(0.547722558f, v3 * a1_1, fmaf(-0.316227766f, v2 * a1_2, 0.547722558f * (v0 * a1_0))));
            emit1(off_q12, u0, u1, u2);
        }
        if constexpr (LMSG >= 2) if (c < cq_23) {
            float u0, u1, u2, u3, u4;
            u0 = (v0 * a0_0);
            u1 = (v1 * a0_0);
            u2 = (v2 * a0_0);
            u3 = (v3 * a0_0);
            u4 = (v4 * a0_0);
            emit2(off_q23, u0, u1, u2, u3, u4);
        }
        if constexpr (LMSG >= 2) if (c < cq_24) {
            float u0, u1, u2, u3, u4;
            u0 = fmaf(0.46291005f, v3 * a2_1, fmaf(-0.534522484f, v2 * a2_0, fmaf(0.46291005f, v1 * a2_3, -0.534522484f * (v0 * a2_2))));
            u1 = fmaf(-0.46291005f, v4 * a2_1, fmaf(0.46291005f, v3 * a2_0, fmaf(0.267261242f, v2 * a2_1, fmaf(-0.46291005f, v1 * a2_4, fmaf(0.267261242f, v1 * a2_2, 0.46291005f * (v0 * a2_3))))));
            u2 = fmaf(-0.534522484f, v4 * a2_4, fmaf(0.267261242f, v3 * a2_3, fmaf(0.534522484f, v2 * a2_2, fmaf(0.267261242f, v1 * a2_1, -0.534522484f * (v0 * a2_0)))));
            u3 = fmaf(0.46291005f, v4 * a2_3, fmaf(0.46291005f, v3 * a2_4, fmaf(0.267261242f, v3 * a2_2, fmaf(0.267261242f, v2 * a2_3, fmaf(0.46291005f, v1 * a2_0, 0.46291005f * (v0 * a2_1))))));
            u4 = fmaf(-0.534522484f, v4 * a2_2, fmaf(0.46291005f, v3 * a2_3, fmaf(-0.534522484f, v2 * a2_4, -0.46291005f * (v1 * a2_1))));
            emit2(off_q24, u0, u1, u2, u3, u4);
        }
    }
    if (c < cp_7) {
        float v0;
        v0 = fmaf(0.447213595f, a2_4 * a2_4, fmaf(0.447213595f, a2_3 * a2_3, fmaf(0.447213595f, a2_2 * a2_2, fmaf(0.447213595f, a2_1 * a2_1, 0.447213595f * (a2_0 * a2_0)))));
        emit0(off_p7, v0);
        if (c < cq_13) {
            float u0, u1, u2;
            u0 = (v0 * a1_0);
            u1 = (v0 * a1_1);
            u2 = (v0 * a1_2);
            emit1(off_q13, u0, u1, u2);
        }
        if constexpr (LMSG >= 2) if (c < cq_25) {
            float u0, u1, u2, u3, u4;
            u0 = (v0 * a2_0);
            u1 = (v0 * a2_1);
            u2 = (v0 * a2_2);
            u3 = (v0 * a2_3);
            u4 = (v0 * a2_4);
            emit2(off_q25, u0, u1, u2, u3, u4);
        }
    }
    if (c < cp_8) {
        float v0, v1, v2, v3, v4;
        v0 = fmaf(0.46291005f, a2_3 * a2_1, fmaf(-0.534522484f, a2_2 * a2_0, fmaf(0.46291005f, a2_1 * a2_3, -0.534522484f * (a2_0 * a2_2))));
        v1 = fmaf(-0.46291005f, a2_4 * a2_1, fmaf(0.46291005f, a2_3 * a2_0, fmaf(0.267261242f, a2_2 * a2_1, fmaf(-0.46291005f, a2_1 * a2_4, fmaf(0.267261242f, a2_1 * a2_2, 0.46291005f * (a2_0 * a2_3))))));
        v2 = fmaf(-0.534522484f, a2_4 * a2_4, fmaf(0.267261242f, a2_3 * a2_3, fmaf(0.534522484f, a2_2 * a2_2, fmaf(0.267261242f, a2_1 * a2_1, -0.534522484f * (a2_0 * a2_0)))));
        v3 = fmaf(0.46291005f, a2_4 * a2_3, fmaf(0.46291005f, a2_3 * a2_4, fmaf(0.267261242f, a2_3 * a2_2, fmaf(0.267261242f, a2_2 * a2_3, fmaf(0.46291005f, a2_1 * a2_0, 0.46291005f * (a2_0 * a2_1))))));
        v4 = fmaf(-0.534522484f, a2_4 * a2_2, fmaf(0.46291005f, a2_3 * a2_3, fmaf(-0.534522484f, a2_2 * a2_4, -0.46291005f * (a2_1 * a2_1))));
        if constexpr (LMSG >= 2) emit2(off_p8, v0, v1, v2, v3, v4);
        if (c < cq_5) {
            float u0;
            u0 = fmaf(0.447213595f, v4 * a2_4, fmaf(0.447213595f, v3 * a2_3, fmaf(0.447213595f, v2 * a2_2, fmaf(0.447213595f, v1 * a2_1, 0.447213595f * (v0 * a2_0)))));
            emit0(off_q5, u0);
        }
    }
    if (c < cp_9) {
        float v0, v1, v2;
        v0 = fmaf(0.119522861f, a2_4 * a3_2, fmaf(0.46291005f, a2_4 * a3_0, fmaf(0.377964473f, a2_3 * a3_1, fmaf(0.414039336f, a2_2 * a3_2, fmaf(-0.377964473f, a2_1 * a3_5, fmaf(-0.292770022f, a2_1 * a3_3, fmaf(-0.46291005f, a2_0 * a3_6, -0.119522861f * (a2_0 * a3_4))))))));
        v1 = fmaf(0.377964473f, a2_4 * a3_5, fmaf(0.478091444f, a2_3 * a3_4, fmaf(0.507092553f, a2_2 * a3_3, fmaf(0.478091444f, a2_1 * a3_2, 0.377964473f * (a2_0 * a3_1)))));
        v2 = fmaf(0.46291005f, a2_4 * a3_6, fmaf(-0.119522861f, a2_4 * a3_4, fmaf(0.377964473f, a2_3 * a3_5, fmaf(-0.292770022f, a2_3 * a3_3, fmaf(0.414039336f, a2_2 * a3_4, fmaf(0.377964473f, a2_1 * a3_1, fmaf(-0.119522861f, a2_0 * a3_2, 0.46291005f * (a2_0 * a3_0))))))));
        emit1(off_p9, v0, v1, v2);
        if (c < cq_14) {
            float u0, u1, u2;
            u0 = (v0 * a0_0);
            u1 = (v1 * a0_0);
            u2 = (v2 * a0_0);
            emit1(off_q14, u0, u1, u2);
        }
        if (c < cq_15) {
            float u0, u1, u2;
            u0 = fmaf(0.547722558f, v2 * a2_0, fmaf(0.547722558f, v1 * a2_1, fmaf(-0.547722558f, v0 * a2_4, -0.316227766f * (v0 * a2_2))));
            u1 = fmaf(0.547722558f, v2 * a2_3, fmaf(0.632455532f, v1 * a2_2, 0.547722558f * (v0 * a2_1)));
            u2 = fmaf(0.547722558f, v2 * a2_4, fmaf(-0.316227766f, v2 * a2_2, fmaf(0.547722558f, v1 * a2_3, 0.547722558f * (v0 * a2_0))));
            emit1(off_q15, u0, u1, u2);
        }
        if constexpr (LMSG >= 2) if (c < cq_26) {
            float u0, u1, u2, u3, u4;
            u0 = fmaf(0.707106781f, v2 * a1_0, 0.707106781f * (v0 * a1_2));
            u1 = fmaf(0.707106781f, v1 * a1_0, 0.707106781f * (v0 * a1_1));
            u2 = fmaf(-0.40824829f, v2 * a1_2, fmaf(0.816496581f, v1 * a1_1, -0.40824829f * (v0 * a1_0)));
            u3 = fmaf(0.707106781f, v2 * a1_1, 0.707106781f * (v1 * a1_2));
            u4 = fmaf(0.707106781f, v2 * a1_2, -0.707106781f * (v0 * a1_0));
            emit2(off_q26, u0, u1, u2, u3, u4);
        }
    }
    if (c < cp_10) {
        float v0;
        v0 = fmaf(0.377964473f, a3_6 * a3_6, fmaf(0.377964473f, a3_5 * a3_5, fmaf(0.377964473f, a3_4 * a3_4, fmaf(0.377964473f, a3_3 * a3_3, fmaf(0.377964473f, a3_2 * a3_2, fmaf(0.377964473f, a3_1 * a3_1, 0.377964473f * (a3_0 * a3_0)))))));
        emit0(off_p10, v0);
        if (c < cq_6) {
            float u0;
            u0 = (v0 * a0_0);
            emit0(off_q6, u0);
        }
        if (c < cq_16) {
            float u0, u1, u2;
            u0 = (v0 * a1_0);
            u1 = (v0 * a1_1);
            u2 = (v0 * a1_2);
            emit1(off_q16, u0, u1, u2);
        }
        if constexpr (LMSG >= 2) if (c < cq_27) {
            float u0, u1, u2, u3, u4;
            u0 = (v0 * a2_0);
            u1 = (v0 * a2_1);
            u2 = (v0 * a2_2);
            u3 = (v0 * a2_3);
            u4 = (v0 * a2_4);
            emit2(off_q27, u0, u1, u2, u3, u4);
        }
    }
    if (c < cp_11) {
        float v0, v1, v2, v3, v4;
        v0 = fmaf(0.243975018f, a3_6 * a3_2, fmaf(0.377964473f, a3_4 * a3_2, fmaf(-0.243975018f, a3_4 * a3_0, fmaf(-0.487950036f, a3_3 * a3_1, fmaf(0.243975018f, a3_2 * a3_6, fmaf(0.377964473f, a3_2 * a3_4, fmaf(-0.487950036f, a3_1 * a3_3, -0.243975018f * (a3_0 * a3_4))))))));
        v1 = fmaf(-0.385758375f, a3_6 * a3_1, fmaf(-0.298807152f, a3_5 * a3_2, fmaf(0.385758375f, a3_5 * a3_0, fmaf(0.298807152f, a3_4 * a3_1, fmaf(0.15430335f, a3_3 * a3_2, fmaf(-0.298807152f, a3_2 * a3_5, fmaf(0.15430335f, a3_2 * a3_3, fmaf(-0.385758375f, a3_1 * a3_6, fmaf(0.298807152f, a3_1 * a3_4, 0.385758375f * (a3_0 * a3_5))))))))));
        v2 = fmaf(-0.545544726f, a3_6 * a3_6, fmaf(0.327326835f, a3_4 * a3_4, fmaf(0.43643578f, a3_3 * a3_3, fmaf(0.327326835f, a3_2 * a3_2, -0.545544726f * (a3_0 * a3_0)))));
        v3 = fmaf(0.385758375f, a3_6 * a3_5, fmaf(0.385758375f, a3_5 * a3_6, fmaf(0.298807152f, a3_5 * a3_4, fmaf(0.298807152f, a3_4 * a3_5, fmaf(0.15430335f, a3_4 * a3_3, fmaf(0.15430335f, a3_3 * a3_4, fmaf(0.298807152f, a3_2 * a3_1, fmaf(0.298807152f, a3_1 * a3_2, fmaf(0.385758375f, a3_1 * a3_0, 0.385758375f * (a3_0 * a3_1))))))))));
        v4 = fmaf(-0.243975018f, a3_6 * a3_4, fmaf(-0.487950036f, a3_5 * a3_3, fmaf(-0.243975018f, a3_4 * a3_6, fmaf(0.377964473f, a3_4 * a3_4, fmaf(-0.487950036f, a3_3 * a3_5, fmaf(-0.377964473f, a3_2 * a3_2, fmaf(-0.243975018f, a3_2 * a3_0, -0.243975018f * (a3_0 * a3_2))))))));
        if constexpr (LMSG >= 2) emit2(off_p11, v0, v1, v2, v3, v4);
        if (c < cq_7) {
            float u0;
            u0 = fmaf(0.447213595f, v4 * a2_4, fmaf(0.447213595f, v3 * a2_3, fmaf(0.447213595f, v2 * a2_2, fmaf(0.447213595f, v1 * a2_1, 0.447213595f * (v0 * a2_0)))));
            emit0(off_q7, u0);
        }
        if (c < cq_17) {
            float u0, u1, u2;
            u0 = fmaf(-0.547722558f, v4 * a1_0, fmaf(-0.316227766f, v2 * a1_0, fmaf(0.547722558f, v1 * a1_1, 0.547722558f * (v0 * a1_2))));
            u1 = fmaf(0.547722558f, v3 * a1_2, fmaf(0.632455532f, v2 * a1_1, 0.547722558f * (v1 * a1_0)));
            u2 = fmaf(0.547722558f, v4 * a1_2, fmaf(0.547722558f, v3 * a1_1, fmaf(-0.316227766f, v2 * a1_2, 0.547722558f * (v0 * a1_0))));
            emit1(off_q17, u0, u1, u2);
        }
        if constexpr (LMSG >= 2) if (c < cq_28) {
            float u0, u1, u2, u3, u4;
            u0 = (v0 * a0_0);
            u1 = (v1 * a0_0);
            u2 = (v2 * a0_0);
            u3 = (v3 * a0_0);
            u4 = (v4 * a0_0);
            emit2(off_q28, u0, u1, u2, u3, u4);
        }
        if constexpr (LMSG >= 2) if (c < cq_29) {
            float u0, u1, u2, u3, u4;
            u0 = fmaf(0.46291005f, v3 * a2_1, fmaf(-0.534522484f, v2 * a2_0, fmaf(0.46291005f, v1 * a2_3, -0.534522484f * (v0 * a2_2))));
            u1 = fmaf(-0.46291005f, v4 * a2_1, fmaf(0.46291005f, v3 * a2_0, fmaf(0.267261242f, v2 * a2_1, fmaf(-0.46291005f, v1 * a2_4, fmaf(0.267261242f, v1 * a2_2, 0.46291005f * (v0 * a2_3))))));
            u2 = fmaf(-0.534522484f, v4 * a2_4, fmaf(0.267261242f, v3 * a2_3, fmaf(0.534522484f, v2 * a2_2, fmaf(0.267261242f, v1 * a2_1, -0.534522484f * (v0 * a2_0)))));
            u3 = fmaf(0.46291005f, v4 * a2_3, fmaf(0.46291005f, v3 * a2_4, fmaf(0.267261242f, v3 * a2_2, fmaf(0.267261242f, v2 * a2_3, fmaf(0.46291005f, v1 * a2_0, 0.46291005f * (v0 * a2_1))))));
            u4 = fmaf(-0.534522484f, v4 * a2_2, fmaf(0.46291005f, v3 * a2_3, fmaf(-0.534522484f, v2 * a2_4, -0.46291005f * (v1 * a2_1))));
            emit2(off_q29, u0, u1, u2, u3, u4);
        }
    }
    auto red_q = [&](const float* a) -> float {
        if constexpr (NL16) return half_warp_reduce4_to_q(a, lx, rmask);
        else if constexpr (QMAX == 4) return warp_reduce4_to_q(a, lx);
        else return warp_reduce8_to_q(a, lx);
    };
    const float o0 = HAS_W0 ? red_q(acc0) : 0.0f;
    const float o1_0 = red_q(acc1_0), o1_1 = red_q(acc1_1), o1_2 = red_q(acc1_2);
    float o2_0 = 0.0f, o2_1 = 0.0f, o2_2 = 0.0f, o2_3 = 0.0f, o2_4 = 0.0f;
    if constexpr (LMSG >= 2) {
        o2_0 = red_q(acc2_0); o2_1 = red_q(acc2_1); o2_2 = red_q(acc2_2); o2_3 = red_q(acc2_3); o2_4 = red_q(acc2_4);
    }
    if (lx < n_msg) {
        if (LMSG == 1 && I_pack4) {
            I_pack4[(int64_t)i * n_msg + lx] = make_float4(o0, o1_0, o1_1, o1_2);
        } else {
            if constexpr (HAS_W0) I_out.p[0][(int64_t)i * n_msg + lx] = o0;
            float* d1 = I_out.p[1] + (int64_t)i * 3 * n_msg + lx;
            d1[0] = o1_0; d1[n_msg] = o1_1; d1[2 * n_msg] = o1_2;
            if constexpr (LMSG >= 2) {
                float* d2 = I_out.p[2] + (int64_t)i * 5 * n_msg + lx;
                d2[0] = o2_0; d2[n_msg] = o2_1; d2[2 * n_msg] = o2_2; d2[3 * n_msg] = o2_3; d2[4 * n_msg] = o2_4;
            }
        }
    }
    if constexpr (NORM) {
        if constexpr (!NL16) am = fmaxf(am, loup_shfl_xor_mask(rmask, am, 16));
        am = fmaxf(am, loup_shfl_xor_mask(rmask, am, 8));
        am = fmaxf(am, loup_shfl_xor_mask(rmask, am, 4));
        am = fmaxf(am, loup_shfl_xor_mask(rmask, am, 2));
        am = fmaxf(am, loup_shfl_xor_mask(rmask, am, 1));
        if (lx == 0) {
            if (eA_x_out) {
                int e = -100;
                if (am > 0.0f && isfinite(am)) {
                    e = (int)((__float_as_uint(am) >> 23) & 0xffu) - 127;
                    if (e < -100) e = -100;
                    if (e > 100) e = 100;
                }
                eA_x_out[i] = (int8_t)e;
            } else if (am_l1_out) {
                am_l1_out[i] = am;
            }
        }
    }
#if LOUP_ZF_BODY
    if (zf.flag != nullptr && s_zf != 0) zbl_node_fwd_row<NL16 ? 16 : 32>(zf, i, lx, rmask);  // p45
#endif
