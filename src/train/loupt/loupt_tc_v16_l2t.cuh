#pragma once
// Layer 2 forward of the V16 engine with the radial filters on tensor cores (2 Dec 2026, FACTO's linear-filter idea,
// arXiv 2611.03276): kt_v16_k2h's PL + P3 path, Cv 4, except that the per-edge filters
//   gs_c[k] = sum_n W2[n][4k + c] phi_n,  gd / gt / gl / gg[k] = sum_n Wv*[n][k] phi_n
// (8 filters x 4 channels = 32 columns, NB rows) come from one m16n8k16 product a pass instead of 8 NB FMAs a lane and
// edge. A pass gathers 8 edge slots of each of the warp's two atoms: MMA rows 0..7 are atom 2p's slots, rows 8..15 atom
// 2p + 1's. Columns are ordered so that lane (g8, t4) receives the 8 filters of channel k = t4: n tile nt, column j ->
// channel j >> 1, filter 2 nt + (j & 1). Each lane then does kt_v16_k2h's products for channel t4 on two edges (slot g8
// of each atom). The same function as kt_v16_k2h: check it with the bench's forces against the trainer.
#include "loupt_tc_v16_l2h.cuh"

namespace loupt {
namespace tc {

template <int PD, int NB = 4, int MINB = 1>
__global__ void __launch_bounds__(128, MINB) kt_v16_k2t(
    int ntile, const int* __restrict__ tatom, const int* __restrict__ tz, TcW2v16 w2,
    const int* __restrict__ row, const float4* __restrict__ vec4, const float* __restrict__ sw,
    float* __restrict__ Eml, TcB2v16Bufs b, V16Il xl) {
    constexpr unsigned FULL = 0xffffffffu;
    constexpr int CV = 4;
    constexpr int RSTR = b2v_recv_stride<CV>();
    constexpr int SSTR = b2v_send_stride<CV>();
    constexpr int D2F = kCm + 6 * CV;             // 40
    constexpr int D2P = (D2F + 15) / 16 * 16;     // 48
    constexpr int K2S = D2P / 16;                 // 3
    constexpr int W3T_N = 2 + K2S;                // 5
    constexpr int W3_NT = W3T_N * 2;              // 10
    static_assert(NB >= 1 && NB <= 8, "kt_v16_k2t: NB 1..8 (one k half of the m16n8k16 product)");
    (void)RSTR;

    __shared__ float sW2[NB * kCm];
    __shared__ float sWvd[NB * CV], sWvt[NB * CV], sWvl[NB * CV], sWvg[NB * CV];
    __shared__ float sM[4][16][D2P];
    __shared__ float sD1[4][16][3][CV];
    __shared__ float sD2[4][16][3][CV];
    __shared__ int sJ[4][2][32];
    __shared__ float sUx[4][2][32], sUy[4][2][32], sUz[4][2][32];
    __shared__ float sPhi[4][2][NB][32];

    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    if (tid < NB * kCm) sW2[tid] = w2.W2[tid];
    if (tid < NB * CV) {
        sWvd[tid] = w2.Wvd[tid]; sWvt[tid] = w2.Wvt[tid];
        sWvl[tid] = w2.Wvl[tid]; sWvg[tid] = w2.Wvg[tid];
    }
    __syncthreads();

    const int tile = blockIdx.x * 4 + wid;
    if (tile >= ntile) return;
    const int zt = tz[tile];
    const int* ta = tatom + tile * 16;
    const int g8 = lane >> 2, t4 = lane & 3;
    const float irc = 1.0f / w2.rc2, warp = w2.l1.warp;
    const float ron = w2.ron2, iwid = ron > 0.0f ? 1.0f / (w2.rc2 - ron) : 0.0f;

    int my0 = 0, my1 = 0, myi = -1;
    if (lane < 16) {
        myi = ta[lane];
        if (myi >= 0) { my0 = __ldg(row + myi); my1 = __ldg(row + myi + 1); }
    }
    auto ev = [&](int ia, int e) { return xl.il ? v16_edge<true>(vec4, xl, e, __ldg(xl.pos + ia)) : __ldg(vec4 + e); };

    // filter weights as B fragments: lane (g8, t4) holds column j = g8 (channel g8 >> 1, filter 2 nt + (g8 & 1)) at rows
    // n = 2 t4, 2 t4 + 1 (rows 8..15 are zero: NB <= 8)
    uint4 bw[4];
    {
        const int kc = g8 >> 1, fo = g8 & 1;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int f = 2 * nt + fo;
            float v[2];
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int n = 2 * t4 + q;
                float x = 0.0f;
                if (n < NB) {
                    if (f < 4) x = sW2[n * kCm + 4 * kc + f];
                    else if (f == 4) x = sWvd[n * CV + kc];
                    else if (f == 5) x = sWvt[n * CV + kc];
                    else if (f == 6) x = sWvl[n * CV + kc];
                    else x = sWvg[n * CV + kc];
                }
                v[q] = x;
            }
            uint32_t h, l;
            split<3>(v[0], v[1], h, l);
            bw[nt] = make_uint4(h, 0u, l, 0u);
        }
    }

    // P3: lane l holds dVr[atom l >> 1][m][2 (l & 1) .. + 1] for the whole tile
    float2 pv0 = make_float2(0.0f, 0.0f), pv1 = pv0, pv2 = pv0;
    {
        const int iap = __shfl_sync(FULL, myi, lane >> 1), kp = 2 * (lane & 1);
        if (iap >= 0) {
            pv0 = __ldg(reinterpret_cast<const float2*>(b.dVr + ((size_t)iap * 3 + 0) * 4 + kp));
            pv1 = __ldg(reinterpret_cast<const float2*>(b.dVr + ((size_t)iap * 3 + 1) * 4 + kp));
            pv2 = __ldg(reinterpret_cast<const float2*>(b.dVr + ((size_t)iap * 3 + 2) * 4 + kp));
        }
    }
    {
        const int h = lane >> 4, hl = lane & 15;
        float4 pf0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), pf1 = pf0;
        auto prefetch = [&](int p) {
            const int a = 2 * p + h;
            const int ia = __shfl_sync(FULL, myi, a);
            const int e0 = __shfl_sync(FULL, my0, a), e1 = __shfl_sync(FULL, my1, a);
            const int nall = ia >= 0 ? e1 - e0 : 0;
            if (hl < nall) pf0 = ev(ia, e0 + hl);
            if (hl + 16 < nall) pf1 = ev(ia, e0 + hl + 16);
        };
        auto stage = [&](int sl, const float4& v) {
            sJ[wid][h][sl] = (int)(__float_as_uint(v.w) >> 3);
            const float r2 = v.x * v.x + v.y * v.y + v.z * v.z;
            const float ir = fast_rsqrt(r2), r = r2 * ir;
            sUx[wid][h][sl] = v.x * ir;
            sUy[wid][h][sl] = v.y * ir;
            sUz[wid][h][sl] = v.z * ir;
            float phi[kMaxNB];
            radial_val_tc_ft<NB>(r, irc, ron, iwid, warp, phi);
#pragma unroll
            for (int n = 0; n < NB; ++n) sPhi[wid][h][n][sl] = phi[n];
        };
        prefetch(0);
        for (int p = 0; p < 8; ++p) {
            const int a = 2 * p + h;
            const int ia = __shfl_sync(FULL, myi, a);
            const int e0 = __shfl_sync(FULL, my0, a), e1 = __shfl_sync(FULL, my1, a);
            const int nall = ia >= 0 ? e1 - e0 : 0;
            const int nall0 = __shfl_sync(FULL, nall, 0), nall1 = __shfl_sync(FULL, nall, 16);
            const int nmax = max(nall0, nall1);
            // sums of channel t4: [0] atom 2p (slot rows g8), [1] atom 2p + 1 (rows g8 + 8)
            float ms0[2] = {0.0f, 0.0f}, ms1[2] = {0.0f, 0.0f}, ms2[2] = {0.0f, 0.0f}, ms3[2] = {0.0f, 0.0f};
            float md[2] = {0.0f, 0.0f};
            float d10[2] = {0.0f, 0.0f}, d11[2] = {0.0f, 0.0f}, d12[2] = {0.0f, 0.0f};
            float d20[2] = {0.0f, 0.0f}, d21[2] = {0.0f, 0.0f}, d22[2] = {0.0f, 0.0f};
            for (int c = 0; c < nmax; c += 32) {
                const int ne = max(0, min(32, nall - c));
                if (c == 0) {
                    if (hl < ne) stage(hl, pf0);
                    if (hl + 16 < ne) stage(hl + 16, pf1);
                } else {
                    for (int sl = hl; sl < ne; sl += 16) stage(sl, ev(ia, e0 + c + sl));
                }
                __syncwarp();
                if (c == 0 && p < 7) prefetch(p + 1);
                const int ne0 = max(0, min(32, nall0 - c)), ne1 = max(0, min(32, nall1 - c));
                const int nem = max(ne0, ne1);
                for (int cb = 0; cb < nem; cb += 8) {
                    const int sl = cb + g8;
                    const bool v0 = sl < ne0, v1 = sl < ne1;
                    // sender rows of both edges first (latency), then the filter product
                    uint2 xu[2];
                    __half hx[2], hv0[2], hv1[2], hv2[2];
#pragma unroll
                    for (int s = 0; s < 2; ++s) {
                        xu[s] = make_uint2(0u, 0u);
                        hx[s] = hv0[s] = hv1[s] = hv2[s] = __ushort_as_half((unsigned short)0);
                        if (s == 0 ? v0 : v1) {
                            const __half* sj = b.dSend + (size_t)sJ[wid][s][sl] * SSTR;
                            xu[s] = __ldg(reinterpret_cast<const uint2*>(sj + 4 * t4));
                            hx[s] = __ldg(sj + t4);
                            hv0[s] = __ldg(sj + 16 + t4);
                            hv1[s] = __ldg(sj + 20 + t4);
                            hv2[s] = __ldg(sj + 24 + t4);
                        }
                    }
                    uint32_t ah[4] = {0u, 0u, 0u, 0u}, al[4] = {0u, 0u, 0u, 0u};
                    if (2 * t4 < NB) {
                        const float p00 = v0 ? sPhi[wid][0][2 * t4][sl] : 0.0f;
                        const bool n1 = 2 * t4 + 1 < NB;
                        const float p01 = v0 && n1 ? sPhi[wid][0][2 * t4 + 1][sl] : 0.0f;
                        const float p10 = v1 ? sPhi[wid][1][2 * t4][sl] : 0.0f;
                        const float p11 = v1 && n1 ? sPhi[wid][1][2 * t4 + 1][sl] : 0.0f;
                        split<3>(p00, p01, ah[0], al[0]);
                        split<3>(p10, p11, ah[1], al[1]);
                    }
                    float fa[4][4], fx[4][4];
                    zero(fa); zero(fx);
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) mma_w<3>(fa[nt], fx[nt], ah, al, bw[nt]);
                    fin(fa, fx);
#pragma unroll
                    for (int s = 0; s < 2; ++s) {
                        if (s == 0 ? v0 : v1) {
                            const int o = 2 * s;  // accumulator elements of row g8 (s 0) or g8 + 8 (s 1)
                            const float gs0 = fa[0][o], gs1 = fa[0][o + 1], gs2 = fa[1][o], gs3 = fa[1][o + 1];
                            const float gd = fa[2][o], gt = fa[2][o + 1], gl = fa[3][o], gg = fa[3][o + 1];
                            const float u0 = sUx[wid][s][sl], u1 = sUy[wid][s][sl], u2 = sUz[wid][s][sl];
                            const float2 xm_a = __half22float2(*reinterpret_cast<const __half2*>(&xu[s].x));
                            const float2 xm_b = __half22float2(*reinterpret_cast<const __half2*>(&xu[s].y));
                            const float xjk = __half2float(hx[s]);
                            const float w0 = __half2float(hv0[s]), w1 = __half2float(hv1[s]), w2_ = __half2float(hv2[s]);
                            ms0[s] += gs0 * xm_a.x; ms1[s] += gs1 * xm_a.y;
                            ms2[s] += gs2 * xm_b.x; ms3[s] += gs3 * xm_b.y;
                            const float vu = w0 * u0 + w1 * u1 + w2_ * u2;
                            const float gl_vu = gl * vu;
                            const float gg_x = gg * xjk;
                            md[s] += gd * vu;
                            d10[s] += gt * w0 + gl_vu * u0;
                            d11[s] += gt * w1 + gl_vu * u1;
                            d12[s] += gt * w2_ + gl_vu * u2;
                            d20[s] += gg_x * u0;
                            d21[s] += gg_x * u1;
                            d22[s] += gg_x * u2;
                        }
                    }
                }
                __syncwarp();
            }
            if (nmax == 0 && p < 7) prefetch(p + 1);
            // half h keeps atom 2p + h's sums: exchange across halves, then reduce over the half's 4 slot groups
            auto red = [&](const float (&x)[2]) {
                float k = h ? x[1] : x[0];
                const float s = h ? x[0] : x[1];
                k += __shfl_xor_sync(FULL, s, 16);
                k += __shfl_xor_sync(FULL, k, 8);
                k += __shfl_xor_sync(FULL, k, 4);
                return k;
            };
            const float rms0 = red(ms0), rms1 = red(ms1), rms2 = red(ms2), rms3 = red(ms3), rmd = red(md);
            const float r10 = red(d10), r11 = red(d11), r12 = red(d12);
            const float r20 = red(d20), r21 = red(d21), r22 = red(d22);
            const int k4 = t4;
            float vr0, vr1, vr2;
            {
                const int src = 2 * a + (k4 >> 1);
                const bool hi = (k4 & 1) != 0;
                const float x0 = __shfl_sync(FULL, pv0.x, src), y0 = __shfl_sync(FULL, pv0.y, src);
                const float x1 = __shfl_sync(FULL, pv1.x, src), y1 = __shfl_sync(FULL, pv1.y, src);
                const float x2 = __shfl_sync(FULL, pv2.x, src), y2 = __shfl_sync(FULL, pv2.y, src);
                vr0 = hi ? y0 : x0; vr1 = hi ? y1 : x1; vr2 = hi ? y2 : x2;
            }
            if (hl < 4) {
                sM[wid][a][4 * k4 + 0] = rms0; sM[wid][a][4 * k4 + 1] = rms1;
                sM[wid][a][4 * k4 + 2] = rms2; sM[wid][a][4 * k4 + 3] = rms3;
                sD1[wid][a][0][k4] = r10; sD1[wid][a][1][k4] = r11; sD1[wid][a][2][k4] = r12;
                sD2[wid][a][0][k4] = r20; sD2[wid][a][1][k4] = r21; sD2[wid][a][2][k4] = r22;
                sM[wid][a][kCm + k4] = rmd;
                sM[wid][a][kCm + 4 + k4] = vr0 * r10 + vr1 * r11 + vr2 * r12;
                sM[wid][a][kCm + 8 + k4] = vr0 * r20 + vr1 * r21 + vr2 * r22;
                sM[wid][a][kCm + 12 + k4] = r10 * r10 + r11 * r11 + r12 * r12;
                sM[wid][a][kCm + 16 + k4] = r20 * r20 + r21 * r21 + r22 * r22;
                sM[wid][a][kCm + 20 + k4] = r10 * r20 + r11 * r21 + r12 * r22;
                sM[wid][a][D2F + k4] = 0.0f;
                sM[wid][a][D2F + 4 + k4] = 0.0f;
            }
        }
    }
    __syncwarp();

    // 2. Head 2 TC forward (as kt_v16_k2h)
    const int ia0 = ta[g8], ia1 = ta[g8 + 8];
    const uint32_t* hhSrc = b.dHhh + (size_t)tile * 2 * 4 * 32 + lane;
    const uint32_t* hlSrc = b.dHhl + (size_t)tile * 2 * 4 * 32 + lane;
    float z2[4][4], z2x[4][4];
    zero(z2); zero(z2x);
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
        uint32_t ah[4], al[4] = {0u, 0u, 0u, 0u};
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            ah[e] = hhSrc[(ks * 4 + e) * 32];
            if constexpr (PD >= 2) al[e] = hlSrc[(ks * 4 + e) * 32];
        }
        const size_t pb = (size_t)ks * 4 * 32 + lane;
#pragma unroll
        for (int j = 0; j < 4; ++j) mma_w<PD>(z2[j], z2x[j], ah, al, ldw<PD>(w2.W3T, pb + j * 32));
    }
#pragma unroll
    for (int ks = 0; ks < K2S; ++ks) {
        const int c0 = 16 * ks + 2 * t4;
        float m0[4] = {sM[wid][g8][c0], sM[wid][g8][c0 + 1], sM[wid][g8 + 8][c0], sM[wid][g8 + 8][c0 + 1]};
        float m1[4] = {sM[wid][g8][c0 + 8], sM[wid][g8][c0 + 9], sM[wid][g8 + 8][c0 + 8], sM[wid][g8 + 8][c0 + 9]};
        uint32_t ah[4], al[4];
        frag<PD>(m0, m1, ah, al);
        const size_t pb = (size_t)(2 + ks) * 4 * 32 + lane;
#pragma unroll
        for (int j = 0; j < 4; ++j) mma_w<PD>(z2[j], z2x[j], ah, al, ldw<PD>(w2.W3T, pb + j * 32));
    }
    fin(z2, z2x);

    const float* al2 = w2.alpha2 + zt * kH2;
    const float* u2 = w2.u2 + zt * kH2;
    const float sw0 = ia0 >= 0 ? __ldg(sw + ia0) : 0.0f;
    const float sw1 = ia1 >= 0 ? __ldg(sw + ia1) : 0.0f;
    const float sc = w2.l1.scale;
    float e0 = 0.0f, e1 = 0.0f;
    float z2b[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int hh = 8 * j + 2 * t4 + c;
            const float a2 = __ldg(al2 + hh), u2v = __ldg(u2 + hh);
            float sa0, da0, sa1, da1;
            silu_fast(z2[j][c] + a2, sa0, da0);
            silu_fast(z2[j][2 + c] + a2, sa1, da1);
            e0 += u2v * sa0; e1 += u2v * sa1;
            z2b[j][c] = sc * sw0 * u2v * da0;
            z2b[j][2 + c] = sc * sw1 * u2v * da1;
        }
    }
    e0 += __shfl_xor_sync(FULL, e0, 1); e0 += __shfl_xor_sync(FULL, e0, 2);
    e1 += __shfl_xor_sync(FULL, e1, 1); e1 += __shfl_xor_sync(FULL, e1, 2);
    if (t4 == 0) {
        if (ia0 >= 0) Eml[ia0] += sc * e0;
        if (ia1 >= 0) Eml[ia1] += sc * e1;
    }

    uint32_t zh[2][4], zl[2][4];
    frag<PD>(z2b[0], z2b[1], zh[0], zl[0]);
    frag<PD>(z2b[2], z2b[3], zh[1], zl[1]);
    const float* u1 = w2.l1.u + zt * kH16;
    float* hbDst = b.dHb + (size_t)tile * 4 * 4 * 32 + lane;
    {
        float hb[4][4], hbx[4][4];
        zero(hb); zero(hbx);
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const size_t pb = ((size_t)ks * W3_NT) * 32 + lane;
#pragma unroll
            for (int j = 0; j < 4; ++j) mma_w<PD>(hb[j], hbx[j], zh[ks], zl[ks], ldw<PD>(w2.W3, pb + j * 32));
        }
        fin(hb, hbx);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int hh = 8 * j + 2 * t4;
            const float u0_ = __ldg(u1 + hh), u1_ = __ldg(u1 + hh + 1);
            hbDst[(j * 4 + 0) * 32] = hb[j][0] + sc * sw0 * u0_;
            hbDst[(j * 4 + 1) * 32] = hb[j][1] + sc * sw0 * u1_;
            hbDst[(j * 4 + 2) * 32] = hb[j][2] + sc * sw1 * u0_;
            hbDst[(j * 4 + 3) * 32] = hb[j][3] + sc * sw1 * u1_;
        }
    }
#pragma unroll
    for (int jb = 0; jb < 2 * K2S; jb += 4) {
        float mb[4][4], mbx[4][4];
        zero(mb); zero(mbx);
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const size_t pb = ((size_t)ks * W3_NT + 4 + jb) * 32 + lane;
#pragma unroll
            for (int j = 0; j < 4; ++j)
                if (jb + j < 2 * K2S) mma_w<PD>(mb[j], mbx[j], zh[ks], zl[ks], ldw<PD>(w2.W3, pb + j * 32));
        }
        fin(mb, mbx);
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (jb + j < 2 * K2S) {
                const int c = 8 * (jb + j) + 2 * t4;
                sM[wid][g8][c] = mb[j][0]; sM[wid][g8][c + 1] = mb[j][1];
                sM[wid][g8 + 8][c] = mb[j][2]; sM[wid][g8 + 8][c + 1] = mb[j][3];
            }
    }
    __syncwarp();

    // 3p. lane l writes atom a = l >> 1 (as kt_v16_k2h's P3 path)
    {
        const int a = lane >> 1, hh = lane & 1, k = 2 * hh;
        const int ia = __shfl_sync(FULL, myi, a);
        if (ia >= 0) {
            __half2* r2 = reinterpret_cast<__half2*>(b.dRecvB + (size_t)ia * b2v_recv_stride<CV>());
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int c = 8 * hh + 2 * t;
                r2[c / 2] = __floats2half2_rn(sM[wid][a][c], sM[wid][a][c + 1]);
            }
            const float* ma = sM[wid][a] + kCm;
            const float gda = ma[k], gdb = ma[k + 1];
            const float g0a = ma[CV + k], g0b = ma[CV + k + 1], g1a = ma[2 * CV + k], g1b = ma[2 * CV + k + 1];
            const float g2a = ma[3 * CV + k], g2b = ma[3 * CV + k + 1], g3a = ma[4 * CV + k], g3b = ma[4 * CV + k + 1];
            const float g4a = ma[5 * CV + k], g4b = ma[5 * CV + k + 1];
            r2[(16 + k) / 2] = __floats2half2_rn(gda, gdb);
#pragma unroll
            for (int m = 0; m < 3; ++m) {
                const float2 r_ = m == 0 ? pv0 : (m == 1 ? pv1 : pv2);
                const float d1a = sD1[wid][a][m][k], d1b = sD1[wid][a][m][k + 1];
                const float d2a = sD2[wid][a][m][k], d2b = sD2[wid][a][m][k + 1];
                *reinterpret_cast<float2*>(b.dVrb + ((size_t)ia * 3 + m) * CV + k) =
                    make_float2(g0a * d1a + g1a * d2a, g0b * d1b + g1b * d2b);
                r2[(16 + (1 + m) * CV + k) / 2] = __floats2half2_rn(g0a * r_.x + 2.0f * g2a * d1a + g4a * d2a,
                                                                    g0b * r_.y + 2.0f * g2b * d1b + g4b * d2b);
                r2[(16 + (4 + m) * CV + k) / 2] = __floats2half2_rn(g1a * r_.x + 2.0f * g3a * d2a + g4a * d1a,
                                                                    g1b * r_.y + 2.0f * g3b * d2b + g4b * d1b);
            }
        }
    }
}

// ========================================================================= Kernel 2b, filters on tensor cores
// kt_v16_k2bp's full (zero-atomic) form, Cv 4, with the radial filters (phi and dphi, 8 x 4 columns each) from
// m16n8k16 products. One atom a warp round (R rounds a warp): MMA rows are 16 edge slots of that atom, so lane (g8, t4)
// works on slots g8 and g8 + 8, channel t4, and keeps one atom's receive / send rows. The next atom's first 32 edge
// records load during the current round.
template <int NB = 4, int MINB = 1, int R = 8>
__global__ void __launch_bounds__(128, MINB) kt_v16_k2bt(
    int N, TcW2v16 w2, const int* __restrict__ row, const float4* __restrict__ vec4, TcB2v16Bufs b, float* __restrict__ F, V16Il xl) {
    constexpr unsigned FULL = 0xffffffffu;
    constexpr int CV = 4;
    constexpr int SSTR = b2v_send_stride<CV>();
    constexpr int RSTR = b2v_recv_stride<CV>();
    static_assert(R + 1 <= 32, "kt_v16_k2bt: the warp's rows in one load");
    static_assert(NB >= 1 && NB <= 8, "kt_v16_k2bt: NB 1..8");
    __shared__ float sW2[NB * kCm];
    __shared__ float sWvd[NB * CV], sWvt[NB * CV], sWvl[NB * CV], sWvg[NB * CV];
    __shared__ int sJ[4][32];
    __shared__ float sUx[4][32], sUy[4][32], sUz[4][32], sIr[4][32];
    __shared__ float sPhi[4][NB][32], sDphi[4][NB][32];

    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int g8 = lane >> 2, t4 = lane & 3, k4 = t4;
    const int iw = (blockIdx.x * 4 + wid) * R;  // this warp's atoms iw .. iw + R - 1
    int rv = 0;                                 // lane l <= R: row[iw + l]
    if (lane <= R && iw + lane <= N) rv = __ldg(row + iw + lane);
    if (tid < NB * kCm) sW2[tid] = w2.W2[tid];
    if (tid < NB * CV) {
        sWvd[tid] = w2.Wvd[tid]; sWvt[tid] = w2.Wvt[tid];
        sWvl[tid] = w2.Wvl[tid]; sWvg[tid] = w2.Wvg[tid];
    }
    auto edges = [&](int r, int& e0, int& nall) {
        e0 = __shfl_sync(FULL, rv, r);
        const int e1 = __shfl_sync(FULL, rv, r + 1);
        nall = iw + r < N ? e1 - e0 : 0;
    };
    auto ev = [&](int ia, int e) { return xl.il ? v16_edge<true>(vec4, xl, e, __ldg(xl.pos + ia)) : __ldg(vec4 + e); };
    float4 pf = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    auto prefetch = [&](int r) {
        int e0, nall;
        edges(r, e0, nall);
        if (lane < nall) pf = ev(iw + r, e0 + lane);
    };
    prefetch(0);
    __syncthreads();
    if (iw >= N) return;
    const float irc = 1.0f / w2.rc2, warp = w2.l1.warp;
    const float ron = w2.ron2, iwid = ron > 0.0f ? 1.0f / (w2.rc2 - ron) : 0.0f;

    uint4 bw[4];
    {
        const int kc = g8 >> 1, fo = g8 & 1;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int f = 2 * nt + fo;
            float v[2];
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int n = 2 * t4 + q;
                float x = 0.0f;
                if (n < NB) {
                    if (f < 4) x = sW2[n * kCm + 4 * kc + f];
                    else if (f == 4) x = sWvd[n * CV + kc];
                    else if (f == 5) x = sWvt[n * CV + kc];
                    else if (f == 6) x = sWvl[n * CV + kc];
                    else x = sWvg[n * CV + kc];
                }
                v[q] = x;
            }
            uint32_t h, l;
            split<3>(v[0], v[1], h, l);
            bw[nt] = make_uint4(h, 0u, l, 0u);
        }
    }
    auto stage = [&](int sl, const float4& v) {
        sJ[wid][sl] = (int)(__float_as_uint(v.w) >> 3);
        const float r2 = v.x * v.x + v.y * v.y + v.z * v.z;
        const float ir = fast_rsqrt(r2), r = r2 * ir;
        sUx[wid][sl] = v.x * ir; sUy[wid][sl] = v.y * ir; sUz[wid][sl] = v.z * ir;
        sIr[wid][sl] = ir;
        float phi[kMaxNB], dphi[kMaxNB];
        radial_tc_ft<NB>(r, irc, ron, iwid, warp, phi, dphi);
#pragma unroll
        for (int n = 0; n < NB; ++n) {
            sPhi[wid][n][sl] = phi[n];
            sDphi[wid][n][sl] = dphi[n];
        }
    };
    auto red8 = [](float x) {  // over the 8 slot groups (lane bits 2..4)
        x += __shfl_xor_sync(FULL, x, 16);
        x += __shfl_xor_sync(FULL, x, 8);
        x += __shfl_xor_sync(FULL, x, 4);
        return x;
    };
    auto red32 = [](float x) {
        x += __shfl_xor_sync(FULL, x, 16); x += __shfl_xor_sync(FULL, x, 8); x += __shfl_xor_sync(FULL, x, 4);
        x += __shfl_xor_sync(FULL, x, 2); x += __shfl_xor_sync(FULL, x, 1);
        return x;
    };

    for (int r = 0; r < R; ++r) {
        const int i = iw + r;
        if (i >= N) break;
        int e0, nall;
        edges(r, e0, nall);
        const __half* si = b.dSend + (size_t)i * SSTR;
        const __half* ri = b.dRecvB + (size_t)i * RSTR;
        const uint2 mbi_u = __ldg(reinterpret_cast<const uint2*>(ri + 4 * k4));
        const float2 mbi_a = __half22float2(*reinterpret_cast<const __half2*>(&mbi_u.x));
        const float2 mbi_b = __half22float2(*reinterpret_cast<const __half2*>(&mbi_u.y));
        const float mb_d_i = __half2float(__ldg(ri + 16 + k4));
        float vd1b_i[3], vd2b_i[3];
#pragma unroll
        for (int m = 0; m < 3; ++m) {
            vd1b_i[m] = __half2float(__ldg(ri + 16 + (1 + m) * 4 + k4));
            vd2b_i[m] = __half2float(__ldg(ri + 16 + (4 + m) * 4 + k4));
        }
        const uint2 xmi_u = __ldg(reinterpret_cast<const uint2*>(si + 4 * k4));
        const float2 xmi_a = __half22float2(*reinterpret_cast<const __half2*>(&xmi_u.x));
        const float2 xmi_b = __half22float2(*reinterpret_cast<const __half2*>(&xmi_u.y));
        const float xik = __half2float(__ldg(si + k4));
        const float vi0 = __half2float(__ldg(si + 16 + k4));
        const float vi1 = __half2float(__ldg(si + 20 + k4));
        const float vi2 = __half2float(__ldg(si + 24 + k4));
        float xmb0 = 0.0f, xmb1 = 0.0f, xmb2 = 0.0f, xmb3 = 0.0f, xmb_v = 0.0f;
        float vsb0 = 0.0f, vsb1 = 0.0f, vsb2 = 0.0f;
        float rfx = 0.0f, rfy = 0.0f, rfz = 0.0f;

        for (int c = 0; c < nall; c += 32) {
            const int ne = min(32, nall - c);
            if (c == 0) {
                if (lane < ne) stage(lane, pf);
            } else if (lane < ne) {
                stage(lane, ev(i, e0 + c + lane));
            }
            __syncwarp();
            if (c == 0 && r + 1 < R) prefetch(r + 1);
            for (int blk = 0; blk < ne; blk += 16) {
                // j's send / receive rows for slots blk + g8 (s 0) and blk + g8 + 8 (s 1)
                uint2 xu[2], mu[2];
                __half hx[2], hv0[2], hv1[2], hv2[2], hmd[2];
                __half hd10[2], hd11[2], hd12[2], hd20[2], hd21[2], hd22[2];
                bool vs[2];
#pragma unroll
                for (int s = 0; s < 2; ++s) {
                    const int sl = blk + g8 + 8 * s;
                    vs[s] = sl < ne;
                    const __half z = __ushort_as_half((unsigned short)0);
                    xu[s] = make_uint2(0u, 0u); mu[s] = xu[s];
                    hx[s] = hv0[s] = hv1[s] = hv2[s] = hmd[s] = z;
                    hd10[s] = hd11[s] = hd12[s] = hd20[s] = hd21[s] = hd22[s] = z;
                    if (vs[s]) {
                        const int j = sJ[wid][sl];
                        const __half* sj = b.dSend + (size_t)j * SSTR;
                        const __half* rj = b.dRecvB + (size_t)j * RSTR;
                        xu[s] = __ldg(reinterpret_cast<const uint2*>(sj + 4 * k4));
                        hx[s] = __ldg(sj + k4);
                        hv0[s] = __ldg(sj + 16 + k4); hv1[s] = __ldg(sj + 20 + k4); hv2[s] = __ldg(sj + 24 + k4);
                        mu[s] = __ldg(reinterpret_cast<const uint2*>(rj + 4 * k4));
                        hmd[s] = __ldg(rj + 16 + k4);
                        hd10[s] = __ldg(rj + 20 + k4); hd11[s] = __ldg(rj + 24 + k4); hd12[s] = __ldg(rj + 28 + k4);
                        hd20[s] = __ldg(rj + 32 + k4); hd21[s] = __ldg(rj + 36 + k4); hd22[s] = __ldg(rj + 40 + k4);
                    }
                }
                // filters: phi and dphi products (rows: slot blk + g8 -> a[0], blk + g8 + 8 -> a[1])
                float fa[4][4], fd[4][4];
                {
                    uint32_t ph[4] = {0u, 0u, 0u, 0u}, pl[4] = {0u, 0u, 0u, 0u};
                    uint32_t dh[4] = {0u, 0u, 0u, 0u}, dl[4] = {0u, 0u, 0u, 0u};
                    if (2 * t4 < NB) {
                        const bool n1 = 2 * t4 + 1 < NB;
#pragma unroll
                        for (int s = 0; s < 2; ++s) {
                            const int sl = blk + g8 + 8 * s;
                            const float p0 = vs[s] ? sPhi[wid][2 * t4][sl] : 0.0f;
                            const float p1 = vs[s] && n1 ? sPhi[wid][2 * t4 + 1][sl] : 0.0f;
                            const float q0 = vs[s] ? sDphi[wid][2 * t4][sl] : 0.0f;
                            const float q1 = vs[s] && n1 ? sDphi[wid][2 * t4 + 1][sl] : 0.0f;
                            split<3>(p0, p1, ph[s], pl[s]);
                            split<3>(q0, q1, dh[s], dl[s]);
                        }
                    }
                    float fx_[4][4], dx_[4][4];
                    zero(fa); zero(fx_); zero(fd); zero(dx_);
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        mma_w<3>(fa[nt], fx_[nt], ph, pl, bw[nt]);
                        mma_w<3>(fd[nt], dx_[nt], dh, dl, bw[nt]);
                    }
                    fin(fa, fx_);
                    fin(fd, dx_);
                }
#pragma unroll
                for (int s = 0; s < 2; ++s) {
                    if (!vs[s]) continue;
                    const int q = blk + g8 + 8 * s, o = 2 * s;
                    const float gs0 = fa[0][o], gs1 = fa[0][o + 1], gs2 = fa[1][o], gs3 = fa[1][o + 1];
                    const float gd = fa[2][o], gt = fa[2][o + 1], gl = fa[3][o], gg = fa[3][o + 1];
                    const float dgs0 = fd[0][o], dgs1 = fd[0][o + 1], dgs2 = fd[1][o], dgs3 = fd[1][o + 1];
                    const float dgd = fd[2][o], dgt = fd[2][o + 1], dgl = fd[3][o], dgg = fd[3][o + 1];
                    const float u0 = sUx[wid][q], u1 = sUy[wid][q], u2 = sUz[wid][q], ir = sIr[wid][q];
                    const float2 mbj_a = __half22float2(*reinterpret_cast<const __half2*>(&mu[s].x));
                    const float2 mbj_b = __half22float2(*reinterpret_cast<const __half2*>(&mu[s].y));
                    xmb0 += gs0 * mbj_a.x; xmb1 += gs1 * mbj_a.y;
                    xmb2 += gs2 * mbj_b.x; xmb3 += gs3 * mbj_b.y;
                    const float mb_d_j = __half2float(hmd[s]);
                    const float d1bj0 = __half2float(hd10[s]), d1bj1 = __half2float(hd11[s]), d1bj2 = __half2float(hd12[s]);
                    const float d2bj0 = __half2float(hd20[s]), d2bj1 = __half2float(hd21[s]), d2bj2 = __half2float(hd22[s]);
                    const float qj = d1bj0 * u0 + d1bj1 * u1 + d1bj2 * u2;
                    const float qgj = d2bj0 * u0 + d2bj1 * u1 + d2bj2 * u2;
                    const float c_u = gl * qj - gd * mb_d_j;
                    vsb0 += gt * d1bj0 + c_u * u0;
                    vsb1 += gt * d1bj1 + c_u * u1;
                    vsb2 += gt * d1bj2 + c_u * u2;
                    xmb_v -= gg * qgj;

                    const float2 xmj_a = __half22float2(*reinterpret_cast<const __half2*>(&xu[s].x));
                    const float2 xmj_b = __half22float2(*reinterpret_cast<const __half2*>(&xu[s].y));
                    const float xjk = __half2float(hx[s]);
                    const float vj0 = __half2float(hv0[s]), vj1 = __half2float(hv1[s]), vj2 = __half2float(hv2[s]);
                    const float p = vj0 * u0 + vj1 * u1 + vj2 * u2;
                    const float q_ = vd1b_i[0] * u0 + vd1b_i[1] * u1 + vd1b_i[2] * u2;
                    const float qg = vd2b_i[0] * u0 + vd2b_i[1] * u1 + vd2b_i[2] * u2;
                    const float gt_v = vd1b_i[0] * vj0 + vd1b_i[1] * vj1 + vd1b_i[2] * vj2;
                    const float pi = vi0 * u0 + vi1 * u1 + vi2 * u2;
                    const float gt_ji = d1bj0 * vi0 + d1bj1 * vi1 + d1bj2 * vi2;
                    const float s_rad = dgs0 * (mbi_a.x * xmj_a.x + mbj_a.x * xmi_a.x)
                                      + dgs1 * (mbi_a.y * xmj_a.y + mbj_a.y * xmi_a.y)
                                      + dgs2 * (mbi_b.x * xmj_b.x + mbj_b.x * xmi_b.x)
                                      + dgs3 * (mbi_b.y * xmj_b.y + mbj_b.y * xmi_b.y)
                                      + dgt * (gt_v + gt_ji)
                                      + dgl * (p * q_ + pi * qj)
                                      + dgd * (mb_d_i * p - mb_d_j * pi)
                                      + dgg * (xjk * qg - xik * qgj);
                    const float c_vj = (gd * mb_d_i + gl * q_) * ir;
                    const float c_vi = (gl * qj - gd * mb_d_j) * ir;
                    const float c_li = gl * p * ir;
                    const float c_lj = gl * pi * ir;
                    const float c_gi = gg * xjk * ir;
                    const float c_gj = -gg * xik * ir;
                    const float s_u = s_rad - c_vj * p - c_vi * pi - c_li * q_ - c_lj * qj - c_gi * qg - c_gj * qgj;
                    rfx += s_u * u0 + c_vj * vj0 + c_vi * vi0 + c_li * vd1b_i[0] + c_lj * d1bj0 + c_gi * vd2b_i[0] + c_gj * d2bj0;
                    rfy += s_u * u1 + c_vj * vj1 + c_vi * vi1 + c_li * vd1b_i[1] + c_lj * d1bj1 + c_gi * vd2b_i[1] + c_gj * d2bj1;
                    rfz += s_u * u2 + c_vj * vj2 + c_vi * vi2 + c_li * vd1b_i[2] + c_lj * d1bj2 + c_gi * vd2b_i[2] + c_gj * d2bj2;
                }
            }
            __syncwarp();
        }
        if (nall == 0 && r + 1 < R) prefetch(r + 1);
        xmb0 = red8(xmb0); xmb1 = red8(xmb1); xmb2 = red8(xmb2); xmb3 = red8(xmb3); xmb_v = red8(xmb_v);
        vsb0 = red8(vsb0); vsb1 = red8(vsb1); vsb2 = red8(vsb2);
        const float xv0 = __shfl_sync(FULL, xmb_v, 0);
        const float xv1 = __shfl_sync(FULL, xmb_v, 1);
        const float xv2 = __shfl_sync(FULL, xmb_v, 2);
        const float xv3 = __shfl_sync(FULL, xmb_v, 3);
        if (lane < 4) {
            if (k4 == 0) { xmb0 += xv0; xmb1 += xv1; xmb2 += xv2; xmb3 += xv3; }
            *reinterpret_cast<float4*>(b.dXmb + (size_t)i * kCm + 4 * k4) = make_float4(xmb0, xmb1, xmb2, xmb3);
            b.dVsb[((size_t)i * 3 + 0) * 4 + k4] = vsb0;
            b.dVsb[((size_t)i * 3 + 1) * 4 + k4] = vsb1;
            b.dVsb[((size_t)i * 3 + 2) * 4 + k4] = vsb2;
        }
        rfx = red32(rfx); rfy = red32(rfy); rfz = red32(rfz);
        if (lane == 0) {
            F[3 * i + 0] -= rfx;
            F[3 * i + 1] -= rfy;
            F[3 * i + 2] -= rfz;
        }
    }
}

}  // namespace tc
}  // namespace loupt
