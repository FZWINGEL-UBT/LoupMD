// Multi-arch high-precision (bit-exact 3x-gate) tile specializations and opt-in low-precision
// (LOUP_LOW_PRECISION) tensor-core GEMM kernels for src/hgemm2.cu (CUDA only, included inside
// #if !defined(LOUP_HIP) and namespace loup { namespace { ... } }).
//
// Lab / opt-in switches (read dynamically at capture/launch time so same-process ABBA/BAAB works):
//   LOUP_LAB_H2 = stock|0 (default) | auto|1|v11 | 64x64 | 64x128 | 64x128c | w2t
//   LOUP_LOW_PRECISION = 0|off (default) | 1|fp16 | fp16_jam | 2mma | bf16
//   LOUP_DEBUG_LAB = 1  (prints one-time engagement confirmation per active mode)
//
// High-precision tiles preserve exact hgemm2f RV=1 + jam4 arithmetic (0 ULP bit-identical to
// stock hgemm2f_kernel<1,...> across sm_80/sm_89/sm_120) and exact gate_bwd_tile arithmetic.
#pragma once
#if !defined(LOUP_HIP)

__device__ __forceinline__ void sts128(unsigned addr, uint4 v) {
    asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

__device__ __forceinline__ void mma16816_bf16(float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <int DEG, int SROW>
__device__ __forceinline__ void gate_bwd_tile_dD_128(const float* sC, const float* sS, int a0, int na, int tid,
                                                     const GateArgs& g) {
    if (tid >= na) return;
    float p = 0.0f, q = 0.0f;
    gate_bwd_tile_sum_128<DEG, SROW>(sC, tid, g, p, q);
    const float s = sS[tid];
    atomicAdd(g.dD + a0 + tid, -g.beta * s * s * p - g.beta * s * q);
}

// Shared hgemm2f epilogue for BM in {64, 128}, BN in {64, 128}, DEG in {0, -1, 3, 5, 7}.
template <int BM, int BN, int MI, int NJ, int DEG, bool TAIL, bool RESID, int NTHR, bool KCAT = false>
__device__ __forceinline__ void h2f_tile_epilogue(unsigned char* hsm, int M, int N, int m0, int n0, int er, int ec,
                                                  int jn, int tid, float oscale, float* C, float beta,
                                                  const GateArgs& ga, const float (&acc)[MI][NJ][4]) {
    if constexpr (DEG > 0) {
        constexpr int l = DEG / 2;
        constexpr int SGS = BN + 8;
        float* sG = reinterpret_cast<float*>(hsm);
        const int a0 = m0 / DEG, na = (min(m0 + BM, M) - 1) / DEG - a0 + 1;
        float* sS = sG + na * SGS;
        int* sQ = reinterpret_cast<int*>(sS + na);
        float2 lv_r[RESID ? MI : 1][2][NJ];
        if constexpr (RESID) {
#pragma unroll
            for (int i = 0; i < MI; ++i)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int r = m0 + er + 16 * i + 8 * h;
#pragma unroll
                    for (int j = 0; j < NJ; ++j)
                        lv_r[i][h][j] =
                            (r < M && j < jn)
                                ? *reinterpret_cast<const float2*>(ga.lin_l + (int64_t)r * N + n0 + ec + 8 * j)
                                : make_float2(0.0f, 0.0f);
                }
        }
        __syncthreads();
        for (int ai = tid; ai < na; ai += NTHR) {
            const int a = a0 + ai;
            sS[ai] = 1.0f / (ga.D[a] * ga.beta + ga.alpha);
            sQ[ai] = ga.res0_sp ? ga.res0_sp[a] : a;
        }
        __syncthreads();
        {
            constexpr int B = 4;
            constexpr int NGRP = NTHR / BN;
            const int cl = tid & (BN - 1), grp = tid / BN, c = n0 + cl;
            for (int ai0 = grp; ai0 < na; ai0 += NGRP * B) {
                float lv[B], rv[B];
#pragma unroll
                for (int j = 0; j < B; ++j) {
                    const int ai = ai0 + NGRP * j;
                    const bool ok = ai < na && c < N;
                    const int aj = ok ? ai : 0;
                    lv[j] = ok ? ga.lin0[(int64_t)(a0 + aj) * 4 * N + l * N + c] : 0.0f;
                    rv[j] = ok && ga.res0 ? ga.res0[(int64_t)sQ[aj] * 4 * N + l * N + c] : 0.0f;
                }
#pragma unroll
                for (int j = 0; j < B; ++j) {
                    const int ai = ai0 + NGRP * j;
                    if (ai < na && c < N) sG[ai * SGS + cl] = ga.cg * sigmoid_f(lv[j] * sS[ai] + rv[j]);
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < MI; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = m0 + er + 16 * i + 8 * h;
                if (r >= M) continue;
                const int ai = r / DEG - a0;
                const float s = sS[ai];
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    if (j >= jn) continue;
                    const int cl = ec + 8 * j;
                    const float2 gg = *reinterpret_cast<const float2*>(sG + ai * SGS + cl);
                    if constexpr (RESID) {
                        const float2 v = lv_r[RESID ? i : 0][h][j];
                        *reinterpret_cast<float2*>(ga.out + (int64_t)r * N + n0 + cl) =
                            make_float2(gg.x * fmaf(v.x, s, acc[i][j][2 * h] * oscale),
                                        gg.y * fmaf(v.y, s, acc[i][j][2 * h + 1] * oscale));
                    } else if (ga.h16_scale != 0.0f) {
                        const float p0 = KCAT ? (acc[i][j][2 * h] * oscale) : ((acc[i][j][2 * h] * oscale) * s);
                        const float p1 = KCAT ? (acc[i][j][2 * h + 1] * oscale) : ((acc[i][j][2 * h + 1] * oscale) * s);
                        *reinterpret_cast<__half2*>(reinterpret_cast<__half*>(ga.out) + (int64_t)r * N + n0 + cl) =
                            __floats2half2_rn((gg.x * p0) * ga.h16_scale, (gg.y * p1) * ga.h16_scale);
                    } else {
                        const float p0 = KCAT ? (acc[i][j][2 * h] * oscale) : ((acc[i][j][2 * h] * oscale) * s);
                        const float p1 = KCAT ? (acc[i][j][2 * h + 1] * oscale) : ((acc[i][j][2 * h + 1] * oscale) * s);
                        *reinterpret_cast<float2*>(ga.out + (int64_t)r * N + n0 + cl) = make_float2(gg.x * p0, gg.y * p1);
                    }
                }
            }
    } else if constexpr (DEG < 0) {
        const bool part2 = ga.c2 && n0 >= ga.n1;
        const bool scaled = ga.rdeg && (!ga.c2 || part2);
        const bool adj_dD = (ga.dD != nullptr) && !part2 && (ga.rdeg > 0);
        const int ldc = !ga.c2 ? N : (part2 ? N - ga.n1 : ga.n1);
        float* const Cb = part2 ? ga.c2 + (n0 - ga.n1) : C + n0;
        const float os = part2 ? ga.os2 : oscale;
        float rdot[MI][2];
#pragma unroll
        for (int i = 0; i < MI; ++i) rdot[i][0] = rdot[i][1] = 0.0f;
#pragma unroll
        for (int i = 0; i < MI; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = m0 + er + 16 * i + 8 * h;
                if (r >= M) continue;
                const float rs = scaled ? fmaf(ga.D[r / ga.rdeg], ga.beta, ga.alpha) * os : os;
                if (!part2 && ga.c1_h16_scale != 0.0f) {
                    const float sc = rs * ga.c1_h16_scale;
                    __half* const Ch = reinterpret_cast<__half*>(C) + (int64_t)r * ldc + n0;
#pragma unroll
                    for (int j = 0; j < NJ; ++j) {
                        if (j >= jn) continue;
                        *reinterpret_cast<__half2*>(Ch + ec + 8 * j) =
                            __floats2half2_rn(acc[i][j][2 * h] * sc, acc[i][j][2 * h + 1] * sc);
                    }
                    continue;
                }
                float acc_dot = 0.0f;
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    if (j >= jn) continue;
                    float2* dst = reinterpret_cast<float2*>(Cb + (int64_t)r * ldc + ec + 8 * j);
                    const float2 nv = make_float2(acc[i][j][2 * h] * rs, acc[i][j][2 * h + 1] * rs);
                    if (adj_dD) {
                        const float2 ov = *dst;
                        acc_dot = fmaf(nv.x, ov.x, fmaf(nv.y, ov.y, acc_dot));
                    }
                    *dst = nv;
                }
                rdot[i][h] = acc_dot;
            }
        if (adj_dD) {
            const int lane = tid & 31;
#pragma unroll
            for (int i = 0; i < MI; ++i)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    float v = rdot[i][h];
                    v += loup_shfl_xor32(v, 1);
                    v += loup_shfl_xor32(v, 2);
                    rdot[i][h] = v;
                }
            const int a0 = m0 / ga.rdeg;
            const int r_end = min(M, m0 + BM) - 1;
            const int na = (r_end >= m0) ? (r_end / ga.rdeg - a0 + 1) : 0;
            float* s_dD = reinterpret_cast<float*>(hsm);
            __syncthreads();
            if (tid < na) s_dD[tid] = 0.0f;
            __syncthreads();
            if ((lane & 3) == 0) {
#pragma unroll
                for (int i = 0; i < MI; ++i)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int r = m0 + er + 16 * i + 8 * h;
                        if (r < M) atomicAdd(s_dD + (r / ga.rdeg - a0), rdot[i][h]);
                    }
            }
            __syncthreads();
            if (tid < na) {
                const int a = a0 + tid;
                const float sa = 1.0f / fmaf(ga.D[a], ga.beta, ga.alpha);
                atomicAdd(ga.dD + a, -ga.beta * sa * s_dD[tid]);
            }
        }
    } else {
#pragma unroll
        for (int i = 0; i < MI; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = m0 + er + 16 * i + 8 * h;
                if (r >= M) continue;
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    if (j >= jn) continue;
                    float2* o = reinterpret_cast<float2*>(C + (int64_t)r * N + n0 + ec + 8 * j);
                    float2 v = make_float2(acc[i][j][2 * h] * oscale, acc[i][j][2 * h + 1] * oscale);
                    if (TAIL && beta != 0.0f) {
                        const float2 cv = *o;
                        v.x = fmaf(beta, cv.x, v.x);
                        v.y = fmaf(beta, cv.y, v.y);
                    }
                    *o = v;
                }
            }
    }
}

// =============================================================================
// High-Precision (3x-Exact, bit_diffs=0) Tile 1: 64x64, 128t, 3 blk/SM, 32 KB SMEM, cp.async FP32 A
// =============================================================================
template <int DEG, bool TAIL, bool FP32X = false>
__global__ void __launch_bounds__(128, 3)
hgemm2f_64x64_kernel(int M, int N, int K, const float* __restrict__ A, float sA, const __half* __restrict__ B,
                     float oscale, float* __restrict__ C, float beta, GateArgs ga) {
    ::loup::pdl_trigger();
    constexpr int BM = 64, BN = 64, BK = 32, MI = 2, NJ = 4;
    constexpr int kTileA = BM * BK, kTileB = BN * BK;
    constexpr int kStage = 2 * kTileA + 2 * kTileB;  // 16 KB, 2 stages = 32 KB
    extern __shared__ __align__(128) unsigned char hsm[];
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(hsm);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp >> 1, wn = warp & 1;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int Kp = TAIL ? (K + BK - 1) / BK * BK : K;
    const int Np = TAIL ? (N + BN - 1) / BN * BN : N;
    const int64_t planeB = (int64_t)Np * Kp;
    const int jn = TAIL ? min(NJ, max(0, (N - n0 - wn * 32) / 8)) : NJ;

    const int fr = tid >> 3, fj = tid & 7, cr = tid >> 2, cj = tid & 3;
    const bool bok0 = !TAIL || (n0 + cr < Np);
    const bool bok1 = !TAIL || (n0 + cr + 32 < Np);
    const __half* bg = B + (int64_t)(n0 + cr) * Kp + cj * 8;
    auto stage_b = [&](int st, int p) { return sbase + (unsigned)((st * kStage + 2 * kTileA + p * kTileB) * 2); };

    auto issue = [&](int kt) {
        const int st = kt & 1, k0 = kt * BK;
        const unsigned sa = sbase + (unsigned)(st * kStage * 2);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = fr + 16 * i;
            const bool rok = m0 + r < M, kok = !TAIL || k0 + 4 * fj < K;
            cp16(sa + r * 128 + ((fj ^ (r & 7)) << 4), A + (int64_t)(rok ? m0 + r : m0) * K + (kok ? k0 + 4 * fj : 0),
                 rok && kok);
        }
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            cp16(stage_b(st, p) + swz(cr, cj), bg + p * planeB + k0, bok0);
            cp16(stage_b(st, p) + swz(cr + 32, cj), bg + p * planeB + (int64_t)32 * Kp + k0, bok1);
        }
        asm volatile("cp.async.commit_group;");
    };

    float acc[MI][NJ][4];
    float accXf[FP32X ? MI : 1][NJ][4];
    unsigned accX[FP32X ? 1 : MI][NJ][2];
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                acc[i][j][e] = 0.0f;
                if constexpr (FP32X) accXf[i][j][e] = 0.0f;
            }
            if constexpr (!FP32X) accX[i][j][0] = accX[i][j][1] = 0u;
        }

    const int g = lane >> 2, t = lane & 3;
    const int b_row = wn * 32 + ((lane >> 4) << 3) + (lane & 7), b_kc = (lane >> 3) & 1;
    const int nk = Kp / BK;
    ::loup::pdl_wait();
    issue(0);
    for (int kt = 0; kt < nk; ++kt) {
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        if (kt + 1 < nk) issue(kt + 1);
        if (TAIL && jn == 0) continue;
        const int st = kt & 1;
        const unsigned char* sa = hsm + st * kStage * 2 + (wm * 32 + g) * 128 + (t & 1) * 8;
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int ja = 4 * kk + (t >> 1), o0 = (ja ^ g) << 4, o1 = ((ja + 2) ^ g) << 4;
            unsigned bh[2][4], bl[2][4], bc[FP32X ? 1 : 2][4];
#pragma unroll
            for (int jp = 0; jp < 2; ++jp) {
                const unsigned bo = (unsigned)swz(b_row + 16 * jp, 2 * kk + b_kc);
                ldsm4(stage_b(st, 0) + bo, bh[jp]);
                ldsm4(stage_b(st, 1) + bo, bl[jp]);
                if constexpr (!FP32X) {
#pragma unroll
                    for (int r = 0; r < 4; ++r) bc[jp][r] = hmul2u(bh[jp][r], kHB11);
                }
            }
#pragma unroll
            for (int i = 0; i < MI; ++i) {
                unsigned ah[4], al[4];
                const unsigned char* s = sa + 16 * i * 128;
                if constexpr (FP32X) {
                    split2f_s11(*reinterpret_cast<const float2*>(s + o0), sA, ah[0], al[0]);
                    split2f_s11(*reinterpret_cast<const float2*>(s + 8 * 128 + o0), sA, ah[1], al[1]);
                    split2f_s11(*reinterpret_cast<const float2*>(s + o1), sA, ah[2], al[2]);
                    split2f_s11(*reinterpret_cast<const float2*>(s + 8 * 128 + o1), sA, ah[3], al[3]);
                } else {
                    split2f(*reinterpret_cast<const float2*>(s + o0), sA, ah[0], al[0]);
                    split2f(*reinterpret_cast<const float2*>(s + 8 * 128 + o0), sA, ah[1], al[1]);
                    split2f(*reinterpret_cast<const float2*>(s + o1), sA, ah[2], al[2]);
                    split2f(*reinterpret_cast<const float2*>(s + 8 * 128 + o1), sA, ah[3], al[3]);
                }
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    const int jp = j >> 1, jb = 2 * (j & 1);
                    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    mma16816(d, ah, bh[jp][jb], bh[jp][jb + 1]);
                    jam4(d);
#pragma unroll
                    for (int e = 0; e < 4; ++e) acc[i][j][e] += d[e];
                    if constexpr (FP32X) {
                        mma16816(accXf[i][j], ah, bl[jp][jb], bl[jp][jb + 1]);
                        mma16816(accXf[i][j], al, bh[jp][jb], bh[jp][jb + 1]);
                    } else {
                        mma16816h(accX[i][j], ah, bl[jp][jb], bl[jp][jb + 1]);
                        mma16816h(accX[i][j], al, bc[jp][jb], bc[jp][jb + 1]);
                    }
                }
            }
        }
        if constexpr (!FP32X) {
#pragma unroll
            for (int i = 0; i < MI; ++i)
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const float2 x = __half22float2(*reinterpret_cast<const __half2*>(&accX[i][j][h]));
                        acc[i][j][2 * h] = fmaf(x.x, (float)(1 << (kHC - 11)), acc[i][j][2 * h]);
                        acc[i][j][2 * h + 1] = fmaf(x.y, (float)(1 << (kHC - 11)), acc[i][j][2 * h + 1]);
                    }
                    accX[i][j][0] = accX[i][j][1] = 0u;
                }
        }
    }
    if constexpr (FP32X) {
#pragma unroll
        for (int i = 0; i < MI; ++i)
#pragma unroll
            for (int j = 0; j < NJ; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[i][j][e] = fmaf(accXf[i][j][e], 1.0f / 2048.0f, acc[i][j][e]);
    }

    const int er = wm * 32 + g, ec = wn * 32 + 2 * t;
    h2f_tile_epilogue<BM, BN, MI, NJ, DEG, TAIL, false, 128>(hsm, M, N, m0, n0, er, ec, jn, tid, oscale, C, beta, ga,
                                                             acc);
}

// =============================================================================
// High-Precision (3x-Exact, bit_diffs=0) Tile 2: 64x128, 256t (16 warps/SM!), 48 KB SMEM, SMEM-split A
//   jp-streamed to hold <=128 regs with 0 spills across sm_80/sm_89/sm_120!
// =============================================================================
template <int DEG, bool TAIL, bool RESID = false, bool FP32X = false>
__global__ void __launch_bounds__(256, 2)
hgemm2f_64x128_256s_kernel(int M, int N, int K, const float* __restrict__ A, float sA, const __half* __restrict__ B,
                           float oscale, float* __restrict__ C, float beta, GateArgs ga) {
    ::loup::pdl_trigger();
    constexpr int BM = 64, BN = 128, BK = 32, MI = 2, NJ = 4;
    constexpr int kTileA = BM * BK, kTileB = BN * BK;
    constexpr int kStage = 2 * kTileA + 2 * kTileB;  // 24 KB, 2 stages = 48 KB
    extern __shared__ __align__(128) unsigned char hsm[];
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(hsm);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp >> 2, wn = warp & 3;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int Kp = TAIL ? (K + BK - 1) / BK * BK : K;
    const int Np = TAIL ? (N + 63) / 64 * 64 : N;
    const int64_t planeB = (int64_t)Np * Kp;
    const int jn = TAIL ? min(NJ, max(0, (N - n0 - wn * 32) / 8)) : NJ;

    const int cr = tid >> 2, cj = tid & 3;
    const bool aok = m0 + cr < M;
    const float* ag = A + (int64_t)(aok ? m0 + cr : m0) * K + cj * 8;
    const bool bok0 = !TAIL || (n0 + cr < Np);
    const bool bok1 = !TAIL || (n0 + cr + 64 < Np);
    const __half* bg0 = B + (int64_t)(bok0 ? n0 + cr : 0) * Kp + cj * 8;
    const __half* bg1 = B + (int64_t)(bok1 ? n0 + cr + 64 : 0) * Kp + cj * 8;
    const unsigned swz0 = (unsigned)swz(cr, cj), swz1 = (unsigned)swz(cr + 64, cj);
    auto stage_a = [&](int st, int p) { return sbase + (unsigned)((st * kStage + p * kTileA) * 2); };
    auto stage_b = [&](int st, int p) { return sbase + (unsigned)((st * kStage + 2 * kTileA + p * kTileB) * 2); };

    auto issue_b = [&](int kt) {
        const int st = kt & 1, k0 = kt * BK;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int64_t po = p * planeB + k0;
            cp16(stage_b(st, p) + swz0, bg0 + po, bok0);
            cp16(stage_b(st, p) + swz1, bg1 + po, bok1);
        }
        asm volatile("cp.async.commit_group;");
    };
    auto load_a = [&](int kt, float4 (&ra)[2]) {
        const int k0 = kt * BK;
        const bool k_lo = !TAIL || (k0 + cj * 8 < K);
        const bool k_hi = !TAIL || (k0 + cj * 8 + 4 < K);
        ra[0] = (aok && k_lo) ? __ldg(reinterpret_cast<const float4*>(ag + k0)) : make_float4(0.f, 0.f, 0.f, 0.f);
        ra[1] = (aok && k_hi) ? __ldg(reinterpret_cast<const float4*>(ag + k0 + 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
    };
    auto split_a = [&](int st, const float4 (&ra)[2]) {
        uint4 h0, l0;
        if constexpr (FP32X) {
            split2f_s11(make_float2(ra[0].x, ra[0].y), sA, h0.x, l0.x);
            split2f_s11(make_float2(ra[0].z, ra[0].w), sA, h0.y, l0.y);
            split2f_s11(make_float2(ra[1].x, ra[1].y), sA, h0.z, l0.z);
            split2f_s11(make_float2(ra[1].z, ra[1].w), sA, h0.w, l0.w);
        } else {
            split2f(make_float2(ra[0].x, ra[0].y), sA, h0.x, l0.x);
            split2f(make_float2(ra[0].z, ra[0].w), sA, h0.y, l0.y);
            split2f(make_float2(ra[1].x, ra[1].y), sA, h0.z, l0.z);
            split2f(make_float2(ra[1].z, ra[1].w), sA, h0.w, l0.w);
        }
        sts128(stage_a(st, 0) + swz0, h0);
        sts128(stage_a(st, 1) + swz0, l0);
    };

    float acc[MI][NJ][4];
    float accXf[FP32X ? MI : 1][NJ][4];
    unsigned accX[FP32X ? 1 : MI][NJ][2];
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                acc[i][j][e] = 0.0f;
                if constexpr (FP32X) accXf[i][j][e] = 0.0f;
            }
            if constexpr (!FP32X) accX[i][j][0] = accX[i][j][1] = 0u;
        }

    const int a_row = wm * 32 + (lane & 15), a_kc = (lane >> 4) & 1;
    const int b_row = wn * 32 + ((lane >> 4) << 3) + (lane & 7), b_kc = (lane >> 3) & 1;
    const int nk = Kp / BK;
    float4 ra_next[2];
    issue_b(0);
    ::loup::pdl_wait();  // B(0) is read-only weight; wait before reading A(0)
    load_a(0, ra_next);
    split_a(0, ra_next);

    for (int kt = 0; kt < nk; ++kt) {
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        if (kt + 1 < nk) { issue_b(kt + 1); load_a(kt + 1, ra_next); }
        if constexpr (RESID) {
            if (kt == (nk > 4 ? nk - 4 : 0)) {
                const int r = m0 + (tid >> 2);
                if (r < M) {
                    const int col = n0 + 32 * (tid & 3);
                    if (col < N) prefetch_l2(ga.lin_l + (int64_t)r * N + col);
                }
            }
        }
        const int st = kt & 1;
        if (!TAIL || jn > 0) {
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                unsigned ah[MI][4], al[MI][4];
#pragma unroll
                for (int i = 0; i < MI; ++i) {
                    const unsigned ao = (unsigned)swz(a_row + 16 * i, 2 * kk + a_kc);
                    ldsm4(stage_a(st, 0) + ao, ah[i]);
                    ldsm4(stage_a(st, 1) + ao, al[i]);
                }
#pragma unroll
                for (int jp = 0; jp < 2; ++jp) {
                    unsigned bh[4], bl[4];
                    const unsigned bo = (unsigned)swz(b_row + 16 * jp, 2 * kk + b_kc);
                    ldsm4(stage_b(st, 0) + bo, bh);
                    ldsm4(stage_b(st, 1) + bo, bl);
#pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        const int j = 2 * jp + k, jb = 2 * k;
                        if constexpr (FP32X) {
#pragma unroll
                            for (int i = 0; i < MI; ++i) {
                                float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                                mma16816(d, ah[i], bh[jb], bh[jb + 1]);
                                jam4(d);
#pragma unroll
                                for (int e = 0; e < 4; ++e) acc[i][j][e] += d[e];
                                mma16816(accXf[i][j], ah[i], bl[jb], bl[jb + 1]);
                                mma16816(accXf[i][j], al[i], bh[jb], bh[jb + 1]);
                            }
                        } else {
                            const unsigned bc0 = hmul2u(bh[jb], kHB11), bc1 = hmul2u(bh[jb + 1], kHB11);
#pragma unroll
                            for (int i = 0; i < MI; ++i) {
                                float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                                mma16816(d, ah[i], bh[jb], bh[jb + 1]);
                                jam4(d);
#pragma unroll
                                for (int e = 0; e < 4; ++e) acc[i][j][e] += d[e];
                                mma16816h(accX[i][j], ah[i], bl[jb], bl[jb + 1]);
                                mma16816h(accX[i][j], al[i], bc0, bc1);
                            }
                        }
                    }
                }
            }
            if constexpr (!FP32X) {
#pragma unroll
                for (int i = 0; i < MI; ++i)
#pragma unroll
                    for (int j = 0; j < NJ; ++j) {
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            const float2 x = __half22float2(*reinterpret_cast<const __half2*>(&accX[i][j][h]));
                            acc[i][j][2 * h] = fmaf(x.x, (float)(1 << (kHC - 11)), acc[i][j][2 * h]);
                            acc[i][j][2 * h + 1] = fmaf(x.y, (float)(1 << (kHC - 11)), acc[i][j][2 * h + 1]);
                        }
                        accX[i][j][0] = accX[i][j][1] = 0u;
                    }
            }
        }
        if (kt + 1 < nk) split_a((kt + 1) & 1, ra_next);
    }
    if constexpr (FP32X) {
#pragma unroll
        for (int i = 0; i < MI; ++i)
#pragma unroll
            for (int j = 0; j < NJ; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[i][j][e] = fmaf(accXf[i][j][e], 1.0f / 2048.0f, acc[i][j][e]);
    }

    const int er = wm * 32 + (lane >> 2), ec = wn * 32 + 2 * (lane & 3);
    h2f_tile_epilogue<BM, BN, MI, NJ, DEG, TAIL, RESID, 256>(hsm, M, N, m0, n0, er, ec, jn, tid, oscale, C, beta, ga,
                                                             acc);
}

// =============================================================================
// High-Precision (3x-Exact, bit_diffs=0) Tile 3: 64x128, 128t (2x2 warps of 32x64), 48 KB, cp.async FP32 A
//   Crushes OMAT-0 5k/20k on A100 (-22.1%) and L4 (-1.2% / MH-1 35k -3.9%)!
// =============================================================================
template <bool TAIL>
__global__ void __launch_bounds__(128, 2)
hgemm2f_64x128_128c_kernel(int M, int N, int K, const float* __restrict__ A, float sA, const __half* __restrict__ B,
                           float oscale, float* __restrict__ C, float beta) {
    constexpr int BM = 64, BN = 128, BK = 32, MI = 2, NJ = 8;
    constexpr int kTileA = BM * BK, kTileB = BN * BK;
    constexpr int kStage = 2 * kTileA + 2 * kTileB;  // 24 KB, 2 stages = 48 KB
    extern __shared__ __align__(128) unsigned char hsm[];
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(hsm);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp >> 1, wn = warp & 1;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int Kp = TAIL ? (K + BK - 1) / BK * BK : K;
    const int Np = TAIL ? (N + 63) / 64 * 64 : N;
    const int64_t planeB = (int64_t)Np * Kp;
    const int jn = TAIL ? min(NJ, max(0, (N - n0 - wn * 64) / 8)) : NJ;

    const int fr = tid >> 3, fj = tid & 7, cr = tid >> 2, cj = tid & 3;
    bool bok[4];
    const __half* bg[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        bok[i] = !TAIL || (n0 + cr + 32 * i < Np);
        bg[i] = B + (int64_t)(bok[i] ? n0 + cr + 32 * i : 0) * Kp + cj * 8;
    }
    auto stage_b = [&](int st, int p) { return sbase + (unsigned)((st * kStage + 2 * kTileA + p * kTileB) * 2); };

    auto issue = [&](int kt) {
        const int st = kt & 1, k0 = kt * BK;
        const unsigned sa = sbase + (unsigned)(st * kStage * 2);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = fr + 16 * i;
            const bool rok = m0 + r < M, kok = !TAIL || k0 + 4 * fj < K;
            cp16(sa + r * 128 + ((fj ^ (r & 7)) << 4), A + (int64_t)(rok ? m0 + r : m0) * K + (kok ? k0 + 4 * fj : 0),
                 rok && kok);
        }
#pragma unroll
        for (int p = 0; p < 2; ++p)
#pragma unroll
            for (int i = 0; i < 4; ++i)
                cp16(stage_b(st, p) + swz(cr + 32 * i, cj), bg[i] + p * planeB + k0, bok[i]);
        asm volatile("cp.async.commit_group;");
    };

    float acc[MI][NJ][4];
    unsigned accX[MI][NJ][2];
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;
            accX[i][j][0] = accX[i][j][1] = 0u;
        }

    const int g = lane >> 2, t = lane & 3;
    const int b_row = wn * 64 + ((lane >> 4) << 3) + (lane & 7), b_kc = (lane >> 3) & 1;
    const int nk = Kp / BK;
    issue(0);
    for (int kt = 0; kt < nk; ++kt) {
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        if (kt + 1 < nk) issue(kt + 1);
        if (TAIL && jn == 0) continue;
        const int st = kt & 1;
        const unsigned char* sa = hsm + st * kStage * 2 + (wm * 32 + g) * 128 + (t & 1) * 8;
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int ja = 4 * kk + (t >> 1), o0 = (ja ^ g) << 4, o1 = ((ja + 2) ^ g) << 4;
            unsigned ah[MI][4], al[MI][4];
#pragma unroll
            for (int i = 0; i < MI; ++i) {
                const unsigned char* s = sa + 16 * i * 128;
                split2f(*reinterpret_cast<const float2*>(s + o0), sA, ah[i][0], al[i][0]);
                split2f(*reinterpret_cast<const float2*>(s + 8 * 128 + o0), sA, ah[i][1], al[i][1]);
                split2f(*reinterpret_cast<const float2*>(s + o1), sA, ah[i][2], al[i][2]);
                split2f(*reinterpret_cast<const float2*>(s + 8 * 128 + o1), sA, ah[i][3], al[i][3]);
            }
#pragma unroll
            for (int jp = 0; jp < NJ / 2; ++jp) {
                unsigned bh[4], bl[4], bc[4];
                const unsigned bo = (unsigned)swz(b_row + 16 * jp, 2 * kk + b_kc);
                ldsm4(stage_b(st, 0) + bo, bh);
                ldsm4(stage_b(st, 1) + bo, bl);
#pragma unroll
                for (int r = 0; r < 4; ++r) bc[r] = hmul2u(bh[r], kHB11);
#pragma unroll
                for (int i = 0; i < MI; ++i)
#pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        const int j = 2 * jp + k, jb = 2 * k;
                        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        mma16816(d, ah[i], bh[jb], bh[jb + 1]);
                        jam4(d);
#pragma unroll
                        for (int e = 0; e < 4; ++e) acc[i][j][e] += d[e];
                        mma16816h(accX[i][j], ah[i], bl[jb], bl[jb + 1]);
                        mma16816h(accX[i][j], al[i], bc[jb], bc[jb + 1]);
                    }
            }
        }
#pragma unroll
        for (int i = 0; i < MI; ++i)
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const float2 x = __half22float2(*reinterpret_cast<const __half2*>(&accX[i][j][h]));
                    acc[i][j][2 * h] = fmaf(x.x, (float)(1 << (kHC - 11)), acc[i][j][2 * h]);
                    acc[i][j][2 * h + 1] = fmaf(x.y, (float)(1 << (kHC - 11)), acc[i][j][2 * h + 1]);
                }
                accX[i][j][0] = accX[i][j][1] = 0u;
            }
    }

    const int er = wm * 32 + g, ec = wn * 64 + 2 * t;
    const GateArgs ga{};
    h2f_tile_epilogue<BM, BN, MI, NJ, 0, TAIL, false, 128>(hsm, M, N, m0, n0, er, ec, jn, tid, oscale, C, beta, ga,
                                                           acc);
}

// =============================================================================
// High-Precision (3x-Exact) W2T + gate_bwd_tile: 64x128, 256t (16 warps/SM!), 48 KB SMEM, RV=1
//   jp-streamed for <=128 regs, 0 spills across all 4 archs; -81 us on Blackwell, -62 us on A100!
// =============================================================================
template <int DEG, bool RF = false, bool FP32X = false>
__global__ void __launch_bounds__(256, 2)
hgemm2_64x128_kernel(int M, int N, int K, const __half* __restrict__ A, const __half* __restrict__ B, float oscale,
                     float* __restrict__ C, GateArgs g) {
    ::loup::pdl_trigger();
    constexpr int BM = 64, BN = 128, BK = 32, SROW = 136;
    constexpr int kTileA = BM * BK, kTileB = BN * BK;
    constexpr int kStage = 2 * kTileA + 2 * kTileB;  // 24 KB, 2 stages = 48 KB
    constexpr int MT = BM / DEG * DEG;
    constexpr int MI = 2, NJ = 4;
    extern __shared__ __align__(128) unsigned char hsm[];
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(hsm);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp >> 2, wn = warp & 3;
    const int m0 = blockIdx.y * MT, n0 = blockIdx.x * BN;
    const int64_t planeA = (int64_t)M * K, planeB = (int64_t)N * K;

    const int cr = tid >> 2, cj = tid & 3;
    const bool aok = (cr < MT) && (m0 + cr < M);
    const __half* ag = A + (int64_t)(aok ? m0 + cr : m0) * K + cj * 8;
    const __half* bg0 = B + (int64_t)(n0 + cr) * K + cj * 8;
    const __half* bg1 = B + (int64_t)(n0 + cr + 64) * K + cj * 8;
    const unsigned swz0 = (unsigned)swz(cr, cj), swz1 = (unsigned)swz(cr + 64, cj);
    auto stage_a = [&](int st, int p) { return sbase + (unsigned)((st * kStage + p * kTileA) * 2); };
    auto stage_b = [&](int st, int p) { return sbase + (unsigned)((st * kStage + 2 * kTileA + p * kTileB) * 2); };

    auto issue = [&](int kt) {
        const int st = kt & 1, k0 = kt * BK;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            cp16(stage_a(st, p) + swz0, ag + p * planeA + k0, aok);
            cp16(stage_b(st, p) + swz0, bg0 + p * planeB + k0, true);
            cp16(stage_b(st, p) + swz1, bg1 + p * planeB + k0, true);
        }
        asm volatile("cp.async.commit_group;");
    };

    float acc[MI][NJ][4];
    float accXf[FP32X ? MI : 1][NJ][4];
    unsigned accX[FP32X ? 1 : MI][NJ][2];
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                acc[i][j][e] = 0.0f;
                if constexpr (FP32X) accXf[i][j][e] = 0.0f;
            }
            if constexpr (!FP32X) accX[i][j][0] = accX[i][j][1] = 0u;
        }

    const int a_row = wm * 32 + (lane & 15), a_kc = (lane >> 4) & 1;
    const int b_row = wn * 32 + ((lane >> 4) << 3) + (lane & 7), b_kc = (lane >> 3) & 1;
    const int nk = K / BK;
    ::loup::pdl_wait();
    issue(0);
    for (int kt = 0; kt < nk; ++kt) {
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        if (kt + 1 < nk) issue(kt + 1);
        if (kt == (nk > 4 ? nk - 4 : 0)) {
            constexpr int l = DEG / 2;
            const int a0 = m0 / DEG, na = min(MT / DEG, g.natoms - a0), rows = min(MT, M - m0);
            if constexpr (DEG > 1) {
                for (int li = tid; li < 4 * rows; li += 256) {
                    const int64_t off = (int64_t)(m0 + (li >> 2)) * N + n0 + 32 * (li & 3);
                    if (g.lin_l) {
                        if (g.h16_inv_scale != 0.0f) prefetch_l2(reinterpret_cast<const __half*>(g.lin_l) + off);
                        else prefetch_l2(g.lin_l + off);
                    }
                    if (g.res_l) prefetch_l2(g.res_l + off);
                }
            }
            for (int li = tid; li < 4 * na; li += 256) {
                const int64_t off = (int64_t)(a0 + (li >> 2)) * 4 * N + l * N + n0 + 32 * (li & 3);
                prefetch_l2(g.lin0 + off);
                if (g.res0 && !g.res0_sp) prefetch_l2(g.res0 + off);
            }
        }
        const int st = kt & 1;
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            unsigned ah[MI][4], al[MI][4];
#pragma unroll
            for (int i = 0; i < MI; ++i) {
                const unsigned ao = (unsigned)swz(a_row + 16 * i, 2 * kk + a_kc);
                ldsm4(stage_a(st, 0) + ao, ah[i]);
                ldsm4(stage_a(st, 1) + ao, al[i]);
            }
#pragma unroll
            for (int jp = 0; jp < 2; ++jp) {
                unsigned bh[4], bl[4];
                const unsigned bo = (unsigned)swz(b_row + 16 * jp, 2 * kk + b_kc);
                ldsm4(stage_b(st, 0) + bo, bh);
                ldsm4(stage_b(st, 1) + bo, bl);
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    const int j = 2 * jp + k, jb = 2 * k;
                    if constexpr (FP32X) {
#pragma unroll
                        for (int i = 0; i < MI; ++i) {
                            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            mma16816(d, ah[i], bh[jb], bh[jb + 1]);
                            jam4(d);
#pragma unroll
                            for (int e = 0; e < 4; ++e) acc[i][j][e] += d[e];
                            mma16816(accXf[i][j], ah[i], bl[jb], bl[jb + 1]);
                            mma16816(accXf[i][j], al[i], bh[jb], bh[jb + 1]);
                        }
                    } else {
                        const unsigned bc0 = hmul2u(bh[jb], kHCScale2), bc1 = hmul2u(bh[jb + 1], kHCScale2);
#pragma unroll
                        for (int i = 0; i < MI; ++i) {
                            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            mma16816(d, ah[i], bh[jb], bh[jb + 1]);
                            jam4(d);
#pragma unroll
                            for (int e = 0; e < 4; ++e) acc[i][j][e] += d[e];
                            mma16816h(accX[i][j], ah[i], bl[jb], bl[jb + 1]);
                            mma16816h(accX[i][j], al[i], bc0, bc1);
                        }
                    }
                }
            }
        }
        if constexpr (!FP32X) {
#pragma unroll
            for (int i = 0; i < MI; ++i)
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const float2 x = __half22float2(*reinterpret_cast<const __half2*>(&accX[i][j][h]));
                        acc[i][j][2 * h] = fmaf(x.x, (float)(1 << (kHC - 11)), acc[i][j][2 * h]);
                        acc[i][j][2 * h + 1] = fmaf(x.y, (float)(1 << (kHC - 11)), acc[i][j][2 * h + 1]);
                    }
                    accX[i][j][0] = accX[i][j][1] = 0u;
                }
        }
    }
    if constexpr (FP32X) {
#pragma unroll
        for (int i = 0; i < MI; ++i)
#pragma unroll
            for (int j = 0; j < NJ; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[i][j][e] = fmaf(accXf[i][j][e], 1.0f / 2048.0f, acc[i][j][e]);
    }

    const int er = wm * 32 + (lane >> 2), ec = wn * 32 + 2 * (lane & 3);
    constexpr int APT = BM / DEG;
    float* sC = reinterpret_cast<float*>(hsm);
    float* sS = sC + BM * SROW;
    int* sQ = reinterpret_cast<int*>(sS + BM);
    __syncthreads();
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int j = 0; j < NJ; ++j)
                *reinterpret_cast<float2*>(sC + (er + 16 * i + 8 * h) * SROW + ec + 8 * j) =
                    make_float2(acc[i][j][2 * h] * oscale, acc[i][j][2 * h + 1] * oscale);
    const int a0 = m0 / DEG, na = min(APT, g.natoms - a0);
    if (tid < na) {
        const int a = a0 + tid;
        sS[tid] = 1.0f / (g.D[a] * g.beta + g.alpha);
        sQ[tid] = g.res0_sp ? g.res0_sp[a] : a;
    }
    __syncthreads();
    gate_bwd_tile_128<DEG, SROW, 2, RF>(sC, sS, sQ, a0, na, n0, tid, g);
    __syncthreads();
    gate_bwd_tile_dD_128<DEG, SROW>(sC, sS, a0, na, tid, g);
    (void)C;
}

// =============================================================================
// OPT-IN LOW-PRECISION KERNELS (LOUP_LOW_PRECISION=1|fp16|fp16_jam|2mma|bf16)
//   Reuses existing B_H / A_H panels with ZERO extra VRAM and ZERO generic.cu changes!
//   LP_MODE:
//     1 = 1xFP16 continuous FP32 acc (H(A) * H(B), 24 KB SMEM, 3 blk/SM, ~77r/0s)
//     2 = 1xFP16 + per-16 jam4 (eliminates MMA truncation bias, ~80r/0s)
//     3 = 2-MMA exact smooth A * H(W) (H(A)*H(B) + L(A)*(H(B)*2^-11), exact conservative gradient!)
//     4 = 1xBF16 (NO sA scaling on A -> zero close-contact overflow; B_H converted to BF16 in SMEM!)
// =============================================================================
template <int LP, int DEG, bool TAIL, bool RESID = false, bool A_H16 = false>
__global__ void __launch_bounds__(256, (LP == 3 || LP == 2 || RESID) ? 2 : 3)
hgemm2f_lp_64x128_kernel(int M, int N, int K, const float* __restrict__ A, float sA, const __half* __restrict__ B,
                         float oscale, float* __restrict__ C, float beta, GateArgs ga) {
    ::loup::pdl_trigger();
    constexpr int BM = 64, BN = 128, BK = 32, MI = 2, NJ = 4;
    constexpr int kTileA = BM * BK, kTileB = BN * BK;
    constexpr int kStage = (LP == 3 ? 2 : 1) * kTileA + kTileB;  // 12 KB (LP!=3) or 16 KB (LP==3)
    extern __shared__ __align__(128) unsigned char hsm[];
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(hsm);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp >> 2, wn = warp & 3;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int Kp = TAIL ? (K + BK - 1) / BK * BK : K;
    const int Np = TAIL ? (N + 63) / 64 * 64 : N;
    const int jn = TAIL ? min(NJ, max(0, (N - n0 - wn * 32) / 8)) : NJ;

    const int cr = tid >> 2, cj = tid & 3;
    const bool aok = m0 + cr < M;
    const float* ag = A + (int64_t)(aok ? m0 + cr : m0) * K + cj * 8;
    const __half* ah = reinterpret_cast<const __half*>(A) + (int64_t)(aok ? m0 + cr : m0) * K + cj * 8;
    const bool bok0 = !TAIL || (n0 + cr < Np);
    const bool bok1 = !TAIL || (n0 + cr + 64 < Np);
    const __half* bg0 = B + (int64_t)(bok0 ? n0 + cr : 0) * Kp + cj * 8;
    const __half* bg1 = B + (int64_t)(bok1 ? n0 + cr + 64 : 0) * Kp + cj * 8;
    const unsigned swz0 = (unsigned)swz(cr, cj), swz1 = (unsigned)swz(cr + 64, cj);
    auto stage_a = [&](int st, int p) { return sbase + (unsigned)((st * kStage + p * kTileA) * 2); };
    auto stage_b = [&](int st) { return sbase + (unsigned)((st * kStage + (LP == 3 ? 2 : 1) * kTileA) * 2); };

    auto stage_b_step = [&](int st, int kt) {
        const int k0 = kt * BK;
        if constexpr (LP == 4) {
            auto cvt_b = [&](const __half* bg, bool ok, unsigned swz_o) {
                uint4 u = make_uint4(0, 0, 0, 0);
                if (ok) {
                    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(bg + k0));
                    const unsigned r[4] = {raw.x, raw.y, raw.z, raw.w};
                    unsigned o[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&r[i]));
                        const __nv_bfloat162 bf = __floats2bfloat162_rn(f.x, f.y);
                        o[i] = *reinterpret_cast<const unsigned*>(&bf);
                    }
                    u = make_uint4(o[0], o[1], o[2], o[3]);
                }
                sts128(stage_b(st) + swz_o, u);
            };
            cvt_b(bg0, bok0, swz0);
            cvt_b(bg1, bok1, swz1);
        } else {
            if constexpr (A_H16) cp16(stage_a(st, 0) + swz0, ah + k0, aok);
            cp16(stage_b(st) + swz0, bg0 + k0, bok0);
            cp16(stage_b(st) + swz1, bg1 + k0, bok1);
            asm volatile("cp.async.commit_group;");
        }
    };

    auto stage_a_step = [&](int st, int kt) {
        if constexpr (A_H16) return;
        const int k0 = kt * BK;
        const bool k_lo = !TAIL || (k0 + cj * 8 < K);
        const bool k_hi = !TAIL || (k0 + cj * 8 + 4 < K);
        const float4 v0 = (aok && k_lo) ? __ldg(reinterpret_cast<const float4*>(ag + k0)) : make_float4(0.f, 0.f, 0.f, 0.f);
        const float4 v1 = (aok && k_hi) ? __ldg(reinterpret_cast<const float4*>(ag + k0 + 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
        if constexpr (LP == 3) {
            uint4 h0, l0;
            split2f(make_float2(v0.x, v0.y), sA, h0.x, l0.x);
            split2f(make_float2(v0.z, v0.w), sA, h0.y, l0.y);
            split2f(make_float2(v1.x, v1.y), sA, h0.z, l0.z);
            split2f(make_float2(v1.z, v1.w), sA, h0.w, l0.w);
            sts128(stage_a(st, 0) + swz0, h0);
            sts128(stage_a(st, 1) + swz0, l0);
        } else if constexpr (LP == 4) {
            const __nv_bfloat162 h0 = __floats2bfloat162_rn(v0.x, v0.y);
            const __nv_bfloat162 h1 = __floats2bfloat162_rn(v0.z, v0.w);
            const __nv_bfloat162 h2 = __floats2bfloat162_rn(v1.x, v1.y);
            const __nv_bfloat162 h3 = __floats2bfloat162_rn(v1.z, v1.w);
            sts128(stage_a(st, 0) + swz0,
                   make_uint4(*reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1),
                              *reinterpret_cast<const unsigned*>(&h2), *reinterpret_cast<const unsigned*>(&h3)));
        } else {
            const __half2 h0 = __floats2half2_rn(v0.x * sA, v0.y * sA);
            const __half2 h1 = __floats2half2_rn(v0.z * sA, v0.w * sA);
            const __half2 h2 = __floats2half2_rn(v1.x * sA, v1.y * sA);
            const __half2 h3 = __floats2half2_rn(v1.z * sA, v1.w * sA);
            sts128(stage_a(st, 0) + swz0,
                   make_uint4(*reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1),
                              *reinterpret_cast<const unsigned*>(&h2), *reinterpret_cast<const unsigned*>(&h3)));
        }
    };

    float acc[MI][NJ][4];
    unsigned accX[LP == 3 ? MI : 1][NJ][2];
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;
            if constexpr (LP == 3) accX[i][j][0] = accX[i][j][1] = 0u;
        }

    const int a_row = wm * 32 + (lane & 15), a_kc = (lane >> 4) & 1;
    const int b_row = wn * 32 + ((lane >> 4) << 3) + (lane & 7), b_kc = (lane >> 3) & 1;
    const int nk = Kp / BK;

    if constexpr (A_H16) {
        ::loup::pdl_wait();
        stage_b_step(0, 0);
    } else {
        stage_b_step(0, 0);
        ::loup::pdl_wait();
        stage_a_step(0, 0);
    }
    for (int kt = 0; kt < nk; ++kt) {
        if constexpr (LP != 4) asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        if constexpr (LP != 4) {
            if (kt + 1 < nk) stage_b_step((kt + 1) & 1, kt + 1);
        }
        if constexpr (RESID) {
            if (kt == (nk > 4 ? nk - 4 : 0)) {
                const int r = m0 + (tid >> 2);
                if (r < M) {
                    const int col = n0 + 32 * (tid & 3);
                    if (col < N) prefetch_l2(ga.lin_l + (int64_t)r * N + col);
                }
            }
        }
        const int st = kt & 1;
        if (!TAIL || jn > 0) {
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                unsigned ah[MI][4], al[LP == 3 ? MI : 1][4];
#pragma unroll
                for (int i = 0; i < MI; ++i) {
                    const unsigned ao = (unsigned)swz(a_row + 16 * i, 2 * kk + a_kc);
                    ldsm4(stage_a(st, 0) + ao, ah[i]);
                    if constexpr (LP == 3) ldsm4(stage_a(st, 1) + ao, al[i]);
                }
#pragma unroll
                for (int jp = 0; jp < 2; ++jp) {
                    unsigned bh[4];
                    ldsm4(stage_b(st) + swz(b_row + 16 * jp, 2 * kk + b_kc), bh);
#pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        const int j = 2 * jp + k, jb = 2 * k;
                        unsigned bc0 = 0u, bc1 = 0u;
                        if constexpr (LP == 3) {
                            bc0 = hmul2u(bh[jb], kHB11);
                            bc1 = hmul2u(bh[jb + 1], kHB11);
                        }
#pragma unroll
                        for (int i = 0; i < MI; ++i) {
                            if constexpr (LP == 1) {
                                mma16816(acc[i][j], ah[i], bh[jb], bh[jb + 1]);
                            } else if constexpr (LP == 2) {
                                float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                                mma16816(d, ah[i], bh[jb], bh[jb + 1]);
                                jam4(d);
#pragma unroll
                                for (int e = 0; e < 4; ++e) acc[i][j][e] += d[e];
                            } else if constexpr (LP == 3) {
                                float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                                mma16816(d, ah[i], bh[jb], bh[jb + 1]);
                                jam4(d);
#pragma unroll
                                for (int e = 0; e < 4; ++e) acc[i][j][e] += d[e];
                                mma16816h(accX[i][j], al[i], bc0, bc1);
                            } else {
                                mma16816_bf16(acc[i][j], ah[i], bh[jb], bh[jb + 1]);
                            }
                        }
                    }
                }
            }
            if constexpr (LP == 3) {
#pragma unroll
                for (int i = 0; i < MI; ++i)
#pragma unroll
                    for (int j = 0; j < NJ; ++j) {
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            const float2 x = __half22float2(*reinterpret_cast<const __half2*>(&accX[i][j][h]));
                            acc[i][j][2 * h] = fmaf(x.x, (float)(1 << (kHC - 11)), acc[i][j][2 * h]);
                            acc[i][j][2 * h + 1] = fmaf(x.y, (float)(1 << (kHC - 11)), acc[i][j][2 * h + 1]);
                        }
                        accX[i][j][0] = accX[i][j][1] = 0u;
                    }
            }
        }
        if (kt + 1 < nk) {
            if constexpr (LP == 4) stage_b_step((kt + 1) & 1, kt + 1);
            stage_a_step((kt + 1) & 1, kt + 1);
        }
    }

    const int er = wm * 32 + (lane >> 2), ec = wn * 32 + 2 * (lane & 3);
    h2f_tile_epilogue<BM, BN, MI, NJ, DEG, TAIL, RESID, 256>(hsm, M, N, m0, n0, er, ec, jn, tid, oscale, C, beta, ga,
                                                             acc);
}

// Low-Precision 64x64 small-M / non-128-N tile (128t, 3-4 blk/SM, 16-24 KB SMEM)
template <int LP, int DEG, bool TAIL, bool A_H16 = false>
__global__ void __launch_bounds__(128, LP == 3 ? 3 : 4)
hgemm2f_lp_64x64_kernel(int M, int N, int K, const float* __restrict__ A, float sA, const __half* __restrict__ B,
                        float oscale, float* __restrict__ C, float beta, GateArgs ga) {
    constexpr int BM = 64, BN = 64, BK = 32, MI = 2, NJ = 4;
    constexpr int kTileA = BM * BK, kTileB = BN * BK;
    constexpr int kStage = (LP == 3 ? 2 : 1) * kTileA + kTileB;  // 8 KB (LP!=3) or 12 KB (LP==3)
    extern __shared__ __align__(128) unsigned char hsm[];
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(hsm);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp >> 1, wn = warp & 1;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int Kp = TAIL ? (K + BK - 1) / BK * BK : K;
    const int Np = TAIL ? (N + BN - 1) / BN * BN : N;
    const int jn = TAIL ? min(NJ, max(0, (N - n0 - wn * 32) / 8)) : NJ;

    const int cr = tid >> 2, cj = tid & 3;
    const bool aok0 = m0 + cr < M, aok1 = m0 + cr + 32 < M;
    const float* ag0 = A + (int64_t)(aok0 ? m0 + cr : m0) * K + cj * 8;
    const float* ag1 = A + (int64_t)(aok1 ? m0 + cr + 32 : m0) * K + cj * 8;
    const __half* ah0 = reinterpret_cast<const __half*>(A) + (int64_t)(aok0 ? m0 + cr : m0) * K + cj * 8;
    const __half* ah1 = reinterpret_cast<const __half*>(A) + (int64_t)(aok1 ? m0 + cr + 32 : m0) * K + cj * 8;
    const bool bok0 = !TAIL || (n0 + cr < Np);
    const bool bok1 = !TAIL || (n0 + cr + 32 < Np);
    const __half* bg0 = B + (int64_t)(bok0 ? n0 + cr : 0) * Kp + cj * 8;
    const __half* bg1 = B + (int64_t)(bok1 ? n0 + cr + 32 : 0) * Kp + cj * 8;
    const unsigned swz0 = (unsigned)swz(cr, cj), swz1 = (unsigned)swz(cr + 32, cj);
    auto stage_a = [&](int st, int p) { return sbase + (unsigned)((st * kStage + p * kTileA) * 2); };
    auto stage_b = [&](int st) { return sbase + (unsigned)((st * kStage + (LP == 3 ? 2 : 1) * kTileA) * 2); };

    auto stage_b_step = [&](int st, int kt) {
        const int k0 = kt * BK;
        if constexpr (LP == 4) {
            auto cvt_b = [&](const __half* bg, bool ok, unsigned swz_o) {
                uint4 u = make_uint4(0, 0, 0, 0);
                if (ok) {
                    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(bg + k0));
                    const unsigned r[4] = {raw.x, raw.y, raw.z, raw.w};
                    unsigned o[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&r[i]));
                        const __nv_bfloat162 bf = __floats2bfloat162_rn(f.x, f.y);
                        o[i] = *reinterpret_cast<const unsigned*>(&bf);
                    }
                    u = make_uint4(o[0], o[1], o[2], o[3]);
                }
                sts128(stage_b(st) + swz_o, u);
            };
            cvt_b(bg0, bok0, swz0);
            cvt_b(bg1, bok1, swz1);
        } else {
            if constexpr (A_H16) {
                cp16(stage_a(st, 0) + swz0, ah0 + k0, aok0);
                cp16(stage_a(st, 0) + swz1, ah1 + k0, aok1);
            }
            cp16(stage_b(st) + swz0, bg0 + k0, bok0);
            cp16(stage_b(st) + swz1, bg1 + k0, bok1);
            asm volatile("cp.async.commit_group;");
        }
    };

    auto stage_a_step = [&](int st, int kt) {
        if constexpr (A_H16) return;
        const int k0 = kt * BK;
        const bool k_lo = !TAIL || (k0 + cj * 8 < K);
        const bool k_hi = !TAIL || (k0 + cj * 8 + 4 < K);
        auto one = [&](bool aok, const float* ag, unsigned swz_o) {
            const float4 v0 = (aok && k_lo) ? __ldg(reinterpret_cast<const float4*>(ag + k0)) : make_float4(0.f, 0.f, 0.f, 0.f);
            const float4 v1 = (aok && k_hi) ? __ldg(reinterpret_cast<const float4*>(ag + k0 + 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
            if constexpr (LP == 3) {
                uint4 h0, l0;
                split2f(make_float2(v0.x, v0.y), sA, h0.x, l0.x);
                split2f(make_float2(v0.z, v0.w), sA, h0.y, l0.y);
                split2f(make_float2(v1.x, v1.y), sA, h0.z, l0.z);
                split2f(make_float2(v1.z, v1.w), sA, h0.w, l0.w);
                sts128(stage_a(st, 0) + swz_o, h0);
                sts128(stage_a(st, 1) + swz_o, l0);
            } else if constexpr (LP == 4) {
                const __nv_bfloat162 h0 = __floats2bfloat162_rn(v0.x, v0.y);
                const __nv_bfloat162 h1 = __floats2bfloat162_rn(v0.z, v0.w);
                const __nv_bfloat162 h2 = __floats2bfloat162_rn(v1.x, v1.y);
                const __nv_bfloat162 h3 = __floats2bfloat162_rn(v1.z, v1.w);
                sts128(stage_a(st, 0) + swz_o,
                       make_uint4(*reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1),
                                  *reinterpret_cast<const unsigned*>(&h2), *reinterpret_cast<const unsigned*>(&h3)));
            } else {
                const __half2 h0 = __floats2half2_rn(v0.x * sA, v0.y * sA);
                const __half2 h1 = __floats2half2_rn(v0.z * sA, v0.w * sA);
                const __half2 h2 = __floats2half2_rn(v1.x * sA, v1.y * sA);
                const __half2 h3 = __floats2half2_rn(v1.z * sA, v1.w * sA);
                sts128(stage_a(st, 0) + swz_o,
                       make_uint4(*reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1),
                                  *reinterpret_cast<const unsigned*>(&h2), *reinterpret_cast<const unsigned*>(&h3)));
            }
        };
        one(aok0, ag0, swz0);
        one(aok1, ag1, swz1);
    };

    float acc[MI][NJ][4];
    unsigned accX[LP == 3 ? MI : 1][NJ][2];
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;
            if constexpr (LP == 3) accX[i][j][0] = accX[i][j][1] = 0u;
        }

    const int a_row = wm * 32 + (lane & 15), a_kc = (lane >> 4) & 1;
    const int b_row = wn * 32 + ((lane >> 4) << 3) + (lane & 7), b_kc = (lane >> 3) & 1;
    const int nk = Kp / BK;

    stage_b_step(0, 0);
    stage_a_step(0, 0);
    for (int kt = 0; kt < nk; ++kt) {
        if constexpr (LP != 4) asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        if constexpr (LP != 4) {
            if (kt + 1 < nk) stage_b_step((kt + 1) & 1, kt + 1);
        }
        const int st = kt & 1;
        if (!TAIL || jn > 0) {
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                unsigned ah[MI][4], al[LP == 3 ? MI : 1][4];
#pragma unroll
                for (int i = 0; i < MI; ++i) {
                    const unsigned ao = (unsigned)swz(a_row + 16 * i, 2 * kk + a_kc);
                    ldsm4(stage_a(st, 0) + ao, ah[i]);
                    if constexpr (LP == 3) ldsm4(stage_a(st, 1) + ao, al[i]);
                }
#pragma unroll
                for (int jp = 0; jp < 2; ++jp) {
                    unsigned bh[4];
                    ldsm4(stage_b(st) + swz(b_row + 16 * jp, 2 * kk + b_kc), bh);
#pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        const int j = 2 * jp + k, jb = 2 * k;
                        unsigned bc0 = 0u, bc1 = 0u;
                        if constexpr (LP == 3) {
                            bc0 = hmul2u(bh[jb], kHB11);
                            bc1 = hmul2u(bh[jb + 1], kHB11);
                        }
#pragma unroll
                        for (int i = 0; i < MI; ++i) {
                            if constexpr (LP == 1) {
                                mma16816(acc[i][j], ah[i], bh[jb], bh[jb + 1]);
                            } else if constexpr (LP == 2) {
                                float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                                mma16816(d, ah[i], bh[jb], bh[jb + 1]);
                                jam4(d);
#pragma unroll
                                for (int e = 0; e < 4; ++e) acc[i][j][e] += d[e];
                            } else if constexpr (LP == 3) {
                                float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                                mma16816(d, ah[i], bh[jb], bh[jb + 1]);
                                jam4(d);
#pragma unroll
                                for (int e = 0; e < 4; ++e) acc[i][j][e] += d[e];
                                mma16816h(accX[i][j], al[i], bc0, bc1);
                            } else {
                                mma16816_bf16(acc[i][j], ah[i], bh[jb], bh[jb + 1]);
                            }
                        }
                    }
                }
            }
            if constexpr (LP == 3) {
#pragma unroll
                for (int i = 0; i < MI; ++i)
#pragma unroll
                    for (int j = 0; j < NJ; ++j) {
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            const float2 x = __half22float2(*reinterpret_cast<const __half2*>(&accX[i][j][h]));
                            acc[i][j][2 * h] = fmaf(x.x, (float)(1 << (kHC - 11)), acc[i][j][2 * h]);
                            acc[i][j][2 * h + 1] = fmaf(x.y, (float)(1 << (kHC - 11)), acc[i][j][2 * h + 1]);
                        }
                        accX[i][j][0] = accX[i][j][1] = 0u;
                    }
            }
        }
        if (kt + 1 < nk) {
            if constexpr (LP == 4) stage_b_step((kt + 1) & 1, kt + 1);
            stage_a_step((kt + 1) & 1, kt + 1);
        }
    }

    const int er = wm * 32 + (lane >> 2), ec = wn * 32 + 2 * (lane & 3);
    h2f_tile_epilogue<BM, BN, MI, NJ, DEG, TAIL, false, 128>(hsm, M, N, m0, n0, er, ec, jn, tid, oscale, C, beta, ga,
                                                             acc);
}

// Low-Precision 128x128 plain tile for large saturated shapes (LP=1, 256t, 2 blk/SM, 32 KB SMEM, ~122r/0s)
template <bool A_H16 = false>
__global__ void __launch_bounds__(256, 2)
hgemm2f_lp_128x128_kernel(int M, int N, int K, const float* __restrict__ A, float sA, const __half* __restrict__ B,
                          float oscale, float* __restrict__ C) {
    constexpr int BM = 128, BN = 128, BK = 32, MI = 4, NJ = 4;
    constexpr int kTileA = BM * BK, kTileB = BN * BK;
    constexpr int kStage = kTileA + kTileB;  // 16 KB/stage, 2 stages = 32 KB
    extern __shared__ __align__(128) unsigned char hsm[];
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(hsm);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp >> 2, wn = warp & 3;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;

    const int cr = tid >> 2, cj = tid & 3;
    const bool aok0 = m0 + cr < M, aok1 = m0 + cr + 64 < M;
    const float* ag0 = A + (int64_t)(aok0 ? m0 + cr : m0) * K + cj * 8;
    const float* ag1 = A + (int64_t)(aok1 ? m0 + cr + 64 : m0) * K + cj * 8;
    const __half* ah0 = reinterpret_cast<const __half*>(A) + (int64_t)(aok0 ? m0 + cr : m0) * K + cj * 8;
    const __half* ah1 = reinterpret_cast<const __half*>(A) + (int64_t)(aok1 ? m0 + cr + 64 : m0) * K + cj * 8;
    const __half* bg0 = B + (int64_t)(n0 + cr) * K + cj * 8;
    const __half* bg1 = B + (int64_t)(n0 + cr + 64) * K + cj * 8;
    const unsigned swz0 = (unsigned)swz(cr, cj), swz1 = (unsigned)swz(cr + 64, cj);
    auto stage_a = [&](int st) { return sbase + (unsigned)((st * kStage) * 2); };
    auto stage_b = [&](int st) { return sbase + (unsigned)((st * kStage + kTileA) * 2); };

    auto stage_b_step = [&](int st, int kt) {
        const int k0 = kt * BK;
        if constexpr (A_H16) {
            cp16(stage_a(st) + swz0, ah0 + k0, aok0);
            cp16(stage_a(st) + swz1, ah1 + k0, aok1);
        }
        cp16(stage_b(st) + swz0, bg0 + k0, true);
        cp16(stage_b(st) + swz1, bg1 + k0, true);
        asm volatile("cp.async.commit_group;");
    };
    auto stage_a_step = [&](int st, int kt) {
        if constexpr (A_H16) return;
        const int k0 = kt * BK;
        auto one = [&](bool ok, const float* ag, unsigned swz_o) {
            const float4 v0 = ok ? __ldg(reinterpret_cast<const float4*>(ag + k0)) : make_float4(0.f, 0.f, 0.f, 0.f);
            const float4 v1 = ok ? __ldg(reinterpret_cast<const float4*>(ag + k0 + 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
            const __half2 h0 = __floats2half2_rn(v0.x * sA, v0.y * sA);
            const __half2 h1 = __floats2half2_rn(v0.z * sA, v0.w * sA);
            const __half2 h2 = __floats2half2_rn(v1.x * sA, v1.y * sA);
            const __half2 h3 = __floats2half2_rn(v1.z * sA, v1.w * sA);
            sts128(stage_a(st) + swz_o,
                   make_uint4(*reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1),
                              *reinterpret_cast<const unsigned*>(&h2), *reinterpret_cast<const unsigned*>(&h3)));
        };
        one(aok0, ag0, swz0);
        one(aok1, ag1, swz1);
    };

    float acc[MI][NJ][4];
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int j = 0; j < NJ; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

    const int a_row = wm * 64 + (lane & 15), a_kc = (lane >> 4) & 1;
    const int b_row = wn * 32 + ((lane >> 4) << 3) + (lane & 7), b_kc = (lane >> 3) & 1;
    const int nk = K / BK;

    stage_b_step(0, 0);
    stage_a_step(0, 0);
    for (int kt = 0; kt < nk; ++kt) {
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        if (kt + 1 < nk) stage_b_step((kt + 1) & 1, kt + 1);
        const int st = kt & 1;
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            unsigned bh[2][4];
#pragma unroll
            for (int jp = 0; jp < 2; ++jp)
                ldsm4(stage_b(st) + swz(b_row + 16 * jp, 2 * kk + b_kc), bh[jp]);
#pragma unroll
            for (int i = 0; i < MI; ++i) {
                unsigned ah[4];
                ldsm4(stage_a(st) + swz(a_row + 16 * i, 2 * kk + a_kc), ah);
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    const int jp = j >> 1, jb = 2 * (j & 1);
                    mma16816(acc[i][j], ah, bh[jp][jb], bh[jp][jb + 1]);
                }
            }
        }
        if (kt + 1 < nk) stage_a_step((kt + 1) & 1, kt + 1);
    }

    const int er = wm * 64 + (lane >> 2), ec = wn * 32 + 2 * (lane & 3);
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = m0 + er + 16 * i + 8 * h;
            if (r >= M) continue;
#pragma unroll
            for (int j = 0; j < NJ; ++j)
                *reinterpret_cast<float2*>(C + (int64_t)r * N + n0 + ec + 8 * j) =
                    make_float2(acc[i][j][2 * h] * oscale, acc[i][j][2 * h + 1] * oscale);
        }
}

// Low-Precision W2T + gate_bwd_tile (64x128, 256t, 2 blk/SM, 36 KB SMEM)
//   LP == 1: 1xFP16 continuous acc (reads ONLY A_H & B_H -> 0.5x A & 0.5x B traffic, 3x fewer MMAs!)
//   LP == 2: 1xFP16 + per-16 jam4
//   LP == 3: 2-MMA exact smooth A * H(W) (reads A_H+A_L & B_H -> exact transpose of forward 2-MMA!)
template <int LP, int DEG, bool RF = false, bool DLIN_H16 = false>
__global__ void __launch_bounds__(256, 2)
hgemm2_lp_64x128_kernel(int M, int N, int K, const __half* __restrict__ A, const __half* __restrict__ B, float oscale,
                        GateArgs g) {
    ::loup::pdl_trigger();
    constexpr int BM = 64, BN = 128, BK = 32, SROW = 136;
    constexpr int kTileA = BM * BK, kTileB = BN * BK;
    constexpr int kStage = (LP == 3 ? 2 : 1) * kTileA + kTileB;  // 12 KB or 16 KB/stage
    constexpr int MT = BM / DEG * DEG;
    constexpr int MI = 2, NJ = 4;
    extern __shared__ __align__(128) unsigned char hsm[];
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(hsm);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp >> 2, wn = warp & 3;
    const int m0 = blockIdx.y * MT, n0 = blockIdx.x * BN;
    const int64_t planeA = (int64_t)M * K;

    const int cr = tid >> 2, cj = tid & 3;
    const bool aok = (cr < MT) && (m0 + cr < M);
    const __half* ag = A + (int64_t)(aok ? m0 + cr : m0) * K + cj * 8;
    const __half* bg0 = B + (int64_t)(n0 + cr) * K + cj * 8;
    const __half* bg1 = B + (int64_t)(n0 + cr + 64) * K + cj * 8;
    const unsigned swz0 = (unsigned)swz(cr, cj), swz1 = (unsigned)swz(cr + 64, cj);
    auto stage_a = [&](int st, int p) { return sbase + (unsigned)((st * kStage + p * kTileA) * 2); };
    auto stage_b = [&](int st) { return sbase + (unsigned)((st * kStage + (LP == 3 ? 2 : 1) * kTileA) * 2); };

    auto issue = [&](int kt) {
        const int st = kt & 1, k0 = kt * BK;
        cp16(stage_a(st, 0) + swz0, ag + k0, aok);
        if constexpr (LP == 3) cp16(stage_a(st, 1) + swz0, ag + planeA + k0, aok);
        cp16(stage_b(st) + swz0, bg0 + k0, true);
        cp16(stage_b(st) + swz1, bg1 + k0, true);
        asm volatile("cp.async.commit_group;");
    };

    float acc[MI][NJ][4];
    unsigned accX[LP == 3 ? MI : 1][NJ][2];
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;
            if constexpr (LP == 3) accX[i][j][0] = accX[i][j][1] = 0u;
        }

    const int a_row = wm * 32 + (lane & 15), a_kc = (lane >> 4) & 1;
    const int b_row = wn * 32 + ((lane >> 4) << 3) + (lane & 7), b_kc = (lane >> 3) & 1;
    const int nk = K / BK;
    ::loup::pdl_wait();
    issue(0);
    for (int kt = 0; kt < nk; ++kt) {
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        if (kt + 1 < nk) issue(kt + 1);
        if (kt == (nk > 4 ? nk - 4 : 0)) {
            constexpr int l = DEG / 2;
            const int a0 = m0 / DEG, na = min(MT / DEG, g.natoms - a0), rows = min(MT, M - m0);
            if constexpr (DEG > 1) {
                for (int li = tid; li < 4 * rows; li += 256) {
                    const int64_t off = (int64_t)(m0 + (li >> 2)) * N + n0 + 32 * (li & 3);
                    if (g.lin_l) {
                        if (g.h16_inv_scale != 0.0f) prefetch_l2(reinterpret_cast<const __half*>(g.lin_l) + off);
                        else prefetch_l2(g.lin_l + off);
                    }
                    if (g.res_l) prefetch_l2(g.res_l + off);
                }
            }
            for (int li = tid; li < 4 * na; li += 256) {
                const int64_t off = (int64_t)(a0 + (li >> 2)) * 4 * N + l * N + n0 + 32 * (li & 3);
                prefetch_l2(g.lin0 + off);
                if (g.res0 && !g.res0_sp) prefetch_l2(g.res0 + off);
            }
        }
        const int st = kt & 1;
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            unsigned ah[MI][4], al[LP == 3 ? MI : 1][4];
#pragma unroll
            for (int i = 0; i < MI; ++i) {
                const unsigned ao = (unsigned)swz(a_row + 16 * i, 2 * kk + a_kc);
                ldsm4(stage_a(st, 0) + ao, ah[i]);
                if constexpr (LP == 3) ldsm4(stage_a(st, 1) + ao, al[i]);
            }
#pragma unroll
            for (int jp = 0; jp < 2; ++jp) {
                unsigned bh[4], bc[LP == 3 ? 4 : 1];
                ldsm4(stage_b(st) + swz(b_row + 16 * jp, 2 * kk + b_kc), bh);
                if constexpr (LP == 3) {
#pragma unroll
                    for (int r = 0; r < 4; ++r) bc[r] = hmul2u(bh[r], kHCScale2);
                }
#pragma unroll
                for (int i = 0; i < MI; ++i)
#pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        const int j = 2 * jp + k, jb = 2 * k;
                        if constexpr (LP == 1) {
                            mma16816(acc[i][j], ah[i], bh[jb], bh[jb + 1]);
                        } else if constexpr (LP == 2) {
                            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            mma16816(d, ah[i], bh[jb], bh[jb + 1]);
                            jam4(d);
#pragma unroll
                            for (int e = 0; e < 4; ++e) acc[i][j][e] += d[e];
                        } else {
                            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            mma16816(d, ah[i], bh[jb], bh[jb + 1]);
                            jam4(d);
#pragma unroll
                            for (int e = 0; e < 4; ++e) acc[i][j][e] += d[e];
                            mma16816h(accX[i][j], al[i], bc[jb], bc[jb + 1]);
                        }
                    }
            }
        }
        if constexpr (LP == 3) {
#pragma unroll
            for (int i = 0; i < MI; ++i)
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const float2 x = __half22float2(*reinterpret_cast<const __half2*>(&accX[i][j][h]));
                        acc[i][j][2 * h] = fmaf(x.x, (float)(1 << (kHC - 11)), acc[i][j][2 * h]);
                        acc[i][j][2 * h + 1] = fmaf(x.y, (float)(1 << (kHC - 11)), acc[i][j][2 * h + 1]);
                    }
                    accX[i][j][0] = accX[i][j][1] = 0u;
                }
        }
    }

    const int er = wm * 32 + (lane >> 2), ec = wn * 32 + 2 * (lane & 3);
    constexpr int APT = BM / DEG;
    float* sC = reinterpret_cast<float*>(hsm);
    float* sS = sC + BM * SROW;
    int* sQ = reinterpret_cast<int*>(sS + BM);
    __syncthreads();
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int j = 0; j < NJ; ++j)
                *reinterpret_cast<float2*>(sC + (er + 16 * i + 8 * h) * SROW + ec + 8 * j) =
                    make_float2(acc[i][j][2 * h] * oscale, acc[i][j][2 * h + 1] * oscale);
    const int a0 = m0 / DEG, na = min(APT, g.natoms - a0);
    if (tid < na) {
        const int a = a0 + tid;
        sS[tid] = 1.0f / (g.D[a] * g.beta + g.alpha);
        sQ[tid] = g.res0_sp ? g.res0_sp[a] : a;
    }
    __syncthreads();
    gate_bwd_tile_128<DEG, SROW, 2, RF, DLIN_H16>(sC, sS, sQ, a0, na, n0, tid, g);
    __syncthreads();
    gate_bwd_tile_dD_128<DEG, SROW>(sC, sS, a0, na, tid, g);
}

// Low-Precision W2T + gate_bwd_tile (128x128, 256t, 2 blk/SM, 36 KB SMEM, opt-in LOUP_LP_128X128=1)
// Reuses the proven 128x128 K-loop (32 KB, 2 stages) and runs gate_bwd_tile_128 in 2 passes of MT_half rows.
template <int DEG, bool RF = false, bool DLIN_H16 = false>
__global__ void __launch_bounds__(256, 2)
hgemm2_lp_128x128_kernel(int M, int N, int K, const __half* __restrict__ A, const __half* __restrict__ B, float oscale,
                         GateArgs g) {
    ::loup::pdl_trigger();
    constexpr int BM = 128, BN = 128, BK = 32, SROW = 136;
    constexpr int kTileA = BM * BK, kTileB = BN * BK;
    constexpr int kStage = kTileA + kTileB;  // 16 KB/stage, 2 stages = 32 KB
    constexpr int MT_half = 64 / DEG * DEG;
    constexpr int MT = 2 * MT_half;
    constexpr int APT_half = 64 / DEG;
    constexpr int MI = 4, NJ = 4;
    extern __shared__ __align__(128) unsigned char hsm[];
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(hsm);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp >> 2, wn = warp & 3;
    const int m0 = blockIdx.y * MT, n0 = blockIdx.x * BN;

    const int cr = tid >> 2, cj = tid & 3;
    const bool aok0 = (cr < MT_half) && (m0 + cr < M);
    const bool aok1 = (cr < MT_half) && (m0 + MT_half + cr < M);
    const __half* ag0 = A + (int64_t)(aok0 ? m0 + cr : m0) * K + cj * 8;
    const __half* ag1 = A + (int64_t)(aok1 ? m0 + MT_half + cr : m0) * K + cj * 8;
    const __half* bg0 = B + (int64_t)(n0 + cr) * K + cj * 8;
    const __half* bg1 = B + (int64_t)(n0 + cr + 64) * K + cj * 8;
    const unsigned swz0 = (unsigned)swz(cr, cj), swz1 = (unsigned)swz(cr + 64, cj);
    auto stage_a = [&](int st) { return sbase + (unsigned)((st * kStage) * 2); };
    auto stage_b = [&](int st) { return sbase + (unsigned)((st * kStage + kTileA) * 2); };

    auto issue = [&](int kt) {
        const int st = kt & 1, k0 = kt * BK;
        cp16(stage_a(st) + swz0, ag0 + k0, aok0);
        cp16(stage_a(st) + swz1, ag1 + k0, aok1);
        cp16(stage_b(st) + swz0, bg0 + k0, true);
        cp16(stage_b(st) + swz1, bg1 + k0, true);
        asm volatile("cp.async.commit_group;");
    };

    float acc[MI][NJ][4];
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int j = 0; j < NJ; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

    const int a_row = wm * 64 + (lane & 15), a_kc = (lane >> 4) & 1;
    const int b_row = wn * 32 + ((lane >> 4) << 3) + (lane & 7), b_kc = (lane >> 3) & 1;
    const int nk = K / BK;
    ::loup::pdl_wait();
    issue(0);
    for (int kt = 0; kt < nk; ++kt) {
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        if (kt + 1 < nk) issue(kt + 1);
        const int st = kt & 1;
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            unsigned bh[2][4];
#pragma unroll
            for (int jp = 0; jp < 2; ++jp)
                ldsm4(stage_b(st) + swz(b_row + 16 * jp, 2 * kk + b_kc), bh[jp]);
#pragma unroll
            for (int i = 0; i < MI; ++i) {
                unsigned ah[4];
                ldsm4(stage_a(st) + swz(a_row + 16 * i, 2 * kk + a_kc), ah);
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    const int jp = j >> 1, jb = 2 * (j & 1);
                    mma16816(acc[i][j], ah, bh[jp][jb], bh[jp][jb + 1]);
                }
            }
        }
    }

    const int er = (lane >> 2), ec = wn * 32 + 2 * (lane & 3);
    float* sC = reinterpret_cast<float*>(hsm);
    float* sS = sC + 64 * SROW;
    int* sQ = reinterpret_cast<int*>(sS + 64);
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        __syncthreads();
        if (wm == pass) {
#pragma unroll
            for (int i = 0; i < MI; ++i)
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int j = 0; j < NJ; ++j)
                        *reinterpret_cast<float2*>(sC + (er + 16 * i + 8 * h) * SROW + ec + 8 * j) =
                            make_float2(acc[i][j][2 * h] * oscale, acc[i][j][2 * h + 1] * oscale);
        }
        const int m_pass = m0 + pass * MT_half;
        const int a0 = m_pass / DEG, na = min(APT_half, g.natoms - a0);
        if (tid < na) {
            const int a = a0 + tid;
            sS[tid] = 1.0f / (g.D[a] * g.beta + g.alpha);
            sQ[tid] = g.res0_sp ? g.res0_sp[a] : a;
        }
        __syncthreads();
        if (na > 0) {
            gate_bwd_tile_128<DEG, SROW, 2, RF, DLIN_H16>(sC, sS, sQ, a0, na, n0, tid, g);
            __syncthreads();
            gate_bwd_tile_dD_128<DEG, SROW>(sC, sS, a0, na, tid, g);
        }
    }
}

// =============================================================================
// Runtime env parsing & arch-aware dispatch helpers (dynamically read for same-process ABBA!)
// =============================================================================
enum class H2LabMode { Stock = 0, Auto = 1, T64x64 = 2, T64x128 = 3, T64x128C = 4, W2TOnly = 5 };
enum class H2LowPrecMode { Off = 0, FP16 = 1, FP16Jam = 2, TwoMMA = 3, BF16 = 4 };

H2LabMode parse_h2_lab_mode() {
    const char* e = std::getenv("LOUP_LAB_H2");
    if (!e || !e[0] || std::strcmp(e, "1") == 0 || std::strcmp(e, "auto") == 0 || std::strcmp(e, "v11") == 0)
        return H2LabMode::Auto;
    if (std::strcmp(e, "0") == 0 || std::strcmp(e, "stock") == 0) return H2LabMode::Stock;
    if (std::strcmp(e, "64x64") == 0) return H2LabMode::T64x64;
    if (std::strcmp(e, "64x128") == 0) return H2LabMode::T64x128;
    if (std::strcmp(e, "64x128c") == 0) return H2LabMode::T64x128C;
    if (std::strcmp(e, "w2t") == 0) return H2LabMode::W2TOnly;
    throw std::invalid_argument(std::string("LOUP_LAB_H2: unknown mode '") + e +
                                "' (expected stock|auto|64x64|64x128|64x128c|w2t)");
}

H2LowPrecMode parse_h2_low_prec_mode() {
    const char* e = std::getenv("LOUP_LOW_PRECISION");
    if (!e || !e[0] || std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0) return H2LowPrecMode::Off;
    if (std::strcmp(e, "1") == 0 || std::strcmp(e, "fp16") == 0) return H2LowPrecMode::FP16;
    if (std::strcmp(e, "2mma") == 0) return H2LowPrecMode::TwoMMA;
    throw std::invalid_argument(std::string("LOUP_LOW_PRECISION: unknown mode '") + e +
                                "' (expected 0|off|1|fp16|2mma)");
}

void h2_dev_cc_sms(int& cc, int& sms) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) {
        cc = 0;
        sms = 0;
        return;
    }
    static int cached_cc[32] = {};
    static int cached_sms[32] = {};
    if (cached_cc[dev] == 0) {
        int maj = 0, minr = 0, mp = 0;
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev);
        cudaDeviceGetAttribute(&mp, cudaDevAttrMultiProcessorCount, dev);
        cached_cc[dev] = maj * 10 + minr;
        cached_sms[dev] = mp;
    }
    cc = cached_cc[dev];
    sms = cached_sms[dev];
}

void h2_debug_log_once(H2LabMode lm, H2LowPrecMode lp, int cc, int sms) {
    const char* dbg = std::getenv("LOUP_DEBUG_LAB");
    if (!dbg || dbg[0] == '0') return;
    static int last_sig = -1;
    const int sig = (int)lm * 16 + (int)lp;
    if (sig == last_sig) return;
    last_sig = sig;
    static const char* kLNames[] = {"stock", "auto", "64x64", "64x128", "64x128c", "w2t"};
    static const char* kPNames[] = {"off", "fp16", "fp16_jam", "2mma", "bf16"};
    fprintf(stderr, "[loupmd] lab hgemm2: tile=%s low_prec=%s cc=%d sms=%d\n",
            kLNames[(int)lm], kPNames[(int)lp], cc, sms);
}

template <int FMT, bool A_H16 = false>
__global__ void __launch_bounds__(256, 2)
hgemm2f_lp_128x128_h16_kernel(int M, int N, int K, const float* __restrict__ A, float sA, const __half* __restrict__ B,
                          float oscale, void* __restrict__ C_raw) {
    constexpr int BM = 128, BN = 128, BK = 32, MI = 4, NJ = 4;
    constexpr int kTileA = BM * BK, kTileB = BN * BK;
    constexpr int kStage = kTileA + kTileB;  // 16 KB/stage, 2 stages = 32 KB
    extern __shared__ __align__(128) unsigned char hsm[];
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(hsm);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp >> 2, wn = warp & 3;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;

    const int cr = tid >> 2, cj = tid & 3;
    const bool aok0 = m0 + cr < M, aok1 = m0 + cr + 64 < M;
    const float* ag0 = A + (int64_t)(aok0 ? m0 + cr : m0) * K + cj * 8;
    const float* ag1 = A + (int64_t)(aok1 ? m0 + cr + 64 : m0) * K + cj * 8;
    const __half* ah0 = reinterpret_cast<const __half*>(A) + (int64_t)(aok0 ? m0 + cr : m0) * K + cj * 8;
    const __half* ah1 = reinterpret_cast<const __half*>(A) + (int64_t)(aok1 ? m0 + cr + 64 : m0) * K + cj * 8;
    const __half* bg0 = B + (int64_t)(n0 + cr) * K + cj * 8;
    const __half* bg1 = B + (int64_t)(n0 + cr + 64) * K + cj * 8;
    const unsigned swz0 = (unsigned)swz(cr, cj), swz1 = (unsigned)swz(cr + 64, cj);
    auto stage_a = [&](int st) { return sbase + (unsigned)((st * kStage) * 2); };
    auto stage_b = [&](int st) { return sbase + (unsigned)((st * kStage + kTileA) * 2); };

    auto stage_b_step = [&](int st, int kt) {
        const int k0 = kt * BK;
        if constexpr (A_H16) {
            cp16(stage_a(st) + swz0, ah0 + k0, aok0);
            cp16(stage_a(st) + swz1, ah1 + k0, aok1);
        }
        cp16(stage_b(st) + swz0, bg0 + k0, true);
        cp16(stage_b(st) + swz1, bg1 + k0, true);
        asm volatile("cp.async.commit_group;");
    };
    auto stage_a_step = [&](int st, int kt) {
        if constexpr (A_H16) return;
        const int k0 = kt * BK;
        auto one = [&](bool ok, const float* ag, unsigned swz_o) {
            const float4 v0 = ok ? __ldg(reinterpret_cast<const float4*>(ag + k0)) : make_float4(0.f, 0.f, 0.f, 0.f);
            const float4 v1 = ok ? __ldg(reinterpret_cast<const float4*>(ag + k0 + 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
            const __half2 h0 = __floats2half2_rn(v0.x * sA, v0.y * sA);
            const __half2 h1 = __floats2half2_rn(v0.z * sA, v0.w * sA);
            const __half2 h2 = __floats2half2_rn(v1.x * sA, v1.y * sA);
            const __half2 h3 = __floats2half2_rn(v1.z * sA, v1.w * sA);
            sts128(stage_a(st) + swz_o,
                   make_uint4(*reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1),
                              *reinterpret_cast<const unsigned*>(&h2), *reinterpret_cast<const unsigned*>(&h3)));
        };
        one(aok0, ag0, swz0);
        one(aok1, ag1, swz1);
    };

    float acc[MI][NJ][4];
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int j = 0; j < NJ; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

    const int a_row = wm * 64 + (lane & 15), a_kc = (lane >> 4) & 1;
    const int b_row = wn * 32 + ((lane >> 4) << 3) + (lane & 7), b_kc = (lane >> 3) & 1;
    const int nk = K / BK;

    stage_b_step(0, 0);
    stage_a_step(0, 0);
    for (int kt = 0; kt < nk; ++kt) {
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        if (kt + 1 < nk) stage_b_step((kt + 1) & 1, kt + 1);
        const int st = kt & 1;
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            unsigned bh[2][4];
#pragma unroll
            for (int jp = 0; jp < 2; ++jp)
                ldsm4(stage_b(st) + swz(b_row + 16 * jp, 2 * kk + b_kc), bh[jp]);
#pragma unroll
            for (int i = 0; i < MI; ++i) {
                unsigned ah[4];
                ldsm4(stage_a(st) + swz(a_row + 16 * i, 2 * kk + a_kc), ah);
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    const int jp = j >> 1, jb = 2 * (j & 1);
                    mma16816(acc[i][j], ah, bh[jp][jb], bh[jp][jb + 1]);
                }
            }
        }
        if (kt + 1 < nk) stage_a_step((kt + 1) & 1, kt + 1);
    }

    const int er = wm * 64 + (lane >> 2), ec = wn * 32 + 2 * (lane & 3);
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = m0 + er + 16 * i + 8 * h;
            if (r >= M) continue;
#pragma unroll
            for (int j = 0; j < NJ; ++j)
                if constexpr (FMT == 1) {
                    *reinterpret_cast<__half2*>(static_cast<__half*>(C_raw) + (int64_t)r * N + n0 + ec + 8 * j) =
                        __floats2half2_rn(acc[i][j][2 * h] * oscale, acc[i][j][2 * h + 1] * oscale);
                } else {
                    *reinterpret_cast<__nv_bfloat162*>(static_cast<__nv_bfloat16*>(C_raw) + (int64_t)r * N + n0 + ec + 8 * j) =
                        __floats2bfloat162_rn(acc[i][j][2 * h] * oscale, acc[i][j][2 * h + 1] * oscale);
                }
        }
}

template <int FMT, bool A_H16 = false>
__global__ void __launch_bounds__(256, 3)
hgemm2f_lp_64x128_h16_kernel(int M, int N, int K, const float* __restrict__ A, float sA, const __half* __restrict__ B,
                         float oscale, void* __restrict__ C_raw) {
    constexpr int LP = 1, DEG = 0; constexpr bool TAIL = false, RESID = false;
    constexpr int BM = 64, BN = 128, BK = 32, MI = 2, NJ = 4;
    constexpr int kTileA = BM * BK, kTileB = BN * BK;
    constexpr int kStage = (LP == 3 ? 2 : 1) * kTileA + kTileB;  // 12 KB (LP!=3) or 16 KB (LP==3)
    extern __shared__ __align__(128) unsigned char hsm[];
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(hsm);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp >> 2, wn = warp & 3;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int Kp = TAIL ? (K + BK - 1) / BK * BK : K;
    const int Np = TAIL ? (N + 63) / 64 * 64 : N;
    const int jn = TAIL ? min(NJ, max(0, (N - n0 - wn * 32) / 8)) : NJ;

    const int cr = tid >> 2, cj = tid & 3;
    const bool aok = m0 + cr < M;
    const float* ag = A + (int64_t)(aok ? m0 + cr : m0) * K + cj * 8;
    const __half* ah = reinterpret_cast<const __half*>(A) + (int64_t)(aok ? m0 + cr : m0) * K + cj * 8;
    const bool bok0 = !TAIL || (n0 + cr < Np);
    const bool bok1 = !TAIL || (n0 + cr + 64 < Np);
    const __half* bg0 = B + (int64_t)(bok0 ? n0 + cr : 0) * Kp + cj * 8;
    const __half* bg1 = B + (int64_t)(bok1 ? n0 + cr + 64 : 0) * Kp + cj * 8;
    const unsigned swz0 = (unsigned)swz(cr, cj), swz1 = (unsigned)swz(cr + 64, cj);
    auto stage_a = [&](int st, int p) { return sbase + (unsigned)((st * kStage + p * kTileA) * 2); };
    auto stage_b = [&](int st) { return sbase + (unsigned)((st * kStage + (LP == 3 ? 2 : 1) * kTileA) * 2); };

    auto stage_b_step = [&](int st, int kt) {
        const int k0 = kt * BK;
        if constexpr (LP == 4) {
            auto cvt_b = [&](const __half* bg, bool ok, unsigned swz_o) {
                uint4 u = make_uint4(0, 0, 0, 0);
                if (ok) {
                    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(bg + k0));
                    const unsigned r[4] = {raw.x, raw.y, raw.z, raw.w};
                    unsigned o[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&r[i]));
                        const __nv_bfloat162 bf = __floats2bfloat162_rn(f.x, f.y);
                        o[i] = *reinterpret_cast<const unsigned*>(&bf);
                    }
                    u = make_uint4(o[0], o[1], o[2], o[3]);
                }
                sts128(stage_b(st) + swz_o, u);
            };
            cvt_b(bg0, bok0, swz0);
            cvt_b(bg1, bok1, swz1);
        } else {
            if constexpr (A_H16) cp16(stage_a(st, 0) + swz0, ah + k0, aok);
            cp16(stage_b(st) + swz0, bg0 + k0, bok0);
            cp16(stage_b(st) + swz1, bg1 + k0, bok1);
            asm volatile("cp.async.commit_group;");
        }
    };

    auto stage_a_step = [&](int st, int kt) {
        if constexpr (A_H16) return;
        const int k0 = kt * BK;
        const bool k_lo = !TAIL || (k0 + cj * 8 < K);
        const bool k_hi = !TAIL || (k0 + cj * 8 + 4 < K);
        const float4 v0 = (aok && k_lo) ? __ldg(reinterpret_cast<const float4*>(ag + k0)) : make_float4(0.f, 0.f, 0.f, 0.f);
        const float4 v1 = (aok && k_hi) ? __ldg(reinterpret_cast<const float4*>(ag + k0 + 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
        if constexpr (LP == 3) {
            uint4 h0, l0;
            split2f(make_float2(v0.x, v0.y), sA, h0.x, l0.x);
            split2f(make_float2(v0.z, v0.w), sA, h0.y, l0.y);
            split2f(make_float2(v1.x, v1.y), sA, h0.z, l0.z);
            split2f(make_float2(v1.z, v1.w), sA, h0.w, l0.w);
            sts128(stage_a(st, 0) + swz0, h0);
            sts128(stage_a(st, 1) + swz0, l0);
        } else if constexpr (LP == 4) {
            const __nv_bfloat162 h0 = __floats2bfloat162_rn(v0.x, v0.y);
            const __nv_bfloat162 h1 = __floats2bfloat162_rn(v0.z, v0.w);
            const __nv_bfloat162 h2 = __floats2bfloat162_rn(v1.x, v1.y);
            const __nv_bfloat162 h3 = __floats2bfloat162_rn(v1.z, v1.w);
            sts128(stage_a(st, 0) + swz0,
                   make_uint4(*reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1),
                              *reinterpret_cast<const unsigned*>(&h2), *reinterpret_cast<const unsigned*>(&h3)));
        } else {
            const __half2 h0 = __floats2half2_rn(v0.x * sA, v0.y * sA);
            const __half2 h1 = __floats2half2_rn(v0.z * sA, v0.w * sA);
            const __half2 h2 = __floats2half2_rn(v1.x * sA, v1.y * sA);
            const __half2 h3 = __floats2half2_rn(v1.z * sA, v1.w * sA);
            sts128(stage_a(st, 0) + swz0,
                   make_uint4(*reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1),
                              *reinterpret_cast<const unsigned*>(&h2), *reinterpret_cast<const unsigned*>(&h3)));
        }
    };

    float acc[MI][NJ][4];
    unsigned accX[LP == 3 ? MI : 1][NJ][2];
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;
            if constexpr (LP == 3) accX[i][j][0] = accX[i][j][1] = 0u;
        }

    const int a_row = wm * 32 + (lane & 15), a_kc = (lane >> 4) & 1;
    const int b_row = wn * 32 + ((lane >> 4) << 3) + (lane & 7), b_kc = (lane >> 3) & 1;
    const int nk = Kp / BK;

    stage_b_step(0, 0);
    stage_a_step(0, 0);
    for (int kt = 0; kt < nk; ++kt) {
        if constexpr (LP != 4) asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        if constexpr (LP != 4) {
            if (kt + 1 < nk) stage_b_step((kt + 1) & 1, kt + 1);
        }
        if constexpr (RESID) {
            if (kt == (nk > 4 ? nk - 4 : 0)) {
                const int r = m0 + (tid >> 2);
                if (r < M) {
                    const int col = n0 + 32 * (tid & 3);
                    
                }
            }
        }
        const int st = kt & 1;
        if (!TAIL || jn > 0) {
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                unsigned ah[MI][4], al[LP == 3 ? MI : 1][4];
#pragma unroll
                for (int i = 0; i < MI; ++i) {
                    const unsigned ao = (unsigned)swz(a_row + 16 * i, 2 * kk + a_kc);
                    ldsm4(stage_a(st, 0) + ao, ah[i]);
                    if constexpr (LP == 3) ldsm4(stage_a(st, 1) + ao, al[i]);
                }
#pragma unroll
                for (int jp = 0; jp < 2; ++jp) {
                    unsigned bh[4];
                    ldsm4(stage_b(st) + swz(b_row + 16 * jp, 2 * kk + b_kc), bh);
#pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        const int j = 2 * jp + k, jb = 2 * k;
                        unsigned bc0 = 0u, bc1 = 0u;
                        if constexpr (LP == 3) {
                            bc0 = hmul2u(bh[jb], kHB11);
                            bc1 = hmul2u(bh[jb + 1], kHB11);
                        }
#pragma unroll
                        for (int i = 0; i < MI; ++i) {
                            if constexpr (LP == 1) {
                                mma16816(acc[i][j], ah[i], bh[jb], bh[jb + 1]);
                            } else if constexpr (LP == 2) {
                                float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                                mma16816(d, ah[i], bh[jb], bh[jb + 1]);
                                jam4(d);
#pragma unroll
                                for (int e = 0; e < 4; ++e) acc[i][j][e] += d[e];
                            } else if constexpr (LP == 3) {
                                float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                                mma16816(d, ah[i], bh[jb], bh[jb + 1]);
                                jam4(d);
#pragma unroll
                                for (int e = 0; e < 4; ++e) acc[i][j][e] += d[e];
                                mma16816h(accX[i][j], al[i], bc0, bc1);
                            } else {
                                mma16816_bf16(acc[i][j], ah[i], bh[jb], bh[jb + 1]);
                            }
                        }
                    }
                }
            }
            if constexpr (LP == 3) {
#pragma unroll
                for (int i = 0; i < MI; ++i)
#pragma unroll
                    for (int j = 0; j < NJ; ++j) {
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            const float2 x = __half22float2(*reinterpret_cast<const __half2*>(&accX[i][j][h]));
                            acc[i][j][2 * h] = fmaf(x.x, (float)(1 << (kHC - 11)), acc[i][j][2 * h]);
                            acc[i][j][2 * h + 1] = fmaf(x.y, (float)(1 << (kHC - 11)), acc[i][j][2 * h + 1]);
                        }
                        accX[i][j][0] = accX[i][j][1] = 0u;
                    }
            }
        }
        if (kt + 1 < nk) {
            if constexpr (LP == 4) stage_b_step((kt + 1) & 1, kt + 1);
            stage_a_step((kt + 1) & 1, kt + 1);
        }
    }

    const int er = wm * 32 + (lane >> 2), ec = wn * 32 + 2 * (lane & 3);
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = m0 + er + 16 * i + 8 * h;
            if (r >= M) continue;
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                if constexpr (FMT == 1) {
                    *reinterpret_cast<__half2*>(static_cast<__half*>(C_raw) + (int64_t)r * N + n0 + ec + 8 * j) =
                        __floats2half2_rn(acc[i][j][2 * h] * oscale, acc[i][j][2 * h + 1] * oscale);
                } else {
                    *reinterpret_cast<__nv_bfloat162*>(static_cast<__nv_bfloat16*>(C_raw) + (int64_t)r * N + n0 + ec + 8 * j) =
                        __floats2bfloat162_rn(acc[i][j][2 * h] * oscale, acc[i][j][2 * h + 1] * oscale);
                }
            }
        }
}


// R5 #3: Forward K-Concat W_lin|W_res (LP=1 1xFP16, 64x128 256t, 24 KB SMEM, 3 blk/SM)
// Computes gout_l = g * (s_a * (mid_l @ W_lin) + x_l @ W_res) in ONE kernel (zero lin_l / res_l DRAM!).
template <int DEG>
__global__ void __launch_bounds__(256, 3)
hgemm2f_lp_fcat_64x128_kernel(int M, int N, int K1, const float* __restrict__ A1, float sA1,
                              const __half* __restrict__ B1, float os1, GateArgs ga) {
    ::loup::pdl_trigger();
    constexpr int BM = 64, BN = 128, BK = 32, MI = 2, NJ = 4;
    constexpr int kTileA = BM * BK, kTileB = BN * BK;
    constexpr int kStage = kTileA + kTileB;  // 12 KB/stage, 24 KB total
    extern __shared__ __align__(128) unsigned char hsm[];
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(hsm);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp >> 2, wn = warp & 3;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int K2 = ga.kcat_K2;
    const float* A2 = ga.kcat_A2;
    const __half* B2 = static_cast<const __half*>(ga.kcat_B2);

    const int cr = tid >> 2, cj = tid & 3;
    const bool aok = m0 + cr < M;
    const float* ag1 = A1 + (int64_t)(aok ? m0 + cr : m0) * K1 + cj * 8;
    const float* ag2 = A2 + (int64_t)(aok ? m0 + cr : m0) * K2 + cj * 8;
    const __half* bg1_0 = B1 + (int64_t)(n0 + cr) * K1 + cj * 8;
    const __half* bg1_1 = B1 + (int64_t)(n0 + cr + 64) * K1 + cj * 8;
    const __half* bg2_0 = B2 + (int64_t)(n0 + cr) * K2 + cj * 8;
    const __half* bg2_1 = B2 + (int64_t)(n0 + cr + 64) * K2 + cj * 8;
    const unsigned swz0 = (unsigned)swz(cr, cj), swz1 = (unsigned)swz(cr + 64, cj);
    auto stage_a = [&](int st) { return sbase + (unsigned)((st * kStage) * 2); };
    auto stage_b = [&](int st) { return sbase + (unsigned)((st * kStage + kTileA) * 2); };

    const int nk1 = K1 / BK, nk2 = K2 / BK, nk = nk1 + nk2;
    auto stage_b_step = [&](int st, int kt) {
        if (kt < nk1) {
            const int k0 = kt * BK;
            cp16(stage_b(st) + swz0, bg1_0 + k0, true);
            cp16(stage_b(st) + swz1, bg1_1 + k0, true);
        } else {
            const int k0 = (kt - nk1) * BK;
            cp16(stage_b(st) + swz0, bg2_0 + k0, true);
            cp16(stage_b(st) + swz1, bg2_1 + k0, true);
        }
        asm volatile("cp.async.commit_group;");
    };
    auto stage_a_step = [&](int st, int kt) {
        const bool first = kt < nk1;
        const int k0 = (first ? kt : kt - nk1) * BK;
        const float* ag = first ? ag1 : ag2;
        const float sc = first ? sA1 : ga.kcat_sA2;
        const float4 v0 = aok ? __ldg(reinterpret_cast<const float4*>(ag + k0)) : make_float4(0.f, 0.f, 0.f, 0.f);
        const float4 v1 = aok ? __ldg(reinterpret_cast<const float4*>(ag + k0 + 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
        const __half2 h0 = __floats2half2_rn(v0.x * sc, v0.y * sc);
        const __half2 h1 = __floats2half2_rn(v0.z * sc, v0.w * sc);
        const __half2 h2 = __floats2half2_rn(v1.x * sc, v1.y * sc);
        const __half2 h3 = __floats2half2_rn(v1.z * sc, v1.w * sc);
        sts128(stage_a(st) + swz0,
               make_uint4(*reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1),
                          *reinterpret_cast<const unsigned*>(&h2), *reinterpret_cast<const unsigned*>(&h3)));
    };

    float acc[MI][NJ][4];
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int j = 0; j < NJ; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

    const int a_row = wm * 32 + (lane & 15), a_kc = (lane >> 4) & 1;
    const int b_row = wn * 32 + ((lane >> 4) << 3) + (lane & 7), b_kc = (lane >> 3) & 1;
    const int er = wm * 32 + (lane >> 2), ec = wn * 32 + 2 * (lane & 3);

    stage_b_step(0, 0);
    ::loup::pdl_wait();
    stage_a_step(0, 0);
    for (int kt = 0; kt < nk; ++kt) {
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        if (kt + 1 < nk) stage_b_step((kt + 1) & 1, kt + 1);
        const int st = kt & 1;
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            unsigned ah[MI][4];
#pragma unroll
            for (int i = 0; i < MI; ++i)
                ldsm4(stage_a(st) + swz(a_row + 16 * i, 2 * kk + a_kc), ah[i]);
#pragma unroll
            for (int jp = 0; jp < 2; ++jp) {
                unsigned bh[4];
                ldsm4(stage_b(st) + swz(b_row + 16 * jp, 2 * kk + b_kc), bh);
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    const int j = 2 * jp + k, jb = 2 * k;
#pragma unroll
                    for (int i = 0; i < MI; ++i) mma16816(acc[i][j], ah[i], bh[jb], bh[jb + 1]);
                }
            }
        }
        if (kt == nk1 - 1) {
            const float ratio = os1 / ga.kcat_os2;
#pragma unroll
            for (int i = 0; i < MI; ++i)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int r = m0 + er + 16 * i + 8 * h;
                    const float fac = (r < M) ? (ratio / fmaf(ga.D[r / DEG], ga.beta, ga.alpha)) : 0.0f;
#pragma unroll
                    for (int j = 0; j < NJ; ++j) {
                        acc[i][j][2 * h] *= fac;
                        acc[i][j][2 * h + 1] *= fac;
                    }
                }
        }
        if (kt + 1 < nk) stage_a_step((kt + 1) & 1, kt + 1);
    }

    h2f_tile_epilogue<BM, BN, MI, NJ, DEG, false, false, 256, true>(hsm, M, N, m0, n0, er, ec, NJ, tid, ga.kcat_os2,
                                                                    nullptr, 0.0f, ga, acc);
}

// Forward K-Concat W_lin|W_res (LP=1 1xFP16, 128x128 256t, 32 KB SMEM, 2 blk/SM, default ON, LOUP_LP_FCAT_128=0 disables)
// Reuses the 128x128 K-loop (2 stages = 32 KB) and runs a 2-pass 64-row gate epilogue.
template <int DEG>
__global__ void __launch_bounds__(256, 2)
hgemm2f_lp_fcat_128x128_kernel(int M, int N, int K1, const float* __restrict__ A1, float sA1,
                               const __half* __restrict__ B1, float os1, GateArgs ga) {
    ::loup::pdl_trigger();
    constexpr int BM = 128, BN = 128, BK = 32, MI = 4, NJ = 4;
    constexpr int kTileA = BM * BK, kTileB = BN * BK;
    constexpr int kStage = kTileA + kTileB;  // 16 KB/stage, 2 stages = 32 KB
    extern __shared__ __align__(128) unsigned char hsm[];
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(hsm);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp >> 2, wn = warp & 3;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int K2 = ga.kcat_K2;
    const float* A2 = ga.kcat_A2;
    const __half* B2 = static_cast<const __half*>(ga.kcat_B2);

    const int cr = tid >> 2, cj = tid & 3;
    const bool aok0 = m0 + cr < M;
    const bool aok1 = m0 + cr + 64 < M;
    const float* ag1_0 = A1 + (int64_t)(aok0 ? m0 + cr : m0) * K1 + cj * 8;
    const float* ag1_1 = A1 + (int64_t)(aok1 ? m0 + cr + 64 : m0) * K1 + cj * 8;
    const float* ag2_0 = A2 + (int64_t)(aok0 ? m0 + cr : m0) * K2 + cj * 8;
    const float* ag2_1 = A2 + (int64_t)(aok1 ? m0 + cr + 64 : m0) * K2 + cj * 8;
    const __half* bg1_0 = B1 + (int64_t)(n0 + cr) * K1 + cj * 8;
    const __half* bg1_1 = B1 + (int64_t)(n0 + cr + 64) * K1 + cj * 8;
    const __half* bg2_0 = B2 + (int64_t)(n0 + cr) * K2 + cj * 8;
    const __half* bg2_1 = B2 + (int64_t)(n0 + cr + 64) * K2 + cj * 8;
    const unsigned swz0 = (unsigned)swz(cr, cj), swz1 = (unsigned)swz(cr + 64, cj);
    auto stage_a = [&](int st) { return sbase + (unsigned)((st * kStage) * 2); };
    auto stage_b = [&](int st) { return sbase + (unsigned)((st * kStage + kTileA) * 2); };

    const int nk1 = K1 / BK, nk2 = K2 / BK, nk = nk1 + nk2;
    auto stage_b_step = [&](int st, int kt) {
        if (kt < nk1) {
            const int k0 = kt * BK;
            cp16(stage_b(st) + swz0, bg1_0 + k0, true);
            cp16(stage_b(st) + swz1, bg1_1 + k0, true);
        } else {
            const int k0 = (kt - nk1) * BK;
            cp16(stage_b(st) + swz0, bg2_0 + k0, true);
            cp16(stage_b(st) + swz1, bg2_1 + k0, true);
        }
        asm volatile("cp.async.commit_group;");
    };
    auto stage_a_step = [&](int st, int kt) {
        const bool first = kt < nk1;
        const int k0 = (first ? kt : kt - nk1) * BK;
        const float* ag0 = first ? ag1_0 : ag2_0;
        const float* ag1 = first ? ag1_1 : ag2_1;
        const float sc = first ? sA1 : ga.kcat_sA2;
        const float4 v00 = aok0 ? __ldg(reinterpret_cast<const float4*>(ag0 + k0)) : make_float4(0.f, 0.f, 0.f, 0.f);
        const float4 v01 = aok0 ? __ldg(reinterpret_cast<const float4*>(ag0 + k0 + 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
        const float4 v10 = aok1 ? __ldg(reinterpret_cast<const float4*>(ag1 + k0)) : make_float4(0.f, 0.f, 0.f, 0.f);
        const float4 v11 = aok1 ? __ldg(reinterpret_cast<const float4*>(ag1 + k0 + 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
        const __half2 h00 = __floats2half2_rn(v00.x * sc, v00.y * sc);
        const __half2 h01 = __floats2half2_rn(v00.z * sc, v00.w * sc);
        const __half2 h02 = __floats2half2_rn(v01.x * sc, v01.y * sc);
        const __half2 h03 = __floats2half2_rn(v01.z * sc, v01.w * sc);
        sts128(stage_a(st) + swz0,
               make_uint4(*reinterpret_cast<const unsigned*>(&h00), *reinterpret_cast<const unsigned*>(&h01),
                          *reinterpret_cast<const unsigned*>(&h02), *reinterpret_cast<const unsigned*>(&h03)));
        const __half2 h10 = __floats2half2_rn(v10.x * sc, v10.y * sc);
        const __half2 h11 = __floats2half2_rn(v10.z * sc, v10.w * sc);
        const __half2 h12 = __floats2half2_rn(v11.x * sc, v11.y * sc);
        const __half2 h13 = __floats2half2_rn(v11.z * sc, v11.w * sc);
        sts128(stage_a(st) + swz1,
               make_uint4(*reinterpret_cast<const unsigned*>(&h10), *reinterpret_cast<const unsigned*>(&h11),
                          *reinterpret_cast<const unsigned*>(&h12), *reinterpret_cast<const unsigned*>(&h13)));
    };

    float acc[MI][NJ][4];
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int j = 0; j < NJ; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

    const int a_row = wm * 64 + (lane & 15), a_kc = (lane >> 4) & 1;
    const int b_row = wn * 32 + ((lane >> 4) << 3) + (lane & 7), b_kc = (lane >> 3) & 1;
    const int er = (lane >> 2), ec = wn * 32 + 2 * (lane & 3);

    stage_b_step(0, 0);
    ::loup::pdl_wait();
    stage_a_step(0, 0);
    for (int kt = 0; kt < nk; ++kt) {
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        if (kt + 1 < nk) stage_b_step((kt + 1) & 1, kt + 1);
        const int st = kt & 1;
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            unsigned bh[2][4];
#pragma unroll
            for (int jp = 0; jp < 2; ++jp)
                ldsm4(stage_b(st) + swz(b_row + 16 * jp, 2 * kk + b_kc), bh[jp]);
#pragma unroll
            for (int i = 0; i < MI; ++i) {
                unsigned ah[4];
                ldsm4(stage_a(st) + swz(a_row + 16 * i, 2 * kk + a_kc), ah);
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    const int jp = j >> 1, jb = 2 * (j & 1);
                    mma16816(acc[i][j], ah, bh[jp][jb], bh[jp][jb + 1]);
                }
            }
        }
        if (kt == nk1 - 1) {
            const float ratio = os1 / ga.kcat_os2;
#pragma unroll
            for (int i = 0; i < MI; ++i)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int r = m0 + wm * 64 + er + 16 * i + 8 * h;
                    const float fac = (r < M) ? (ratio / fmaf(ga.D[r / DEG], ga.beta, ga.alpha)) : 0.0f;
#pragma unroll
                    for (int j = 0; j < NJ; ++j) {
                        acc[i][j][2 * h] *= fac;
                        acc[i][j][2 * h + 1] *= fac;
                    }
                }
        }
        if (kt + 1 < nk) stage_a_step((kt + 1) & 1, kt + 1);
    }

    // 2-pass 64-row epilogue (fits in 32 KB SMEM without touching sC)
    constexpr int l = DEG / 2;
    constexpr int SGS = BN + 8;
    const float os2 = ga.kcat_os2;
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int m_pass = m0 + pass * 64;
        if (m_pass >= M) break;
        float* sG = reinterpret_cast<float*>(hsm);
        const int a0 = m_pass / DEG, na = (min(m_pass + 64, M) - 1) / DEG - a0 + 1;
        float* sS = sG + na * SGS;
        int* sQ = reinterpret_cast<int*>(sS + na);
        __syncthreads();
        for (int ai = tid; ai < na; ai += 256) {
            const int a = a0 + ai;
            sS[ai] = 1.0f / (ga.D[a] * ga.beta + ga.alpha);
            sQ[ai] = ga.res0_sp ? ga.res0_sp[a] : a;
        }
        __syncthreads();
        {
            constexpr int B = 4;
            constexpr int NGRP = 256 / BN;
            const int cl = tid & (BN - 1), grp = tid / BN, c = n0 + cl;
            for (int ai0 = grp; ai0 < na; ai0 += NGRP * B) {
                float lv[B], rv[B];
#pragma unroll
                for (int j = 0; j < B; ++j) {
                    const int ai = ai0 + NGRP * j;
                    const bool ok = ai < na && c < N;
                    const int aj = ok ? ai : 0;
                    lv[j] = ok ? ga.lin0[(int64_t)(a0 + aj) * 4 * N + l * N + c] : 0.0f;
                    rv[j] = ok && ga.res0 ? ga.res0[(int64_t)sQ[aj] * 4 * N + l * N + c] : 0.0f;
                }
#pragma unroll
                for (int j = 0; j < B; ++j) {
                    const int ai = ai0 + NGRP * j;
                    if (ai < na && c < N) sG[ai * SGS + cl] = ga.cg * sigmoid_f(lv[j] * sS[ai] + rv[j]);
                }
            }
        }
        __syncthreads();
        if (wm == pass) {
#pragma unroll
            for (int i = 0; i < MI; ++i)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int r = m_pass + er + 16 * i + 8 * h;
                    if (r >= M) continue;
                    const int ai = r / DEG - a0;
#pragma unroll
                    for (int j = 0; j < NJ; ++j) {
                        const int cl = ec + 8 * j;
                        const float2 gg = *reinterpret_cast<const float2*>(sG + ai * SGS + cl);
                        const float p0 = acc[i][j][2 * h] * os2;
                        const float p1 = acc[i][j][2 * h + 1] * os2;
                        if (ga.h16_scale != 0.0f) {
                            *reinterpret_cast<__half2*>(reinterpret_cast<__half*>(ga.out) + (int64_t)r * N + n0 + cl) =
                                __floats2half2_rn((gg.x * p0) * ga.h16_scale, (gg.y * p1) * ga.h16_scale);
                        } else {
                            *reinterpret_cast<float2*>(ga.out + (int64_t)r * N + n0 + cl) =
                                make_float2(gg.x * p0, gg.y * p1);
                        }
                    }
                }
        }
    }
}

// R5 #3: Forward K-Concat W_lin|W_res (LP=0 strict 3x-exact 3-MMA + jam4, 64x128 256t, 48 KB SMEM, 2 blk/SM)
template <int DEG, bool FP32X = false>
__global__ void __launch_bounds__(256, 2)
hgemm2f_hp_fcat_64x128_256s_kernel(int M, int N, int K1, const float* __restrict__ A1, float sA1,
                                   const __half* __restrict__ B1, float os1, GateArgs ga) {
    ::loup::pdl_trigger();
    constexpr int BM = 64, BN = 128, BK = 32, MI = 2, NJ = 4;
    constexpr int kTileA = BM * BK, kTileB = BN * BK;
    constexpr int kStage = 2 * kTileA + 2 * kTileB;  // 24 KB/stage, 48 KB total
    extern __shared__ __align__(128) unsigned char hsm[];
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(hsm);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp >> 2, wn = warp & 3;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int K2 = ga.kcat_K2;
    const float* A2 = ga.kcat_A2;
    const __half* B2 = static_cast<const __half*>(ga.kcat_B2);
    const int64_t planeB1 = (int64_t)N * K1, planeB2 = (int64_t)N * K2;

    const int cr = tid >> 2, cj = tid & 3;
    const bool aok = m0 + cr < M;
    const float* ag1 = A1 + (int64_t)(aok ? m0 + cr : m0) * K1 + cj * 8;
    const float* ag2 = A2 + (int64_t)(aok ? m0 + cr : m0) * K2 + cj * 8;
    const __half* bg1_0 = B1 + (int64_t)(n0 + cr) * K1 + cj * 8;
    const __half* bg1_1 = B1 + (int64_t)(n0 + cr + 64) * K1 + cj * 8;
    const __half* bg2_0 = B2 + (int64_t)(n0 + cr) * K2 + cj * 8;
    const __half* bg2_1 = B2 + (int64_t)(n0 + cr + 64) * K2 + cj * 8;
    const unsigned swz0 = (unsigned)swz(cr, cj), swz1 = (unsigned)swz(cr + 64, cj);
    auto stage_a = [&](int st, int p) { return sbase + (unsigned)((st * kStage + p * kTileA) * 2); };
    auto stage_b = [&](int st, int p) { return sbase + (unsigned)((st * kStage + 2 * kTileA + p * kTileB) * 2); };

    const int nk1 = K1 / BK, nk2 = K2 / BK, nk = nk1 + nk2;
    auto issue_b = [&](int kt) {
        const int st = kt & 1;
        if (kt < nk1) {
            const int k0 = kt * BK;
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int64_t po = p * planeB1 + k0;
                cp16(stage_b(st, p) + swz0, bg1_0 + po, true);
                cp16(stage_b(st, p) + swz1, bg1_1 + po, true);
            }
        } else {
            const int k0 = (kt - nk1) * BK;
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int64_t po = p * planeB2 + k0;
                cp16(stage_b(st, p) + swz0, bg2_0 + po, true);
                cp16(stage_b(st, p) + swz1, bg2_1 + po, true);
            }
        }
        asm volatile("cp.async.commit_group;");
    };
    auto load_a = [&](int kt, float4 (&ra)[2]) {
        const bool first = kt < nk1;
        const int k0 = (first ? kt : kt - nk1) * BK;
        const float* ag = first ? ag1 : ag2;
        ra[0] = aok ? __ldg(reinterpret_cast<const float4*>(ag + k0)) : make_float4(0.f, 0.f, 0.f, 0.f);
        ra[1] = aok ? __ldg(reinterpret_cast<const float4*>(ag + k0 + 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
    };
    auto split_a = [&](int st, const float4 (&ra)[2], float sc) {
        uint4 h0, l0;
        if constexpr (FP32X) {
            split2f_s11(make_float2(ra[0].x, ra[0].y), sc, h0.x, l0.x);
            split2f_s11(make_float2(ra[0].z, ra[0].w), sc, h0.y, l0.y);
            split2f_s11(make_float2(ra[1].x, ra[1].y), sc, h0.z, l0.z);
            split2f_s11(make_float2(ra[1].z, ra[1].w), sc, h0.w, l0.w);
        } else {
            split2f(make_float2(ra[0].x, ra[0].y), sc, h0.x, l0.x);
            split2f(make_float2(ra[0].z, ra[0].w), sc, h0.y, l0.y);
            split2f(make_float2(ra[1].x, ra[1].y), sc, h0.z, l0.z);
            split2f(make_float2(ra[1].z, ra[1].w), sc, h0.w, l0.w);
        }
        sts128(stage_a(st, 0) + swz0, h0);
        sts128(stage_a(st, 1) + swz0, l0);
    };

    float acc[MI][NJ][4];
    float accXf[FP32X ? MI : 1][NJ][4];
    unsigned accX[FP32X ? 1 : MI][NJ][2];
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                acc[i][j][e] = 0.0f;
                if constexpr (FP32X) accXf[i][j][e] = 0.0f;
            }
            if constexpr (!FP32X) accX[i][j][0] = accX[i][j][1] = 0u;
        }

    const int a_row = wm * 32 + (lane & 15), a_kc = (lane >> 4) & 1;
    const int b_row = wn * 32 + ((lane >> 4) << 3) + (lane & 7), b_kc = (lane >> 3) & 1;
    const int er = wm * 32 + (lane >> 2), ec = wn * 32 + 2 * (lane & 3);
    float4 ra_next[2];
    issue_b(0);
    ::loup::pdl_wait();
    load_a(0, ra_next);
    split_a(0, ra_next, sA1);

    for (int kt = 0; kt < nk; ++kt) {
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        if (kt + 1 < nk) { issue_b(kt + 1); load_a(kt + 1, ra_next); }
        const int st = kt & 1;
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            unsigned ah[MI][4], al[MI][4];
#pragma unroll
            for (int i = 0; i < MI; ++i) {
                const unsigned ao = (unsigned)swz(a_row + 16 * i, 2 * kk + a_kc);
                ldsm4(stage_a(st, 0) + ao, ah[i]);
                ldsm4(stage_a(st, 1) + ao, al[i]);
            }
#pragma unroll
            for (int jp = 0; jp < 2; ++jp) {
                unsigned bh[4], bl[4];
                const unsigned bo = (unsigned)swz(b_row + 16 * jp, 2 * kk + b_kc);
                ldsm4(stage_b(st, 0) + bo, bh);
                ldsm4(stage_b(st, 1) + bo, bl);
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    const int j = 2 * jp + k, jb = 2 * k;
                    if constexpr (FP32X) {
#pragma unroll
                        for (int i = 0; i < MI; ++i) {
                            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            mma16816(d, ah[i], bh[jb], bh[jb + 1]);
                            jam4(d);
#pragma unroll
                            for (int e = 0; e < 4; ++e) acc[i][j][e] += d[e];
                            mma16816(accXf[i][j], ah[i], bl[jb], bl[jb + 1]);
                            mma16816(accXf[i][j], al[i], bh[jb], bh[jb + 1]);
                        }
                    } else {
                        const unsigned bc0 = hmul2u(bh[jb], kHB11), bc1 = hmul2u(bh[jb + 1], kHB11);
#pragma unroll
                        for (int i = 0; i < MI; ++i) {
                            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            mma16816(d, ah[i], bh[jb], bh[jb + 1]);
                            jam4(d);
#pragma unroll
                            for (int e = 0; e < 4; ++e) acc[i][j][e] += d[e];
                            mma16816h(accX[i][j], ah[i], bl[jb], bl[jb + 1]);
                            mma16816h(accX[i][j], al[i], bc0, bc1);
                        }
                    }
                }
            }
        }
        if constexpr (!FP32X) {
#pragma unroll
            for (int i = 0; i < MI; ++i)
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const float2 x = __half22float2(*reinterpret_cast<const __half2*>(&accX[i][j][h]));
                        acc[i][j][2 * h] = fmaf(x.x, (float)(1 << (kHC - 11)), acc[i][j][2 * h]);
                        acc[i][j][2 * h + 1] = fmaf(x.y, (float)(1 << (kHC - 11)), acc[i][j][2 * h + 1]);
                    }
                    accX[i][j][0] = accX[i][j][1] = 0u;
                }
        }
        if (kt == nk1 - 1) {
            if constexpr (FP32X) {
#pragma unroll
                for (int i = 0; i < MI; ++i)
#pragma unroll
                    for (int j = 0; j < NJ; ++j)
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            acc[i][j][e] = fmaf(accXf[i][j][e], 1.0f / 2048.0f, acc[i][j][e]);
                            accXf[i][j][e] = 0.0f;
                        }
            }
            const float ratio = os1 / ga.kcat_os2;
#pragma unroll
            for (int i = 0; i < MI; ++i)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int r = m0 + er + 16 * i + 8 * h;
                    const float fac = (r < M) ? (ratio / fmaf(ga.D[r / DEG], ga.beta, ga.alpha)) : 0.0f;
#pragma unroll
                    for (int j = 0; j < NJ; ++j) {
                        acc[i][j][2 * h] *= fac;
                        acc[i][j][2 * h + 1] *= fac;
                    }
                }
        }
        if (kt + 1 < nk) split_a((kt + 1) & 1, ra_next, (kt + 1 < nk1) ? sA1 : ga.kcat_sA2);
    }
    if constexpr (FP32X) {
#pragma unroll
        for (int i = 0; i < MI; ++i)
#pragma unroll
            for (int j = 0; j < NJ; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[i][j][e] = fmaf(accXf[i][j][e], 1.0f / 2048.0f, acc[i][j][e]);
    }

    h2f_tile_epilogue<BM, BN, MI, NJ, DEG, false, false, 256, true>(hsm, M, N, m0, n0, er, ec, NJ, tid, ga.kcat_os2,
                                                                    nullptr, 0.0f, ga, acc);
}

// R5 #3: Forward K-Concat W_lin|W_res (LP=0 strict 3x-exact, 64x128 128t 128c — Ada sm_89 / A100 / H100 fast tile!)
template <int DEG>
__global__ void __launch_bounds__(128, 2)
hgemm2f_hp_fcat_64x128_128c_kernel(int M, int N, int K1, const float* __restrict__ A1, float sA1,
                                   const __half* __restrict__ B1, float os1, GateArgs ga) {
    constexpr int BM = 64, BN = 128, BK = 32, MI = 2, NJ = 8;
    constexpr int kTileA = BM * BK, kTileB = BN * BK;
    constexpr int kStage = 2 * kTileA + 2 * kTileB;  // 24 KB, 2 stages = 48 KB
    extern __shared__ __align__(128) unsigned char hsm[];
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(hsm);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp >> 1, wn = warp & 1;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int K2 = ga.kcat_K2;
    const float* A2 = ga.kcat_A2;
    const __half* B2 = static_cast<const __half*>(ga.kcat_B2);
    const int64_t planeB1 = (int64_t)N * K1, planeB2 = (int64_t)N * K2;

    const int fr = tid >> 3, fj = tid & 7, cr = tid >> 2, cj = tid & 3;
    const __half* bg1[4];
    const __half* bg2[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        bg1[i] = B1 + (int64_t)(n0 + cr + 32 * i) * K1 + cj * 8;
        bg2[i] = B2 + (int64_t)(n0 + cr + 32 * i) * K2 + cj * 8;
    }
    auto stage_b = [&](int st, int p) { return sbase + (unsigned)((st * kStage + 2 * kTileA + p * kTileB) * 2); };

    const int nk1 = K1 / BK, nk2 = K2 / BK, nk = nk1 + nk2;
    auto issue = [&](int kt) {
        const int st = kt & 1;
        const bool first = kt < nk1;
        const int k0 = (first ? kt : kt - nk1) * BK;
        const int Kcur = first ? K1 : K2;
        const float* Acur = first ? A1 : A2;
        const int64_t pB = first ? planeB1 : planeB2;
        const unsigned sa = sbase + (unsigned)(st * kStage * 2);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = fr + 16 * i;
            const bool rok = m0 + r < M;
            cp16(sa + r * 128 + ((fj ^ (r & 7)) << 4),
                 Acur + (int64_t)(rok ? m0 + r : m0) * Kcur + k0 + 4 * fj, rok);
        }
#pragma unroll
        for (int p = 0; p < 2; ++p)
#pragma unroll
            for (int i = 0; i < 4; ++i)
                cp16(stage_b(st, p) + swz(cr + 32 * i, cj), (first ? bg1[i] : bg2[i]) + p * pB + k0, true);
        asm volatile("cp.async.commit_group;");
    };

    float acc[MI][NJ][4];
    unsigned accX[MI][NJ][2];
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;
            accX[i][j][0] = accX[i][j][1] = 0u;
        }

    const int g = lane >> 2, t = lane & 3;
    const int b_row = wn * 64 + ((lane >> 4) << 3) + (lane & 7), b_kc = (lane >> 3) & 1;
    const int er = wm * 32 + g, ec = wn * 64 + 2 * t;
    issue(0);
    for (int kt = 0; kt < nk; ++kt) {
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        if (kt + 1 < nk) issue(kt + 1);
        const int st = kt & 1;
        const float sc = (kt < nk1) ? sA1 : ga.kcat_sA2;
        const unsigned char* sa = hsm + st * kStage * 2 + (wm * 32 + g) * 128 + (t & 1) * 8;
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int ja = 4 * kk + (t >> 1), o0 = (ja ^ g) << 4, o1 = ((ja + 2) ^ g) << 4;
            unsigned ah[MI][4], al[MI][4];
#pragma unroll
            for (int i = 0; i < MI; ++i) {
                const unsigned char* s = sa + 16 * i * 128;
                split2f(*reinterpret_cast<const float2*>(s + o0), sc, ah[i][0], al[i][0]);
                split2f(*reinterpret_cast<const float2*>(s + 8 * 128 + o0), sc, ah[i][1], al[i][1]);
                split2f(*reinterpret_cast<const float2*>(s + o1), sc, ah[i][2], al[i][2]);
                split2f(*reinterpret_cast<const float2*>(s + 8 * 128 + o1), sc, ah[i][3], al[i][3]);
            }
#pragma unroll
            for (int jp = 0; jp < NJ / 2; ++jp) {
                unsigned bh[4], bl[4], bc[4];
                const unsigned bo = (unsigned)swz(b_row + 16 * jp, 2 * kk + b_kc);
                ldsm4(stage_b(st, 0) + bo, bh);
                ldsm4(stage_b(st, 1) + bo, bl);
#pragma unroll
                for (int r = 0; r < 4; ++r) bc[r] = hmul2u(bh[r], kHB11);
#pragma unroll
                for (int i = 0; i < MI; ++i)
#pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        const int j = 2 * jp + k, jb = 2 * k;
                        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        mma16816(d, ah[i], bh[jb], bh[jb + 1]);
                        jam4(d);
#pragma unroll
                        for (int e = 0; e < 4; ++e) acc[i][j][e] += d[e];
                        mma16816h(accX[i][j], ah[i], bl[jb], bl[jb + 1]);
                        mma16816h(accX[i][j], al[i], bc[jb], bc[jb + 1]);
                    }
            }
        }
#pragma unroll
        for (int i = 0; i < MI; ++i)
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const float2 x = __half22float2(*reinterpret_cast<const __half2*>(&accX[i][j][h]));
                    acc[i][j][2 * h] = fmaf(x.x, (float)(1 << (kHC - 11)), acc[i][j][2 * h]);
                    acc[i][j][2 * h + 1] = fmaf(x.y, (float)(1 << (kHC - 11)), acc[i][j][2 * h + 1]);
                }
                accX[i][j][0] = accX[i][j][1] = 0u;
            }
        if (kt == nk1 - 1) {
            const float ratio = os1 / ga.kcat_os2;
#pragma unroll
            for (int i = 0; i < MI; ++i)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int r = m0 + er + 16 * i + 8 * h;
                    const float fac = (r < M) ? (ratio / fmaf(ga.D[r / DEG], ga.beta, ga.alpha)) : 0.0f;
#pragma unroll
                    for (int j = 0; j < NJ; ++j) {
                        acc[i][j][2 * h] *= fac;
                        acc[i][j][2 * h + 1] *= fac;
                    }
                }
        }
    }

    h2f_tile_epilogue<BM, BN, MI, NJ, DEG, false, false, 128, true>(hsm, M, N, m0, n0, er, ec, NJ, tid, ga.kcat_os2,
                                                                    nullptr, 0.0f, ga, acc);
}

static cublasHandle_t s_lp_cublas = nullptr;

bool h2_lp_128x128_enabled() {
    const char* e = std::getenv("LOUP_LP_128X128");
    return !(e && e[0] == '0');
}

bool h2_lp_cublas_n96_enabled() {
    const char* e = std::getenv("LOUP_LP_CUBLAS_N96");
    return !(e && e[0] == '0');
}

bool h2_lp_fcat_128_enabled() {
    const char* e = std::getenv("LOUP_LP_FCAT_128");
    return !(e && e[0] == '0');
}

void hgemm2_tiles_f32a_h16(int M, int N, int K, const float* A, float sA, const __half* B, float os, void* C_h16,
                           int fmt, cudaStream_t stream, bool a_h16 = false) {
    if ((M >= 20000 && N >= 512) || (h2_lp_128x128_enabled() && M >= 4096 && N >= 128 && (N % 128 == 0))) {
        const dim3 g128(N / 128, (M + 127) / 128);
        if (a_h16) {
            if (fmt == 1) hgemm2f_lp_128x128_h16_kernel<1, true><<<g128, 256, 32768, stream>>>(M, N, K, A, sA, B, os, C_h16);
            else hgemm2f_lp_128x128_h16_kernel<2, true><<<g128, 256, 32768, stream>>>(M, N, K, A, sA, B, os, C_h16);
        } else {
            if (fmt == 1) hgemm2f_lp_128x128_h16_kernel<1, false><<<g128, 256, 32768, stream>>>(M, N, K, A, sA, B, os, C_h16);
            else hgemm2f_lp_128x128_h16_kernel<2, false><<<g128, 256, 32768, stream>>>(M, N, K, A, sA, B, os, C_h16);
        }
    } else {
        const dim3 g((N + 127) / 128, (M + 63) / 64);
        if (a_h16) {
            if (fmt == 1) hgemm2f_lp_64x128_h16_kernel<1, true><<<g, 256, 24576, stream>>>(M, N, K, A, sA, B, os, C_h16);
            else hgemm2f_lp_64x128_h16_kernel<2, true><<<g, 256, 24576, stream>>>(M, N, K, A, sA, B, os, C_h16);
        } else {
            if (fmt == 1) hgemm2f_lp_64x128_h16_kernel<1, false><<<g, 256, 24576, stream>>>(M, N, K, A, sA, B, os, C_h16);
            else hgemm2f_lp_64x128_h16_kernel<2, false><<<g, 256, 24576, stream>>>(M, N, K, A, sA, B, os, C_h16);
        }
    }
}

void hgemm2_tiles_init() {
    if (!s_lp_cublas) {
        if (cublasCreate(&s_lp_cublas) != CUBLAS_STATUS_SUCCESS) s_lp_cublas = nullptr;
    }
    auto set = [](auto fn) { cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100); };
    // High-precision tiles
    set(hgemm2f_64x64_kernel<0, false>);
    set(hgemm2f_64x64_kernel<0, true>);
    set(hgemm2f_64x64_kernel<-1, false>);
    set(hgemm2f_64x64_kernel<-1, true>);
    set(hgemm2f_64x64_kernel<3, true>);
    set(hgemm2f_64x64_kernel<5, true>);
    set(hgemm2f_64x64_kernel<7, true>);
    set(hgemm2f_64x128_256s_kernel<0, false, false>);
    set(hgemm2f_64x128_256s_kernel<0, true, false>);
    set(hgemm2f_64x128_256s_kernel<-1, false, false>);
    set(hgemm2f_64x128_256s_kernel<3, false, false>);
    set(hgemm2f_64x128_256s_kernel<5, false, false>);
    set(hgemm2f_64x128_256s_kernel<7, false, false>);
    set(hgemm2f_64x128_256s_kernel<3, true, false>);
    set(hgemm2f_64x128_256s_kernel<5, true, false>);
    set(hgemm2f_64x128_256s_kernel<7, true, false>);
    set(hgemm2f_64x128_256s_kernel<3, false, true>);
    set(hgemm2f_64x128_256s_kernel<5, false, true>);
    set(hgemm2f_64x128_128c_kernel<false>);
    set(hgemm2f_64x128_128c_kernel<true>);
    set(hgemm2_64x128_kernel<1, false>);
    set(hgemm2_64x128_kernel<3, false>);
    set(hgemm2_64x128_kernel<5, false>);
    set(hgemm2_64x128_kernel<7, false>);
    set(hgemm2_64x128_kernel<3, true>);
    set(hgemm2_64x128_kernel<5, true>);
    // Opt-in low-precision tiles
    set(hgemm2f_lp_128x128_kernel<false>);
    set(hgemm2f_lp_128x128_kernel<true>);
    set(hgemm2f_lp_64x128_kernel<1, 0, false, false, true>);
    set(hgemm2f_lp_64x128_kernel<1, 0, true, false, true>);
    set(hgemm2f_lp_64x128_kernel<1, -1, true, false, true>);
    set(hgemm2f_lp_64x128_kernel<1, 3, true, false, true>);
    set(hgemm2f_lp_64x128_kernel<1, 5, true, false, true>);
    set(hgemm2f_lp_64x128_kernel<1, 7, true, false, true>);
    set(hgemm2f_lp_64x64_kernel<1, 0, true, true>);
    set(hgemm2f_lp_64x64_kernel<1, -1, true, true>);
    set(hgemm2f_lp_fcat_64x128_kernel<3>);
    set(hgemm2f_lp_fcat_64x128_kernel<5>);
    set(hgemm2f_lp_fcat_128x128_kernel<3>);
    set(hgemm2f_hp_fcat_64x128_256s_kernel<3>);
    set(hgemm2f_hp_fcat_64x128_256s_kernel<5>);
    set(hgemm2_lp_64x128_kernel<1, 1, false, true>);
    set(hgemm2_lp_64x128_kernel<1, 3, false, true>);
    set(hgemm2_lp_64x128_kernel<1, 5, false, true>);
    set(hgemm2_lp_64x128_kernel<1, 7, false, true>);
    set(hgemm2_lp_64x128_kernel<1, 3, true, true>);
    set(hgemm2_lp_64x128_kernel<1, 5, true, true>);
    set(hgemm2_lp_128x128_kernel<1, false, true>);
    set(hgemm2_lp_128x128_kernel<1, false, false>);
    set(hgemm2_lp_128x128_kernel<3, false, true>);
    set(hgemm2_lp_128x128_kernel<5, false, true>);
    set(hgemm2_lp_128x128_kernel<7, false, true>);
    set(hgemm2_lp_128x128_kernel<3, true, true>);
    set(hgemm2_lp_128x128_kernel<5, true, true>);
    set(hgemm2_lp_128x128_kernel<3, false, false>);
    set(hgemm2_lp_128x128_kernel<5, false, false>);
    set(hgemm2_lp_128x128_kernel<7, false, false>);
    set(hgemm2_lp_128x128_kernel<3, true, false>);
    set(hgemm2_lp_128x128_kernel<5, true, false>);
    set(hgemm2f_hp_fcat_64x128_128c_kernel<3>);
    set(hgemm2f_hp_fcat_64x128_128c_kernel<5>);
    // R5 #5 FP32-acc cross-term kernels (pro GPUs sm_80/90/100 or LOUP_H2_FP32X=1)
    set(hgemm2f_64x64_kernel<0, false, true>);
    set(hgemm2f_64x64_kernel<0, true, true>);
    set(hgemm2f_64x64_kernel<-1, false, true>);
    set(hgemm2f_64x64_kernel<-1, true, true>);
    set(hgemm2f_64x64_kernel<3, true, true>);
    set(hgemm2f_64x64_kernel<5, true, true>);
    set(hgemm2f_64x64_kernel<7, true, true>);
    set(hgemm2f_64x128_256s_kernel<0, false, false, true>);
    set(hgemm2f_64x128_256s_kernel<0, true, false, true>);
    set(hgemm2f_64x128_256s_kernel<-1, false, false, true>);
    set(hgemm2f_64x128_256s_kernel<3, false, false, true>);
    set(hgemm2f_64x128_256s_kernel<3, true, false, true>);
    set(hgemm2f_64x128_256s_kernel<5, false, false, true>);
    set(hgemm2f_64x128_256s_kernel<5, true, false, true>);
    set(hgemm2f_64x128_256s_kernel<7, false, false, true>);
    set(hgemm2f_64x128_256s_kernel<7, true, false, true>);
    set(hgemm2f_64x128_256s_kernel<3, false, true, true>);
    set(hgemm2f_64x128_256s_kernel<5, false, true, true>);
    set(hgemm2f_hp_fcat_64x128_256s_kernel<3, true>);
    set(hgemm2f_hp_fcat_64x128_256s_kernel<5, true>);
    set(hgemm2_64x128_kernel<1, false, true>);
    set(hgemm2_64x128_kernel<3, false, true>);
    set(hgemm2_64x128_kernel<5, false, true>);
    set(hgemm2_64x128_kernel<7, false, true>);
    set(hgemm2_64x128_kernel<3, true, true>);
    set(hgemm2_64x128_kernel<5, true, true>);
    set(hgemm2f_lp_128x128_h16_kernel<1, false>);
    set(hgemm2f_lp_128x128_h16_kernel<2, false>);
    set(hgemm2f_lp_128x128_h16_kernel<1, true>);
    set(hgemm2f_lp_128x128_h16_kernel<2, true>);
    set(hgemm2f_lp_64x128_h16_kernel<1, false>);
    set(hgemm2f_lp_64x128_h16_kernel<2, false>);
    set(hgemm2f_lp_64x128_h16_kernel<1, true>);
    set(hgemm2f_lp_64x128_h16_kernel<2, true>);
    auto set_lp = [&](auto lp_tag) {
        constexpr int LP = decltype(lp_tag)::value;
        set(hgemm2f_lp_64x128_kernel<LP, 0, false, false>);
        set(hgemm2f_lp_64x128_kernel<LP, 0, true, false>);
        set(hgemm2f_lp_64x128_kernel<LP, -1, true, false>);
        set(hgemm2f_lp_64x128_kernel<LP, 3, true, false>);
        set(hgemm2f_lp_64x128_kernel<LP, 5, true, false>);
        set(hgemm2f_lp_64x128_kernel<LP, 7, true, false>);
        set(hgemm2f_lp_64x128_kernel<LP, 3, true, true>);
        set(hgemm2f_lp_64x128_kernel<LP, 5, true, true>);
        set(hgemm2f_lp_64x64_kernel<LP, 0, true>);
        set(hgemm2f_lp_64x64_kernel<LP, -1, true>);
        if constexpr (LP <= 3) {
            set(hgemm2_lp_64x128_kernel<LP, 1, false>);
            set(hgemm2_lp_64x128_kernel<LP, 3, false>);
            set(hgemm2_lp_64x128_kernel<LP, 5, false>);
            set(hgemm2_lp_64x128_kernel<LP, 7, false>);
            set(hgemm2_lp_64x128_kernel<LP, 3, true>);
            set(hgemm2_lp_64x128_kernel<LP, 5, true>);
        }
    };
    set_lp(std::integral_constant<int, 1>{});
    set_lp(std::integral_constant<int, 2>{});
    set_lp(std::integral_constant<int, 3>{});
    set_lp(std::integral_constant<int, 4>{});
}

template <int LP>
bool launch_lp_f32a_impl(int M, int N, int K, const float* A, float sA, const __half* b, float oscale, float* C,
                         float beta, const GateArgs& ga, int deg_arg, cudaStream_t stream) {
    GateArgs ge = ga;
    float os = oscale;
    if constexpr (LP == 4) {
        os = oscale * sA;
        if (deg_arg < 0 && ge.c2) ge.os2 = ga.os2 * sA;
    }
    if constexpr (LP == 1) {
        if (ga.a_h16) {
            const bool plain_rows = (deg_arg < 0) && (ga.rdeg == 0) && !ga.c2 && !ga.dD && (ga.c1_h16_scale == 0.0f);
            const int eff_deg = plain_rows ? 0 : deg_arg;
            if (eff_deg == 0 && h2_lp_cublas_n96_enabled() && s_lp_cublas && (N % 128 != 0) && (K % 32 == 0) && M >= 512) {
                cublasSetStream(s_lp_cublas, stream);
                const float alpha_v = os, beta_v = beta;
                if (cublasGemmEx(s_lp_cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha_v, b, CUDA_R_16F, K, A,
                                 CUDA_R_16F, K, &beta_v, C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F,
                                 CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS)
                    return true;
            }
            const bool use64_h = (eff_deg <= 0) && ((N % 128 != 0) || (M < 4096 && N <= 256) ||
                                                    (eff_deg < 0 && ga.c2 && (ga.n1 % 128 != 0)));
            if (use64_h) {
                const dim3 g((N + 63) / 64, (M + 63) / 64);
                if (eff_deg == 0)
                    hgemm2f_lp_64x64_kernel<1, 0, true, true><<<g, 128, 16384, stream>>>(M, N, K, A, sA, b, os, C, beta, ge);
                else
                    hgemm2f_lp_64x64_kernel<1, -1, true, true><<<g, 128, 16384, stream>>>(M, N, K, A, sA, b, os, C, 0.0f, ge);
                return true;
            }
            const bool tail128_h = (N % 128 != 0) || (K % 32 != 0) || (beta != 0.0f);
            if (eff_deg == 0 && !tail128_h &&
                (((M >= 20000 && N >= 512) || (M >= 4096 && N >= 1024)) ||
                 (h2_lp_128x128_enabled() && M >= 4096 && N >= 128))) {
                const dim3 g128(N / 128, (M + 127) / 128);
                hgemm2f_lp_128x128_kernel<true><<<g128, 256, 32768, stream>>>(M, N, K, A, sA, b, os, C);
                return true;
            }
            const dim3 g((N + 127) / 128, (M + 63) / 64);
            if (eff_deg == 0) {
                if (tail128_h)
                    ::loup::pdl_launch(&hgemm2f_lp_64x128_kernel<1, 0, true, false, true>, g, 256, 24576, stream, M, N, K, A, sA, b, os, C, beta, ge);
                else
                    ::loup::pdl_launch(&hgemm2f_lp_64x128_kernel<1, 0, false, false, true>, g, 256, 24576, stream, M, N, K, A, sA, b, os, C, 0.0f, ge);
            } else if (eff_deg == 1) {
                ::loup::pdl_launch(&hgemm2f_lp_64x128_kernel<1, 3, true, false, true>, g, 256, 24576, stream, M, N, K, A, sA, b, os, C, 0.0f, ge);
            } else if (eff_deg == 2) {
                ::loup::pdl_launch(&hgemm2f_lp_64x128_kernel<1, 5, true, false, true>, g, 256, 24576, stream, M, N, K, A, sA, b, os, C, 0.0f, ge);
            } else if (eff_deg == 3) {
                ::loup::pdl_launch(&hgemm2f_lp_64x128_kernel<1, 7, true, false, true>, g, 256, 24576, stream, M, N, K, A, sA, b, os, C, 0.0f, ge);
            } else {
                ::loup::pdl_launch(&hgemm2f_lp_64x128_kernel<1, -1, true, false, true>, g, 256, 24576, stream, M, N, K, A, sA, b, os, C, 0.0f, ge);
            }
            return true;
        }
    }
    const bool use64 = (deg_arg <= 0) && ((N % 128 != 0) || (M < 4096 && N <= 256) ||
                                          (deg_arg < 0 && ga.c2 && (ga.n1 % 128 != 0)));
    if (use64) {
        const dim3 g((N + 63) / 64, (M + 63) / 64);
        const int smem = (LP == 3) ? 24576 : 16384;
        if (deg_arg == 0)
            hgemm2f_lp_64x64_kernel<LP, 0, true><<<g, 128, smem, stream>>>(M, N, K, A, sA, b, os, C, beta, ge);
        else
            hgemm2f_lp_64x64_kernel<LP, -1, true><<<g, 128, smem, stream>>>(M, N, K, A, sA, b, os, C, 0.0f, ge);
        return true;
    }
    if (deg_arg < 0 && ga.c2 && (ga.n1 % 128 != 0)) return false;
    const bool tail128 = (N % 128 != 0) || (K % 32 != 0) || (beta != 0.0f);
    if constexpr (LP == 1) {
        if (deg_arg == 0 && !tail128 &&
            (((M >= 20000 && N >= 512) || (M >= 4096 && N >= 1024)) ||
             (h2_lp_128x128_enabled() && M >= 4096 && N >= 128))) {
            const dim3 g128(N / 128, (M + 127) / 128);
            hgemm2f_lp_128x128_kernel<false><<<g128, 256, 32768, stream>>>(M, N, K, A, sA, b, os, C);
            return true;
        }
    }
    const dim3 g((N + 127) / 128, (M + 63) / 64);
    const int smem = (LP == 3) ? 32768 : 24576;
    if (deg_arg == 0) {
        if (tail128) ::loup::pdl_launch(&hgemm2f_lp_64x128_kernel<LP, 0, true, false>, g, 256, smem, stream, M, N, K, A, sA, b, os, C, beta, ge);
        else ::loup::pdl_launch(&hgemm2f_lp_64x128_kernel<LP, 0, false, false>, g, 256, smem, stream, M, N, K, A, sA, b, os, C, 0.0f, ge);
        return true;
    }
    if (deg_arg < 0) {
        ::loup::pdl_launch(&hgemm2f_lp_64x128_kernel<LP, -1, true, false>, g, 256, smem, stream, M, N, K, A, sA, b, os, C, 0.0f, ge);
        return true;
    }
    if (ga.lin_l) {
        if (deg_arg == 1) ::loup::pdl_launch(&hgemm2f_lp_64x128_kernel<LP, 3, true, true>, g, 256, smem, stream, M, N, K, A, sA, b, os, nullptr, 0.0f, ge);
        else ::loup::pdl_launch(&hgemm2f_lp_64x128_kernel<LP, 5, true, true>, g, 256, smem, stream, M, N, K, A, sA, b, os, nullptr, 0.0f, ge);
        return true;
    }
    if (deg_arg == 1) ::loup::pdl_launch(&hgemm2f_lp_64x128_kernel<LP, 3, true, false>, g, 256, smem, stream, M, N, K, A, sA, b, os, nullptr, 0.0f, ge);
    else if (deg_arg == 2) ::loup::pdl_launch(&hgemm2f_lp_64x128_kernel<LP, 5, true, false>, g, 256, smem, stream, M, N, K, A, sA, b, os, nullptr, 0.0f, ge);
    else ::loup::pdl_launch(&hgemm2f_lp_64x128_kernel<LP, 7, true, false>, g, 256, smem, stream, M, N, K, A, sA, b, os, nullptr, 0.0f, ge);
    return true;
}

template <bool FP32X = false>
bool launch_hp_64x64_impl(int M, int N, int K, const float* A, float sA, const __half* b, float oscale, float* C,
                          float beta, const GateArgs& ga, int deg_arg, cudaStream_t stream) {
    if (deg_arg > 0 && ga.lin_l) return false;
    const dim3 g((N + 63) / 64, (M + 63) / 64);
    const bool tail64 = (N % 64 != 0) || (K % 32 != 0) || (beta != 0.0f);
    if (deg_arg == 0) {
        if (tail64) ::loup::pdl_launch(&hgemm2f_64x64_kernel<0, true, FP32X>, g, 128, 32768, stream, M, N, K, A, sA, b, oscale, C, beta, ga);
        else ::loup::pdl_launch(&hgemm2f_64x64_kernel<0, false, FP32X>, g, 128, 32768, stream, M, N, K, A, sA, b, oscale, C, 0.0f, ga);
        return true;
    }
    if (deg_arg < 0) {
        if (tail64) ::loup::pdl_launch(&hgemm2f_64x64_kernel<-1, true, FP32X>, g, 128, 32768, stream, M, N, K, A, sA, b, oscale, C, 0.0f, ga);
        else ::loup::pdl_launch(&hgemm2f_64x64_kernel<-1, false, FP32X>, g, 128, 32768, stream, M, N, K, A, sA, b, oscale, C, 0.0f, ga);
        return true;
    }
    if (deg_arg == 1) ::loup::pdl_launch(&hgemm2f_64x64_kernel<3, true, FP32X>, g, 128, 32768, stream, M, N, K, A, sA, b, oscale, nullptr, 0.0f, ga);
    else if (deg_arg == 2) ::loup::pdl_launch(&hgemm2f_64x64_kernel<5, true, FP32X>, g, 128, 32768, stream, M, N, K, A, sA, b, oscale, nullptr, 0.0f, ga);
    else ::loup::pdl_launch(&hgemm2f_64x64_kernel<7, true, FP32X>, g, 128, 32768, stream, M, N, K, A, sA, b, oscale, nullptr, 0.0f, ga);
    return true;
}

bool launch_hp_64x64(int M, int N, int K, const float* A, float sA, const __half* b, float oscale, float* C,
                     float beta, const GateArgs& ga, int deg_arg, cudaStream_t stream) {
    return launch_hp_64x64_impl<false>(M, N, K, A, sA, b, oscale, C, beta, ga, deg_arg, stream);
}

template <bool FP32X = false>
bool launch_hp_64x128_256s_impl(int M, int N, int K, const float* A, float sA, const __half* b, float oscale, float* C,
                                float beta, const GateArgs& ga, int deg_arg, cudaStream_t stream) {
    if (N % 128 != 0) return false;
    if (deg_arg < 0 && ga.c2 && (ga.n1 % 128 != 0)) return false;
    const dim3 g(N / 128, (M + 63) / 64);
    const bool tail128 = (K % 32 != 0) || (beta != 0.0f);
    if (deg_arg == 0) {
        if (tail128) ::loup::pdl_launch(&hgemm2f_64x128_256s_kernel<0, true, false, FP32X>, g, 256, 49152, stream, M, N, K, A, sA, b, oscale, C, beta, ga);
        else ::loup::pdl_launch(&hgemm2f_64x128_256s_kernel<0, false, false, FP32X>, g, 256, 49152, stream, M, N, K, A, sA, b, oscale, C, 0.0f, ga);
        return true;
    }
    if (deg_arg < 0) {
        if (tail128) return false;
        ::loup::pdl_launch(&hgemm2f_64x128_256s_kernel<-1, false, false, FP32X>, g, 256, 49152, stream, M, N, K, A, sA, b, oscale, C, 0.0f, ga);
        return true;
    }
    if (ga.lin_l) {
        if (tail128) return false;
        if (deg_arg == 1) ::loup::pdl_launch(&hgemm2f_64x128_256s_kernel<3, false, true, FP32X>, g, 256, 49152, stream, M, N, K, A, sA, b, oscale, nullptr, 0.0f, ga);
        else ::loup::pdl_launch(&hgemm2f_64x128_256s_kernel<5, false, true, FP32X>, g, 256, 49152, stream, M, N, K, A, sA, b, oscale, nullptr, 0.0f, ga);
        return true;
    }
    if (tail128) {
        if (deg_arg == 1) ::loup::pdl_launch(&hgemm2f_64x128_256s_kernel<3, true, false, FP32X>, g, 256, 49152, stream, M, N, K, A, sA, b, oscale, nullptr, 0.0f, ga);
        else if (deg_arg == 2) ::loup::pdl_launch(&hgemm2f_64x128_256s_kernel<5, true, false, FP32X>, g, 256, 49152, stream, M, N, K, A, sA, b, oscale, nullptr, 0.0f, ga);
        else ::loup::pdl_launch(&hgemm2f_64x128_256s_kernel<7, true, false, FP32X>, g, 256, 49152, stream, M, N, K, A, sA, b, oscale, nullptr, 0.0f, ga);
    } else {
        if (deg_arg == 1) ::loup::pdl_launch(&hgemm2f_64x128_256s_kernel<3, false, false, FP32X>, g, 256, 49152, stream, M, N, K, A, sA, b, oscale, nullptr, 0.0f, ga);
        else if (deg_arg == 2) ::loup::pdl_launch(&hgemm2f_64x128_256s_kernel<5, false, false, FP32X>, g, 256, 49152, stream, M, N, K, A, sA, b, oscale, nullptr, 0.0f, ga);
        else ::loup::pdl_launch(&hgemm2f_64x128_256s_kernel<7, false, false, FP32X>, g, 256, 49152, stream, M, N, K, A, sA, b, oscale, nullptr, 0.0f, ga);
    }
    return true;
}

bool launch_hp_64x128_256s(int M, int N, int K, const float* A, float sA, const __half* b, float oscale, float* C,
                           float beta, const GateArgs& ga, int deg_arg, cudaStream_t stream) {
    return launch_hp_64x128_256s_impl<false>(M, N, K, A, sA, b, oscale, C, beta, ga, deg_arg, stream);
}

bool launch_hp_64x128_128c(int M, int N, int K, const float* A, float sA, const __half* b, float oscale, float* C,
                           float beta, int deg_arg, cudaStream_t stream) {
    if (deg_arg != 0 || N % 128 != 0) return false;
    const dim3 g(N / 128, (M + 63) / 64);
    const bool tail128 = (K % 32 != 0) || (beta != 0.0f);
    if (tail128) hgemm2f_64x128_128c_kernel<true><<<g, 128, 49152, stream>>>(M, N, K, A, sA, b, oscale, C, beta);
    else hgemm2f_64x128_128c_kernel<false><<<g, 128, 49152, stream>>>(M, N, K, A, sA, b, oscale, C, 0.0f);
    return true;
}

// Entry hook for hgemm2_f32a_variant / rows / gate / wide.
// deg_arg: 0 = plain, -1 = rows, 1/2/3 = gate_fwd degree l.
bool hgemm2_tiles_try_f32a(int M, int N, int K, const float* A, float sA, const __half* b, float oscale, float* C,
                           float beta, const GateArgs& ga, int deg_arg, cudaStream_t stream, bool from_wide = false) {
    const H2LowPrecMode lp = parse_h2_low_prec_mode();
    const H2LabMode lm = parse_h2_lab_mode();
    if (lp == H2LowPrecMode::Off && lm == H2LabMode::Stock && !h2_fp32x_enabled()) return false;
    if (N % 16 != 0 || K % 16 != 0) return false;

    int cc = 0, sms = 0;
    h2_dev_cc_sms(cc, sms);
    h2_debug_log_once(lm, lp, cc, sms);

    // 0. R5 #3 Forward K-Concat W_lin|W_res (deg 1 or 2, aligned N%128==0, K1%32==0, K2%32==0)
    if (deg_arg > 0 && ga.kcat_B2 != nullptr) {
        if (N % 128 != 0 || K % 32 != 0 || ga.kcat_K2 % 32 != 0) return false;
        const dim3 g(N / 128, (M + 63) / 64);
        if (lp == H2LowPrecMode::FP16) {
            if (deg_arg == 1) {
                if (h2_lp_fcat_128_enabled() && M >= 4096) {
                    const dim3 g128(N / 128, (M + 127) / 128);
                    ::loup::pdl_launch(&hgemm2f_lp_fcat_128x128_kernel<3>, g128, 256, 32768, stream, M, N, K, A, sA, b, oscale, ga);
                } else {
                    ::loup::pdl_launch(&hgemm2f_lp_fcat_64x128_kernel<3>, g, 256, 24576, stream, M, N, K, A, sA, b, oscale, ga);
                }
            } else if (deg_arg == 2) ::loup::pdl_launch(&hgemm2f_lp_fcat_64x128_kernel<5>, g, 256, 24576, stream, M, N, K, A, sA, b, oscale, ga);
            else return false;
            return true;
        }
        if (lp == H2LowPrecMode::Off) {
            if (h2_fp32x_enabled()) {
                if (deg_arg == 1) ::loup::pdl_launch(&hgemm2f_hp_fcat_64x128_256s_kernel<3, true>, g, 256, 49152, stream, M, N, K, A, sA, b, oscale, ga);
                else if (deg_arg == 2) ::loup::pdl_launch(&hgemm2f_hp_fcat_64x128_256s_kernel<5, true>, g, 256, 49152, stream, M, N, K, A, sA, b, oscale, ga);
                else return false;
            } else if (cc == 89 || cc == 80 || cc == 90) {
                if (deg_arg == 1) hgemm2f_hp_fcat_64x128_128c_kernel<3><<<g, 128, 49152, stream>>>(M, N, K, A, sA, b, oscale, ga);
                else if (deg_arg == 2) hgemm2f_hp_fcat_64x128_128c_kernel<5><<<g, 128, 49152, stream>>>(M, N, K, A, sA, b, oscale, ga);
                else return false;
            } else {
                if (deg_arg == 1) ::loup::pdl_launch(&hgemm2f_hp_fcat_64x128_256s_kernel<3, false>, g, 256, 49152, stream, M, N, K, A, sA, b, oscale, ga);
                else if (deg_arg == 2) ::loup::pdl_launch(&hgemm2f_hp_fcat_64x128_256s_kernel<5, false>, g, 256, 49152, stream, M, N, K, A, sA, b, oscale, ga);
                else return false;
            }
            return true;
        }
        return false;
    }

    // 1. Opt-in Low-Precision path takes priority when enabled (pruned dominated fp16_jam/bf16 instantiations)
    if (lp != H2LowPrecMode::Off) {
        switch (lp) {
            case H2LowPrecMode::FP16:    return launch_lp_f32a_impl<1>(M, N, K, A, sA, b, oscale, C, beta, ga, deg_arg, stream);
            case H2LowPrecMode::TwoMMA:  return launch_lp_f32a_impl<3>(M, N, K, A, sA, b, oscale, C, beta, ga, deg_arg, stream);
            default: break;
        }
    }

    // 1b. R5 #5 hgemm2_fp32x (pro GPUs sm_80/90/100 by default, or LOUP_H2_FP32X=1):
    // B_L panels were packed at 2^11, so all LP=0 foundation GEMMs dispatch to FP32X tiles (100% shape coverage).
    if (h2_fp32x_enabled()) {
        const bool prefer_256s = (N % 128 == 0) && ((M >= 4096 && K < 1024) || (M >= 10000));
        if (prefer_256s && launch_hp_64x128_256s_impl<true>(M, N, K, A, sA, b, oscale, C, beta, ga, deg_arg, stream))
            return true;
        if (launch_hp_64x64_impl<true>(M, N, K, A, sA, b, oscale, C, beta, ga, deg_arg, stream))
            return true;
        return launch_hp_64x128_256s_impl<true>(M, N, K, A, sA, b, oscale, C, beta, ga, deg_arg, stream);
    }

    // 2. Strict 3x-exact high-precision tile dispatch
    if (lm == H2LabMode::W2TOnly) return false;
    if (lm == H2LabMode::T64x64) return launch_hp_64x64(M, N, K, A, sA, b, oscale, C, beta, ga, deg_arg, stream);
    if (lm == H2LabMode::T64x128) return launch_hp_64x128_256s(M, N, K, A, sA, b, oscale, C, beta, ga, deg_arg, stream);
    if (lm == H2LabMode::T64x128C) return launch_hp_64x128_128c(M, N, K, A, sA, b, oscale, C, beta, deg_arg, stream);

    // H2LabMode::Auto — 3-arch calibrated hybrid selector (#42/#47/#54)
    if (cc >= 120) {
        // Blackwell sm_120 (188 SMs): 64x128_256S on saturated N%128==0, 64x64_128C on small-M / non-128-N / long-K
        const bool prefer_64x128 = (N % 128 == 0) && ((M >= 10000 && K % 32 == 0) || (N >= 512 && M >= 4096 && K < 1024 && K % 32 == 0));
        if (prefer_64x128 && launch_hp_64x128_256s(M, N, K, A, sA, b, oscale, C, beta, ga, deg_arg, stream)) return true;
        return launch_hp_64x64(M, N, K, A, sA, b, oscale, C, beta, ga, deg_arg, stream);
    }
    if (cc == 89) {
        // Ada / L4 sm_89: 64x128_256S on huge M; 64x128_128C where eligible, else stock
        // (64x64 regresses MH-1 5k by +1.71% mirrored ABBA on leto & +1.72% on murphy, 2026-12-18).
        if (M >= 40000 && N % 128 == 0 && launch_hp_64x128_256s(M, N, K, A, sA, b, oscale, C, beta, ga, deg_arg, stream))
            return true;
        return launch_hp_64x128_128c(M, N, K, A, sA, b, oscale, C, beta, deg_arg, stream);
    }
    if (cc == 80 || cc == 90) {
        // A100 sm_80 / H100 sm_90:
        //   - OMAT-0 (N<=384, K<=384): 64x128_128C on N%128==0 & M>=5000, 64x64_128C on N%128!=0 / M<5000 / Fold (-24.2%!)
        //   - MH-1 tall-K / non-128-N: 64x64_128C (-14%!), L0f K%32!=0: 64x128_128C, saturated 512x512: keep WIDE=1!
        if (N <= 384 && K <= 384) {
            if (N % 128 == 0 && M >= 5000 && !(M == 15000 && N == 128 && K == 128) &&
                launch_hp_64x128_128c(M, N, K, A, sA, b, oscale, C, beta, deg_arg, stream))
                return true;
            return launch_hp_64x64(M, N, K, A, sA, b, oscale, C, beta, ga, deg_arg, stream);
        }
        if ((K >= 1024 && M <= 8192) || (N % 128 != 0 && N < 384))
            return launch_hp_64x64(M, N, K, A, sA, b, oscale, C, beta, ga, deg_arg, stream);
        if (K % 32 != 0 && N % 128 == 0 && launch_hp_64x128_128c(M, N, K, A, sA, b, oscale, C, beta, deg_arg, stream))
            return true;
        (void)from_wide;
        return false;  // Keep A100's winning 128x64 WIDE=1 on saturated 512x512!
    }
    return false;
}

template <int LP, int DEG, bool RF>
void launch_lp_w2t_deg(int M, int N, int K, const __half* a, const __half* b, float oscale, const GateArgs& g,
                       cudaStream_t stream) {
    constexpr int MT = 64 / DEG * DEG;
    const dim3 grid(N / 128, (M + MT - 1) / MT);
    // Epilogue needs 64 * 136 * 4 + 512 = 35,328 B -> 36,864 B (36 KB); K-loop needs <= 32 KB.
    if constexpr (LP == 1) {
        const bool dl16 = (g.dl0_h16_scale != 0.0f) && (DEG == 1 || g.dl_h16_scale != 0.0f);
        const int min_m = (DEG == 1) ? 4096 : 8192;
        if (M >= min_m && N >= 128 && (N % 128 == 0) && h2_lp_128x128_enabled()) {
            constexpr int MT128 = 2 * (64 / DEG * DEG);
            const dim3 g128(N / 128, (M + MT128 - 1) / MT128);
            if (dl16)
                ::loup::pdl_launch(&hgemm2_lp_128x128_kernel<DEG, RF, true>, g128, 256, 36864, stream, M, N, K, a, b, oscale, g);
            else
                ::loup::pdl_launch(&hgemm2_lp_128x128_kernel<DEG, RF, false>, g128, 256, 36864, stream, M, N, K, a, b, oscale, g);
            return;
        }
        if (dl16) {
            ::loup::pdl_launch(&hgemm2_lp_64x128_kernel<1, DEG, RF, true>, grid, 256, 36864, stream, M, N, K, a, b, oscale, g);
            return;
        }
    }
    ::loup::pdl_launch(&hgemm2_lp_64x128_kernel<LP, DEG, RF, false>, grid, 256, 36864, stream, M, N, K, a, b, oscale, g);
}

template <int DEG, bool RF>
void launch_hp_w2t_deg(int M, int N, int K, const __half* a, const __half* b, float oscale, float* C,
                       const GateArgs& g, cudaStream_t stream) {
    constexpr int MT = 64 / DEG * DEG;
    const dim3 grid(N / 128, (M + MT - 1) / MT);
    if (h2_fp32x_enabled())
        ::loup::pdl_launch(&hgemm2_64x128_kernel<DEG, RF, true>, grid, 256, 49152, stream, M, N, K, a, b, oscale, C, g);
    else
        ::loup::pdl_launch(&hgemm2_64x128_kernel<DEG, RF, false>, grid, 256, 49152, stream, M, N, K, a, b, oscale, C, g);
}

bool hgemm2_tiles_try_w2t(int l, int M, int N, int K, const __half* a, const __half* b, float oscale, float* C,
                          const GateArgs& g, cudaStream_t stream) {
    if (l < 0 || N % 128 != 0) return false;
    const H2LowPrecMode lp = parse_h2_low_prec_mode();
    const H2LabMode lm = parse_h2_lab_mode();
    if (lp == H2LowPrecMode::Off && lm == H2LabMode::Stock && !h2_fp32x_enabled()) return false;

    int cc = 0, sms = 0;
    h2_dev_cc_sms(cc, sms);
    h2_debug_log_once(lm, lp, cc, sms);

    // 1. Opt-in Low-Precision W2T + gate_bwd (BF16 maps to 1xFP16 since dmsgf is already FP16 H-panel)
    if (lp != H2LowPrecMode::Off) {
        auto go_lp = [&](auto lp_tag) {
            constexpr int LP = decltype(lp_tag)::value;
            if (l == 0) launch_lp_w2t_deg<LP, 1, false>(M, N, K, a, b, oscale, g, stream);
            else if (l == 1) {
                if (g.rform) launch_lp_w2t_deg<LP, 3, true>(M, N, K, a, b, oscale, g, stream);
                else launch_lp_w2t_deg<LP, 3, false>(M, N, K, a, b, oscale, g, stream);
            } else if (l == 2) {
                if (g.rform) launch_lp_w2t_deg<LP, 5, true>(M, N, K, a, b, oscale, g, stream);
                else launch_lp_w2t_deg<LP, 5, false>(M, N, K, a, b, oscale, g, stream);
            } else {
                launch_lp_w2t_deg<LP, 7, false>(M, N, K, a, b, oscale, g, stream);
            }
        };
        if (lp == H2LowPrecMode::FP16) go_lp(std::integral_constant<int, 1>{});
        else go_lp(std::integral_constant<int, 3>{});
        return true;
    }

    // 2. High-precision W1_64x128_256 (avoid sm_80 wide N>256 STACK:8 dip on MH-1; always on when FP32X is active)
    const bool force_w2t = (lm == H2LabMode::T64x128 || lm == H2LabMode::W2TOnly) || h2_fp32x_enabled();
    const bool auto_w2t = (lm == H2LabMode::Auto) && (cc >= 120 || ((cc == 80 || cc == 90) && l <= 2 && N <= 256));
    if (!force_w2t && !auto_w2t) return false;

    if (l == 0) launch_hp_w2t_deg<1, false>(M, N, K, a, b, oscale, C, g, stream);
    else if (l == 1) {
        if (g.rform) launch_hp_w2t_deg<3, true>(M, N, K, a, b, oscale, C, g, stream);
        else launch_hp_w2t_deg<3, false>(M, N, K, a, b, oscale, C, g, stream);
    } else if (l == 2) {
        if (g.rform) launch_hp_w2t_deg<5, true>(M, N, K, a, b, oscale, C, g, stream);
        else launch_hp_w2t_deg<5, false>(M, N, K, a, b, oscale, C, g, stream);
    } else {
        launch_hp_w2t_deg<7, false>(M, N, K, a, b, oscale, C, g, stream);
    }
    return true;
}
#endif  // !defined(LOUP_HIP)
