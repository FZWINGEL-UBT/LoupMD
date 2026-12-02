// Loup-T: fused force pass of layer 1 for one-layer students (layer 2 none), SIMT, one warp per receiver.
// One launch does, per atom i: its edges -> G_i (lane-owned entries) -> A_l = G C1_l -> soft norm -> PQ_l = Ah Wp_l^T
// -> features -> norm -> MLP -> E_i, then the reverse of the same chain to dG_i, then the edges again for
// g_e = dE_i / dvec_e. Nothing per atom goes to global memory but E_i and the g_e. Same math as the unfused path of
// loupt.cu (Model::forward / reverse_forces), which checks it (--bench).
#pragma once

#include "loupt_kernels.cuh"

namespace loupt {

template <typename T>
struct FusedL1 {
    const T* C1[kNL];   // [S * S*nb, C]   (rows zi*SN + s*nb + n)
    const T* C1T[kNL];  // [S, C, S*nb]    C1T[(zi*C + c)*SN + sn] = C1[(zi*SN + sn)*C + c]
    const T* Wp[kNL];   // [np_l, C]
    const T* WpT[kNL];  // [C, np_l]
    const T* W1;      // [H, Din]
    const T* W1T;     // [Din, H]
    const T* alpha;   // [S, H]
    const T* u;       // [S, H]
    const T* mu;      // [Din]
    const T* istd;    // [Din]
    T scale, c0, K, rc, warp;
    int softnorm;
};

// per-warp shared layout, in elements of T
struct FusedSmem {
    int Y, P, Sp;     // edge staging [32 nlm], [32 nb], [32]   (union with X, Z)
    int X, Z;         // [Din], [H]
    int G;            // [nlm SN]  (G, then dG)
    int A;            // [nlm ldA] (Ah, then Ab)
    int PQ, PQb;      // [sum_l (2l+1) np_l]
    int pqoff[kNL];
    int ldA, per_warp;
};

inline FusedSmem fused_layout(const Dims& D, const ProjLayout& P) {
    FusedSmem L{};
    const int SN = D.S * D.nb;
    L.ldA = D.C + 1;
    int o = 0;
    L.Y = o; L.P = L.Y + 32 * D.nlm; L.Sp = L.P + 32 * D.nb;
    const int stage = 32 * (D.nlm + D.nb + 1);
    L.X = 0; L.Z = D.Din;
    o = std::max(stage, D.Din + D.H);
    L.G = o; o += D.nlm * SN;
    L.A = o; o += D.nlm * L.ldA;
    int pq = 0;
    for (int l = 1; l <= D.L; ++l) { L.pqoff[l] = pq; pq += (2 * l + 1) * P.np[l]; }
    L.PQ = o; o += pq;
    L.PQb = o; o += pq;
    L.per_warp = (o + 3) & ~3;
    return L;
}

template <typename T, int GP, int CPL>
__global__ void __launch_bounds__(128) kf_l1(int N, Dims D, ProjLayout P, FusedL1<T> w, FusedSmem L, const int* __restrict__ row,
                                             const int* __restrict__ snd, const int* __restrict__ zsp, const T* __restrict__ vec,
                                             const T* __restrict__ sw, T* __restrict__ Eml, T* __restrict__ g) {
    extern __shared__ unsigned char smem_raw[];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, warps = blockDim.x >> 5;
    const int i = blockIdx.x * warps + wid;
    if (i >= N) return;
    T* sm = reinterpret_cast<T*>(smem_raw) + (size_t)wid * L.per_warp;
    T* sY = sm + L.Y;
    T* sP = sm + L.P;
    T* sS = sm + L.Sp;
    T* sX = sm + L.X;
    T* sZ = sm + L.Z;
    T* sG = sm + L.G;
    T* sA = sm + L.A;
    T* sPQ = sm + L.PQ;
    T* sPQb = sm + L.PQb;
    const int nlm = D.nlm, nb = D.nb, SN = D.S * nb, NG = nlm * SN, C = D.C, ldA = L.ldA, H = D.H, Din = D.Din, K2 = D.K2,
              K3 = D.K3;
    const int zi = zsp[i];
    const int e0 = row[i], e1 = row[i + 1];

    // ---------------------------------------------------------------- G_i[lm, s, n] = sum_e Y_lm phi_n [s_j = s]
    int elm[GP], es[GP], en[GP];
#pragma unroll
    for (int t = 0; t < GP; ++t) {
        const int k = lane + 32 * t;
        const int kk = k < NG ? k : 0;
        elm[t] = kk / SN;
        const int r = kk % SN;
        es[t] = k < NG ? r / nb : -1;
        en[t] = r % nb;
    }
    T acc[GP];
#pragma unroll
    for (int t = 0; t < GP; ++t) acc[t] = (T)0;
    for (int c0 = e0; c0 < e1; c0 += 32) {
        const int ne = min(32, e1 - c0);
        if (lane < ne) {
            const int e = c0 + lane;
            const T vx = vec[3 * e], vy = vec[3 * e + 1], vz = vec[3 * e + 2];
            const T r = tsqrt(vx * vx + vy * vy + vz * vz), ir = (T)1 / r;
            T Y[kMaxLM], phi[kMaxNB], dphi[kMaxNB];
            sh_poly<T, T>(vx * ir, vy * ir, vz * ir, D.L, Y);
            radial<T>(r, w.rc, w.warp, nb, phi, dphi);
#pragma unroll
            for (int lm = 0; lm < kMaxLM; ++lm)
                if (lm < nlm) sY[lane * nlm + lm] = Y[lm];
#pragma unroll
            for (int n = 0; n < kMaxNB; ++n)
                if (n < nb) sP[lane * nb + n] = phi[n];
            sS[lane] = (T)zsp[snd[e]];
        }
        __syncwarp();
        for (int q = 0; q < ne; ++q) {
            const int sq = (int)sS[q];
            const T* yq = sY + q * nlm;
            const T* pq = sP + q * nb;
#pragma unroll
            for (int t = 0; t < GP; ++t)
                if (es[t] == sq) acc[t] += yq[elm[t]] * pq[en[t]];
        }
        __syncwarp();
    }
#pragma unroll
    for (int t = 0; t < GP; ++t) {
        const int k = lane + 32 * t;
        if (k < NG) sG[k] = acc[t];
    }
    __syncwarp();

    // ---------------------------------------------------------------- A_l[m, c] = sum_sn G[l^2 + m, sn] C1_l[zi SN + sn, c]
    T A[kMaxLM][CPL];
#pragma unroll
    for (int lm = 0; lm < kMaxLM; ++lm)
#pragma unroll
        for (int j = 0; j < CPL; ++j) A[lm][j] = (T)0;
#pragma unroll
    for (int l = 0; l < kNL; ++l) {
        if (l <= D.L) {
            const T* c1 = w.C1[l] + (size_t)zi * SN * C;
            for (int sn = 0; sn < SN; ++sn) {
                T wv[CPL];
#pragma unroll
                for (int j = 0; j < CPL; ++j) wv[j] = c1[(size_t)sn * C + lane + 32 * j];
#pragma unroll
                for (int m = 0; m < 2 * l + 1; ++m) {
                    const T gg = sG[(l * l + m) * SN + sn];
#pragma unroll
                    for (int j = 0; j < CPL; ++j) A[l * l + m][j] += gg * wv[j];
                }
            }
        }
    }
    // ---------------------------------------------------------------- soft norm
    T sq = (T)0;
#pragma unroll
    for (int lm = 0; lm < kMaxLM; ++lm)
#pragma unroll
        for (int j = 0; j < CPL; ++j) sq += A[lm][j] * A[lm][j];
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    const T DA = (T)(nlm * C);
    const T q = sq / DA;
    T F = (T)1, F1 = (T)0, F2 = (T)0;
    if (w.softnorm) sn_F<T>(q, w.c0, w.K, F, F1, F2);
#pragma unroll
    for (int lm = 0; lm < kMaxLM; ++lm)
        if (lm < nlm)
#pragma unroll
            for (int j = 0; j < CPL; ++j) sA[lm * ldA + lane + 32 * j] = F * A[lm][j];
    __syncwarp();
    // ---------------------------------------------------------------- PQ_l = Ah_l Wp_l^T
    for (int l = 1; l <= D.L; ++l) {
        const int np = P.np[l];
        const T* wpt = w.WpT[l];
        T* pq = sPQ + L.pqoff[l];
        for (int kk = lane; kk < np; kk += 32) {
            T s[7];
#pragma unroll
            for (int m = 0; m < 7; ++m) s[m] = (T)0;
            for (int c = 0; c < C; ++c) {
                const T wv = wpt[(size_t)c * np + kk];
#pragma unroll
                for (int m = 0; m < 7; ++m)
                    if (m < 2 * l + 1) s[m] += sA[(l * l + m) * ldA + c] * wv;
            }
#pragma unroll
            for (int m = 0; m < 7; ++m)
                if (m < 2 * l + 1) pq[m * np + kk] = s[m];
        }
    }
    __syncwarp();
    // ---------------------------------------------------------------- features X = [Ah0 | d_l | t112 | t222], then (X - mu) istd
#pragma unroll
    for (int j = 0; j < CPL; ++j) sX[lane + 32 * j] = F * A[0][j];
    for (int k = lane; k < D.L * K2; k += 32) {
        const int l = 1 + k / K2, kk = k % K2, np = P.np[l];
        const T* pq = sPQ + L.pqoff[l];
        T s = (T)0;
        for (int m = 0; m < 2 * l + 1; ++m) s += pq[m * np + kk] * pq[m * np + K2 + kk];
        sX[C + k] = s;
    }
    if (D.n3) {
        const int np1 = P.np[1], np2 = P.np[2], o1 = 2 * K2;
        const T* pq1 = sPQ + L.pqoff[1];
        const T* pq2 = sPQ + L.pqoff[2];
        for (int k = lane; k < 2 * K3; k += 32) {
            const int path = k / K3, kk = k % K3;
            T out;
            if (path == 0) {
                T p[3], qv[3], M[9];
                for (int m = 0; m < 3; ++m) { p[m] = pq1[m * np1 + o1 + kk]; qv[m] = pq1[m * np1 + o1 + K3 + kk]; }
                l2mat<T>(pq2 + o1 + kk, np2, M);
                out = (T)0;
                for (int a = 0; a < 3; ++a) out += p[a] * (M[3 * a] * qv[0] + M[3 * a + 1] * qv[1] + M[3 * a + 2] * qv[2]);
            } else {
                const int oa = o1 + K3, ob = oa + K3, oc = ob + K3;
                T MA[9], MB[9], MC[9], AB[9];
                l2mat<T>(pq2 + oa + kk, np2, MA);
                l2mat<T>(pq2 + ob + kk, np2, MB);
                l2mat<T>(pq2 + oc + kk, np2, MC);
                mm3<T>(MA, MB, AB);
                out = tr3<T>(AB, MC);
            }
            sX[C + D.L * K2 + k] = out;
        }
    }
    __syncwarp();
    for (int d = lane; d < Din; d += 32) sX[d] = (sX[d] - w.mu[d]) * w.istd[d];
    __syncwarp();
    // ---------------------------------------------------------------- MLP and head
    T z[4];
    T e = (T)0;
#pragma unroll
    for (int hj = 0; hj < 4; ++hj) {
        const int h = lane + 32 * hj;
        z[hj] = (T)0;
        if (h < H) {
            T s = (T)0;
            for (int d = 0; d < Din; ++d) s += sX[d] * w.W1T[(size_t)d * H + h];
            z[hj] = s + w.alpha[zi * H + h];
            e += w.u[zi * H + h] * silu<T>(z[hj]);
        }
    }
    for (int o = 16; o > 0; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
    if (lane == 0) Eml[i] = w.scale * e;

    // ================================================================ reverse
    const T swi = sw[i];
#pragma unroll
    for (int hj = 0; hj < 4; ++hj) {
        const int h = lane + 32 * hj;
        if (h < H) {
            T s1, s2;
            silu_d<T>(z[hj], s1, s2);
            sZ[h] = s1 * w.scale * swi * w.u[zi * H + h];
        }
    }
    __syncwarp();
    for (int d = lane; d < Din; d += 32) {  // Xb = (Zb W1) istd   (sX's Xn is dead)
        T s = (T)0;
        for (int h = 0; h < H; ++h) s += sZ[h] * w.W1[(size_t)h * Din + d];
        sX[d] = s * w.istd[d];
    }
    __syncwarp();
    // feature reverse -> PQb, Ahb_0
    for (int k = lane; k < D.L * K2; k += 32) {
        const int l = 1 + k / K2, kk = k % K2, np = P.np[l];
        const T* pq = sPQ + L.pqoff[l];
        T* pb = sPQb + L.pqoff[l];
        const T xb = sX[C + k];
        for (int m = 0; m < 2 * l + 1; ++m) {
            pb[m * np + kk] = xb * pq[m * np + K2 + kk];
            pb[m * np + K2 + kk] = xb * pq[m * np + kk];
        }
    }
    if (D.n3) {
        const int np1 = P.np[1], np2 = P.np[2], o1 = 2 * K2;
        const T* pq1 = sPQ + L.pqoff[1];
        const T* pq2 = sPQ + L.pqoff[2];
        T* pb1 = sPQb + L.pqoff[1];
        T* pb2 = sPQb + L.pqoff[2];
        for (int k = lane; k < 2 * K3; k += 32) {
            const int path = k / K3, kk = k % K3;
            const T xb = sX[C + D.L * K2 + k];
            if (path == 0) {
                T p[3], qv[3], M[9], Gm[9], rb[5];
                for (int m = 0; m < 3; ++m) { p[m] = pq1[m * np1 + o1 + kk]; qv[m] = pq1[m * np1 + o1 + K3 + kk]; }
                l2mat<T>(pq2 + o1 + kk, np2, M);
                for (int a = 0; a < 3; ++a) {
                    pb1[a * np1 + o1 + kk] = xb * (M[3 * a] * qv[0] + M[3 * a + 1] * qv[1] + M[3 * a + 2] * qv[2]);
                    pb1[a * np1 + o1 + K3 + kk] = xb * (M[a] * p[0] + M[3 + a] * p[1] + M[6 + a] * p[2]);
                }
                for (int a = 0; a < 3; ++a)
                    for (int b = 0; b < 3; ++b) Gm[3 * a + b] = xb * p[a] * qv[b];
                l2adj<T>(Gm, rb);
                for (int m = 0; m < 5; ++m) pb2[m * np2 + o1 + kk] = rb[m];
            } else {
                const int oa = o1 + K3, ob = oa + K3, oc = ob + K3;
                T MA[9], MB[9], MC[9];
                l2mat<T>(pq2 + oa + kk, np2, MA);
                l2mat<T>(pq2 + ob + kk, np2, MB);
                l2mat<T>(pq2 + oc + kk, np2, MC);
                auto tbar = [&](const T* P1, const T* P2, int off) {  // pb2[., off] = adj((P1 P2)^T) xb
                    T Y1[9], Yt[9], q5[5];
                    mm3<T>(P1, P2, Y1);
                    for (int a = 0; a < 3; ++a)
                        for (int b = 0; b < 3; ++b) Yt[3 * a + b] = xb * Y1[3 * b + a];
                    l2adj<T>(Yt, q5);
                    for (int m = 0; m < 5; ++m) pb2[m * np2 + off + kk] = q5[m];
                };
                tbar(MB, MC, oa);
                tbar(MC, MA, ob);
                tbar(MA, MB, oc);
            }
        }
    }
    __syncwarp();
    // Ahb_l = PQb_l Wp_l (l >= 1), Ahb_0 = Xb[0:C]
    T Ab[kMaxLM][CPL];
#pragma unroll
    for (int lm = 0; lm < kMaxLM; ++lm)
#pragma unroll
        for (int j = 0; j < CPL; ++j) Ab[lm][j] = (T)0;
#pragma unroll
    for (int j = 0; j < CPL; ++j) Ab[0][j] = sX[lane + 32 * j];
#pragma unroll
    for (int l = 1; l < kNL; ++l) {
        if (l <= D.L) {
            const int np = P.np[l];
            const T* wp = w.Wp[l];
            const T* pb = sPQb + L.pqoff[l];
            for (int k = 0; k < np; ++k) {
                T wv[CPL];
#pragma unroll
                for (int j = 0; j < CPL; ++j) wv[j] = wp[(size_t)k * C + lane + 32 * j];
#pragma unroll
                for (int m = 0; m < 2 * l + 1; ++m) {
                    const T b = pb[m * np + k];
#pragma unroll
                    for (int j = 0; j < CPL; ++j) Ab[l * l + m][j] += b * wv[j];
                }
            }
        }
    }
    // soft norm reverse: Ab = F Ahb + 2 A qb / DA, qb = F1 <A, Ahb>
    T s1 = (T)0;
#pragma unroll
    for (int lm = 0; lm < kMaxLM; ++lm)
#pragma unroll
        for (int j = 0; j < CPL; ++j) s1 += A[lm][j] * Ab[lm][j];
    for (int o = 16; o > 0; o >>= 1) s1 += __shfl_xor_sync(0xffffffffu, s1, o);
    const T qb = w.softnorm ? F1 * s1 : (T)0;
#pragma unroll
    for (int lm = 0; lm < kMaxLM; ++lm)
        if (lm < nlm)
#pragma unroll
            for (int j = 0; j < CPL; ++j) sA[lm * ldA + lane + 32 * j] = F * Ab[lm][j] + (T)2 * A[lm][j] * qb / DA;
    __syncwarp();
    // dG[lm, sn] = sum_c Ab[lm, c] C1_l[zi SN + sn, c]
#pragma unroll
    for (int t = 0; t < GP; ++t) {
        const int k = lane + 32 * t;
        if (k < NG) {
            const int lm = k / SN, sn = k % SN, l = l_of<T>(lm);
            const T* c1t = w.C1T[l] + (size_t)zi * C * SN + sn;
            const T* a = sA + lm * ldA;
            T s = (T)0;
            for (int c = 0; c < C; ++c) s += a[c] * c1t[(size_t)c * SN];
            acc[t] = s;
        }
    }
    __syncwarp();
#pragma unroll
    for (int t = 0; t < GP; ++t) {
        const int k = lane + 32 * t;
        if (k < NG) sG[k] = acc[t];
    }
    __syncwarp();
    // ---------------------------------------------------------------- edges: g_e = sum_{lm, n} dG[lm, s_j, n] d(Y_lm phi_n)/dvec_e
    for (int c0 = e0; c0 < e1; c0 += 32) {
        const int ee = c0 + lane;
        if (ee < e1) {
            EdgeGeo<T> geo;
            edge_geo<T>(vec + 3 * ee, w.rc, w.warp, nb, D.L, true, geo);
            const T* d = sG + zsp[snd[ee]] * nb;
            T gx = (T)0, gy = (T)0, gz = (T)0, bs = (T)0;
#pragma unroll
            for (int lm = 0; lm < kMaxLM; ++lm) {
                if (lm < nlm) {
                    const T* dl = d + lm * SN;
                    T a = (T)0, b = (T)0;
#pragma unroll
                    for (int n = 0; n < kMaxNB; ++n)
                        if (n < nb) { a += dl[n] * geo.phi[n]; b += dl[n] * geo.dphi[n]; }
                    gx += a * geo.gY[lm][0]; gy += a * geo.gY[lm][1]; gz += a * geo.gY[lm][2];
                    bs += b * geo.Y[lm];
                }
            }
            g[3 * ee + 0] = gx + bs * geo.u[0];
            g[3 * ee + 1] = gy + bs * geo.u[1];
            g[3 * ee + 2] = gz + bs * geo.u[2];
        }
    }
}

}  // namespace loupt
