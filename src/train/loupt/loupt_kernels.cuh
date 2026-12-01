// Loup-T native trainer: device kernels. Spec: plans/loup-t-spec.md.
// Conventions: per-atom matrices are row-major [rows, cols]; a "dual" array holds the primal rows followed by the
// tangent rows (rows R .. 2R-1). Edge e = (i <- j): rcv[e] = i, snd[e] = j, vec_e = x_i - x_j + shift.
#pragma once

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace loupt {

constexpr int kMaxS = 4;
constexpr int kMaxLM = 16;
constexpr int kMaxNB = 12;

template <typename T>
__device__ __forceinline__ T tsqrt(T x) { return sqrt(x); }
template <>
__device__ __forceinline__ float tsqrt<float>(float x) { return sqrtf(x); }
template <typename T>
__device__ __forceinline__ T texp(T x) { return exp(x); }
template <>
__device__ __forceinline__ float texp<float>(float x) { return expf(x); }

// ------------------------------------------------------------------------------ value + gradient numbers
template <typename T>
struct Dn {
    T v, d[3];
};
template <typename T>
__device__ __forceinline__ Dn<T> operator+(const Dn<T>& a, const Dn<T>& b) {
    return {a.v + b.v, {a.d[0] + b.d[0], a.d[1] + b.d[1], a.d[2] + b.d[2]}};
}
template <typename T>
__device__ __forceinline__ Dn<T> operator-(const Dn<T>& a, const Dn<T>& b) {
    return {a.v - b.v, {a.d[0] - b.d[0], a.d[1] - b.d[1], a.d[2] - b.d[2]}};
}
template <typename T>
__device__ __forceinline__ Dn<T> operator*(const Dn<T>& a, const Dn<T>& b) {
    return {a.v * b.v, {a.d[0] * b.v + a.v * b.d[0], a.d[1] * b.v + a.v * b.d[1], a.d[2] * b.v + a.v * b.d[2]}};
}
template <typename T>
__device__ __forceinline__ Dn<T> operator*(T s, const Dn<T>& a) {
    return {s * a.v, {s * a.d[0], s * a.d[1], s * a.d[2]}};
}
template <typename T>
__device__ __forceinline__ T val(const Dn<T>& a) { return a.v; }
template <typename T>
__device__ __forceinline__ T val(T a) { return a; }

// Spherical harmonics of fast_lrsk.analytical_sh_list (component-normalised), homogeneous polynomials in (x, y, z)
template <typename T, typename N>
__device__ __forceinline__ void sh_poly(const N& x, const N& y, const N& z, int L, N* out) {
    const T S3 = (T)1.7320508075688772, S5 = (T)2.23606797749979, S56 = (T)0.9128709291752769,
            S38 = (T)0.6123724356957945, C1 = (T)1.7320508075688772, C2 = (T)2.23606797749979,
            C3 = (T)2.6457513110645907;
    out[0] = (T)0 * x;
    // constant 1 (keeps N's type)
    if constexpr (sizeof(N) == sizeof(T)) {
        out[0] = (N)1;
    } else {
        out[0].v = (T)1; out[0].d[0] = out[0].d[1] = out[0].d[2] = (T)0;
    }
    if (L >= 1) { out[1] = C1 * x; out[2] = C1 * y; out[3] = C1 * z; }
    if (L >= 2) {
        const N y2 = y * y, x2z2 = x * x + z * z;
        const N s20 = S3 * (x * z), s21 = S3 * (x * y), s22 = y2 - (T)0.5 * x2z2, s23 = S3 * (y * z),
                s24 = ((T)0.5 * S3) * (z * z - x * x);
        out[4] = C2 * s20; out[5] = C2 * s21; out[6] = C2 * s22; out[7] = C2 * s23; out[8] = C2 * s24;
        if (L >= 3) {
            const N t4 = (T)4 * y2 - x2z2;
            out[9] = C3 * (S56 * (s20 * z + s24 * x));
            out[10] = C3 * (S5 * (s20 * y));
            out[11] = C3 * (S38 * (t4 * x));
            out[12] = C3 * ((T)0.5 * (y * ((T)2 * y2 - (T)3 * x2z2)));
            out[13] = C3 * (S38 * (z * t4));
            out[14] = C3 * (S5 * (s24 * y));
            out[15] = C3 * (S56 * (s24 * z - s20 * x));
        }
    }
}

template <typename T>
__device__ __forceinline__ int l_of(int lm) { return lm == 0 ? 0 : (lm < 4 ? 1 : (lm < 9 ? 2 : 3)); }

// radial basis phi_n(r) and dphi_n/dr (FastLR-SK _chebyshev)
template <typename T>
__device__ __forceinline__ void radial(T r, T rc, T warp, int nb, T* phi, T* dphi) {
    T t = r / rc;
    t = t < (T)0 ? (T)0 : (t > (T)1 ? (T)1 : t);
    const T t2 = t * t, t4 = t2 * t2, t5 = t4 * t, t6 = t5 * t, t7 = t6 * t;
    const T env = (t < (T)1) ? ((T)1 - (T)21 * t5 + (T)35 * t6 - (T)15 * t7) : (T)0;
    const T denv = (t < (T)1) ? (-(T)105 * t4 + (T)210 * t5 - (T)105 * t6) : (T)0;
    const T den = (T)1 + warp * t;
    const T w = ((T)1 + warp) * t / den;
    const T dw = ((T)1 + warp) / (den * den);
    const T x = (T)2 * w - (T)1, dx = (T)2 * dw;
    T tm2 = (T)1, tm1 = x, dm2 = (T)0, dm1 = (T)1;
    const T irc = (T)1 / rc;
#pragma unroll
    for (int n = 0; n < kMaxNB; ++n) {  // to the compile-time bound, so that phi / dphi stay in registers
        if (n < nb) {
            T tn, dn;
            if (n == 0) { tn = (T)1; dn = (T)0; }
            else if (n == 1) { tn = x; dn = (T)1; }
            else {
                tn = (T)2 * x * tm1 - tm2;
                dn = (T)2 * tm1 + (T)2 * x * dm1 - dm2;
                tm2 = tm1; tm1 = tn; dm2 = dm1; dm1 = dn;
            }
            phi[n] = tn * env;
            dphi[n] = (dn * dx * env + tn * denv) * irc;
        }
    }
}

// geometry of one edge: Y_lm, grad_vec Y_lm, phi, dphi, r, u
template <typename T>
struct EdgeGeo {
    T r, u[3];
    T Y[kMaxLM], gY[kMaxLM][3];
    T phi[kMaxNB], dphi[kMaxNB];
};
template <typename T>
__device__ __forceinline__ void edge_geo(const T* vec, T rc, T warp, int nb, int L, bool grad, EdgeGeo<T>& g) {
    const T vx = vec[0], vy = vec[1], vz = vec[2];
    g.r = tsqrt(vx * vx + vy * vy + vz * vz);
    const T ir = (T)1 / g.r;
    g.u[0] = vx * ir; g.u[1] = vy * ir; g.u[2] = vz * ir;
    const int nlm = (L + 1) * (L + 1);
    if (grad) {
        Dn<T> X{g.u[0], {(T)1, (T)0, (T)0}}, Yv{g.u[1], {(T)0, (T)1, (T)0}}, Z{g.u[2], {(T)0, (T)0, (T)1}};
        Dn<T> o[kMaxLM];
        sh_poly<T, Dn<T>>(X, Yv, Z, L, o);
#pragma unroll
        for (int lm = 0; lm < kMaxLM; ++lm) {
            if (lm < nlm) {
                const T l = (T)l_of<T>(lm);
                g.Y[lm] = o[lm].v;
#pragma unroll
                for (int k = 0; k < 3; ++k) g.gY[lm][k] = (o[lm].d[k] - l * o[lm].v * g.u[k]) * ir;
            }
        }
    } else {
        sh_poly<T, T>(g.u[0], g.u[1], g.u[2], L, g.Y);
    }
    radial<T>(g.r, rc, warp, nb, g.phi, g.dphi);
}

struct Dims {
    int S, L, nlm, nb, C, K2, K3, n3, H, Din;
    int var;       // 0 none, 1 B2-S, 2 B2-E, 3 B2-V, 4 B2-VT
    int Cm, Cv, nb2, H2, C2, K2e, D2f;
};

// ============================================================================== edge passes, layer 1
// G_i[lm, s, n] = sum_e b_e[lm, n] (mode 0); Gdot_i = sum_e (db_e/dvec_e) . w_e (mode 1), w_e = (v_j - v_i) + eps_g vec_e
// One warp per receiver. Each lane evaluates one edge's geometry (32 edges per chunk) and stages its factors in shared
// memory: mode 0 b = Y[lm] phi[n]; mode 1 db = Yd[lm] phi[n] + Yu[lm] dphi[n] (Yd = gY . w, Yu = Y (u . w)). Then every
// lane owns the (lm, n) slots lane, lane + 32, ... of the [S][nlm][nb] accumulator and adds the chunk's edges to them:
// no shared atomics (the old form issued nlm x nb atomics per lane and edge, all lanes on the same addresses).
// Shared memory per warp: edgeG_warp_smem(); launch through run_edge_G().
template <typename T, int MODE>
__host__ __device__ inline size_t edgeG_warp_smem(const Dims& D) {
    const size_t stage = (size_t)32 * (D.nlm + D.nb) * (MODE == 1 ? 2 : 1);
    return ((size_t)D.S * D.nlm * D.nb + stage) * sizeof(T) + 32 * sizeof(int);
}
template <typename T, int MODE>
__global__ void k_edge_G(int N, Dims D, T rc, T warp, const int* __restrict__ row, const int* __restrict__ snd,
                         const int* __restrict__ zsp, const T* __restrict__ vec, int mode, const T* __restrict__ v,
                         const T* __restrict__ eps, const int* __restrict__ afr, T* __restrict__ G) {
    extern __shared__ unsigned char smem_raw[];
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int warps = blockDim.x >> 5;
    const int i = blockIdx.x * warps + wid;
    const int nlm = D.nlm, nb = D.nb, blk1 = nlm * nb, blk = D.S * blk1;
    unsigned char* base = smem_raw + (size_t)wid * edgeG_warp_smem<T, MODE>(D);
    T* acc = reinterpret_cast<T*>(base);
    T* sA = acc + blk;            // [32][nlm]   Y (mode 0) or Yd (mode 1)
    T* sB = sA + 32 * nlm;        // [32][nb]    phi
    T* sA2 = sB + 32 * nb;        // [32][nlm]   Yu (mode 1)
    T* sB2 = sA2 + 32 * nlm;      // [32][nb]    dphi (mode 1)
    int* ssp = reinterpret_cast<int*>(MODE == 1 ? sB2 + 32 * nb : sA2);
    for (int k = lane; k < blk; k += 32) acc[k] = (T)0;
    if (i >= N) return;  // whole warp leaves together (i is warp-uniform)
    constexpr int kSlots = (kMaxLM * kMaxNB + 31) / 32;
    int slm[kSlots], sn[kSlots];
#pragma unroll
    for (int t = 0; t < kSlots; ++t) {
        const int k = lane + 32 * t;
        slm[t] = k < blk1 ? k / nb : -1;
        sn[t] = k < blk1 ? k % nb : 0;
    }
    const int e0 = row[i], e1 = row[i + 1];
    T vi[3] = {(T)0, (T)0, (T)0};
    const T* ep = nullptr;
    if constexpr (MODE == 1) {
        vi[0] = v[3 * i]; vi[1] = v[3 * i + 1]; vi[2] = v[3 * i + 2];
        ep = eps + 9 * afr[i];
    }
    for (int c = e0; c < e1; c += 32) {
        const int ne = min(32, e1 - c);
        __syncwarp();
        if (lane < ne) {
            const int e = c + lane;
            EdgeGeo<T> g;
            edge_geo<T>(vec + 3 * e, rc, warp, nb, D.L, MODE == 1, g);
            const int j = snd[e];
            ssp[lane] = zsp[j];
            if constexpr (MODE == 0) {
#pragma unroll
                for (int lm = 0; lm < kMaxLM; ++lm)
                    if (lm < nlm) sA[lane * nlm + lm] = g.Y[lm];
#pragma unroll
                for (int n = 0; n < kMaxNB; ++n)
                    if (n < nb) sB[lane * nb + n] = g.phi[n];
            } else {
                const T x0 = vec[3 * e], x1 = vec[3 * e + 1], x2 = vec[3 * e + 2];
                T w[3];
#pragma unroll
                for (int k = 0; k < 3; ++k)
                    w[k] = v[3 * j + k] - vi[k] + ep[3 * k] * x0 + ep[3 * k + 1] * x1 + ep[3 * k + 2] * x2;
                const T uw = g.u[0] * w[0] + g.u[1] * w[1] + g.u[2] * w[2];
#pragma unroll
                for (int lm = 0; lm < kMaxLM; ++lm)
                    if (lm < nlm) {
                        sA[lane * nlm + lm] = g.gY[lm][0] * w[0] + g.gY[lm][1] * w[1] + g.gY[lm][2] * w[2];
                        sA2[lane * nlm + lm] = g.Y[lm] * uw;
                    }
#pragma unroll
                for (int n = 0; n < kMaxNB; ++n)
                    if (n < nb) { sB[lane * nb + n] = g.phi[n]; sB2[lane * nb + n] = g.dphi[n]; }
            }
        }
        __syncwarp();
        for (int q = 0; q < ne; ++q) {
            T* a = acc + ssp[q] * blk1;
            const T* A = sA + q * nlm;
            const T* Bq = sB + q * nb;
#pragma unroll
            for (int t = 0; t < kSlots; ++t) {
                if (slm[t] >= 0) {
                    T val = A[slm[t]] * Bq[sn[t]];
                    if constexpr (MODE == 1) val += sA2[q * nlm + slm[t]] * sB2[q * nb + sn[t]];
                    a[lane + 32 * t] += val;
                }
            }
        }
    }
    __syncwarp();
    for (int k = lane; k < blk; k += 32) {
        // shared layout [s][lm][n] -> global [lm][s][n]
        const int s = k / blk1, rem = k % blk1, lm = rem / nb, n = rem % nb;
        G[(size_t)i * blk + (lm * D.S + s) * nb + n] = acc[k];
    }
}
template <typename T, int MODE>
inline void run_edge_G(int N, const Dims& D, T rc, T warp, const int* row, const int* snd, const int* zsp, const T* vec,
                       const T* v, const T* eps, const int* afr, T* G, cudaStream_t st) {
    const size_t per = edgeG_warp_smem<T, MODE>(D);
    int warps = (int)(48 * 1024 / per);
    warps = warps < 1 ? 1 : (warps > 4 ? 4 : warps);
    const int nb = (N + warps - 1) / warps;
    if (nb > 0)
        k_edge_G<T, MODE><<<nb, warps * 32, per * warps, st>>>(N, D, rc, warp, row, snd, zsp, vec, MODE, v, eps, afr, G);
}

// g_e += sum_{lm,n} dG_i[lm, s_j, n] db_e[lm,n]/dvec_e   (one thread per edge)
template <typename T>
__global__ void k_edge_force1(int E, Dims D, T rc, T warp, const int* __restrict__ rcv, const int* __restrict__ snd,
                              const int* __restrict__ zsp, const T* __restrict__ vec, const T* __restrict__ dG,
                              T* __restrict__ g) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E) return;
    EdgeGeo<T> geo;
    edge_geo<T>(vec + 3 * e, rc, warp, D.nb, D.L, true, geo);
    const int i = rcv[e], s = zsp[snd[e]];
    const T* d = dG + (size_t)i * D.nlm * D.S * D.nb + s * D.nb;
    T gx = (T)0, gy = (T)0, gz = (T)0, bs = (T)0;
#pragma unroll
    for (int lm = 0; lm < kMaxLM; ++lm) {
        if (lm < D.nlm) {
            const T* dl = d + lm * D.S * D.nb;
            T a = (T)0, b = (T)0;
#pragma unroll
            for (int n = 0; n < kMaxNB; ++n)
                if (n < D.nb) { a += dl[n] * geo.phi[n]; b += dl[n] * geo.dphi[n]; }
            gx += a * geo.gY[lm][0]; gy += a * geo.gY[lm][1]; gz += a * geo.gY[lm][2];
            bs += b * geo.Y[lm];
        }
    }
    g[3 * e + 0] += gx + bs * geo.u[0];
    g[3 * e + 1] += gy + bs * geo.u[1];
    g[3 * e + 2] += gz + bs * geo.u[2];
}

// switch term: g_e += Eml_i dsw_e for the ZBL-switch edges
template <typename T>
__global__ void k_zsw_force(int Ez, const int* __restrict__ zedge, const int* __restrict__ rcv, const T* __restrict__ dsw,
                            const T* __restrict__ Eml, T* __restrict__ g) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= Ez) return;
    const int e = zedge[k];
    const T em = Eml[rcv[e]];
    for (int c = 0; c < 3; ++c) g[3 * e + c] += em * dsw[3 * k + c];
}

// swdot_i = sum_{zsw e of i} dsw_e . w_e
template <typename T>
__global__ void k_zsw_tangent(int Ez, const int* __restrict__ zedge, const int* __restrict__ rcv, const int* __restrict__ snd,
                              const T* __restrict__ vec, const T* __restrict__ dsw, const T* __restrict__ v,
                              const T* __restrict__ eps, const int* __restrict__ afr, T* __restrict__ swdot) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= Ez) return;
    const int e = zedge[k], i = rcv[e], j = snd[e];
    const T* ep = eps + 9 * afr[i];
    T s = (T)0;
    for (int c = 0; c < 3; ++c) {
        const T w = v[3 * j + c] - v[3 * i + c] + ep[3 * c] * vec[3 * e] + ep[3 * c + 1] * vec[3 * e + 1] + ep[3 * c + 2] * vec[3 * e + 2];
        s += dsw[3 * k + c] * w;
    }
    atomicAdd(swdot + i, s);
}

// F_i = Fzbl_i + sum_{e in row(i)} (g[rev e] - g[e]);  per-atom virial sum_{e in row(i)} sym(vec_e (x) g_e)
template <typename T>
__global__ void k_force_assemble(int N, const int* __restrict__ row, const int* __restrict__ rev, const T* __restrict__ vec,
                                 const T* __restrict__ g, const T* __restrict__ Fz, T* __restrict__ F, T* __restrict__ vir_a) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    T f[3] = {Fz[3 * i], Fz[3 * i + 1], Fz[3 * i + 2]};
    T w[9] = {};
    for (int e = row[i]; e < row[i + 1]; ++e) {
        const int r = rev[e];
        const T* ge = g + 3 * e;
        const T* ve = vec + 3 * e;
        for (int c = 0; c < 3; ++c) f[c] += g[3 * r + c] - ge[c];
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) w[3 * a + b] += (T)0.5 * (ve[a] * ge[b] + ve[b] * ge[a]);
    }
    for (int c = 0; c < 3; ++c) F[3 * i + c] = f[c];
    for (int c = 0; c < 9; ++c) vir_a[9 * i + c] = w[c];
}

// per-frame sums: E_g = sum_i (sw Eml + ez + e0[z]) and Vir_g = sum_i vir_a + Vzbl_g (one block per frame)
template <typename T>
__global__ void k_frame_reduce(int B, const int* __restrict__ aoff, const int* __restrict__ zsp, const T* __restrict__ sw,
                               const T* __restrict__ Eml, const T* __restrict__ ez, const T* __restrict__ e0,
                               const T* __restrict__ vir_a, const T* __restrict__ Vz, T* __restrict__ Eg,
                               T* __restrict__ Vg, T* __restrict__ enode) {
    const int f = blockIdx.x;
    if (f >= B) return;
    __shared__ double red[10][256];
    double acc[10] = {};
    for (int i = aoff[f] + threadIdx.x; i < aoff[f + 1]; i += blockDim.x) {
        const T en = sw[i] * Eml[i] + ez[i];
        enode[i] = en;
        acc[0] += (double)(en + e0[zsp[i]]);
        for (int c = 0; c < 9; ++c) acc[1 + c] += (double)vir_a[9 * i + c];
    }
    for (int c = 0; c < 10; ++c) red[c][threadIdx.x] = acc[c];
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s)
            for (int c = 0; c < 10; ++c) red[c][threadIdx.x] += red[c][threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        Eg[f] = (T)red[0][0];
        for (int c = 0; c < 9; ++c) Vg[9 * f + c] = (T)red[1 + c][0] + Vz[9 * f + c];
    }
}

// ============================================================================== per-atom maps, layer 1
// Gx_l[(i, m), zi*S*nb + s*nb + n] = G[i, lm0 + m, s, n] (zero outside the receiver-species block)
template <typename T>
__global__ void k_build_gx(int N, Dims D, int l, const int* __restrict__ zsp, const T* __restrict__ G, T* __restrict__ Gx) {
    const int m2 = 2 * l + 1, cols = D.S * D.S * D.nb, blk = D.S * D.nb;
    const long tot = (long)N * m2 * cols;
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= tot) return;
    const int c = (int)(t % cols);
    const long rr = t / cols;
    const int i = (int)(rr / m2), m = (int)(rr % m2);
    const int zb = c / blk, sn = c % blk;
    Gx[t] = (zb == zsp[i]) ? G[((size_t)i * D.nlm + l * l + m) * blk + sn] : (T)0;
}
template <typename T>
__global__ void k_extract_dG(int N, Dims D, int l, const int* __restrict__ zsp, const T* __restrict__ Gxb, T* __restrict__ dG) {
    const int m2 = 2 * l + 1, cols = D.S * D.S * D.nb, blk = D.S * D.nb;
    const long tot = (long)N * m2 * blk;
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= tot) return;
    const int sn = (int)(t % blk);
    const long rr = t / blk;
    const int i = (int)(rr / m2), m = (int)(rr % m2);
    dG[((size_t)i * D.nlm + l * l + m) * blk + sn] = Gxb[rr * cols + zsp[i] * blk + sn];
}

struct LPtr {
    void* p[4];
};

// soft norm: q = sum A^2 / DA, f = c0 (1 + q/K)^(-1/2), Ah = f A; dual: qd, fd, Ahd. One warp per atom.
template <typename T>
__device__ __forceinline__ void sn_F(T q, T c0, T K, T& F, T& F1, T& F2) {
    const T b = (T)1 + q / K;
    const T rb = (T)1 / tsqrt(b);
    F = c0 * rb;
    F1 = -c0 * rb / b / ((T)2 * K);
    F2 = (T)3 * c0 * rb / (b * b) / ((T)4 * K * K);
}
template <typename T>
__global__ void k_softnorm_fwd(int N, Dims D, int on, T c0, T K, LPtr A, LPtr Ah, T* __restrict__ qf, int dual) {
    // qf: [4][N]: q, f, qd, fd
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (i >= N) return;
    const T DA = (T)(D.nlm * D.C);
    T sq = (T)0, sd = (T)0;
    for (int l = 0; l <= D.L; ++l) {
        const int n = (2 * l + 1) * D.C;
        const T* a = (const T*)A.p[l] + (size_t)i * n;
        const T* ad = (const T*)A.p[l] + (size_t)N * n + (size_t)i * n;
        for (int k = lane; k < n; k += 32) {
            sq += a[k] * a[k];
            if (dual) sd += a[k] * ad[k];
        }
    }
    for (int o = 16; o > 0; o >>= 1) { sq += __shfl_xor_sync(0xffffffffu, sq, o); sd += __shfl_xor_sync(0xffffffffu, sd, o); }
    const T q = sq / DA, qd = (T)2 * sd / DA;
    T F = (T)1, F1 = (T)0, F2 = (T)0;
    if (on) sn_F<T>(q, c0, K, F, F1, F2);
    const T fd = F1 * qd;
    if (lane == 0) { qf[i] = q; qf[N + i] = F; qf[2 * N + i] = qd; qf[3 * N + i] = fd; }
    for (int l = 0; l <= D.L; ++l) {
        const int n = (2 * l + 1) * D.C;
        const T* a = (const T*)A.p[l] + (size_t)i * n;
        const T* ad = (const T*)A.p[l] + (size_t)N * n + (size_t)i * n;
        T* h = (T*)Ah.p[l] + (size_t)i * n;
        T* hd = (T*)Ah.p[l] + (size_t)N * n + (size_t)i * n;
        for (int k = lane; k < n; k += 32) {
            h[k] = F * a[k];
            if (dual) hd[k] = fd * a[k] + F * ad[k];
        }
    }
}
// reverse (dual = 0: primal only, Ahb -> Ab)
template <typename T>
__global__ void k_softnorm_bwd(int N, Dims D, int on, T c0, T K, LPtr A, LPtr Ahb, LPtr Ab, const T* __restrict__ qf, int dual) {
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (i >= N) return;
    const T DA = (T)(D.nlm * D.C);
    const T q = qf[i], f = qf[N + i], qd = qf[2 * N + i], fd = qf[3 * N + i];
    T S1 = (T)0, S2 = (T)0, S3 = (T)0;
    for (int l = 0; l <= D.L; ++l) {
        const int n = (2 * l + 1) * D.C;
        const size_t o = (size_t)i * n, od = (size_t)N * n + o;
        const T* a = (const T*)A.p[l];
        const T* hb = (const T*)Ahb.p[l];
        for (int k = lane; k < n; k += 32) {
            S1 += a[o + k] * hb[o + k];
            if (dual) { S2 += a[o + k] * hb[od + k]; S3 += a[od + k] * hb[od + k]; }
        }
    }
    for (int s = 16; s > 0; s >>= 1) {
        S1 += __shfl_xor_sync(0xffffffffu, S1, s);
        S2 += __shfl_xor_sync(0xffffffffu, S2, s);
        S3 += __shfl_xor_sync(0xffffffffu, S3, s);
    }
    T F = (T)1, F1 = (T)0, F2 = (T)0;
    if (on) sn_F<T>(q, c0, K, F, F1, F2);
    const T fb = S1 + S3, fdb = S2;
    const T qb = on ? (F1 * fb + F2 * qd * fdb) : (T)0;
    const T qdb = on ? (F1 * fdb) : (T)0;
    for (int l = 0; l <= D.L; ++l) {
        const int n = (2 * l + 1) * D.C;
        const size_t o = (size_t)i * n, od = (size_t)N * n + o;
        const T* a = (const T*)A.p[l];
        const T* hb = (const T*)Ahb.p[l];
        T* ab = (T*)Ab.p[l];
        for (int k = lane; k < n; k += 32) {
            if (dual) {
                ab[o + k] = f * hb[o + k] + fd * hb[od + k] + (T)2 * a[o + k] * qb / DA + (T)2 * a[od + k] * qdb / DA;
                ab[od + k] = f * hb[od + k] + (T)2 * a[o + k] * qdb / DA;
            } else {
                ab[o + k] = f * hb[o + k] + (T)2 * a[o + k] * qb / DA;
            }
        }
    }
}

// symmetric traceless matrix of 5 l=2 components (fast_lrsk._l2_matvec, orthonormal map)
template <typename T>
__device__ __forceinline__ void l2mat(const T* q, int st, T* M) {
    const T is2 = (T)0.70710678118654752440, is6 = (T)0.40824829046386301637;
    const T q0 = q[0], q1 = q[st], q2 = q[2 * st], q3 = q[3 * st], q4 = q[4 * st];
    M[0] = -is6 * q2 - is2 * q4; M[4] = (T)2 * is6 * q2; M[8] = -is6 * q2 + is2 * q4;
    M[1] = M[3] = is2 * q1; M[2] = M[6] = is2 * q0; M[5] = M[7] = is2 * q3;
}
// adjoint: qbar_m = <E_m, Gm>  (Gm any 3x3)
template <typename T>
__device__ __forceinline__ void l2adj(const T* Gm, T* qb) {
    const T is2 = (T)0.70710678118654752440, is6 = (T)0.40824829046386301637;
    qb[0] = is2 * (Gm[2] + Gm[6]);
    qb[1] = is2 * (Gm[1] + Gm[3]);
    qb[2] = is6 * (-Gm[0] + (T)2 * Gm[4] - Gm[8]);
    qb[3] = is2 * (Gm[5] + Gm[7]);
    qb[4] = is2 * (Gm[8] - Gm[0]);
}
template <typename T>
__device__ __forceinline__ void mm3(const T* A, const T* B, T* C) {
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) C[3 * a + b] = A[3 * a] * B[b] + A[3 * a + 1] * B[3 + b] + A[3 * a + 2] * B[6 + b];
}
template <typename T>
__device__ __forceinline__ T tr3(const T* A, const T* B) {  // tr(A B)
    T s = (T)0;
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) s += A[3 * a + b] * B[3 * b + a];
    return s;
}

// column offsets in the projection arrays PQ_l
struct ProjLayout {
    int np[4];       // columns of PQ_l
    int xoff_d[4];   // X column of d_l (l >= 1)
    int xoff_t112, xoff_t222;
};

// features X = [Ah0[:, 0, :] | d_1..L | t112 | t222]; one thread per (atom, feature column)
template <typename T>
__global__ void k_feat_fwd(int N, Dims D, ProjLayout P, LPtr Ah, LPtr PQ, T* __restrict__ X, int dual) {
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    const int half = dual ? 2 : 1;
    if (t >= (long)N * D.Din * half) return;
    const int hf = (int)(t / ((long)N * D.Din));
    const long tt = t % ((long)N * D.Din);
    const int i = (int)(tt / D.Din), c = (int)(tt % D.Din);
    T out = (T)0;
    if (c < D.C) {
        const T* a0 = (const T*)Ah.p[0];
        out = a0[(size_t)hf * N * D.C + (size_t)i * D.C + c];
    } else if (c < D.C + D.L * D.K2) {
        const int l = 1 + (c - D.C) / D.K2, k = (c - D.C) % D.K2, m2 = 2 * l + 1, np = P.np[l];
        const T* pq = (const T*)PQ.p[l];
        const size_t base = (size_t)i * m2 * np, dbase = (size_t)N * m2 * np + base;
        for (int m = 0; m < m2; ++m) {
            const T u = pq[base + m * np + k], vv = pq[base + m * np + D.K2 + k];
            if (hf == 0) out += u * vv;
            else out += pq[dbase + m * np + k] * vv + u * pq[dbase + m * np + D.K2 + k];
        }
    } else {
        const int c3 = c - D.C - D.L * D.K2;
        const int path = c3 / D.K3, k = c3 % D.K3;
        const T* pq1 = (const T*)PQ.p[1];
        const T* pq2 = (const T*)PQ.p[2];
        const int np1 = P.np[1], np2 = P.np[2];
        const size_t b1 = (size_t)i * 3 * np1, b2 = (size_t)i * 5 * np2;
        const size_t d1 = (size_t)N * 3 * np1 + b1, d2 = (size_t)N * 5 * np2 + b2;
        const int o1 = 2 * D.K2;   // P112, Q112 in PQ1; R112, A222, B222, C222 in PQ2
        if (path == 0) {
            T p[3], q[3], M[9], pd[3], qd[3], Md[9];
            for (int m = 0; m < 3; ++m) { p[m] = pq1[b1 + m * np1 + o1 + k]; q[m] = pq1[b1 + m * np1 + o1 + D.K3 + k]; }
            l2mat<T>(pq2 + b2 + o1 + k, np2, M);
            T Mq[3];
            for (int a = 0; a < 3; ++a) Mq[a] = M[3 * a] * q[0] + M[3 * a + 1] * q[1] + M[3 * a + 2] * q[2];
            if (hf == 0) {
                out = p[0] * Mq[0] + p[1] * Mq[1] + p[2] * Mq[2];
            } else {
                for (int m = 0; m < 3; ++m) { pd[m] = pq1[d1 + m * np1 + o1 + k]; qd[m] = pq1[d1 + m * np1 + o1 + D.K3 + k]; }
                l2mat<T>(pq2 + d2 + o1 + k, np2, Md);
                T Mqd[3], Mdq[3];
                for (int a = 0; a < 3; ++a) {
                    Mqd[a] = M[3 * a] * qd[0] + M[3 * a + 1] * qd[1] + M[3 * a + 2] * qd[2];
                    Mdq[a] = Md[3 * a] * q[0] + Md[3 * a + 1] * q[1] + Md[3 * a + 2] * q[2];
                }
                for (int a = 0; a < 3; ++a) out += pd[a] * Mq[a] + p[a] * Mqd[a] + p[a] * Mdq[a];
            }
        } else {
            const int oa = o1 + D.K3, ob = oa + D.K3, oc = ob + D.K3;
            T MA[9], MB[9], MC[9], AB[9];
            l2mat<T>(pq2 + b2 + oa + k, np2, MA);
            l2mat<T>(pq2 + b2 + ob + k, np2, MB);
            l2mat<T>(pq2 + b2 + oc + k, np2, MC);
            if (hf == 0) {
                mm3<T>(MA, MB, AB);
                out = tr3<T>(AB, MC);
            } else {
                T dA[9], dB[9], dC[9], X1[9];
                l2mat<T>(pq2 + d2 + oa + k, np2, dA);
                l2mat<T>(pq2 + d2 + ob + k, np2, dB);
                l2mat<T>(pq2 + d2 + oc + k, np2, dC);
                mm3<T>(dA, MB, X1); out += tr3<T>(X1, MC);
                mm3<T>(MA, dB, X1); out += tr3<T>(X1, MC);
                mm3<T>(MA, MB, X1); out += tr3<T>(X1, dC);
            }
        }
    }
    X[t] = out;
}

// reverse of k_feat_fwd: writes PQb (every column it reads) and Ahb_0; one thread per (atom, feature column)
template <typename T>
__global__ void k_feat_bwd(int N, Dims D, ProjLayout P, LPtr PQ, const T* __restrict__ Xb, LPtr PQb, LPtr Ahb, int dual) {
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long)N * D.Din) return;
    const int i = (int)(t / D.Din), c = (int)(t % D.Din);
    const T xb = Xb[t];
    const T xdb = dual ? Xb[(size_t)N * D.Din + t] : (T)0;
    if (c < D.C) {
        T* a0 = (T*)Ahb.p[0];
        a0[(size_t)i * D.C + c] = xb;
        if (dual) a0[(size_t)N * D.C + (size_t)i * D.C + c] = xdb;
    } else if (c < D.C + D.L * D.K2) {
        const int l = 1 + (c - D.C) / D.K2, k = (c - D.C) % D.K2, m2 = 2 * l + 1, np = P.np[l];
        const T* pq = (const T*)PQ.p[l];
        T* pb = (T*)PQb.p[l];
        const size_t base = (size_t)i * m2 * np, dbase = (size_t)N * m2 * np + base;
        for (int m = 0; m < m2; ++m) {
            const T u = pq[base + m * np + k], vv = pq[base + m * np + D.K2 + k];
            if (dual) {
                const T ud = pq[dbase + m * np + k], vd = pq[dbase + m * np + D.K2 + k];
                pb[base + m * np + k] = xb * vv + xdb * vd;
                pb[base + m * np + D.K2 + k] = xb * u + xdb * ud;
                pb[dbase + m * np + k] = xdb * vv;
                pb[dbase + m * np + D.K2 + k] = xdb * u;
            } else {
                pb[base + m * np + k] = xb * vv;
                pb[base + m * np + D.K2 + k] = xb * u;
            }
        }
    } else {
        const int c3 = c - D.C - D.L * D.K2;
        const int path = c3 / D.K3, k = c3 % D.K3;
        const T* pq1 = (const T*)PQ.p[1];
        const T* pq2 = (const T*)PQ.p[2];
        T* pb1 = (T*)PQb.p[1];
        T* pb2 = (T*)PQb.p[2];
        const int np1 = P.np[1], np2 = P.np[2];
        const size_t b1 = (size_t)i * 3 * np1, b2 = (size_t)i * 5 * np2;
        const size_t d1 = (size_t)N * 3 * np1 + b1, d2 = (size_t)N * 5 * np2 + b2;
        const int o1 = 2 * D.K2;
        if (path == 0) {
            // T = p^T M q
            T p[3], q[3], M[9];
            for (int m = 0; m < 3; ++m) { p[m] = pq1[b1 + m * np1 + o1 + k]; q[m] = pq1[b1 + m * np1 + o1 + D.K3 + k]; }
            l2mat<T>(pq2 + b2 + o1 + k, np2, M);
            T pbv[3], qbv[3], Gm[9], rb[5];
            for (int a = 0; a < 3; ++a) {
                pbv[a] = xb * (M[3 * a] * q[0] + M[3 * a + 1] * q[1] + M[3 * a + 2] * q[2]);
                qbv[a] = xb * (M[a] * p[0] + M[3 + a] * p[1] + M[6 + a] * p[2]);
            }
            for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) Gm[3 * a + b] = xb * p[a] * q[b];
            if (dual) {
                T pd[3], qd[3], Md[9];
                for (int m = 0; m < 3; ++m) { pd[m] = pq1[d1 + m * np1 + o1 + k]; qd[m] = pq1[d1 + m * np1 + o1 + D.K3 + k]; }
                l2mat<T>(pq2 + d2 + o1 + k, np2, Md);
                // primal bars get xdb * (partials with one factor replaced by its tangent)
                for (int a = 0; a < 3; ++a) {
                    pbv[a] += xdb * (M[3 * a] * qd[0] + M[3 * a + 1] * qd[1] + M[3 * a + 2] * qd[2]
                                     + Md[3 * a] * q[0] + Md[3 * a + 1] * q[1] + Md[3 * a + 2] * q[2]);
                    qbv[a] += xdb * (M[a] * pd[0] + M[3 + a] * pd[1] + M[6 + a] * pd[2]
                                     + Md[a] * p[0] + Md[3 + a] * p[1] + Md[6 + a] * p[2]);
                }
                for (int a = 0; a < 3; ++a)
                    for (int b = 0; b < 3; ++b) Gm[3 * a + b] += xdb * (pd[a] * q[b] + p[a] * qd[b]);
                // tangent bars: xdb * partials at the primal point
                T pdb[3], qdb[3], Gd[9], rdb[5];
                for (int a = 0; a < 3; ++a) {
                    pdb[a] = xdb * (M[3 * a] * q[0] + M[3 * a + 1] * q[1] + M[3 * a + 2] * q[2]);
                    qdb[a] = xdb * (M[a] * p[0] + M[3 + a] * p[1] + M[6 + a] * p[2]);
                }
                for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) Gd[3 * a + b] = xdb * p[a] * q[b];
                l2adj<T>(Gd, rdb);
                for (int m = 0; m < 3; ++m) { pb1[d1 + m * np1 + o1 + k] = pdb[m]; pb1[d1 + m * np1 + o1 + D.K3 + k] = qdb[m]; }
                for (int m = 0; m < 5; ++m) pb2[d2 + m * np2 + o1 + k] = rdb[m];
            }
            l2adj<T>(Gm, rb);
            for (int m = 0; m < 3; ++m) { pb1[b1 + m * np1 + o1 + k] = pbv[m]; pb1[b1 + m * np1 + o1 + D.K3 + k] = qbv[m]; }
            for (int m = 0; m < 5; ++m) pb2[b2 + m * np2 + o1 + k] = rb[m];
        } else {
            // T = tr(A B C): dT/dA = (B C)^T, dT/dB = (C A)^T, dT/dC = (A B)^T
            const int oa = o1 + D.K3, ob = oa + D.K3, oc = ob + D.K3;
            T MA[9], MB[9], MC[9], X1[9], Gt[9], ab[5], bb[5], cb[5];
            l2mat<T>(pq2 + b2 + oa + k, np2, MA);
            l2mat<T>(pq2 + b2 + ob + k, np2, MB);
            l2mat<T>(pq2 + b2 + oc + k, np2, MC);
            auto tbar = [&](const T* P1, const T* P2, T s, T* acc) {  // acc += s * adj((P1 P2)^T)
                T Y1[9], Yt[9], q5[5];
                mm3<T>(P1, P2, Y1);
                for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) Yt[3 * a + b] = s * Y1[3 * b + a];
                l2adj<T>(Yt, q5);
                for (int m = 0; m < 5; ++m) acc[m] += q5[m];
            };
            for (int m = 0; m < 5; ++m) { ab[m] = bb[m] = cb[m] = (T)0; }
            tbar(MB, MC, xb, ab); tbar(MC, MA, xb, bb); tbar(MA, MB, xb, cb);
            if (dual) {
                T dA[9], dB[9], dC[9];
                l2mat<T>(pq2 + d2 + oa + k, np2, dA);
                l2mat<T>(pq2 + d2 + ob + k, np2, dB);
                l2mat<T>(pq2 + d2 + oc + k, np2, dC);
                // Tdot = tr(dA B C) + tr(A dB C) + tr(A B dC); its partials w.r.t. A, B, C
                tbar(dB, MC, xdb, ab); tbar(MB, dC, xdb, ab);
                tbar(dC, MA, xdb, bb); tbar(MC, dA, xdb, bb);
                tbar(dA, MB, xdb, cb); tbar(MA, dB, xdb, cb);
                T adb[5] = {}, bdb[5] = {}, cdb[5] = {};
                tbar(MB, MC, xdb, adb); tbar(MC, MA, xdb, bdb); tbar(MA, MB, xdb, cdb);
                for (int m = 0; m < 5; ++m) {
                    pb2[d2 + m * np2 + oa + k] = adb[m];
                    pb2[d2 + m * np2 + ob + k] = bdb[m];
                    pb2[d2 + m * np2 + oc + k] = cdb[m];
                }
            }
            (void)X1; (void)Gt;
            for (int m = 0; m < 5; ++m) {
                pb2[b2 + m * np2 + oa + k] = ab[m];
                pb2[b2 + m * np2 + ob + k] = bb[m];
                pb2[b2 + m * np2 + oc + k] = cb[m];
            }
        }
    }
}

// Y = (X - mu) * istd on rows [0, N) and Xd * istd on the tangent rows; or the reverse (bwd = 1): Xb = Ynb * istd
template <typename T>
__global__ void k_norm(long rows_primal, long rows_total, int D, const T* __restrict__ X, const T* __restrict__ mu,
                       const T* __restrict__ istd, T* __restrict__ Y, int bwd) {
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= rows_total * D) return;
    const int c = (int)(t % D);
    const long r = t / D;
    if (bwd || r >= rows_primal) Y[t] = X[t] * istd[c];
    else Y[t] = (X[t] - mu[c]) * istd[c];
}

template <typename T>
__device__ __forceinline__ T silu(T x) { return x / ((T)1 + texp(-x)); }
template <typename T>
__device__ __forceinline__ void silu_d(T x, T& s1, T& s2) {
    const T sg = (T)1 / ((T)1 + texp(-x));
    s1 = sg * ((T)1 + x * ((T)1 - sg));
    s2 = sg * ((T)1 - sg) * ((T)2 + x * ((T)1 - (T)2 * sg));
}

// mode 0 (primal rows): z += bias[z_i], h = silu(z) (Z overwritten with z + bias);
// mode 1 (tangent rows only, z already biased): hd = s'(z) zd
template <typename T>
__global__ void k_bias_silu(int N, int K, const int* __restrict__ zsp, const T* __restrict__ bias, T* __restrict__ Z,
                            T* __restrict__ Hh, int mode) {
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long)N * K) return;
    const int i = (int)(t / K), k = (int)(t % K);
    if (mode == 0) {
        const T z = Z[t] + bias[zsp[i] * K + k];
        Z[t] = z;
        Hh[t] = silu<T>(z);
    } else {
        T s1, s2;
        silu_d<T>(Z[t], s1, s2);
        Hh[(size_t)N * K + t] = s1 * Z[(size_t)N * K + t];
    }
}
// reverse: zb = s' hb + s'' zd hdb, zdb = s' hdb (dual) or zb = s' hb
template <typename T>
__global__ void k_silu_bwd(int N, int K, const T* __restrict__ Z, const T* __restrict__ Hb, T* __restrict__ Zb, int dual) {
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long)N * K) return;
    T s1, s2;
    silu_d<T>(Z[t], s1, s2);
    if (dual) {
        const size_t o = (size_t)N * K + t;
        const T hdb = Hb[o];
        Zb[t] = s1 * Hb[t] + s2 * Z[o] * hdb;
        Zb[o] = s1 * hdb;
    } else {
        Zb[t] = s1 * Hb[t];
    }
}

// E[i] = scale <u[z_i], h_i> on the primal rows (tangent = 0) or Ed[i] = scale <u[z_i], hd_i> (tangent = 1, E + N)
template <typename T>
__global__ void k_head_fwd(int N, int K, T scale, const int* __restrict__ zsp, const T* __restrict__ u, const T* __restrict__ Hh,
                           T* __restrict__ E, int tangent, int accumulate) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const T* uz = u + zsp[i] * K;
    const T* h = Hh + (tangent ? (size_t)N * K : 0) + (size_t)i * K;
    T s = (T)0;
    for (int k = 0; k < K; ++k) s += uz[k] * h[k];
    T* o = E + (tangent ? N : 0) + i;
    if (accumulate) *o += scale * s;
    else *o = scale * s;
}
// hb = scale a_i u[z_i] (+ tangent hdb = scale b_i u); assign or accumulate
template <typename T>
__global__ void k_head_bwd(int N, int K, T scale, const int* __restrict__ zsp, const T* __restrict__ u, const T* __restrict__ a,
                           const T* __restrict__ b, T* __restrict__ Hb, int dual, int accumulate) {
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long)N * K) return;
    const int i = (int)(t / K), k = (int)(t % K);
    const T uu = scale * u[zsp[i] * K + k];
    if (accumulate) {
        Hb[t] += a[i] * uu;
        if (dual) Hb[(size_t)N * K + t] += b[i] * uu;
    } else {
        Hb[t] = a[i] * uu;
        if (dual) Hb[(size_t)N * K + t] = b[i] * uu;
    }
}

// per-species column sums: out[z, k] += sum_{i: z_i = z} (ca ? ca[i] : 1) * M[i, k] + (cb ? cb[i] * M2[i, k] : 0)
// block-local shared accumulation over a chunk of rows, then atomics
template <typename T>
__global__ void k_species_colsum(int N, int K, int S, const int* __restrict__ zsp, const T* __restrict__ M, const T* __restrict__ ca,
                                 const T* __restrict__ M2, const T* __restrict__ cb, T scale, T* __restrict__ out, int rows_per_block) {
    extern __shared__ unsigned char smem_raw[];
    T* acc = reinterpret_cast<T*>(smem_raw);
    for (int k = threadIdx.x; k < S * K; k += blockDim.x) acc[k] = (T)0;
    __syncthreads();
    const int r0 = blockIdx.x * rows_per_block, r1 = min(N, r0 + rows_per_block);
    for (long t = threadIdx.x; t < (long)(r1 - r0) * K; t += blockDim.x) {
        const int i = r0 + (int)(t / K), k = (int)(t % K);
        T v = (ca ? ca[i] : (T)1) * M[(size_t)i * K + k];
        if (M2) v += (cb ? cb[i] : (T)1) * M2[(size_t)i * K + k];
        atomicAdd(acc + zsp[i] * K + k, v);
    }
    __syncthreads();
    for (int k = threadIdx.x; k < S * K; k += blockDim.x) atomicAdd(out + k, scale * acc[k]);
}

// rows += bias[z_i] (primal rows only)
template <typename T>
__global__ void k_add_bias(int N, int K, const int* __restrict__ zsp, const T* __restrict__ bias, T* __restrict__ Y) {
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long)N * K) return;
    Y[t] += bias[zsp[(int)(t / K)] * K + (int)(t % K)];
}

// ============================================================================== B2-S: scalar messages
// G2_i[n, k] = sum_e phi_n(r_e) xm_j[k]  (mode 0);   G2dot_i = sum_e dphi_n (u.w) xm_j + phi_n xmd_j  (mode 1)
// one warp per receiver, lane owns entries lane + 32 t of [nb, Cm]
template <typename T>
__global__ void k_g2_fwd(int N, Dims D, T rc, T warp, const int* __restrict__ row, const int* __restrict__ snd,
                         const T* __restrict__ vec, const T* __restrict__ xm, int mode, const T* __restrict__ v,
                         const T* __restrict__ eps, const int* __restrict__ afr, T* __restrict__ G2) {
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (i >= N) return;
    const int ne = D.nb * D.Cm;
    T acc[8];
    for (int t = 0; t < 8; ++t) acc[t] = (T)0;
    for (int e = row[i]; e < row[i + 1]; ++e) {
        const T* ve = vec + 3 * e;
        const T r = tsqrt(ve[0] * ve[0] + ve[1] * ve[1] + ve[2] * ve[2]);
        T phi[kMaxNB], dphi[kMaxNB];
        radial<T>(r, rc, warp, D.nb, phi, dphi);
        const int j = snd[e];
        T uw = (T)0;
        if (mode == 1) {
            const T* ep = eps + 9 * afr[i];
            for (int c = 0; c < 3; ++c) {
                const T w = v[3 * j + c] - v[3 * i + c] + ep[3 * c] * ve[0] + ep[3 * c + 1] * ve[1] + ep[3 * c + 2] * ve[2];
                uw += ve[c] / r * w;
            }
        }
        for (int t = 0; t < 8; ++t) {
            const int idx = lane + 32 * t;
            if (idx >= ne) break;
            const int n = idx / D.Cm, k = idx % D.Cm;
            if (mode == 0) acc[t] += phi[n] * xm[(size_t)j * D.Cm + k];
            else acc[t] += dphi[n] * uw * xm[(size_t)j * D.Cm + k] + phi[n] * xm[(size_t)N * D.Cm + (size_t)j * D.Cm + k];
        }
    }
    for (int t = 0; t < 8; ++t) {
        const int idx = lane + 32 * t;
        if (idx >= ne) break;
        G2[(size_t)i * ne + idx] = acc[t];
    }
}
// m_i[k] = sum_n W2[n, k] G2_i[n, k] (rows 0..rows-1, rows = N or 2N; output row stride ldm >= Cm)
template <typename T>
__global__ void k_m_fwd(long rows, Dims D, const T* __restrict__ W2, const T* __restrict__ G2, T* __restrict__ m, int ldm = 0) {
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= rows * D.Cm) return;
    const long i = t / D.Cm;
    const int k = (int)(t % D.Cm);
    const int st = ldm > 0 ? ldm : D.Cm;
    T s = (T)0;
    for (int n = 0; n < D.nb; ++n) s += W2[n * D.Cm + k] * G2[i * D.nb * D.Cm + n * D.Cm + k];
    m[i * st + k] = s;
}
// G2b[i, n, k] = W2[n, k] mb[i, k] (rows; input row stride ldm >= Cm)
template <typename T>
__global__ void k_m_bwd(long rows, Dims D, const T* __restrict__ W2, const T* __restrict__ mb, T* __restrict__ G2b, int ldm = 0) {
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= rows * D.nb * D.Cm) return;
    const long i = t / (D.nb * D.Cm);
    const int nk = (int)(t % (D.nb * D.Cm)), k = nk % D.Cm;
    const int st = ldm > 0 ? ldm : D.Cm;
    G2b[t] = W2[nk] * mb[i * st + k];
}
// W2b[n, k] += sum_rows mb[i, k] G2[i, n, k]
template <typename T>
__global__ void k_w2_grad(long rows, Dims D, const T* __restrict__ mb, const T* __restrict__ G2, T* __restrict__ W2b, int rows_per_block, int ldm = 0) {
    const int nk = threadIdx.x;  // blockDim.x >= nb * Cm
    if (nk >= D.nb * D.Cm) return;
    const int k = nk % D.Cm;
    const int st = ldm > 0 ? ldm : D.Cm;
    const long r0 = (long)blockIdx.x * rows_per_block, r1 = min(rows, r0 + rows_per_block);
    T s = (T)0;
    for (long i = r0; i < r1; ++i) s += mb[i * st + k] * G2[i * D.nb * D.Cm + nk];
    atomicAdd(W2b + nk, s);
}
// force pass of layer 2: g_e += (sum_{n,k} G2b_i[n,k] xm_j[k] dphi_n) u_e   (one thread per edge)
template <typename T>
__global__ void k_edge_force2(int E, Dims D, T rc, T warp, const int* __restrict__ rcv, const int* __restrict__ snd,
                              const T* __restrict__ vec, const T* __restrict__ G2b, const T* __restrict__ xm, T* __restrict__ g) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E) return;
    const T* ve = vec + 3 * e;
    const T r = tsqrt(ve[0] * ve[0] + ve[1] * ve[1] + ve[2] * ve[2]);
    T phi[kMaxNB], dphi[kMaxNB];
    radial<T>(r, rc, warp, D.nb, phi, dphi);
    const int i = rcv[e], j = snd[e];
    const T* gb = G2b + (size_t)i * D.nb * D.Cm;
    const T* x = xm + (size_t)j * D.Cm;
    T s = (T)0;
    for (int n = 0; n < D.nb; ++n) {
        T t = (T)0;
        for (int k = 0; k < D.Cm; ++k) t += gb[n * D.Cm + k] * x[k];
        s += t * dphi[n];
    }
    s /= r;
    for (int c = 0; c < 3; ++c) g[3 * e + c] += s * ve[c];
}
// sender gather (reverse of G2 and G2dot w.r.t. xm, xmd), using the list's symmetry (edge (i <- j) <-> (j <- i)):
//   xmb_i[k] = sum_{e=(i<-j)} sum_n phi_n G2b_j[n,k] + dphi_n (u.w) G2db_j[n,k]   (the second term if dual)
//   xmdb_i[k] = sum_e sum_n phi_n G2db_j[n,k]
// one warp per atom, lane = k (Cm <= 32); assigns
template <typename T>
__global__ void k_xm_gather(int N, Dims D, T rc, T warp, const int* __restrict__ row, const int* __restrict__ snd,
                            const T* __restrict__ vec, const T* __restrict__ G2b, int dual, const T* __restrict__ v,
                            const T* __restrict__ eps, const int* __restrict__ afr, T* __restrict__ xmb) {
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (i >= N) return;
    const int ne = D.nb * D.Cm;
    T a = (T)0, ad = (T)0;
    for (int e = row[i]; e < row[i + 1]; ++e) {
        const T* ve = vec + 3 * e;
        const T r = tsqrt(ve[0] * ve[0] + ve[1] * ve[1] + ve[2] * ve[2]);
        T phi[kMaxNB], dphi[kMaxNB];
        radial<T>(r, rc, warp, D.nb, phi, dphi);
        const int j = snd[e];
        if (lane < D.Cm) {
            const T* gb = G2b + (size_t)j * ne;
            for (int n = 0; n < D.nb; ++n) a += phi[n] * gb[n * D.Cm + lane];
            if (dual) {
                // u.w of e: equal for e and its reverse (vec and w both flip)
                const T* ep = eps + 9 * afr[i];
                T uw = (T)0;
                for (int c = 0; c < 3; ++c) {
                    const T w = v[3 * j + c] - v[3 * i + c] + ep[3 * c] * ve[0] + ep[3 * c + 1] * ve[1] + ep[3 * c + 2] * ve[2];
                    uw += ve[c] / r * w;
                }
                const T* gdb = G2b + (size_t)N * ne + (size_t)j * ne;
                for (int n = 0; n < D.nb; ++n) {
                    a += dphi[n] * uw * gdb[n * D.Cm + lane];
                    ad += phi[n] * gdb[n * D.Cm + lane];
                }
            }
        }
    }
    if (lane < D.Cm) {
        xmb[(size_t)i * D.Cm + lane] = a;
        if (dual) xmb[(size_t)N * D.Cm + (size_t)i * D.Cm + lane] = ad;
    }
}

// In2 = [h | f2 * istd2] (rows = N or 2N)
template <typename T>
__global__ void k_concat2(long rows, int H, int D2, const T* __restrict__ h, const T* __restrict__ f2, const T* __restrict__ istd2,
                          T* __restrict__ In2) {
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    const int W = H + D2;
    if (t >= rows * W) return;
    const long i = t / W;
    const int c = (int)(t % W);
    In2[t] = (c < H) ? h[i * H + c] : f2[i * D2 + (c - H)] * istd2[c - H];
}
// split In2b: hb += In2b[:, :H]; f2b = In2b[:, H:] * istd2
template <typename T>
__global__ void k_split2(long rows, int H, int D2, const T* __restrict__ In2b, const T* __restrict__ istd2, T* __restrict__ hb,
                         T* __restrict__ f2b) {
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    const int W = H + D2;
    if (t >= rows * W) return;
    const long i = t / W;
    const int c = (int)(t % W);
    if (c < H) hb[i * H + c] += In2b[t];
    else f2b[i * D2 + (c - H)] = In2b[t] * istd2[c - H];
}

// ============================================================================== B2-E: equivariant aggregation of scalar senders
// Edge basis of edge e (receiver's view): Bb[e][lm nb + n] = Y_lm(u_e) phi_n(r_e) (mode 0), its tangent along w_e
// Bd = Ydot phi + Y dphi (u.w) (mode 1). The reverse edge's basis is (-1)^l times either.
// One warp per 32 edges: each lane evaluates one edge's geometry and stages its factors in shared memory (mode 0: Y, phi;
// mode 1: Ydot, phi, Y, dphi (u.w)); the warp then writes the 32 edges' rows, which are contiguous, element by element
// (coalesced; the old form wrote one row per thread, 288 bytes apart).
template <typename T>
constexpr int kEbW = sizeof(T) == 4 ? 4 : 2;  // warps per block (shared memory: 30.7 KB either way)
template <typename T>
__global__ void __launch_bounds__(32 * kEbW<T>) k_edge_basis(int E, Dims D, T rc, T warp, const int* __restrict__ rcv,
                                                             const int* __restrict__ snd, const T* __restrict__ vec, int mode,
                                                             const T* __restrict__ v, const T* __restrict__ eps,
                                                             const int* __restrict__ afr, T* __restrict__ Bout) {
    constexpr int W = kEbW<T>, LA = kMaxLM + 1, LP = kMaxNB + 1;
    __shared__ T sA[W][32 * LA], sA2[W][32 * LA], sP[W][32 * LP], sP2[W][32 * LP];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const long eb = ((long)blockIdx.x * W + wid) * 32;
    if (eb >= E) return;
    const int ne = (E - eb) < 32 ? (int)(E - eb) : 32, nlm = D.nlm, nb = D.nb;
    T* a = sA[wid] + lane * LA;
    T* a2 = sA2[wid] + lane * LA;
    T* p = sP[wid] + lane * LP;
    T* p2 = sP2[wid] + lane * LP;
    if (lane < ne) {
        const int e = (int)eb + lane;
        EdgeGeo<T> g;
        edge_geo<T>(vec + 3 * e, rc, warp, nb, D.L, mode == 1, g);
        if (mode == 0) {
#pragma unroll
            for (int lm = 0; lm < kMaxLM; ++lm)
                if (lm < nlm) { a[lm] = g.Y[lm]; a2[lm] = (T)0; }
#pragma unroll
            for (int n = 0; n < kMaxNB; ++n)
                if (n < nb) { p[n] = g.phi[n]; p2[n] = (T)0; }
        } else {
            const int i = rcv[e], j = snd[e];
            const T* ep = eps + 9 * afr[i];
            const T* ve = vec + 3 * e;
            T w[3];
#pragma unroll
            for (int c = 0; c < 3; ++c)
                w[c] = v[3 * j + c] - v[3 * i + c] + ep[3 * c] * ve[0] + ep[3 * c + 1] * ve[1] + ep[3 * c + 2] * ve[2];
            const T uw = g.u[0] * w[0] + g.u[1] * w[1] + g.u[2] * w[2];
#pragma unroll
            for (int lm = 0; lm < kMaxLM; ++lm)
                if (lm < nlm) {
                    a[lm] = g.gY[lm][0] * w[0] + g.gY[lm][1] * w[1] + g.gY[lm][2] * w[2];
                    a2[lm] = g.Y[lm];
                }
#pragma unroll
            for (int n = 0; n < kMaxNB; ++n)
                if (n < nb) { p[n] = g.phi[n]; p2[n] = g.dphi[n] * uw; }
        }
    }
    __syncwarp();
    const int nbs = nlm * nb, tot = ne * nbs;
    T* out = Bout + (size_t)eb * nbs;
    const T *A = sA[wid], *A2 = sA2[wid], *P = sP[wid], *P2 = sP2[wid];
    for (int f = lane; f < tot; f += 32) {
        const int el = f / nbs, idx = f - el * nbs, lm = idx / nb, n = idx - lm * nb;
        out[f] = A[el * LA + lm] * P[el * LP + n] + A2[el * LA + lm] * P2[el * LP + n];
    }
}

// G2e_l[(i, m), n Cm + k] = sum_{e=(i<-j)} Bb[e][lm, n] xm_j[k]  (mode 0);  tangent rows (mode 1):
// sum_e Bd[e] xm_j + Bb[e] xmd_j. One block of 256 per receiver, edges staged in shared memory in chunks.
constexpr int kG2eChunk = 8;
constexpr int kG2eAcc = 24;  // nlm nb Cm <= 256 * 24
template <typename T>
__global__ void __launch_bounds__(256) k_g2e_fwd(int N, Dims D, const int* __restrict__ row, const int* __restrict__ snd,
                                                 const T* __restrict__ Bb, const T* __restrict__ Bd, const T* __restrict__ xm,
                                                 int mode, LPtr G2e) {
    extern __shared__ unsigned char smem_raw[];
    const int nbs = D.nlm * D.nb, Cm = D.Cm;
    T* sb = reinterpret_cast<T*>(smem_raw);
    T* sbd = sb + kG2eChunk * nbs;
    T* sx = sbd + kG2eChunk * nbs;
    T* sxd = sx + kG2eChunk * Cm;
    const int i = blockIdx.x;
    const int tot = nbs * Cm;
    T acc[kG2eAcc];
#pragma unroll
    for (int t = 0; t < kG2eAcc; ++t) acc[t] = (T)0;
    const int e0 = row[i], e1 = row[i + 1];
    for (int c0 = e0; c0 < e1; c0 += kG2eChunk) {
        const int ne = min(kG2eChunk, e1 - c0);
        __syncthreads();
        for (int t = threadIdx.x; t < ne * nbs; t += blockDim.x) {
            sb[t] = Bb[(size_t)c0 * nbs + t];
            if (mode == 1) sbd[t] = Bd[(size_t)c0 * nbs + t];
        }
        for (int t = threadIdx.x; t < ne * Cm; t += blockDim.x) {
            const int el = t / Cm, k = t % Cm, j = snd[c0 + el];
            sx[t] = xm[(size_t)j * Cm + k];
            if (mode == 1) sxd[t] = xm[(size_t)N * Cm + (size_t)j * Cm + k];
        }
        __syncthreads();
#pragma unroll
        for (int t = 0; t < kG2eAcc; ++t) {
            const int idx = threadIdx.x + blockDim.x * t;
            if (idx < tot) {
                const int lmn = idx / Cm, k = idx % Cm;
                T s = (T)0;
                if (mode == 0)
                    for (int el = 0; el < ne; ++el) s += sb[el * nbs + lmn] * sx[el * Cm + k];
                else
                    for (int el = 0; el < ne; ++el) s += sbd[el * nbs + lmn] * sx[el * Cm + k] + sb[el * nbs + lmn] * sxd[el * Cm + k];
                acc[t] += s;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < kG2eAcc; ++t) {
        const int idx = threadIdx.x + blockDim.x * t;
        if (idx < tot) {
            const int lmn = idx / Cm, k = idx % Cm, lm = lmn / D.nb, n = lmn % D.nb;
            const int l = l_of<T>(lm), m = lm - l * l, m2 = 2 * l + 1;
            T* out = (T*)G2e.p[l] + (mode ? (size_t)N * m2 * D.nb * Cm : 0);
            out[((size_t)i * m2 + m) * D.nb * Cm + n * Cm + k] = acc[t];
        }
    }
}

// force pass: g_e += sum_{lm, n} (sum_k G2eb_i[lm][n, k] xm_j[k]) d(Y_lm phi_n)/dvec_e   (one thread per edge)
template <typename T>
__global__ void k_g2e_force(int E, Dims D, T rc, T warp, const int* __restrict__ rcv, const int* __restrict__ snd,
                            const T* __restrict__ vec, LPtr G2eb, const T* __restrict__ xm, T* __restrict__ g) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E) return;
    EdgeGeo<T> geo;
    edge_geo<T>(vec + 3 * e, rc, warp, D.nb, D.L, true, geo);
    const int i = rcv[e], j = snd[e], Cm = D.Cm;
    // the sender's xm in registers (Cm <= 32; the old loop reloaded it for every (lm, n))
    T xr[32];
#pragma unroll
    for (int k = 0; k < 32; ++k) xr[k] = k < Cm ? xm[(size_t)j * Cm + k] : (T)0;
    T gx = (T)0, gy = (T)0, gz = (T)0, bs = (T)0;
    for (int lm = 0; lm < D.nlm; ++lm) {
        const int l = l_of<T>(lm), m = lm - l * l, m2 = 2 * l + 1;
        const T* gb = (const T*)G2eb.p[l] + ((size_t)i * m2 + m) * D.nb * Cm;
        T a = (T)0, b = (T)0;
#pragma unroll
        for (int n = 0; n < kMaxNB; ++n) {
            if (n < D.nb) {
                T dd0 = (T)0, dd1 = (T)0;
#pragma unroll
                for (int k = 0; k < 32; k += 2) {
                    if (k < Cm) dd0 += gb[n * Cm + k] * xr[k];
                    if (k + 1 < Cm) dd1 += gb[n * Cm + k + 1] * xr[k + 1];
                }
                const T dd = dd0 + dd1;
                a += dd * geo.phi[n];
                b += dd * geo.dphi[n];
            }
        }
        gx += a * geo.gY[lm][0]; gy += a * geo.gY[lm][1]; gz += a * geo.gY[lm][2];
        bs += b * geo.Y[lm];
    }
    g[3 * e + 0] += gx + bs * geo.u[0];
    g[3 * e + 1] += gy + bs * geo.u[1];
    g[3 * e + 2] += gz + bs * geo.u[2];
}

// sender gather through the reverse edges: xmb_i[k] = sum_{e in row(i)} sum_{lm,n} (-1)^l (Bb[e] G2eb_j + Bd[e] G2edb_j),
// xmdb_i[k] = sum_e (-1)^l Bb[e] G2edb_j (dual). One block of kXmW warps per atom (Cm <= 32); in a warp lane = h Cm + k
// with H = 32 / Cm groups, group (warp, h) takes every (kXmW H)-th edge, and the groups' sums are added in a fixed order
// (deterministic). The old form ran one warp per atom with lanes past Cm idle: ~8 warps per SM, latency-bound. Assigns.
constexpr int kXmW = 4;
template <typename T>
__global__ void __launch_bounds__(kXmW * 32) k_g2e_xm_gather(int N, Dims D, const int* __restrict__ row, const int* __restrict__ snd,
                                                             const T* __restrict__ Bb, const T* __restrict__ Bd, LPtr G2eb, int dual,
                                                             T* __restrict__ xmb) {
    __shared__ T red[2][kXmW * 32];
    const int i = blockIdx.x, lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const int nb = D.nb, nbs = D.nlm * nb, Cm = D.Cm, H = 32 / Cm;
    const int h = lane / Cm, k = lane - h * Cm, G = kXmW * H;
    T a = (T)0, ad = (T)0;
    if (h < H) {
        const int e1 = row[i + 1];
        for (int e = row[i] + wid * H + h; e < e1; e += G) {
            const int j = snd[e];
            const T* b = Bb + (size_t)e * nbs;
            const T* bd = dual ? Bd + (size_t)e * nbs : nullptr;
            for (int lm = 0; lm < D.nlm; ++lm) {
                const int l = l_of<T>(lm), m = lm - l * l, m2 = 2 * l + 1;
                const T sg = (l & 1) ? (T)-1 : (T)1;
                const size_t rb = ((size_t)j * m2 + m) * nb * Cm + k;
                const T* gb = (const T*)G2eb.p[l] + rb;
                const T* gdb = (const T*)G2eb.p[l] + (size_t)N * m2 * nb * Cm + rb;
                T s = (T)0, sd = (T)0;
#pragma unroll 4
                for (int n = 0; n < nb; ++n) {
                    const T bv = b[lm * nb + n];
                    s += bv * gb[n * Cm];
                    if (dual) {
                        const T gd = gdb[n * Cm];
                        s += bd[lm * nb + n] * gd;
                        sd += bv * gd;
                    }
                }
                a += sg * s;
                ad += sg * sd;
            }
        }
    }
    red[0][threadIdx.x] = a;
    red[1][threadIdx.x] = ad;
    __syncthreads();
    if (threadIdx.x < Cm) {
        T s = (T)0, sd = (T)0;
        for (int w = 0; w < kXmW; ++w)
            for (int hh = 0; hh < H; ++hh) {
                const int t = w * 32 + hh * Cm + threadIdx.x;
                s += red[0][t];
                sd += red[1][t];
            }
        xmb[(size_t)i * Cm + threadIdx.x] = s;
        if (dual) xmb[(size_t)N * Cm + (size_t)i * Cm + threadIdx.x] = sd;
    }
}

// f2 = [A2_0[:, 0, :] | d2_1..L],  d2_l[k] = sum_m PQ2_l[i, m, k] PQ2_l[i, m, K2e + k]  (both halves if dual)
template <typename T>
__global__ void k_f2_fwd(int N, Dims D, LPtr A2, LPtr PQ2, T* __restrict__ f2, int dual) {
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    const int half = dual ? 2 : 1;
    if (t >= (long)N * D.D2f * half) return;
    const int hf = (int)(t / ((long)N * D.D2f));
    const long tt = t % ((long)N * D.D2f);
    const int i = (int)(tt / D.D2f), c = (int)(tt % D.D2f);
    T out = (T)0;
    if (c < D.C2) {
        out = ((const T*)A2.p[0])[(size_t)hf * N * D.C2 + (size_t)i * D.C2 + c];
    } else {
        const int l = 1 + (c - D.C2) / D.K2e, k = (c - D.C2) % D.K2e, m2 = 2 * l + 1, np = 2 * D.K2e;
        const T* pq = (const T*)PQ2.p[l];
        const size_t base = (size_t)i * m2 * np, dbase = (size_t)N * m2 * np + base;
        for (int m = 0; m < m2; ++m) {
            const T u = pq[base + m * np + k], vv = pq[base + m * np + D.K2e + k];
            if (hf == 0) out += u * vv;
            else out += pq[dbase + m * np + k] * vv + u * pq[dbase + m * np + D.K2e + k];
        }
    }
    f2[t] = out;
}
template <typename T>
__global__ void k_f2_bwd(int N, Dims D, LPtr PQ2, const T* __restrict__ f2b, LPtr PQ2b, LPtr A2b, int dual) {
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long)N * D.D2f) return;
    const int i = (int)(t / D.D2f), c = (int)(t % D.D2f);
    const T xb = f2b[t];
    const T xdb = dual ? f2b[(size_t)N * D.D2f + t] : (T)0;
    if (c < D.C2) {
        T* a0 = (T*)A2b.p[0];
        a0[(size_t)i * D.C2 + c] = xb;
        if (dual) a0[(size_t)N * D.C2 + (size_t)i * D.C2 + c] = xdb;
        return;
    }
    const int l = 1 + (c - D.C2) / D.K2e, k = (c - D.C2) % D.K2e, m2 = 2 * l + 1, np = 2 * D.K2e;
    const T* pq = (const T*)PQ2.p[l];
    T* pb = (T*)PQ2b.p[l];
    const size_t base = (size_t)i * m2 * np, dbase = (size_t)N * m2 * np + base;
    for (int m = 0; m < m2; ++m) {
        const T u = pq[base + m * np + k], vv = pq[base + m * np + D.K2e + k];
        if (dual) {
            const T ud = pq[dbase + m * np + k], vd = pq[dbase + m * np + D.K2e + k];
            pb[base + m * np + k] = xb * vv + xdb * vd;
            pb[base + m * np + D.K2e + k] = xb * u + xdb * ud;
            pb[dbase + m * np + k] = xdb * vv;
            pb[dbase + m * np + D.K2e + k] = xdb * u;
        } else {
            pb[base + m * np + k] = xb * vv;
            pb[base + m * np + D.K2e + k] = xb * u;
        }
    }
}

// ============================================================================== losses (FastLR-SK k_loss_ef_s & co.)
template <typename T>
__global__ void k_loss_ef_s(int N, int G, int has_stress, double we, double wf, double ws, const int* __restrict__ afr,
                            const T* __restrict__ gw, const T* __restrict__ na_f, const T* __restrict__ vol,
                            const T* __restrict__ E_pred, const T* __restrict__ E_ref, const T* __restrict__ F_pred,
                            const T* __restrict__ F_ref, const T* __restrict__ V_pred, const T* __restrict__ S_ref,
                            const int* __restrict__ has_S, T* __restrict__ bar_enode, T* __restrict__ dF,
                            T* __restrict__ dV, double* __restrict__ loss_acc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        const int g = afr[i];
        const T w_g = gw[g];
        const T inv_na = (T)1 / na_f[g];
        const T de = (E_pred[g] - E_ref[g]) * inv_na;
        bar_enode[i] = (T)(2.0 * we / (double)G) * w_g * de * inv_na;
        const T f_coef = (T)(wf / (double)(3 * N)) * w_g;
        double lf = 0.0;
        for (int a = 0; a < 3; ++a) {
            const T df = F_pred[3 * i + a] - F_ref[3 * i + a];
            dF[3 * i + a] = (T)2 * f_coef * df;
            lf += (double)(f_coef * df * df);
        }
        atomicAdd(loss_acc, lf);
    }
    if (i < G) {
        const T w_g = gw[i];
        const T de = (E_pred[i] - E_ref[i]) / na_f[i];
        atomicAdd(loss_acc, (we / (double)G) * (double)(w_g * de * de));
        for (int t = 0; t < 9; ++t) dV[9 * i + t] = (T)0;
        if (has_stress && has_S[i]) {
            const T inv_vol = (T)1 / vol[i];
            const T s_coef = (T)(ws / (double)(9 * G)) * w_g;
            double ls = 0.0;
            for (int t = 0; t < 9; ++t) {
                const T ds = V_pred[9 * i + t] * inv_vol - S_ref[9 * i + t];
                dV[9 * i + t] = (T)2 * s_coef * inv_vol * ds;
                ls += (double)(s_coef * ds * ds);
            }
            atomicAdd(loss_acc, ls);
        }
    }
}
template <typename T>
__global__ void k_loss_ei_stats(int N, int S, const int* __restrict__ afr, const int* __restrict__ zsp, const T* __restrict__ e_node,
                                T* __restrict__ gs_sum, T* __restrict__ gs_cnt) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const int gs = afr[i] * S + zsp[i];
    atomicAdd(gs_sum + gs, e_node[i]);
    atomicAdd(gs_cnt + gs, (T)1);
}
template <typename T>
__global__ void k_loss_ei_grad1(int N, int S, double wei, const int* __restrict__ afr, const int* __restrict__ zsp,
                                const T* __restrict__ gw, const T* __restrict__ e_node, const T* __restrict__ ei_ref,
                                const T* __restrict__ gs_sum, const T* __restrict__ gs_cnt, T* __restrict__ gs_grad,
                                T* __restrict__ bar_enode, double* __restrict__ loss_acc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const int g = afr[i], gs = g * S + zsp[i];
    const T cnt = gs_cnt[gs] > (T)1 ? gs_cnt[gs] : (T)1;
    const T diff = (e_node[i] - gs_sum[gs] / cnt) - ei_ref[i];
    const T coef = (T)(wei / (double)N) * gw[g];
    const T gr = (T)2 * coef * diff;
    bar_enode[i] += gr;
    atomicAdd(gs_grad + gs, gr / cnt);
    atomicAdd(loss_acc, (double)(coef * diff * diff));
}
template <typename T>
__global__ void k_loss_ei_grad2(int N, int S, const int* __restrict__ afr, const int* __restrict__ zsp, const T* __restrict__ gs_grad,
                                T* __restrict__ bar_enode) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    bar_enode[i] -= gs_grad[afr[i] * S + zsp[i]];
}
template <typename T>
__global__ void k_loss_mol_accum(int N, const int* __restrict__ mol, const T* __restrict__ arms, const T* __restrict__ F_pred,
                                 const T* __restrict__ F_ref, T* __restrict__ dnet, T* __restrict__ dtrq) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const int m = mol[i];
    if (m < 0) return;
    const T dx = F_pred[3 * i] - F_ref[3 * i], dy = F_pred[3 * i + 1] - F_ref[3 * i + 1], dz = F_pred[3 * i + 2] - F_ref[3 * i + 2];
    const T ax = arms[3 * i], ay = arms[3 * i + 1], az = arms[3 * i + 2];
    atomicAdd(dnet + 3 * m, dx); atomicAdd(dnet + 3 * m + 1, dy); atomicAdd(dnet + 3 * m + 2, dz);
    atomicAdd(dtrq + 3 * m, ay * dz - az * dy);
    atomicAdd(dtrq + 3 * m + 1, az * dx - ax * dz);
    atomicAdd(dtrq + 3 * m + 2, ax * dy - ay * dx);
}
template <typename T>
__global__ void k_loss_mol_loss(int M, int n_mol_g, double w_mol, double net_s, double trq_s, const int* __restrict__ mol_g,
                                const int* __restrict__ n_mol_per_g, const T* __restrict__ gw, const T* __restrict__ dnet,
                                const T* __restrict__ dtrq, double* __restrict__ loss_acc) {
    const int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;
    const int g = mol_g[m];
    const double sc = (w_mol / (double)n_mol_g) / (double)(3 * n_mol_per_g[g]) * (double)gw[g];
    double n2 = 0.0, t2 = 0.0;
    for (int a = 0; a < 3; ++a) {
        n2 += (double)dnet[3 * m + a] * (double)dnet[3 * m + a];
        t2 += (double)dtrq[3 * m + a] * (double)dtrq[3 * m + a];
    }
    atomicAdd(loss_acc, sc * (net_s * n2 + trq_s * t2));
}
template <typename T>
__global__ void k_loss_mol_grad(int N, int n_mol_g, double w_mol, double net_s, double trq_s, const int* __restrict__ afr,
                                const int* __restrict__ mol, const int* __restrict__ n_mol_per_g, const T* __restrict__ gw,
                                const T* __restrict__ arms, const T* __restrict__ dnet, const T* __restrict__ dtrq,
                                T* __restrict__ dF) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const int m = mol[i];
    if (m < 0) return;
    const int g = afr[i];
    const T sc = (T)(2.0 * (w_mol / (double)n_mol_g) / (double)(3 * n_mol_per_g[g])) * gw[g];
    const T ns = sc * (T)net_s, ts = sc * (T)trq_s;
    const T nx = dnet[3 * m], ny = dnet[3 * m + 1], nz = dnet[3 * m + 2];
    const T tx = dtrq[3 * m], ty = dtrq[3 * m + 1], tz = dtrq[3 * m + 2];
    const T ax = arms[3 * i], ay = arms[3 * i + 1], az = arms[3 * i + 2];
    dF[3 * i] += ns * nx + ts * (ty * az - tz * ay);
    dF[3 * i + 1] += ns * ny + ts * (tz * ax - tx * az);
    dF[3 * i + 2] += ns * nz + ts * (tx * ay - ty * ax);
}

// alpha_i = bar_enode_i sw_i + swdot_i, beta_i = sw_i
template <typename T>
__global__ void k_alpha_beta(int N, const T* __restrict__ bar_enode, const T* __restrict__ sw, const T* __restrict__ swdot,
                             T* __restrict__ al, T* __restrict__ be) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    al[i] = bar_enode[i] * sw[i] + swdot[i];
    be[i] = sw[i];
}
// eps_g = sym(dV_g)
template <typename T>
__global__ void k_sym_eps(int B, const T* __restrict__ dV, T* __restrict__ eps) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= 9 * B) return;
    const int g = t / 9, a = (t % 9) / 3, b = t % 3;
    eps[t] = (T)0.5 * (dV[9 * g + 3 * a + b] + dV[9 * g + 3 * b + a]);
}

template <typename T>
__global__ void k_fill(long n, T v, T* __restrict__ p) {
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t < n) p[t] = v;
}

// ============================================================================== atom-centered equivariant P-block (L >= 2)
// Bilinear O(3)-equivariant couplings on projected moments PU[l] ([N*(2l+1), 2*PR], left u = 0..PR-1, right v = PR..2*PR-1)
// producing PB[0] ([N, 3*PR]: 0x0->0, 1x1->0, 2x2->0), PB[1] ([3N, 2*PR]: 0x1->1, 1x2->1),
//           PB[2] ([5N, 3*PR]: 0x2->2, 1x1->2, 2x2->2).
template <typename T>
__device__ __forceinline__ void pblock_bilin_eval(T u0, T v0, const T* u1, const T* v1, const T* u2, const T* v2,
                                                  T& z00, T& z110, T& z220, T* z01, T* z121, T* z02, T* z112, T* z222) {
    z00 += u0 * v0;
    for (int m = 0; m < 3; ++m) z110 += u1[m] * v1[m];
    for (int m = 0; m < 5; ++m) z220 += u2[m] * v2[m];
    for (int m = 0; m < 3; ++m) z01[m] += u0 * v1[m];
    T Mu[9], Mv[9], G[9], q[5];
    l2mat<T>(u2, 1, Mu);
    l2mat<T>(v2, 1, Mv);
    for (int a = 0; a < 3; ++a)
        z121[a] += Mv[3 * a] * u1[0] + Mv[3 * a + 1] * u1[1] + Mv[3 * a + 2] * u1[2];
    for (int m = 0; m < 5; ++m) z02[m] += u0 * v2[m];
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) G[3 * a + b] = u1[a] * v1[b];
    l2adj<T>(G, q);
    for (int m = 0; m < 5; ++m) z112[m] += q[m];
    mm3<T>(Mu, Mv, G);
    l2adj<T>(G, q);
    for (int m = 0; m < 5; ++m) z222[m] += q[m];
}

template <typename T>
__device__ __forceinline__ void pblock_bilin_adj(T z00, T z110, T z220, const T* z01, const T* z121, const T* z02, const T* z112,
                                                 const T* z222, T u0, T v0, const T* u1, const T* v1, const T* u2, const T* v2,
                                                 T& u0b, T& v0b, T* u1b, T* v1b, T* u2b, T* v2b) {
    // 0x0 -> 0
    u0b += z00 * v0;
    v0b += z00 * u0;
    // 1x1 -> 0
    for (int m = 0; m < 3; ++m) { u1b[m] += z110 * v1[m]; v1b[m] += z110 * u1[m]; }
    // 2x2 -> 0
    for (int m = 0; m < 5; ++m) { u2b[m] += z220 * v2[m]; v2b[m] += z220 * u2[m]; }
    // 0x1 -> 1
    for (int m = 0; m < 3; ++m) { u0b += z01[m] * v1[m]; v1b[m] += u0 * z01[m]; }
    // 0x2 -> 2
    for (int m = 0; m < 5; ++m) { u0b += z02[m] * v2[m]; v2b[m] += u0 * z02[m]; }
    // 1x2 -> 1: z121 = Mv u1
    T Mu[9], Mv[9], Mz[9], G[9], q[5];
    l2mat<T>(u2, 1, Mu);
    l2mat<T>(v2, 1, Mv);
    for (int a = 0; a < 3; ++a)
        u1b[a] += Mv[3 * a] * z121[0] + Mv[3 * a + 1] * z121[1] + Mv[3 * a + 2] * z121[2];
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) G[3 * a + b] = z121[a] * u1[b];
    l2adj<T>(G, q);
    for (int m = 0; m < 5; ++m) v2b[m] += q[m];
    // 1x1 -> 2: z112 = l2adj(u1 v1^T)
    l2mat<T>(z112, 1, Mz);
    for (int a = 0; a < 3; ++a) {
        u1b[a] += Mz[3 * a] * v1[0] + Mz[3 * a + 1] * v1[1] + Mz[3 * a + 2] * v1[2];
        v1b[a] += Mz[3 * a] * u1[0] + Mz[3 * a + 1] * u1[1] + Mz[3 * a + 2] * u1[2];
    }
    // 2x2 -> 2: z222 = l2adj(Mu Mv)
    l2mat<T>(z222, 1, Mz);
    mm3<T>(Mz, Mv, G);
    l2adj<T>(G, q);
    for (int m = 0; m < 5; ++m) u2b[m] += q[m];
    mm3<T>(Mu, Mz, G);
    l2adj<T>(G, q);
    for (int m = 0; m < 5; ++m) v2b[m] += q[m];
}

template <typename T>
__global__ void k_pblock_bilin_fwd(int N, int PR, LPtr PU, LPtr PB, int tangent) {
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long)N * PR) return;
    const int i = (int)(t / PR), r = (int)(t % PR), st = 2 * PR;
    const T* U0 = (const T*)PU.p[0];
    const T* U1 = (const T*)PU.p[1];
    const T* U2 = (const T*)PU.p[2];
    T u0 = U0[(size_t)i * st + r], v0 = U0[(size_t)i * st + PR + r];
    T u1[3], v1[3], u2[5], v2[5];
    for (int m = 0; m < 3; ++m) {
        u1[m] = U1[((size_t)i * 3 + m) * st + r];
        v1[m] = U1[((size_t)i * 3 + m) * st + PR + r];
    }
    for (int m = 0; m < 5; ++m) {
        u2[m] = U2[((size_t)i * 5 + m) * st + r];
        v2[m] = U2[((size_t)i * 5 + m) * st + PR + r];
    }
    T z00 = (T)0, z110 = (T)0, z220 = (T)0;
    T z01[3] = {}, z121[3] = {}, z02[5] = {}, z112[5] = {}, z222[5] = {};
    if (!tangent) {
        pblock_bilin_eval<T>(u0, v0, u1, v1, u2, v2, z00, z110, z220, z01, z121, z02, z112, z222);
    } else {
        const size_t d0 = (size_t)N * st, d1 = (size_t)N * 3 * st, d2 = (size_t)N * 5 * st;
        T du0 = U0[d0 + (size_t)i * st + r], dv0 = U0[d0 + (size_t)i * st + PR + r];
        T du1[3], dv1[3], du2[5], dv2[5];
        for (int m = 0; m < 3; ++m) {
            du1[m] = U1[d1 + ((size_t)i * 3 + m) * st + r];
            dv1[m] = U1[d1 + ((size_t)i * 3 + m) * st + PR + r];
        }
        for (int m = 0; m < 5; ++m) {
            du2[m] = U2[d2 + ((size_t)i * 5 + m) * st + r];
            dv2[m] = U2[d2 + ((size_t)i * 5 + m) * st + PR + r];
        }
        pblock_bilin_eval<T>(du0, v0, du1, v1, du2, v2, z00, z110, z220, z01, z121, z02, z112, z222);
        pblock_bilin_eval<T>(u0, dv0, u1, dv1, u2, dv2, z00, z110, z220, z01, z121, z02, z112, z222);
    }
    T* B0 = (T*)PB.p[0];
    T* B1 = (T*)PB.p[1];
    T* B2 = (T*)PB.p[2];
    const size_t io = (size_t)(tangent ? N : 0) + (size_t)i;
    B0[io * (3 * PR) + r] = z00;
    B0[io * (3 * PR) + PR + r] = z110;
    B0[io * (3 * PR) + 2 * PR + r] = z220;
    for (int m = 0; m < 3; ++m) {
        B1[(io * 3 + m) * (2 * PR) + r] = z01[m];
        B1[(io * 3 + m) * (2 * PR) + PR + r] = z121[m];
    }
    for (int m = 0; m < 5; ++m) {
        B2[(io * 5 + m) * (3 * PR) + r] = z02[m];
        B2[(io * 5 + m) * (3 * PR) + PR + r] = z112[m];
        B2[(io * 5 + m) * (3 * PR) + 2 * PR + r] = z222[m];
    }
}

template <typename T>
__global__ void k_pblock_bilin_bwd(int N, int PR, LPtr PU, LPtr PBb, LPtr PUb, int dual) {
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long)N * PR) return;
    const int i = (int)(t / PR), r = (int)(t % PR), st = 2 * PR;
    const T* U0 = (const T*)PU.p[0];
    const T* U1 = (const T*)PU.p[1];
    const T* U2 = (const T*)PU.p[2];
    const T* Bb0 = (const T*)PBb.p[0];
    const T* Bb1 = (const T*)PBb.p[1];
    const T* Bb2 = (const T*)PBb.p[2];
    T u0 = U0[(size_t)i * st + r], v0 = U0[(size_t)i * st + PR + r];
    T u1[3], v1[3], u2[5], v2[5];
    for (int m = 0; m < 3; ++m) {
        u1[m] = U1[((size_t)i * 3 + m) * st + r];
        v1[m] = U1[((size_t)i * 3 + m) * st + PR + r];
    }
    for (int m = 0; m < 5; ++m) {
        u2[m] = U2[((size_t)i * 5 + m) * st + r];
        v2[m] = U2[((size_t)i * 5 + m) * st + PR + r];
    }
    T z00 = Bb0[(size_t)i * (3 * PR) + r];
    T z110 = Bb0[(size_t)i * (3 * PR) + PR + r];
    T z220 = Bb0[(size_t)i * (3 * PR) + 2 * PR + r];
    T z01[3], z121[3], z02[5], z112[5], z222[5];
    for (int m = 0; m < 3; ++m) {
        z01[m] = Bb1[((size_t)i * 3 + m) * (2 * PR) + r];
        z121[m] = Bb1[((size_t)i * 3 + m) * (2 * PR) + PR + r];
    }
    for (int m = 0; m < 5; ++m) {
        z02[m] = Bb2[((size_t)i * 5 + m) * (3 * PR) + r];
        z112[m] = Bb2[((size_t)i * 5 + m) * (3 * PR) + PR + r];
        z222[m] = Bb2[((size_t)i * 5 + m) * (3 * PR) + 2 * PR + r];
    }
    T u0b = (T)0, v0b = (T)0, u1b[3] = {}, v1b[3] = {}, u2b[5] = {}, v2b[5] = {};
    pblock_bilin_adj<T>(z00, z110, z220, z01, z121, z02, z112, z222, u0, v0, u1, v1, u2, v2, u0b, v0b, u1b, v1b, u2b, v2b);
    T* Ub0 = (T*)PUb.p[0];
    T* Ub1 = (T*)PUb.p[1];
    T* Ub2 = (T*)PUb.p[2];
    if (dual) {
        const size_t d0 = (size_t)N * st, d1 = (size_t)N * 3 * st, d2 = (size_t)N * 5 * st;
        const size_t io = (size_t)N + (size_t)i;
        T du0 = U0[d0 + (size_t)i * st + r], dv0 = U0[d0 + (size_t)i * st + PR + r];
        T du1[3], dv1[3], du2[5], dv2[5];
        for (int m = 0; m < 3; ++m) {
            du1[m] = U1[d1 + ((size_t)i * 3 + m) * st + r];
            dv1[m] = U1[d1 + ((size_t)i * 3 + m) * st + PR + r];
        }
        for (int m = 0; m < 5; ++m) {
            du2[m] = U2[d2 + ((size_t)i * 5 + m) * st + r];
            dv2[m] = U2[d2 + ((size_t)i * 5 + m) * st + PR + r];
        }
        T dz00 = Bb0[io * (3 * PR) + r];
        T dz110 = Bb0[io * (3 * PR) + PR + r];
        T dz220 = Bb0[io * (3 * PR) + 2 * PR + r];
        T dz01[3], dz121[3], dz02[5], dz112[5], dz222[5];
        for (int m = 0; m < 3; ++m) {
            dz01[m] = Bb1[(io * 3 + m) * (2 * PR) + r];
            dz121[m] = Bb1[(io * 3 + m) * (2 * PR) + PR + r];
        }
        for (int m = 0; m < 5; ++m) {
            dz02[m] = Bb2[(io * 5 + m) * (3 * PR) + r];
            dz112[m] = Bb2[(io * 5 + m) * (3 * PR) + PR + r];
            dz222[m] = Bb2[(io * 5 + m) * (3 * PR) + 2 * PR + r];
        }
        pblock_bilin_adj<T>(dz00, dz110, dz220, dz01, dz121, dz02, dz112, dz222, du0, dv0, du1, dv1, du2, dv2,
                            u0b, v0b, u1b, v1b, u2b, v2b);
        T du0b = (T)0, dv0b = (T)0, du1b[3] = {}, dv1b[3] = {}, du2b[5] = {}, dv2b[5] = {};
        pblock_bilin_adj<T>(dz00, dz110, dz220, dz01, dz121, dz02, dz112, dz222, u0, v0, u1, v1, u2, v2,
                            du0b, dv0b, du1b, dv1b, du2b, dv2b);
        Ub0[d0 + (size_t)i * st + r] = du0b;
        Ub0[d0 + (size_t)i * st + PR + r] = dv0b;
        for (int m = 0; m < 3; ++m) {
            Ub1[d1 + ((size_t)i * 3 + m) * st + r] = du1b[m];
            Ub1[d1 + ((size_t)i * 3 + m) * st + PR + r] = dv1b[m];
        }
        for (int m = 0; m < 5; ++m) {
            Ub2[d2 + ((size_t)i * 5 + m) * st + r] = du2b[m];
            Ub2[d2 + ((size_t)i * 5 + m) * st + PR + r] = dv2b[m];
        }
    }
    Ub0[(size_t)i * st + r] = u0b;
    Ub0[(size_t)i * st + PR + r] = v0b;
    for (int m = 0; m < 3; ++m) {
        Ub1[((size_t)i * 3 + m) * st + r] = u1b[m];
        Ub1[((size_t)i * 3 + m) * st + PR + r] = v1b[m];
    }
    for (int m = 0; m < 5; ++m) {
        Ub2[((size_t)i * 5 + m) * st + r] = u2b[m];
        Ub2[((size_t)i * 5 + m) * st + PR + r] = v2b[m];
    }
}

// ============================================================================== B2-V: direct vector + dipole-tensor messages
// 1 thread per (atom i, radial n, channel k): accumulates Gvd[i,n,k], Gvt[i,3,n,k], Gvl[i,3,n,k], Gvg[i,3,n,k]
// (mode 0 = primal, mode 1 = tangent written at row offset N)
template <typename T>
__global__ void k_gv_fwd(int N, Dims D, T rc, T warp, const int* __restrict__ row, const int* __restrict__ snd,
                         const T* __restrict__ vec, const T* __restrict__ xm, const T* __restrict__ vs, int mode,
                         const T* __restrict__ v, const T* __restrict__ eps, const int* __restrict__ afr,
                         T* __restrict__ Gvd, T* __restrict__ Gvt, T* __restrict__ Gvl, T* __restrict__ Gvg) {
    const int nb = D.nb, Cv = D.Cv, Cm = D.Cm;
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long)N * nb * Cv) return;
    const int i = (int)(t / (nb * Cv)), rem = (int)(t % (nb * Cv)), n = rem / Cv, k = rem % Cv;
    T ad = (T)0, at[3] = {}, al[3] = {}, ag[3] = {};
    const T* ep = mode ? (eps + 9 * afr[i]) : nullptr;
    for (int e = row[i]; e < row[i + 1]; ++e) {
        const T* ve = vec + 3 * e;
        const T r = tsqrt(ve[0] * ve[0] + ve[1] * ve[1] + ve[2] * ve[2]);
        const T ir = (T)1 / r;
        const T u[3] = {ve[0] * ir, ve[1] * ir, ve[2] * ir};
        T phi[kMaxNB], dphi[kMaxNB];
        radial<T>(r, rc, warp, nb, phi, dphi);
        const T ph = phi[n], dph = dphi[n];
        const int j = snd[e];
        const T xj = xm[(size_t)j * Cm + k];
        T vj[3];
        for (int m = 0; m < 3; ++m) vj[m] = vs[((size_t)j * 3 + m) * Cv + k];
        const T vu = vj[0] * u[0] + vj[1] * u[1] + vj[2] * u[2];
        if (!mode) {
            ad += ph * vu;
            for (int m = 0; m < 3; ++m) {
                at[m] += ph * vj[m];
                al[m] += ph * vu * u[m];
                ag[m] += ph * xj * u[m];
            }
        } else {
            T w[3];
            for (int c = 0; c < 3; ++c)
                w[c] = v[3 * j + c] - v[3 * i + c] + ep[3 * c] * ve[0] + ep[3 * c + 1] * ve[1] + ep[3 * c + 2] * ve[2];
            const T dr = u[0] * w[0] + u[1] * w[1] + u[2] * w[2];
            const T du[3] = {(w[0] - dr * u[0]) * ir, (w[1] - dr * u[1]) * ir, (w[2] - dr * u[2]) * ir};
            const T dph_dr = dph * dr;
            const T dxj = xm[((size_t)N + j) * Cm + k];
            T dvj[3];
            for (int m = 0; m < 3; ++m) dvj[m] = vs[(((size_t)N + j) * 3 + m) * Cv + k];
            const T dvu = (dvj[0] * u[0] + dvj[1] * u[1] + dvj[2] * u[2]) + (vj[0] * du[0] + vj[1] * du[1] + vj[2] * du[2]);
            ad += dph_dr * vu + ph * dvu;
            for (int m = 0; m < 3; ++m) {
                at[m] += dph_dr * vj[m] + ph * dvj[m];
                al[m] += dph_dr * vu * u[m] + ph * (dvu * u[m] + vu * du[m]);
                ag[m] += dph_dr * xj * u[m] + ph * (dxj * u[m] + xj * du[m]);
            }
        }
    }
    const size_t io = (size_t)(mode ? N : 0) + (size_t)i;
    Gvd[(io * nb + n) * Cv + k] = ad;
    for (int m = 0; m < 3; ++m) {
        const size_t o = ((io * 3 + m) * nb + n) * Cv + k;
        Gvt[o] = at[m];
        Gvl[o] = al[m];
        Gvg[o] = ag[m];
    }
}

// Radial contraction: mvec[i, Cm+k] = sum_n Wvd[n,k] Gvd[i,n,k]; vd1[i,m,k] = sum_n (Wvt Gvt + Wvl Gvl); vd2[i,m,k] = sum_n Wvg Gvg
template <typename T>
__global__ void k_gv_contract_fwd(long rows, Dims D, const T* __restrict__ Wvd, const T* __restrict__ Wvt,
                                  const T* __restrict__ Wvl, const T* __restrict__ Wvg, const T* __restrict__ Gvd,
                                  const T* __restrict__ Gvt, const T* __restrict__ Gvl, const T* __restrict__ Gvg,
                                  T* __restrict__ mvec, T* __restrict__ vd1, T* __restrict__ vd2) {
    const int nb = D.nb, Cv = D.Cv, Cm = D.Cm, D2f = D.D2f;
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= rows * Cv) return;
    const long i = t / Cv;
    const int k = (int)(t % Cv);
    T sd = (T)0, d1[3] = {}, d2[3] = {};
    for (int n = 0; n < nb; ++n) {
        const int nk = n * Cv + k;
        sd += Wvd[nk] * Gvd[(i * nb + n) * Cv + k];
        const T wt = Wvt[nk], wl = Wvl[nk], wg = Wvg[nk];
        for (int m = 0; m < 3; ++m) {
            const size_t o = ((i * 3 + m) * nb + n) * Cv + k;
            d1[m] += wt * Gvt[o] + wl * Gvl[o];
            d2[m] += wg * Gvg[o];
        }
    }
    mvec[i * D2f + Cm + k] = sd;
    for (int m = 0; m < 3; ++m) {
        vd1[(i * 3 + m) * Cv + k] = d1[m];
        vd2[(i * 3 + m) * Cv + k] = d2[m];
    }
}

// 5 O(3)-invariant contractions at receiver i: vr.d1, vr.d2, d1.d1, d2.d2, d1.d2 -> mvec[i, Cm+Cv .. Cm+6*Cv-1]
template <typename T>
__global__ void k_b2v_inv_fwd(int N, Dims D, const T* __restrict__ vr, const T* __restrict__ vd1, const T* __restrict__ vd2,
                              T* __restrict__ mvec, int tangent) {
    const int Cv = D.Cv, Cm = D.Cm, D2f = D.D2f;
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long)N * Cv) return;
    const int i = (int)(t / Cv), k = (int)(t % Cv);
    T r[3], a[3], b[3];
    for (int m = 0; m < 3; ++m) {
        const size_t o = ((size_t)i * 3 + m) * Cv + k;
        r[m] = vr[o]; a[m] = vd1[o]; b[m] = vd2[o];
    }
    T f0 = (T)0, f1 = (T)0, f2 = (T)0, f3 = (T)0, f4 = (T)0;
    if (!tangent) {
        for (int m = 0; m < 3; ++m) {
            f0 += r[m] * a[m]; f1 += r[m] * b[m]; f2 += a[m] * a[m]; f3 += b[m] * b[m]; f4 += a[m] * b[m];
        }
    } else {
        T dr[3], da[3], db[3];
        for (int m = 0; m < 3; ++m) {
            const size_t o = (((size_t)N + i) * 3 + m) * Cv + k;
            dr[m] = vr[o]; da[m] = vd1[o]; db[m] = vd2[o];
        }
        for (int m = 0; m < 3; ++m) {
            f0 += dr[m] * a[m] + r[m] * da[m];
            f1 += dr[m] * b[m] + r[m] * db[m];
            f2 += (T)2 * a[m] * da[m];
            f3 += (T)2 * b[m] * db[m];
            f4 += da[m] * b[m] + a[m] * db[m];
        }
    }
    const size_t io = (size_t)(tangent ? N : 0) + (size_t)i;
    T* out = mvec + io * D2f + Cm + Cv + k;
    out[0 * Cv] = f0; out[1 * Cv] = f1; out[2 * Cv] = f2; out[3 * Cv] = f3; out[4 * Cv] = f4;
}

template <typename T>
__global__ void k_b2v_inv_bwd(int N, Dims D, const T* __restrict__ vr, const T* __restrict__ vd1, const T* __restrict__ vd2,
                              const T* __restrict__ mb, T* __restrict__ vrb, T* __restrict__ vd1b, T* __restrict__ vd2b, int dual) {
    const int Cv = D.Cv, Cm = D.Cm, D2f = D.D2f;
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long)N * Cv) return;
    const int i = (int)(t / Cv), k = (int)(t % Cv);
    T r[3], a[3], b[3];
    for (int m = 0; m < 3; ++m) {
        const size_t o = ((size_t)i * 3 + m) * Cv + k;
        r[m] = vr[o]; a[m] = vd1[o]; b[m] = vd2[o];
    }
    const T* g = mb + (size_t)i * D2f + Cm + Cv + k;
    const T g0 = g[0 * Cv], g1 = g[1 * Cv], g2 = g[2 * Cv], g3 = g[3 * Cv], g4 = g[4 * Cv];
    T rb[3], ab[3], bb[3];
    for (int m = 0; m < 3; ++m) {
        rb[m] = g0 * a[m] + g1 * b[m];
        ab[m] = g0 * r[m] + (T)2 * g2 * a[m] + g4 * b[m];
        bb[m] = g1 * r[m] + (T)2 * g3 * b[m] + g4 * a[m];
    }
    if (dual) {
        T dr[3], da[3], db[3];
        for (int m = 0; m < 3; ++m) {
            const size_t o = (((size_t)N + i) * 3 + m) * Cv + k;
            dr[m] = vr[o]; da[m] = vd1[o]; db[m] = vd2[o];
        }
        const T* dg = mb + ((size_t)N + i) * D2f + Cm + Cv + k;
        const T dg0 = dg[0 * Cv], dg1 = dg[1 * Cv], dg2 = dg[2 * Cv], dg3 = dg[3 * Cv], dg4 = dg[4 * Cv];
        for (int m = 0; m < 3; ++m) {
            rb[m] += dg0 * da[m] + dg1 * db[m];
            ab[m] += dg0 * dr[m] + (T)2 * dg2 * da[m] + dg4 * db[m];
            bb[m] += dg1 * dr[m] + (T)2 * dg3 * db[m] + dg4 * da[m];
            const size_t od = (((size_t)N + i) * 3 + m) * Cv + k;
            vrb[od] = dg0 * a[m] + dg1 * b[m];
            vd1b[od] = dg0 * r[m] + (T)2 * dg2 * a[m] + dg4 * b[m];
            vd2b[od] = dg1 * r[m] + (T)2 * dg3 * b[m] + dg4 * a[m];
        }
    }
    for (int m = 0; m < 3; ++m) {
        const size_t o = ((size_t)i * 3 + m) * Cv + k;
        vrb[o] = rb[m]; vd1b[o] = ab[m]; vd2b[o] = bb[m];
    }
}

template <typename T>
__global__ void k_gv_contract_bwd(long rows, Dims D, const T* __restrict__ Wvd, const T* __restrict__ Wvt,
                                  const T* __restrict__ Wvl, const T* __restrict__ Wvg, const T* __restrict__ mb,
                                  const T* __restrict__ vd1b, const T* __restrict__ vd2b, T* __restrict__ Gvdb,
                                  T* __restrict__ Gvtb, T* __restrict__ Gvlb, T* __restrict__ Gvgb) {
    const int nb = D.nb, Cv = D.Cv, Cm = D.Cm, D2f = D.D2f;
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= rows * nb * Cv) return;
    const long i = t / (nb * Cv);
    const int nk = (int)(t % (nb * Cv)), k = nk % Cv;
    Gvdb[t] = Wvd[nk] * mb[i * D2f + Cm + k];
    const T wt = Wvt[nk], wl = Wvl[nk], wg = Wvg[nk];
    for (int m = 0; m < 3; ++m) {
        const size_t o = ((i * 3 + m) * nb + (nk / Cv)) * Cv + k;
        const T a = vd1b[(i * 3 + m) * Cv + k], b = vd2b[(i * 3 + m) * Cv + k];
        Gvtb[o] = wt * a;
        Gvlb[o] = wl * a;
        Gvgb[o] = wg * b;
    }
}

template <typename T>
__global__ void k_wv_grad(long rows, Dims D, const T* __restrict__ mb, const T* __restrict__ vd1b, const T* __restrict__ vd2b,
                          const T* __restrict__ Gvd, const T* __restrict__ Gvt, const T* __restrict__ Gvl, const T* __restrict__ Gvg,
                          T* __restrict__ Wvdb, T* __restrict__ Wvtb, T* __restrict__ Wvlb, T* __restrict__ Wvgb, int rows_per_block) {
    const int nb = D.nb, Cv = D.Cv, Cm = D.Cm, D2f = D.D2f;
    const int nk = threadIdx.x;
    if (nk >= nb * Cv) return;
    const int n = nk / Cv, k = nk % Cv;
    const long r0 = (long)blockIdx.x * rows_per_block, r1 = min(rows, r0 + rows_per_block);
    T sd = (T)0, st = (T)0, sl = (T)0, sg = (T)0;
    for (long i = r0; i < r1; ++i) {
        sd += mb[i * D2f + Cm + k] * Gvd[(i * nb + n) * Cv + k];
        for (int m = 0; m < 3; ++m) {
            const size_t o = ((i * 3 + m) * nb + n) * Cv + k;
            const T a = vd1b[(i * 3 + m) * Cv + k], b = vd2b[(i * 3 + m) * Cv + k];
            st += a * Gvt[o];
            sl += a * Gvl[o];
            sg += b * Gvg[o];
        }
    }
    atomicAdd(Wvdb + nk, sd);
    atomicAdd(Wvtb + nk, st);
    atomicAdd(Wvlb + nk, sl);
    atomicAdd(Wvgb + nk, sg);
}

// B2-V edge force contribution (one thread per edge, adds to g_e)
template <typename T>
__global__ void k_edge_force_v(int E, Dims D, T rc, T warp, const int* __restrict__ rcv, const int* __restrict__ snd,
                               const T* __restrict__ vec, const T* __restrict__ Gvdb, const T* __restrict__ Gvtb,
                               const T* __restrict__ Gvlb, const T* __restrict__ Gvgb, const T* __restrict__ xm,
                               const T* __restrict__ vs, T* __restrict__ g) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E) return;
    const int nb = D.nb, Cv = D.Cv, Cm = D.Cm;
    const T* ve = vec + 3 * e;
    const T r = tsqrt(ve[0] * ve[0] + ve[1] * ve[1] + ve[2] * ve[2]);
    const T ir = (T)1 / r;
    const T u[3] = {ve[0] * ir, ve[1] * ir, ve[2] * ir};
    T phi[kMaxNB], dphi[kMaxNB];
    radial<T>(r, rc, warp, nb, phi, dphi);
    const int i = rcv[e], j = snd[e];
    T f[3] = {};
    for (int k = 0; k < Cv; ++k) {
        const T xj = xm[(size_t)j * Cm + k];
        T vj[3];
        for (int m = 0; m < 3; ++m) vj[m] = vs[((size_t)j * 3 + m) * Cv + k];
        const T p = vj[0] * u[0] + vj[1] * u[1] + vj[2] * u[2];
        for (int n = 0; n < nb; ++n) {
            const T ph = phi[n], dph = dphi[n], ph_r = ph * ir;
            const T gd = Gvdb[((size_t)i * nb + n) * Cv + k];
            T gt[3], gl[3], gg[3];
            for (int m = 0; m < 3; ++m) {
                const size_t o = (((size_t)i * 3 + m) * nb + n) * Cv + k;
                gt[m] = Gvtb[o]; gl[m] = Gvlb[o]; gg[m] = Gvgb[o];
            }
            const T q = gl[0] * u[0] + gl[1] * u[1] + gl[2] * u[2];
            const T qg = gg[0] * u[0] + gg[1] * u[1] + gg[2] * u[2];
            const T gt_v = gt[0] * vj[0] + gt[1] * vj[1] + gt[2] * vj[2];
            // radial part along u
            const T s_rad = dph * (gd * p + gt_v + p * q + xj * qg);
            for (int m = 0; m < 3; ++m) {
                f[m] += s_rad * u[m]
                      + ph_r * ((gd + q) * (vj[m] - p * u[m]) + p * (gl[m] - q * u[m]) + xj * (gg[m] - qg * u[m]));
            }
        }
    }
    for (int m = 0; m < 3; ++m) g[3 * e + m] += f[m];
}

// B2-V sender gather: assigns vsb[j, 3, Cv] and ADDS Gvgb's share to xmb[j, 0..Cv-1] (primal + dual)
template <typename T>
__global__ void k_v_gather(int N, Dims D, T rc, T warp, const int* __restrict__ row, const int* __restrict__ snd,
                           const T* __restrict__ vec, const T* __restrict__ Gvdb, const T* __restrict__ Gvtb,
                           const T* __restrict__ Gvlb, const T* __restrict__ Gvgb, int dual, const T* __restrict__ v,
                           const T* __restrict__ eps, const int* __restrict__ afr, T* __restrict__ vsb, T* __restrict__ xmb) {
    const int nb = D.nb, Cv = D.Cv, Cm = D.Cm;
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long)N * Cv) return;
    const int j = (int)(t / Cv), k = (int)(t % Cv);
    T vb[3] = {}, dvb[3] = {}, xb = (T)0, dxb = (T)0;
    const T* ep = dual ? (eps + 9 * afr[j]) : nullptr;
    for (int e = row[j]; e < row[j + 1]; ++e) {
        // e = (j <- i) has vec_e = x_j - x_i; reverse edge e_orig = (i <- j) has u = -u_e, du = -du_e, dr = +dr_e
        const T* ve = vec + 3 * e;
        const T r = tsqrt(ve[0] * ve[0] + ve[1] * ve[1] + ve[2] * ve[2]);
        const T ir = (T)1 / r;
        const T u[3] = {-ve[0] * ir, -ve[1] * ir, -ve[2] * ir};
        T phi[kMaxNB], dphi[kMaxNB];
        radial<T>(r, rc, warp, nb, phi, dphi);
        const int i = snd[e];
        T dr = (T)0, du[3] = {};
        if (dual) {
            T w[3];
            for (int c = 0; c < 3; ++c)
                w[c] = v[3 * i + c] - v[3 * j + c] + ep[3 * c] * ve[0] + ep[3 * c + 1] * ve[1] + ep[3 * c + 2] * ve[2];
            // u_e = -u, w_orig = -w -> dr = u_e . w = (-u) . w
            dr = -(u[0] * w[0] + u[1] * w[1] + u[2] * w[2]);
            // du_orig = -du_e = -(w - dr * u_e) / r = -(w + dr * u) / r
            for (int m = 0; m < 3; ++m) du[m] = -(w[m] + dr * u[m]) * ir;
        }
        for (int n = 0; n < nb; ++n) {
            const T ph = phi[n], dph_dr = dphi[n] * dr;
            const T gd = Gvdb[((size_t)i * nb + n) * Cv + k];
            T gt[3], gl[3], gg[3];
            for (int m = 0; m < 3; ++m) {
                const size_t o = (((size_t)i * 3 + m) * nb + n) * Cv + k;
                gt[m] = Gvtb[o]; gl[m] = Gvlb[o]; gg[m] = Gvgb[o];
            }
            const T q = gl[0] * u[0] + gl[1] * u[1] + gl[2] * u[2];
            const T qg = gg[0] * u[0] + gg[1] * u[1] + gg[2] * u[2];
            for (int m = 0; m < 3; ++m) vb[m] += ph * (gd * u[m] + gt[m] + q * u[m]);
            xb += ph * qg;
            if (dual) {
                const size_t id = (size_t)N + (size_t)i;
                const T dgd = Gvdb[(id * nb + n) * Cv + k];
                T dgt[3], dgl[3], dgg[3];
                for (int m = 0; m < 3; ++m) {
                    const size_t o = ((id * 3 + m) * nb + n) * Cv + k;
                    dgt[m] = Gvtb[o]; dgl[m] = Gvlb[o]; dgg[m] = Gvgb[o];
                }
                const T dq = dgl[0] * u[0] + dgl[1] * u[1] + dgl[2] * u[2];
                const T dq_du = dgl[0] * du[0] + dgl[1] * du[1] + dgl[2] * du[2];
                const T dqg = dgg[0] * u[0] + dgg[1] * u[1] + dgg[2] * u[2];
                const T dqg_du = dgg[0] * du[0] + dgg[1] * du[1] + dgg[2] * du[2];
                for (int m = 0; m < 3; ++m) {
                    vb[m] += dph_dr * (dgd * u[m] + dgt[m] + dq * u[m]) + ph * (dgd * du[m] + dq_du * u[m] + dq * du[m]);
                    dvb[m] += ph * (dgd * u[m] + dgt[m] + dq * u[m]);
                }
                xb += dph_dr * dqg + ph * dqg_du;
                dxb += ph * dqg;
            }
        }
    }
    for (int m = 0; m < 3; ++m) vsb[((size_t)j * 3 + m) * Cv + k] = vb[m];
    xmb[(size_t)j * Cm + k] += xb;
    if (dual) {
        for (int m = 0; m < 3; ++m) vsb[(((size_t)N + j) * 3 + m) * Cv + k] = dvb[m];
        xmb[((size_t)N + j) * Cm + k] += dxb;
    }
}

// ============================================================================== B2-VT: Tensor-Core Vector-Jacobian 2-Hop
// Compact sender message m_j = [xm_j(Cs), vs_j(3, Cv)] (M2 = Cs + 3*Cv).
// Shared edge basis b_e = phi_{0..nb2-1}(r) (x) [1, u_x, u_y, u_z] (B2 = 4*nb2), zero per-edge filter weights.
// Per-atom tensor M_i[B2, M2] = sum_e b_e m_j^T decomposes into exact O(3) irreps:
//   l=0: S_0[nb2, Cs] + Div[nb2, Cv] (trace of u (x) v_j)
//   l=1 polar: V_grad[nb2, Cs] + V_par[nb2, Cv] -> Wv1 -> P1, Q1 -> (P1.Q1, vr.P1, vr.Q1)
//   l=1 axial (curl): Vc[nb2, Cv] (antisym of u (x) v_j) -> Wvc -> Pc, Qc -> (Pc.Qc)
//   l=2 quadrupole: Vq[nb2, Cv] (sym traceless of u (x) v_j, 5 comps) -> Wvq -> Pq, Qq -> (Pq:Qq)

template <typename T>
__global__ void k_b2vt_pack_m(int rows, int Cs, int Cv, const T* __restrict__ xm, const T* __restrict__ vs, T* __restrict__ msend) {
    const int M2 = Cs + 3 * Cv;
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long)rows * M2) return;
    const int r = (int)(t / M2), q = (int)(t % M2);
    if (q < Cs) {
        msend[t] = xm[(size_t)r * Cs + q];
    } else {
        const int a = (q - Cs) / Cv, k = (q - Cs) % Cv;
        msend[t] = vs[((size_t)r * 3 + a) * Cv + k];
    }
}

template <typename T>
__global__ void k_b2vt_unpack_mb(int rows, int Cs, int Cv, const T* __restrict__ msendb, T* __restrict__ xmb, T* __restrict__ vsb) {
    const int M2 = Cs + 3 * Cv;
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long)rows * M2) return;
    const int r = (int)(t / M2), q = (int)(t % M2);
    if (q < Cs) {
        xmb[(size_t)r * Cs + q] = msendb[t];
    } else {
        const int a = (q - Cs) / Cv, k = (q - Cs) % Cv;
        vsb[((size_t)r * 3 + a) * Cv + k] = msendb[t];
    }
}

// Receiver gather: M_i[B2, M2] = sum_{e in row(i)} b_e[B2] * m_j[M2] (primal or tangent)
template <typename T>
__global__ void k_b2vt_gather(int N, Dims D, T rc, T warp, const int* __restrict__ row, const int* __restrict__ snd,
                              const T* __restrict__ vec, const T* __restrict__ msend, int tangent, const T* __restrict__ v,
                              const T* __restrict__ eps, const int* __restrict__ afr, T* __restrict__ M) {
    const int nb2 = D.nb2, B2 = 4 * nb2, M2 = D.Cm + 3 * D.Cv;
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long)N * M2) return;
    const int i = (int)(t / M2), q = (int)(t % M2);
    T acc[4 * kMaxNB];
    for (int p = 0; p < B2; ++p) acc[p] = (T)0;
    const T* ep = tangent ? (eps + 9 * afr[i]) : nullptr;
    for (int e = row[i]; e < row[i + 1]; ++e) {
        const int j = snd[e];
        const T* ve = vec + 3 * e;
        const T r = tsqrt(ve[0] * ve[0] + ve[1] * ve[1] + ve[2] * ve[2]);
        const T ir = (T)1 / r;
        const T u[3] = {ve[0] * ir, ve[1] * ir, ve[2] * ir};
        T phi[kMaxNB], dphi[kMaxNB];
        if (!tangent) {
            radial<T>(r, rc, warp, nb2, phi, dphi);
            const T mj = msend[(size_t)j * M2 + q];
            for (int n = 0; n < nb2; ++n) {
                const T ph = phi[n] * mj;
                acc[4 * n + 0] += ph;
                acc[4 * n + 1] += ph * u[0];
                acc[4 * n + 2] += ph * u[1];
                acc[4 * n + 3] += ph * u[2];
            }
        } else {
            radial<T>(r, rc, warp, nb2, phi, dphi);
            T w[3];
            for (int c = 0; c < 3; ++c)
                w[c] = v[3 * j + c] - v[3 * i + c] + ep[3 * c] * ve[0] + ep[3 * c + 1] * ve[1] + ep[3 * c + 2] * ve[2];
            const T dr = u[0] * w[0] + u[1] * w[1] + u[2] * w[2];
            const T du[3] = {(w[0] - dr * u[0]) * ir, (w[1] - dr * u[1]) * ir, (w[2] - dr * u[2]) * ir};
            const T mj = msend[(size_t)j * M2 + q];
            const T dmj = msend[((size_t)N + j) * M2 + q];
            for (int n = 0; n < nb2; ++n) {
                const T ph = phi[n], dph_dr = dphi[n] * dr;
                acc[4 * n + 0] += dph_dr * mj + ph * dmj;
                for (int a = 0; a < 3; ++a)
                    acc[4 * n + 1 + a] += (dph_dr * u[a] + ph * du[a]) * mj + ph * u[a] * dmj;
            }
        }
    }
    const size_t io = (size_t)(tangent ? N : 0) + (size_t)i;
    T* out = M + io * (size_t)B2 * M2 + q;
    for (int p = 0; p < B2; ++p) out[(size_t)p * M2] = acc[p];
}

// Linear O(3) irrep decomposition of M[rows, B2, M2] -> mvec[rows, 0..Ns-1], V1[rows, 3, Ns], Vc[rows, 3, Nc], Vq[rows, 5, Nc]
template <typename T>
__global__ void k_b2vt_decomp_fwd(int rows, Dims D, const T* __restrict__ M, T* __restrict__ mvec,
                                  T* __restrict__ V1, T* __restrict__ Vc, T* __restrict__ Vq) {
    const int nb2 = D.nb2, Cs = D.Cm, Cv = D.Cv, B2 = 4 * nb2, M2 = Cs + 3 * Cv;
    const int Ns = nb2 * (Cs + Cv), Nc = nb2 * Cv, D2f = D.D2f;
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const T* Mi = M + (size_t)r * B2 * M2;
    auto at = [&](int p, int q) -> T { return Mi[(size_t)p * M2 + q]; };
    T* mv = mvec + (size_t)r * D2f;
    const T IS2 = (T)0.7071067811865475244;   // 1/sqrt(2)
    const T IS6 = (T)0.40824829046386301637;  // 1/sqrt(6)
    for (int n = 0; n < nb2; ++n) {
        for (int c = 0; c < Cs; ++c) {
            const int idx = n * Cs + c;
            mv[idx] = at(4 * n + 0, c);
            for (int a = 0; a < 3; ++a) V1[((size_t)r * 3 + a) * Ns + idx] = at(4 * n + 1 + a, c);
        }
        for (int k = 0; k < Cv; ++k) {
            const int idx_s = nb2 * Cs + n * Cv + k;
            const int idx_c = n * Cv + k;
            T Tmat[3][3];
            for (int a = 0; a < 3; ++a) {
                V1[((size_t)r * 3 + a) * Ns + idx_s] = at(4 * n + 0, Cs + a * Cv + k);
                for (int b_ = 0; b_ < 3; ++b_) Tmat[a][b_] = at(4 * n + 1 + a, Cs + b_ * Cv + k);
            }
            mv[idx_s] = Tmat[0][0] + Tmat[1][1] + Tmat[2][2];
            Vc[((size_t)r * 3 + 0) * Nc + idx_c] = Tmat[1][2] - Tmat[2][1];
            Vc[((size_t)r * 3 + 1) * Nc + idx_c] = Tmat[2][0] - Tmat[0][2];
            Vc[((size_t)r * 3 + 2) * Nc + idx_c] = Tmat[0][1] - Tmat[1][0];
            Vq[((size_t)r * 5 + 0) * Nc + idx_c] = (Tmat[0][1] + Tmat[1][0]) * IS2;
            Vq[((size_t)r * 5 + 1) * Nc + idx_c] = (Tmat[0][2] + Tmat[2][0]) * IS2;
            Vq[((size_t)r * 5 + 2) * Nc + idx_c] = (Tmat[1][2] + Tmat[2][1]) * IS2;
            Vq[((size_t)r * 5 + 3) * Nc + idx_c] = (Tmat[0][0] - Tmat[1][1]) * IS2;
            Vq[((size_t)r * 5 + 4) * Nc + idx_c] = ((T)2 * Tmat[2][2] - Tmat[0][0] - Tmat[1][1]) * IS6;
        }
    }
}

// Exact linear transpose of k_b2vt_decomp_fwd: (mb[0..Ns-1], V1b, Vcb, Vqb) -> dM[rows, B2, M2]
template <typename T>
__global__ void k_b2vt_decomp_bwd(int rows, Dims D, const T* __restrict__ mb, const T* __restrict__ V1b,
                                  const T* __restrict__ Vcb, const T* __restrict__ Vqb, T* __restrict__ dM) {
    const int nb2 = D.nb2, Cs = D.Cm, Cv = D.Cv, B2 = 4 * nb2, M2 = Cs + 3 * Cv;
    const int Ns = nb2 * (Cs + Cv), Nc = nb2 * Cv, D2f = D.D2f;
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    T* dMi = dM + (size_t)r * B2 * M2;
    auto at = [&](int p, int q) -> T& { return dMi[(size_t)p * M2 + q]; };
    const T* mbi = mb + (size_t)r * D2f;
    const T IS2 = (T)0.7071067811865475244;
    const T IS6 = (T)0.40824829046386301637;
    for (int n = 0; n < nb2; ++n) {
        for (int c = 0; c < Cs; ++c) {
            const int idx = n * Cs + c;
            at(4 * n + 0, c) = mbi[idx];
            for (int a = 0; a < 3; ++a) at(4 * n + 1 + a, c) = V1b[((size_t)r * 3 + a) * Ns + idx];
        }
        for (int k = 0; k < Cv; ++k) {
            const int idx_s = nb2 * Cs + n * Cv + k;
            const int idx_c = n * Cv + k;
            for (int a = 0; a < 3; ++a) at(4 * n + 0, Cs + a * Cv + k) = V1b[((size_t)r * 3 + a) * Ns + idx_s];
            const T gtr = mbi[idx_s];
            const T cx = Vcb[((size_t)r * 3 + 0) * Nc + idx_c];
            const T cy = Vcb[((size_t)r * 3 + 1) * Nc + idx_c];
            const T cz = Vcb[((size_t)r * 3 + 2) * Nc + idx_c];
            const T q0 = Vqb[((size_t)r * 5 + 0) * Nc + idx_c] * IS2;
            const T q1 = Vqb[((size_t)r * 5 + 1) * Nc + idx_c] * IS2;
            const T q2 = Vqb[((size_t)r * 5 + 2) * Nc + idx_c] * IS2;
            const T q3 = Vqb[((size_t)r * 5 + 3) * Nc + idx_c] * IS2;
            const T q4 = Vqb[((size_t)r * 5 + 4) * Nc + idx_c] * IS6;
            at(4 * n + 1 + 0, Cs + 0 * Cv + k) = gtr + q3 - q4;
            at(4 * n + 1 + 1, Cs + 1 * Cv + k) = gtr - q3 - q4;
            at(4 * n + 1 + 2, Cs + 2 * Cv + k) = gtr + (T)2 * q4;
            at(4 * n + 1 + 0, Cs + 1 * Cv + k) = q0 + cz;
            at(4 * n + 1 + 1, Cs + 0 * Cv + k) = q0 - cz;
            at(4 * n + 1 + 0, Cs + 2 * Cv + k) = q1 - cy;
            at(4 * n + 1 + 2, Cs + 0 * Cv + k) = q1 + cy;
            at(4 * n + 1 + 1, Cs + 2 * Cv + k) = q2 + cx;
            at(4 * n + 1 + 2, Cs + 1 * Cv + k) = q2 - cx;
        }
    }
}

// 5 O(3) quadratic invariants for B2-VT: P1.Q1, vr.P1, vr.Q1, Pc.Qc, Pq:Qq -> mvec[Ns .. Ns + 5*Cv - 1]
template <typename T>
__global__ void k_b2vt_inv_fwd(int N, Dims D, const T* __restrict__ vr, const T* __restrict__ pq1,
                               const T* __restrict__ pqc, const T* __restrict__ pqq, T* __restrict__ mvec, int tangent) {
    const int Cv = D.Cv, Ns = D.nb2 * (D.Cm + Cv), D2f = D.D2f;
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long)N * Cv) return;
    const int i = (int)(t / Cv), k = (int)(t % Cv);
    T f0 = (T)0, f1 = (T)0, f2 = (T)0, f3 = (T)0, f4 = (T)0;
    if (!tangent) {
        for (int m = 0; m < 3; ++m) {
            const T r = vr[((size_t)i * 3 + m) * Cv + k];
            const T p1 = pq1[((size_t)i * 3 + m) * (2 * Cv) + k], q1 = pq1[((size_t)i * 3 + m) * (2 * Cv) + Cv + k];
            const T pc = pqc[((size_t)i * 3 + m) * (2 * Cv) + k], qc = pqc[((size_t)i * 3 + m) * (2 * Cv) + Cv + k];
            f0 += p1 * q1; f1 += r * p1; f2 += r * q1; f3 += pc * qc;
        }
        for (int m = 0; m < 5; ++m) {
            const T pq = pqq[((size_t)i * 5 + m) * (2 * Cv) + k], qq = pqq[((size_t)i * 5 + m) * (2 * Cv) + Cv + k];
            f4 += pq * qq;
        }
    } else {
        for (int m = 0; m < 3; ++m) {
            const T r = vr[((size_t)i * 3 + m) * Cv + k], dr = vr[(((size_t)N + i) * 3 + m) * Cv + k];
            const T p1 = pq1[((size_t)i * 3 + m) * (2 * Cv) + k], q1 = pq1[((size_t)i * 3 + m) * (2 * Cv) + Cv + k];
            const T dp1 = pq1[(((size_t)N + i) * 3 + m) * (2 * Cv) + k], dq1 = pq1[(((size_t)N + i) * 3 + m) * (2 * Cv) + Cv + k];
            const T pc = pqc[((size_t)i * 3 + m) * (2 * Cv) + k], qc = pqc[((size_t)i * 3 + m) * (2 * Cv) + Cv + k];
            const T dpc = pqc[(((size_t)N + i) * 3 + m) * (2 * Cv) + k], dqc = pqc[(((size_t)N + i) * 3 + m) * (2 * Cv) + Cv + k];
            f0 += dp1 * q1 + p1 * dq1;
            f1 += dr * p1 + r * dp1;
            f2 += dr * q1 + r * dq1;
            f3 += dpc * qc + pc * dqc;
        }
        for (int m = 0; m < 5; ++m) {
            const T pq = pqq[((size_t)i * 5 + m) * (2 * Cv) + k], qq = pqq[((size_t)i * 5 + m) * (2 * Cv) + Cv + k];
            const T dpq = pqq[(((size_t)N + i) * 5 + m) * (2 * Cv) + k], dqq = pqq[(((size_t)N + i) * 5 + m) * (2 * Cv) + Cv + k];
            f4 += dpq * qq + pq * dqq;
        }
    }
    const size_t io = (size_t)(tangent ? N : 0) + (size_t)i;
    T* out = mvec + io * D2f + Ns + k;
    out[0 * Cv] = f0; out[1 * Cv] = f1; out[2 * Cv] = f2; out[3 * Cv] = f3; out[4 * Cv] = f4;
}

template <typename T>
__global__ void k_b2vt_inv_bwd(int N, Dims D, const T* __restrict__ vr, const T* __restrict__ pq1,
                               const T* __restrict__ pqc, const T* __restrict__ pqq, const T* __restrict__ mb,
                               T* __restrict__ vrb, T* __restrict__ pq1b, T* __restrict__ pqcb, T* __restrict__ pqqb, int dual) {
    const int Cv = D.Cv, Ns = D.nb2 * (D.Cm + Cv), D2f = D.D2f;
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long)N * Cv) return;
    const int i = (int)(t / Cv), k = (int)(t % Cv);
    const T* g = mb + (size_t)i * D2f + Ns + k;
    const T g0 = g[0 * Cv], g1 = g[1 * Cv], g2 = g[2 * Cv], g3 = g[3 * Cv], g4 = g[4 * Cv];
    const T* dg = dual ? (mb + ((size_t)N + i) * D2f + Ns + k) : nullptr;
    const T dg0 = dual ? dg[0 * Cv] : (T)0, dg1 = dual ? dg[1 * Cv] : (T)0, dg2 = dual ? dg[2 * Cv] : (T)0,
            dg3 = dual ? dg[3 * Cv] : (T)0, dg4 = dual ? dg[4 * Cv] : (T)0;
    for (int m = 0; m < 3; ++m) {
        const size_t or_ = ((size_t)i * 3 + m) * Cv + k;
        const size_t op = ((size_t)i * 3 + m) * (2 * Cv) + k;
        const T r = vr[or_], p1 = pq1[op], q1 = pq1[op + Cv], pc = pqc[op], qc = pqc[op + Cv];
        T rb = g1 * p1 + g2 * q1;
        T p1b = g0 * q1 + g1 * r, q1b = g0 * p1 + g2 * r;
        T pcb = g3 * qc, qcb = g3 * pc;
        if (dual) {
            const size_t ord = (((size_t)N + i) * 3 + m) * Cv + k;
            const size_t opd = (((size_t)N + i) * 3 + m) * (2 * Cv) + k;
            const T dr = vr[ord], dp1 = pq1[opd], dq1 = pq1[opd + Cv], dpc = pqc[opd], dqc = pqc[opd + Cv];
            rb += dg1 * dp1 + dg2 * dq1;
            p1b += dg0 * dq1 + dg1 * dr; q1b += dg0 * dp1 + dg2 * dr;
            pcb += dg3 * dqc; qcb += dg3 * dpc;
            vrb[ord] = dg1 * p1 + dg2 * q1;
            pq1b[opd] = dg0 * q1 + dg1 * r; pq1b[opd + Cv] = dg0 * p1 + dg2 * r;
            pqcb[opd] = dg3 * qc; pqcb[opd + Cv] = dg3 * pc;
        }
        vrb[or_] = rb;
        pq1b[op] = p1b; pq1b[op + Cv] = q1b;
        pqcb[op] = pcb; pqcb[op + Cv] = qcb;
    }
    for (int m = 0; m < 5; ++m) {
        const size_t op = ((size_t)i * 5 + m) * (2 * Cv) + k;
        const T pq = pqq[op], qq = pqq[op + Cv];
        T pqb = g4 * qq, qqb = g4 * pq;
        if (dual) {
            const size_t opd = (((size_t)N + i) * 5 + m) * (2 * Cv) + k;
            const T dpq = pqq[opd], dqq = pqq[opd + Cv];
            pqb += dg4 * dqq; qqb += dg4 * dpq;
            pqqb[opd] = dg4 * qq; pqqb[opd + Cv] = dg4 * pq;
        }
        pqqb[op] = pqb; pqqb[op + Cv] = qqb;
    }
}

// B2-VT edge force contribution (one thread per edge, adds to g_e)
template <typename T>
__global__ void k_edge_force_vt(int E, Dims D, T rc, T warp, const int* __restrict__ rcv, const int* __restrict__ snd,
                                const T* __restrict__ vec, const T* __restrict__ dM, const T* __restrict__ msend, T* __restrict__ g) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E) return;
    const int nb2 = D.nb2, B2 = 4 * nb2, M2 = D.Cm + 3 * D.Cv;
    const T* ve = vec + 3 * e;
    const T r = tsqrt(ve[0] * ve[0] + ve[1] * ve[1] + ve[2] * ve[2]);
    const T ir = (T)1 / r;
    const T u[3] = {ve[0] * ir, ve[1] * ir, ve[2] * ir};
    T phi[kMaxNB], dphi[kMaxNB];
    radial<T>(r, rc, warp, nb2, phi, dphi);
    const int i = rcv[e], j = snd[e];
    const T* dMi = dM + (size_t)i * B2 * M2;
    const T* mj = msend + (size_t)j * M2;
    T s_rad = (T)0, gu[3] = {};
    for (int n = 0; n < nb2; ++n) {
        T s0 = (T)0, sv[3] = {};
        for (int q = 0; q < M2; ++q) {
            const T mq = mj[q];
            s0 += dMi[(size_t)(4 * n + 0) * M2 + q] * mq;
            sv[0] += dMi[(size_t)(4 * n + 1) * M2 + q] * mq;
            sv[1] += dMi[(size_t)(4 * n + 2) * M2 + q] * mq;
            sv[2] += dMi[(size_t)(4 * n + 3) * M2 + q] * mq;
        }
        const T su = sv[0] * u[0] + sv[1] * u[1] + sv[2] * u[2];
        s_rad += dphi[n] * (s0 + su);
        gu[0] += phi[n] * sv[0]; gu[1] += phi[n] * sv[1]; gu[2] += phi[n] * sv[2];
    }
    const T gu_u = gu[0] * u[0] + gu[1] * u[1] + gu[2] * u[2];
    for (int m = 0; m < 3; ++m) g[3 * e + m] += s_rad * u[m] + ir * (gu[m] - gu_u * u[m]);
}

// B2-VT sender gather: msendb[j, q] = sum_{i in N(j)} sum_p b_{i<-j}[p] * dM_i[p, q] (primal + dual)
template <typename T>
__global__ void k_b2vt_send_gather(int N, Dims D, T rc, T warp, const int* __restrict__ row, const int* __restrict__ snd,
                                   const T* __restrict__ vec, const T* __restrict__ dM, int dual, const T* __restrict__ v,
                                   const T* __restrict__ eps, const int* __restrict__ afr, T* __restrict__ msendb) {
    const int nb2 = D.nb2, B2 = 4 * nb2, M2 = D.Cm + 3 * D.Cv;
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long)N * M2) return;
    const int j = (int)(t / M2), q = (int)(t % M2);
    T mb = (T)0, dmb = (T)0;
    const T* ep = dual ? (eps + 9 * afr[j]) : nullptr;
    for (int e = row[j]; e < row[j + 1]; ++e) {
        const T* ve = vec + 3 * e;
        const T r = tsqrt(ve[0] * ve[0] + ve[1] * ve[1] + ve[2] * ve[2]);
        const T ir = (T)1 / r;
        const T u[3] = {-ve[0] * ir, -ve[1] * ir, -ve[2] * ir};
        T phi[kMaxNB], dphi[kMaxNB];
        radial<T>(r, rc, warp, nb2, phi, dphi);
        const int i = snd[e];
        T dr = (T)0, du[3] = {};
        if (dual) {
            T w[3];
            for (int c = 0; c < 3; ++c)
                w[c] = v[3 * i + c] - v[3 * j + c] + ep[3 * c] * ve[0] + ep[3 * c + 1] * ve[1] + ep[3 * c + 2] * ve[2];
            dr = -(u[0] * w[0] + u[1] * w[1] + u[2] * w[2]);
            for (int m = 0; m < 3; ++m) du[m] = -(w[m] + dr * u[m]) * ir;
        }
        const T* dMi = dM + (size_t)i * B2 * M2 + q;
        const T* dMid = dual ? (dM + ((size_t)N + i) * B2 * M2 + q) : nullptr;
        for (int n = 0; n < nb2; ++n) {
            const T ph = phi[n];
            const T c0 = dMi[(size_t)(4 * n + 0) * M2];
            const T c1 = dMi[(size_t)(4 * n + 1) * M2], c2 = dMi[(size_t)(4 * n + 2) * M2], c3 = dMi[(size_t)(4 * n + 3) * M2];
            mb += ph * (c0 + c1 * u[0] + c2 * u[1] + c3 * u[2]);
            if (dual) {
                const T dph_dr = dphi[n] * dr;
                const T d0 = dMid[(size_t)(4 * n + 0) * M2];
                const T d1 = dMid[(size_t)(4 * n + 1) * M2], d2 = dMid[(size_t)(4 * n + 2) * M2], d3 = dMid[(size_t)(4 * n + 3) * M2];
                const T du_dot = d1 * u[0] + d2 * u[1] + d3 * u[2];
                const T ddu_dot = d1 * du[0] + d2 * du[1] + d3 * du[2];
                mb += dph_dr * (d0 + du_dot) + ph * ddu_dot;
                dmb += ph * (d0 + du_dot);
            }
        }
    }
    msendb[(size_t)j * M2 + q] = mb;
    if (dual) msendb[((size_t)N + j) * M2 + q] = dmb;
}

// ============================================================================== B2-P: Single-Pass Bilinear Multipole 2-Hop
// Symmetric pair energy E2_e(r_e, q_i, q_j, p_i, p_j) with zero Head-2 MLP and zero k2b pass.
template <typename T>
__global__ void k_b2p_fwd(int N, Dims D, T rc, T warp, T scale, const int* __restrict__ row, const int* __restrict__ snd,
                          const T* __restrict__ vec, const T* __restrict__ xm, const T* __restrict__ vs,
                          const T* __restrict__ Wss, const T* __restrict__ Wsd, const T* __restrict__ Wdd1, const T* __restrict__ Wdd2,
                          int tangent, const T* __restrict__ v, const T* __restrict__ eps, const int* __restrict__ afr,
                          T* __restrict__ Eml) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const int Cm = D.Cm, Cv = D.Cv, nb2 = D.nb2;
    const T* ep = tangent ? (eps + 9 * afr[i]) : nullptr;
    T e_acc = (T)0;
    for (int e = row[i]; e < row[i + 1]; ++e) {
        const int j = snd[e];
        const T* ve = vec + 3 * e;
        const T r = tsqrt(ve[0] * ve[0] + ve[1] * ve[1] + ve[2] * ve[2]);
        const T ir = (T)1 / r;
        const T u[3] = {ve[0] * ir, ve[1] * ir, ve[2] * ir};
        T phi[kMaxNB], dphi[kMaxNB];
        radial<T>(r, rc, warp, nb2, phi, dphi);
        T dr = (T)0, du[3] = {};
        if (tangent) {
            T w[3];
            for (int m = 0; m < 3; ++m)
                w[m] = v[3 * j + m] - v[3 * i + m] + ep[3 * m] * ve[0] + ep[3 * m + 1] * ve[1] + ep[3 * m + 2] * ve[2];
            dr = u[0] * w[0] + u[1] * w[1] + u[2] * w[2];
            for (int m = 0; m < 3; ++m) du[m] = (w[m] - dr * u[m]) * ir;
        }
        for (int c = 0; c < Cm; ++c) {
            T fss = (T)0, dfss = (T)0;
            for (int n = 0; n < nb2; ++n) {
                const T w = Wss[n * Cm + c];
                fss += w * phi[n];
                if (tangent) dfss += w * dphi[n] * dr;
            }
            const T qi = xm[(size_t)i * Cm + c], qj = xm[(size_t)j * Cm + c];
            if (!tangent) {
                e_acc += fss * qi * qj;
            } else {
                const T dqi = xm[((size_t)N + i) * Cm + c], dqj = xm[((size_t)N + j) * Cm + c];
                e_acc += dfss * qi * qj + fss * (dqi * qj + qi * dqj);
            }
        }
        for (int k = 0; k < Cv; ++k) {
            T fsd = (T)0, dfsd = (T)0, fdd1 = (T)0, dfdd1 = (T)0, fdd2 = (T)0, dfdd2 = (T)0;
            for (int n = 0; n < nb2; ++n) {
                const int nk = n * Cv + k;
                const T ph = phi[n];
                fsd += Wsd[nk] * ph;
                fdd1 += Wdd1[nk] * ph;
                fdd2 += Wdd2[nk] * ph;
                if (tangent) {
                    const T dph = dphi[n] * dr;
                    dfsd += Wsd[nk] * dph;
                    dfdd1 += Wdd1[nk] * dph;
                    dfdd2 += Wdd2[nk] * dph;
                }
            }
            const T qi = xm[(size_t)i * Cm + k], qj = xm[(size_t)j * Cm + k];
            T pi[3], pj[3];
            for (int m = 0; m < 3; ++m) {
                pi[m] = vs[((size_t)i * 3 + m) * Cv + k];
                pj[m] = vs[((size_t)j * 3 + m) * Cv + k];
            }
            const T a = pi[0] * u[0] + pi[1] * u[1] + pi[2] * u[2];
            const T b = pj[0] * u[0] + pj[1] * u[1] + pj[2] * u[2];
            const T d = pi[0] * pj[0] + pi[1] * pj[1] + pi[2] * pj[2];
            if (!tangent) {
                e_acc += fsd * (qi * b - qj * a) + fdd1 * d + fdd2 * a * b;
            } else {
                const T dqi = xm[((size_t)N + i) * Cm + k], dqj = xm[((size_t)N + j) * Cm + k];
                T dpi[3], dpj[3];
                for (int m = 0; m < 3; ++m) {
                    dpi[m] = vs[(((size_t)N + i) * 3 + m) * Cv + k];
                    dpj[m] = vs[(((size_t)N + j) * 3 + m) * Cv + k];
                }
                const T da = dpi[0] * u[0] + dpi[1] * u[1] + dpi[2] * u[2] + pi[0] * du[0] + pi[1] * du[1] + pi[2] * du[2];
                const T db = dpj[0] * u[0] + dpj[1] * u[1] + dpj[2] * u[2] + pj[0] * du[0] + pj[1] * du[1] + pj[2] * du[2];
                const T dd = dpi[0] * pj[0] + dpi[1] * pj[1] + dpi[2] * pj[2] + pi[0] * dpj[0] + pi[1] * dpj[1] + pi[2] * dpj[2];
                e_acc += dfsd * (qi * b - qj * a) + fsd * (dqi * b + qi * db - dqj * a - qj * da)
                       + dfdd1 * d + fdd1 * dd + dfdd2 * a * b + fdd2 * (da * b + a * db);
            }
        }
    }
    Eml[(size_t)(tangent ? N : 0) + i] += (T)0.5 * scale * e_acc;
}

template <typename T>
__global__ void k_edge_force_b2p(int E, Dims D, T rc, T warp, T scale, const int* __restrict__ rcv, const int* __restrict__ snd,
                                 const T* __restrict__ vec, const T* __restrict__ bsw, const T* __restrict__ xm, const T* __restrict__ vs,
                                 const T* __restrict__ Wss, const T* __restrict__ Wsd, const T* __restrict__ Wdd1, const T* __restrict__ Wdd2,
                                 T* __restrict__ g) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E) return;
    const int Cm = D.Cm, Cv = D.Cv, nb2 = D.nb2;
    const int i = rcv[e], j = snd[e];
    const T* ve = vec + 3 * e;
    const T r = tsqrt(ve[0] * ve[0] + ve[1] * ve[1] + ve[2] * ve[2]);
    const T ir = (T)1 / r;
    const T u[3] = {ve[0] * ir, ve[1] * ir, ve[2] * ir};
    T phi[kMaxNB], dphi[kMaxNB];
    radial<T>(r, rc, warp, nb2, phi, dphi);
    T s_rad = (T)0, gu[3] = {};
    for (int c = 0; c < Cm; ++c) {
        T dfss = (T)0;
        for (int n = 0; n < nb2; ++n) dfss += Wss[n * Cm + c] * dphi[n];
        s_rad += dfss * xm[(size_t)i * Cm + c] * xm[(size_t)j * Cm + c];
    }
    for (int k = 0; k < Cv; ++k) {
        T fsd = (T)0, dfsd = (T)0, dfdd1 = (T)0, fdd2 = (T)0, dfdd2 = (T)0;
        for (int n = 0; n < nb2; ++n) {
            const int nk = n * Cv + k;
            fsd += Wsd[nk] * phi[n];
            dfsd += Wsd[nk] * dphi[n];
            dfdd1 += Wdd1[nk] * dphi[n];
            fdd2 += Wdd2[nk] * phi[n];
            dfdd2 += Wdd2[nk] * dphi[n];
        }
        const T qi = xm[(size_t)i * Cm + k], qj = xm[(size_t)j * Cm + k];
        T pi[3], pj[3];
        for (int m = 0; m < 3; ++m) {
            pi[m] = vs[((size_t)i * 3 + m) * Cv + k];
            pj[m] = vs[((size_t)j * 3 + m) * Cv + k];
        }
        const T a = pi[0] * u[0] + pi[1] * u[1] + pi[2] * u[2];
        const T b = pj[0] * u[0] + pj[1] * u[1] + pj[2] * u[2];
        const T d = pi[0] * pj[0] + pi[1] * pj[1] + pi[2] * pj[2];
        s_rad += dfsd * (qi * b - qj * a) + dfdd1 * d + dfdd2 * a * b;
        for (int m = 0; m < 3; ++m)
            gu[m] += fsd * (qi * pj[m] - qj * pi[m]) + fdd2 * (b * pi[m] + a * pj[m]);
    }
    const T gu_u = gu[0] * u[0] + gu[1] * u[1] + gu[2] * u[2];
    const T wt = (T)0.5 * scale * bsw[i];
    for (int m = 0; m < 3; ++m) g[3 * e + m] += wt * (s_rad * u[m] + ir * (gu[m] - gu_u * u[m]));
}

template <typename T>
__global__ void k_b2p_bwd(int N, Dims D, T rc, T warp, T scale, const int* __restrict__ row, const int* __restrict__ snd,
                          const T* __restrict__ vec, const T* __restrict__ xm, const T* __restrict__ vs,
                          const T* __restrict__ Wss, const T* __restrict__ Wsd, const T* __restrict__ Wdd1, const T* __restrict__ Wdd2,
                          const T* __restrict__ al, const T* __restrict__ be, int dual, const T* __restrict__ v,
                          const T* __restrict__ eps, const int* __restrict__ afr,
                          T* __restrict__ xmb, T* __restrict__ vsb,
                          T* __restrict__ gWss, T* __restrict__ gWsd, T* __restrict__ gWdd1, T* __restrict__ gWdd2) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const int Cm = D.Cm, Cv = D.Cv, nb2 = D.nb2;
    const T* ep = dual ? (eps + 9 * afr[i]) : nullptr;
    T qb[32] = {}, dqb[32] = {};
    T pb[3][16] = {}, dpb[3][16] = {};
    const T ali = al[i], bei = dual ? be[i] : (T)0;
    const T wi_e = (T)0.5 * scale * ali, dwi_e = (T)0.5 * scale * bei;
    for (int e = row[i]; e < row[i + 1]; ++e) {
        const int j = snd[e];
        const T* ve = vec + 3 * e;
        const T r = tsqrt(ve[0] * ve[0] + ve[1] * ve[1] + ve[2] * ve[2]);
        const T ir = (T)1 / r;
        const T u[3] = {ve[0] * ir, ve[1] * ir, ve[2] * ir};
        T phi[kMaxNB], dphi[kMaxNB];
        radial<T>(r, rc, warp, nb2, phi, dphi);
        T dr = (T)0, du[3] = {};
        if (dual) {
            T w[3];
            for (int m = 0; m < 3; ++m)
                w[m] = v[3 * j + m] - v[3 * i + m] + ep[3 * m] * ve[0] + ep[3 * m + 1] * ve[1] + ep[3 * m + 2] * ve[2];
            dr = u[0] * w[0] + u[1] * w[1] + u[2] * w[2];
            for (int m = 0; m < 3; ++m) du[m] = (w[m] - dr * u[m]) * ir;
        }
        const T we = (T)0.5 * scale * (ali + al[j]);
        const T dwe = dual ? (T)0.5 * scale * (bei + be[j]) : (T)0;
        for (int c = 0; c < Cm; ++c) {
            T fss = (T)0, dfss = (T)0;
            for (int n = 0; n < nb2; ++n) {
                const T w = Wss[n * Cm + c];
                fss += w * phi[n];
                if (dual) dfss += w * dphi[n] * dr;
            }
            const T qi = xm[(size_t)i * Cm + c], qj = xm[(size_t)j * Cm + c];
            const T dE_dqi = fss * qj;
            qb[c] += we * dE_dqi;
            if (dual) {
                const T dqi = xm[((size_t)N + i) * Cm + c], dqj = xm[((size_t)N + j) * Cm + c];
                qb[c] += dwe * (dfss * qj + fss * dqj);
                dqb[c] += dwe * dE_dqi;
                const T qiqj = qi * qj, dqiqj = dqi * qj + qi * dqj;
                for (int n = 0; n < nb2; ++n) {
                    const T gw = wi_e * phi[n] * qiqj + dwi_e * (dphi[n] * dr * qiqj + phi[n] * dqiqj);
                    atomicAdd(gWss + n * Cm + c, gw);
                }
            }
        }
        for (int k = 0; k < Cv; ++k) {
            T fsd = (T)0, dfsd = (T)0, fdd1 = (T)0, dfdd1 = (T)0, fdd2 = (T)0, dfdd2 = (T)0;
            for (int n = 0; n < nb2; ++n) {
                const int nk = n * Cv + k;
                const T ph = phi[n];
                fsd += Wsd[nk] * ph;
                fdd1 += Wdd1[nk] * ph;
                fdd2 += Wdd2[nk] * ph;
                if (dual) {
                    const T dph = dphi[n] * dr;
                    dfsd += Wsd[nk] * dph;
                    dfdd1 += Wdd1[nk] * dph;
                    dfdd2 += Wdd2[nk] * dph;
                }
            }
            const T qi = xm[(size_t)i * Cm + k], qj = xm[(size_t)j * Cm + k];
            T pi[3], pj[3];
            for (int m = 0; m < 3; ++m) {
                pi[m] = vs[((size_t)i * 3 + m) * Cv + k];
                pj[m] = vs[((size_t)j * 3 + m) * Cv + k];
            }
            const T a = pi[0] * u[0] + pi[1] * u[1] + pi[2] * u[2];
            const T b = pj[0] * u[0] + pj[1] * u[1] + pj[2] * u[2];
            const T d = pi[0] * pj[0] + pi[1] * pj[1] + pi[2] * pj[2];
            const T dq_sd = fsd * b;
            qb[k] += we * dq_sd;
            const T c_u = -fsd * qj + fdd2 * b;
            for (int m = 0; m < 3; ++m) {
                const T dp_m = c_u * u[m] + fdd1 * pj[m];
                pb[m][k] += we * dp_m;
            }
            if (dual) {
                const T dqi = xm[((size_t)N + i) * Cm + k], dqj = xm[((size_t)N + j) * Cm + k];
                T dpi[3], dpj[3];
                for (int m = 0; m < 3; ++m) {
                    dpi[m] = vs[(((size_t)N + i) * 3 + m) * Cv + k];
                    dpj[m] = vs[(((size_t)N + j) * 3 + m) * Cv + k];
                }
                const T da = dpi[0] * u[0] + dpi[1] * u[1] + dpi[2] * u[2] + pi[0] * du[0] + pi[1] * du[1] + pi[2] * du[2];
                const T db = dpj[0] * u[0] + dpj[1] * u[1] + dpj[2] * u[2] + pj[0] * du[0] + pj[1] * du[1] + pj[2] * du[2];
                const T dd = dpi[0] * pj[0] + dpi[1] * pj[1] + dpi[2] * pj[2] + pi[0] * dpj[0] + pi[1] * dpj[1] + pi[2] * dpj[2];
                qb[k] += dwe * (dfsd * b + fsd * db);
                dqb[k] += dwe * dq_sd;
                const T dc_u = -(dfsd * qj + fsd * dqj) + (dfdd2 * b + fdd2 * db);
                for (int m = 0; m < 3; ++m) {
                    const T dp_m = c_u * u[m] + fdd1 * pj[m];
                    const T ddp_m = dc_u * u[m] + c_u * du[m] + dfdd1 * pj[m] + fdd1 * dpj[m];
                    pb[m][k] += dwe * ddp_m;
                    dpb[m][k] += dwe * dp_m;
                }
                const T t_sd = qi * b - qj * a, dt_sd = dqi * b + qi * db - dqj * a - qj * da;
                const T t_dd2 = a * b, dt_dd2 = da * b + a * db;
                for (int n = 0; n < nb2; ++n) {
                    const int nk = n * Cv + k;
                    const T ph = phi[n], dph = dphi[n] * dr;
                    atomicAdd(gWsd + nk, wi_e * ph * t_sd + dwi_e * (dph * t_sd + ph * dt_sd));
                    atomicAdd(gWdd1 + nk, wi_e * ph * d + dwi_e * (dph * d + ph * dd));
                    atomicAdd(gWdd2 + nk, wi_e * ph * t_dd2 + dwi_e * (dph * t_dd2 + ph * dt_dd2));
                }
            }
        }
    }
    for (int c = 0; c < Cm; ++c) {
        xmb[(size_t)i * Cm + c] = qb[c];
        if (dual) xmb[((size_t)N + i) * Cm + c] = dqb[c];
    }
    for (int m = 0; m < 3; ++m)
        for (int k = 0; k < Cv; ++k) {
            vsb[((size_t)i * 3 + m) * Cv + k] = pb[m][k];
            if (dual) vsb[(((size_t)N + i) * 3 + m) * Cv + k] = dpb[m][k];
        }
}

}  // namespace loupt
