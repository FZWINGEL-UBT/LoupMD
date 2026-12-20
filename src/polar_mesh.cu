// After ERStream (Yu, Chen, Zhong, arXiv:2611.37665v1), Methods Eq. 5-6 and Fig. 1b: SPME with cuFFT in FP64 for
// learned charges; here MACE-POLAR-1's k-space (ERSTREAM_IDEAS.md item 1, polar_mesh.hpp). The maths, with
// T(k) = sum_a [d0 q_a + d1 p_a . grad_a] e^{-i k . r_a} (the density basis's l = 1 part is -i k_m times the l = 0
// radial Gaussian, so a dipole spreads with the position derivative of the B-spline weights):
//   rho(k) = alpha e_d(k) T(k),  V = (FC / k^2) rho,  alpha = (2 pi)^3 / vol, e_x(k) = exp(-k^2 sigma_x^2 / 2)
//   phi_s(r) = (1 / (2 pi)^3) sum_{0 < |k| <= kcut} V e_s e^{i k r}: f_(s,0) = c0_s phi_s, f_(s,m) = c1_s d_m phi_s
//   E = (1 / 2 vol) sum_{0 < |k| <= kcut} FC e_d^2 |T|^2 / k^2
// over the full k-set (the direct sum's half space with its weights, doubled). On the mesh T ~ b F, F the D2Z
// transform of the spread values and |b|^2 the Euler-spline moduli B, so every chain spread -> multiply -> gather
// carries B once. Weights in float from the fixed-point fractions, mesh sums and FFTs in FP64 (the D3 mesh's split,
// owner's choice 3a), or with LOUP_POLAR_MESH_FP32=1 a float grid, float spreads and R2C / C2R transforms (owner,
// 11 December 2026: FP32 if it passes the 3x gate); the k-space factors, the energy and virial sums and the gathers'
// stencil sums stay double either way. The virial: the radial factors per mesh point plus the strain of the Cartesian derivatives in
// the dipole and l = 1 stencils, gathered per atom (positions strain with the cell at fixed fractions).
#include "polar_mesh.hpp"

#include <cmath>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "model.hpp"
#include "pme_common.cuh"

namespace loup {

namespace {

using pme::MeshDims;

#define PCF(x) do { cufftResult r_ = (x); if (r_ != CUFFT_SUCCESS) \
    throw std::runtime_error(std::string("POLAR mesh: cuFFT error ") + std::to_string((int)r_) + " at " + __FILE__ + \
                             ":" + std::to_string(__LINE__)); } while (0)

struct PmeP {
    MeshDims d;
    double J[9];   // J[c][a] = K_a inv[c][a] = du_a / dr_c
    double kb[9];  // k_c = sum_a n_a kb[c][a], kb[c][a] = 2 pi inv[c][a]
    double vol, kcut2, FC, sd2, sf2[2];
};

__device__ __forceinline__ double warp_sum_d(double x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += loup_shfl_xor32(x, o);
    return x;
}

template <int P, bool H>
__device__ __forceinline__ void stencil(const unsigned* __restrict__ frac, int i, const MeshDims& d, int (&base)[3],
                                        float (&m)[3][P], float (&dm)[3][P], float (&d2m)[3][P]) {
#pragma unroll
    for (int a = 0; a < 3; ++a) {
        const double u = (double)frac[3 * i + a] * 2.3283064365386963e-10 * d.k[a];
        int iu = (int)u;
        if (iu >= d.k[a]) iu = d.k[a] - 1;
        base[a] = iu;
        const float w = (float)(u - iu);
        if (H) pme::bspline2<P>(w, m[a], dm[a], d2m[a]);
        else pme::bspline<P>(w, m[a], dm[a]);
    }
}

// The Cartesian vector (x, y, z) of the 4-vector at src[off .. off + 3] (monopole, then e3nn's y, z, x)
__device__ __forceinline__ void cart_vec(const float* s, double a1, double (&v)[3]) {
    v[0] = a1 * s[3];
    v[1] = a1 * s[1];
    v[2] = a1 * s[2];
}

// grid += a0 s W + (a1 p) . grad_r W for each atom: s = src[i][off], p the Cartesian vector of src[i][off + 1 .. 3]
template <int P, class R>
__global__ LOUP_HIP_BOUNDS(128) void pm_spread_kernel(int N, PmeP p, const unsigned* __restrict__ frac, const float* __restrict__ src,
                                 int stride, int off, double a0, double a1, R* __restrict__ grid) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    int base[3];
    float m[3][P], dm[3][P], d2m[3][P];
    stencil<P, false>(frac, i, p.d, base, m, dm, d2m);
    const float* s = src + (size_t)i * stride + off;
    double v[3];
    cart_vec(s, a1, v);
    const float s0 = (float)(a0 * s[0]);
    float pa[3];
#pragma unroll
    for (int a = 0; a < 3; ++a) pa[a] = (float)(v[0] * p.J[a] + v[1] * p.J[3 + a] + v[2] * p.J[6 + a]);
    for (int x = 0; x < P; ++x) {
        const int gx = (base[0] + x) % p.d.k[0];
        for (int y = 0; y < P; ++y) {
            const int gy = (base[1] + y) % p.d.k[1];
            const float c0 = s0 * m[0][x] * m[1][y] + pa[0] * dm[0][x] * m[1][y] + pa[1] * m[0][x] * dm[1][y];
            const float c2 = pa[2] * m[0][x] * m[1][y];
            const size_t row = ((size_t)gx * p.d.k[1] + gy) * p.d.k[2];
            for (int z = 0; z < P; ++z)
                atomicAdd(&grid[row + (base[2] + z) % p.d.k[2]], (R)(c0 * m[2][z] + c2 * dm[2][z]));
        }
    }
}

// The forces and virial of a multipole (s, p) = (a0 src[0], a1 cart(src[1..3])) sitting in a field with u-space gradient
// g and Hessian h (h: uu 00 01 02 11 12 22) at atom i: dE/dr = s grad phi + Hess phi p; vir = sym(-p (x) grad phi)
__device__ __forceinline__ void multipole_force(const PmeP& p, int i, const double (&g)[3], const double (&h)[6],
                                                const float* __restrict__ s, double a0, double a1,
                                                double* __restrict__ forces, bool want_vir, double (&vir)[6]) {
    double gc[3];
#pragma unroll
    for (int c = 0; c < 3; ++c) gc[c] = p.J[3 * c] * g[0] + p.J[3 * c + 1] * g[1] + p.J[3 * c + 2] * g[2];
    const double s0 = a0 * s[0];
    double v[3];
    cart_vec(s, a1, v);
    // Hessian in u -> Cartesian: Hc[c][e] = sum_ab J[c][a] J[e][b] h[a][b]
    const double hu[3][3] = {{h[0], h[1], h[2]}, {h[1], h[3], h[4]}, {h[2], h[4], h[5]}};
    double hv[3] = {0, 0, 0};  // sum_b hu[a][b] (J^T v)_b
    double jv[3];
#pragma unroll
    for (int b = 0; b < 3; ++b) jv[b] = p.J[b] * v[0] + p.J[3 + b] * v[1] + p.J[6 + b] * v[2];
#pragma unroll
    for (int a = 0; a < 3; ++a) hv[a] = hu[a][0] * jv[0] + hu[a][1] * jv[1] + hu[a][2] * jv[2];
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        const double de = s0 * gc[c] + p.J[3 * c] * hv[0] + p.J[3 * c + 1] * hv[1] + p.J[3 * c + 2] * hv[2];
        atomicAdd(forces + 3 * i + c, -de);
    }
    if (want_vir) {
        vir[0] += -v[0] * gc[0];
        vir[1] += -0.5 * (v[1] * gc[0] + v[0] * gc[1]);
        vir[2] += -0.5 * (v[2] * gc[0] + v[0] * gc[2]);
        vir[3] += -v[1] * gc[1];
        vir[4] += -0.5 * (v[2] * gc[1] + v[1] * gc[2]);
        vir[5] += -v[2] * gc[2];
    }
}

// Reads the field phi at each atom with its gradient (and Hessian for MODE > 0).
// MODE 0 (features): out[i][out_off + 0] = a0 phi, out[i][out_off + 1 + m] = a1 d_dir(m) phi.
// MODE 1 (charge adjoint): as MODE 0 but added (dq), and the forces of the source multipole (s, p) at the atom.
// MODE 2 (feature adjoint): the forces only. Forces: dE/dr = s grad phi + Hess phi p; virial += sym(-p (x) grad phi).
// MODE 3 (features, kept for the reverse): as MODE 0, and the u-space gradient and Hessian into save[j * N + i]
// (j = 0..2 gradient, 3..8 Hessian), so the reverse needs neither this field again nor its inverse transform
// (after "LoupMD foundation kernels", 11 Dec 2026, section 7: the receiver needs only local derivatives).
template <int P, int MODE, class R>
__global__ LOUP_HIP_BOUNDS(128) void pm_gather_kernel(int N, PmeP p, const unsigned* __restrict__ frac, const R* __restrict__ phi,
                                 const float* __restrict__ src, int stride, int off, double a0, double a1,
                                 float* __restrict__ out, int out_stride, int out_off, double* __restrict__ forces,
                                 double* __restrict__ virial, double* __restrict__ save = nullptr) {
    constexpr bool H = MODE > 0;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    double vir[6] = {0, 0, 0, 0, 0, 0};
    if (i < N) {
        int base[3];
        float m[3][P], dm[3][P], d2m[3][P];
        stencil<P, H>(frac, i, p.d, base, m, dm, d2m);
        using A = typename std::conditional<std::is_same<R, float>::value, float, double>::type;
        A f0 = A(0), ga[3] = {A(0), A(0), A(0)}, ha[6] = {A(0), A(0), A(0), A(0), A(0), A(0)};  // h: uu 00 01 02 11 12 22
        for (int x = 0; x < P; ++x) {
            const int gx = (base[0] + x) % p.d.k[0];
            for (int y = 0; y < P; ++y) {
                const int gy = (base[1] + y) % p.d.k[1];
                const size_t row = ((size_t)gx * p.d.k[1] + gy) * p.d.k[2];
                A sz = A(0), sdz = A(0), sd2z = A(0);
                for (int z = 0; z < P; ++z) {
                    const A q = (A)phi[row + (base[2] + z) % p.d.k[2]];
                    sz += q * (A)m[2][z];
                    sdz += q * (A)dm[2][z];
                    if (H) sd2z += q * (A)d2m[2][z];
                }
                const A mxy = (A)m[0][x] * (A)m[1][y];
                f0 += mxy * sz;
                ga[0] += (A)dm[0][x] * (A)m[1][y] * sz;
                ga[1] += (A)m[0][x] * (A)dm[1][y] * sz;
                ga[2] += mxy * sdz;
                if (H) {
                    ha[0] += (A)d2m[0][x] * (A)m[1][y] * sz;
                    ha[1] += (A)dm[0][x] * (A)dm[1][y] * sz;
                    ha[2] += (A)dm[0][x] * (A)m[1][y] * sdz;
                    ha[3] += (A)m[0][x] * (A)d2m[1][y] * sz;
                    ha[4] += (A)m[0][x] * (A)dm[1][y] * sdz;
                    ha[5] += mxy * sd2z;
                }
            }
        }
        const double g[3] = {(double)ga[0], (double)ga[1], (double)ga[2]};
        const double h[6] = {(double)ha[0], (double)ha[1], (double)ha[2], (double)ha[3], (double)ha[4], (double)ha[5]};
        if (MODE != 2) {
            double gc[3];
#pragma unroll
            for (int c = 0; c < 3; ++c) gc[c] = p.J[3 * c] * g[0] + p.J[3 * c + 1] * g[1] + p.J[3 * c + 2] * g[2];
            float* o = out + (size_t)i * out_stride + out_off;
            const double vals[4] = {a0 * f0, a1 * gc[1], a1 * gc[2], a1 * gc[0]};
            if (MODE == 1) {
#pragma unroll
                for (int j = 0; j < 4; ++j) o[j] += (float)vals[j];
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) o[j] = (float)vals[j];
            }
        }
        if (MODE == 3) {
#pragma unroll
            for (int j = 0; j < 3; ++j) save[(size_t)j * N + i] = g[j];
#pragma unroll
            for (int j = 0; j < 6; ++j) save[(size_t)(3 + j) * N + i] = h[j];
        }
        if (MODE == 1 || MODE == 2)
            multipole_force(p, i, g, h, src + (size_t)i * stride + off, a0, a1, forces, virial != nullptr, vir);
    }
    if ((MODE == 1 || MODE == 2) && virial) {
#pragma unroll
        for (int c = 0; c < 6; ++c) {
            const double x = warp_sum_d(vir[c]);
            if ((threadIdx.x & 31) == 0 && x != 0.0) atomicAdd(virial + c, x);
        }
    }
}

// The reverse's receiver term from the kept derivatives (MODE 3): for both widths s, the feature adjoint's multipole
// g16[i][off + 4 s ..] (bases c0_s, c1_s) in the field phi_s, as MODE 2 would gather it from phi_s again
__global__ LOUP_HIP_BOUNDS(128) void pm_recv_kernel(int N, PmeP p, const double* __restrict__ save, const float* __restrict__ g16, int off,
                               double a00, double a10, double a01, double a11, double* __restrict__ forces,
                               double* __restrict__ virial) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    double vir[6] = {0, 0, 0, 0, 0, 0};
    if (i < N) {
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const double* sv = save + (size_t)s * 9 * N;
            double g[3], h[6];
#pragma unroll
            for (int j = 0; j < 3; ++j) g[j] = sv[(size_t)j * N + i];
#pragma unroll
            for (int j = 0; j < 6; ++j) h[j] = sv[(size_t)(3 + j) * N + i];
            multipole_force(p, i, g, h, g16 + (size_t)i * 16 + off + 4 * s, s ? a01 : a00, s ? a11 : a10, forces,
                            virial != nullptr, vir);
        }
    }
    if (virial) {
#pragma unroll
        for (int c = 0; c < 6; ++c) {
            const double x = warp_sum_d(vir[c]);
            if ((threadIdx.x & 31) == 0 && x != 0.0) atomicAdd(virial + c, x);
        }
    }
}

// The half-spectrum entry t: k, |k|^2, the moduli product, the plane weight (1 or 2), and whether 0 < |k| <= kcut
__device__ __forceinline__ bool kpoint(long long t, const PmeP& p, const double* __restrict__ b0,
                                       const double* __restrict__ b1, const double* __restrict__ b2, double (&k)[3],
                                       double& k2, double& B, double& w) {
    const int h2 = p.d.k[2] / 2 + 1;
    const int m2 = (int)(t % h2), m1 = (int)((t / h2) % p.d.k[1]), m0 = (int)(t / ((long long)h2 * p.d.k[1]));
    const int n0 = m0 <= p.d.k[0] / 2 ? m0 : m0 - p.d.k[0];
    const int n1 = m1 <= p.d.k[1] / 2 ? m1 : m1 - p.d.k[1];
#pragma unroll
    for (int c = 0; c < 3; ++c) k[c] = p.kb[3 * c] * n0 + p.kb[3 * c + 1] * n1 + p.kb[3 * c + 2] * m2;
    k2 = k[0] * k[0] + k[1] * k[1] + k[2] * k[2];
    B = b0[m0] * b1[m1] * b2[m2];
    w = (m2 == 0 || (p.d.k[2] % 2 == 0 && m2 == p.d.k[2] / 2)) ? 1.0 : 2.0;
    return k2 > 0.0 && k2 <= p.kcut2;
}

// dX/deps_ab for X = e^{-k^2 s2 / 2} / k^2 / vol: X ((2 / k^2 + s2) k_a k_b - delta_ab)
__device__ __forceinline__ void radial_virial(double e, double s2, const double (&k)[3], double k2, double (&v)[6]) {
    const double f = e * (2.0 / k2 + s2);
    v[0] += f * k[0] * k[0] - e;
    v[1] += f * k[0] * k[1];
    v[2] += f * k[0] * k[2];
    v[3] += f * k[1] * k[1] - e;
    v[4] += f * k[1] * k[2];
    v[5] += f * k[2] * k[2] - e;
}

__device__ __forceinline__ void flush6(double (&v)[6], double* __restrict__ out) {
#pragma unroll
    for (int c = 0; c < 6; ++c) {
        const double x = warp_sum_d(v[c]);
        if ((threadIdx.x & 31) == 0 && x != 0.0) atomicAdd(out + c, x);
    }
}

// A complex of the spectrum's type (cufftDoubleComplex, or cufftComplex on the FP32 mesh) from double parts
template <class C>
__device__ __forceinline__ C cpx(double x, double y) {
    C r;
    r.x = static_cast<decltype(r.x)>(x);
    r.y = static_cast<decltype(r.y)>(y);
    return r;
}

// features: X_s = K_s F, K_s = FC B e_d e_s / (vol k^2); X0 -> G0, X1 -> F (in place)
template <class C>
__global__ LOUP_HIP_BOUNDS(128) void pm_kfwd_kernel(PmeP p, const double* b0, const double* b1, const double* b2, C* __restrict__ F,
                               C* __restrict__ X0) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long total = (long long)p.d.k[0] * p.d.k[1] * (p.d.k[2] / 2 + 1);
    if (t >= total) return;
    double k[3], k2, B, w;
    const bool in = kpoint(t, p, b0, b1, b2, k, k2, B, w);
    const double zx = F[t].x, zy = F[t].y;
    double K0 = 0.0, K1 = 0.0;
    if (in) {
        const double base = p.FC * B / (p.vol * k2);
        K0 = base * exp(-0.5 * k2 * (p.sd2 + p.sf2[0]));
        K1 = base * exp(-0.5 * k2 * (p.sd2 + p.sf2[1]));
    }
    X0[t] = cpx<C>(K0 * zx, K0 * zy);
    F[t] = cpx<C>(K1 * zx, K1 * zy);
}

// Fused 2-channel features: evaluates kpoint, B, K0, K1 once for both batched channels (ch = 0, 1).
// Bit-exact with launching pm_kfwd_kernel twice on (F, X0) and (F + half, X0 + half).
template <class C>
__global__ LOUP_HIP_BOUNDS(128) void pm_kfwd2_kernel(PmeP p, long long half, const double* b0, const double* b1,
                                                     const double* b2, C* __restrict__ F, C* __restrict__ X0) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= half) return;
    double k[3], k2, B, w;
    const bool in = kpoint(t, p, b0, b1, b2, k, k2, B, w);
    double K0 = 0.0, K1 = 0.0;
    if (in) {
        const double base = p.FC * B / (p.vol * k2);
        K0 = base * exp(-0.5 * k2 * (p.sd2 + p.sf2[0]));
        K1 = base * exp(-0.5 * k2 * (p.sd2 + p.sf2[1]));
    }
    const double z0x = F[t].x, z0y = F[t].y;
    const double z1x = F[t + half].x, z1y = F[t + half].y;
    X0[t] = cpx<C>(K0 * z0x, K0 * z0y);
    F[t] = cpx<C>(K1 * z0x, K1 * z0y);
    X0[t + half] = cpx<C>(K0 * z1x, K0 * z1y);
    F[t + half] = cpx<C>(K1 * z1x, K1 * z1y);
}

// energy: E += w C |F|^2 / 2, C = FC B e_d^2 / (vol k^2); F <- C F (in place: its inverse is dE/dQ)
template <class C>
__global__ LOUP_HIP_BOUNDS(128) void pm_kenergy_kernel(PmeP p, const double* b0, const double* b1, const double* b2, C* __restrict__ F,
                                  double* __restrict__ energy, double* __restrict__ virial) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long total = (long long)p.d.k[0] * p.d.k[1] * (p.d.k[2] / 2 + 1);
    double e = 0.0, v[6] = {0, 0, 0, 0, 0, 0};
    if (t < total) {
        double k[3], k2, B, w;
        const bool in = kpoint(t, p, b0, b1, b2, k, k2, B, w);
        const double zx = F[t].x, zy = F[t].y;
        double Ck = 0.0;
        if (in) {
            Ck = p.FC * B * exp(-k2 * p.sd2) / (p.vol * k2);
            e = 0.5 * w * Ck * (zx * zx + zy * zy);
            if (virial) radial_virial(e, 2.0 * p.sd2, k, k2, v);
        }
        F[t] = cpx<C>(Ck * zx, Ck * zy);
    }
    const double es = warp_sum_d(e);
    if ((threadIdx.x & 31) == 0 && es != 0.0) atomicAdd(energy, es);
    if (virial) flush6(v, virial);
}

// features reverse: G0 <- K0 G0 + K1 G1 (dE/dQ's spectrum); with the virial (F the charges' spectrum, read only then)
// virial += sum_s w K_s Re(F conj G_s) ((2 / k^2 + sd2 + sf2_s) k k - I). The forward fields K_s F are not rebuilt:
// their receiver term comes from the derivatives the forward gather kept (pm_recv_kernel).
template <class C>
__global__ LOUP_HIP_BOUNDS(128) void pm_kbwd_kernel(PmeP p, const double* b0, const double* b1, const double* b2,
                               const C* __restrict__ F, C* __restrict__ G0, const C* __restrict__ G1,
                               double* __restrict__ virial, C* __restrict__ out = nullptr) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long total = (long long)p.d.k[0] * p.d.k[1] * (p.d.k[2] / 2 + 1);
    double v[6] = {0, 0, 0, 0, 0, 0};
    if (t < total) {
        double k[3], k2, B, w;
        const bool in = kpoint(t, p, b0, b1, b2, k, k2, B, w);
        const double2 g0 = make_double2(G0[t].x, G0[t].y), g1 = make_double2(G1[t].x, G1[t].y);
        double K0 = 0.0, K1 = 0.0;
        if (in) {
            const double base = p.FC * B / (p.vol * k2);
            K0 = base * exp(-0.5 * k2 * (p.sd2 + p.sf2[0]));
            K1 = base * exp(-0.5 * k2 * (p.sd2 + p.sf2[1]));
            if (virial) {
                const double2 f = make_double2(F[t].x, F[t].y);
                radial_virial(w * K0 * (f.x * g0.x + f.y * g0.y), p.sd2 + p.sf2[0], k, k2, v);
                radial_virial(w * K1 * (f.x * g1.x + f.y * g1.y), p.sd2 + p.sf2[1], k, k2, v);
            }
        }
        (out ? out : G0)[t] = cpx<C>(K0 * g0.x + K1 * g1.x, K0 * g0.y + K1 * g1.y);
    }
    if (virial) flush6(v, virial);
}

// Fused 2-channel features reverse: evaluates kpoint, B, K0, K1 once for both batched channels (ch = 0, 1)
// and accumulates both channels' radial virial in FP64 with a single flush6.
template <class C>
__global__ LOUP_HIP_BOUNDS(128) void pm_kbwd2_kernel(PmeP p, long long half, const double* b0, const double* b1,
                                                     const double* b2, const C* __restrict__ F,
                                                     const C* __restrict__ G0, double* __restrict__ virial,
                                                     C* __restrict__ out) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    double v[6] = {0, 0, 0, 0, 0, 0};
    if (t < half) {
        double k[3], k2, B, w;
        const bool in = kpoint(t, p, b0, b1, b2, k, k2, B, w);
        const double2 g00 = make_double2(G0[t].x, G0[t].y);
        const double2 g01 = make_double2(G0[t + half].x, G0[t + half].y);
        const double2 g10 = make_double2(G0[t + 2 * half].x, G0[t + 2 * half].y);
        const double2 g11 = make_double2(G0[t + 3 * half].x, G0[t + 3 * half].y);
        double K0 = 0.0, K1 = 0.0;
        if (in) {
            const double base = p.FC * B / (p.vol * k2);
            K0 = base * exp(-0.5 * k2 * (p.sd2 + p.sf2[0]));
            K1 = base * exp(-0.5 * k2 * (p.sd2 + p.sf2[1]));
            if (virial) {
                const double2 f0 = make_double2(F[t].x, F[t].y);
                const double2 f1 = make_double2(F[t + half].x, F[t + half].y);
                radial_virial(w * K0 * (f0.x * g00.x + f0.y * g00.y + f1.x * g10.x + f1.y * g10.y),
                              p.sd2 + p.sf2[0], k, k2, v);
                radial_virial(w * K1 * (f0.x * g01.x + f0.y * g01.y + f1.x * g11.x + f1.y * g11.y),
                              p.sd2 + p.sf2[1], k, k2, v);
            }
        }
        out[t] = cpx<C>(K0 * g00.x + K1 * g01.x, K0 * g00.y + K1 * g01.y);
        out[t + half] = cpx<C>(K0 * g10.x + K1 * g11.x, K0 * g10.y + K1 * g11.y);
    }
    if (virial) flush6(v, virial);
}

inline bool pm_halfspace_fuse_on() {
    static const bool on = []() {
        const char* env = std::getenv("LOUP_POLAR_MESH_HALFSPACE");
        return !(env && env[0] == '0');
    }();
    return on;
}

inline unsigned nblk(long long n, int b = 128) { return (unsigned)((n + b - 1) / b); }

template <int P, class R>
struct Ops {
    static void spread(cudaStream_t st, int N, const PmeP& p, const unsigned* fr, const float* src, int stride,
                       int off, double a0, double a1, R* grid) {
        const size_t pts = (size_t)p.d.k[0] * p.d.k[1] * p.d.k[2];
        CUDA_CHECK_THROW(cudaMemsetAsync(grid, 0, pts * sizeof(R), st));
        pm_spread_kernel<P, R><<<nblk(N), 128, 0, st>>>(N, p, fr, src, stride, off, a0, a1, grid);
    }
    template <int MODE>
    static void gather(cudaStream_t st, int N, const PmeP& p, const unsigned* fr, const R* phi, const float* src,
                       int stride, int off, double a0, double a1, float* out, int out_stride, int out_off,
                       double* forces, double* virial, double* save = nullptr) {
        pm_gather_kernel<P, MODE, R><<<nblk(N), 128, 0, st>>>(N, p, fr, phi, src, stride, off, a0, a1, out,
                                                              out_stride, out_off, forces, virial, save);
    }
};

// The mesh's real type R and its spectrum type C, with the forward (real -> half spectrum) and inverse transforms
template <class R>
struct Prec;
template <>
struct Prec<double> {
    using C = cufftDoubleComplex;
    static constexpr cufftType kFwd = CUFFT_D2Z, kInv = CUFFT_Z2D;
    static cufftResult fwd(const pme::CufftApi& a, GpuFftHandle plan, double* in, C* out) { return a.d2z(plan, in, out); }
    static cufftResult inv(const pme::CufftApi& a, GpuFftHandle plan, C* in, double* out) { return a.z2d(plan, in, out); }
};
template <>
struct Prec<float> {
    using C = cufftComplex;
    static constexpr cufftType kFwd = CUFFT_R2C, kInv = CUFFT_C2R;
    static cufftResult fwd(const pme::CufftApi& a, GpuFftHandle plan, float* in, C* out) { return a.r2c(plan, in, out); }
    static cufftResult inv(const pme::CufftApi& a, GpuFftHandle plan, C* in, float* out) { return a.c2r(plan, in, out); }
};

// f(double{}) or f(float{}): the mesh's real type as a tag
template <class F>
void dispatch_real(bool fp32, F&& f) {
    if (fp32) f(float{});
    else f(double{});
}

}  // namespace

PolarMesh::PolarMesh(const PolarMeshConsts& c, int order, double spacing_A, bool fp32)
    : c_(c), order_(order), spacing_(spacing_A), fp32_(fp32) {
    if (order != 4 && order != 6 && order != 8 && order != 10)
        throw std::invalid_argument("POLAR mesh: LOUP_POLAR_PME_ORDER must be 4, 6, 8 or 10");
    if (!(spacing_A > 0.05 && spacing_A < 5.0))
        throw std::invalid_argument("POLAR mesh: LOUP_POLAR_MESH_SPACING must be in (0.05, 5) A");
    const pme::CufftApi& api = pme::cufft_api();
    if (!api.error.empty()) throw std::invalid_argument("POLAR mesh (LOUP_POLAR_KSPACE=mesh): " + api.error);
    if (fp32 && (!api.r2c || !api.c2r))
        throw std::invalid_argument(
#if defined(LOUP_HIP)
            "POLAR mesh: LOUP_POLAR_MESH_FP32=1 needs hipfftExecR2C / hipfftExecC2R, which this hipFFT lacks"
#else
            "POLAR mesh: LOUP_POLAR_MESH_FP32=1 needs cufftExecR2C / cufftExecC2R, which this cuFFT lacks"
#endif
        );
}

PolarMesh::~PolarMesh() { destroy(); }

void PolarMesh::destroy() {
    if (plans_) {
        const pme::CufftApi& api = pme::cufft_api();
        api.destroy(plan_f_);
        api.destroy(plan_b_);
        if (plan_f2_ != kNullFftHandle) api.destroy(plan_f2_);
        if (plan_b2_ != kNullFftHandle) api.destroy(plan_b2_);
        if (plan_f4_ != kNullFftHandle) api.destroy(plan_f4_);
        plan_f_ = plan_b_ = kNullFftHandle;
        plan_f2_ = plan_b2_ = plan_f4_ = kNullFftHandle;
        plans_ = false;
    }
    for (void* q : {(void*)grid_, (void*)bmod_[0], (void*)bmod_[1], (void*)bmod_[2], F_, G0_, G1_})
        if (q) cudaFree(q);
    grid_ = nullptr;
    bmod_[0] = bmod_[1] = bmod_[2] = nullptr;
    F_ = G0_ = G1_ = nullptr;
    bytes_ = 0;
}

void PolarMesh::set_cell(const double* cell, const double* inv, double vol, const int nmax[3]) {
    int k[3];
    for (int a = 0; a < 3; ++a) {
        const double len = std::sqrt(cell[3 * a] * cell[3 * a] + cell[3 * a + 1] * cell[3 * a + 1] +
                                     cell[3 * a + 2] * cell[3 * a + 2]);
        // every k-vector of the direct sum inside the mesh's Nyquist range, and the stencil shorter than the mesh
        k[a] = pme::pme_good_size(std::max({(int)std::ceil(len / spacing_), 2 * nmax[a] + 2, 2 * order_}));
    }
    vol_ = vol;
    for (int c = 0; c < 3; ++c)
        for (int a = 0; a < 3; ++a) {
            J_[3 * c + a] = k[a] * inv[3 * c + a];
            kb_[3 * c + a] = 2.0 * M_PI * inv[3 * c + a];
        }
    if (plans_ && k[0] == k_[0] && k[1] == k_[1] && k[2] == k_[2]) return;
    destroy();
    for (int a = 0; a < 3; ++a) k_[a] = k[a];
    const size_t pts = (size_t)k[0] * k[1] * k[2], half = (size_t)k[0] * k[1] * (k[2] / 2 + 1);
    const size_t rb = fp32_ ? sizeof(float) : sizeof(double);  // a real; a complex is two
    const pme::CufftApi& api = pme::cufft_api();
    // Default ON: zero-copy cufftPlanMany/hipfftPlanMany batching cuts POLAR-1-S/M water_648 by -4.66%/-1.92%
    // (FP64) and -1.33%/-0.63% (FP32) on RTX 4000 Ada (8/8 ABBA wins, murphy 2026-12-18). Override with =0.
    const char* batch_env = std::getenv("LOUP_POLAR_MESH_BATCH");
    batch_on_ = !(batch_env && batch_env[0] == '0') && api.plan_many != nullptr;
    const size_t g_mult = batch_on_ ? 4 : 1;
    CUDA_CHECK_THROW(device_malloc(&grid_, pts * g_mult * rb));
    CUDA_CHECK_THROW(device_malloc(&F_, half * (batch_on_ ? 2 : 1) * 2 * rb));
    CUDA_CHECK_THROW(device_malloc(&G0_, half * (batch_on_ ? 4 : 1) * 2 * rb));
    CUDA_CHECK_THROW(device_malloc(&G1_, half * (batch_on_ ? 2 : 1) * 2 * rb));
    bytes_ = pts * g_mult * rb + (batch_on_ ? 8 : 3) * half * 2 * rb;
    for (int a = 0; a < 3; ++a) {
        const std::vector<double> b = pme::pme_moduli(k[a], order_);
        CUDA_CHECK_THROW(device_malloc(&bmod_[a], b.size() * sizeof(double)));
        CUDA_CHECK_THROW(cudaMemcpy(bmod_[a], b.data(), b.size() * sizeof(double), cudaMemcpyHostToDevice));
        bytes_ += b.size() * sizeof(double);
    }
    cufftHandle pf = kNullFftHandle, pb = kNullFftHandle;
    const cufftType t_fwd = fp32_ ? Prec<float>::kFwd : Prec<double>::kFwd;
    const cufftType t_inv = fp32_ ? Prec<float>::kInv : Prec<double>::kInv;
    PCF(api.plan3d(&pf, k[0], k[1], k[2], t_fwd));
    if (api.plan3d(&pb, k[0], k[1], k[2], t_inv) != CUFFT_SUCCESS) {
        api.destroy(pf);
        throw std::runtime_error("POLAR mesh: cuFFT could not plan the inverse transform");
    }
    plan_f_ = pf;
    plan_b_ = pb;
    if (batch_on_) {
        int n3[3] = {k[0], k[1], k[2]};
        int r_embed[3] = {k[0], k[1], k[2]};
        int c_embed[3] = {k[0], k[1], k[2] / 2 + 1};
        const int idist_r = (int)pts, odist_c = (int)half;
        PCF(api.plan_many(&plan_f2_, 3, n3, r_embed, 1, idist_r, c_embed, 1, odist_c, t_fwd, 2));
        PCF(api.plan_many(&plan_b2_, 3, n3, c_embed, 1, odist_c, r_embed, 1, idist_r, t_inv, 2));
        PCF(api.plan_many(&plan_f4_, 3, n3, r_embed, 1, idist_r, c_embed, 1, odist_c, t_fwd, 4));
        bytes_ += 2 * 3 * pts * rb;
    }
    plans_ = true;
    bytes_ += 2 * pts * rb;  // about what the two plans' work areas hold (as the D3 mesh counts them)
}

namespace {

PmeP make_params(const int* k, const double* J, const double* kb, double vol, const PolarMeshConsts& c) {
    PmeP p{};
    for (int a = 0; a < 3; ++a) p.d.k[a] = k[a];
    for (int j = 0; j < 9; ++j) {
        p.J[j] = J[j];
        p.kb[j] = kb[j];
    }
    p.vol = vol;
    p.kcut2 = c.kcut * c.kcut;
    p.FC = c.FC;
    p.sd2 = c.sd2;
    p.sf2[0] = c.sf2[0];
    p.sf2[1] = c.sf2[1];
    return p;
}

template <class F>
void dispatch_order(int order, F&& f) {
    switch (order) {
        case 4: f(std::integral_constant<int, 4>{}); break;
        case 6: f(std::integral_constant<int, 6>{}); break;
        case 10: f(std::integral_constant<int, 10>{}); break;
        default: f(std::integral_constant<int, 8>{}); break;
    }
}

}  // namespace

void PolarMesh::features(cudaStream_t st, int N, const unsigned* fracu, const float* q, float* f16,
                         double* deriv) const {
    const PmeP p = make_params(k_, J_, kb_, vol_, c_);
    const pme::CufftApi& api = pme::cufft_api();
    PCF(api.set_stream(plan_f_, st));
    PCF(api.set_stream(plan_b_, st));
    const long long half = (long long)k_[0] * k_[1] * (k_[2] / 2 + 1);
    dispatch_real(fp32_, [&](auto RT) {
        using R = decltype(RT);
        using PR = Prec<R>;
        using C = typename PR::C;
        auto* grid = static_cast<R*>(grid_);
        auto* F = static_cast<C*>(F_);
        auto* G0 = static_cast<C*>(G0_);
        dispatch_order(order_, [&](auto PO) {
            constexpr int P = decltype(PO)::value;
            using O = Ops<P, R>;
            if (batch_on_) {
                PCF(api.set_stream(plan_f2_, st));
                PCF(api.set_stream(plan_b2_, st));
                const size_t pts = (size_t)k_[0] * k_[1] * k_[2];
                CUDA_CHECK_THROW(cudaMemsetAsync(grid, 0, 2 * pts * sizeof(R), st));
                pm_spread_kernel<P, R><<<nblk(N), 128, 0, st>>>(N, p, fracu, q, 8, 0, c_.d0, c_.d1, grid);
                pm_spread_kernel<P, R><<<nblk(N), 128, 0, st>>>(N, p, fracu, q, 8, 4, c_.d0, c_.d1, grid + pts);
                PCF(PR::fwd(api, plan_f2_, grid, F));
                auto* G1 = static_cast<C*>(G1_);
                if (pm_halfspace_fuse_on()) {
                    pm_kfwd2_kernel<C><<<nblk(half), 128, 0, st>>>(p, half, bmod_[0], bmod_[1], bmod_[2], F, G1);
                } else {
                    pm_kfwd_kernel<C><<<nblk(half), 128, 0, st>>>(p, bmod_[0], bmod_[1], bmod_[2], F, G1);
                    pm_kfwd_kernel<C><<<nblk(half), 128, 0, st>>>(p, bmod_[0], bmod_[1], bmod_[2], F + half, G1 + half);
                }
                PCF(PR::inv(api, plan_b2_, G1, grid));
                PCF(PR::inv(api, plan_b2_, F, grid + 2 * pts));
                for (int ch = 0; ch < 2; ++ch) {
                    double* d0 = deriv ? deriv + (size_t)(2 * ch) * 9 * N : nullptr;
                    if (d0) {
                        O::template gather<3>(st, N, p, fracu, grid + (size_t)ch * pts, nullptr, 0, 0, c_.c0[0], c_.c1[0],
                                              f16, 16, ch * 8, nullptr, nullptr, d0);
                        O::template gather<3>(st, N, p, fracu, grid + (size_t)(2 + ch) * pts, nullptr, 0, 0, c_.c0[1], c_.c1[1],
                                              f16, 16, ch * 8 + 4, nullptr, nullptr, d0 + (size_t)9 * N);
                    } else {
                        O::template gather<0>(st, N, p, fracu, grid + (size_t)ch * pts, nullptr, 0, 0, c_.c0[0], c_.c1[0],
                                              f16, 16, ch * 8, nullptr, nullptr);
                        O::template gather<0>(st, N, p, fracu, grid + (size_t)(2 + ch) * pts, nullptr, 0, 0, c_.c0[1], c_.c1[1],
                                              f16, 16, ch * 8 + 4, nullptr, nullptr);
                    }
                }
            } else {
                for (int ch = 0; ch < 2; ++ch) {
                    O::spread(st, N, p, fracu, q, 8, 4 * ch, c_.d0, c_.d1, grid);
                    PCF(PR::fwd(api, plan_f_, grid, F));
                    pm_kfwd_kernel<C><<<nblk(half), 128, 0, st>>>(p, bmod_[0], bmod_[1], bmod_[2], F, G0);
                    PCF(PR::inv(api, plan_b_, G0, grid));
                    double* d0 = deriv ? deriv + (size_t)(2 * ch) * 9 * N : nullptr;  // [ch][s][9][N]
                    if (d0) {
                        O::template gather<3>(st, N, p, fracu, grid, nullptr, 0, 0, c_.c0[0], c_.c1[0], f16, 16, ch * 8,
                                              nullptr, nullptr, d0);
                    } else {
                        O::template gather<0>(st, N, p, fracu, grid, nullptr, 0, 0, c_.c0[0], c_.c1[0], f16, 16, ch * 8,
                                              nullptr, nullptr);
                    }
                    PCF(PR::inv(api, plan_b_, F, grid));
                    if (d0) {
                        O::template gather<3>(st, N, p, fracu, grid, nullptr, 0, 0, c_.c0[1], c_.c1[1], f16, 16,
                                              ch * 8 + 4, nullptr, nullptr, d0 + (size_t)9 * N);
                    } else {
                        O::template gather<0>(st, N, p, fracu, grid, nullptr, 0, 0, c_.c0[1], c_.c1[1], f16, 16,
                                              ch * 8 + 4, nullptr, nullptr);
                    }
                }
            }
        });
    });
}

void PolarMesh::energy(cudaStream_t st, int N, const unsigned* fracu, const float* qt, double* energy, float* dq,
                       double* forces, double* virial) const {
    const PmeP p = make_params(k_, J_, kb_, vol_, c_);
    const pme::CufftApi& api = pme::cufft_api();
    PCF(api.set_stream(plan_f_, st));
    PCF(api.set_stream(plan_b_, st));
    const long long half = (long long)k_[0] * k_[1] * (k_[2] / 2 + 1);
    dispatch_real(fp32_, [&](auto RT) {
        using R = decltype(RT);
        using PR = Prec<R>;
        using C = typename PR::C;
        auto* grid = static_cast<R*>(grid_);
        auto* F = static_cast<C*>(F_);
        dispatch_order(order_, [&](auto PO) {
            constexpr int P = decltype(PO)::value;
            using O = Ops<P, R>;
            O::spread(st, N, p, fracu, qt, 4, 0, c_.d0, c_.d1, grid);
            PCF(PR::fwd(api, plan_f_, grid, F));
            pm_kenergy_kernel<C><<<nblk(half), 128, 0, st>>>(p, bmod_[0], bmod_[1], bmod_[2], F, energy, virial);
            PCF(PR::inv(api, plan_b_, F, grid));
            O::template gather<1>(st, N, p, fracu, grid, qt, 4, 0, c_.d0, c_.d1, dq, 8, 0, forces, virial);
        });
    });
}

void PolarMesh::features_bwd(cudaStream_t st, int N, const unsigned* fracu, const float* q, const float* g16,
                             const double* deriv, float* dq, double* forces, double* virial) const {
    const PmeP p = make_params(k_, J_, kb_, vol_, c_);
    const pme::CufftApi& api = pme::cufft_api();
    PCF(api.set_stream(plan_f_, st));
    PCF(api.set_stream(plan_b_, st));
    const long long half = (long long)k_[0] * k_[1] * (k_[2] / 2 + 1);
    dispatch_real(fp32_, [&](auto RT) {
        using R = decltype(RT);
        using PR = Prec<R>;
        using C = typename PR::C;
        auto* grid = static_cast<R*>(grid_);
        auto* F = static_cast<C*>(F_);
        auto* G0 = static_cast<C*>(G0_);
        auto* G1 = static_cast<C*>(G1_);
        dispatch_order(order_, [&](auto PO) {
            constexpr int P = decltype(PO)::value;
            using O = Ops<P, R>;
            if (batch_on_) {
                PCF(api.set_stream(plan_f2_, st));
                PCF(api.set_stream(plan_b2_, st));
                PCF(api.set_stream(plan_f4_, st));
                const size_t pts = (size_t)k_[0] * k_[1] * k_[2];
                if (virial) {
                    CUDA_CHECK_THROW(cudaMemsetAsync(grid, 0, 2 * pts * sizeof(R), st));
                    pm_spread_kernel<P, R><<<nblk(N), 128, 0, st>>>(N, p, fracu, q, 8, 0, c_.d0, c_.d1, grid);
                    pm_spread_kernel<P, R><<<nblk(N), 128, 0, st>>>(N, p, fracu, q, 8, 4, c_.d0, c_.d1, grid + pts);
                    PCF(PR::fwd(api, plan_f2_, grid, F));
                }
                CUDA_CHECK_THROW(cudaMemsetAsync(grid, 0, 4 * pts * sizeof(R), st));
                for (int ch = 0; ch < 2; ++ch) {
                    pm_spread_kernel<P, R><<<nblk(N), 128, 0, st>>>(N, p, fracu, g16, 16, ch * 8, c_.c0[0], c_.c1[0],
                                                                    grid + (size_t)(2 * ch) * pts);
                    pm_spread_kernel<P, R><<<nblk(N), 128, 0, st>>>(N, p, fracu, g16, 16, ch * 8 + 4, c_.c0[1], c_.c1[1],
                                                                    grid + (size_t)(2 * ch + 1) * pts);
                }
                PCF(PR::fwd(api, plan_f4_, grid, G0));
                if (pm_halfspace_fuse_on()) {
                    pm_kbwd2_kernel<C><<<nblk(half), 128, 0, st>>>(p, half, bmod_[0], bmod_[1], bmod_[2], F, G0, virial, G1);
                } else {
                    pm_kbwd_kernel<C><<<nblk(half), 128, 0, st>>>(p, bmod_[0], bmod_[1], bmod_[2], F, G0, G0 + half, virial, G1);
                    pm_kbwd_kernel<C><<<nblk(half), 128, 0, st>>>(p, bmod_[0], bmod_[1], bmod_[2], F + half, G0 + 2 * half, G0 + 3 * half, virial, G1 + half);
                }
                PCF(PR::inv(api, plan_b2_, G1, grid));
                for (int ch = 0; ch < 2; ++ch) {
                    O::template gather<1>(st, N, p, fracu, grid + (size_t)ch * pts, q, 8, 4 * ch, c_.d0, c_.d1,
                                          dq, 8, 4 * ch, forces, virial);
                    pm_recv_kernel<<<nblk(N), 128, 0, st>>>(N, p, deriv + (size_t)(2 * ch) * 9 * N, g16, ch * 8,
                                                            c_.c0[0], c_.c1[0], c_.c0[1], c_.c1[1], forces, virial);
                }
            } else {
                for (int ch = 0; ch < 2; ++ch) {
                    // the charges' spectrum only for the radial virial: the fields' receiver term below needs none
                    if (virial) {
                        O::spread(st, N, p, fracu, q, 8, 4 * ch, c_.d0, c_.d1, grid);
                        PCF(PR::fwd(api, plan_f_, grid, F));
                    }
                    O::spread(st, N, p, fracu, g16, 16, ch * 8, c_.c0[0], c_.c1[0], grid);
                    PCF(PR::fwd(api, plan_f_, grid, G0));
                    O::spread(st, N, p, fracu, g16, 16, ch * 8 + 4, c_.c0[1], c_.c1[1], grid);
                    PCF(PR::fwd(api, plan_f_, grid, G1));
                    pm_kbwd_kernel<C><<<nblk(half), 128, 0, st>>>(p, bmod_[0], bmod_[1], bmod_[2], F, G0, G1, virial);
                    PCF(PR::inv(api, plan_b_, G0, grid));
                    O::template gather<1>(st, N, p, fracu, grid, q, 8, 4 * ch, c_.d0, c_.d1, dq, 8, 4 * ch, forces,
                                          virial);
                    pm_recv_kernel<<<nblk(N), 128, 0, st>>>(N, p, deriv + (size_t)(2 * ch) * 9 * N, g16, ch * 8,
                                                            c_.c0[0], c_.c1[0], c_.c0[1], c_.c1[1], forces, virial);
                }
            }
        });
    });
}

}  // namespace loup
