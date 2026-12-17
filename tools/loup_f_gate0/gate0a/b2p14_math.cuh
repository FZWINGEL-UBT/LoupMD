#pragma once
// ============================================================================
// b2p14_math.cuh — Exact mathematical specification, 36/62 T_m couplings,
// 32-byte packet layout (byte-28 FP32 switch), normalization pullback, and
// FP64 GPU oracle for Loup-F v2 Gate 0A (B2-P14+ & B2-P16).
//
// References:
//   - Loup_Foundation_Pareto.md §2-§5:
//       * B2-P14+ = (3, 2, 1, 0) -> 14 coords, 36 free T_m params, 212 nnz
//       * B2-P16  = (5, 2, 1, 0) -> 16 coords, 62 free T_m params, 292 nnz
//       * 8 geometry coords a(d) = (f0, f1, g0*t, g1*t), t = d / R2, rho = d.d
//       * Reciprocity K(-d) = K(d)^T (even T_0,T_1 symmetric; odd T_2..7 skew)
//       * Identical dequantized packets at sender and receiver roles
// ============================================================================

#include "../common/cuda_helpers.cuh"
#include "../common/spline_lut.hpp"
#include <cmath>
#include <type_traits>

namespace loup_f {

static constexpr int B2P_SW_ARITH = 0; // e_ij = 0.5 * (w_i + w_j)
static constexpr int B2P_SW_PROD  = 1; // e_ij = w_i * w_j

// P14 reciprocal extensions. Both endpoint roles read the same normalized
// packet. Scalar gates act on individual even radial channels, not on the
// complete pair energy. See docs/loup_f/ARCHITECTURE.md §4.2.
constexpr int B2P_CHEM = 1, B2P_AXIAL = 2, B2P_BASE_PARAMS = 36;
constexpr int B2P_JOINT = 4, B2P_JOINT_PARAMS = 8;
constexpr int B2P_SCALAR = 8, B2P_SCALAR_PARAMS = 12;

template<class Run>
inline void dispatch_pair_context(int mode, Run run) {
    switch (mode) {
        case 0: return run(std::integral_constant<int,0>{});
        case 1: return run(std::integral_constant<int,1>{});
        case 2: return run(std::integral_constant<int,2>{});
        case 3: return run(std::integral_constant<int,3>{});
        case B2P_JOINT: return run(std::integral_constant<int,B2P_JOINT>{});
        case B2P_SCALAR: return run(std::integral_constant<int,B2P_SCALAR>{});
    }
}

template<class T>
__device__ __forceinline__ T chemical_gate(T si, T sj) {
    return T(1) + T(0.5)*(si+sj);
}

// Traceless longitudinal contraction vi^T (t t^T - |t|² I/3) vj.
// t=d/rc, not a unit vector: smooth even as d -> 0. T may be a dual.
template<class T>
struct AxialTerm {
    T pi, pj, trace, vv;

    __device__ __forceinline__ AxialTerm(const T* vi, const T* vj, const T* t)
        : pi(dot(vi,t)), pj(dot(vj,t)),
          trace(dot(t,t)*T(1./3.)), vv(dot(vi,vj)) {}

    __device__ __forceinline__ static T dot(const T* a, const T* b) {
        return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
    }
    __device__ __forceinline__ T value() const { return pi*pj - vv*trace; }
    __device__ __forceinline__ T dt(T vi, T vj, T t) const {
        return pj*vi + pi*vj - T(2./3.)*vv*t;
    }
};

// Orthonormal quadrupole basis constants: tr(M(Q_i) M(Q_j)) = Q_i . Q_j
static constexpr double INV_SQRT2_D  = 0.70710678118654752440;
static constexpr double INV_SQRT6_D  = 0.40824829046386301637;
static constexpr double TWO_ISQRT6_D = 0.81649658092772603273;
static constexpr float  INV_SQRT2_F  = 0.70710678118654752440f;
static constexpr float  INV_SQRT6_F  = 0.40824829046386301637f;
static constexpr float  TWO_ISQRT6_F = 0.81649658092772603273f;

// Shared T_m coupling parameters for P in {14 (p=3, 36 params), 16 (p=5, 62 params)}
// Stored identically in FP64 (for reference oracle) and FP32 (for fast kernels).
struct B2PParamsF64 {
    double S[2][5][5]; // symmetric scalar-scalar [k][a][b], uses [0..p-1][0..p-1]
    double V[2][2][2]; // symmetric vector-vector [k][a][b]
    double Q[2];       // quadrupole-quadrupole scalar [k]
    double C[2][5][2]; // odd scalar-vector [k][a][b], uses [0..p-1][0..1]
    double D[2][2];    // odd vector-quadrupole [k][b]
};

struct B2PParamsF32 {
    float S[2][5][5];
    float V[2][2][2];
    float Q[2];
    float C[2][5][2];
    float D[2][2];
};

// V40. Bond-frame m=0 projection (cf. Passaro & Zitnick, eSCN,
// arXiv:2302.03655), evaluated without choosing transverse axes. In the
// orthonormal traceless basis below, p = sqrt(3/2) t^T M(Q) t / (t²+.01).
// A pair of these projections contains a degree-four bond dependence;
// neither Q_i:Q_j nor V8's vector axial term spans it. The denominator
// softens the direction at contact, not the pair's C2 radial envelope.
// MD gathers only the receiver adjoint. Training also needs the sender,
// and takes the tangent of the parameter pullback for the E/F/strain loss.
template<bool Both, class T, class Real>
__device__ __forceinline__ void bond_joint(
        const T* xi, const T* xj, const T* t, const Real* weights,
        T* z, T f0, T f1, T seed, T* bi, T* bj, T* direct, Real* grad) {
    constexpr bool mixed = !std::is_same_v<T,Real>;
    const T x=t[0], y=t[1], w=t[2];
    const T inv=T(1)/(x*x+y*y+w*w+T(.01)), c=T(.86602540378443864676);
    const T Y[5]={inv*c*(x*x-y*y), inv*(w*w-T(.5)*(x*x+y*y)),
                  inv*T(2)*c*x*y, inv*T(2)*c*x*w, inv*T(2)*c*y*w};
    T pi(0), pj(0);
    #pragma unroll
    for (int l=0;l<5;++l) {
        pi+=xi[9+l]*Y[l];
        pj+=xj[9+l]*Y[l];
    }
    T dpi(0), dpj(0);
    #pragma unroll
    for (int k=0;k<2;++k) {
        const T s=xi[k], r=xj[k], f=k ? f1 : f0;
        const Real* p=weights+4*k;
        const T a(p[0]), b(p[1]), u(p[2]), v(p[3]);
        const T pp=pi*pj, sp=s*pj+r*pi, h=u*(pi+pj)+v*(s+r);
        const T rec=T(1)/(T(1)+h*h), gate=T(1)+h*rec, base=a*pp+b*sp;
        z[k]+=base*gate;
        const T db=f*gate, dh=f*base*rec*(T(2)*rec-T(1));
        dpi+=db*(a*pj+b*r)+dh*u;
        dpj+=db*(a*pi+b*s)+dh*u;
        bi[k]+=seed*(db*b*pj+dh*v);
        if constexpr (Both) bj[k]+=seed*(db*b*pi+dh*v);
        if constexpr (mixed) {
            grad[4*k]  =(seed*db*pp).d;
            grad[4*k+1]=(seed*db*sp).d;
            grad[4*k+2]=(seed*dh*(pi+pj)).d;
            grad[4*k+3]=(seed*dh*(s+r)).d;
        }
    }
    T q[5];
    #pragma unroll
    for (int l=0;l<5;++l) {
        bi[9+l]+=seed*dpi*Y[l];
        if constexpr (Both) bj[9+l]+=seed*dpj*Y[l];
        if constexpr (!mixed) q[l]=dpi*xi[9+l]+dpj*xj[9+l];
    }
    // d/dt of the numerator and the *shared* soft denominator. The
    // caller applies the switch and 1/rc to the explicit direction force.
    if constexpr (!mixed) {
        const T tr=pi*dpi+pj*dpj;
        direct[0]+=T(2)*inv*(c*(q[0]*x+q[2]*y+q[3]*w)-(T(.5)*q[1]+tr)*x);
        direct[1]+=T(2)*inv*(c*(q[2]*x-q[0]*y+q[4]*w)-(T(.5)*q[1]+tr)*y);
        direct[2]+=T(2)*inv*(c*(q[3]*x+q[4]*y)+(q[1]-tr)*w);
    }
}

// V41. A scalar-only control motivated by docs/loup_f3r/SCREEN_MUTE.md.
// Use *different* anchored projections for each role and symmetrize after
// the nonlinear product, not before. Neither the quartic nor the signed
// sextic leading term can be folded into S_k or the cubic V8 gate.
template<bool Both, class T, class Real>
__device__ __forceinline__ void scalar_joint(
        int k, const T* xi, const T* xj, const Real* p, T& z, T seed,
        T* bi, T* bj, Real* grad) {
    // Indices (k,l,m) are cyclic. Anchoring u[k]=v[l]=1 removes the
    // reciprocal scaling freedom between the two learned vectors.
    const int l=k+1, m=k ? 0 : 2;
    const T ui=xi[k]+p[2]*xi[l]+p[3]*xi[m], uj=xj[k]+p[2]*xj[l]+p[3]*xj[m];
    const T vi=xi[l]+p[4]*xi[m]+p[5]*xi[k], vj=xj[l]+p[4]*xj[m]+p[5]*xj[k];
    T da(0), db(0);
    auto product = [&](T t) {
        const T inv=T(1)/(T(1)+t*t), r=t*inv, w=r*r, h=p[0]+p[1]*t;
        z+=T(.5)*w*h;
        if constexpr (!std::is_same_v<T,Real>) {
            da+=w;
            db+=w*t;
        }
        // d(t/(1+t²))/dt = inv*(2*inv-1). Include 1/2 for reciprocity
        // and 4 for the projection-product scale in the role pullback.
        return T(2)*seed*(T(2)*h*r*inv*(T(2)*inv-T(1))+p[1]*w);
    };
    const T dij=product(T(4)*ui*vj), dji=product(T(4)*uj*vi);
    const T dui=dij*vj, dvi=dji*uj, duj=dji*vi, dvj=dij*ui;
    bi[k]+=dui+p[5]*dvi;
    bi[l]+=p[2]*dui+dvi;
    bi[m]+=p[3]*dui+p[4]*dvi;
    if constexpr (Both) {
        bj[k]+=duj+p[5]*dvj;
        bj[l]+=p[2]*duj+dvj;
        bj[m]+=p[3]*duj+p[4]*dvj;
    }
    if constexpr (!std::is_same_v<T,Real>) {
        grad[0]=(T(.5)*seed*da).d;
        grad[1]=(T(.5)*seed*db).d;
        grad[2]=(dui*xi[l]+duj*xj[l]).d;
        grad[3]=(dui*xi[m]+duj*xj[m]).d;
        grad[4]=(dvi*xi[m]+dvj*xj[m]).d;
        grad[5]=(dvi*xi[k]+dvj*xj[k]).d;
    }
}

inline B2PParamsF64 make_random_b2p_params(uint64_t seed) {
    SplitMix64 rng(seed);
    B2PParamsF64 P{};
    for (int k = 0; k < 2; ++k) {
        for (int a = 0; a < 5; ++a) {
            for (int b = a; b < 5; ++b) {
                double v = rng.uniform(-0.45, 0.45);
                P.S[k][a][b] = P.S[k][b][a] = v;
            }
        }
        for (int a = 0; a < 2; ++a) {
            for (int b = a; b < 2; ++b) {
                double v = rng.uniform(-0.45, 0.45);
                P.V[k][a][b] = P.V[k][b][a] = v;
            }
        }
        P.Q[k] = rng.uniform(-0.45, 0.45);
        for (int a = 0; a < 5; ++a)
            for (int b = 0; b < 2; ++b)
                P.C[k][a][b] = rng.uniform(-0.45, 0.45);
        for (int b = 0; b < 2; ++b)
            P.D[k][b] = rng.uniform(-0.45, 0.45);
    }
    return P;
}

inline B2PParamsF32 to_f32_params(const B2PParamsF64& d) {
    B2PParamsF32 f{};
    for (int k = 0; k < 2; ++k) {
        for (int a = 0; a < 5; ++a)
            for (int b = 0; b < 5; ++b) f.S[k][a][b] = (float)d.S[k][a][b];
        for (int a = 0; a < 2; ++a)
            for (int b = 0; b < 2; ++b) f.V[k][a][b] = (float)d.V[k][a][b];
        f.Q[k] = (float)d.Q[k];
        for (int a = 0; a < 5; ++a)
            for (int b = 0; b < 2; ++b) f.C[k][a][b] = (float)d.C[k][a][b];
        for (int b = 0; b < 2; ++b) f.D[k][b] = (float)d.D[k][b];
    }
    return f;
}

// ============================================================================
// 32-byte aligned B2-P14+ record: bytes 0..27 = 14 FP16 coords, bytes 28..31 = FP32 switch
// (Loup_Foundation_Pareto.md §5 item 1)
// ============================================================================
struct alignas(32) B2P14Packet {
    uint4 u0; // x[0..7] as 8 halves
    uint4 u1; // x[8..13] as 6 halves in (.x, .y, .z), FP32 switch w_i in .w!
};
static_assert(sizeof(B2P14Packet) == 32, "B2P14Packet must be 32 B");

// 32-byte aligned B2-P16 record (16 FP16 coords; switch stored separately in sw[N])
struct alignas(32) B2P16Packet {
    uint4 u0; // x[0..7]
    uint4 u1; // x[8..15]
};
static_assert(sizeof(B2P16Packet) == 32, "B2P16Packet must be 32 B");

// 16-byte aligned B2-P8 record (8 FP16 coords; switch stored separately)
struct alignas(16) B2P8Packet {
    uint4 u0; // x[0..7]
};
static_assert(sizeof(B2P8Packet) == 16, "B2P8Packet must be 16 B");

inline B2P14Packet pack_b2p14_host(const double x[14], double w_i, double x_deq[14]) {
    float xf[16] = {};
    for (int c = 0; c < 14; ++c) {
        __half h = __float2half_rn((float)x[c]);
        xf[c] = __half2float(h);
        if (x_deq) x_deq[c] = (double)xf[c];
    }
    B2P14Packet pkt;
    pkt.u0 = host_pack_h8(xf);
    pkt.u1.x = host_pack_h2(xf[8],  xf[9]);
    pkt.u1.y = host_pack_h2(xf[10], xf[11]);
    pkt.u1.z = host_pack_h2(xf[12], xf[13]);
    float wf = (float)w_i;
    uint32_t wu = 0;
    const char* s = reinterpret_cast<const char*>(&wf);
    char* d = reinterpret_cast<char*>(&wu);
    for (int k = 0; k < 4; ++k) d[k] = s[k];
    pkt.u1.w = wu;
    return pkt;
}

inline B2P16Packet pack_b2p16_host(const double x[16], double x_deq[16]) {
    float xf[16] = {};
    for (int c = 0; c < 16; ++c) {
        __half h = __float2half_rn((float)x[c]);
        xf[c] = __half2float(h);
        if (x_deq) x_deq[c] = (double)xf[c];
    }
    B2P16Packet pkt;
    pkt.u0 = host_pack_h8(xf);
    pkt.u1 = host_pack_h8(xf + 8);
    return pkt;
}

inline B2P8Packet pack_b2p8_host(const double x[8], double x_deq[8]) {
    float xf[8] = {};
    for (int c = 0; c < 8; ++c) {
        __half h = __float2half_rn((float)x[c]);
        xf[c] = __half2float(h);
        if (x_deq) x_deq[c] = (double)xf[c];
    }
    B2P8Packet pkt;
    pkt.u0 = host_pack_h8(xf);
    return pkt;
}

// ============================================================================
// Exact sparse T_m and T_m^T operators (shared by FP64 & FP32 code, 0 stack!)
//   apply_Tm_vec(P, m, x, y): computes y = T_m * x (length P, zero-padded to 16)
//   Since T_{0,1}^T = +T_{0,1} and T_{2..7}^T = -T_{2..7}:
//   T_m^T * x = (+1 if m<2 else -1) * (T_m * x)
// ============================================================================
template <int P_DIM, typename Real, typename ParamT>
__host__ __device__ __forceinline__ void apply_Tm_vec(
    const ParamT& P, int m, const Real* x, Real* y)
{
    constexpr int NS = P_DIM - 11; // 3 for P=14, 5 for P=16
    constexpr int IV = NS;         // v0 at [IV..IV+2], v1 at [IV+3..IV+5]
    constexpr int IQ = NS + 6;     // Q at [IQ..IQ+4]
    const Real c2  = (Real)INV_SQRT2_D;
    const Real c6  = (Real)INV_SQRT6_D;
    const Real c26 = (Real)TWO_ISQRT6_D;

    for (int c = 0; c < 16; ++c) y[c] = (Real)0;

    if (m < 2) {
        const int k = m;
        for (int a = 0; a < NS; ++a) {
            Real acc = (Real)0;
            for (int b = 0; b < NS; ++b) acc += P.S[k][a][b] * x[b];
            y[a] = acc;
        }
        for (int a = 0; a < 2; ++a) {
            for (int d = 0; d < 3; ++d) {
                y[IV + 3*a + d] = P.V[k][a][0] * x[IV + d] + P.V[k][a][1] * x[IV + 3 + d];
            }
        }
        const Real qk = P.Q[k];
        for (int c = 0; c < 5; ++c) y[IQ + c] = qk * x[IQ + c];
    } else {
        const int km = m - 2;
        const int k = (km >= 3) ? 1 : 0;
        const int alpha = km - 3 * k;

        // Zero dynamic indexing into x[] so registers never spill to stack!
        const Real v0a = (alpha == 0) ? x[IV + 0] : ((alpha == 1) ? x[IV + 1] : x[IV + 2]);
        const Real v1a = (alpha == 0) ? x[IV + 3] : ((alpha == 1) ? x[IV + 4] : x[IV + 5]);
        for (int a = 0; a < NS; ++a) {
            y[a] = P.C[k][a][0] * v0a + P.C[k][a][1] * v1a;
        }

        Real cs0 = (Real)0, cs1 = (Real)0;
        for (int a = 0; a < NS; ++a) {
            cs0 += P.C[k][a][0] * x[a];
            cs1 += P.C[k][a][1] * x[a];
        }
        const Real q0 = x[IQ+0], q1 = x[IQ+1], q2 = x[IQ+2], q3 = x[IQ+3], q4 = x[IQ+4];
        Real mq0, mq1, mq2;
        if (alpha == 0) {
            mq0 = c2 * q0 - c6 * q1; mq1 = c2 * q2; mq2 = c2 * q3;
        } else if (alpha == 1) {
            mq0 = c2 * q2; mq1 = -c2 * q0 - c6 * q1; mq2 = c2 * q4;
        } else {
            mq0 = c2 * q3; mq1 = c2 * q4; mq2 = c26 * q1;
        }
        const Real d0 = P.D[k][0], d1 = P.D[k][1];
        y[IV + 0] = d0 * mq0 - ((alpha == 0) ? cs0 : (Real)0);
        y[IV + 1] = d0 * mq1 - ((alpha == 1) ? cs0 : (Real)0);
        y[IV + 2] = d0 * mq2 - ((alpha == 2) ? cs0 : (Real)0);
        y[IV + 3] = d1 * mq0 - ((alpha == 0) ? cs1 : (Real)0);
        y[IV + 4] = d1 * mq1 - ((alpha == 1) ? cs1 : (Real)0);
        y[IV + 5] = d1 * mq2 - ((alpha == 2) ? cs1 : (Real)0);

        const Real vx = d0 * x[IV + 0] + d1 * x[IV + 3];
        const Real vy = d0 * x[IV + 1] + d1 * x[IV + 4];
        const Real vz = d0 * x[IV + 2] + d1 * x[IV + 5];
        if (alpha == 0) {
            y[IQ + 0] = -c2 * vx;
            y[IQ + 1] =  c6 * vx;
            y[IQ + 2] = -c2 * vy;
            y[IQ + 3] = -c2 * vz;
            y[IQ + 4] = (Real)0;
        } else if (alpha == 1) {
            y[IQ + 0] =  c2 * vy;
            y[IQ + 1] =  c6 * vy;
            y[IQ + 2] = -c2 * vx;
            y[IQ + 3] = (Real)0;
            y[IQ + 4] = -c2 * vz;
        } else {
            y[IQ + 0] = (Real)0;
            y[IQ + 1] = -c26 * vz;
            y[IQ + 2] = (Real)0;
            y[IQ + 3] = -c2 * vx;
            y[IQ + 4] = -c2 * vy;
        }
    }
}

// Compute U[16][8] where U[c][m] = (T_m^T x)[c]
template <int P_DIM, typename Real, typename ParamT>
__host__ __device__ __forceinline__ void build_U_matrix(
    const ParamT& P, const Real* x, Real U[16][8])
{
    for (int m = 0; m < 8; ++m) {
        Real col[16];
        apply_Tm_vec<P_DIM>(P, m, x, col);
        const Real sgn = (m < 2) ? (Real)1 : (Real)-1;
        for (int c = 0; c < 16; ++c) U[c][m] = sgn * col[c];
    }
}

// Compute b[16] = sum_{m=0..7} T_m * H[:, m]
template <int P_DIM, typename Real, typename ParamT>
__host__ __device__ __forceinline__ void contract_Tm_H(
    const ParamT& P, const Real H[16][8], Real b[16])
{
    for (int c = 0; c < 16; ++c) b[c] = (Real)0;
    for (int m = 0; m < 8; ++m) {
        Real hm[16], tm[16];
        for (int c = 0; c < 16; ++c) hm[c] = H[c][m];
        apply_Tm_vec<P_DIM>(P, m, hm, tm);
        for (int c = 0; c < 16; ++c) b[c] += tm[c];
    }
}

// Packet normalization: x = z / sqrt(1 + ||z||^2) and exact pullback dz = (b - x*(x.b)) / sqrt(1 + ||z||^2)
template <int P_DIM>
inline void normalize_packet_fwd(const double* z, double* x, double& inv_denom) {
    double n2 = 0.0;
    for (int c = 0; c < P_DIM; ++c) n2 += z[c] * z[c];
    inv_denom = 1.0 / std::sqrt(1.0 + n2);
    for (int c = 0; c < P_DIM; ++c) x[c] = z[c] * inv_denom;
}

template <int P_DIM>
inline void normalize_packet_bwd(const double* x, double inv_denom, const double* b, double* dz) {
    double xb = 0.0;
    for (int c = 0; c < P_DIM; ++c) xb += x[c] * b[c];
    for (int c = 0; c < P_DIM; ++c) dz[c] = (b[c] - x[c] * xb) * inv_denom;
}

// O(3) transformation of a P_DIM packet under R (det = +1 or -1)
template <int P_DIM>
inline void rotate_packet_o3(const double R[3][3], const double* x_in, double* x_out) {
    constexpr int NS = P_DIM - 11;
    constexpr int IV = NS;
    constexpr int IQ = NS + 6;
    for (int a = 0; a < NS; ++a) x_out[a] = x_in[a];
    for (int b = 0; b < 2; ++b) {
        for (int r = 0; r < 3; ++r)
            x_out[IV + 3*b + r] = R[r][0]*x_in[IV + 3*b + 0]
                                + R[r][1]*x_in[IV + 3*b + 1]
                                + R[r][2]*x_in[IV + 3*b + 2];
    }
    // Reconstruct M(Q), rotate M' = R M R^T, project onto orthonormal basis E_0..E_4
    const double q0 = x_in[IQ+0], q1 = x_in[IQ+1], q2 = x_in[IQ+2], q3 = x_in[IQ+3], q4 = x_in[IQ+4];
    double M[3][3];
    M[0][0] =  INV_SQRT2_D * q0 - INV_SQRT6_D * q1;
    M[1][1] = -INV_SQRT2_D * q0 - INV_SQRT6_D * q1;
    M[2][2] =  TWO_ISQRT6_D * q1;
    M[0][1] = M[1][0] = INV_SQRT2_D * q2;
    M[0][2] = M[2][0] = INV_SQRT2_D * q3;
    M[1][2] = M[2][1] = INV_SQRT2_D * q4;

    double T[3][3] = {}, Mp[3][3] = {};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 3; ++k) T[i][j] += R[i][k] * M[k][j];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 3; ++k) Mp[i][j] += T[i][k] * R[j][k];

    x_out[IQ + 0] = INV_SQRT2_D * (Mp[0][0] - Mp[1][1]);
    x_out[IQ + 1] = -INV_SQRT6_D * (Mp[0][0] + Mp[1][1]) + TWO_ISQRT6_D * Mp[2][2];
    x_out[IQ + 2] = INV_SQRT2_D * (Mp[0][1] + Mp[1][0]);
    x_out[IQ + 3] = INV_SQRT2_D * (Mp[0][2] + Mp[2][0]);
    x_out[IQ + 4] = INV_SQRT2_D * (Mp[1][2] + Mp[2][1]);
}

// ============================================================================
// Exact FP64 GPU Reference Oracle (Gate 0A)
// Evaluates exact E_i, F_i, b_i = dE/dx_i, wbar_i = dE/dw_i, and all 9 affine
// strain derivatives dE/d(eps_{alpha,beta}) + Voigt-6 virial.
// ============================================================================
template <int P_DIM, int SW_MODE>
__global__ void k_b2p_fp64_ref(
    int N, int S, double R2, double inv_du,
    const int* __restrict__ row2,
    const uint32_t* __restrict__ col2,
    const double* __restrict__ pos,     // [3 * N]
    const int* __restrict__ sp,         // [N]
    const double* __restrict__ shifts,  // [27 * 3]
    const CubicBinF64* __restrict__ lut_f64, // [n_pairs * LUT_NI * 4]
    const B2PParamsF64* __restrict__ P_dev,
    const double* __restrict__ X_in,    // [N * P_DIM]
    const double* __restrict__ w_in,    // [N]
    double* __restrict__ E_atom_out,    // [N]
    double* __restrict__ F_out,         // [3 * N]
    double* __restrict__ b_out,         // [N * P_DIM]
    double* __restrict__ wbar_out,      // [N]
    double* __restrict__ strain9_out)   // [9] atomicAdd dE/d(eps_{a,b})
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    const B2PParamsF64 P = *P_dev;
    const double rc2_2 = R2 * R2;
    const double inv_R2 = 1.0 / R2;

    double xi[16] = {};
    for (int c = 0; c < P_DIM; ++c) xi[c] = X_in[(size_t)i * P_DIM + c];
    const double wi = w_in[i];
    const int spi = sp[i];
    const double rix = pos[3*i+0], riy = pos[3*i+1], riz = pos[3*i+2];

    double U[16][8];
    build_U_matrix<P_DIM>(P, xi, U);

    double H[16][8] = {};
    double fx = 0.0, fy = 0.0, fz = 0.0;
    double wbar = 0.0;
    double st9[9] = {};

    const int e0 = row2[i], e1 = row2[i + 1];
    for (int e = e0; e < e1; ++e) {
        const uint32_t eid = col2[e];
        const int j = (int)(eid >> 5);
        const int sc = (int)(eid & 31u);
        const double dx = (pos[3*j+0] + shifts[3*sc+0]) - rix;
        const double dy = (pos[3*j+1] + shifts[3*sc+1]) - riy;
        const double dz = (pos[3*j+2] + shifts[3*sc+2]) - riz;
        const double rho = dx*dx + dy*dy + dz*dz;
        if (rho <= 1e-18 || rho >= rc2_2) continue;

        const double xf = rho * inv_du;
        int lk = (int)xf;
        if (lk < 0) lk = 0;
        if (lk >= LUT_NI) lk = LUT_NI - 1;
        const double fxi = xf - (double)lk;

        const int pid = sym_pair(spi, sp[j], S);
        const CubicBinF64* bin = &lut_f64[((size_t)pid * LUT_NI + lk) * 4];
        double f0, df0, f1, df1, g0, dg0, g1, dg1;
        eval_cubic_f64(bin[0], fxi, f0, df0);
        eval_cubic_f64(bin[1], fxi, f1, df1);
        eval_cubic_f64(bin[2], fxi, g0, dg0);
        eval_cubic_f64(bin[3], fxi, g1, dg1);
        df0 *= inv_du; df1 *= inv_du; dg0 *= inv_du; dg1 *= inv_du;

        const double tx = dx * inv_R2, ty = dy * inv_R2, tz = dz * inv_R2;
        const double a[8] = {f0, f1, g0*tx, g0*ty, g0*tz, g1*tx, g1*ty, g1*tz};

        const double wj = w_in[j];
        const double e_ij = (SW_MODE == B2P_SW_ARITH) ? (0.5 * (wi + wj)) : (wi * wj);

        double xj[16] = {};
        for (int c = 0; c < P_DIM; ++c) xj[c] = X_in[(size_t)j * P_DIM + c];

        // Accumulate H += e_ij * x_j * a^T
        for (int c = 0; c < P_DIM; ++c) {
            const double exj = e_ij * xj[c];
            for (int m = 0; m < 8; ++m) H[c][m] += exj * a[m];
        }

        // Compute Z_j = U^T x_j
        double z[8] = {};
        for (int m = 0; m < 8; ++m) {
            double s = 0.0;
            for (int c = 0; c < P_DIM; ++c) s += U[c][m] * xj[c];
            z[m] = s;
        }

        // Unweighted pair energy z . a -> switch derivative
        double pair_u = 0.0;
        for (int m = 0; m < 8; ++m) pair_u += z[m] * a[m];
        wbar += (SW_MODE == B2P_SW_ARITH) ? (0.5 * pair_u) : (wj * pair_u);

        // Direct bond force G_ij (Loup_Foundation_Pareto.md §3)
        const double h0_t = z[2]*tx + z[3]*ty + z[4]*tz;
        const double h1_t = z[5]*tx + z[6]*ty + z[7]*tz;
        const double c_rad = 2.0 * (z[0]*df0 + z[1]*df1 + h0_t*dg0 + h1_t*dg1);
        const double gx = e_ij * (c_rad * dx + inv_R2 * (g0 * z[2] + g1 * z[5]));
        const double gy = e_ij * (c_rad * dy + inv_R2 * (g0 * z[3] + g1 * z[6]));
        const double gz = e_ij * (c_rad * dz + inv_R2 * (g0 * z[4] + g1 * z[7]));

        fx += gx; fy += gy; fz += gz;

        // Affine strain derivative dE/d(eps_{a,b}) = 0.5 * sum_{i!=j} G_{ij,a} * d_{ij,b}
        st9[0] += 0.5 * gx * dx; st9[1] += 0.5 * gx * dy; st9[2] += 0.5 * gx * dz;
        st9[3] += 0.5 * gy * dx; st9[4] += 0.5 * gy * dy; st9[5] += 0.5 * gy * dz;
        st9[6] += 0.5 * gz * dx; st9[7] += 0.5 * gz * dy; st9[8] += 0.5 * gz * dz;
    }

    double b[16];
    contract_Tm_H<P_DIM>(P, H, b);
    double ei = 0.0;
    for (int c = 0; c < P_DIM; ++c) {
        ei += xi[c] * b[c];
        b_out[(size_t)i * P_DIM + c] = b[c];
    }
    E_atom_out[i] = 0.5 * ei;
    F_out[3*i+0] = fx; F_out[3*i+1] = fy; F_out[3*i+2] = fz;
    wbar_out[i] = wbar;

    if (strain9_out) {
        for (int k = 0; k < 9; ++k) atomicAdd(&strain9_out[k], st9[k]);
    }
}

} // namespace loup_f
