#pragma once
// One checkpoint per process: Gate 0 stores T_m, ez and lmax in constant memory.
// This native tool instantiates only primal Gate 1 kernels, never an optimizer.
#include "device_malloc.cuh"
#include "../loup_f_gate1/loup_f_model.cuh"
#include "../loup_f_gate0/gate0a/b2p14_kernels.cuh"
#include "../loup_f_gate0/common/cell_gen.hpp"
#include "../loup_f_gate0/gate0b/s1_dual_kernels.cuh"
#include <numeric>

// Both directed polynomials are folded at load time. Additional radial
// channels never add an edge pass. Keep complete 8-component tiles.
namespace loup_f {
template<class L> struct PackedMoments : L {
    static_assert(L::M1%8==0 && L::RTOT%2==0);
    static constexpr int M1_STR=L::M1+2, M1_U4=L::M1/8, NU4=L::RTOT/2;
    static constexpr bool SEP_SIG=true;
};
template<> struct S1Cfg<3> : PackedMoments<loup_f_g1::EdgeS1D> {};
template<> struct S1Cfg<4> : PackedMoments<loup_f_g1::EdgeS1E> {};
template<> struct S1Cfg<5> : PackedMoments<loup_f_g1::EdgeS1F> {};
}

namespace md {
using namespace loup_f_g1;
using Checkpoint = LoupFModel<double>::CkptData;

inline void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}

template<class T> struct Device {
    T* p = nullptr;
    size_t capacity = 0;
    Device() = default;
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    ~Device() { if (p) cudaFree(p); }
    void reserve(size_t n) {
        if (n <= capacity) return;
        if (p) CUDA_CHECK_THROW(cudaFree(p));
        p = nullptr;
        CUDA_CHECK_THROW(loup::device_malloc(&p, n*sizeof(T)));
        capacity = n;
    }
    void upload(const std::vector<T>& src) {
        reserve(src.size());
        CUDA_CHECK_THROW(cudaMemcpy(p, src.data(), src.size()*sizeof(T), cudaMemcpyHostToDevice));
    }
    void zero(size_t n, cudaStream_t st) {
        CUDA_CHECK_THROW(cudaMemsetAsync(p, 0, n*sizeof(T), st));
    }
    void get(T* dst, size_t n) const {
        CUDA_CHECK_THROW(cudaMemcpy(dst, p, n*sizeof(T), cudaMemcpyDeviceToHost));
    }
};

inline int read_checkpoint(const std::string& path, const std::string& head, Checkpoint& ck) {
    std::string err;
    if (!LoupFModel<double>::read_ckpt_file(path, ck, &err)) throw std::runtime_error(err);
    const auto& c = ck.cfg;
    const bool local = c.p_dim == 0 && c.sw_mode == SW_NONE;
    const bool pair = c.p_dim == 14 && (c.sw_mode == SW_ARITH || c.sw_mode == SW_PROD);
     require((c.f4 || c.facto_s || c.mirap() || c.s1_kind == 1 || c.valid_wide()) && (c.s1_regime == 0 || c.s1_regime == 1) && (local || pair) &&
            !c.coll_on && !c.tail_k, "requires S1-B Reg0/1 or S1-D/E/F Reg1, local or switched P14 without collective or tail");
     require(c.H1 > 0 && (c.f4 || c.facto_s || c.mirap() || c.H1 <= 64) && c.H_exp >= 0 && (c.H_exp <= 64 || warp_site_shape(c)) &&
            c.k2 >= 1 && c.k2 <= c.max_k2() &&
            (c.basis_r2 == 0 || c.basis_r2 == 1) &&
            c.rc1 > 0 && c.rc2 > 0 && c.scale > 0 && c.warp1 >= 0 && c.warp2 >= 0 &&
            std::isfinite(c.rc1+c.rc2+c.warp1+c.warp2+c.scale), "invalid geometry or site dimensions");
    auto layout = c;
    layout.finalize_layout();
    require(std::memcmp(&c.off, &layout.off, sizeof(c.off)) == 0 &&
            std::memcmp(&c.CG, &layout.CG, offsetof(LoupFConfig,mu1)-offsetof(LoupFConfig,CG)) == 0,
            "checkpoint parameter layout mismatch");
    // MIRAP statistics belong to the vocabulary and are validated on load.
    for (int k = 0; !c.mirap() && !c.facto_s && !c.f4 && k < c.D_in1; ++k)
        require(std::isfinite(c.mu1[k]) && std::isfinite(c.istd1[k]) && c.istd1[k] > 0, "bad standardization");
    const Vocab& v = ck.vocab;
    require(v.S == c.S && v.n_heads == c.n_heads && int(v.e0.size()) == v.S*v.n_heads,
            "duplicate species/head or incomplete E0 table");
    for (double x : v.e0) require(std::isfinite(x), "non-finite E0");
    auto it = std::find(v.head_names.begin(), v.head_names.end(), head);
    require(it != v.head_names.end(), "unknown checkpoint head: " + head);
    return int(it - v.head_names.begin());
}

struct Geometry {
    static constexpr int kind=1;
    static constexpr bool ordered=false, asymmetric=false;
    const int* species; // active indices for folded pair coefficients
    float4* vec;  // d_ij = r_j - r_i + lattice image
    float *env, *grad;
    const float* coeff;
    int S, basis_r2, cutoff_order;
    float inv_rc, inv_rc2, warp;
    int shell_phase=0;

    template<int Channels>
    __device__ __forceinline__ void project(int row, const float* phi, const float* dphi,
                                             float* value, float* slope) const {
        const float* W = coeff + row*Channels*G1_NB;
        #pragma unroll
        for (int r = 0; r < Channels; ++r) {
            float y = 0, dy = 0;
            #pragma unroll
            for (int k = 0; k < G1_NB; ++k) {
                float w = W[r*G1_NB+k];
                y = fmaf(w,phi[k],y); dy = fmaf(w,dphi[k],dy);
            }
            value[r] = y; slope[r] = dy;
        }
    }
    template<int Channels>
    __device__ __forceinline__ void radial(int a, int b, float rho, float* value, float* slope) const {
        float phi[G1_NB], dphi[G1_NB];
        eval_cheb_basis(rho, inv_rc, inv_rc2, basis_r2, warp, phi, dphi, cutoff_order);
        project<Channels>(g1_sym_pair(a,b,S),phi,dphi,value,slope);
    }
};

// The V19 table already includes the sender embedding and directional gain.
// In the force pass both polynomials share one geometric basis evaluation.
struct AsymmetricGeometry : Geometry {
    static constexpr bool asymmetric=true;
    // V32 stores one inverse squared support per unordered active pair.
    // Reject the whole directed projection (both rows in reverse) before
    // loading any of its 28 x 8 coefficients.
    template<int Channels>
    __device__ __forceinline__ float shell(int a,int b) const {
        return coeff[S*S*Channels*G1_NB+g1_sym_pair(a,b,S)];
    }
    template<int Channels>
    __device__ __forceinline__ bool in_shell(int a,int b,float rho) const {
        return shell_phase!=4 || rho*shell<Channels>(a,b)<1.f;
    }
    template<int Channels>
    __device__ __forceinline__ void radial(int a,int b,float rho,float* value,float* slope,
                                           float* reverse=nullptr,float* reverse_slope=nullptr) const {
        float phi[G1_NB],dphi[G1_NB];
        // Both directed filters share the phase of the unordered pair.
        const float phase=shell_phase>=2 ? shell<Channels>(a,b) : shell_phase ? 1.f+warp : 0.f;
        eval_cheb_basis(rho,inv_rc,shell_phase==4 ? phase : inv_rc2,basis_r2,
                        shell_phase==3 ? phase : warp,phi,dphi,cutoff_order,shell_phase>=3 ? 0.f : phase);
        project<Channels>(a*S+b,phi,dphi,value,slope);
        if (reverse) project<Channels>(b*S+a,phi,dphi,reverse,reverse_slope);
    }
};

template<int Kind> struct WideGeometry : AsymmetricGeometry { static constexpr int kind=Kind; };

// Both directions share a stencil. No per-edge interpolation cache.
template<int Live, int Kind=3> struct SplineGeometry : WideGeometry<Kind> {
    using WideGeometry<Kind>::coeff;
    using WideGeometry<Kind>::S;
    using WideGeometry<Kind>::warp;
    template<int Channels>
    __device__ __forceinline__ float support(int a,int b) const {
        return coeff[S*S*Channels*G1_SPLINE+g1_sym_pair(a,b,S)];
    }
    template<int Channels>
    __device__ __forceinline__ bool in_shell(int a,int b,float rho) const {
        return rho*support<Channels>(a,b)<1.f;
    }
    template<int Channels>
    __device__ __forceinline__ void radial(int a,int b,float rho,float* value,float* slope,
                                           float* reverse=nullptr,float* reverse_slope=nullptr) const {
        float phi[Live],dphi[Live];
        int first=eval_spline_basis<Live>(rho,support<Channels>(a,b),warp,phi,dphi);
        auto apply=[&](int row,float* dst,float* dr) {
            const float* p=coeff+row*Channels*G1_SPLINE+first;
            #pragma unroll
            for (int r=0;r<Channels;++r) {
                float v=0,d=0;
                #pragma unroll
                for (int k=0;k<Live;++k) {
                    const float w=p[r*G1_SPLINE+k];
                    v=fmaf(w,phi[k],v);
                    d=fmaf(w,dphi[k],d);
                }
                dst[r]=v; dr[r]=d;
            }
        };
        apply(a*S+b,value,slope);
        if (reverse) apply(b*S+a,reverse,reverse_slope);
    }
};

struct OrderedGeometry : Geometry {
    static constexpr bool ordered=true;
    const float* weights;
    __device__ __forceinline__ float weight(int i,int j,int r) const {
        return weights[(i*S+j)*EdgeS1B::RTOT+r];
    }
};

#include "message.cuh"
#include "relay.cuh"
#include "site_joint.cuh"
#include "angular.cuh"
#include "radial.cuh"
#include "ilmlip_zbl_math.cuh"

// Native neighbor list uses receiver-minus-sender shifts. Form the opposite
// displacement in double (also for periodic images) before rounding to FP32.
__device__ __forceinline__ double edge_r2(const loup::CellMat64& cell, const int* shifts,
        const double* pos, int e, int i, int j, double* d) {
    #pragma unroll
    for (int k=0; k<3; ++k) {
        double shift = shifts[e*3]*cell.c[k] + shifts[e*3+1]*cell.c[k+3] + shifts[e*3+2]*cell.c[k+6];
        d[k] = (pos[j*3+k] - pos[i*3+k]) - shift;
    }
    return d[0]*d[0] + d[1]*d[1] + d[2]*d[2];
}

// ZBL: Ziegler, Biersack & Littmark (1985). The directed energy already
// includes 1/2; the receiver force does not. W = dE/d(strain).
__global__ void geometry_core(int N, loup::CellMat64 cell, const int* row, const uint32_t* col,
        const int* shifts, const double* pos, Geometry g, const ZblPair* core, int mode,
        double* energy, double* forces, double* W, double* min_r2, float* packed=nullptr) {
    int i = (blockIdx.x*blockDim.x + threadIdx.x)/32, lane = threadIdx.x & 31;
    if (i >= N) return;
    double E=0, F[3]={}, w[6]={}, nearest=1e300;
    for (int e = row[i]+lane; e < row[i+1]; e += 32) {
        int j = col[e];
        double d[3];
        double r2 = edge_r2(cell,shifts,pos,e,i,j,d);
        nearest = fmin(nearest,r2);
        if (packed) for (int k=0;k<3;++k) packed[3*e+k]=float(d[k]);
        else g.vec[e] = make_float4(d[0],d[1],d[2],0);
        if (!core) continue;
        const ZblPair& p = core[g1_sym_pair(g.species[i],g.species[j],g.S)];
        if (r2 >= p.rs*p.rs) continue;
        double r = sqrt(r2), v, dv;
        if (mode == 2) eval_shifted_zbl(p,r,v,dv);
        else if (mode == 3) eval_mirap_zbl(p,r,v,dv);
        else if (mode == 4) eval_facto_zbl(p,r,v,dv);
        else {
            v = eval_zbl_pair_val_d(r,p.rs,p.zz,p.au);
            dv = eval_zbl_pair_deriv_d(r,p.rs,p.zz,p.au);
        }
        E += v;
        double t = dv/r;
        #pragma unroll
        for (int k=0; k<3; ++k) { F[k] += 2*t*d[k]; w[k] += t*d[k]*d[k]; }
        w[3]+=t*d[0]*d[1]; w[4]+=t*d[0]*d[2]; w[5]+=t*d[1]*d[2];
    }
    for (int off=16; off; off/=2) {
        E += __shfl_down_sync(0xffffffff,E,off);
        nearest = fmin(nearest,__shfl_down_sync(0xffffffff,nearest,off));
        #pragma unroll
        for (int k=0; k<3; ++k) F[k]+=__shfl_down_sync(0xffffffff,F[k],off);
        #pragma unroll
        for (int k=0; k<6; ++k) w[k]+=__shfl_down_sync(0xffffffff,w[k],off);
    }
    if (!lane) {
        min_r2[i]=nearest;
        for (int k=0;k<3;++k) forces[i*3+k]=F[k];
        if (packed) {
            energy[i]=E;
            for (int k=0;k<6;++k) W[k*N+i]=w[k];
        } else if (core) {
            atomicAdd(energy,E);
            for (int k=0;k<6;++k) atomicAdd(W+k,w[k]);
        }
    }
}

__global__ void finish_force(int N, const float* e1, const float* e2, const float4* f1, const float4* f2,
                             double e0, double* energy, double* forces) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    double E = 0;
    if (i < N) {
        const float4 second = f2 ? f2[i] : float4{};
        E = double(e1[i]) + (e2 ? e2[i] : 0.f);
        forces[3*i]   += double(f1[i].x)+second.x;
        forces[3*i+1] += double(f1[i].y)+second.y;
        forces[3*i+2] += double(f1[i].z)+second.z;
    }
    for (int off=16;off;off/=2) E += __shfl_down_sync(0xffffffff,E,off);
    if (!(i&31)) atomicAdd(energy, E + (i == 0 ? e0 : 0));
}

// V48: reduce core + learned energy and strain in a fixed order. Global
// FP64 atomics changed the last printed NVE digit between graph and eager.
__global__ void finish_facto(int n,const double* local,double e0,double* energy,double* W) {
    const int k=threadIdx.x/32,lane=threadIdx.x%32;
    double sum=0;
    for (int i=lane;i<n;i+=32) sum+=local[k*n+i];
    for (int off=16;off;off/=2) sum+=__shfl_down_sync(0xffffffff,sum,off);
    if (!lane) {
        if (!k) *energy=sum+e0;
        else W[k-1]=sum;
    }
}

struct Potential {
    LoupFConfig c;
    int N, S;
    double e0 = 0;
    float2 axial{};
    Device<int> species, active, index, heads;
    Device<float> params, coeff1, coeff2, env, grad, x, b, w, wbar, ones, e1, e2;
    Device<float> bank_in, bank_transpose;
    Device<float> directed;
    Device<char> site;
    Device<site_joint::State<float>> joint;
    Device<angular::State<float>> angular_state;
    Device<float> ace_products;
    Device<float> mirap_stats, mirap_merged;
    loup_f::facto::Engine<float> facto;
    loup_f::f4::Engine<float> cavity;
    Device<float4> f1, f2, vec;
    Device<ZblPair> core;
    Device<double> energy, forces, W, min_r2, facto_local;

    Potential(const Checkpoint& ck, const Frame& fr) : c(ck.cfg), N(fr.n) {
        const auto& P = ck.dE; // EMA, not live parameters
        constexpr int H=SiteShape<4>::H;
        const int pitch=std::max(H,c.D_in1);
        const int J=c.H_exp;
        const bool warp_site_enabled=warp_site_shape(c);
        if(c.site_joint) {
            require(warp_site_enabled && c.valid_site_joint(),"unsupported site joint");
            joint.reserve(N);
            if(c.ace_backbone)ace_products.reserve(size_t(N)*c.ace_scratch());
        }
        if(c.angular_transport) {
            require(warp_site_enabled && c.valid_angular(),"unsupported angular transport");
            angular_state.reserve(size_t(N)*angular::K);
        }
        const int offset=site_reverse_offset(c.off.total);
        std::vector<float> p;
        const bool fold=c.overlap_bank || c.site_rank;
        const int experts=offset+(fold ? 0 : c.w1_width()*pitch);
        p.reserve(warp_site_enabled ? experts+c.S*H*J : c.off.total);
        p.assign(P.begin(), P.end());
        for (float v : p) require(std::isfinite(v), "EMA overflows FP32");
        if (warp_site_enabled) {
            // In the input adjoint, adjacent lanes own adjacent inputs. Pack once,
            // not per force evaluation; keep the FP32 values and dot-product order.
            p.resize(experts+c.S*H*J);
            for (int s=0;s<(fold ? 0 : c.private_width ? c.S : 1);++s)
                for (int h=(s ? H-c.private_width : 0);h<H;++h)
                    for (int k=0;k<c.D_in1;++k)
                        p[offset+(h+s*c.private_width)*pitch+k]=p[c.off.W1+c.w1_index(s,k,h)];
            for (int s=0;s<c.S;++s)
                for (int j=0;j<J;++j)
                    for (int h=0;h<H;++h)
                        p[experts+(s*J+j)*H+h]=p[c.off.W_exp+(s*H+h)*J+j];
            dispatch_site_tape<float>(c,nullptr,[&](auto* t) { site.reserve(size_t(N)*sizeof(*t)); });
        }
        params.upload(p);
        // Both the one-bin gather and the sorted multi-bin builder consume
        // the identity permutation and the species used for core lookup.
        std::vector<int> order(N);
        std::iota(order.begin(),order.end(),0);
        index.upload(order);
        if (c.facto_s || c.f4) {
            S=c.S;
            active.upload(fr.sp);
            heads.upload({fr.head_id});
            for (int a:fr.sp) e0+=ck.vocab.e0[fr.head_id*S+a];
            core.upload(ZblTable(4,ck.vocab).pairs);
            facto_local.reserve(size_t(7)*N);
            energy.reserve(1); forces.reserve(3*N); W.reserve(6); min_r2.reserve(N);
            if (c.f4) {
                cavity.init(ck.vocab,c.f4);
                cavity.freeze(params.p);
            } else {
                facto.init(ck.vocab);
                facto.freeze(params.p);
            }
            return;
        }
        if (c.mirap()) {
            // S3-S5 and S15 (Wu et al., arXiv:2612.16718): specialize to
            // this immutable composition once, before graph capture.
            S=c.S;
            active.upload(fr.sp);
            heads.upload({fr.head_id});
            for (int a:fr.sp) e0+=ck.vocab.e0[fr.head_id*S+a];
            core.upload(ZblTable(3,ck.vocab).pairs);
            mirap_stats.upload(std::vector<float>(ck.vocab.mirap_stats.begin(),ck.vocab.mirap_stats.end()));
            env.reserve(size_t(N)*c.M1); grad.reserve(size_t(N)*c.M1); x.reserve(size_t(N)*c.D_in1);
            e1.reserve(N); f1.reserve(N);
            energy.reserve(1); forces.reserve(3*N); W.reserve(6); min_r2.reserve(N);
            mirap::dispatch(c.mirap_m,[&](auto tier) {
                constexpr bool M=decltype(tier)::value;
                const mirap::Layout layout(S,c.n_heads,M);
                mirap_merged.reserve(mirap::fitting::merged_size<M>);
                coeff1.reserve(S*mirap::Tier<M>::coeffs);
                mirap::compile_moments<false,float,M>(S,params.p,nullptr,coeff1.p,nullptr);
                mirap::prepare_fixed<float,M>(N,S,c.n_heads,active.p,params.p+layout.fit,mirap_merged.p);
            });
            CUDA_CHECK_THROW(cudaGetLastError());
            return;
        }
        // Both the warp sites and FP32 check oracle bypass model.init().
        upload_gaunt_tables(warp_site_enabled ? c.K1 : 0,c.extra_gaunt,c.s1_kind);
        if (c.pair_energy()) {
            loup_f_g1::B2PTm<float> tm;
            unpack_theta_tm(14,p.data()+c.off.theta_tm,tm);
            axial = c.axial_weights(p.data());
            static_assert(sizeof(tm)==sizeof(loup_f::B2PParamsF32));
            CUDA_CHECK_THROW(cudaMemcpyToSymbol(loup_f::d_b2p_P,&tm,sizeof(tm)));
            if (c.joint_size())
                CUDA_CHECK_THROW(cudaMemcpyToSymbol(loup_f::d_b2p_joint,p.data()+c.joint_offset(),
                                                     c.joint_size()*sizeof(float)));
        }
        std::vector<int> ids, compact(N), map(c.S,-1);
        for (int i=0;i<N;++i) {
            int a=fr.sp[i];
            if (map[a]<0) { map[a]=int(ids.size()); ids.push_back(a); }
            compact[i]=map[a];
            e0+=ck.vocab.e0[fr.head_id*c.S+a];
        }
        S=int(ids.size());
        if (warp_site_enabled && fold) {
            // Compile the actual elemental contraction once. The S1-D
            // transpose has 80 columns, not the 64 of the original bank.
            std::vector<float> in(S*c.D_in1*H), tr(S*H*pitch);
            for (int a=0;a<S;++a)
                for (int k=0;k<c.D_in1;++k)
                    for (int h=0;h<H;++h)
                        in[(a*c.D_in1+k)*H+h]=tr[(a*H+h)*pitch+k]=c.site_weight(p.data(),ids[a],k,h);
            bank_in.upload(in);
            bank_transpose.upload(tr);
        }
        active.upload(compact); species.upload(fr.sp);
        heads.upload(std::vector<int>(N,fr.head_id)); ones.upload(std::vector<float>(N,1));
        loup_f::S1DualConst sc{};
        sc.n_sp=S; sc.rc1_2=float(c.rc1*c.rc1);
        for (int a=0;a<S;++a) {
            sc.sp_lmax[a]=c.sp_lmax[ids[a]];
            sc.ez[a][0]=(c.ordered || c.asymmetric_mix()) ? 1.f : p[c.off.ez+ids[a]];
        }
        CUDA_CHECK_THROW(cudaMemcpyToSymbol(loup_f::d_S1C,&sc,sizeof(sc)));
        int pairs=S*(S+1)/2;
        std::vector<ZblPair> z(c.zbl_on ? pairs : 0);
        const bool asymmetric=c.asymmetric_mix();
        const int stride=c.radial_width();
        const int channels1=(asymmetric ? S*S : pairs)*c.RTOT*stride;
        const int channels2=c.p_dim ? pairs*c.filters2()*G1_NB : 0;
        std::vector<float> r1(channels1+(c.shell_phase>=2 ? pairs : 0)),r2(channels2*(1+c.split_transport()));
        for (int a=0;a<S;++a) for (int j=asymmetric ? 0 : a;j<S;++j) {
            int pid=g1_sym_pair(ids[a],ids[j],c.S), local=g1_sym_pair(a,j,S);
            int row=asymmetric ? a*S+j : local;
            // Fold chemical factors into the analytic coefficients.
            for (int r=0;r<c.RTOT;++r) for (int k=0;k<stride;++k) {
                double y=0;
                if (!c.s1_regime) y=P[c.off.W_rad1+(pid*c.RTOT+r)*G1_NB+k];
                else for (int u=0;u<G1_N_BASIS1;++u)
                    y+=c.radial_mix(P.data(),ids[a],ids[j],r*G1_N_BASIS1+u)*
                       P[c.off.G_pair1+pid*G1_N_BASIS1+u]*P[c.off.W_basis1+u*stride+k];
                if (asymmetric) {
                    // V23 frees each active ordered filter in the physical
                    // eight-coefficient basis. No extra per-neighbor reads.
                    if (c.free_pairs())
                        y+=c.pair_scale*P[c.pair_offset(ids[a],ids[j])+r*G1_NB+k];
                    y*=P[c.off.ez+ids[j]];
                    if (c.ordered) y*=c.order_gain(P.data(),ids[a],ids[j],r,fr.head_id);
                }
                r1[(row*c.RTOT+r)*stride+k]=float(y);
            }
            if (j<a) continue;
            if (c.shell_phase==4) {
                double rc=c.s1_radius(ids[a],ids[j]);
                r1[channels1+local]=float(1./(rc*rc));
            } else if (c.shell_phase>=2)
                r1[channels1+local]=shell_parameter(c.shell_phase,c.warp1,kCovRad[c.sp_z[ids[a]]],kCovRad[c.sp_z[ids[j]]]);
            if (c.zbl_on) {
                z[local]=make_zbl_pair(c.sp_z[ids[a]],c.sp_z[ids[j]],c.zbl_on);
                require(z[local].rs<=std::max(c.rc1,c.rc2),"checkpoint cutoff truncates ZBL");
            }
            // V33 compiles an independent table for the two message gathers.
            // Keep each table contiguous; no selector or extra loads per edge.
            for (int bank=0;bank<1+c.split_transport() && c.p_dim;++bank) {
                const double* weights=P.data()+bank*c.transport_shift();
                for (int r=0;r<c.filters2();++r) for (int k=0;k<G1_NB;++k)
                    r2[bank*channels2+(local*c.filters2()+r)*G1_NB+k]=c.s1_regime ?
                        c.second_basis(weights,ids[a],ids[j],r*G1_NB+k)*weights[c.off.G_pair2+pid*c.filters2()+r]
                        : weights[c.off.W_rad2+(pid*4+r)*G1_NB+k];
            }
        }
        if (c.ordered && !asymmetric) {
            // Fold sender identity and the low-rank directional modulation
            // once, only for active ordered pairs. No division at zero gates.
            std::vector<float> gains(S*S*c.RTOT);
            for (int a=0;a<S;++a) for (int b=0;b<S;++b)
                for (int r=0;r<c.RTOT;++r)
                    gains[(a*S+b)*c.RTOT+r]=float(P[c.off.ez+ids[b]]*c.order_gain(P.data(),ids[a],ids[b],r,fr.head_id));
            directed.upload(gains);
        }
        coeff1.upload(r1);
        if (c.p_dim) {
            coeff2.upload(r2);
            x.reserve(size_t(N)*16); b.reserve(size_t(N)*16); w.reserve(N); wbar.reserve(N);
            e2.reserve(N); f2.reserve(N);
        }
        if (c.zbl_on) core.upload(z);
        env.reserve(size_t(N)*c.M1); grad.reserve(size_t(N)*c.M1);
        e1.reserve(N); f1.reserve(N);
        energy.reserve(1); forces.reserve(3*N); W.reserve(6); min_r2.reserve(N);
    }

    // Keep the primal tape across the reciprocal pair pass. Null parameter
    // gradients select the input-only reverse; every launch is on the capture stream.
    template<bool Reverse, class T, int J>
    void warp_site(cudaStream_t st, SiteTape<float,T,J>* t,Geometry g,const int* row,const uint32_t* col) {
        const int groups=(N+3)/4;
        constexpr size_t features=4*(2*T::P+T::D)*sizeof(float);
        const size_t packet=4*c.packet_scratch()*sizeof(float);
        auto refine_site = [&] {
            if constexpr (std::is_same_v<T,SiteD>) {
                if(!c.site_joint)return;
                const float* p=params.p+c.site_joint_offset();
                if constexpr (!Reverse)
                    ace::run<false,float,SiteTape<float,T,J>,float>(c,N,species.p,params.p,g.env,nullptr,
                                                                    t,ace_products.p,nullptr,st);
                if constexpr (Reverse)
                    site_joint::feedback<true><<<groups,128,0,st>>>(N,p,t,joint.p,(float*)nullptr);
                else
                    site_joint::project<false><<<groups,128,0,st>>>(N,p,t,joint.p,(float*)nullptr,(float*)nullptr,c);
                k_site_joint_md<Reverse><<<groups,128,0,st>>>(N,row,col,g,joint.p,forces.p,W.p);
                if constexpr (Reverse)
                    site_joint::project<true><<<groups,128,0,st>>>(N,p,t,joint.p,(float*)nullptr,(float*)nullptr,c);
                else
                    site_joint::feedback<false><<<groups,128,0,st>>>(N,p,t,joint.p,(float*)nullptr);
            }
        };
        auto dense = [&](auto width) {
            k_g1_site_dense<float,Reverse,T,Reverse,decltype(width)::value><<<groups,128,0,st>>>(
                c,N,species.p,index.p,params.p,t,Reverse ? ones.p : nullptr,nullptr);
        };
        auto launch_dense = [&] {
            if constexpr (T::rank_eligible && J==16) {
                if (c.overlap_bank || c.site_rank) {
                    k_g1_site_dense<float,Reverse,T,Reverse,0,false,true><<<groups,128,0,st>>>(
                        c,N,species.p,index.p,params.p,t,Reverse ? ones.p : nullptr,nullptr,
                        active.p, Reverse ? bank_transpose.p : bank_in.p);
                    return;
                }
                if constexpr (T::bank_eligible)
                    if (c.private_width) return dense(std::integral_constant<int,16>{});
            }
            dense(std::integral_constant<int,0>{});
        };
        if constexpr (!Reverse) {
            k_g1_site_features<float,false><<<groups,128,features,st>>>(
                c,N,species.p,params.p,env.p,t,nullptr,false,nullptr,nullptr);
            refine_site();
            launch_dense();
            k_g1_site_packet<float,false><<<groups,128,packet,st>>>(
                c,N,species.p,index.p,heads.p,params.p,env.p,t,x.p,w.p,e1.p,nullptr,nullptr,nullptr,nullptr);
        } else {
            k_g1_site_packet<float,true><<<groups,128,packet,st>>>(
                c,N,species.p,index.p,heads.p,params.p,env.p,t,x.p,w.p,nullptr,b.p,wbar.p,ones.p,nullptr);
            launch_dense();
            refine_site();
            k_g1_site_features<float,true><<<groups,128,features,st>>>(
                c,N,species.p,params.p,env.p,t,nullptr,false,grad.p,nullptr);
            if constexpr (std::is_same_v<T,SiteD>)
                ace::run<true,float,SiteTape<float,T,J>,float>(c,N,species.p,params.p,g.env,g.grad,
                                                               t,ace_products.p,nullptr,st);
        }
    }

    void record(cudaStream_t st, loup::CellMat64 cell, const double* pos,
                const int* row, const uint32_t* col, const int* shifts) {
        const int blocks=(N+127)/128, groups=(N+3)/4;
        auto geometry = [&](double rc,double warp,const float* coeff) {
            return Geometry{active.p,vec.p,env.p,grad.p,coeff,S,c.basis_r2,c.cutoff_order,
                            float(1/rc),float(1/(rc*rc)),float(warp)};
        };
        Geometry g1=geometry(c.rc1,c.warp1,coeff1.p),g2=geometry(c.rc2,c.warp2,coeff2.p);
        g1.shell_phase=c.shell_phase;
        if (c.facto_s || c.f4) {
            double* local=facto_local.p;
            geometry_core<<<groups,128,0,st>>>(N,cell,row,col,shifts,pos,g1,core.p,c.zbl_on,local,forces.p,local+N,min_r2.p,
                                               c.f4?cavity.disp:facto.disp.v);
            if (c.f4) cavity.md(active.p,heads.p,params.p,local,forces.p,local+N,st);
            else facto.run<false,double,true>(active.p,nullptr,heads.p,params.p,nullptr,nullptr,local,forces.p,local+N,true,st);
            finish_facto<<<1,7*32,0,st>>>(N,local,e0,energy.p,W.p);
            CUDA_CHECK_THROW(cudaGetLastError());
            return;
        }
        if (c.mirap()) {
            energy.zero(1,st); W.zero(6,st);
            geometry_core<<<groups,128,0,st>>>(N,cell,row,col,shifts,pos,g1,core.p,c.zbl_on,energy.p,forces.p,W.p,min_r2.p);
            mirap::dispatch(c.mirap_m,[&](auto tier) {
                constexpr bool M=decltype(tier)::value;
                const mirap::Layout layout(S,c.n_heads,M);
                mirap::moments_md<false,M>(N,active.p,row,col,vec.p,coeff1.p,env.p,nullptr,nullptr,nullptr,st);
                mirap::descriptor<false,float,float,M>(N,params.p+layout.desc,env.p,nullptr,x.p,nullptr,st);
                mirap::fit<true,float,float,M>(N,1,S,c.n_heads,active.p,nullptr,heads.p,nullptr,
                    params.p+layout.fit,mirap_stats.p,x.p,e1.p,nullptr,nullptr,mirap_merged.p,nullptr,st);
                mirap::descriptor<true,float,float,M>(N,params.p+layout.desc,env.p,grad.p,x.p,nullptr,st);
                mirap::moments_md<true,M>(N,active.p,row,col,vec.p,coeff1.p,env.p,grad.p,f1.p,W.p,st);
            });
            finish_force<<<blocks,128,0,st>>>(N,e1.p,nullptr,f1.p,nullptr,e0,energy.p,forces.p);
            CUDA_CHECK_THROW(cudaGetLastError());
            return;
        }
        energy.zero(1,st); W.zero(6,st); e1.zero(N,st);
        geometry_core<<<groups,128,0,st>>>(N,cell,row,col,shifts,pos,g1,core.p,c.zbl_on,energy.p,forces.p,W.p,min_r2.p);
        auto forward=[&](auto geom) {
            constexpr int kind=decltype(geom)::kind;
            loup_f::k_s1_dual_fwd<kind,0><<<groups,64,0,st>>>(N,row,col,nullptr,nullptr,nullptr,nullptr,nullptr,
                                                              nullptr,nullptr,nullptr,nullptr,geom);
        };
        auto first_stage=[&](auto launch) {
            if (c.s1_kind==5) {
                if (c.spline_degree==5) launch(SplineGeometry<6,5>{{{g1}}});
                else launch(SplineGeometry<4,5>{{{g1}}});
            } else if (c.spline_degree==5) launch(SplineGeometry<6>{{{g1}}});
            else if (c.spline_knots) launch(SplineGeometry<4>{{{g1}}});
            else if (c.s1_kind==4) launch(WideGeometry<4>{{g1}});
            else if (c.s1_kind==3) launch(WideGeometry<3>{{g1}});
            else if (c.asymmetric_mix()) launch(AsymmetricGeometry{g1});
            else if (c.ordered) launch(OrderedGeometry{g1,directed.p});
            else launch(g1);
        };
        first_stage(forward);
        auto relay=[&](auto back){
            if (!c.relay) return;
            auto run=[&](auto polar) {
                k_relay_md<decltype(back)::value,decltype(polar)::value><<<groups,128,0,st>>>(
                    N,row,col,g1,species.p,params.p+c.relay_offset(0),forces.p,W.p);
            };
            if (c.relay==2) run(std::true_type{}); else run(std::false_type{});
        };
        relay(std::false_type{});
        pooled<false,float,float>(c,N,species.p,params.p,env.p,nullptr,nullptr,st);
        compact<false,float,float>(c,N,species.p,params.p,env.p,nullptr,nullptr,st);
        angular_md<false>(c,N,row,col,g1,species.p,params.p,angular_state.p,nullptr,forces.p,W.p,st);
        // Identity frame indices give one scaled site energy per atom without
        // an FP32 total-energy reduction. The site reverse reads the same ones.
        if (!site.p)
            k_g1_s1_atom_fwd<float><<<blocks,128,0,st>>>(c,N,species.p,index.p,heads.p,params.p,
                                                          env.p,nullptr,nullptr,x.p,w.p,e1.p);
        else dispatch_site_tape<float>(c,site.p,[&](auto* t) { warp_site<false>(st,t,g1,row,col); });
        if (c.field_energy()) {
            // One gather and its transpose, with the entire nonlinear
            // energy and packet pullback between them. No pair-energy pass.
            auto gather=[&](auto back) {
                message_gather<decltype(back)::value,true,true><<<groups,128,0,st>>>(
                    N,c.message_pass,g2,row,col,species.p,nullptr,x.p,nullptr,grad.p,
                    nullptr,b.p,nullptr,f2.p,W.p);
            };
            gather(std::false_type{});
            field_sites<true,true,float,float>(st,N,species.p,nullptr,params.p+c.message_offset(),
                params.p+c.off.theta_tm,x.p,w.p,grad.p,nullptr,e2.p,b.p,wbar.p,nullptr,nullptr);
            gather(std::true_type{});
        } else if (c.radial_bank()) {
            // No reciprocal pair term. Stage-1 reverse will overwrite grad.
            const float* theta=params.p+c.off.theta_tm;
            auto convolve=[&](auto mode) {
                constexpr bool C=decltype(mode)::value>=7, A=decltype(mode)::value==8;
                auto gather=[&](auto reverse) {
                    radial_gather<decltype(reverse)::value,C,A><<<groups,128,0,st>>>(
                        N,g2,row,col,theta,x.p,grad.p,b.p,f2.p,W.p);
                };
                gather(std::false_type{});
                radial_sites<C,A><<<blocks,128,0,st>>>(N,species.p,theta,C?params.p+c.message_offset():nullptr,
                    x.p,w.p,grad.p,e2.p,b.p,wbar.p);
                gather(std::true_type{});
            };
            if (c.message_pass==8) convolve(std::integral_constant<int,8>{});
            else if (c.message_pass==7) convolve(std::integral_constant<int,7>{});
            else convolve(std::integral_constant<int,6>{});
        } else if (c.p_dim) {
            // Borrow grad until the site pullback: 14*N message sums + 16*N
            // updated packets. Keep the original x for the sender gradients.
            Geometry transport=g2;
            if (c.split_transport()) transport.coeff+=(S*(S+1)/2)*4*G1_NB;
            auto gather = [&](auto reverse, auto tensor) {
                message_gather<decltype(reverse)::value,decltype(tensor)::value><<<groups,128,0,st>>>(
                    N,c.message_pass,transport,row,col,species.p,params.p+c.message_offset(),
                    x.p,w.p,grad.p,e2.p,b.p,wbar.p,f2.p,W.p);
            };
            float* packet=x.p;
            if (c.tensor_transport()) {
                gather(std::false_type{},std::true_type{});
                if (c.adaptive_transport())
                    cross_packet<false,float,float>(st,N,species.p,params.p+c.message_offset(),
                                                    x.p,grad.p,nullptr,nullptr);
                packet=grad.p+16*N; // preserve float4 alignment for odd N
            }
            auto stage2 = [&](auto mode) {
                loup_f::dispatch_pair_context(c.pair_kernel(),[&](auto context) {
                    loup_f::k_b2p_simt<14,decltype(mode)::value,false,8,true,Geometry,decltype(context)::value>
                        <<<(N+31)/32,256,0,st>>>(N,S,float(c.rc2),0,row,col,nullptr,nullptr,nullptr,nullptr,
                                                 packet,w.p,e2.p,f2.p,b.p,wbar.p,W.p,g2,axial);
                });
            };
            if (c.sw_mode==SW_ARITH) stage2(std::integral_constant<int,loup_f::B2P_SW_ARITH>{});
            else stage2(std::integral_constant<int,loup_f::B2P_SW_PROD>{});
            if (c.tensor_transport()) {
                if (c.adaptive_transport())
                    cross_packet<true,float,float>(st,N,species.p,params.p+c.message_offset(),
                                                   x.p,grad.p,b.p,nullptr);
                else
                    k_tensor_mix<true,float,float><<<blocks,128,0,st>>>(N,species.p,params.p+c.message_offset(),
                                                                       x.p,grad.p,b.p,nullptr);
                gather(std::true_type{},std::true_type{});
            } else if (c.message_pass) {
                gather(std::false_type{},std::false_type{});
                gather(std::true_type{},std::false_type{});
            }
        }
        if (!site.p)
            k_g1_s1_atom_bwd<float><<<blocks,128,0,st>>>(c,N,species.p,index.p,heads.p,params.p,env.p,
                                                          ones.p,b.p,wbar.p,grad.p,nullptr);
        else dispatch_site_tape<float>(c,site.p,[&](auto* t) { warp_site<true>(st,t,g1,row,col); });
        // The packet adjoint (16*N) is dead after site reverse. Reuse
        // 6*2*N floats for deterministic angular strain reduction.
        angular_md<true>(c,N,row,col,g1,species.p,params.p,angular_state.p,b.p,forces.p,W.p,st);
        compact<true,float,float>(c,N,species.p,params.p,env.p,grad.p,nullptr,st);
        pooled<true,float,float>(c,N,species.p,params.p,env.p,grad.p,nullptr,st);
        relay(std::true_type{});
        auto reverse=[&](auto geom) {
            constexpr int kind=decltype(geom)::kind;
            loup_f::k_s1_dual_bwd<kind,0,true><<<groups,64,0,st>>>(N,row,col,nullptr,nullptr,nullptr,nullptr,nullptr,
                                                                   nullptr,nullptr,f1.p,W.p,geom);
        };
        first_stage(reverse);
        finish_force<<<blocks,128,0,st>>>(N,e1.p,e2.p,f1.p,f2.p,e0,energy.p,forces.p);
        CUDA_CHECK_THROW(cudaGetLastError());
    }
};
} // namespace md
