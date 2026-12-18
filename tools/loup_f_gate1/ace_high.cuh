#pragma once
// V45. High-degree site contractions in the native real harmonic basis.
// ACE: Drautz, Phys. Rev. B 99, 014104 (2019), doi:10.1103/PhysRevB.99.014104.
// Cartesian STF products: Applequist, J. Phys. A 22, 4303 (1989), and
// Batatia et al., MACE, arXiv:2206.07697, for equivariant intermediates.
// Included after ace.cuh inside loup_f_g1. No geometry pass or edge tape.
namespace ace_high {
using L=EdgeS1D;
constexpr int K=8, width=34, features=8;
static_assert(L::R0==10 && L::R1==6 && L::R2==6 && L::R3==4 && L::R4==2);

// E_i are the five orthonormal matrices of q_apply. To reproduce the two
// higher STF bases, homogenize eval_sh{3,4}_num with r^2=x^2+y^2+z^2,
// divide each polynomial by sqrt(35/2) or sqrt(315/8) respectively, then
// divide each monomial coefficient by its multinomial multiplicity. Call
// the resulting unit tensors O_i and H_i. The lists below are their sparse
// Cartesian contractions, rounded once from signed square roots of rational
// numbers. Static indices avoid runtime incidence tables and indirect loads.
// Each list drives both the value and the transpose (including repetitions).

// E_i[ab] O_k[abc] x[c]. SH3 uses y, not z, as its polar axis.
template<bool Back,class T>
__host__ __device__ __forceinline__ void ox(const T* o,const T* x,T* t,T* dO,T* dx) {
    using R=typename ScalarOf<T>::type;
    auto add=[&](int i,int j,int k,R c) {
        if constexpr (Back) {
            T w=c*t[i];
            dO[k]+=w*x[j]; dx[j]+=w*o[k];
        } else t[i]+=c*o[k]*x[j];
    };
    constexpr R c0=R(0.35355339059327379), c1=R(0.63900965042269375);
    constexpr R c2=R(0.67082039324993692), c3=R(0.28867513459481287);
    constexpr R c4=R(0.45643546458763845), c5=R(0.61237243569579447);
    constexpr R c6=R(0.15811388300841897), c7=R(0.38729833462074170);
    constexpr R c8=R(0.50000000000000000), c9=R(0.47434164902525688);
    constexpr R c10=R(0.44721359549995793), c11=R(0.57735026918962573);
    constexpr R c12=R(0.73029674334022143), c13=R(0.18257418583505536);
    constexpr R c14=R(0.70710678118654757);
    add(0,0,0,-c0); add(0,0,2,-c1); add(0,1,3,-c2); add(0,1,5,-c3);
    add(0,2,4,-c4); add(0,2,6,-c0);
    add(1,0,0,c5); add(1,0,2,-c6); add(1,1,3,-c7); add(1,1,5,c8);
    add(1,2,4,-c9); add(1,2,6,c5);
    add(2,0,3,-c10); add(2,0,5,-c11); add(2,1,2,c12); add(2,2,1,c11);
    add(3,0,4,-c13); add(3,0,6,-c14); add(3,1,1,c11); add(3,2,0,c14);
    add(3,2,2,-c13);
    add(4,0,1,c11); add(4,1,4,c12); add(4,2,3,-c10); add(4,2,5,c11);
}

// E_i[ab] H_k[abcd] E_j[cd], upper triangle in i,j.
template<bool Back,class T>
__host__ __device__ __forceinline__ void hq(const T* h,const T* q,T* d,T* dh,T* dq) {
    using R=typename ScalarOf<T>::type;
    auto add=[&](int i,int j,int k,R c) {
        if constexpr (Back) {
            T g=d[i]*q[j];
            dq[j]+=c*h[k]*d[i];
            if(i!=j) { g+=d[j]*q[i]; dq[i]+=c*h[k]*d[j]; }
            dh[k]+=c*g;
        } else {
            d[i]+=c*h[k]*q[j];
            if(i!=j)d[j]+=c*h[k]*q[i];
        }
    };
    constexpr R c0=R(0.11952286093343936), c1=R(0.70710678118654757);
    constexpr R c2=R(0.46291004988627571), c3=R(0.18898223650461360);
    constexpr R c4=R(0.50000000000000000), c5=R(0.71713716560063612);
    constexpr R c6=R(0.65465367070797709), c7=R(0.47809144373375745);
    constexpr R c8=R(0.53452248382484879);
    add(0,0,0,c0); add(0,0,7,c1); add(0,1,3,c2); add(0,2,8,c1);
    add(0,3,1,-c3); add(0,3,5,c4); add(0,4,2,c3); add(0,4,6,c4);
    add(1,1,0,c5); add(1,2,4,c2); add(1,3,1,c6); add(1,4,2,c6);
    add(2,2,0,c0); add(2,2,7,-c1); add(2,3,2,-c3); add(2,3,6,c4);
    add(2,4,1,-c3); add(2,4,5,-c4);
    add(3,3,0,-c7); add(3,3,3,c8); add(3,4,4,c8);
    add(4,4,0,-c7); add(4,4,3,-c8);
}

// P_i = E_i[ab] (sqrt(75/28) O[acd] O[bcd] + 2 H[acde] H[bcde]).
// For an isotropic unit vector in n dimensions and trace-free symmetric A,
// E[(z^T A z)^2]=2 tr(A^2)/(n(n+2)). The unscaled sums over i give
// 4/45 (O) and 5/84 (H); both scaled contributions have mean square 5/21.
// The two lists store j<=k, with the factor of two applied here only.
template<bool Back,bool Octupole,class T>
__host__ __device__ __forceinline__ void square(const T* z,T* p,T* dz) {
    using R=typename ScalarOf<T>::type;
    auto add=[&](int i,int j,int k,R c) {
        if constexpr (Back) {
            T w=(R(2)*c)*p[i];
            dz[j]+=w*z[k];
            if(j!=k)dz[k]+=w*z[j];
        } else p[i]+=(j==k ? c : R(2)*c)*z[j]*z[k];
    };
    if constexpr (Octupole) {
        constexpr R c0=R(0.57863756235784469), c1=R(0.14940357616679920);
        constexpr R c2=R(0.11572751247156893), c3=R(0.46291004988627571);
        constexpr R c4=R(0.29880715233359839), c5=R(0.33407655239053047);
        constexpr R c6=R(0.25877458475338283), c7=R(0.60133779430295486);
        constexpr R c8=R(0.26726124191242440), c9=R(0.51754916950676566);
        constexpr R c10=R(0.20044593143431830), c11=R(0.47245559126153402);
        constexpr R c12=R(0.36596252735569995), c13=R(0.18898223650461360);
        constexpr R c14=R(0.59761430466719678);
        add(0,0,0,c0); add(0,0,2,c1); add(0,2,2,-c2); add(0,3,3,-c3);
        add(0,3,5,c4); add(0,4,4,-c0); add(0,4,6,c1); add(0,6,6,c0);
        add(1,0,0,c5); add(1,0,2,-c6); add(1,2,2,-c7); add(1,3,3,-c8);
        add(1,3,5,-c9); add(1,4,4,c10); add(1,4,6,-c6); add(1,6,6,c5);
        add(2,0,5,c11); add(2,1,4,c12); add(2,1,6,-c11); add(2,2,3,c13);
        add(2,2,5,-c12);
        add(3,0,4,-c4); add(3,1,3,-c14); add(3,2,4,c3); add(3,2,6,c4);
        add(4,0,1,c11); add(4,1,2,c12); add(4,3,4,c13); add(4,4,5,c12);
        add(4,5,6,c11);
    } else {
        constexpr R c0=R(0.67763092717893847), c1=R(0.50507627227610541);
        constexpr R c2=R(0.40089186286863659), c3=R(0.26726124191242440);
        constexpr R c4=R(0.58321184351980426), c5=R(0.49573006699183364);
        constexpr R c6=R(0.23328473740792172), c7=R(0.20412414523193151);
        constexpr R c8=R(0.81649658092772603), c9=R(0.15971914124998499);
        constexpr R c10=R(0.32142857142857145), c11=R(0.47245559126153402);
        constexpr R c12=R(0.50000000000000000);
        add(0,0,3,-c0); add(0,1,1,c1); add(0,1,5,-c2); add(0,2,2,-c1);
        add(0,2,6,-c2); add(0,3,7,-c3); add(0,4,8,-c3);
        add(1,0,0,c4); add(1,1,1,c5); add(1,2,2,c5); add(1,3,3,c6);
        add(1,4,4,c6); add(1,5,5,-c7); add(1,6,6,-c7); add(1,7,7,-c8);
        add(1,8,8,-c8);
        add(2,0,4,-c0); add(2,1,2,c1); add(2,1,6,-c2); add(2,2,5,c2);
        add(2,3,8,-c3); add(2,4,7,c3);
        add(3,0,1,c9); add(3,1,3,c10); add(3,2,4,c10); add(3,3,5,c11);
        add(3,4,6,c11); add(3,5,7,c12); add(3,6,8,c12);
        add(4,0,2,c9); add(4,1,4,c10); add(4,2,3,-c10); add(4,3,6,c11);
        add(4,4,5,-c11); add(4,5,8,c12); add(4,6,7,-c12);
    }
}

// 2 H_i[abcd] H_j[cdef] H_k[efab]. Fully symmetric, only i<=j<=k.
// This is odd in H, unlike any Gram of the same density.
template<bool Back,class T>
__host__ __device__ __forceinline__ void cubic(const T* h,T& y,T* dh) {
    using R=typename ScalarOf<T>::type;
    auto add=[&](int i,int j,int k,R c) {
        R w=c*R(i==k ? 1 : (i==j || j==k ? 3 : 6));
        if constexpr (Back) {
            T g=w*y;
            dh[i]+=g*h[j]*h[k];
            dh[j]+=g*h[i]*h[k];
            dh[k]+=g*h[i]*h[j];
        } else y+=w*h[i]*h[j]*h[k];
    };
    constexpr R c0=R(0.30734449954312981), c1=R(0.15367224977156491);
    constexpr R c2=R(0.18782163860969045), c3=R(0.35856858280031806);
    constexpr R c4=R(0.23904572186687872), c5=R(0.22908106449636376);
    constexpr R c6=R(0.10101525445522107), c7=R(0.26726124191242440);
    constexpr R c8=R(0.30304576336566325);
    add(0,0,0,c0); add(0,1,1,c1); add(0,2,2,c1); add(0,3,3,-c2);
    add(0,4,4,-c2); add(0,5,5,-c3); add(0,6,6,-c3); add(0,7,7,c4);
    add(0,8,8,c4);
    add(1,1,3,c5); add(1,2,4,c5); add(1,3,5,c6); add(1,4,6,c6);
    add(1,5,7,-c7); add(1,6,8,-c7);
    add(2,2,3,-c5); add(2,3,6,c6); add(2,4,5,-c6); add(2,5,8,-c7);
    add(2,6,7,c7);
    add(3,3,7,c8); add(3,4,8,c8);
    add(4,4,7,-c8);
}

// One eight-lane group per atom. Exchange halves by lane bit: after each
// butterfly only the part owned by this subgroup is still live. The first
// eight slots need seven shuffles total (Dual: seven per component).
template<class T>
__device__ __forceinline__ T reduce8(T* slots,int lane,unsigned mask) {
    #pragma unroll
    for(int h=4;h;h>>=1) {
        #pragma unroll
        for(int j=0;j<h;++j) {
            T send=(lane&h) ? slots[j] : slots[j+h];
            T keep=(lane&h) ? slots[j+h] : slots[j];
            if constexpr (std::is_same_v<T,typename ScalarOf<T>::type>)
                slots[j]=keep+__shfl_xor_sync(mask,send,h,K);
            else {
                slots[j].v=keep.v+__shfl_xor_sync(mask,send.v,h,K);
                slots[j].d=keep.d+__shfl_xor_sync(mask,send.d,h,K);
            }
        }
    }
    return slots[0];
}

template<int N,int Copies,class T,class R>
__device__ __forceinline__ T project(const T* g,const R* w,T* z) {
    #pragma unroll
    for(int k=0;k<Copies;++k) {
        #pragma unroll
        for(int j=0;j<N;++j)z[j]+=g[k*N+j]*w[k];
    }
    return ace::normalize<N>(z);
}

template<int N,int Copies,class T,class R>
__device__ __forceinline__ void pull_high(const T* g,const R* w,T* dg,R* gp,
                                         const T* dz,int lane,unsigned mask) {
    static_assert(N==7 || N==9);
    #pragma unroll 1
    for(int k=0;k<Copies;++k) {
        T slots[K]{};
        #pragma unroll
        for(int j=0;j<N && j<K;++j)slots[j]=w[k]*dz[j];
        T delta=reduce8(slots,lane,mask);
        if(lane<N)dg[N*k+lane]+=delta;
        if constexpr (N>K) {
            T last=subwarp_sum(w[k]*dz[K],mask,K);
            if(!lane)dg[N*k+K]+=last;
        }
        if(gp)atomic_add_pgrad(gp+k,ace::dot<N>(g+N*k,dz));
    }
}

// p/gp point to [species,8,34] high-order projection weights. On forward
// phi is [n,8,8]; reverse reads it as the full mixer adjoint. No hidden
// projection tape: replay the same contractions for the analytic pullback.
template<bool Back,class T,class R>
__global__ void k_products(int n,const int* species,const R* p,const T* G,T* dG,T* phi,R* gp,
                           LoupFConfig cfg) {
    int id=blockIdx.x*blockDim.x+threadIdx.x, i=id/K, lane=id%K;
    if(i>=n)return;
    int sp=species[i], lmax=cfg.sp_lmax[sp];
    T* f=phi+size_t(id)*features;
    if(lmax<3) {
        if constexpr (!Back)for(int j=0;j<features;++j)f[j]=T(0);
        return;
    }
    const bool high=lmax>=4;
    int off=(sp*K+lane)*width;
    const T* g=G+size_t(i)*L::M1;
    const R* w=p+off;
    T x[3]{},q[5]{},r[5]{},o[7]{},h[9]{};
    T ix=project<3,6>(g+L::OFF1,w,x);
    T iq=project<5,6>(g+L::OFF2,w+6,q);
    T ir=project<5,6>(g+L::OFF2,w+12,r);
    T io=project<7,4>(g+L::OFF3,w+18,o);
    T ih(0);
    if(high)ih=project<9,2>(g+L::OFF4,w+22,h);
    T s(0);
    #pragma unroll
    for(int k=0;k<10;++k)s+=w[24+k]*g[k];
    T inv=num_rsqrt(T(1)+s*s), gate=T(1)+s*inv;

    T t[5]{},d[5]{},m[5],a[5]{},hhh(0);
    ox<false,T>(o,x,t,nullptr,nullptr);
    ace::jordan(q,r,m);
    square<false,true,T>(o,a,nullptr);
    if(high) {
        hq<false,T>(h,q,d,nullptr,nullptr);
        square<false,false,T>(h,a,nullptr);
        cubic<false,T>(h,hhh,nullptr);
    }
    T b[features]={ace::dot<5>(t,q),ace::dot<5>(d,r),ace::dot<5>(a,q),hhh,
                   ace::dot<5>(t,d),ace::dot<5>(d,m),ace::dot<5>(a,m),ace::dot<5>(a,d)};
    if constexpr (!Back) {
        #pragma unroll
        for(int j=0;j<features;++j)f[j]=gate*b[j];
    } else {
        T ds=ace::dot<features>(b,f)*inv*inv*inv;
        #pragma unroll
        for(int j=0;j<features;++j)b[j]=gate*f[j];
        T dt[5],dd[5],da[5],dm[5],dq[5],dr[5];
        #pragma unroll
        for(int j=0;j<5;++j) {
            dt[j]=b[0]*q[j]+b[4]*d[j];
            dd[j]=b[1]*r[j]+b[4]*t[j]+b[5]*m[j]+b[7]*a[j];
            da[j]=b[2]*q[j]+b[6]*m[j]+b[7]*d[j];
            dm[j]=b[5]*d[j]+b[6]*a[j];
        }
        ace::jordan(dm,r,dq);
        ace::jordan(dm,q,dr);
        #pragma unroll
        for(int j=0;j<5;++j) {
            dq[j]+=b[0]*t[j]+b[2]*a[j];
            dr[j]+=b[1]*d[j];
        }
        // Never feed dH into an inactive center: an undirected MD edge
        // may evaluate degree four for its opposite endpoint only.
        unsigned mask=0xffu<<(threadIdx.x&24);
        T* dg=dG+size_t(i)*L::M1;
        if(high) {
            T dh[9]{};
            hq<true>(h,q,dd,dh,dq);
            square<true,false>(h,da,dh);
            cubic<true>(h,b[3],dh);
            ace::pull_norm<9>(h,ih,dh);
            pull_high<9,2>(g+L::OFF4,w+22,dg+L::OFF4,gp ? gp+off+22 : nullptr,dh,lane,mask);
        }
        T dx[3]{},dO[7]{};
        ox<true>(o,x,dt,dO,dx);
        square<true,true>(o,da,dO);
        ace::pull_norm<7>(o,io,dO);
        pull_high<7,4>(g+L::OFF3,w+18,dg+L::OFF3,gp ? gp+off+18 : nullptr,dO,lane,mask);
        ace::pull_norm<3>(x,ix,dx);
        ace::pull_norm<5>(q,iq,dq);
        ace::pull_norm<5>(r,ir,dr);
        #pragma unroll 1
        for(int k=0;k<6;++k) {
            T z[K];
            #pragma unroll
            for(int j=0;j<3;++j)z[j]=w[k]*dx[j];
            #pragma unroll
            for(int j=0;j<5;++j)z[j+3]=w[6+k]*dq[j]+w[12+k]*dr[j];
            T delta=reduce8(z,lane,mask);
            dg[lane<3 ? L::OFF1+3*k+lane : L::OFF2+5*k+lane-3]+=delta;
            if(gp) {
                atomic_add_pgrad(gp+off+k,ace::dot<3>(g+L::OFF1+3*k,dx));
                atomic_add_pgrad(gp+off+6+k,ace::dot<5>(g+L::OFF2+5*k,dq));
                atomic_add_pgrad(gp+off+12+k,ace::dot<5>(g+L::OFF2+5*k,dr));
            }
        }
        T z[K];
        #pragma unroll
        for(int j=0;j<K;++j)z[j]=w[24+j]*ds;
        dg[lane]+=reduce8(z,lane,mask);
        #pragma unroll
        for(int j=K;j<10;++j) {
            T delta=subwarp_sum(w[24+j]*ds,mask,K);
            if(lane==j-K)dg[j]+=delta;
        }
        if(gp) {
            #pragma unroll
            for(int j=0;j<10;++j)atomic_add_pgrad(gp+off+24+j,g[j]*ds);
        }
    }
}

template<bool Back,class T,class R>
inline void products(int n,const int* species,const R* p,const T* G,T* dG,T* phi,R* gp,
                     cudaStream_t stream,const LoupFConfig& c) {
    if(n)k_products<Back><<<(n+15)/16,128,0,stream>>>(n,species,p,G,dG,phi,gp,c);
}
} // namespace ace_high
