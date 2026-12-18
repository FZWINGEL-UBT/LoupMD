#pragma once
// V44: site-local O(3) correlations of the S1-D densities, before V42.
// ACE: Drautz, Phys. Rev. B 99, 014104 (2019), doi:10.1103/PhysRevB.99.014104.
// Equivariant product intermediates: Batatia et al., MACE, arXiv:2206.07697.
// The eight contractions, independent smooth norms and gate below are specific
// to this branch. Included inside loup_f_g1 after the P14 STF primitives.
namespace ace {
using L=EdgeS1D;
constexpr int K=16, width=34, features=8;
static_assert(L::R0==10 && L::R1==6 && L::R2==6);

// J(A,B) = STF((AB+BA)/2) in q_apply's orthonormal basis. In particular
// the xy, xz, yz coordinates are sqrt(2) times the matrix entries. For
// traceless symmetric C, C:J(A,B) = A:J(B,C), also used for both VJPs.
template<class T>
__device__ __forceinline__ void jordan(const T* a,const T* b,T* m) {
    using R=typename ScalarOf<T>::type;
    constexpr R h=R(.5)*R(loup_f::INV_SQRT2_D), c=R(loup_f::INV_SQRT6_D);
    m[0]=h*(a[3]*b[3]-a[4]*b[4])-c*(a[0]*b[1]+a[1]*b[0]);
    m[1]=c*(a[1]*b[1]-a[0]*b[0]-a[2]*b[2]+R(.5)*(a[3]*b[3]+a[4]*b[4]));
    m[2]=h*(a[3]*b[4]+a[4]*b[3])-c*(a[1]*b[2]+a[2]*b[1]);
    m[3]=h*(a[0]*b[3]+a[3]*b[0]+a[2]*b[4]+a[4]*b[2])+(R(.5)*c)*(a[1]*b[3]+a[3]*b[1]);
    m[4]=h*(a[2]*b[3]+a[3]*b[2]-a[0]*b[4]-a[4]*b[0])+(R(.5)*c)*(a[1]*b[4]+a[4]*b[1]);
}

template<int N,class T>
__device__ __forceinline__ T dot(const T* a,const T* b) {
    T s(0);
    #pragma unroll
    for(int j=0;j<N;++j)s+=a[j]*b[j];
    return s;
}

template<int N,class T>
__device__ __forceinline__ T normalize(T* z) {
    T inv=num_rsqrt(T(.0625)+dot<N>(z,z));
    #pragma unroll
    for(int j=0;j<N;++j)z[j]*=inv;
    return inv;
}

template<int N,class T>
__device__ __forceinline__ void pull_norm(const T* z,T inv,T* dz) {
    T radial=dot<N>(z,dz);
    #pragma unroll
    for(int j=0;j<N;++j)dz[j]=inv*(dz[j]-radial*z[j]);
}

// Reduce eight raw component adjoints across 16 ranks in eight shuffles,
// rather than eight all-reduces. Each butterfly keeps the half matching
// its lane bit and sends the other half. Only lanes 0..7 store the result.
template<class T>
__device__ __forceinline__ T scatter_sum(T* v,int lane,unsigned mask) {
    #pragma unroll
    for(int h=4;h;h>>=1) {
        #pragma unroll
        for(int j=0;j<h;++j) {
            T send=(lane&h) ? v[j] : v[j+h];
            T keep=(lane&h) ? v[j+h] : v[j];
            if constexpr (std::is_same_v<T,typename ScalarOf<T>::type>)
                v[j]=keep+__shfl_xor_sync(mask,send,h,K);
            else {
                v[j].v=keep.v+__shfl_xor_sync(mask,send.v,h,K);
                v[j].d=keep.d+__shfl_xor_sync(mask,send.d,h,K);
            }
        }
    }
    if constexpr (std::is_same_v<T,typename ScalarOf<T>::type>)
        return v[0]+__shfl_xor_sync(mask,v[0],8,K);
    else return T(v[0].v+__shfl_xor_sync(mask,v[0].v,8,K),
                  v[0].d+__shfl_xor_sync(mask,v[0].d,8,K));
}

// One lane per (atom,rank), no per-edge work or projection tape. The
// reverse replays the bounded intermediates, reading phi as dL/dphi.
template<bool Back,class T,class R>
__global__ void k_products(int n,const int* species,const R* p,const T* G,T* dG,T* phi,R* gp) {
    int id=blockIdx.x*blockDim.x+threadIdx.x, i=id/K, lane=id%K;
    if(i>=n)return;
    int off=(species[i]*K+lane)*width;
    const R* w=p+off;
    const T* g=G+size_t(i)*L::M1;
    T* f=phi+size_t(id)*features;
    T x[3]{}, y[3]{}, q[5]{}, r[5]{};
    #pragma unroll
    for(int k=0;k<6;++k) {
        #pragma unroll
        for(int j=0;j<3;++j) {
            T z=g[L::OFF1+3*k+j];
            x[j]+=w[k]*z;
            y[j]+=w[6+k]*z;
        }
        #pragma unroll
        for(int j=0;j<5;++j) {
            T z=g[L::OFF2+5*k+j];
            q[j]+=w[12+k]*z;
            r[j]+=w[18+k]*z;
        }
    }
    T ix=normalize<3>(x), iy=normalize<3>(y), iq=normalize<5>(q), ir=normalize<5>(r);
    T s(0);
    #pragma unroll
    for(int k=0;k<10;++k)s+=w[24+k]*g[k];
    T inv=num_rsqrt(T(1)+s*s), gate=T(1)+s*inv;
    T u[3],v[3],m[5];
    q_apply(q,x,u);
    q_apply(r,y,v);
    jordan(q,r,m);
    // u.y and x.v contract STF(x (x) y) with Q and R respectively, using
    // the same two intermediates needed for the quartic vector product.
    T b[features]={dot<3>(x,y),dot<5>(q,r),dot<3>(u,y),dot<3>(x,v),
                   dot<5>(m,q),dot<5>(m,r),dot<3>(u,v),dot<5>(m,m)};
    if constexpr (!Back) {
        #pragma unroll
        for(int j=0;j<features;++j)f[j]=gate*b[j];
    } else {
        T ds=dot<features>(b,f)*inv*inv*inv;
        #pragma unroll
        for(int j=0;j<features;++j)b[j]=gate*f[j];
        T du[3],dv[3],dx[3],dy[3],dq[5],dr[5],dm[5];
        #pragma unroll
        for(int j=0;j<3;++j) {
            du[j]=b[2]*y[j]+b[6]*v[j];
            dv[j]=b[3]*x[j]+b[6]*u[j];
        }
        q_apply(q,du,dx);
        q_apply(r,dv,dy);
        #pragma unroll
        for(int j=0;j<3;++j) {
            dx[j]+=b[0]*y[j]+b[3]*v[j];
            dy[j]+=b[0]*x[j]+b[2]*u[j];
        }
        q_project(du,x,dq);
        q_project(dv,y,dr);
        pull_norm<3>(x,ix,dx);
        pull_norm<3>(y,iy,dy);
        #pragma unroll
        for(int j=0;j<5;++j) {
            dm[j]=b[4]*q[j]+b[5]*r[j]+R(2)*b[7]*m[j];
            dq[j]+=b[1]*r[j]+b[4]*m[j];
            dr[j]+=b[1]*q[j]+b[5]*m[j];
        }
        jordan(dm,r,m);
        #pragma unroll
        for(int j=0;j<5;++j)dq[j]+=m[j];
        jordan(dm,q,m);
        #pragma unroll
        for(int j=0;j<5;++j)dr[j]+=m[j];
        pull_norm<5>(q,iq,dq);
        pull_norm<5>(r,ir,dr);

        // Each live half-warp owns one atom, including the final odd atom.
        // Add to the existing V42 pullback. Only species weights are shared
        // across atoms; atomic_add_pgrad extracts the mixed Dual derivative.
        unsigned mask=0xffffu<<(threadIdx.x&16);
        T* dg=dG+size_t(i)*L::M1;
        #pragma unroll 1
        for(int k=0;k<6;++k) {
            T z[8];
            #pragma unroll
            for(int j=0;j<3;++j)z[j]=w[k]*dx[j]+w[6+k]*dy[j];
            #pragma unroll
            for(int j=0;j<5;++j)z[j+3]=w[12+k]*dq[j]+w[18+k]*dr[j];
            T delta=scatter_sum(z,lane,mask);
            if(lane<8)dg[lane<3 ? L::OFF1+3*k+lane : L::OFF2+5*k+lane-3]+=delta;
            if(gp) {
                const T* a=g+L::OFF1+3*k;
                const T* h=g+L::OFF2+5*k;
                atomic_add_pgrad(gp+off+k,dot<3>(a,dx));
                atomic_add_pgrad(gp+off+6+k,dot<3>(a,dy));
                atomic_add_pgrad(gp+off+12+k,dot<5>(h,dq));
                atomic_add_pgrad(gp+off+18+k,dot<5>(h,dr));
            }
        }
        T dz[8];
        #pragma unroll
        for(int k=0;k<8;++k)dz[k]=w[24+k]*ds;
        T delta=scatter_sum(dz,lane,mask);
        if(lane<8)dg[lane]+=delta;
        #pragma unroll
        for(int k=8;k<10;++k) {
            T d=subwarp_sum(w[24+k]*ds,mask,K);
            if(lane==k)dg[k]+=d;
        }
        if(gp) {
            #pragma unroll
            for(int k=0;k<10;++k)atomic_add_pgrad(gp+off+24+k,g[k]*ds);
        }
    }
}

template<bool Back,class T,class R>
inline void products(int n,const int* species,const R* p,const T* G,T* dG,T* phi,R* gp,cudaStream_t stream) {
    if(n)k_products<Back><<<(n+7)/8,128,0,stream>>>(n,species,p,G,dG,phi,gp);
}
} // namespace ace
