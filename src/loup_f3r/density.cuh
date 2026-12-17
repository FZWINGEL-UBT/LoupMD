#pragma once
#include "geometry.cuh"
namespace f3r::detail {
__device__ inline int degree(int q) {
    int v=q%25;
    return (v>=1)+(v>=4)+(v>=9)+(v>=16);
}
__device__ inline int irrep(int q) { return 5*(q/25)+degree(q); }
__device__ inline int start(int l) { return (l/5)*25+(l%5)*(l%5); }
__device__ inline int sector_channel(Shape s,int h) {
    int l=0;
    while (l<9 && h>=s.channel[l+1]) ++l;
    return l;
}
template<class T> __device__ Real<T> embedding(Graph g,Shape s,Params<T> p,int i,int h) {
    int c=h%s.C;
    return p[s.element+g.species[i]*s.C+c]+p[s.method+method(g,i)*s.C+c];
}
template<class T> __device__ void emb_pull(Graph g,Shape s,Params<T> p,int i,int h,T bar) {
    int c=h%s.C;
    p.add(s.element+g.species[i]*s.C+c,bar);
    p.add(s.method+method(g,i)*s.C+c,bar);
}
template<class T> __device__ T radial(const Geometry<T>& u,Params<T> p,int off,int width) {
    T r=0;
    #pragma unroll
    for (int k=0;k<4;++k) r+=u.phi[k]*p[off+(u.first+k)*width];
    return r;
}
template<class T> __device__ void radial_pull(const Geometry<T>& u,Geometry<T>* grad,int e,
        Params<T> p,int off,int width,T bar) {
    #pragma unroll
    for (int k=0;k<4;++k) {
        int a=off+(u.first+k)*width;
        if constexpr (mixed_v<T>) p.add(a,bar*u.phi[k]);
        else atomicAdd(grad[e].phi+k,bar*p[a]);
    }
}
// Channel tiles share CSR geometry. No per-edge chemical/radial feature tape.
template<bool Rev,class T> __global__ void density(Graph g,Shape s,Params<T> p,const Geometry<T>* geo,
        Geometry<T>* dg,T* x,const T* dx) {
    int i=blockIdx.x;
    for (int h=threadIdx.x+blockIdx.y*blockDim.x;h<s.channel[5];h+=blockDim.x*gridDim.y) {
        int l=sector_channel(s,h),c=h-s.channel[l],n=2*l+1;
        size_t pos=size_t(i)*s.W+s.base[l]+c;
        int a=s.order+h,b=a+s.channel[5];
        auto ei=embedding(g,s,p,i,h);
        T acc[9]={};
        if (!l && c<s.C) {
            if constexpr (!Rev) acc[0]=ei;
            else emb_pull(g,s,p,i,h,dx[pos]);
        }
        for (int e=g.row[i];e<g.row[i+1];++e) {
            const auto& u=geo[e]; if (u.first<0) continue;
            int j=g.col[e]; auto ej=embedding(g,s,p,j,h);
            T r=radial(u,p,s.radial+h,s.channel[5]);
            auto fi=Real<T>(1)+p[a]*ei,fj=Real<T>(1)+p[b]*ej;
            T f=Real<T>(.25)*fi*fj;
            T w=f*r*u.env, dw=0;
            for (int m=0;m<n;++m) {
                int q=l*l+m;
                if constexpr (!Rev) acc[m]+=w*u.y[q];
                else {
                    T v=dx[pos+m*s.w[l]];
                    dw+=v*u.y[q];
                    if constexpr (!mixed_v<T>) atomicAdd(dg[e].y+q,v*w);
                }
            }
            if constexpr (Rev) {
                radial_pull(u,dg,e,p,s.radial+h,s.channel[5],dw*f*u.env);
                if constexpr (mixed_v<T>) {
                    T v=dw*r*u.env*Real<T>(.25);
                    p.add(a,v*ei*fj); p.add(b,v*ej*fi);
                    emb_pull(g,s,p,i,h,v*p[a]*fj); emb_pull(g,s,p,j,h,v*p[b]*fi);
                } else atomicAdd(&dg[e].env,dw*f*r);
            }
        }
        if constexpr (!Rev) for (int m=0;m<n;++m) x[pos+m*s.w[l]]=acc[m];
    }
}
// A pseudoscalar triple product supplies a nonzero opposite-parity seed in
// chiral environments. It is not a gate on the independent CG axial paths.
template<bool Rev,class T> __global__ void chiral(Shape s,T* x,T* dx) {
    int i=blockIdx.x,w=s.w[1];
    size_t off=size_t(i)*s.W;
    const T* a=x+off+s.base[1];
    T d=0;
    for (int r=0;r<3;++r) d+=a[r]*(a[w+(r+1)%3]*a[2*w+(r+2)%3]-a[w+(r+2)%3]*a[2*w+(r+1)%3]);
    T inv=num_rsqrt(T(1)+d*d),chi=d*inv,bar=0;
    for (int j=threadIdx.x;j<25*s.K;j+=blockDim.x) {
        int q=j/s.K,l=degree(q),c=(j%s.K)%s.w[l];
        size_t nat=off+s.offset(l,q-l*l)+c,opp=off+s.base[5]+j;
        if constexpr (!Rev) x[opp]=chi*x[nat];
        else {
            bar+=dx[opp]*x[nat];
            atomic_add_num(dx+nat,chi*dx[opp]);
        }
    }
    if constexpr (Rev) {
        T dd=bar*inv*inv*inv;
        for (int r=0;r<3;++r) for (int c=0;c<3;++c) {
            int r1=((r+1)%3)*w,r2=((r+2)%3)*w,c1=(c+1)%3,c2=(c+2)%3;
            atomic_add_num(dx+off+s.base[1]+r*w+c,dd*(a[r1+c1]*a[r2+c2]-a[r1+c2]*a[r2+c1]));
        }
    }
}
} // namespace f3r::detail
