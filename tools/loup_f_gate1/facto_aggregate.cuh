#pragma once
#include "facto_edges.cuh"
#include "common/loup_f_dual.cuh"

// Liu et al., FACTO (arXiv:2611.03276), Eqs. 5, 7, 11 and Table A1, S.
// Keys/values, query gates and W_inj are atom operations, outside these sums.
// Forward owns each receiver, reverse owns each sender. Both directions use
// the same radial pair, but each retains its actual Y (no inferred parity).
namespace loup_f::facto {
namespace agg {
constexpr int threads=128, group=128, groups=3, rho=group*groups;
constexpr int projected=240, radial=rho+projected, harmonics=24, tensor=1072;
constexpr double alpha=0.1581138830084189666; // 1/sqrt(40)

template<int L> struct Degree {
    static constexpr int C=128>>(L-1), M=2*L+1, W=C<32 ? C : 32;
    static constexpr int p=256-2*C, y=L*L-1;
    static constexpr int t=L==1 ? 0 : L==2 ? 384 : L==3 ? 704 : 928;
};

// The matrix planes stay separate for GEMMs. Pair them only in registers;
// the same pullbacks then differentiate the energy adjoint for force/stress.
template<class R,bool Mixed> using Number=std::conditional_t<Mixed,loup_f_g1::Dual<R>,R>;
template<bool Mixed,class R>
__host__ __device__ __forceinline__ Number<R,Mixed> load(View<R> x,size_t i) {
    if constexpr(Mixed)return {x.v[i],x.d[i]};
    else return x.v[i];
}
template<bool Mixed,class R>
__host__ __device__ __forceinline__ void store(View<R> x,size_t i,Number<R,Mixed> v) {
    if constexpr(Mixed) { x.v[i]=v.v; x.d[i]=v.d; }
    else x.v[i]=v;
}
template<bool Mixed,class R>
__host__ __device__ __forceinline__ void collect(View<R> x,size_t i,Number<R,Mixed> v,bool first) {
    if(!first)v+=load<Mixed>(x,i);
    store<Mixed>(x,i,v);
}

// Four (eight for l=4) independent neighbor streams, one channel per lane.
// Reduce once at the end of the row. No global partials or atomic scatter.
template<int W,class T,int K>
__device__ __forceinline__ bool finish(T (&x)[K]) {
    extern __shared__ double facto_partial[];
    T* part=reinterpret_cast<T*>(facto_partial);
    int tid=threadIdx.x;
    if(tid>=W) {
        #pragma unroll
        for(int k=0;k<K;++k)part[k*(threads-W)+tid-W]=x[k];
    }
    __syncthreads();
    if(tid>=W)return false;
    #pragma unroll
    for(int k=0;k<K;++k) {
        #pragma unroll
        for(int j=0;j<threads-W;j+=W)x[k]+=part[k*(threads-W)+j+tid];
    }
    return true;
}

template<class R,bool Mixed,bool Back>
__host__ __device__ __forceinline__ void scalar_edge(Geo<R> g,int e,int neighbor,int c,
        View<R> s,View<R> z,Number<R,Mixed> local,const Number<R,Mixed> (&own)[groups],
        Number<R,Mixed> (&sum)[Back?1:groups],bool first,bool need_ds) {
    // Radial symmetry lets the canonical edge gather both d(rho) terms in
    // one visit. The reverse row's seed is also the one needed for ds.
    bool canonical=!Back || e<g.rev[e];
    Number<R,Mixed> other(0);
    if(canonical)other=load<Mixed>(s,size_t(neighbor)*group+c);
    size_t base=size_t(g.pair[e])*radial+c;
    #pragma unroll
    for(int k=0;k<groups;++k) {
        size_t h=base+k*group;
        if constexpr(Back) {
            auto seed=load<Mixed>(z,size_t(neighbor)*rho+k*group+c);
            if(canonical)collect<Mixed>(g.dradial,h,seed*local+own[k]*other,first);
            if(need_ds)sum[0]+=seed*load<Mixed>(g.radial,h);
        } else sum[k]+=other*load<Mixed>(g.radial,h);
    }
}

template<class R,bool Mixed,bool Back>
__global__ void scalar_kernel(Geo<R> g,View<R> s,View<R> z,View<R> ds,bool first) {
    using T=Number<R,Mixed>;
    int i=blockIdx.x/4,c=(blockIdx.x%4)*32+threadIdx.x%32;
    int begin=i<g.n ? g.ptr[i] : 0,end=i<g.n ? g.ptr[i+1] : 0;
    T sum[Back?1:groups]={},local(0),own[groups]={};
    if constexpr(Back)if(begin!=end) {
        local=load<Mixed>(s,size_t(i)*group+c);
        #pragma unroll
        for(int k=0;k<groups;++k)own[k]=load<Mixed>(z,size_t(i)*rho+k*group+c);
    }
    #pragma unroll 2
    for(int e=begin+threadIdx.x/32;e<end;e+=threads/32)
        scalar_edge<R,Mixed,Back>(g,e,g.dst[e],c,s,z,local,own,sum,first,ds.v!=nullptr);
    if constexpr(Back) {
        if(ds.v && finish<32>(sum))store<Mixed>(ds,size_t(i)*group+c,sum[0]);
    } else if(finish<32>(sum)) {
        #pragma unroll
        for(int k=0;k<groups;++k)store<Mixed>(z,size_t(i)*rho+k*group+c,sum[k]);
    }
}

template<class D,class R,bool Mixed>
__host__ __device__ __forceinline__ void inject_edge(Geo<R> g,int e,int sender,int c,
        View<R> p,Number<R,Mixed> (&J)[D::M]) {
    auto x=load<Mixed>(p,size_t(sender)*projected+D::p+c)
          *load<Mixed>(g.radial,size_t(g.pair[e])*radial+rho+D::p+c);
    #pragma unroll
    for(int m=0;m<D::M;++m)J[m]+=x*load<Mixed>(g.y,size_t(e)*harmonics+D::y+m);
}

template<class D,class R,bool Mixed>
__device__ __forceinline__ void inject_tile(Geo<R> g,int i,int tile,View<R> p,View<R> in,View<R> out) {
    using T=Number<R,Mixed>;
    int c=tile*32+threadIdx.x%D::W;
    int begin=i<g.n ? g.ptr[i] : 0,end=i<g.n ? g.ptr[i+1] : 0;
    T J[D::M]={};
    for(int e=begin+threadIdx.x/D::W;e<end;e+=threads/D::W)
        inject_edge<D,R,Mixed>(g,e,g.dst[e],c,p,J);
    if(finish<D::W>(J)) {
        #pragma unroll
        for(int m=0;m<D::M;++m) {
            size_t k=size_t(i)*tensor+D::t+m*D::C+c;
            T t=R(alpha)*J[m];
            if(in.v && i<g.n)t+=load<Mixed>(in,k);
            store<Mixed>(out,k,t);
        }
    }
}

template<class R,bool Mixed>
__global__ void inject_kernel(Geo<R> g,View<R> p,View<R> in,View<R> out) {
    int i=blockIdx.x/8,tile=blockIdx.x%8;
    if(tile<4)inject_tile<Degree<1>,R,Mixed>(g,i,tile,p,in,out);
    else if(tile<6)inject_tile<Degree<2>,R,Mixed>(g,i,tile-4,p,in,out);
    else if(tile==6)inject_tile<Degree<3>,R,Mixed>(g,i,0,p,in,out);
    else inject_tile<Degree<4>,R,Mixed>(g,i,0,p,in,out);
}

// A reverse stream owns all channels of its degree (4,2,1,1 per lane).
// Form d(xi*p) from a dot with Y, updating dp and dxi once per channel.
// dY additionally needs a cross-channel sum, but never a global reduction.
template<class D,class R,bool Mixed,bool NeedY>
__host__ __device__ __forceinline__ void pull_edge(Geo<R> g,int e,int receiver,int lane,View<R> dt,
        const Number<R,Mixed> (&p)[D::C/D::W],Number<R,Mixed> (&dp)[D::C/D::W],
        Number<R,Mixed> (&dy)[D::M],bool first) {
    using T=Number<R,Mixed>;
    #pragma unroll
    for(int u=0;u<D::C/D::W;++u) {
        int c=u*D::W+lane;
        size_t a=size_t(g.pair[e])*radial+rho+D::p+c;
        T xi=load<Mixed>(g.radial,a),dot(0);
        #pragma unroll
        for(int m=0;m<D::M;++m) {
            T seed=load<Mixed>(dt,size_t(receiver)*tensor+D::t+m*D::C+c);
            dot+=seed*load<Mixed>(g.y,size_t(e)*harmonics+D::y+m);
            if constexpr(NeedY)dy[m]+=seed*(p[u]*xi);
        }
        dot*=R(alpha);
        dp[u]+=dot*xi;
        collect<Mixed>(g.dradial,a,dot*p[u],first);
    }
}

template<int W,class T>
__device__ __forceinline__ T channel_sum(T x) {
    // Last l=4 edge can occupy just half a warp.
    unsigned mask=W==32 ? 0xffffffffu : (0xffffu<<(threadIdx.x&16));
    #pragma unroll
    for(int k=W/2;k;k>>=1) {
        if constexpr(std::is_same_v<T,typename loup_f_g1::ScalarOf<T>::type>)
            x+=__shfl_down_sync(mask,x,k,W);
        else {
            x.v+=__shfl_down_sync(mask,x.v,k,W);
            x.d+=__shfl_down_sync(mask,x.d,k,W);
        }
    }
    return x;
}

template<class D,class R,bool Mixed,bool NeedY>
__device__ __forceinline__ void pull_tile(Geo<R> g,int j,View<R> proj,View<R> dt,View<R> grad,bool first,bool second) {
    using T=Number<R,Mixed>;
    int lane=threadIdx.x%D::W;
    int begin=j<g.n ? g.ptr[j] : 0,end=j<g.n ? g.ptr[j+1] : 0;
    size_t base=size_t(j)*projected+D::p+lane;
    T p[D::C/D::W]={},dp[D::C/D::W]={};
    if(begin!=end) {
        #pragma unroll
        for(int u=0;u<D::C/D::W;++u)p[u]=load<Mixed>(proj,base+u*D::W);
    }
    for(int h=begin+threadIdx.x/D::W;h<end;h+=threads/D::W) {
        int e=g.rev[h];
        if((e>h)!=second)continue;
        T dy[D::M]={};
        pull_edge<D,R,Mixed,NeedY>(g,e,g.dst[h],lane,dt,p,dp,dy,first && !second);
        if constexpr(NeedY) {
            #pragma unroll
            for(int m=0;m<D::M;++m) {
                T v=channel_sum<D::W>(dy[m]);
                if(!lane)collect<Mixed>(g.dy,size_t(e)*harmonics+D::y+m,R(alpha)*v,first);
            }
        }
    }
    if(finish<D::W>(dp)) {
        #pragma unroll
        for(int u=0;u<D::C/D::W;++u)collect<Mixed>(grad,base+u*D::W,dp[u],!second);
    }
}

template<class R,bool Mixed,bool NeedY>
__global__ void pull_kernel(Geo<R> g,View<R> p,View<R> dt,View<R> dp,bool first,bool second) {
    int j=blockIdx.x/4,tile=blockIdx.x%4;
    if(tile==0)pull_tile<Degree<1>,R,Mixed,NeedY>(g,j,p,dt,dp,first,second);
    else if(tile==1)pull_tile<Degree<2>,R,Mixed,NeedY>(g,j,p,dt,dp,first,second);
    else if(tile==2)pull_tile<Degree<3>,R,Mixed,NeedY>(g,j,p,dt,dp,first,second);
    else pull_tile<Degree<4>,R,Mixed,NeedY>(g,j,p,dt,dp,first,second);
}
} // namespace agg

// first means the first *reverse* visit for each geometry slice: block 4
// for rho, block 3 for xi,Y. All returned atom arrays include dummy rows.
template<class R,bool Mixed>
inline void scalar(Geo<R> g,View<R> s,View<R> zraw,cudaStream_t st) {
    constexpr size_t smem=3*(agg::threads-32)*sizeof(agg::Number<R,Mixed>);
    if(g.nt)agg::scalar_kernel<R,Mixed,false><<<4*g.nt,agg::threads,smem,st>>>(g,s,zraw,{},false);
}
template<class R,bool Mixed>
inline void scalar_back(Geo<R> g,View<R> s,View<R> dzraw,View<R> ds,bool first,cudaStream_t st) {
    constexpr size_t smem=(agg::threads-32)*sizeof(agg::Number<R,Mixed>);
    if(g.nt)agg::scalar_kernel<R,Mixed,true><<<4*g.nt,agg::threads,smem,st>>>(g,s,dzraw,ds,first);
}
template<class R,bool Mixed>
inline void inject(Geo<R> g,View<R> p,View<R> tin,View<R> tnext,cudaStream_t st) {
    constexpr size_t smem=9*(agg::threads-16)*sizeof(agg::Number<R,Mixed>);
    if(g.nt)agg::inject_kernel<R,Mixed><<<8*g.nt,agg::threads,smem,st>>>(g,p,tin,tnext);
}
template<class R,bool Mixed>
inline void inject_back(Geo<R> g,View<R> p,View<R> dtnext,View<R> dp,bool first,cudaStream_t st) {
    if(!g.nt)return;
    constexpr size_t smem=4*(agg::threads-32)*sizeof(agg::Number<R,Mixed>);
    // One writer per radial pair per pass, without duplicating dT:Y. The
    // stream orders canonical then opposite: only dp and dxi sum both;
    // dY is directed. Y has no trainable parameters, so a parameter-only
    // mixed pass may omit dy (the Y tangent still enters dp and dxi).
    for(int side=0;side<2;++side) {
        if constexpr(Mixed) {
            if(!g.dy.v) {
                agg::pull_kernel<R,Mixed,false><<<4*g.nt,agg::threads,smem,st>>>(g,p,dtnext,dp,first,side);
                continue;
            }
        }
        agg::pull_kernel<R,Mixed,true><<<4*g.nt,agg::threads,smem,st>>>(g,p,dtnext,dp,first,side);
    }
}
} // namespace loup_f::facto
