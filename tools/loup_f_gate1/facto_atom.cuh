#pragma once
#include "common/loup_f_dual.cuh"
#include "facto_gemm.cuh"
#include "facto_aggregate.cuh"

// Liu et al., arXiv:2611.03276v2 §2.1 (4–7,11), §4.1 and Table A1, S.
// Reconstruction choices where the paper omits details: x has width D,
// U,V preserve each degree's width, scalar maps are affine (including P),
// tensor maps are linear, and RMS epsilon is 1e-8. No tensor transport.
namespace loup_f::facto::atom {
using loup_f_g1::Dual;
using loup_f_g1::atomic_add_pgrad;
using loup_f_g1::atomic_add_real;
using loup_f_g1::num_rsqrt;
using loup_f_g1::num_silu_and_der;
constexpr int D=384,K=5,C=240,T=1072,S=128,Q=D+2*S;
using agg::alpha;
constexpr int outputs(int k) { return D+(k?D:0)+(k<K-1?C:0); }
constexpr int channels(int l) { return S>>l; } // zero-based degree index
constexpr int components(int l) { return 3+2*l; }
constexpr int extent(int l) { return channels(l)*components(l); }

struct Block {
    int gamma,gt,qkv,bq,x,bx,abp,ba,uv[4],f,bf;
};
struct Layout {
    int embed,be;
    Block b[K]{};
    // One traversal defines both the checkpoint order and optimizer groups.
    template<class Self,class Matrix,class Vector>
    static void walk(Self& a,Matrix matrix,Vector vec) {
        matrix(a.embed,31,D); vec(a.be,D,false);
        for(int k=0;k<K;++k) {
            auto& w=a.b[k];
            vec(w.gamma,D,true);
            if(k)vec(w.gt,C,true);
            matrix(w.qkv,D,Q); vec(w.bq,Q,false);
            matrix(w.x,D,D); vec(w.bx,D,false);
            matrix(w.abp,D,outputs(k)); vec(w.ba,outputs(k),false);
            if(k) {
                for(int l=0;l<4;++l)matrix(w.uv[l],channels(l),2*channels(l));
                matrix(w.f,C,D); vec(w.bf,D,false);
            }
        }
    }
    explicit Layout(int& off) {
        walk(*this,[&](int& i,int m,int n){i=off;off+=m*n;},
                   [&](int& i,int n,bool){i=off;off+=n;});
    }
    template<class Matrix,class Vector> void visit(Matrix matrix,Vector vec) const {
        walk(*this,matrix,vec);
    }
};

// Store each mixed activation [value;tangent] and each mixed adjoint
// [tangent;value]. Thus X^T barY computes the full mixed weight gradient
// with one GEMM. Repurpose consumed activations by reversing their views.
template<class R> __host__ __device__ inline View<R> adj(View<R> a) {
    return a.d?View<R>{a.d,a.v}:a;
}
template<class R> struct Orders {
    View<R> a[4];
    __host__ __device__ View<R>& operator[](int i) { return a[i]; }
};
template<class R> struct Layer {
    View<R> hn,qkv,s,raw,z,x,slope,abp,p,dot,f;
    Orders<R> tn,uv;
};
constexpr size_t scratch(int nt) {
    // h,dh and T,barT; one shared reverse workspace; layer activations.
    int n=2*(K+1)*D+K*T+(T+D);
    for(int k=0;k<K;++k)n+=5*D+Q+S+outputs(k)+(k<K-1?C:0)+(k?3*T+C+D:0);
    return size_t(nt)*n;
}
static_assert(scratch(1)==45600);
template<class R> struct Tape {
    View<R> h[K+1],dh[K+1],tensor[K],dt;
    Layer<R> b[K];
    R* work=nullptr;
    Tape()=default;
    Tape(int nt,View<R> storage) {
        R* next=storage.v;
        auto take=[&](int cols) {
            size_t size=size_t(nt)*cols;
            View<R> v{next,storage.d?next+size:nullptr};
            next+=size*(storage.d?2:1);
            return v;
        };
        for(int k=0;k<=K;++k){h[k]=take(D); dh[k]=adj(take(D));}
        for(int k=1;k<K;++k)tensor[k]=take(T);
        dt=adj(take(T));
        for(int k=0;k<K;++k) {
            Layer<R>& a=b[k];
            a.hn=take(D); a.qkv=take(Q); a.s=take(S); a.raw=take(D);
            // QKV and its three partials may use everything through abp.
            // None of s,raw,z,x,slope,abp is produced before combine_qkv.
            static_assert(D==384 && Q==640 && S+4*D+D>=3*Q);
            a.z=take(D); a.x=take(D); a.slope=take(D); a.abp=take(outputs(k));
            if(k<K-1)a.p=take(C);
            if(k) {
                for(int l=0;l<4;++l) {
                    a.tn[l]=take(extent(l)); a.uv[l]=take(2*extent(l));
                }
                a.dot=take(C); a.f=take(D);
            }
        }
        work=next;
    }
    // The D-column tail lives across the tensor pullback. The leading T
    // columns successively hold dp, dz, ds, ddot and the four dTnorms.
    View<R> tmp(int n,int width,int offset=0) const {
        R* start=work+size_t(offset)*n*(dt.d?2:1);
        return adj(View<R>{start,dt.d?start+size_t(width)*n:nullptr});
    }
};

template<bool Mixed,class R> using Num=std::conditional_t<Mixed,Dual<R>,R>;
template<bool Mixed,class R> __device__ __forceinline__ Num<Mixed,R> get(View<R> a,size_t i) {
    if constexpr(Mixed)return {a.v[i],a.d[i]};
    else return a.v[i];
}
template<class R,class A> __device__ __forceinline__ void put(View<R> a,size_t i,A x) {
    if constexpr(std::is_same_v<A,R>)a.v[i]=x;
    else { a.v[i]=x.v; a.d[i]=x.d; }
}
template<class A> __device__ __forceinline__ A warp_sum(A x) {
    for(int i=16;i;i/=2) {
        if constexpr(std::is_arithmetic_v<A>)x+=__shfl_xor_sync(0xffffffff,x,i);
        else { x.v+=__shfl_xor_sync(0xffffffff,x.v,i); x.d+=__shfl_xor_sync(0xffffffff,x.d,i); }
    }
    return x;
}
template<bool Mixed,class R> __device__ __forceinline__ Num<Mixed,R> sum384(Num<Mixed,R> x) {
    constexpr int warps=D/32;
    __shared__ R buf[warps*(Mixed?2:1)];
    View<R> part{buf,Mixed?buf+warps:nullptr};
    int t=threadIdx.x;
    x=warp_sum(x);
    if(!(t&31))put(part,t/32,x);
    __syncthreads();
    x=warp_sum((t&31)<warps?get<Mixed>(part,t&31):Num<Mixed,R>(0));
    __syncthreads();
    return x;
}

// One lane per scalar and, in the first 240 lanes, one tensor channel.
// T is atom-major at the neighbor boundary but degree-major in the dense
// operations so each (n*(2l+1),C_l) linear map is a contiguous GEMM.
struct Channel {
    int l,c,m,width;
    size_t index,raw;
    __device__ Channel(int i,int j) {
        l=j<128?0:j<192?1:j<224?2:3;
        width=S>>l; m=3+2*l; c=j-(256-2*width);
        index=size_t(i)*m*width+c;
        raw=size_t(i)*T+(l==0?0:l==1?384:l==2?704:928)+c;
    }
};

template<bool Back,bool Mixed,bool First,bool Last,class R>
__global__ void rms(Block w,const R* p,R* gp,View<R> h,View<R> tensor,View<R> hn,
                    Orders<R> tn,View<R> dh,View<R> dt) {
    // The coupled inverse norm enters both adjoints cubed. Keep the
    // reductions and normalization in double until writing each plane.
    using A=Num<Mixed,double>;
    auto read=[](View<R> q,size_t t) {
        if constexpr(Mixed)return A(q.v[t],q.d[t]);
        else return A(q.v[t]);
    };
    auto narrow=[](A q) {
        if constexpr(Mixed)return Dual<R>(R(q.v),R(q.d));
        else return R(q);
    };
    int i=blockIdx.x,j=threadIdx.x;
    size_t at=size_t(i)*D+j;
    A x=read(h,at);
    A nu=sum384<Mixed,double>(x*x)*(1./D)+1e-8;
    A inv=num_rsqrt(nu),cross(0);
    if constexpr(!First)if(j<C) {
        Channel a(i,j);
        A omega(0),dot(0);
        for(int m=0;m<a.m;++m) {
            A y=read(tensor,a.raw+m*a.width);
            omega+=y*y;
            if constexpr(Back)dot+=y*read(tn[a.l],a.index+m*a.width);
        }
        double scale=1./a.m,gamma=p[w.gt+j];
        A r=num_rsqrt(nu+scale*omega);
        if constexpr(Back) {
            cross=dot*gamma*r*r*r;
            if constexpr(Mixed)atomic_add_pgrad(gp+w.gt+j,narrow(dot*r));
        }
        for(int m=0;m<a.m;++m) {
            size_t raw=a.raw+m*a.width,u=a.index+m*a.width;
            A y=read(tensor,raw);
            if constexpr(Back) {
                A bar=read(tn[a.l],u)*gamma*r-y*cross*scale;
                if constexpr(!Last)bar+=read(dt,raw);
                put(dt,raw,narrow(bar));
            } else put(tn[a.l],u,narrow(y*gamma*r));
        }
    }
    double gain=p[w.gamma+j];
    if constexpr(Back) {
        A bar=read(hn,at);
        if constexpr(Mixed)atomic_add_pgrad(gp+w.gamma+j,narrow(bar*x*inv));
        // Every tensor denominator also depends on the scalar mean square.
        A norm=sum384<Mixed,double>(cross+bar*x*gain*inv*inv*inv);
        // The skip also reaches h0 through the isolated branch in training.
        put(dh,at,narrow(read(dh,at)+bar*gain*inv-x*norm*(1./D)));
    } else put(hn,at,narrow(x*gain*inv));
}

template<bool Back,bool Mixed,class R>
__global__ void feedback(Orders<R> uv,View<R> d) {
    int j=threadIdx.x;
    Channel a(blockIdx.x,j);
    size_t row=size_t(blockIdx.x)*C+j;
    Num<Mixed,R> sum(0);
    if constexpr(Back)sum=get<Mixed>(d,row);
    View<R> pair=uv[a.l];
    for(int m=0;m<a.m;++m) {
        size_t u=2*(a.index+m*a.width)-a.c,v=u+a.width;
        auto x=get<Mixed>(pair,u),y=get<Mixed>(pair,v);
        if constexpr(Back) {
            put(adj(pair),u,sum*y); put(adj(pair),v,sum*x);
        } else sum+=x*y;
    }
    if constexpr(!Back)put(d,row,sum);
}

// Eq. (5). Save preactivations in the raw GEMM buffer, then replace them
// by their adjoints only after their last use by the matching gate.
template<bool Back,bool Mixed,bool Query,class R>
__global__ void gate(View<R> qkv,View<R> raw,View<R> value,const R* bias,R* grad) {
    using A=Num<Mixed,R>;
    int j=threadIdx.x,b=Query?j:D+j;
    size_t q=size_t(blockIdx.x)*Q+b,r=size_t(blockIdx.x)*(Query?D:S)+j;
    A x=get<Mixed>(qkv,q)+bias[b],y,dy;
    num_silu_and_der(x,y,dy);
    A v=Query?get<Mixed>(raw,r):get<Mixed>(qkv,q+S)+bias[b+S];
    if constexpr(Back) {
        A bar=get<Mixed>(value,r),dx=bar*v*dy,dv=bar*y;
        put(adj(qkv),q,dx);
        if constexpr(Mixed)atomic_add_pgrad(grad+b,dx);
        if constexpr(Query)put(adj(raw),r,dv);
        else {
            put(adj(qkv),q+S,dv);
            if constexpr(Mixed)atomic_add_pgrad(grad+b+S,dv);
        }
    } else put(value,r,y*v);
}

template<bool Back,bool Mixed,class R>
__global__ void activate(View<R> x,View<R> slope,const R* bias,R* grad) {
    size_t at=size_t(blockIdx.x)*D+threadIdx.x;
    if constexpr(Back) {
        auto dx=get<Mixed>(x,at)*get<Mixed>(slope,at);
        put(x,at,dx);
        if constexpr(Mixed)atomic_add_pgrad(grad+threadIdx.x,dx);
    } else {
        Num<Mixed,R> y,dy;
        num_silu_and_der(get<Mixed>(x,at)+bias[threadIdx.x],y,dy);
        put(x,at,y); put(slope,at,dy);
    }
}

// Eq. (6),(7),(11). The first block has no T, hence only B and P; the
// last has feedback and no P. The injection kernel owns the tensor skip.
template<bool Back,bool Mixed,bool First,bool Last,class R>
__global__ void residual(Block w,const R* p,R* gp,View<R> h,View<R> next,View<R> abp,
                         View<R> f,View<R> inj) {
    using A=Num<Mixed,R>;
    constexpr int B=First?0:D,P=B+D,O=P+(Last?0:C);
    int j=threadIdx.x;
    size_t i=size_t(blockIdx.x)*D+j,u=size_t(blockIdx.x)*O+j;
    A a(0),factor(0);
    if constexpr(!First) {
        a=get<Mixed>(abp,u)+p[w.ba+j];
        factor=get<Mixed>(f,i)+p[w.bf+j];
    }
    if constexpr(Back) {
        A dh=get<Mixed>(next,i),db=dh*R(alpha);
        if constexpr(!First) {
            A da=db*factor,df=db*a;
            put(adj(abp),u,da); put(adj(f),i,df);
            if constexpr(Mixed) {
                atomic_add_pgrad(gp+w.ba+j,da);
                atomic_add_pgrad(gp+w.bf+j,df);
            }
            put(h,i,get<Mixed>(h,i)+dh);
        } else if constexpr(Mixed)put(h,i,dh);
        put(adj(abp),u+B,db);
        if constexpr(Mixed)atomic_add_pgrad(gp+w.ba+B+j,db);
    } else {
        A b=get<Mixed>(abp,u+B)+p[w.ba+B+j];
        put(next,i,get<Mixed>(h,i)+R(alpha)*(a*factor+b));
    }
    if constexpr(!Last)if(j<C) {
        size_t r=size_t(blockIdx.x)*C+j;
        if constexpr(Back) {
            A dp=get<Mixed>(inj,r);
            put(adj(abp),u+P,dp);
            if constexpr(Mixed)atomic_add_pgrad(gp+w.ba+P+j,dp);
        } else put(inj,r,get<Mixed>(abp,u+P)+p[w.ba+P+j]);
    }
}

// The fixed 31 properties have no geometric tangent. Only the tangent of
// the incoming adjoint contributes to the input-projection parameters.
template<bool Mixed,class R>
__global__ void embed(const int* z,const R* element,const R* weight,const R* bias,View<R> h) {
    int i=blockIdx.x,t=threadIdx.x,s=z[i];
    R x=bias[t],y,dy;
    #pragma unroll
    for(int j=0;j<31;++j)x+=element[s*31+j]*weight[j*D+t];
    num_silu_and_der(x,y,dy);
    put(h,size_t(i)*D+t,Num<Mixed,R>(y));
}

// Accumulate the scalar seed per species before the small outer product.
template<class R> __global__ void species_adj(const int* z,const R* dh,R* by_type) {
    int j=threadIdx.x;
    atomic_add_real(by_type+z[blockIdx.x]*D+j,dh[size_t(blockIdx.x)*D+j]);
}
template<class R> __global__ void embed_grad(const R* element,const R* w,const R* b,
                                             const R* by_type,R* gw,R* gb) {
    int s=blockIdx.x,t=threadIdx.x;
    R x=b[t],y,dy;
    #pragma unroll
    for(int j=0;j<31;++j)x+=element[s*31+j]*w[j*D+t];
    num_silu_and_der(x,y,dy);
    R bar=by_type[s*D+t]*dy;
    atomic_add_real(gb+t,bar);
    #pragma unroll
    for(int j=0;j<31;++j)atomic_add_real(gw+j*D+t,element[s*31+j]*bar);
}

// The four UV maps never touch edges. Their two outputs share one GEMM;
// the reverse returns the derivative of both maps to one normalized T.
template<bool Back,bool Mixed,bool First,bool Last,class R>
inline void block(int k,int n,Block w,const R* p,R* gp,Tape<R>& t,Gemm& g,Geo<R> a,cudaStream_t st) {
    Layer<R>& b=t.b[k];
    constexpr int out=(First?D:2*D)+(Last?0:C);
    auto grad=[&](int i)->R*{return Mixed?gp+i:nullptr;};
    if constexpr(!Back) {
        rms<false,Mixed,First,Last><<<n,D,0,st>>>(w,p,gp,t.h[k],t.tensor[k],b.hn,b.tn,t.dh[k],t.dt);
        g.qkv(n,b.hn,p+w.qkv,b.qkv,st);
        gate<false,Mixed,false><<<n,S,0,st>>>(b.qkv,b.raw,b.s,p+w.bq,gp);
        scalar<R,Mixed>(a,b.s,b.raw,st);
        gate<false,Mixed,true><<<n,D,0,st>>>(b.qkv,b.raw,b.z,p+w.bq,gp);
        g.forward(n,D,D,b.z,p+w.x,b.x);
        activate<false,Mixed><<<n,D,0,st>>>(b.x,b.slope,p+w.bx,gp);
        g.forward(n,D,out,b.x,p+w.abp,b.abp);
        if constexpr(!First) {
            for(int l=0;l<4;++l) {
                int c=channels(l);
                g.forward(n*components(l),c,2*c,b.tn[l],p+w.uv[l],b.uv[l]);
            }
            feedback<false,Mixed><<<n,C,0,st>>>(b.uv,b.dot);
            g.forward(n,C,D,b.dot,p+w.f,b.f);
        }
        residual<false,Mixed,First,Last><<<n,D,0,st>>>(w,p,gp,t.h[k],t.h[k+1],b.abp,b.f,b.p);
        if constexpr(!Last)inject<R,Mixed>(a,b.p,t.tensor[k],t.tensor[k+1],st);
    } else {
        View<R> dp=t.tmp(n,C),dx=t.tmp(n,D,T),dz=t.tmp(n,D),ds=t.tmp(n,S);
        if constexpr(!Last)inject_back<R,Mixed>(a,b.p,t.dt,dp,k==K-2,st);
        residual<true,Mixed,First,Last><<<n,D,0,st>>>(w,p,gp,t.dh[k],t.dh[k+1],b.abp,b.f,dp);
        g.reverse(n,D,out,b.x,p+w.abp,adj(b.abp),dx,grad(w.abp));
        activate<true,Mixed><<<n,D,0,st>>>(dx,b.slope,p+w.bx,grad(w.bx));
        g.reverse(n,D,D,b.z,p+w.x,dx,dz,grad(w.x));
        gate<true,Mixed,true><<<n,D,0,st>>>(b.qkv,b.raw,dz,p+w.bq,grad(w.bq));
        if constexpr(First && !Mixed)ds={};
        scalar_back<R,Mixed>(a,b.s,adj(b.raw),ds,Last,st);
        // Fixed elemental descriptors end the geometric reverse at s0.
        if constexpr(!First || Mixed) {
            gate<true,Mixed,false><<<n,S,0,st>>>(b.qkv,b.raw,ds,p+w.bq,grad(w.bq));
            View<R> dhn=dx;
            g.reverse(n,D,Q,b.hn,p+w.qkv,adj(b.qkv),dhn,grad(w.qkv));
            Orders<R> dtn;
            if constexpr(!First) {
                View<R> dd=t.tmp(n,C);
                g.reverse(n,C,D,b.dot,p+w.f,adj(b.f),dd,grad(w.f));
                feedback<true,Mixed><<<n,C,0,st>>>(b.uv,dd);
                for(int l=0,base=0;l<4;++l) {
                    int c=channels(l);
                    dtn[l]=t.tmp(n,extent(l),base); base+=extent(l);
                    g.reverse(n*components(l),c,2*c,b.tn[l],p+w.uv[l],adj(b.uv[l]),dtn[l],grad(w.uv[l]));
                }
            }
            rms<true,Mixed,First,Last><<<n,D,0,st>>>(w,p,gp,t.h[k],t.tensor[k],dhn,dtn,t.dh[k],t.dt);
        }
    }
}

// Training appends one isolated atom per species to the nt rows. The
// aggregator writes zeros there, so Eq. (12)'s reference uses the same
// graph. A frozen MD model may cache these rows and pass nt == a.n.
template<bool Back,bool Mixed,class R>
inline void run(int nt,const int* z,const R* element,const Layout& l,const R* p,R* gp,
                Tape<R>& t,Gemm& g,Geo<R> a,cudaStream_t st=nullptr) {
    if constexpr(!Back)embed<Mixed><<<nt,D,0,st>>>(z,element,p+l.embed,p+l.be,t.h[0]);
    for(int step=0;step<K;++step) {
        int k=Back?K-1-step:step;
        if(k==0)block<Back,Mixed,true,false>(k,nt,l.b[k],p,gp,t,g,a,st);
        else if(k==K-1)block<Back,Mixed,false,true>(k,nt,l.b[k],p,gp,t,g,a,st);
        else block<Back,Mixed,false,false>(k,nt,l.b[k],p,gp,t,g,a,st);
    }
    if constexpr(Back && Mixed) {
        int species=nt-a.n;
        cudaMemsetAsync(t.work,0,size_t(species)*D*sizeof(R),st);
        species_adj<<<nt,D,0,st>>>(z,t.dh[0].d,t.work);
        embed_grad<<<species,D,0,st>>>(element,p+l.embed,p+l.be,t.work,gp+l.embed,gp+l.be);
    }
}
} // namespace loup_f::facto::atom
