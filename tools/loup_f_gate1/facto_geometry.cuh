#pragma once
#include "facto_edges.cuh"
#include "facto_gemm.cuh"

// Include after the Gate1 Dual helpers and MIRAP's unit-vector polynomials.
// Liu et al., arXiv:2611.03276, Sec. 2.1 Eqs. 1–3, Sec. 4.1, Table A1,
// Appendix Note 2 (opposite-edge pairing). FACTO-S has no tensor transport:
// chi enters both projections but need not be retained by the blocks.
namespace loup_f::facto {
namespace geom {
using loup_f_g1::Dual;
using loup_f_g1::num_silu_and_der;
using loup_f_g1::num_sqrt;
using loup_f_g1::subwarp_sum;
namespace sh=loup_f_g1::mirap::moment;
constexpr int filters=624, scalar=384, nr=32;

template<bool Mixed,class R> using Value=std::conditional_t<Mixed,Dual<R>,R>;
template<bool Mixed,class R>
__device__ __forceinline__ Value<Mixed,R> load(View<R> a,size_t i) {
    if constexpr(Mixed)return {a.v[i],a.d[i]};
    else return a.v[i];
}
template<bool Mixed,class R>
__device__ __forceinline__ void store(View<R> a,size_t i,Value<Mixed,R> v) {
    if constexpr(Mixed){a.v[i]=v.v;a.d[i]=v.d;}
    else a.v[i]=v;
}

// Explicit fourth-order zero at 6 A, and sixth-order zero of 1-f at
// the origin. Do not subtract two nearly equal cutoff values in FP32.
template<class R>
__device__ __forceinline__ R envelope(R r,R& slope) {
    if(r>=R(6)){slope=0;return 0;}
    const R x=r/R(6),u=(R(6)-r)/R(6),u2=u*u,x2=x*x;
    const R f=u2*u2*(R(1)+x*(R(4)+x*(R(10)+x*(R(20)+x*(R(35)+R(56)*x)))));
    slope=R(-84)*x2*x2*x*u2*u;
    if(r>=R(1))return f;
    const R v=R(1)-r,r2=r*r,r5=r2*r2*r;
    const R s=r5*r*(R(1)+v*(R(6)+v*(R(21)+R(56)*v)));
    slope=slope*s+f*(R(504)*r5*v*v*v);
    return f*s;
}

// A warp owns a canonical pair. Each lane is one Gaussian; the shift in
// standard deviations is (r/6-k/31)/(2.5/31). One directed dvec receives
// the whole radial gradient because dradial already sums both directions.
template<bool Back,bool Mixed,class R>
__global__ void gaussian(Geo<R> g,View<R> disp,View<R> basis,R* dvec) {
    const int p=(blockIdx.x*blockDim.x+threadIdx.x)/32,k=threadIdx.x%32;
    if(p>=g.cap/2)return;
    const size_t at=size_t(p)*nr+k;
    if(p>=g.ptr[g.n]/2) {
        if constexpr(!Back)store<Mixed>(basis,at,Value<Mixed,R>(0));
        return;
    }
    const size_t i=size_t(3)*g.edge[p];
    // Evaluate the radius and Gaussian/envelope slopes before rounding.
    // The derivative contracts a long projection in the stress residual.
    const double x=disp.v[i],y=disp.v[i+1],z=disp.v[i+2];
    const double r=sqrt(x*x+y*y+z*z);
    if(r<=0 || r>=6.) {
        if constexpr(!Back)store<Mixed>(basis,at,Value<Mixed,R>(0));
        return;
    }
    double dc;
    const double chi=envelope(r,dc),t=(31*r-6*k)/15.;
    const double u=exp(-.5*t*t),slope=u*(dc-(31./15.)*t*chi);
    if constexpr(Back) {
        double dr=subwarp_sum(basis.v[at]*slope,0xffffffff,32);
        if(k==0) {
            // Outer chi in rho, independent of the inner one in phi.
            const double scale=(dr+g.radial.v[size_t(p)*filters]*dc)/r;
            dvec[i]+=scale*x;dvec[i+1]+=scale*y;dvec[i+2]+=scale*z;
        }
    } else {
        basis.v[at]=chi*u;
        if constexpr(Mixed)basis.d[at]=slope*(x*disp.d[i]+y*disp.d[i+1]+z*disp.d[i+2])/r;
    }
}

// Schmidt -> integral normalization, sqrt((2l+1)/(4 pi)), m=-l..l.
// Evaluate the angular VJP separately for each direction (including images).
template<class R>
__device__ constexpr R norm(int m) {
    return m<3 ? R(.48860251190291992159) : m<8 ? R(.63078313050504001206) :
           m<15 ? R(.74635266518023078283) : R(.84628437532163443042);
}
template<bool Back,bool Mixed,class R>
__global__ void angular(Geo<R> g,View<R> disp,R* dvec) {
    using T=Value<Mixed,R>;
    const int e=blockIdx.x*blockDim.x+threadIdx.x;
    if(e>=g.cap)return;
    const size_t i=size_t(e)*3,at=size_t(e)*24;
    const double x=disp.v[i],y=disp.v[i+1],z=disp.v[i+2],r2=x*x+y*y+z*z;
    if(e>=g.ptr[g.n] || r2<=0 || r2>=R(36)) {
        if constexpr(Back)dvec[i]=dvec[i+1]=dvec[i+2]=0;
        else {
            #pragma unroll
            for(int m=0;m<24;++m)store<Mixed>(g.y,at+m,T(0));
        }
        return;
    }
    const double ir=1./sqrt(r2);
    const R a=R(x*ir),b=R(y*ir),c=R(z*ir);
    T h[24];
    if constexpr(Back) {
        #pragma unroll
        for(int m=0;m<24;++m)h[m]=g.dy.v[at+m]*norm<R>(m);
        R du[3];
        sh::direction_grad<true>(a,b,c,h,du);
        const R proj=a*du[0]+b*du[1]+c*du[2];
        dvec[i]=ir*(du[0]-proj*a);dvec[i+1]=ir*(du[1]-proj*b);dvec[i+2]=ir*(du[2]-proj*c);
    } else {
        if constexpr(Mixed) {
            const R dx=disp.d[i],dy=disp.d[i+1],dz=disp.d[i+2],dr=a*dx+b*dy+c*dz;
            sh::harmonics<true>(T(a,ir*(dx-a*dr)),T(b,ir*(dy-b*dr)),T(c,ir*(dz-c*dr)),h);
        } else sh::harmonics<true>(a,b,c,h);
        #pragma unroll
        for(int m=0;m<24;++m)store<Mixed>(g.y,at+m,h[m]*norm<R>(m));
    }
}

// The rho epilogue owns a warp per pair. Xi columns are bias-free and
// linear, so the GEMM output and incoming adjoints already have their
// final values. On reverse, consume the replayed linear projection and
// write the adjoint of the preactivation over the adjoint of rho.
constexpr int warps=8, bias_tile=64;
template<bool Back,bool Mixed,class R>
__global__ void activate(Geo<R> g,View<R> disp,const R* bias) {
    using T=Value<Mixed,R>;
    constexpr bool train=Back && Mixed;
    constexpr int rows=train ? bias_tile : warps;
    const int lane=threadIdx.x%32,warp=threadIdx.x/32,first=blockIdx.x*rows;
    const int live=g.ptr[g.n]/2;
    R db[scalar/32]={};
    for(int p=first+warp;p<first+rows && p<g.cap/2;p+=warps) {
        const size_t at=size_t(p)*filters+lane;
        if(p>=live) {
            // Padded rows do participate in the GEMMs but are absent from
            // the CSR. In particular no block initialized their adjoints.
            if constexpr(Back) {
                for(int c=lane;c<filters;c+=32)store<Mixed>(g.dradial,size_t(p)*filters+c,T(0));
            }
            continue;
        }
        const size_t i=size_t(g.edge[p])*3;
        const double x=disp.v[i],y=disp.v[i+1],z=disp.v[i+2],r=sqrt(x*x+y*y+z*z);
        double dc;
        T chi=R(envelope(r,dc));
        if constexpr(Mixed)chi.d=r>0 ? dc*(x*disp.d[i]+y*disp.d[i+1]+z*disp.d[i+2])/r : R(0);
        R dchi=0;
        #pragma unroll
        for(int c=0;c<scalar;c+=32) {
            T out,der;
            num_silu_and_der(load<Mixed>(g.radial,at+c)+bias[c+lane],out,der);
            if constexpr(Back) {
                const T bar=load<Mixed>(g.dradial,at+c),dz=bar*chi*der;
                if constexpr(Mixed)db[c/32]+=dz.d;
                else dchi+=bar*out;
                store<Mixed>(g.dradial,at+c,dz);
            } else store<Mixed>(g.radial,at+c,chi*out);
        }
        if constexpr(Back && !Mixed) {
            dchi=subwarp_sum(dchi,0xffffffff,32);
            if(!lane)g.radial.v[at]=dchi;
        }
    }
    if constexpr(train) {
        // Reuse the now-dead first projection row of each CTA for a
        // deterministic bias partial, instead of an atomic per channel.
        __shared__ R partial[warps][scalar];
        #pragma unroll
        for(int c=0;c<scalar;c+=32)partial[warp][c+lane]=db[c/32];
        __syncthreads();
        for(int c=threadIdx.x;c<scalar;c+=warps*32) {
            R sum=0;
            #pragma unroll
            for(int j=0;j<warps;++j)sum+=partial[j][c];
            g.radial.v[size_t(first)*filters+c]=sum;
        }
    }
}

template<class R>
__global__ void bias_grad(int tiles,const R* partial,R* db) {
    const int lane=threadIdx.x%32,warp=threadIdx.x/32,c=blockIdx.x*32+lane;
    __shared__ R s[warps][32];
    R sum=0;
    for(int t=warp;t<tiles;t+=warps)sum+=partial[size_t(t)*bias_tile*filters+c];
    s[warp][lane]=sum;
    __syncthreads();
    if(!warp) {
        R v=0;
        #pragma unroll
        for(int j=0;j<warps;++j)v+=s[j][lane];
        db[c]+=v;
    }
}
} // namespace geom

// W[32,624] | b[384]. Both the shared projection and the split tangent
// span all five blocks. After the last block VJP, radial is dead: replay
// W*phi there rather than retaining a second 384-wide SiLU tape. Primal
// reverse consumes basis for dphi; mixed reverse needs only dW and db.
// The caller scatters dvec to forces and strain and counts the separate
// fixed pair repulsion (Eq. 13) exactly once, outside the learned path.
template<bool Back,bool Mixed,class R>
inline void geometry(Gemm& gemm,Geo<R> g,View<R> disp,const R* p,R* gp,
                     View<R> basis,R* dvec,cudaStream_t st=nullptr) {
    const int pairs=g.cap/2;
    if(!pairs)return;
    constexpr int w=geom::warps,cols=geom::filters,k=geom::nr;
    constexpr int rows=Back && Mixed ? geom::bias_tile : w;
    const int grid=(pairs+rows-1)/rows;
    if constexpr(!Back)
        geom::gaussian<false,Mixed><<<(pairs+w-1)/w,32*w,0,st>>>(g,disp,basis,dvec);
    gemm.forward(pairs,k,cols,basis,p,g.radial);
    geom::activate<Back,Mixed><<<grid,32*w,0,st>>>(g,disp,p+k*cols);
    if constexpr(!Back || !Mixed)
        geom::angular<Back,Mixed><<<(g.cap+127)/128,128,0,st>>>(g,disp,dvec);
    if constexpr(Back && !Mixed) {
        gemm.reverse(pairs,k,cols,basis,p,g.dradial,basis,static_cast<R*>(nullptr));
        geom::gaussian<true,false><<<(pairs+w-1)/w,32*w,0,st>>>(g,disp,basis,dvec);
    } else if constexpr(Back) {
        geom::bias_grad<<<geom::scalar/32,32*w,0,st>>>(grid,g.radial.v,gp+k*cols);
        gemm.reverse(pairs,k,cols,basis,p,g.dradial,View<R>{},gp);
    }
}
} // namespace loup_f::facto
