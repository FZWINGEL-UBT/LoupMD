#pragma once
#include "f4_radial.cuh"

// Include after mirap_moments.cuh. Use the same unit Schmidt basis for the
// atom reduction, queries and ridge controls: Y_l(u).Y_l(v) = P_l(u.v).
namespace loup_f::f4 {
template<int L,class N>
__device__ __forceinline__ void harmonic(N x,N y,N z,N* h) {
    static_assert(L>=2 && L<=4);
    h[0]=N(1);
    if constexpr(L==2) {
        N v[15];
        mirap::moment::harmonics<false>(x,y,z,v);
        #pragma unroll
        for(int k=0;k<8;++k)h[k+1]=v[k];
    } else mirap::moment::harmonics<L==4>(x,y,z,h+1);
}

template<int L,class R>
__device__ __forceinline__ void harmonic_back(R x,R y,R z,const R* dh,R* dn) {
    static_assert(L>=2 && L<=4);
    if constexpr(L==2) {
        R v[15]={};
        #pragma unroll
        for(int k=0;k<8;++k)v[k]=dh[k+1];
        mirap::moment::direction_grad<false>(x,y,z,v,dn);
    } else mirap::moment::direction_grad<L==4>(x,y,z,dh+1,dn);
}

namespace moment_detail {
constexpr int even=0,odd=36,raw=102,geo4=174,width=183;
// E: 0,2. O: 0,1,3. Each row is [mass, four signed values, dispersion].
__device__ constexpr int angular_index(bool o,int m) {
    return o ? (m<4 ? m : m+5) : (m ? m+3 : 0);
}

// One CTA owns an entire receiver. Stage only the two factors, for up to
// 32 edges at a time. Warp 0 supplies Y; three warps supply raw chemistry;
// contrast adds one warp per bank. Odd pitch avoids conflicts on the edge
// writes. The dot products then use shared broadcasts, not a triplet tape.
constexpr int tile=32,chem=25,envelope=33,bank=34;
template<bool Contrast> constexpr int pitch=Contrast ? 47 : 35;

template<bool Contrast,bool Dispersion,class N,class R>
__device__ __forceinline__ void factors(Plan a,const Batch<N,R>& b,int i,int e,int warp,N* row) {
    const N* d=b.d+size_t(e)*3;
    N x=d[0],y=d[1],z=d[2],r2=x*x+y*y+z*z;
    const bool live=num_val(r2)>R(0) && num_val(r2)<R(36);
    if(!live) {
        // Skin entries have no radial projection. Zero both factors rather
        // than loading an unwritten channel in the receiver dot product.
        for(int k=warp;k<pitch<Contrast>;k+=blockDim.x/32)row[k]=N(0);
        return;
    }
    N r=num_sqrt(r2),slope,chi=cutoff(r,R(6),slope);
    if(!warp) {
        N inv=N(1)/r,h[25];
        harmonic<4>(x*inv,y*inv,z*inv,h);
        #pragma unroll
        for(int k=0;k<25;++k)row[k]=h[k];
        if constexpr(!Contrast)row[envelope]=chi;
        return;
    }
    Spline<N,R> spline(a,b,i,b.dst[e],r);
    if(warp<=3) {
        const int base=3*(warp-1);
        #pragma unroll
        for(int k=0;k<3;++k)if(base+k<8)
            row[chem+base+k]=chi*num_tanh(spline.eval(base+k));
    } else if constexpr(Contrast) {
        const int o=warp-4;
        N w=chi*num_sigmoid(spline.eval(32+o)),q(0);
        N* p=row+bank+6*o;
        p[0]=w;
        #pragma unroll
        for(int k=0;k<4;++k) {
            N v=num_tanh(spline.eval(8+4*o+k));
            p[1+k]=w*v;
            if constexpr(Dispersion)q+=v*v;
        }
        if constexpr(Dispersion)p[5]=w*q;
        if(!o)row[envelope]=chi;
    }
}

template<bool Contrast,bool Dispersion,class N,class R>
__global__ void accumulate(Plan a,Batch<N,R> b,N* mom) {
    extern __shared__ double f4_moment_tile[];
    N* rows=reinterpret_cast<N*>(f4_moment_tile);
    const int i=blockIdx.x,t=threadIdx.x,warp=t/32,lane=t%32;
    N* out=mom+size_t(i)*width;
    // Pack the 81 common outputs first. Local/ridge need only the 16
    // geometric mass slots: skip O's duplicate scalar and all chemistry.
    int k=t<81 ? raw+t : t-81;
    if constexpr(!Contrast) {
        if(t<raw && (t%6 || t==odd))out[t]=N(0);
        if(t>=81)k=6*(t-81+(t>=87));
    }
    bool active=t<(Contrast ? width : 97);
    int h,c;
    if(k>=geo4) {
        h=16+k-geo4;c=envelope;
    } else if(k>=raw) {
        h=(k-raw)/8;c=chem+(k-raw)%8;
    } else {
        h=angular_index(k>=odd,(k>=odd ? k-odd : k)/6);
        if constexpr(Contrast) {
            c=bank+6*(k>=odd)+k%6;
            if constexpr(!Dispersion)if(k%6==5)active=false;
        } else {
            c=envelope;
            if(!k && a.bridge())active=false;
        }
    }
    N acc(0);
    const int end=b.ptr[i+1];
    for(int first=b.ptr[i];first<end;first+=tile) {
        const int count=end-first<tile ? end-first : tile;
        if(lane<count)factors<Contrast,Dispersion>(a,b,i,first+lane,warp,rows+lane*pitch<Contrast>);
        __syncthreads();
        if(active) {
            #pragma unroll 4
            for(int j=0;j<count;++j) {
                const N* p=rows+j*pitch<Contrast>;
                acc+=p[h]*p[c];
            }
        }
        __syncthreads();
    }
    if(t<(Contrast ? width : 97))out[k]=acc;
}

// Pull back a single column of an outer product. The Dual pass only needs
// parameter adjoints; Y and chi still carry their displacement tangents.
template<int Bank,class N,class R>
__device__ __forceinline__ N column(const N* g,const N* h,N amplitude,R* dh) {
    constexpr int rows=Bank==raw ? 9 : Bank==odd ? 11 : 6;
    constexpr int stride=Bank==raw ? 8 : 6;
    N dot(0);
    #pragma unroll
    for(int m=0;m<rows;++m) {
        int j=Bank==raw ? m : angular_index(Bank==odd,m);
        N seed=g[Bank+m*stride];
        dot+=seed*h[j];
        if constexpr(std::is_same_v<N,R>)if(j)dh[j]+=seed*amplitude;
    }
    return dot;
}

template<int Bank,bool Dispersion,class N,class R>
__device__ __forceinline__ N pull_bank(const Spline<N,R>& s,const N* g,const N* h,
                                       N chi,N slope,R* dh) {
    constexpr int o=Bank==odd,first=8+4*o;
    N prob=num_sigmoid(s.eval(32+o)),w=chi*prob;
    N y[4],q(0);
    #pragma unroll
    for(int k=0;k<4;++k) {
        y[k]=num_tanh(s.eval(first+k));
        if constexpr(Dispersion)q+=y[k]*y[k];
    }
    N dw=column<Bank>(g,h,w,dh),dq(0),dr(0);
    if constexpr(Dispersion) {
        dq=column<Bank>(g+5,h,w*q,dh);
        dw+=dq*q;
    }
    #pragma unroll
    for(int k=0;k<4;++k) {
        N v=y[k],dy=column<Bank>(g+1+k,h,w*v,dh);
        dw+=dy*v;
        if constexpr(Dispersion)dy+=R(2)*v*dq;
        dr+=s.back(first+k,w*dy*(R(1)-v*v));
    }
    return dr+s.back(32+o,dw*w*(R(1)-prob))+slope*prob*dw;
}

// One writer per directed displacement. Share the 183 adjoints within the
// receiver and replay its six live spline controls rather than saving edges.
template<bool Contrast,bool Dispersion,class N,class R>
__global__ void pull(Plan a,Batch<N,R> b,const N* dmom) {
    constexpr bool primal=std::is_same_v<N,R>;
    extern __shared__ double f4_moment_seed[];
    N* g=reinterpret_cast<N*>(f4_moment_seed);
    const int i=blockIdx.x,begin=b.ptr[i],end=b.ptr[i+1];
    if(begin==end)return;
    for(int k=threadIdx.x;k<width;k+=blockDim.x)g[k]=dmom[size_t(i)*width+k];
    __syncthreads();
    for(int e=begin+threadIdx.x;e<end;e+=blockDim.x) {
        const size_t off=size_t(e)*3;
        N x=b.d[off],y=b.d[off+1],z=b.d[off+2],r2=x*x+y*y+z*z;
        if(num_val(r2)<=R(0) || num_val(r2)>=R(36))continue;
        N r=num_sqrt(r2),inv=N(1)/r,slope,chi=cutoff(r,R(6),slope);
        x*=inv;y*=inv;z*=inv;
        constexpr int L=primal ? 4 : Contrast ? 3 : 2;
        N h[(L+1)*(L+1)];
        harmonic<L>(x,y,z,h);
        R dh[25]={};
        Spline<N,R> s(a,b,i,b.dst[e],r);
        N dr(0),dchi(0);
        #pragma unroll 2
        for(int k=0;k<8;++k) {
            N v=num_tanh(s.eval(k)),dv=column<raw>(g+k,h,chi*v,dh);
            dr+=s.back(k,chi*dv*(R(1)-v*v));
            dchi+=dv*v;
        }
        if constexpr(Contrast) {
            dr+=pull_bank<even,Dispersion>(s,g,h,chi,slope,dh);
            dr+=pull_bank<odd,Dispersion>(s,g,h,chi,slope,dh);
        } else if constexpr(primal) {
            // No O scalar: the only geometric coordination scalar is A's E0.
            if(!a.bridge())dchi+=g[even];
            #pragma unroll
            for(int j=1;j<16;++j) {
                int k=j<4 ? odd+6*j : j<9 ? even+6*(j-3) : odd+6*(j-5);
                dchi+=g[k]*h[j];dh[j]+=g[k]*chi;
            }
        }
        if constexpr(primal) {
            #pragma unroll
            for(int m=0;m<9;++m) {
                dchi+=g[geo4+m]*h[16+m];dh[16+m]=g[geo4+m]*chi;
            }
            dr+=slope*dchi;
            R dn[3];
            harmonic_back<4>(x,y,z,dh,dn);
            R radial_part=dr-inv*(x*dn[0]+y*dn[1]+z*dn[2]);
            b.dd[off]+=radial_part*x+inv*dn[0];
            b.dd[off+1]+=radial_part*y+inv*dn[1];
            b.dd[off+2]+=radial_part*z+inv*dn[2];
        }
    }
}

template<bool Back,bool Contrast,bool Dispersion,class N,class R>
inline void launch(Plan a,const Batch<N,R>& b,const Tape<N>& t,cudaStream_t st) {
    if constexpr(Back)pull<Contrast,Dispersion><<<b.n,64,width*sizeof(N),st>>>(a,b,t.dmom);
    else accumulate<Contrast,Dispersion><<<b.n,Contrast ? 192 : 128,tile*pitch<Contrast>*sizeof(N),st>>>(a,b,t.mom);
}
} // namespace moment_detail

template<bool Back,class N,class R>
inline void moments(const Plan& a,const Layout&,const Batch<N,R>& b,const Tape<N>& t,cudaStream_t st) {
    if(!b.n)return;
    if(!a.bridge() || a.ridge())moment_detail::launch<Back,false,false>(a,b,t,st);
    else if(a.dispersion())moment_detail::launch<Back,true,true>(a,b,t,st);
    else moment_detail::launch<Back,true,false>(a,b,t,st);
}
} // namespace loup_f::f4
