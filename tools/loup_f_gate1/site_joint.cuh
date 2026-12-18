#pragma once
// V42: a residual on all standardized Gram/Gaunt site inputs, not an
// additional pair energy. Directed aggregation as in Gilmer et al., ICML
// 2017; the rank-four bounded product and its normalization are specific
// to this experiment. Included inside loup_f_g1 after the site primitives.
namespace site_joint {
constexpr int D=SiteD::D, K=4, C=K+2*K*D;
static_assert(C+K*D==SITE_JOINT_PARAMS);

template<class T> struct State {
    T z[2*K], slope[2*K], num[K], den;
    T dz[2*K], dnum[K], dden;
};

template<class T> __device__ __forceinline__ T bounded(T t,T& slope) {
    T inv=num_rsqrt(T(1)+t*t);
    slope=inv*inv*inv;
    return t*inv;
}

// h=(1-|d/rc|^2)^3. On reverse, return the coefficient of d/rc in
// dL/d(d/rc); the denominator term is just as position-dependent as h*z.
template<bool Back,class T>
__device__ __forceinline__ T edge(T a,const State<T>& i,const State<T>& j,T* receiver,T* sender) {
    T h=a*a*a, dh(0);
    if constexpr (Back) dh=i.dden;
    #pragma unroll
    for(int k=0;k<K;++k) {
        T slope, r=i.z[k], s=j.z[k+K], y=bounded(T(2)*r*s,slope);
        if constexpr (Back) {
            T d=T(2)*h*i.dnum[k]*slope;
            receiver[k]+=d*s;
            sender[k]+=d*r;
            dh+=i.dnum[k]*y;
        } else receiver[k]+=h*y;
    }
    return -T(6)*a*a*dh;
}

// One warp projects eight independent directions. The original x is
// retained only for the mixed parameter pullback, never reconstructed
// from the rounded residual. Forward MD needs no copy of x.
template<bool Back,class T,class Tape,class R>
__global__ void project(int n,const R* p,Tape* tape,State<T>* states,T* saved,
                        R* grad,LoupFConfig cfg) {
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32, lane=threadIdx.x&31;
    if(i>=n)return;
    auto& t=tape[i];auto& u=states[i];
    if constexpr (!Back) {
        int row=lane/4;
        T y(0);
        #pragma unroll 4
        for(int d=lane%4;d<D;d+=4) {
            T x=t.in[d];
            if(!row && saved) saved[size_t(i)*D+d]=x;
            y+=x*p[K+row*D+d];
        }
        y=subwarp_sum(y,0xffffffff,4);
        if(!(lane%4)) u.z[row]=bounded(y,u.slope[row]);
        if(lane<K)u.num[lane]=T(0);
        if(!lane)u.den=T(0);
    } else {
        for(int d=lane;d<D;d+=32) {
            T g=t.dh[d];
            #pragma unroll
            for(int k=0;k<2*K;++k) {
                T v=u.dz[k]*u.slope[k];
                int o=K+k*D+d;
                g+=v*p[o];
                if(grad) atomic_add_pgrad(grad+o,v*saved[size_t(i)*D+d]);
            }
            // V44 branches after standardization. The dense and packet
            // adjoints have consumed t.in; reuse it for the ACE adjoint,
            // without dividing by the canonical input scale.
            if(cfg.ace_backbone)t.in[d]=g;
            t.dh[d]=g*R(cfg.istd1[d]);
        }
    }
}

template<bool Back,class T,class Tape,class R>
__global__ void feedback(int n,const R* p,Tape* tape,State<T>* states,R* grad) {
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32, lane=threadIdx.x&31;
    if(i>=n)return;
    auto& t=tape[i];auto& u=states[i];
    T inv=T(1)/(T(1)+u.den);
    if constexpr (!Back) {
        T out[K];
        #pragma unroll
        for(int k=0;k<K;++k) {
            T slope;
            out[k]=p[k]*bounded(T(2)*u.num[k]*inv,slope);
        }
        for(int d=lane;d<D;d+=32) {
            T x=t.in[d];
            #pragma unroll
            for(int k=0;k<K;++k)x+=out[k]*p[C+k*D+d];
            t.in[d]=x;
        }
    } else {
        int k=lane/8;
        T dot(0),slope,m=u.num[k]*inv,y=bounded(T(2)*m,slope);
        #pragma unroll
        for(int d=lane%8;d<D;d+=8) {
            T g=t.dh[d];
            int o=C+k*D+d;
            dot+=g*p[o];
            if(grad)atomic_add_pgrad(grad+o,g*(p[k]*y));
        }
        dot=subwarp_sum(dot,0xffffffff,8);
        T dn=T(2)*p[k]*dot*slope*inv;
        if(!(lane%8)) {
            if(grad)atomic_add_pgrad(grad+k,dot*y);
            u.dnum[k]=dn;
        }
        T dd=subwarp_sum(!(lane%8) ? -m*dn : T(0),0xffffffff,32);
        if(!lane)u.dden=dd;
        if(lane<2*K)u.dz[lane]=T(0);
    }
}

// Training receives flat directed edges (multiple disconnected frames).
// Parameter derivatives from F and strain use dual over this same VJP.
template<bool Back,class T,class R>
__global__ void exchange(int ne,const int* src,const int* dst,const int* frame,
        const R* disp,R inv,const R* dr,const R* eps,State<T>* state,R* F,R* W) {
    int e=blockIdx.x*blockDim.x+threadIdx.x;
    if(e>=ne)return;
    int i=src[e], j=dst[e], fr=frame[e];
    T d[3];
    load_edge_d<T>(e,i,j,fr,disp,dr,eps,d[0],d[1],d[2]);
    T u[3]={d[0]*inv,d[1]*inv,d[2]*inv};
    T a=T(1)-(u[0]*u[0]+u[1]*u[1]+u[2]*u[2]);
    if(num_val(a)<=R(0))return;
    T r[K]={},s[K]={};
    T scale=edge<Back>(a,state[i],state[j],r,s);
    if constexpr (Back) {
        #pragma unroll
        for(int k=0;k<K;++k) {
            atomic_add_num(&state[i].dz[k],r[k]);
            atomic_add_num(&state[j].dz[K+k],s[k]);
        }
        if constexpr (std::is_same_v<T,R>) {
            for(int k=0;k<3;++k) {
                T g=scale*u[k]*inv;
                atomic_add_real(F+3*i+k,g);
                atomic_add_real(F+3*j+k,-g);
                atomic_add_real(W+6*fr+k,g*d[k]);
            }
            atomic_add_real(W+6*fr+3,scale*u[0]*u[1]);
            atomic_add_real(W+6*fr+4,scale*u[0]*u[2]);
            atomic_add_real(W+6*fr+5,scale*u[1]*u[2]);
        }
    } else {
        for(int k=0;k<K;++k)atomic_add_num(&state[i].num[k],r[k]);
        atomic_add_num(&state[i].den,a*a*a);
    }
}

// Generic reference: keep the unmodified V/Q packet derivatives across
// the inter-atom barrier, just as in the production warp site tape.
template<class T> struct Reference {
    T in[D],dh[D],dv[3][6],dq[5][6],dg[10];
};
} // namespace site_joint
