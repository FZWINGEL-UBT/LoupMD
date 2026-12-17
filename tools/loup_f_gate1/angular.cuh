#pragma once
// V43. Equivariant neighbor messages in the spirit of PaiNN (Schütt et
// al., https://arxiv.org/abs/2102.03150) and O(3) tensor products (Batzner
// et al., https://doi.org/10.1038/s41467-022-29939-5). Unlike V28, these
// are uncontracted S1-D densities, not the output of the invariant MLP.
// Included in loup_f_g1 after the orthonormal q_apply / q_project pair.
namespace angular {
constexpr int K=2, width=20;
using L=EdgeS1D;
static_assert(L::R1==6 && L::R2==6);

// One record per (atom, rank). M and its coordination become the message
// and inverse norm, then their two adjoints. No edge state survives a pass.
template<class T> struct State {
    T role[2][8], inv[2], m[8], norm, bar[2][8];
};

__device__ constexpr int slot(int k,int a) {
    return a<3 ? L::OFF1+3*k+a : L::OFF2+5*k+a-3;
}

// Source and destination channels are disjoint. Two lanes share a site,
// reducing over ranks before the single update of each raw moment.
template<bool Back,class T,class R,bool Scatter=false>
__global__ void project(int n,const int* species,const R* p,const T* X,T* G,State<T>* buf,R* gp) {
    int id=blockIdx.x*blockDim.x+threadIdx.x, i=id/K, lane=id%K;
    if(i>=n)return;
    const unsigned mask=3u<<(threadIdx.x&30);
    int base=(K*species[i]+lane)*width;
    auto& w=buf[id];
    const T* x=X+size_t(i)*L::M1;
    T z[2][8]{};
    #pragma unroll
    for(int s=0;s<2;++s) {
        if constexpr (!Back) {
            #pragma unroll
            for(int k=0;k<4;++k) {
                #pragma unroll
                for(int a=0;a<8;++a)z[s][a]+=x[slot(k,a)]*p[base+8*s+4*(a>=3)+k];
            }
            T sq(R(.0625));
            #pragma unroll
            for(int a=0;a<8;++a)sq+=z[s][a]*z[s][a];
            T inv=num_rsqrt(sq);
            w.inv[s]=inv;
            #pragma unroll
            for(int a=0;a<8;++a)w.role[s][a]=z[s][a]*inv;
        } else {
            T dot(0);
            #pragma unroll
            for(int a=0;a<8;++a)dot+=w.role[s][a]*w.bar[s][a];
            #pragma unroll
            for(int a=0;a<8;++a)z[s][a]=w.inv[s]*(w.bar[s][a]-dot*w.role[s][a]);
        }
    }
    if constexpr (!Back) {
        if constexpr (Scatter) {
            w.norm=T(0);
            for(int a=0;a<8;++a)w.m[a]=T(0);
        }
    } else {
        #pragma unroll
        for(int k=0;k<4;++k) {
            T dw[4]{};
            #pragma unroll
            for(int a=0;a<8;++a) {
                int o=base+4*(a>=3)+k;
                T dx=p[o]*z[0][a]+p[o+8]*z[1][a];
                dx=subwarp_sum(dx,mask,K);
                if(lane==a%K)G[size_t(i)*L::M1+slot(k,a)]+=dx;
                if(gp)for(int s=0;s<2;++s)dw[2*s+(a>=3)]+=x[slot(k,a)]*z[s][a];
            }
            if(gp)for(int q=0;q<4;++q)atomic_add_pgrad(gp+base+4*q+k,dw[q]);
        }
    }
}

template<bool Back,class T,class R,bool Scatter=false>
__global__ void feedback(int n,const int* species,const R* p,T* X,const T* G,State<T>* buf,R* gp) {
    int id=blockIdx.x*blockDim.x+threadIdx.x,i=id/K,lane=id%K;
    if(i>=n)return;
    const unsigned mask=3u<<(threadIdx.x&30);
    int base=(K*species[i]+lane)*width+16;
    auto& w=buf[id];
    if constexpr (!Back) {
        T sq=T(1)+w.norm;
        #pragma unroll
        for(int a=0;a<8;++a)sq+=w.m[a]*w.m[a];
        T inv=num_rsqrt(sq);
        w.norm=inv;
        #pragma unroll
        for(int a=0;a<8;++a) {
            T y=w.m[a]*inv;
            w.m[a]=y;
            #pragma unroll
            for(int k=0;k<2;++k) {
                T sum=subwarp_sum(y*p[base+2*(a>=3)+k],mask,K);
                if(lane==k)X[size_t(i)*L::M1+slot(4+k,a)]+=sum;
            }
        }
    } else {
        T dy[8]{},dot(0);
        #pragma unroll
        for(int k=0;k<2;++k) {
            T dw[2]{};
            #pragma unroll
            for(int a=0;a<8;++a) {
                T g=G[size_t(i)*L::M1+slot(4+k,a)];
                dy[a]+=p[base+2*(a>=3)+k]*g;
                if(gp)dw[a>=3]+=g*w.m[a];
            }
            if(gp)for(int q=0;q<2;++q)atomic_add_pgrad(gp+base+2*q+k,dw[q]);
        }
        #pragma unroll
        for(int a=0;a<8;++a)dot+=dy[a]*w.m[a];
        T inv=w.norm;
        w.norm=-R(.5)*dot*inv*inv;
        #pragma unroll
        for(int a=0;a<8;++a) {
            w.m[a]=inv*(dy[a]-dot*w.m[a]);
            if constexpr (Scatter)w.bar[0][a]=w.bar[1][a]=T(0);
        }
    }
}

// Directed i <- j. NeedR/NeedS let the MD owner gather only its own
// receiver or sender adjoint. The training scatter computes both at once.
template<bool Back,bool NeedR,bool NeedS,class T,class R>
__device__ __forceinline__ void edge(const State<T>& i,const State<T>& j,const R* p,
        const T* u,T a,T* r,T* s,T* du,R* grad) {
    const T* x=i.role[0]; const T* y=j.role[1];
    T t=T(1)-R(2)*a, h=a*a*a;
    T f[4];
    #pragma unroll
    for(int k=0;k<4;++k)f[k]=p[2*k]+t*p[2*k+1];
    T dot(0);
    #pragma unroll
    for(int k=0;k<8;++k)dot+=x[k]*y[k];
    T inv=num_rsqrt(T(1)+R(4)*dot*dot),gate=T(1)+dot*inv,g=h*gate;
    T qu[3],vu[5];
    q_apply(y+3,u,qu);
    q_project(y,u,vu);
    if constexpr (!Back) {
        for(int k=0;k<3;++k)r[k]+=g*(f[0]*y[k]+f[1]*qu[k]);
        for(int k=0;k<5;++k)r[3+k]+=g*(f[2]*y[3+k]+f[3]*vu[k]);
    } else {
        T df[4]{},dgate(0);
        #pragma unroll
        for(int k=0;k<3;++k) {df[0]+=i.m[k]*y[k];df[1]+=i.m[k]*qu[k];}
        #pragma unroll
        for(int k=0;k<5;++k) {df[2]+=i.m[3+k]*y[3+k];df[3]+=i.m[3+k]*vu[k];}
        #pragma unroll
        for(int k=0;k<4;++k)dgate+=df[k]*f[k];
        const T d=inv*inv*inv*h*dgate;
        if constexpr (NeedR)for(int k=0;k<8;++k)r[k]+=d*y[k];
        if constexpr (NeedS) {
            T v[3],q[5];
            q_apply(i.m+3,u,v);
            q_project(i.m,u,q);
            for(int k=0;k<3;++k)s[k]+=d*x[k]+g*(f[0]*i.m[k]+f[3]*v[k]);
            for(int k=0;k<5;++k)s[3+k]+=d*x[3+k]+g*(f[2]*i.m[3+k]+f[1]*q[k]);
        }
        if constexpr(std::is_same_v<T,R>) {
            T dt(0),dv[3],dq[3];
            for(int k=0;k<4;++k)dt+=df[k]*p[2*k+1];
            T radial=R(4)*g*dt-R(6)*a*a*(gate*dgate+i.norm);
            q_apply(y+3,i.m,dv);
            q_apply(i.m+3,y,dq);
            for(int k=0;k<3;++k)du[k]=radial*u[k]+g*(f[1]*dv[k]+f[3]*dq[k]);
        } else {
            R row[8];
            #pragma unroll
            for(int k=0;k<4;++k) {
                T v=g*df[k];
                row[2*k]=v.d;row[2*k+1]=(v*t).d;
            }
            add_shared_gradient(__activemask()==0xffffffffu,grad,row);
        }
    }
}

// Flat directed trainer list, disconnected frames. All lanes in a warp
// share one radial row. The positional adjoint is only needed on the
// primal; the loss direction is already in both roles and in u on dual.
template<bool Back,class T,class R>
__global__ void exchange(int ne,const int* src,const int* dst,const int* frame,
        const R* disp,R inv,const R* dr,const R* eps,State<T>* states,const R* p,
        R* F,R* W,R* grad) {
    int e=blockIdx.x*blockDim.x+threadIdx.x, rank=blockIdx.y;
    if(e>=ne)return;
    int i=src[e],j=dst[e],fr=frame[e];
    T u[3];
    load_edge_d<T>(e,i,j,fr,disp,dr,eps,u[0],u[1],u[2]);
    for(int k=0;k<3;++k)u[k]=u[k]*inv;
    T a=T(1)-(u[0]*u[0]+u[1]*u[1]+u[2]*u[2]);
    if(num_val(a)<=R(0))return;
    T r[8]{},s[8]{},du[3];
    auto& x=states[i*K+rank];auto& y=states[j*K+rank];
    edge<Back,true,true>(x,y,p+8*rank,u,a,r,s,du,grad ? grad+8*rank : nullptr);
    if constexpr (Back) {
        #pragma unroll
        for(int k=0;k<8;++k) {
            atomic_add_num(&x.bar[0][k],r[k]);
            atomic_add_num(&y.bar[1][k],s[k]);
        }
        if constexpr (std::is_same_v<T,R>) {
            for(int k=0;k<3;++k) {
                atomic_add_real(F+3*i+k,du[k]*inv);
                atomic_add_real(F+3*j+k,-du[k]*inv);
                atomic_add_real(W+6*fr+k,du[k]*u[k]);
            }
            atomic_add_real(W+6*fr+3,du[0]*u[1]);
            atomic_add_real(W+6*fr+4,du[0]*u[2]);
            atomic_add_real(W+6*fr+5,du[1]*u[2]);
        }
    } else {
        for(int k=0;k<8;++k)atomic_add_num(&x.m[k],r[k]);
        atomic_add_num(&x.norm,a*a*a);
    }
}

template<bool Back,class T,class R>
inline void train(const LoupFConfig& c,const DevBatch<R>& b,const R* p,T* X,T* G,
                  void* tmp,const R* dr,const R* eps,R* F,R* W,R* grad) {
    if(!c.angular_transport || !b.E1)return;
    int blocks=(K*b.N+127)/128,off=c.angular_offset(0),rad=c.angular_offset(c.S);
    State<T>* state=static_cast<State<T>*>(tmp);
    R* gp=grad ? grad+off : nullptr;
    if constexpr (Back)
        feedback<true,T,R,true><<<blocks,128>>>(b.N,b.atom_sp,p+off,X,G,state,gp);
    else
        project<false,T,R,true><<<blocks,128>>>(b.N,b.atom_sp,p+off,X,G,state,gp);
    exchange<Back><<<dim3((b.E1+127)/128,K),128>>>(b.E1,b.e1_i,b.e1_j,b.e1_fr,b.e1_d,
        R(1/c.rc1),dr,eps,state,p+rad,F,W,grad ? grad+rad : nullptr);
    if constexpr (Back)
        project<true,T,R,true><<<blocks,128>>>(b.N,b.atom_sp,p+off,X,G,state,gp);
    else
        feedback<false,T,R,true><<<blocks,128>>>(b.N,b.atom_sp,p+off,X,G,state,gp);
}
} // namespace angular
