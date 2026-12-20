#pragma once
// Included inside loup_f_g1. Wu et al., arXiv:2612.16718, S1A (S2–S6),
// Table S2 and Algorithm S1. MIRAP-S: one directed CSR including images,
// two envelopes, no displacement rescaling or neighbour cap. Unlike S1,
// MD gathers the two directed gradients together, without force atomics.
namespace mirap {
namespace moment {
constexpr int stride=100, coeffs=9*24;

// A species row consists of [k][16 radial | 8 angular]. One thread per
// (species, channel) compiles the complete FiLM polynomial. The sender
// alone chooses the row; neither the centre nor the head enters S4.
template<int W,class R>
__global__ void compile(int S,const R* p,R* C) {
    int id=blockDim.x*blockIdx.x+threadIdx.x;
    if(id>=S*W)return;
    int t=id/W,c=id%W;
    const R* v=p+9*W;
    const R* gamma=v+36;
    const R* beta=gamma+S*W;
    const R* u=beta+S*W+4*id;
    #pragma unroll
    for(int k=0;k<9;++k) {
        R z=(R(1)+gamma[id])*p[k*W+c]+(k==0 ? beta[id] : R(0));
        #pragma unroll
        for(int m=0;m<4;++m)z+=u[m]*v[k*4+m];
        C[t*coeffs+k*24+c]=z;
    }
}

// Evaluate chi as a squared half-angle sine to avoid 1+cos cancellation
// at the cutoff. The same derivative drives force and directional tangents.
template<int Cut,bool Slope,class T>
struct Basis {
    using R=typename ScalarOf<T>::type;
    T chi,value[9];
    R dchi,der[9];
    __device__ __forceinline__ explicit Basis(T r) {
        constexpr R rate=R(3.14159265358979323846264338327950288/Cut);
        T t=(R(Cut)-r)*R(1./Cut);
        // pi-scaled trig avoids the generic argument-reduction slow path
        // and its local-memory stack, and reuses the Chebyshev argument.
        R half=R(.5)*num_val(t),s,c;
        if constexpr(std::is_same_v<R,float>)sincospif(half,&s,&c);
        else sincospi(half,&s,&c);
        dchi=-rate*s*c;
        if constexpr(std::is_same_v<T,R>)chi=s*s;
        else chi=T(s*s,dchi*r.d);
        T y=R(2)*t*t-R(1),prev(1),cur=y;
        R dy=R(-4./Cut)*num_val(t),dp=0,dc=dy;
        value[0]=chi;
        if constexpr(Slope)der[0]=dchi;
        #pragma unroll
        for(int k=1;k<9;++k) {
            T f=R(.5)*(cur+R(1));
            value[k]=chi*f;
            if constexpr(Slope) {
                der[k]=dchi*f+R(.5)*chi*dc;
                R dn=R(2)*(dy*cur+y*dc)-dp;
                dp=dc;dc=dn;
            }
            T next=R(2)*y*cur-prev;
            prev=cur;cur=next;
        }
    }
    __device__ __forceinline__ T dot(const R* w) const {
        T z(0);
        #pragma unroll
        for(int k=0;k<9;++k)z+=w[k*24]*value[k];
        return z;
    }
    __device__ __forceinline__ R slope(const R* w) const {
        R z=0;
        #pragma unroll
        for(int k=0;k<9;++k)z+=w[k*24]*der[k];
        return z;
    }
};

// Real Schmidt basis, m=-l,...,+l, no Condon–Shortley phase as in
// mushroomfire/mirap v1.0.0 mirap/harmonics.py. These are unit-vector
// polynomials, with the tangential projection applied AFTER the adjoint.
template<class R> struct Schmidt {
    static constexpr R a=R(1.73205080756887729353), b=R(.79056941504209483299),
                       c=R(3.87298334620741688518), d=R(.61237243569579452455);
};
template<class T>
__device__ __forceinline__ void harmonics(T x,T y,T z,T* h) {
    using R=typename ScalarOf<T>::type;
    using S=Schmidt<R>;
    T xx=x*x,yy=y*y,zz=z*z,xy=x*y;
    h[0]=y; h[1]=z; h[2]=x;
    h[3]=S::a*xy; h[4]=S::a*y*z; h[5]=R(1.5)*zz-R(.5);
    h[6]=S::a*x*z; h[7]=(R(.5)*S::a)*(xx-yy);
    h[8]=S::b*y*(R(3)*xx-yy); h[9]=S::c*xy*z;
    h[10]=S::d*y*(R(5)*zz-R(1)); h[11]=R(.5)*z*(R(5)*zz-R(3));
    h[12]=S::d*x*(R(5)*zz-R(1)); h[13]=(R(.5)*S::c)*z*(xx-yy);
    h[14]=S::b*x*(xx-R(3)*yy);
}
template<class R>
__device__ __forceinline__ void direction_grad(R x,R y,R z,const R* h,R* g) {
    using S=Schmidt<R>;
    R p=R(3)*S::b*(x*x-y*y),q=R(6)*S::b*x*y,t=S::d*(R(5)*z*z-R(1));
    g[0]=h[2]+S::a*(y*h[3]+z*h[6]+x*h[7])+q*h[8]+p*h[14]+t*h[12]
         +S::c*z*(y*h[9]+x*h[13]);
    g[1]=h[0]+S::a*(x*h[3]+z*h[4]-y*h[7])+p*h[8]-q*h[14]+t*h[10]
         +S::c*z*(x*h[9]-y*h[13]);
    g[2]=h[1]+S::a*(y*h[4]+x*h[6])+R(3)*z*h[5]+(R(7.5)*z*z-R(1.5))*h[11]
         +R(10)*S::d*z*(y*h[10]+x*h[12])+S::c*(x*y*h[9]+R(.5)*(x*x-y*y)*h[13]);
}

// One warp per atom. Four independent neighbour streams each carry eight
// channels. The angular polynomial is evaluated once per channel for all
// three degrees, whose widths are prefixes of 8. No edge feature tape.
__device__ __forceinline__ int width(int h) {return h<3 ? 8 : h<8 ? 6 : 4;}
__device__ __forceinline__ int offset(int h) {return h<3 ? 16+h*8 : h<8 ? 40+(h-3)*6 : 70+(h-8)*4;}
template<class T>
__device__ __forceinline__ T streams(T v) {
    #pragma unroll
    for(int bit=16;bit>=8;bit>>=1) {
        if constexpr(std::is_same_v<T,typename ScalarOf<T>::type>)
            v+=__shfl_xor_sync(0xffffffff,v,bit);
        else {
            v.v+=__shfl_xor_sync(0xffffffff,v.v,bit);
            v.d+=__shfl_xor_sync(0xffffffff,v.d,bit);
        }
    }
    return v;
}
struct MD {
    const uint32_t* col;
    const float4* vec;
    __device__ __forceinline__ int load(int e,int,float& x,float& y,float& z) const {
        float4 v=vec[e]; x=v.x;y=v.y;z=v.z;
        return col[e];
    }
};
template<class T,class R,class Edges>
__global__ void accumulate(int n,const int* sp,const int* row,Edges edges,const R* C,T* a) {
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x%32,c=lane%8;
    if(i>=n)return;
    T rad[2]={},ang[15]={},s0(0),sa(0);
    for(int e=row[i]+lane/8;e<row[i+1];e+=4) {
        T x,y,z;
        int j=edges.load(e,i,x,y,z);
        T r2=x*x+y*y+z*z;
        if(num_val(r2)<=0 || num_val(r2)>=36)continue;
        T r=num_sqrt(r2);
        const R* w=C+sp[j]*coeffs+c;
        Basis<6,false,T> phi(r);
        s0+=phi.chi*phi.chi;
        rad[0]+=phi.dot(w);rad[1]+=phi.dot(w+8);
        if(num_val(r2)<25) {
            Basis<5,false,T> psi(r);
            sa+=psi.chi*psi.chi;
            T amp=psi.dot(w+16),ir=T(1)/r,h[15];
            harmonics(x*ir,y*ir,z*ir,h);
            #pragma unroll
            for(int m=0;m<15;++m)ang[m]+=amp*h[m];
        }
    }
    s0=num_sqrt(streams(s0)+R(.25));sa=num_sqrt(streams(sa)+R(.25));
    T* dst=a+size_t(i)*stride;
    if(!lane){dst[98]=s0;dst[99]=sa;}
    T inv0=T(1)/s0;
    #pragma unroll
    for(int k=0;k<2;++k) {
        T v=streams(rad[k]);
        if(lane<8)dst[8*k+c]=v*inv0;
    }
    T inv=T(1)/sa;
    #pragma unroll
    for(int m=0;m<15;++m) {
        T v=streams(ang[m]);
        if(lane<width(m))dst[offset(m)+c]=v*inv;
    }
}

// Reverse A=B/s, s=sqrt(1/4+sum chi^2). Leave dE/dB and
// (dE/ds_explicit - A·dE/dB)/s in the consumed MD moment buffer.
template<class R>
__global__ void normalize_grad(int n,R* a,const R* da) {
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x%32;
    if(i>=n)return;
    R* v=a+size_t(i)*stride;
    const R* g=da+size_t(i)*stride;
    R inv0=R(1)/v[98],inva=R(1)/v[99],s0=0,sa=0;
    for(int k=lane;k<98;k+=32) {
        R h=g[k]*(k<16 ? inv0 : inva);
        if(k<16)s0+=h*v[k];else sa+=h*v[k];
        v[k]=h;
    }
    s0=subwarp_sum(s0,0xffffffff,32);sa=subwarp_sum(sa,0xffffffff,32);
    __syncwarp(); // All lanes read both denominators before lane zero reuses them.
    if(!lane){v[98]=(g[98]-s0)*inv0;v[99]=(g[99]-sa)*inva;}
}

// Outgoing kernel for a directed row, or deterministic MD gather. The
// reversed edge has Y_l(-u)=(-1)^l Y_l(u). Form its contribution in the
// same u coordinates, including that parity in both radial and angular
// derivatives. This shares the two bases, Y, and the direction pullback.
template<bool Gather,class R,class Edges,class F,class W>
__global__ void force(int n,const int* sp,const int* row,Edges edges,const R* C,
                      const R* grad,F* f,W* w6) {
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x%32,c=lane%8;
    if(i>=n)return;
    const R* gi=grad+size_t(i)*stride;
    const R* ci=C+sp[i]*coeffs+c;
    R sum[3]={},w[6]={};
    for(int e=row[i]+lane/8;e<row[i+1];e+=4) {
        R x,y,z;
        int j=edges.load(e,i,x,y,z);
        R r2=x*x+y*y+z*z;
        if(r2<=0 || r2>=36)continue;
        const R* gj=grad+size_t(j)*stride;
        const R* cj=C+sp[j]*coeffs+c;
        R r=num_sqrt(r2),ir=R(1)/r,ux=x*ir,uy=y*ir,uz=z*ir;
        Basis<6,true,R> phi(r);
        R dr=gi[c]*phi.slope(cj)+gi[c+8]*phi.slope(cj+8);
        if constexpr(Gather)dr+=gj[c]*phi.slope(ci)+gj[c+8]*phi.slope(ci+8);
        if(!c)dr+=(gi[98]+(Gather ? gj[98] : R(0)))*phi.chi*phi.dchi;
        R du[3]={};
        if(r2<25) {
            Basis<5,true,R> psi(r);
            R h[15],dh[15],ai=psi.dot(cj+16),aj=Gather ? psi.dot(ci+16) : R(0);
            harmonics(ux,uy,uz,h);
            R di=0,dj=0;
            #pragma unroll
            for(int m=0;m<15;++m) {
                int p=offset(m)+c;
                R a=c<width(m) ? gi[p] : R(0);
                R b=Gather && c<width(m) ? gj[p] : R(0);
                if(m<3 || m>=8)b=-b;
                di+=a*h[m];dj+=b*h[m];
                dh[m]=ai*a+aj*b;
            }
            dr+=di*psi.slope(cj+16);
            if constexpr(Gather)dr+=dj*psi.slope(ci+16);
            if(!c)dr+=(gi[99]+(Gather ? gj[99] : R(0)))*psi.chi*psi.dchi;
            direction_grad(ux,uy,uz,dh,du);
            dr-=ir*(ux*du[0]+uy*du[1]+uz*du[2]);
        }
        R g[3]={ux*dr+ir*du[0],uy*dr+ir*du[1],uz*dr+ir*du[2]};
        // Self-images have no net force but DO contribute to strain.
        if(i!=j) {
            #pragma unroll
            for(int k=0;k<3;++k) {
                sum[k]+=g[k];
                if constexpr(!Gather) {
                    unsigned mask=0xffu<<(lane&24);
                    R d=subwarp_sum(g[k],mask,8);
                    if(!c)atomic_add_real(f+3*j+k,-d);
                }
            }
        }
        w[0]+=x*g[0];w[1]+=y*g[1];w[2]+=z*g[2];
        w[3]+=y*g[0];w[4]+=z*g[0];w[5]+=z*g[1];
    }
    #pragma unroll
    for(int k=0;k<3;++k)sum[k]=subwarp_sum(sum[k],0xffffffff,32);
    #pragma unroll
    for(int k=0;k<6;++k)w[k]=subwarp_sum(w[k],0xffffffff,32);
    if(!lane) {
        if constexpr(Gather)f[i]=make_float4(sum[0],sum[1],sum[2],0.f);
        else for(int k=0;k<3;++k)atomic_add_real(f+3*i+k,sum[k]);
        // Gather visits both partners of each directed term.
        if constexpr(!Gather)w6+=6*edges.frame[i];
        for(int k=0;k<6;++k)atomic_add_real(w6+k,W(w[k])*(Gather ? W(.5) : W(1)));
    }
}
} // namespace moment

template<bool Back>
inline void moments_md(int n,const int* sp,const int* row,const uint32_t* col,const float4* vec,
                       const float* C,float* a,const float* da,float4* f,double* w6,cudaStream_t st=nullptr) {
    if(!n)return;
    const int blocks=(n+3)/4;
    moment::MD edges{col,vec};
    if constexpr(Back) {
        moment::normalize_grad<<<blocks,128,0,st>>>(n,a,da);
        moment::force<true><<<blocks,128,0,st>>>(n,sp,row,edges,C,a,f,w6);
    } else moment::accumulate<<<blocks,128,0,st>>>(n,sp,row,edges,C,a);
}
namespace moment {
// Packed training and FP64 QA use identical basis, harmonics and geometry.
// load_edge_d supplies (u_j-u_i)+U*d, including lattice-image strain.
template<class R> struct Packed {
    const int *col,*frame;
    const R *disp,*u,*U;
    template<class T>
    __device__ __forceinline__ int load(int e,int i,T& x,T& y,T& z) const {
        int j=col[e];
        load_edge_d<T>(e,i,j,frame[i],disp,u,U,x,y,z);
        return j;
    }
};

// Only d/dtheta is required in the mixed reverse. Since s is independent
// of theta, differentiate the numerator using da/s *as a Dual*; this also
// includes -da.v*s.d/s.v^2. The direct descriptor copies of s have zero
// parameter derivative. Each group folds repeated neighbour species over
// eight edges before touching dC, including repeated periodic images.
template<class R>
__global__ void mixed(int n,const int* sp,const int* row,Packed<R> edges,
                      const Dual<R>* a,const Dual<R>* da,R* dC) {
    using T=Dual<R>;
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x%32,c=lane%8;
    if(i>=n)return;
    const T* v=a+size_t(i)*stride;
    const T* g=da+size_t(i)*stride;
    T inv0=T(1)/v[98],inva=T(1)/v[99];
    T dr0=g[c]*inv0,dr1=g[8+c]*inv0,dang[15];
    #pragma unroll
    for(int m=0;m<15;++m)dang[m]=c<width(m) ? g[offset(m)+c]*inva : T(0);
    unsigned mask=0xffu<<(lane&24);
    int end=row[i+1];
    for(int base=row[i]+(lane&24);base<end;base+=32) {
        int s=base+c<end ? sp[edges.col[base+c]] : -1;
        unsigned todo=__ballot_sync(mask,s>=0);
        while(todo) {
            int t=__shfl_sync(mask,s,__ffs(todo)-1);
            unsigned same=__ballot_sync(mask,t==s);
            todo&=~same;
            T radial[9]={};
            R angular[9]={};
            bool inner=false;
            while(same) {
                int e=base+((__ffs(same)-1)&7);
                same&=same-1;
                T x,y,z;
                edges.load(e,i,x,y,z);
                T r2=x*x+y*y+z*z;
                if(r2.v<=0 || r2.v>=36)continue;
                T r=num_sqrt(r2);
                Basis<6,false,T> phi(r);
                #pragma unroll
                for(int k=0;k<9;++k)radial[k]+=phi.value[k];
                if(r2.v<25) {
                    inner=true;
                    T ir=T(1)/r,h[15],dh(0);
                    harmonics(x*ir,y*ir,z*ir,h);
                    #pragma unroll
                    for(int m=0;m<15;++m)dh+=dang[m]*h[m];
                    Basis<5,false,T> psi(r);
                    #pragma unroll
                    for(int k=0;k<9;++k)angular[k]+=(dh*psi.value[k]).d;
                }
            }
            R* dst=dC+t*coeffs+c;
            #pragma unroll
            for(int k=0;k<9;++k) {
                atomic_add_pgrad(dst+k*24,dr0*radial[k]);
                atomic_add_pgrad(dst+k*24+8,dr1*radial[k]);
                if(inner)atomic_add_real(dst+k*24+16,angular[k]);
            }
        }
    }
}

// Factor the compiled-table adjoint back through (S4) once per batch.
// Per-species derivatives are private; w and v are common to all species.
// Assign a single writer per parameter, with no atomics on shared modes.
template<int W,class R>
__global__ void uncompile(int S,const R* p,R* gp,const R* dC) {
    int id=blockDim.x*blockIdx.x+threadIdx.x;
    const R* v=p+9*W;
    const R* gamma=v+36;
    const R* u=gamma+2*S*W;
    if(id<S*W) {
        const R* z=dC+(id/W)*coeffs+id%W;
        R dg=0,du[4]={};
        #pragma unroll
        for(int k=0;k<9;++k) {
            dg+=z[k*24]*p[k*W+id%W];
            #pragma unroll
            for(int m=0;m<4;++m)du[m]+=z[k*24]*v[4*k+m];
        }
        R* g=gp+9*W+36;
        g[id]+=dg;
        g[S*W+id]+=z[0];
        #pragma unroll
        for(int m=0;m<4;++m)g[2*S*W+4*id+m]+=du[m];
    }
    if(id<9*W) {
        int k=id/W,c=id%W;
        R dw=0;
        for(int t=0;t<S;++t)dw+=(R(1)+gamma[t*W+c])*dC[t*coeffs+24*k+c];
        gp[id]+=dw;
    }
    if(id<36) {
        int k=id/4,m=id%4;
        R dv=0;
        for(int t=0;t<S;++t) {
            #pragma unroll
            for(int c=0;c<W;++c)dv+=u[4*(t*W+c)+m]*dC[t*coeffs+24*k+c];
        }
        gp[9*W+id]+=dv;
    }
}
} // namespace moment

template<bool Back,class R>
inline void compile_moments(int S,const R* p,R* gp,R* C,R* dC,cudaStream_t st=nullptr) {
    int offset=9*(16+4)+S*16*(2+4);
    if constexpr(Back) {
        int rows=S<9 ? 9 : S;
        moment::uncompile<16><<<(rows+7)/8,128,0,st>>>(S,p,gp,dC);
        moment::uncompile<8><<<(rows+15)/16,128,0,st>>>(S,p+offset,gp+offset,dC+16);
    } else {
        moment::compile<16><<<(S+7)/8,128,0,st>>>(S,p,C);
        moment::compile<8><<<(S+15)/16,128,0,st>>>(S,p+offset,C+16);
    }
}

template<bool Back,class T,class R>
inline void moments(const DevBatch<R>& b,const R* C,R* dC,const R* u,const R* U,
                    T* a,const T* da,R* f,R* w6,cudaStream_t st=nullptr) {
    if(!b.N)return;
    int blocks=(b.N+3)/4;
    moment::Packed<R> edges{b.e1_j,b.atom_fr,b.e1_d,u,U};
    if constexpr(!Back)
        moment::accumulate<<<blocks,128,0,st>>>(b.N,b.atom_sp,b.e1_row,edges,C,a);
    else if constexpr(std::is_same_v<T,R>) {
        moment::normalize_grad<<<blocks,128,0,st>>>(b.N,a,da);
        moment::force<false><<<blocks,128,0,st>>>(b.N,b.atom_sp,b.e1_row,edges,C,a,f,w6);
    } else moment::mixed<<<blocks,128,0,st>>>(b.N,b.atom_sp,b.e1_row,edges,a,da,dC);
}
} // namespace mirap
