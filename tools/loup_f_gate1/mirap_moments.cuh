#pragma once
// Included inside loup_f_g1. Wu et al., arXiv:2612.16718, S1A (S2–S6),
// Table S2 and Algorithm S1. MIRAP-S/M: one directed CSR including images,
// two envelopes, no displacement rescaling or neighbour cap. Unlike S1,
// MD gathers the two directed gradients together, without force atomics.
namespace mirap {
namespace moment {
template<bool M>
struct Channels : Tier<M> {
    static constexpr int pitch=Tier<M>::radial+Tier<M>::angular;
    static constexpr int norm=Tier<M>::env-2, harmonics=M ? 24 : 15;
    static constexpr int w=Tier<M>::angular;
    __device__ static constexpr int width(int h) {
        return w-(h<3 ? 0 : h<8 ? 2 : h<15 ? 4 : 6);
    }
    __device__ static constexpr int offset(int h) {
        constexpr int l1=Tier<M>::radial,l2=l1+3*w,l3=l2+5*(w-2),l4=l3+7*(w-4);
        return h<3 ? l1+h*w : h<8 ? l2+(h-3)*(w-2) :
               h<15 ? l3+(h-8)*(w-4) : l4+(h-15)*(w-6);
    }
};

// A species row consists of [k][radial | angular]. One thread per
// (species, channel) compiles the complete FiLM polynomial. The sender
// alone chooses the row; neither the centre nor the head enters S4.
template<class L,int W,class R>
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
        C[t*L::coeffs+k*L::pitch+c]=z;
    }
}

// Evaluate chi as a squared half-angle sine to avoid 1+cos cancellation
// at the cutoff. The same derivative drives force and directional tangents.
template<class L,int Cut,bool Slope,class T>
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
        for(int k=0;k<9;++k)z+=w[k*L::pitch]*value[k];
        return z;
    }
    __device__ __forceinline__ R slope(const R* w) const {
        R z=0;
        #pragma unroll
        for(int k=0;k<9;++k)z+=w[k*L::pitch]*der[k];
        return z;
    }
};

// Real Schmidt basis, m=-l,...,+l, no Condon–Shortley phase as in
// mushroomfire/mirap v1.0.0 mirap/harmonics.py. These are unit-vector
// polynomials, with the tangential projection applied AFTER the adjoint.
template<class R> struct Schmidt {
    static constexpr R a=R(1.73205080756887729353), b=R(.79056941504209483299),
                       c=R(3.87298334620741688518), d=R(.61237243569579452455);
    // Degree four, |m|=1..4: sqrt(10)/4, sqrt(5)/4, sqrt(70)/4, sqrt(35)/8.
    static constexpr R e=R(.79056941504209483299), f=R(.55901699437494742410),
                       g=R(2.09165006633518886995), j=R(.73950997288745200532);
};
template<bool M,class T>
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
    if constexpr(M) {
        T t1=S::e*z*(R(7)*zz-R(3)),t2=S::f*(R(7)*zz-R(1));
        T c2=xx-yy,s2=R(2)*xy;
        h[15]=R(2)*S::j*s2*c2; h[16]=S::g*z*y*(R(3)*xx-yy);
        h[17]=t2*s2; h[18]=t1*y;
        h[19]=R(.125)*((R(35)*zz-R(30))*zz+R(3));
        h[20]=t1*x; h[21]=t2*c2; h[22]=S::g*z*x*(xx-R(3)*yy);
        h[23]=S::j*(c2*c2-s2*s2);
    }
}
template<bool M,class R>
__device__ __forceinline__ void direction_grad(R x,R y,R z,const R* h,R* g) {
    using S=Schmidt<R>;
    R p=R(3)*S::b*(x*x-y*y),q=R(6)*S::b*x*y,t=S::d*(R(5)*z*z-R(1));
    g[0]=h[2]+S::a*(y*h[3]+z*h[6]+x*h[7])+q*h[8]+p*h[14]+t*h[12]
         +S::c*z*(y*h[9]+x*h[13]);
    g[1]=h[0]+S::a*(x*h[3]+z*h[4]-y*h[7])+p*h[8]-q*h[14]+t*h[10]
         +S::c*z*(x*h[9]-y*h[13]);
    g[2]=h[1]+S::a*(y*h[4]+x*h[6])+R(3)*z*h[5]+(R(7.5)*z*z-R(1.5))*h[11]
         +R(10)*S::d*z*(y*h[10]+x*h[12])+S::c*(x*y*h[9]+R(.5)*(x*x-y*y)*h[13]);
    if constexpr(M) {
        R zz=z*z,c2=x*x-y*y,s2=R(2)*x*y,c3=x*(x*x-R(3)*y*y),s3=y*(R(3)*x*x-y*y);
        R t1=S::e*z*(R(7)*zz-R(3)),t2=R(2)*S::f*(R(7)*zz-R(1));
        R t3=R(3)*S::g*z,t4=R(4)*S::j;
        g[0]+=t1*h[20]+t2*(y*h[17]+x*h[21])+t3*(s2*h[16]+c2*h[22])+t4*(s3*h[15]+c3*h[23]);
        g[1]+=t1*h[18]+t2*(x*h[17]-y*h[21])+t3*(c2*h[16]-s2*h[22])+t4*(c3*h[15]-s3*h[23]);
        g[2]+=R(2.5)*z*(R(7)*zz-R(3))*h[19]+S::e*(R(21)*zz-R(3))*(y*h[18]+x*h[20])
              +R(14)*S::f*z*(s2*h[17]+c2*h[21])+S::g*(s3*h[16]+c3*h[22]);
    }
}

// One warp per atom. Four independent neighbour streams each carry eight
// channels. In M only degrees 1,2 use channels beyond eight: handle
// their short tails in the same lanes, reusing the geometry and bases.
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
template<bool M,class T,class R,class Edges>
__global__ void accumulate(int n,const int* sp,const int* row,Edges edges,const R* C,T* a) {
    using L=Channels<M>;
    constexpr int H=L::harmonics,K=L::radial/8;
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x%32,c=lane%8;
    if(i>=n)return;
    T rad[K]={},ang[H+(M ? 8 : 0)]={},s0(0),sa(0);
    for(int e=row[i]+lane/8;e<row[i+1];e+=4) {
        T x,y,z;
        int j=edges.load(e,i,x,y,z);
        T r2=x*x+y*y+z*z;
        if(num_val(r2)<=0 || num_val(r2)>=36)continue;
        T r=num_sqrt(r2);
        const R* w=C+sp[j]*L::coeffs+c;
        Basis<L,6,false,T> phi(r);
        s0+=phi.chi*phi.chi;
        #pragma unroll
        for(int k=0;k<K;++k)rad[k]+=phi.dot(w+8*k);
        if(num_val(r2)<25) {
            Basis<L,5,false,T> psi(r);
            sa+=psi.chi*psi.chi;
            T amp=psi.dot(w+L::radial),ir=T(1)/r,h[H];
            harmonics<M>(x*ir,y*ir,z*ir,h);
            #pragma unroll
            for(int m=0;m<H;++m)ang[m]+=amp*h[m];
            if constexpr(M) {
                if(c<L::angular-8) {
                    T tail=psi.dot(w+L::radial+8);
                    #pragma unroll
                    for(int m=0;m<8;++m)ang[H+m]+=tail*h[m];
                }
            }
        }
    }
    s0=num_sqrt(streams(s0)+R(.25));sa=num_sqrt(streams(sa)+R(.25));
    T* dst=a+size_t(i)*L::env;
    if(!lane){dst[L::norm]=s0;dst[L::norm+1]=sa;}
    T inv0=T(1)/s0;
    #pragma unroll
    for(int k=0;k<K;++k) {
        T v=streams(rad[k]);
        if(lane<8)dst[8*k+c]=v*inv0;
    }
    T inv=T(1)/sa;
    #pragma unroll
    for(int m=0;m<H;++m) {
        T v=streams(ang[m]);
        if(lane<8 && c<L::width(m))dst[L::offset(m)+c]=v*inv;
    }
    if constexpr(M) {
        #pragma unroll
        for(int m=0;m<8;++m) {
            T v=streams(ang[H+m]);
            if(lane+8<L::width(m))dst[L::offset(m)+8+c]=v*inv;
        }
    }
}

// Reverse A=B/s, s=sqrt(1/4+sum chi^2). Leave dE/dB and
// (dE/ds_explicit - A·dE/dB)/s in the consumed MD moment buffer.
template<bool M,class R>
__global__ void normalize_grad(int n,R* a,const R* da) {
    using L=Channels<M>;
    constexpr int d=L::norm;
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x%32;
    if(i>=n)return;
    R* v=a+size_t(i)*L::env;
    const R* g=da+size_t(i)*L::env;
    R inv0=R(1)/v[d],inva=R(1)/v[d+1],s0=0,sa=0;
    for(int k=lane;k<d;k+=32) {
        R h=g[k]*(k<L::radial ? inv0 : inva);
        if(k<L::radial)s0+=h*v[k];else sa+=h*v[k];
        v[k]=h;
    }
    s0=subwarp_sum(s0,0xffffffff,32);sa=subwarp_sum(sa,0xffffffff,32);
    __syncwarp(); // All lanes read both denominators before lane zero reuses them.
    if(!lane){v[d]=(g[d]-s0)*inv0;v[d+1]=(g[d+1]-sa)*inva;}
}

// Outgoing kernel for a directed row, or deterministic MD gather. The
// reversed edge has Y_l(-u)=(-1)^l Y_l(u). Form its contribution in the
// same u coordinates, including that parity in both radial and angular
// derivatives. This shares the two bases, Y, and the direction pullback.
template<bool Gather,bool M,class R,class Edges,class F,class W>
__global__ void force(int n,const int* sp,const int* row,Edges edges,const R* C,
                      const R* grad,F* f,W* w6) {
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x%32,c=lane%8;
    if(i>=n)return;
    using L=Channels<M>;
    constexpr int H=L::harmonics,d=L::norm;
    const R* gi=grad+size_t(i)*L::env;
    const R* ci=C+sp[i]*L::coeffs+c;
    R sum[3]={},w[6]={};
    for(int e=row[i]+lane/8;e<row[i+1];e+=4) {
        R x,y,z;
        int j=edges.load(e,i,x,y,z);
        R r2=x*x+y*y+z*z;
        if(r2<=0 || r2>=36)continue;
        const R* gj=grad+size_t(j)*L::env;
        const R* cj=C+sp[j]*L::coeffs+c;
        R r=num_sqrt(r2),ir=R(1)/r,ux=x*ir,uy=y*ir,uz=z*ir;
        Basis<L,6,true,R> phi(r);
        R di=0,dj=0;
        #pragma unroll
        for(int k=0;k<L::radial;k+=8) {
            di+=gi[c+k]*phi.slope(cj+k);
            if constexpr(Gather)dj+=gj[c+k]*phi.slope(ci+k);
        }
        R dr=di+dj;
        if(!c)dr+=(gi[d]+(Gather ? gj[d] : R(0)))*phi.chi*phi.dchi;
        R du[3]={};
        if(r2<25) {
            Basis<L,5,true,R> psi(r);
            R h[H],dh[H];
            harmonics<M>(ux,uy,uz,h);
            #pragma unroll
            for(int k=0;k<L::angular;k+=8) {
                if(c+k>=L::angular)continue;
                const R* wi=cj+L::radial+k;
                const R* wj=ci+L::radial+k;
                R ai=psi.dot(wi),aj=Gather ? psi.dot(wj) : R(0);
                R si=0,sj=0;
                #pragma unroll
                for(int m=0;m<H;++m) {
                    if(k>=L::width(m))continue;
                    int p=L::offset(m)+c+k;
                    R a=c+k<L::width(m) ? gi[p] : R(0);
                    R b=Gather && c+k<L::width(m) ? gj[p] : R(0);
                    if(m<3 || (m>=8 && m<15))b=-b;
                    si+=a*h[m];sj+=b*h[m];
                    R adj=ai*a+aj*b;
                    if(!k)dh[m]=adj;else dh[m]+=adj;
                }
                dr+=si*psi.slope(wi);
                if constexpr(Gather)dr+=sj*psi.slope(wj);
            }
            if(!c)dr+=(gi[d+1]+(Gather ? gj[d+1] : R(0)))*psi.chi*psi.dchi;
            direction_grad<M>(ux,uy,uz,dh,du);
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

template<bool Back,bool M=false>
inline void moments_md(int n,const int* sp,const int* row,const uint32_t* col,const float4* vec,
                       const float* C,float* a,const float* da,float4* f,double* w6,cudaStream_t st=nullptr) {
    if(!n)return;
    const int blocks=(n+3)/4;
    moment::MD edges{col,vec};
    if constexpr(Back) {
        moment::normalize_grad<M><<<blocks,128,0,st>>>(n,a,da);
        moment::force<true,M><<<blocks,128,0,st>>>(n,sp,row,edges,C,a,f,w6);
    } else moment::accumulate<M><<<blocks,128,0,st>>>(n,sp,row,edges,C,a);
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
// eight (S) or sixteen (M) edges before touching dC, including repeated
// periodic images. A lane owns one angular channel and two radial ones;
// in M all 16 lanes vote but only the first 12 write gradients.
template<bool M,class R>
__global__ void mixed(int n,const int* sp,const int* row,Packed<R> edges,
                      const Dual<R>* a,const Dual<R>* da,R* dC) {
    using T=Dual<R>;
    using L=Channels<M>;
    constexpr int G=M ? 16 : 8,H=L::harmonics,A=L::angular;
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x%32,c=lane%G;
    if(i>=n)return;
    const T* v=a+size_t(i)*L::env;
    const T* g=da+size_t(i)*L::env;
    T inv0=T(1)/v[L::norm],inva=T(1)/v[L::norm+1];
    T dr0=g[c]*inv0,dr1=c<A ? g[A+c]*inv0 : T(0),dang[H];
    #pragma unroll
    for(int m=0;m<H;++m)dang[m]=c<L::width(m) ? g[L::offset(m)+c]*inva : T(0);
    unsigned mask=((1u<<G)-1)<<(lane-c);
    int end=row[i+1];
    for(int base=row[i]+lane-c;base<end;base+=32) {
        int s=base+c<end ? sp[edges.col[base+c]] : -1;
        unsigned todo=__ballot_sync(mask,s>=0);
        while(todo) {
            int t=__shfl_sync(mask,s,__ffs(todo)-1);
            unsigned same=__ballot_sync(mask,t==s);
            todo&=~same;
            if(c>=A)continue;
            T radial[9]={};
            R angular[9]={};
            bool inner=false;
            while(same) {
                int e=base+((__ffs(same)-1)&(G-1));
                same&=same-1;
                T x,y,z;
                edges.load(e,i,x,y,z);
                T r2=x*x+y*y+z*z;
                if(r2.v<=0 || r2.v>=36)continue;
                T r=num_sqrt(r2);
                Basis<L,6,false,T> phi(r);
                #pragma unroll
                for(int k=0;k<9;++k)radial[k]+=phi.value[k];
                if(r2.v<25) {
                    inner=true;
                    T ir=T(1)/r,h[H],dh(0);
                    harmonics<M>(x*ir,y*ir,z*ir,h);
                    #pragma unroll
                    for(int m=0;m<H;++m)dh+=dang[m]*h[m];
                    Basis<L,5,false,T> psi(r);
                    #pragma unroll
                    for(int k=0;k<9;++k)angular[k]+=(dh*psi.value[k]).d;
                }
            }
            R* dst=dC+t*L::coeffs+c;
            #pragma unroll
            for(int k=0;k<9;++k) {
                atomic_add_pgrad(dst+k*L::pitch,dr0*radial[k]);
                atomic_add_pgrad(dst+k*L::pitch+A,dr1*radial[k]);
                if(inner)atomic_add_real(dst+k*L::pitch+L::radial,angular[k]);
            }
        }
    }
}

// Factor the compiled-table adjoint back through (S4) once per batch.
// Per-species derivatives are private; w and v are common to all species.
// Assign a single writer per parameter, with no atomics on shared modes.
template<class L,int W,class R>
__global__ void uncompile(int S,const R* p,R* gp,const R* dC) {
    int id=blockDim.x*blockIdx.x+threadIdx.x;
    const R* v=p+9*W;
    const R* gamma=v+36;
    const R* u=gamma+2*S*W;
    if(id<S*W) {
        const R* z=dC+(id/W)*L::coeffs+id%W;
        R dg=0,du[4]={};
        #pragma unroll
        for(int k=0;k<9;++k) {
            dg+=z[k*L::pitch]*p[k*W+id%W];
            #pragma unroll
            for(int m=0;m<4;++m)du[m]+=z[k*L::pitch]*v[4*k+m];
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
        for(int t=0;t<S;++t)dw+=(R(1)+gamma[t*W+c])*dC[t*L::coeffs+L::pitch*k+c];
        gp[id]+=dw;
    }
    if(id<36) {
        int k=id/4,m=id%4;
        R dv=0;
        for(int t=0;t<S;++t) {
            #pragma unroll
            for(int c=0;c<W;++c)dv+=u[4*(t*W+c)+m]*dC[t*L::coeffs+L::pitch*k+c];
        }
        gp[9*W+id]+=dv;
    }
}
} // namespace moment

template<bool Back,class R,bool M=false>
inline void compile_moments(int S,const R* p,R* gp,R* C,R* dC,cudaStream_t st=nullptr) {
    using L=moment::Channels<M>;
    constexpr int W=L::radial,A=L::angular;
    int offset=9*(W+4)+S*W*(2+4);
    int rows=Back && S<9 ? 9 : S;
    int nr=(rows*W+127)/128,na=(rows*A+127)/128;
    if constexpr(Back) {
        moment::uncompile<L,W><<<nr,128,0,st>>>(S,p,gp,dC);
        moment::uncompile<L,A><<<na,128,0,st>>>(S,p+offset,gp+offset,dC+W);
    } else {
        moment::compile<L,W><<<nr,128,0,st>>>(S,p,C);
        moment::compile<L,A><<<na,128,0,st>>>(S,p+offset,C+W);
    }
}

template<bool Back,class T,class R,bool M=false>
inline void moments(const DevBatch<R>& b,const R* C,R* dC,const R* u,const R* U,
                    T* a,const T* da,R* f,R* w6,cudaStream_t st=nullptr) {
    if(!b.N)return;
    int blocks=(b.N+3)/4;
    moment::Packed<R> edges{b.e1_j,b.atom_fr,b.e1_d,u,U};
    if constexpr(!Back)
        moment::accumulate<M><<<blocks,128,0,st>>>(b.N,b.atom_sp,b.e1_row,edges,C,a);
    else if constexpr(std::is_same_v<T,R>) {
        moment::normalize_grad<M><<<blocks,128,0,st>>>(b.N,a,da);
        moment::force<false,M><<<blocks,128,0,st>>>(b.N,b.atom_sp,b.e1_row,edges,C,a,f,w6);
    } else moment::mixed<M><<<blocks,128,0,st>>>(b.N,b.atom_sp,b.e1_row,edges,a,da,dC);
}
} // namespace mirap
