#pragma once
// V26. From LoupGYM's Dec 17 Relay field, not its species-specific splines.
// Read raw S1-D channels 0 and write only the last channels before contraction.
// Disjoint slots let the VJP gather in place too, without an edge tape.
// Included inside loup_f_g1 after the directed displacement helpers.
template<class T> struct RelayField {
    T q{}, v[3]{};
    template<bool Polar, bool Target>
    __device__ void load(const T* p) {
        q=p[Target ? EdgeS1D::R0-1 : 0];
        if constexpr (Polar) for (int k=0;k<3;++k)
            v[k]=p[EdgeS1D::OFF1+(Target ? 3*(EdgeS1D::R1-1) : 0)+k];
    }
    __device__ T dot(const T* x) const { return v[0]*x[0]+v[1]*x[1]+v[2]*x[2]; }
};

template<bool Polar,class T> struct RelayFilter {
    using R=typename ScalarOf<T>::type;
    static constexpr int count=Polar ? 5 : 1;
    T f[count], slope[count], x, env;
    // s = |u|², u = d/rc. Only evaluate inside rc. The envelope and
    // its first two derivatives vanish before the physical cutoff branch.
    template<bool Force>
    __device__ void eval(T s,const R* w) {
        T a=R(1)-s;
        env=R(.125)*a*a*a;
        x=R(2)*s-R(1);
        #pragma unroll
        for(int k=0;k<count;++k){
            const R* p=w+3*k;
            T y=p[0]+x*(p[1]+x*p[2]);
            f[k]=env*y;
            if constexpr(Force) slope[k]=env*(R(2)*p[1]+R(4)*x*p[2])-R(.375)*a*a*y;
        }
    }
    // [A, B u^T; E u, C I + D uu^T]. Transpose exchanges B and E.
    template<bool Transpose>
    __device__ void add(const T* u,const RelayField<T>& a,RelayField<T>& out) const {
        out.q+=f[0]*a.q;
        if constexpr(Polar){
            T t=a.dot(u);
            out.q+=f[Transpose ? 4 : 1]*t;
            T h=f[3]*t+f[Transpose ? 1 : 4]*a.q;
            for(int k=0;k<3;++k)out.v[k]+=f[2]*a.v[k]+u[k]*h;
        }
    }
    // b is the adjoint of the receiver. The mixed pass needs only parameter
    // tangents; the positional and strain loss seeds already enter u, a, b.
    __device__ void reverse(const T* u,const RelayField<T>& a,const RelayField<T>& b,T* du,R* grad) const {
        T h[count];h[0]=a.q*b.q;
        if constexpr(Polar){
            T t=a.dot(u),z=b.dot(u);
            h[1]=b.q*t;h[2]=a.dot(b.v);h[3]=t*z;h[4]=z*a.q;
            if constexpr(std::is_same_v<T,R>){
                T l=f[1]*b.q+f[3]*z,r=f[4]*a.q+f[3]*t;
                for(int k=0;k<3;++k)du[k]=l*a.v[k]+r*b.v[k];
            }
        }
        if constexpr(std::is_same_v<T,R>){
            T s=0;
            #pragma unroll
            for(int k=0;k<count;++k)s+=slope[k]*h[k];
            for(int k=0;k<3;++k)du[k]=(Polar ? du[k] : T(0))+R(2)*s*u[k];
        }else{
            #pragma unroll
            for(int k=0;k<count;++k){
                T v=h[k]*env;
                atomic_add_pgrad(grad+3*k,v);
                atomic_add_pgrad(grad+3*k+1,v*x);
                atomic_add_pgrad(grad+3*k+2,v*x*x);
            }
        }
    }
};

template<bool Back,bool Polar,class T,class R>
__global__ void k_relay_train(int edges,const int* src,const int* dst,const int* frame,
        const R* disp,const int* species,R inv,const R* param,const R* dr,const R* eps,
        T* X,T* G,R* F,R* W,R* grad){
    int e=blockIdx.x*blockDim.x+threadIdx.x;
    if(e>=edges)return;
    int i=src[e],j=dst[e],fr=frame[e];
    T d[3];load_edge_d<T>(e,i,j,fr,disp,dr,eps,d[0],d[1],d[2]);
    T u[3]={d[0]*inv,d[1]*inv,d[2]*inv};
    T s=u[0]*u[0]+u[1]*u[1]+u[2]*u[2];
    if(num_val(s)>=R(1))return;
    constexpr int stride=3*RelayFilter<Polar,T>::count;
    int off=species[i]*stride;
    constexpr bool spatial=std::is_same_v<T,R>;
    RelayFilter<Polar,T> f; f.template eval<Back && spatial>(s,param+off);
    RelayField<T> a,b,out;
    a.template load<Polar,false>(X+size_t(j)*EdgeS1D::M1);
    if constexpr(Back){
        b.template load<Polar,true>(G+size_t(i)*EdgeS1D::M1);
        f.template add<true>(u,b,out);
        T du[3];f.reverse(u,a,b,du,grad ? grad+off : nullptr);
        if constexpr(spatial){
            for(int k=0;k<3;++k){
                du[k]*=inv;
                atomic_add_real(F+3*i+k,du[k]);atomic_add_real(F+3*j+k,-du[k]);
                atomic_add_real(W+6*fr+k,du[k]*d[k]);
            }
            atomic_add_real(W+6*fr+3,du[0]*d[1]);atomic_add_real(W+6*fr+4,du[0]*d[2]);
            atomic_add_real(W+6*fr+5,du[1]*d[2]);
        }
    }else f.template add<false>(u,a,out);
    T* p=Back ? G+size_t(j)*EdgeS1D::M1 : X+size_t(i)*EdgeS1D::M1;
    atomic_add_num(p+(Back ? 0 : EdgeS1D::R0-1),out.q);
    if constexpr(Polar)for(int k=0;k<3;++k)
        atomic_add_num(p+EdgeS1D::OFF1+(Back ? 0 : 3*(EdgeS1D::R1-1))+k,out.v[k]);
}

template<bool Back,class T,class R>
inline void relay_train(const LoupFConfig& c,const DevBatch<R>& b,const R* p,T* X,T* G,
        const R* dr,const R* eps,R* F,R* W,R* grad){
    if(!c.relay || !b.E1)return;
    int off=c.relay_offset(0);
    auto run=[&](auto polar){
        k_relay_train<Back,decltype(polar)::value><<<(b.E1+127)/128,128>>>(b.E1,b.e1_i,b.e1_j,b.e1_fr,
            b.e1_d,b.atom_sp,R(1/c.rc1),p+off,dr,eps,X,G,F,W,grad ? grad+off : nullptr);
    };
    if(c.relay==2)run(std::true_type{});else run(std::false_type{});
}
