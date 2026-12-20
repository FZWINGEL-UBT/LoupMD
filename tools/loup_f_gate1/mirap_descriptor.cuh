#pragma once
// MIRAP-S: Wu et al., https://arxiv.org/abs/2612.16718, S7-S11 and Table S2.
// Independent native implementation. Channel order matches mushroomfire/mirap
// v1.0.0 (5ac35b3557), mirap/{harmonics,coupling,readout}.py. The fitting
// kernel owns the frozen S12 affine and its transpose, not this raw readout.
// Included inside loup_f_g1. No geometry, workspace or table upload needed.
namespace mirap {
namespace readout {
constexpr int mixed=82, fields=mixed+23, outputs=119;
constexpr double sqrt2=1.4142135623730950488, sqrt3=1.7320508075688772935;

// Unit-Frobenius real Gaunt tensors; m=-l..l, no Condon-Shortley phase.
// These numbers follow by expanding the Schmidt polynomials and integrating
// monomials: <x^a y^b z^c>=(a-1)!!(b-1)!!(c-1)!!/(a+b+c+1)!! for even
// powers, zero otherwise. Choose the first nonzero coefficient positive for
// each ORDERED triple. Thus G211 is *minus* the cyclic permutation of G112.
struct Gaunt { int x,y,z; double value; };
constexpr Gaunt g112[]={
    {0,0,2,0.18257418583505536}, {0,0,4,0.31622776601683794}, {0,1,1,-0.31622776601683794},
    {0,2,0,-0.31622776601683794}, {1,0,1,-0.31622776601683794}, {1,1,2,-0.36514837167011072},
    {1,2,3,-0.31622776601683794}, {2,0,0,-0.31622776601683794}, {2,1,3,-0.31622776601683794},
    {2,2,2,0.18257418583505536}, {2,2,4,-0.31622776601683794},
};
constexpr Gaunt g123[]={
    {0,0,4,0.069006555934235422}, {0,0,6,0.26726124191242440}, {0,1,3,0.16903085094570330},
    {0,1,5,0.21821789023599236}, {0,2,2,-0.23904572186687872}, {0,3,1,-0.21821789023599236},
    {0,4,0,-0.26726124191242440}, {0,4,2,-0.069006555934235422}, {1,0,1,-0.21821789023599236},
    {1,1,2,-0.27602622373694169}, {1,2,3,-0.29277002188455997}, {1,3,4,-0.27602622373694169},
    {1,4,5,-0.21821789023599236}, {2,0,0,-0.26726124191242440}, {2,0,2,0.069006555934235422},
    {2,1,1,-0.21821789023599236}, {2,2,4,-0.23904572186687872}, {2,3,3,0.16903085094570330},
    {2,3,5,-0.21821789023599236}, {2,4,4,0.069006555934235422}, {2,4,6,-0.26726124191242440},
};
constexpr Gaunt g222[]={
    {0,0,2,0.23904572186687872}, {0,1,3,-0.20701966780270625}, {0,2,0,0.23904572186687872},
    {0,3,1,-0.20701966780270625}, {1,0,3,-0.20701966780270625}, {1,1,2,-0.11952286093343936},
    {1,1,4,0.20701966780270625}, {1,2,1,-0.11952286093343936}, {1,3,0,-0.20701966780270625},
    {1,4,1,0.20701966780270625}, {2,0,0,0.23904572186687872}, {2,1,1,-0.11952286093343936},
    {2,2,2,-0.23904572186687872}, {2,3,3,-0.11952286093343936}, {2,4,4,0.23904572186687872},
    {3,0,1,-0.20701966780270625}, {3,1,0,-0.20701966780270625}, {3,2,3,-0.11952286093343936},
    {3,3,2,-0.11952286093343936}, {3,3,4,-0.20701966780270625}, {3,4,3,-0.20701966780270625},
    {4,1,1,0.20701966780270625}, {4,2,4,0.23904572186687872}, {4,3,3,-0.20701966780270625},
    {4,4,2,0.23904572186687872},
};
constexpr Gaunt g233[]={
    {0,0,4,0.10910894511799618}, {0,1,3,0.21821789023599236}, {0,2,4,-0.16903085094570330},
    {0,2,6,-0.10910894511799618}, {0,3,1,0.21821789023599236}, {0,4,0,0.10910894511799618},
    {0,4,2,-0.16903085094570330}, {0,6,2,-0.10910894511799618}, {1,0,5,-0.17251638983558856},
    {1,1,4,-0.13363062095621220}, {1,1,6,0.17251638983558856}, {1,2,3,-0.069006555934235422},
    {1,2,5,0.13363062095621220}, {1,3,2,-0.069006555934235422}, {1,4,1,-0.13363062095621220},
    {1,5,0,-0.17251638983558856}, {1,5,2,0.13363062095621220}, {1,6,1,0.17251638983558856},
    {2,0,0,0.24397501823713330}, {2,2,2,-0.14638501094227999}, {2,3,3,-0.19518001458970666},
    {2,4,4,-0.14638501094227999}, {2,6,6,0.24397501823713330}, {3,0,1,-0.17251638983558856},
    {3,1,0,-0.17251638983558856}, {3,1,2,-0.13363062095621220}, {3,2,1,-0.13363062095621220},
    {3,3,4,-0.069006555934235422}, {3,4,3,-0.069006555934235422}, {3,4,5,-0.13363062095621220},
    {3,5,4,-0.13363062095621220}, {3,5,6,-0.17251638983558856}, {3,6,5,-0.17251638983558856},
    {4,0,2,0.10910894511799618}, {4,2,0,0.10910894511799618}, {4,2,2,0.16903085094570330},
    {4,3,5,0.21821789023599236}, {4,4,4,-0.16903085094570330}, {4,4,6,0.10910894511799618},
    {4,5,3,0.21821789023599236}, {4,6,4,0.10910894511799618},
};

// Compile the 16 probe and 20 same-channel cubic sums and their transpose.
// Merge equivalent monomials, including repeated factors in the pullback.
// Adjoints have one owner per mixed/probe component: no atomics, no repeated
// forward triples. Instructions are transposed in 32-row tiles for the warp.
__host__ __device__ constexpr int feature(int row) {
    return row<16 ? 73+row : 97+row-16;
}
template<bool Back,class R> struct Plan {
    struct Op { unsigned char i,j,k,pad; R weight; };
    unsigned char count[Back ? fields : 36]{};
    // Mixed rows: at most 16 terms, probes 35. Forward: at most 24.
    Op ops[Back ? 3*32*16+32*35 : 32*24+4*24]{};
    __host__ __device__ static constexpr int index(int row,int step) {
        if constexpr (Back) return row<mixed ? (row/32*16+step)*32+row%32
                                             : (3*16+step)*32+row-mixed;
        else return row<32 ? step*32+row : 32*24+step*4+row-32;
    }
    constexpr void add(int row,int i,int j,int k,double w) {
        int step=count[row]++;
        if(step>=(Back ? (row<mixed ? 16 : 35) : 24))throw "Gaunt tile overflow";
        ops[index(row,step)]={static_cast<unsigned char>(i),static_cast<unsigned char>(j),
                              static_cast<unsigned char>(k),0,R(w)};
    }
    template<int N>
    constexpr void triple(int row,const Gaunt (&g)[N],int a,int b,int c,
                          int sa,int sb,int sc,double scale=1) {
        for(auto t:g) {
            int i=a+t.x*sa, j=b+t.y*sb, k=c+t.z*sc;
            if((a==b && i>j) || (b==c && j>k))continue;
            int perm=a==c ? (i==k ? 1 : (i==j || j==k ? 3 : 6))
                          : ((a==b && i!=j) || (b==c && j!=k) ? 2 : 1);
            double w=scale*perm*t.value;
            if constexpr (!Back)add(row,i,j,k,w);
            else {
                int seed=feature(row);
                add(i,j,k,seed,w*(1+(i==j)+(i==k)));
                if(j!=i)add(j,i,k,seed,w*(1+(j==k)));
                if(k!=i && k!=j)add(k,i,j,seed,w);
            }
        }
    }
};

template<bool Back,class R>
constexpr Plan<Back,R> make_plan() {
    Plan<Back,R> t{};
    // [mixed1,2,3 | probe1,2,3], within each degree [m][channel].
    constexpr int v=mixed, q=v+6, o=q+10;
    int r=0;
    for(int a=0;a<2;++a)for(int b=a;b<2;++b)for(int c=0;c<2;++c)
        t.triple(r++,g112,v+a,v+b,q+c,2,2,2,a==b ? 1 : sqrt2);
    for(int a=0;a<2;++a)for(int b=0;b<2;++b)
        t.triple(r++,g123,v+a,q+b,o,2,2,1);
    for(int a=0;a<2;++a)for(int b=a;b<2;++b)for(int c=b;c<2;++c)
        t.triple(r++,g222,q+a,q+b,q+c,2,2,2,a==c ? 1 : sqrt3);
    for(int a=0;a<2;++a)t.triple(r++,g233,q+a,o,o,2,1,1);
    for(int a=0;a<6;++a)t.triple(r++,g222,24+a,24+a,24+a,6,6,6);
    for(int a=0;a<6;++a)t.triple(r++,g112,a,a,24+a,8,8,6);
    for(int a=0;a<4;++a)t.triple(r++,g123,a,24+a,54+a,8,6,4);
    for(int a=0;a<4;++a)t.triple(r++,g233,24+a,54+a,54+a,6,4,4);
    return t;
}
template<bool Back,class R>
static __device__ const Plan<Back,R> program=make_plan<Back,R>();

template<bool Back,class T,class R>
__host__ __device__ __forceinline__ T contract(const Plan<Back,R>& table,int row,const T* z,const T* seed) {
    T s(0);
    int end=table.count[row];
    #pragma unroll 2
    for(int j=0;j<end;++j) {
        auto op=table.ops[table.index(row,j)];
        s+=op.weight*(z[op.i]*z[op.j])*seed[op.k];
    }
    return s;
}

// 211 norm, ordered (degree-2 probe, degree-1 probe). In [y,z,x] order
// the coupling is a symmetric 3x3 matrix. Reverse emits one private slice
// per pair, reduced by each probe's owner together with its cubic adjoint.
template<bool Back,class T>
__host__ __device__ __forceinline__ void norm211(int pair,const T* z,T* q,T* adj) {
    using R=typename ScalarOf<T>::type;
    constexpr R a=R(0.3162277660168379332), b=R(0.1825741858350553712);
    const T* u=z+mixed+pair%2;
    const T* v=z+mixed+6+pair/2;
    T xx=-b*v[4]-a*v[8], yy=R(2)*b*v[4], zz=-b*v[4]+a*v[8];
    T xy=a*v[2], xz=a*v[0], yz=a*v[6];
    T x=u[0], y=u[2], w=u[4];
    T p=xx*x+xy*y+xz*w, r=xy*x+yy*y+yz*w, s=xz*x+yz*y+zz*w;
    if constexpr (!Back)q[89+pair]=p*p+r*r+s*s;
    else {
        T scale=R(2)*q[89+pair];
        p*=scale; r*=scale; s*=scale;
        T* d=adj+8*pair;
        d[0]=xx*p+xy*r+xz*s;
        d[1]=xy*p+yy*r+yz*s;
        d[2]=xz*p+yz*r+zz*s;
        d[3]=a*(p*w+s*x);
        d[4]=a*(p*y+r*x);
        d[5]=b*(R(2)*r*y-p*x-s*w);
        d[6]=a*(r*w+s*y);
        d[7]=a*(s*w-p*x);
    }
}

template<int W>
__host__ __device__ constexpr int upper(int row,int col) {
    return row*W-row*(row+1)/2+col;
}

template<int M,int W,class T>
__host__ __device__ __forceinline__ T gram(const T* z,int k) {
    using R=typename ScalarOf<T>::type;
    int a=0;
    #pragma unroll
    for(int j=1;j<W;++j)a+=k>=upper<W>(j,j);
    int b=k-upper<W>(a,0);
    T s(0);
    #pragma unroll
    for(int m=0;m<M;++m)s+=z[m*W+a]*z[m*W+b];
    return a==b ? s : R(sqrt2)*s;
}

template<int W,class T>
__host__ __device__ __forceinline__ T gram_pull(const T* z,int k,const T* seed) {
    using R=typename ScalarOf<T>::type;
    int a=k%W;
    T s(0);
    #pragma unroll
    for(int b=0;b<W;++b) {
        int ij=a<b ? upper<W>(a,b) : upper<W>(b,a);
        s+=R(a==b ? 2 : sqrt2)*seed[ij]*z[k-a+b];
    }
    return s;
}

// A and X are row-major [m][channel]; all learned matrices are [in][out].
template<int M,int W,int P,class T,class R>
__device__ __forceinline__ void linear(int lane,const T* a,const R* w,T* z) {
    if(lane>=M*P)return;
    int m=lane/P, b=lane%P;
    T s(0);
    #pragma unroll
    for(int c=0;c<W;++c)s+=a[m*W+c]*w[c*P+b];
    if constexpr (P==W)s+=a[lane]; // residual A + A M, never an identity on probes
    z[lane]=s;
}

template<int M,int W,int P,class T,class R>
__device__ __forceinline__ void pull_linear(int lane,const T* a,const R* w,T* da,const T* dz,R* gp) {
    if(lane<M*W) {
        int m=lane/W, c=lane%W;
        T s(0);
        #pragma unroll
        for(int b=0;b<P;++b)s+=dz[m*P+b]*w[c*P+b];
        if constexpr (P==W)da[lane]=s+dz[lane];
        else da[lane]+=s;
    }
    if constexpr (!std::is_same_v<T,R>) {
        if(gp)for(int j=lane;j<W*P;j+=32) {
            int c=j/P,b=j%P;
            T grad(0);
            #pragma unroll
            for(int m=0;m<M;++m)grad+=a[m*W+c]*dz[m*P+b];
            atomic_add_pgrad(gp+j,grad);
        }
    }
}

template<bool Back> constexpr int per_warp=fields+(Back ? fields+outputs+32 : 0);

// One full warp owns the site's projected fields. Replay S7 only on
// reverse; the 211 intermediate never crosses the kernel boundary.
template<bool Back,class T,class R>
__global__ void descriptor_kernel(int n,const R* p,const T* A,T* dA,T* Q,R* gp) {
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32, lane=threadIdx.x&31;
    if(i>=n)return;
    extern __shared__ double mirap_site[];
    T* z=reinterpret_cast<T*>(mirap_site)+(threadIdx.x/32)*per_warp<Back>;
    const T* a=A+size_t(i)*100;
    T* q=Q+size_t(i)*outputs;
    linear<3,8,8>(lane,a+16,p,z);
    linear<5,6,6>(lane,a+40,p+64,z+24);
    linear<7,4,4>(lane,a+70,p+100,z+54);
    __syncwarp();
    linear<3,8,2>(lane,z,p+116,z+82);
    linear<5,6,2>(lane,z+24,p+132,z+88);
    linear<7,4,1>(lane,z+54,p+144,z+98);
    if constexpr (!Back) {
        if(lane<16)q[lane]=a[lane];
        if(lane<2)q[117+lane]=a[98+lane];
        for(int k=lane;k<36;k+=32)q[16+k]=gram<3,8>(z,k);
        if(lane<21)q[52+lane]=gram<5,6>(z+24,lane);
        if(lane<4) {
            T d(0);
            #pragma unroll
            for(int m=0;m<7;++m) {
                T v=z[54+4*m+lane];
                d+=v*v;
            }
            q[93+lane]=d;
        }
        __syncwarp();
        if(lane<4)norm211<false,T>(lane,z,q,nullptr);
        for(int j=lane;j<36;j+=32)q[feature(j)]=contract(program<false,R>,j,z,z);
    } else {
        T* dz=z+fields;
        T* seed=dz+fields;
        T* extra=seed+outputs;
        T* da=dA+size_t(i)*100;
        for(int j=lane;j<outputs;j+=32)seed[j]=q[j];
        __syncwarp();
        if(lane<4)norm211<true>(lane,z,seed,extra);
        if(lane<16)da[lane]=seed[lane];
        if(lane<2)da[98+lane]=seed[117+lane];
        for(int j=lane;j<mixed;j+=32) {
            T d=contract(program<true,R>,j,z,seed);
            if(j<24)d+=gram_pull<8>(z,j,seed+16);
            else if(j<54)d+=gram_pull<6>(z+24,j-24,seed+52);
            else d+=R(2)*z[j]*seed[93+(j-54)%4];
            dz[j]=d;
        }
        __syncwarp();
        if(lane<fields-mixed) {
            int j=mixed+lane;
            T d=contract(program<true,R>,j,z,seed);
            if(lane<6) {
                int k=8*(lane%2)+lane/2;
                d+=extra[k]+extra[k+16];
            } else if(lane<16) {
                int k=16*(lane%2)+3+(lane-6)/2;
                d+=extra[k]+extra[k+8];
            }
            dz[j]=d;
        }
        __syncwarp();
        pull_linear<3,8,2>(lane,z,p+116,dz,dz+82,gp ? gp+116 : nullptr);
        pull_linear<5,6,2>(lane,z+24,p+132,dz+24,dz+88,gp ? gp+132 : nullptr);
        pull_linear<7,4,1>(lane,z+54,p+144,dz+54,dz+98,gp ? gp+144 : nullptr);
        __syncwarp();
        pull_linear<3,8,8>(lane,a+16,p,da+16,dz,gp);
        pull_linear<5,6,6>(lane,a+40,p+64,da+40,dz+24,gp ? gp+64 : nullptr);
        pull_linear<7,4,4>(lane,a+70,p+100,da+70,dz+54,gp ? gp+100 : nullptr);
    }
}
} // namespace readout

// p/gp at M1: M1, M2, M3, V1, V2, V3 (148 coefficients). Back reads
// raw dQ in q, assigns dA and accumulates the mixed parameter derivative.
template<bool Back,class T,class R>
inline void descriptor(int n,const R* p,const T* a,T* da,T* q,R* gp,cudaStream_t stream=nullptr) {
    constexpr int warps=4;
    constexpr size_t bytes=warps*readout::per_warp<Back>*sizeof(T);
    if(n)readout::descriptor_kernel<Back><<<(n+warps-1)/warps,32*warps,bytes,stream>>>(n,p,a,da,q,gp);
}
} // namespace mirap
