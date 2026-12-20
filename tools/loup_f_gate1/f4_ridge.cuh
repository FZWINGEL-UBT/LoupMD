#pragma once
#include "f4_moments.cuh"
#include "f4_radial.cuh"

namespace loup_f::f4 {
namespace regression {
// One CTA owns an entire directed CSR row, including its displacement adjoints.
// C,D,F use the eight signed responses. H also fits the eight raw channels;
// only its local K path needs these extra columns, never the bridge packet.
constexpr int tile=16;
template<class N,int C,bool Back> struct Site {
    N H[81], U[9*C], invD[8];                  // the saved site solution
    N G[81], B[9*C], norm[8];                  // moments or their pullbacks
    N HU[Back ? 9*C : 1], HH[Back ? 81 : 1];
    N x[tile][9], v[tile][C], r[tile], chi[tile];
    N dnorm[Back ? tile : 1][8], dh[Back ? tile : 1];
};

// Unit real harmonics within each degree. The original kernel is
// q(n).q(m)=(2+n.m)^2/9. In D all nine components have equal isotropic mass.
template<class R> __device__ __forceinline__ R weight(int m,bool balanced) {
    if (balanced) return m==0 ? R(1./3.) : m<4 ? R(sqrt(3./9.)) : R(sqrt(5./9.));
    return m==0 ? R(sqrt(13./27.)) : m<4 ? R(2./3.) : R(sqrt(2./27.));
}

template<class N,class R>
__device__ __forceinline__ N geometry(const N* d,bool balanced,N* x,N& chi,N& slope) {
    N r2=d[0]*d[0]+d[1]*d[1]+d[2]*d[2];
    if (num_val(r2)<=R(0) || num_val(r2)>=R(36)) {
        #pragma unroll
        for (int m=0;m<9;++m) x[m]=N(0);
        chi=N(0);
        return N(0);
    }
    N r=num_sqrt(r2), inv=N(1)/r;
    chi=cutoff(r,R(6),slope);
    harmonic<2>(d[0]*inv,d[1]*inv,d[2]*inv,x);
    #pragma unroll
    for (int m=0;m<9;++m) x[m]*=chi*weight<R>(m,balanced);
    return r;
}

// One warp computes the Cholesky factor (reciprocal diagonal), then solves
// for nine columns of the inverse in parallel. No edge solves or pivot clamps:
// G=I+X X^T is positive definite even for an isolated or collinear site.
template<class N>
__device__ __forceinline__ void inverse(N* L,N* H) {
    int i=threadIdx.x;
    #pragma unroll
    for (int k=0;k<9;++k) {
        N a(0);
        if (i>=k && i<9) {
            a=L[i*9+k];
            #pragma unroll
            for (int j=0;j<k;++j) a-=L[i*9+j]*L[k*9+j];
            if (i==k) L[k*9+k]=num_rsqrt(a);
        }
        __syncwarp();
        if (i>k && i<9) L[i*9+k]=a*L[k*9+k];
        __syncwarp();
    }
    if (i<9) {
        N col[9];
        #pragma unroll
        for (int k=0;k<9;++k) {
            N a(i==k);
            #pragma unroll
            for (int j=0;j<k;++j) a-=L[k*9+j]*col[j];
            col[k]=a*L[k*9+k];
        }
        #pragma unroll
        for (int k=8;k>=0;--k) {
            N a=col[k];
            #pragma unroll
            for (int j=k+1;j<9;++j) a-=L[j*9+k]*col[j];
            col[k]=a*L[k*9+k];
            if (k>=i) {
                H[k*9+i]=col[k];
                if (k!=i) H[i*9+k]=col[k];
            }
        }
    }
}

// 45 symmetric entries in cyclic diagonals, 9*C cross moments, then eight
// channel norms. One accumulator per thread; the reduction order is CSR order.
// In reverse the same tile gathers bar(H), bar(U), bar(D) from packet seeds.
template<bool Back,int C,class N,class R>
__device__ __forceinline__ void moments(Plan plan,Batch<N,R> b,Tape<N> t,Site<N,C,Back>& z) {
    constexpr bool mixed=!std::is_same_v<N,R>;
    const int i=blockIdx.x, tid=threadIdx.x, end=b.ptr[i+1];
    const int row=tid%9, col=(row+tid/9)%9, p=tid-45, k=p-9*C;
    N sum(0);
    for (int base=b.ptr[i];base<end;base+=tile) {
        int count=min(tile,end-base);
        if (tid<count) {
            int e=base+tid;
            N slope;
            z.r[tid]=geometry<N,R>(b.d+3*e,plan.variant==4,z.x[tid],z.chi[tid],slope);
            if constexpr (Back) {
                const N* q=t.ridge+size_t(e)*17;
                const N* dq=t.dridge+size_t(e)*17;
                N rh=num_rsqrt(N(1)-q[0]), dot(0);
                #pragma unroll
                for (int j=0;j<8;++j) {
                    z.v[tid][j]=dq[1+j]*rh*z.invD[j]; // bar(v-U^T x)
                    N prod=dq[1+j]*q[1+j];
                    z.dnorm[tid][j]=prod;
                    if constexpr (!mixed) dot+=prod;
                }
                if constexpr (!mixed) z.dh[tid]=dq[0]+R(.5)*dot*rh*rh;
            }
        }
        __syncthreads();
        if constexpr (!Back) {
            int lane=tid%C, u=tid/C, e=base+u;
            if (u<count) {
                N v(0);
                if (num_val(z.r[u])>R(0))
                    v=z.chi[u]*num_tanh(radial(plan,b,i,b.dst[e],z.r[u],lane^8));
                z.v[u][lane]=v;
                if (lane<8) t.ridge[size_t(e)*17+9+lane]=v;
            }
            __syncthreads();
        }
        if (tid<45) {
            if constexpr (!Back || !mixed) {
                for (int u=0;u<count;++u) {
                    N a=z.x[u][row]*z.x[u][col];
                    if constexpr (Back) a*=z.dh[u];
                    sum+=a;
                }
            }
        } else if (p<9*C) {
            if (!Back || p%C<8)
                for (int u=0;u<count;++u) sum+=z.x[u][p/C]*z.v[u][p%C];
        } else if (k<8) {
            for (int u=0;u<count;++u) {
                if constexpr (Back) sum+=z.dnorm[u][k];
                else sum+=z.v[u][k]*z.v[u][k];
            }
        }
        __syncthreads();
    }
    if (tid<45) {
        if constexpr (!Back) if (row==col) sum+=N(1);
        z.G[row*9+col]=sum;
        if (row!=col) z.G[col*9+row]=sum;
    } else if (p<9*C) z.B[p]=Back ? -sum : sum;
    else if (k<8) {
        if constexpr (Back) z.norm[k]=R(-.5)*sum*z.invD[k]*z.invD[k];
        else z.norm[k]=N(1)+sum;
    }
    __syncthreads();
}

template<int C,class N>
__device__ __forceinline__ void solve(Site<N,C,false>& z,N* saved,N* K) {
    int tid=threadIdx.x;
    if (tid<32) inverse(z.G,z.H);
    __syncthreads();
    if (tid<81) saved[tid]=z.H[tid];
    if (tid<9*C) {
        N u(0);
        #pragma unroll
        for (int m=0;m<9;++m) u+=z.H[tid/C*9+m]*z.B[m*C+tid%C];
        z.U[tid]=u;
        saved[81+tid]=u;
    }
    __syncthreads();
    int a=tid/C, c=tid%C;
    if (a<C && c<=a) {
        N v(0);
        #pragma unroll
        for (int m=0;m<9;++m) v+=z.B[m*C+a]*z.U[m*C+c];
        K[a*(a+1)/2+c]=v;
        if (a==c && a<8) {
            z.invD[a]=num_rsqrt(z.norm[a]-v);
            saved[81+9*C+a]=z.invD[a];
        }
    }
    __syncthreads();
}

// U=H B, K=B^T H B. Pull back implicitly; never differentiate a factorization
// or form one inverse per deleted bond (Sherman & Morrison, 1950).
// Let P=H bar(U) and S=bar(K)+bar(K)^T, including the -diag(K) in D.
// bar(B)=P+U S; bar(G)+bar(G)^T=-(2 H bar(H) H+bar(B) U^T+U P^T).
template<int C,class N,class R>
__device__ __forceinline__ void solve_back(Site<N,C,true>& z,const N* dK) {
    constexpr bool mixed=!std::is_same_v<N,R>;
    const int t=threadIdx.x;
    if (t<9*C) {
        N p(0);
        #pragma unroll
        for (int m=0;m<9;++m) p+=z.H[t/C*9+m]*z.B[m*C+t%C];
        z.HU[t]=p;
    }
    if constexpr (!mixed) if (t<81) {
        N v(0);
        #pragma unroll
        for (int m=0;m<9;++m) v+=z.H[t/9*9+m]*z.G[m*9+t%9];
        z.HH[t]=v;
    }
    __syncthreads();
    if (t<9*C) {
        int j=t%C;
        N r=z.HU[t];
        #pragma unroll
        for (int c=0;c<C;++c) {
            int hi=max(j,c), lo=min(j,c);
            N s=dK[hi*(hi+1)/2+lo];
            if (j==c) {
                if (c<8) s-=z.norm[c];
                s*=N(2);
            }
            r+=z.U[t/C*C+c]*s;
        }
        z.B[t]=r;
    }
    __syncthreads();
    // x depends only on geometry. In the mixed pass we need its tangent
    // but no geometry adjoint, so skip the entire bar(G) path.
    if constexpr (!mixed) if (t<81) {
        int a=t/9, c=t%9;
        N v(0);
        #pragma unroll
        for (int m=0;m<9;++m) v+=z.HH[a*9+m]*z.H[m*9+c];
        v*=N(2);
        #pragma unroll
        for (int j=0;j<C;++j) v+=z.B[a*C+j]*z.U[c*C+j]+z.U[a*C+j]*z.HU[c*C+j];
        z.G[t]=-v;
    }
    __syncthreads();
}

template<int C,class N,class R>
__device__ __forceinline__ void query(const Site<N,C,false>& z,const N* x,N* q) {
    N h(0);
    #pragma unroll
    for (int a=0;a<9;++a) {
        N v(0);
        #pragma unroll
        for (int m=0;m<a;++m) v+=z.H[a*9+m]*x[m];
        h+=x[a]*(R(2)*v+z.H[a*9+a]*x[a]);
    }
    q[0]=h;
    N scale=num_rsqrt(N(1)-h);
    #pragma unroll
    for (int j=0;j<8;++j) {
        N v=q[9+j];
        #pragma unroll
        for (int m=0;m<9;++m) v-=x[m]*z.U[m*C+j];
        q[1+j]=v*scale*z.invD[j];
    }
}

template<int C,class N,class R>
__device__ __forceinline__ void pull(Plan plan,Batch<N,R> b,Tape<N> t,const Site<N,C,true>& z,
                                      int i,int e,const N* x,N r,N chi,N slope) {
    constexpr bool mixed=!std::is_same_v<N,R>;
    const N* q=t.ridge+size_t(e)*17;
    const N* dq=t.dridge+size_t(e)*17;
    N rh=num_rsqrt(N(1)-q[0]);
    Spline<N,R> spline(plan,b,i,b.dst[e],r);
    R dx[9]={},dr=0,dchi=0,dot=0;
    #pragma unroll 2
    for (int j=0;j<C;++j) {
        N dv(0), residual(0);
        #pragma unroll
        for (int m=0;m<9;++m) dv+=x[m]*z.B[m*C+j];
        if (j<8) {
            residual=dq[1+j]*rh*z.invD[j];
            dv+=dq[9+j]+residual+R(2)*z.norm[j]*q[9+j];
            if constexpr (!mixed) dot+=dq[1+j]*q[1+j];
        }
        N y=num_tanh(spline.eval(j^8));
        N d=spline.back(j^8,chi*dv*(N(1)-y*y));
        if constexpr (!mixed) {
            dr+=d;
            dchi+=y*dv;
            #pragma unroll
            for (int m=0;m<9;++m) dx[m]+=z.B[m*C+j]*(chi*y)-z.U[m*C+j]*residual;
        }
    }
    if constexpr (!mixed) {
        R twice_dh=R(2)*dq[0]+dot*rh*rh;
        R inv=R(1)/r, n[3],dy[9],dn[3];
        for (int a=0;a<3;++a) n[a]=b.d[3*e+a]*inv;
        harmonic<2>(n[0],n[1],n[2],dy);
        #pragma unroll
        for (int m=0;m<9;++m) {
            #pragma unroll
            for (int a=0;a<9;++a) dx[m]+=(z.G[m*9+a]+twice_dh*z.H[m*9+a])*x[a];
            R bar=dx[m]*weight<R>(m,plan.variant==4);
            dchi+=bar*dy[m];
            dy[m]=chi*bar;
        }
        harmonic_back<2>(n[0],n[1],n[2],dy,dn);
        dr+=slope*dchi;
        R radial_dn=n[0]*dn[0]+n[1]*dn[1]+n[2]*dn[2];
        for (int a=0;a<3;++a) b.dd[3*e+a]+=n[a]*dr+(dn[a]-n[a]*radial_dn)*inv;
    }
}

template<bool Back,int C,class N,class R>
__global__ void kernel(Plan plan,Batch<N,R> b,Tape<N> t) {
    extern __shared__ double f4_ridge_tile[];
    auto& z=*reinterpret_cast<Site<N,C,Back>*>(f4_ridge_tile);
    int i=blockIdx.x,tid=threadIdx.x;
    size_t koff=size_t(i)*(C*(C+1)/2);
    N* saved=t.solve+size_t(i)*(81+9*C+8);
    if constexpr (Back) {
        if (tid<81) z.H[tid]=saved[tid];
        if (tid<9*C) z.U[tid]=saved[81+tid];
        if (tid<8) z.invD[tid]=saved[81+9*C+tid];
        __syncthreads();
    }
    moments<Back,C>(plan,b,t,z);
    if constexpr (Back) solve_back<C,N,R>(z,t.dK+koff);
    else solve(z,saved,t.K+koff);
    for (int e=b.ptr[i]+tid;e<b.ptr[i+1];e+=blockDim.x) {
        N x[9],chi,slope;
        N r=geometry<N,R>(b.d+3*e,plan.variant==4,x,chi,slope);
        if constexpr (Back) {
            if (num_val(r)>R(0)) pull<C>(plan,b,t,z,i,e,x,r,chi,slope);
        } else query<C,N,R>(z,x,t.ridge+size_t(e)*17);
    }
}
} // namespace regression

template<bool Back,class N,class R>
inline void ridge(const Plan& plan,const Layout&,const Batch<N,R>& b,const Tape<N>& t,cudaStream_t stream) {
    if (!plan.ridge() || !b.n) return;
    if (plan.align()) regression::kernel<Back,16><<<b.n,16*regression::tile,sizeof(regression::Site<N,16,Back>),stream>>>(plan,b,t);
    else regression::kernel<Back,8><<<b.n,8*regression::tile,sizeof(regression::Site<N,8,Back>),stream>>>(plan,b,t);
}
} // namespace loup_f::f4
