#pragma once
#include "f4_base.cuh"

// Site-local density products (Drautz, Phys. Rev. B 99, 014104 (2019),
// doi:10.1103/PhysRevB.99.014104); equivariant intermediates as in MACE
// (Batatia et al., arXiv:2206.07697). V49 uses two independent densities,
// plus transverse transport. Included after the P14 helpers in message.cuh.
namespace loup_f::f4 {
namespace invariant {

// One warp per site. The forward owns output pairs; the transpose gathers
// into disjoint input components. N is either a real or a force-training Dual.
constexpr int warps=4;
__device__ constexpr int tri(int i,int j) { return i*(i+1)/2+j; }
__device__ constexpr int row(int k) {
    return (k>=1)+(k>=3)+(k>=6)+(k>=10)+(k>=15)+(k>=21)+(k>=28);
}

// [scalar8 | lower Gram(v)36 | lower Gram(Q)36] in both x and y.
template<bool Back,class N>
__device__ __forceinline__ void gram(int lane,const N* a,N* f,N* da) {
    if (lane<8) {
        if constexpr (Back) da[lane]=f[lane];
        else f[lane]=a[lane];
    }
    if constexpr (!Back) {
        for (int k=lane;k<36;k+=32) {
            int i=row(k),j=k-tri(i,0);
            N v(0),q(0);
            #pragma unroll
            for (int m=1;m<4;++m) v+=a[8*m+i]*a[8*m+j];
            #pragma unroll
            for (int m=4;m<9;++m) q+=a[8*m+i]*a[8*m+j];
            f[8+k]=v; f[44+k]=q;
        }
    } else {
        #pragma unroll
        for (int p=8+lane;p<72;p+=32) {
            const int i=p%8;
            const N* h=f+(p<32?8:44);
            N sum=a[p]*h[tri(i,i)]; // diagonal occurs twice
            #pragma unroll
            for (int j=0;j<8;++j)
                sum+=a[p-i+j]*h[i>=j?tri(i,j):tri(j,i)];
            da[p]=sum;
        }
    }
}

// Schmidt order (y,z,x; xy,yz,zz,xz,xx-yy) to the P14 orthonormal STF
// basis. u=Qv is shared by the cubic v.u and quartic u.u. For the pullback
// du=c_bar*v+2*p_bar*u, dv=c_bar*u+Q*du, dQ=STF(du (x) v).
template<bool Back,int S,class N>
__device__ __forceinline__ void higher(const N* a,N* da,N& cubic,N& power) {
    using R=typename ScalarOf<N>::type;
    N v[3]={a[2*S],a[0],a[S]},q[5]={a[7*S],a[5*S],a[3*S],a[6*S],a[4*S]},u[3];
    q_apply(q,v,u);
    if constexpr (!Back) {
        cubic=v[0]*u[0]+v[1]*u[1]+v[2]*u[2];
        power=u[0]*u[0]+u[1]*u[1]+u[2]*u[2];
    } else {
        N du[3],dv[3],dq[5];
        #pragma unroll
        for (int i=0;i<3;++i) du[i]=cubic*v[i]+R(2)*power*u[i];
        q_apply(q,du,dv);
        q_project(du,v,dq);
        #pragma unroll
        for (int i=0;i<3;++i) da[((i+2)%3)*S]+=dv[i]+cubic*u[i];
        da[7*S]+=dq[0]; da[5*S]+=dq[1]; da[3*S]+=dq[2];
        da[6*S]+=dq[3]; da[4*S]+=dq[4];
    }
}

// O mass (l=1,3), E mass (l=2), unconditional l=4. In non-contrast
// variants all four use the positive 6 A envelope rather than learned w.
__device__ constexpr int mass(int m) {
    return m<3 ? 42+6*m : m<8 ? 6*(m-2) : m<15 ? 60+6*(m-8) : 174+m-15;
}

template<bool Back,class N>
__device__ __forceinline__ void ridge_features(int lane,bool full,size_t site,N* f,Tape<N> t) {
    using R=typename ScalarOf<N>::type;
    const size_t start=site*(full?136:36);
    for (int k=lane;k<36;k+=32) {
        const int i=row(k),j=k-tri(i,0);
        const int xy=tri(i+8,j),yx=tri(j+8,i),xx=tri(i+8,j+8);
        // H: pool the full 16-channel K with (raw+y)/sqrt(2). For i=j
        // both off-block terms address the same packed element.
        if constexpr (!Back) {
            const N* K=t.K+start;
            f[92+k]=full ? R(1./16)*(K[k]+K[xy]+K[yx]+K[xx]) : R(.125)*K[k];
        } else {
            N* dK=t.dK+start;
            N h=(full?R(1./16):R(.125))*f[92+k];
            dK[k]+=h;
            if (full) { dK[xy]+=h; dK[yx]+=h; dK[xx]+=h; }
        }
    }
}

template<bool Back,class N,class R>
__global__ void local_kernel(Plan plan,int n,Tape<N> t) {
    const int lane=threadIdx.x%32,warp=threadIdx.x/32;
    const size_t i=blockIdx.x*warps+warp;
    if (i>=size_t(n)) return;
    constexpr int width=128+96+(Back?96:0);
    __shared__ R scratch[warps][width*sizeof(N)/sizeof(R)];
    N* f=reinterpret_cast<N*>(scratch[warp]);
    N *a=f+128,*g=a+72,*da=Back?g+24:nullptr,*dg=Back?da+72:nullptr;
    const N* mom=t.mom+i*183;
    N* dm=Back?t.dmom+i*183:nullptr;
    for (int k=lane;k<72;k+=32) a[k]=R(.125)*mom[102+k];
    if (lane<24) g[lane]=R(.125)*mom[mass(lane)];
    if constexpr (Back) {
        for (int k=lane;k<128;k+=32) f[k]=t.dx[i*128+k];
    }
    __syncwarp();
    gram<Back>(lane,a,f,da);
    if constexpr (!Back) {
        if (lane<4) {
            N p(0);
            for (int m=lane*(lane+2);m<(lane+1)*(lane+3);++m) p+=g[m]*g[m];
            f[80+lane]=p;
        }
    } else {
        if (lane<24) {
            const int l=(lane>=3)+(lane>=8)+(lane>=15);
            dg[lane]=R(2)*f[80+l]*g[lane];
        }
        __syncwarp();
    }
    if (lane<(plan.ridge()?4:8)) {
        const int k=84+lane+(lane>=4?4:0);
        higher<Back,8>(a+8+lane,Back?da+8+lane:nullptr,f[k],f[k+4]);
    }
    if (plan.ridge()) {
        ridge_features<Back>(lane,plan.align(),i,f,t);
    } else {
        if (!lane) higher<Back,1>(g,dg,f[126],f[127]);
        if constexpr (!Back) {
            if (lane<8) {
                N v(0),q(0);
                #pragma unroll
                for (int m=0;m<3;++m) v+=a[8+8*m+lane]*g[m];
                #pragma unroll
                for (int m=3;m<8;++m) q+=a[8+8*m+lane]*g[m];
                f[100+lane]=v; f[108+lane]=q;
            }
        } else {
            __syncwarp(); // component ownership changes after higher()
            for (int k=lane;k<64;k+=32) da[k+8]+=g[k/8]*f[(k<24?100:108)+k%8];
            if (lane<8) {
                N sum(0);
                #pragma unroll
                for (int k=0;k<8;++k) sum+=a[8+8*lane+k]*f[(lane<3?100:108)+k];
                dg[lane]+=sum;
            }
        }
        if (plan.bridge()) {
            // B,E,G: scalar mass and four signed sums in each bank. Keep
            // G's dispersion exclusive to the bridge, not the local MLP.
            if (lane<10) {
                const int k=lane<5?lane:36+lane-5;
                if constexpr (Back) dm[k]+=R(.125)*f[116+lane];
                else f[116+lane]=R(.125)*mom[k];
            }
        } else {
            // A has no banks. Retain coordination and cyclic chemical pairs.
            const N z=R(.125)*mom[0];
            if constexpr (!Back) {
                if (!lane) { f[116]=z; f[117]=z*z; }
                if (lane<8) f[118+lane]=a[lane]*a[(lane+1)%8];
            } else {
                if (!lane) dm[0]+=R(.125)*(f[116]+R(2)*z*f[117]);
                if (lane<8) da[lane]+=f[118+lane]*a[(lane+1)%8]+f[118+(lane+7)%8]*a[(lane+7)%8];
            }
        }
    }
    __syncwarp();
    if constexpr (Back) {
        for (int k=lane;k<72;k+=32) dm[102+k]+=R(.125)*da[k];
        if (lane<24) dm[mass(lane)]+=R(.125)*dg[lane];
    } else {
        for (int k=lane;k<128;k+=32) t.x[i*128+k]=f[k];
    }
}

// Project the unscaled raw angular channels with the two sets of eight
// context-dependent coefficients. In reverse each lane owns one coefficient
// per degree and all its raw components; the dense stage consumes dvqw.
template<bool Back,class N,class R>
__global__ void project_kernel(int n,Tape<N> t) {
    const size_t i=blockIdx.x*16+threadIdx.x/8;
    if (i>=size_t(n)) return;
    const int k=threadIdx.x%8;
    constexpr R gain=R(.3535533905932737622);
    const N *a=t.mom+i*183+110,*w=t.vqw+i*16;
    if constexpr (!Back) {
        N z(0);
        #pragma unroll
        for (int j=0;j<8;++j) z+=a[8*k+j]*w[(k<3?0:8)+j];
        t.vq[i*8+k]=gain*z;
    } else {
        N v(0),q(0);
        #pragma unroll
        for (int m=0;m<8;++m) {
            N h=gain*t.dvq[i*8+m];
            t.dmom[i*183+110+m*8+k]+=h*w[(m<3?0:8)+k];
            if (m<3) v+=h*a[m*8+k]; else q+=h*a[m*8+k];
        }
        t.dvqw[i*16+k]+=v; t.dvqw[i*16+8+k]+=q;
    }
}

template<bool Back,class N,class R>
__global__ void post_kernel(bool transport,int n,Tape<N> t) {
    const int lane=threadIdx.x%32,warp=threadIdx.x/32;
    const size_t i=blockIdx.x*warps+warp;
    if (i>=size_t(n)) return;
    constexpr int width=128+72+8+80+(Back?72:0);
    __shared__ R scratch[warps][width*sizeof(N)/sizeof(R)];
    N* f=reinterpret_cast<N*>(scratch[warp]);
    N *a=f+128,*g=a+72,*b=g+8,*p=b+72,*db=Back?b+80:nullptr;
    const N *mom=t.mom+i*183,*msg=t.msg+i*82;
    N *dm=Back?t.dmom+i*183:nullptr,*ds=Back?t.dmsg+i*82:nullptr;
    for (int k=lane;k<72;k+=32) {
        a[k]=R(.125)*mom[102+k]; b[k]=R(.25)*msg[k];
    }
    if (lane<8) {
        g[lane]=R(.125)*mom[mass(lane)];
        if (transport) p[lane]=R(.25)*msg[72+lane];
    }
    if constexpr (Back) {
        for (int k=lane;k<128;k+=32) f[k]=t.dy[i*128+k];
    }
    __syncwarp();
    gram<Back>(lane,b,f,db);
    if (lane<8) {
        if constexpr (!Back) f[80+lane]=a[lane]*b[lane];
        else {
            dm[102+lane]+=R(.125)*f[80+lane]*b[lane];
            db[lane]+=f[80+lane]*a[lane];
        }
    }
    // Degree-separated local/incoming dots: channel k against k and k+1.
    if constexpr (!Back) {
        const int k=lane%8,j=(k+(lane/8)%2)%8;
        N z(0);
        for (int m=lane<16?1:4;m<(lane<16?4:9);++m) z+=a[8*m+k]*b[8*m+j];
        f[88+lane]=z;
    } else {
        #pragma unroll
        for (int e=lane;e<64;e+=32) {
            const int k=e%8,m=e/8,base=m<3?88:104;
            const int prev=(k+7)%8,next=(k+1)%8;
            dm[110+e]+=R(.125)*(f[base+k]*b[8+e]+f[base+8+k]*b[8+8*m+next]);
            db[8+e]+=f[base+k]*a[8+e]+f[base+8+prev]*a[8+8*m+prev];
        }
        __syncwarp();
    }
    if (transport) {
        // The self term is an edgewise sum of squared gated fields, so
        // subtracting it leaves only distinct-neighbor interactions.
        if constexpr (!Back) {
            if (lane<2) {
                N norm(0),geom(0),incoming(0);
                for (int m=lane?3:0;m<(lane?8:3);++m) {
                    norm+=p[m]*p[m]; geom+=p[m]*g[m]; incoming+=p[m]*b[8+8*m+4*lane];
                }
                f[120+lane]=norm; f[122+lane]=norm-R(.0625)*msg[80+lane];
                f[124+lane]=geom; f[126+lane]=incoming;
            }
        } else {
            if (lane<8) {
                const int l=lane>=3;
                ds[72+lane]+=R(.25)*(R(2)*(f[120+l]+f[122+l])*p[lane]
                    +f[124+l]*g[lane]+f[126+l]*b[8+8*lane+4*l]);
                dm[mass(lane)]+=R(.125)*f[124+l]*p[lane];
                db[8+8*lane+4*l]+=f[126+l]*p[lane];
            }
            if (lane<2) ds[80+lane]-=R(.0625)*f[122+lane];
        }
    } else if (lane<8) {
        // Without transverse fields, use the same eight slots for mixed
        // geometric/incoming dots in the two matching channel groups.
        if constexpr (!Back) {
            N z(0);
            for (int m=lane<4?0:3;m<(lane<4?3:8);++m) z+=g[m]*b[8+8*m+lane];
            f[120+lane]=z;
        } else {
            N z(0);
            #pragma unroll
            for (int j=0;j<4;++j) {
                int k=(lane<3?0:4)+j;
                z+=f[120+k]*b[8+8*lane+k];
                db[8+8*lane+k]+=f[120+k]*g[lane];
            }
            dm[mass(lane)]+=R(.125)*z;
        }
    }
    __syncwarp();
    if constexpr (Back) {
        for (int k=lane;k<72;k+=32) ds[k]+=R(.25)*db[k];
    } else {
        for (int k=lane;k<128;k+=32) t.y[i*128+k]=f[k];
    }
}
} // namespace invariant

template<bool Back,class N,class R>
inline void features(const Plan& plan,const Layout&,const Batch<N,R>& b,const Tape<N>& t,cudaStream_t stream) {
    constexpr int w=invariant::warps;
    if (b.n) invariant::local_kernel<Back,N,R><<<(b.n+w-1)/w,32*w,0,stream>>>(plan,b.n,t);
}

template<bool Back,class N,class R>
inline void project(const Plan&,const Layout&,const Batch<N,R>& b,const Tape<N>& t,cudaStream_t stream) {
    if (b.n) invariant::project_kernel<Back,N,R><<<(b.n+15)/16,128,0,stream>>>(b.n,t);
}

template<bool Back,class N,class R>
inline void post(const Plan& plan,const Layout&,const Batch<N,R>& b,const Tape<N>& t,cudaStream_t stream) {
    constexpr int w=invariant::warps;
    if (b.n) invariant::post_kernel<Back,N,R><<<(b.n+w-1)/w,32*w,0,stream>>>(plan.transport(),b.n,t);
}
} // namespace loup_f::f4
