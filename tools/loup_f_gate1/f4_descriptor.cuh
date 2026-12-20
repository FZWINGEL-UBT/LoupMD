#pragma once
#include "f4_moments.cuh"
#include "f4_radial.cuh"

// Cavity: exact leave-one-bond-out chemical contrast, followed by two-ended
// reconstruction. Related ideas: directional triplets (Klicpera et al.,
// arXiv:2003.03123), feature-map attention (Katharopoulos et al.,
// arXiv:2006.16236), atom-owned reductions (Liu et al., arXiv:2611.03276).
// The two parity kernels and the transverse response below are specific to F4.
namespace loup_f::f4 {
namespace cavity {

// A subgroup handles one directed image, including a partial final warp of
// images. The shuffle mask never names a neighboring subgroup in its loop.
template<int W> __device__ __forceinline__ unsigned mask() {
    return (0xffffffffu>>(32-W))<<((threadIdx.x&31)&~(W-1));
}
template<int W,class N> __device__ __forceinline__ N lane_value(N a,int lane) {
    if constexpr(std::is_same_v<N,typename ScalarOf<N>::type>)
        return __shfl_sync(mask<W>(),a,lane,W);
    else return {__shfl_sync(mask<W>(),a.v,lane,W),__shfl_sync(mask<W>(),a.d,lane,W)};
}
template<int W,class N> __device__ __forceinline__ N sum(N a) {
    #pragma unroll
    for(int k=W/2;k;k>>=1) {
        if constexpr(std::is_same_v<N,typename ScalarOf<N>::type>)
            a+=__shfl_xor_sync(mask<W>(),a,k,W);
        else {
            a.v+=__shfl_xor_sync(mask<W>(),a.v,k,W);
            a.d+=__shfl_xor_sync(mask<W>(),a.d,k,W);
        }
    }
    return a;
}
template<int W,class N> __device__ __forceinline__ N streams(N a) {
    #pragma unroll
    for(int k=16;k>=W;k>>=1) {
        if constexpr(std::is_same_v<N,typename ScalarOf<N>::type>)
            a+=__shfl_xor_sync(0xffffffffu,a,k);
        else {
            a.v+=__shfl_xor_sync(0xffffffffu,a.v,k);
            a.d+=__shfl_xor_sync(0xffffffffu,a.d,k);
        }
    }
    return a;
}

template<class N> struct Ray {
    using R=typename ScalarOf<N>::type;
    N x,y,z,r;
    __device__ __forceinline__ bool load(const N* d) {
        N a=d[0],b=d[1],c=d[2],r2=a*a+b*b+c*c;
        if(num_val(r2)<=R(0) || num_val(r2)>=R(4.2)*R(4.2))return false;
        r=num_sqrt(r2);
        N inv=N(1)/r;
        x=a*inv; y=b*inv; z=c*inv;
        return true;
    }
    // dE/dd = dr n + (I-nn^T) dn/r. Only the primal force pass needs
    // displacement adjoints; the mixed pass differentiates the weights.
    __device__ __forceinline__ void add(R* dd,R dr,const R* dn) const {
        R inv=R(1)/r, along=dr-(x*dn[0]+y*dn[1]+z*dn[2])*inv;
        dd[0]+=along*x+inv*dn[0];
        dd[1]+=along*y+inv*dn[1];
        dd[2]+=along*z+inv*dn[2];
    }
};

// E = (P0 + gamma P2)/2, O = P0/2 + (.3+.2 alpha) P1 +
// .2(1-alpha) P3. Each half-warp owns one query: eight lanes per bank,
// four for signed channels and two for mass and squared magnitude.
__host__ __device__ constexpr int index(bool odd,int m) {
    return odd ? (m<4 ? m : m+5) : (m ? m+3 : 0);
}
template<class R> __host__ __device__ constexpr R derivative(bool odd,int m) {
    return !m ? R(0) : !odd ? R(.5) : m<4 ? R(.2) : R(-.2);
}
template<class N> __device__ __forceinline__ N weight(bool odd,int m,N a) {
    using R=typename ScalarOf<N>::type;
    if(!m)return N(.5);
    if(!odd)return R(.5)*a;
    return m<4 ? R(.3)+R(.2)*a : R(.2)*(R(1)-a);
}

template<bool Back,bool Ridge,bool Disp,class N,class R>
__global__ void query_kernel(Plan plan,Layout l,Batch<N,R> b,Tape<N> t) {
    constexpr bool primal=std::is_same_v<N,R>;
    constexpr int gains=Disp ? 4 : 3;
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(i>=b.n)return;
    const int lane=threadIdx.x%32,slot=lane%8,h=(lane/8)%2,k=4*h+slot%4;
    const bool chem=slot<4,active=slot<(Disp ? 6 : 5);
    const int field=chem ? slot+1 : slot==4 ? 0 : 5;
    const int base=183*i+36*h+field;
    const R* g=b.p+l.qgain+k;
    N dc(0),dm[11]={};
    R dg[gains]={};
    for(int e=b.ptr[i]+lane/16;e<b.ptr[i+1];e+=2) {
        Ray<N> n;
        if(!n.load(b.d+3*e))continue;
        const int addr=8*e+k;
        if constexpr(Ridge) {
            const N* row=t.ridge+17*e;
            N v=row[9+k],s=row[1+k],a=row[0];
            if constexpr(!Back) {
                if(chem)t.packet[addr]=num_tanh(t.c[8*i+k]+g[0]*v+g[8]*s+g[16]*a);
            } else {
                N f=t.packet[addr],bar=chem ? (R(1)-f*f)*t.dpacket[addr] : N(0);
                N* d=t.dridge+17*e;
                N ba=sum<16>(bar*g[16]);
                if(!(lane%16))d[0]+=ba;
                if(chem) {
                    d[9+k]+=bar*g[0]; d[1+k]+=bar*g[8]; dc+=bar;
                    if constexpr(!primal) {
                        dg[0]+=(bar*v).d; dg[1]+=(bar*s).d; dg[2]+=(bar*a).d;
                    }
                }
            }
        } else {
            Spline<N,R> spline(plan,b,i,b.dst[e],n.r);
            N y=chem ? num_tanh(spline.eval(8+k)) : N(0);
            N slope,chi=cutoff(n.r,R(6),slope);
            N sw=lane_value<8>(slot==4 ? num_sigmoid(spline.eval(32+h)) : N(0),4);
            N u(0);
            if(slot==5)u=h ? num_sigmoid(spline.eval(35)) : num_tanh(spline.eval(34));
            u=lane_value<8>(u,5);
            N a=h ? R(.25)+R(.5)*u : u;
            N Y[16];
            harmonic<3>(n.x,n.y,n.z,Y);
            N projection(0),da(0);
            #pragma unroll
            for(int m=0;m<11;++m)if((h || m<6) && active) {
                N v=t.mom[base+6*m]*Y[index(h,m)];
                projection+=weight(h,m,a)*v;
                if constexpr(Back)da+=derivative<R>(h,m)*v;
            }
            const N mass=lane_value<8>(projection,4);
            const N self=h ? N(1) : R(.5)*(R(1)+a);
            const N D=mass-chi*sw*self,inv=N(1)/(R(1)+D),occupancy=D*inv;
            // Subtract self only from support. Both difference numerators
            // use inclusive moments: the diagonal already cancels exactly.
            N J=(mass*y-projection)*inv,V(0);
            if constexpr(Disp) {
                N partial=chem ? y*(mass*y-R(2)*projection) : slot==5 ? projection : N(0);
                V=sum<8>(partial)*inv;
            }
            if constexpr(!Back) {
                if(chem) {
                    N value=t.c[8*i+k]+g[0]*y+g[8]*J+g[16]*occupancy;
                    if constexpr(Disp)value+=g[24]*V;
                    t.packet[addr]=num_tanh(value);
                }
            } else {
                const N f=t.packet[addr],bar=chem ? (R(1)-f*f)*t.dpacket[addr] : N(0);
                dc+=bar;
                if constexpr(!primal) {
                    dg[0]+=(bar*y).d; dg[1]+=(bar*J).d; dg[2]+=(bar*occupancy).d;
                    if constexpr(Disp)dg[3]+=(bar*V).d;
                }
                N dJ=bar*g[8]*inv,dV(0);
                if constexpr(Disp)dV=sum<8>(bar*g[24])*inv;
                N dD=sum<8>(bar*g[16]*inv*inv-dJ*J)-dV*V;
                N dmass=dD+sum<8>(y*(dJ+dV*y));
                N dproj=chem ? -dJ-R(2)*y*dV : slot==4 ? dmass : slot==5 ? dV : N(0);
                N dangle=sum<8>(dproj*da);
                if(!h)dangle-=R(.5)*dD*chi*sw;
                N dr(0);
                if(chem) {
                    N dy=g[0]*bar+dJ*mass+R(2)*dV*(mass*y-projection);
                    dr=spline.back(8+k,dy*(R(1)-y*y));
                } else if(slot==4) {
                    N dw=-dD*self;
                    dr=spline.back(32+h,dw*chi*sw*(R(1)-sw))+dw*sw*slope;
                } else if(slot==5) {
                    dr=spline.back(34+h,dangle*(h ? R(.5)*u*(R(1)-u) : R(1)-u*u));
                }
                R dY[16]={};
                #pragma unroll
                for(int m=0;m<11;++m)if(h || m<6) {
                    int aidx=index(h,m);
                    N q=dproj*weight(h,m,a);
                    dm[m]+=q*Y[aidx];
                    if constexpr(primal)dY[aidx]=sum<8>(q*t.mom[base+6*m]);
                }
                if constexpr(primal) {
                    R dn[3]={};
                    if(!slot)harmonic_back<3>(n.x,n.y,n.z,dY,dn);
                    R rbar=sum<16>(dr);
                    #pragma unroll
                    for(int j=0;j<3;++j)dn[j]=lane_value<16>(dn[j],0)+lane_value<16>(dn[j],8);
                    if(!(lane%16))n.add(b.dd+3*e,rbar,dn);
                }
            }
        }
    }
    if constexpr(Back) {
        dc=streams<16>(dc);
        if(lane<16 && chem)t.dc[8*i+k]+=dc;
        if constexpr(!primal) {
            #pragma unroll
            for(int j=0;j<gains;++j) {
                R a=streams<16>(dg[j]);
                if(lane<16 && chem)atomic_add_real(b.gp+l.qgain+8*j+k,a);
            }
        }
        if constexpr(!Ridge) {
            #pragma unroll
            for(int m=0;m<11;++m) {
                N a=streams<16>(dm[m]);
                if(lane<16 && active && (h || m<6))t.dmom[base+6*m]+=a;
            }
        }
    }
}

// Components of an orthonormal Cartesian STF basis contracted with n.
// The vector slots are y,z,x; the tensor slots are xy,yz,20,xz,22.
// Thus a Euclidean cotangent in these five slots uses the same mapping
// as its primal, including the sqrt(2) weighting of off-diagonals.
template<class N> struct Vec {
    N x,y,z;
    __device__ __forceinline__ N dot(Vec b) const { return x*b.x+y*b.y+z*b.z; }
};
template<class N> __device__ __forceinline__ Vec<N> axis(int k,Vec<N> n) {
    using R=typename ScalarOf<N>::type;
    constexpr R a=R(.70710678118654752440),b=R(.40824829046386301637);
    switch(k) {
        case 0:return {N(0),N(1),N(0)};
        case 1:return {N(0),N(0),N(1)};
        case 2:return {N(1),N(0),N(0)};
        case 3:return {a*n.y,a*n.x,N(0)};
        case 4:return {N(0),a*n.z,a*n.y};
        case 5:return {-b*n.x,-b*n.y,R(2)*b*n.z};
        case 6:return {a*n.z,N(0),a*n.x};
        default:return {a*n.x,-a*n.y,N(0)};
    }
}
template<class N> struct Project {
    Vec<N> w;
    N a,s;
    // a=v.n, w=Qn, s=n.Qn. P Q P - P tr(PQ)/2 =
    // Q - n w^T - w n^T + s (nn^T + I)/2 on the unit sphere.
    __device__ __forceinline__ N apply(int k,Vec<N> n,Vec<N> u,N x) {
        using R=typename ScalarOf<N>::type;
        N q=k<3 ? N(0) : x;
        w={sum<8>(u.x*q),sum<8>(u.y*q),sum<8>(u.z*q)};
        N un=u.dot(n);
        a=sum<8>(k<3 ? un*x : N(0));
        s=w.dot(n);
        return k<3 ? x-a*un : x-R(2)*u.dot(w)+R(.5)*s*un;
    }
};

// The projector is self-adjoint at fixed n. Return the two gate seeds
// only on the owning lanes 0,4; the other lanes own scalar chemistry.
template<bool Back,class N,class R>
__device__ __forceinline__ N transport(int k,const Ray<N>& ray,const N* vq,const N* adj,
        N gate,N& field,N& power,R* dn) {
    Vec<N> n{ray.x,ray.y,ray.z},u=axis(k,n);
    Project<N> x;
    N v=vq[k],p=x.apply(k,n,u,v);
    N a=lane_value<8>(gate,0),b=lane_value<8>(gate,4);
    N g=k<3 ? a : b,delta=g*p;
    if constexpr(!Back) {
        field+=delta;
        power+=delta*delta;
        return N(0);
    } else {
        N bar=adj[72+k]+R(2)*adj[k<3 ? 80 : 81]*delta;
        N ga=sum<8>(k<3 ? bar*p : N(0));
        N gb=sum<8>(k<3 ? N(0) : bar*p);
        Project<N> d;
        N z=g*bar;
        field+=d.apply(k,n,u,z);
        if constexpr(std::is_same_v<N,R>) {
            if(k<3) {
                R f=-x.a*z-d.a*v;
                dn[0]+=f*u.x; dn[1]+=f*u.y; dn[2]+=f*u.z;
            } else {
                auto p0=axis(k,x.w),p1=axis(k,d.w);
                R f=x.s*z+d.s*v;
                dn[0]+=f*u.x-R(2)*(z*p0.x+v*p1.x);
                dn[1]+=f*u.y-R(2)*(z*p0.y+v*p1.y);
                dn[2]+=f*u.z-R(2)*(z*p0.z+v*p1.z);
            }
        }
        return k==0 ? ga : k==4 ? gb : N(0);
    }
}

// H is the v2 control. Normalize each endpoint degree independently;
// +1 makes the derivative finite even for an exactly axial/empty site.
// For the receiver visit, differentiate the actual directed Y. For the
// reciprocal visit, gather only the other term of the local state VJP.
template<int L,class N> __device__ __forceinline__ N* angular(N* vq,N* mom,int i) {
    if constexpr(L<3)return vq+8*i+(L==1 ? 0 : 3);
    else return mom+183*i+(L==3 ? 60 : 174);
}
template<int L,bool Back,class N,class R>
__device__ __forceinline__ N overlap(const Tape<N>& t,int i,int j,int k,const N* Y,N seed,
                                   N& dfield,N& extra,R* dY) {
    constexpr int stride=L==3 ? 6 : 1;
    const N* a=angular<L>(t.vq,t.mom,i);
    const N* b=angular<L>(t.vq,t.mom,j);
    N aa(1),bb(1),ab(0),ay(0),by(0);
    #pragma unroll
    for(int m=0;m<2*L+1;++m) {
        N x=a[stride*m],z=b[stride*m],y=Y[L*L+m];
        aa+=x*x; bb+=z*z; ab+=x*z; ay+=x*y; by+=z*y;
    }
    N scale=R(L%2 ? -1 : 1)*num_rsqrt(aa)*num_rsqrt(bb);
    N tau=scale*(ab-ay*by);
    if constexpr(Back) {
        N g=lane_value<8>(seed,L-1)+lane_value<8>(seed,L+3);
        N gs=g*scale,gn=g*tau/aa;
        #pragma unroll
        for(int m=0;m<2*L+1;++m) {
            N x=a[stride*m],z=b[stride*m],y=Y[L*L+m];
            if(k==(m&7)) {
                N dx=gs*(z-by*y)-gn*x;
                if(m==8)extra+=dx;
                else dfield+=dx;
            }
            if constexpr(std::is_same_v<N,R>)dY[L*L+m]-=gs*(by*x+ay*z);
        }
    }
    return k%4==L-1 ? tau : N(0);
}

template<int L,class N>
__device__ __forceinline__ void commit_overlap(const Tape<N>& t,int i,int lane,N x,N extra) {
    N* dst=angular<L>(t.dvq,t.dmom,i);
    x=streams<8>(x);
    if(lane<8 && lane<2*L+1)dst[lane*(L==3 ? 6 : 1)]+=x;
    if constexpr(L==4) {
        extra=streams<8>(extra);
        if(!lane)dst[8]+=extra;
    }
}

// One warp owns the receiver in forward, the sender in ordinary reverse.
// Four 8-lane streams contract the chemical channels directly into nine
// harmonic moments. No expanded edge message or projector tape is needed.
template<bool Back,bool Transport,bool Align,class N,class R>
__global__ void exchange_kernel(Plan plan,Batch<N,R> b,Tape<N> t,bool other_side) {
    constexpr bool primal=std::is_same_v<N,R>;
    constexpr int L=Align ? 4 : 2,H=(L+1)*(L+1);
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(i>=b.n)return;
    const int lane=threadIdx.x%32,k=lane%8;
    N M[9]={},field(0),power(0),barT[5]={};
    for(int h=b.ptr[i]+lane/8;h<b.ptr[i+1];h+=4) {
        int rev=b.rev[h],j=b.dst[h];
        if constexpr(Back && !Align)if((rev>h)!=other_side)continue;
        // A reciprocal graph can have slightly different image roundoff.
        // Never consume an unissued packet on the opposite side of 4.2 A.
        Ray<N> own,other;
        if(!own.load(b.d+3*h) || !other.load(b.d+3*rev))continue;
        // H needs both endpoint field cotangents, so gather both orientations
        // locally. Other arms need only the sender-side field derivative.
        #pragma unroll 1
        for(int pass=0;pass<(Back && Align ? 2 : 1);++pass) {
            bool invert=Back && (!Align || pass);
            int e=invert ? rev : h,r=invert ? h : rev;
            int center=invert ? j : i,sender=invert ? i : j;
            Ray<N> ray=invert ? other : own;
            N Y[H];
            harmonic<L>(ray.x,ray.y,ray.z,Y);
            Spline<N,R> spline(plan,b,center,sender,ray.r);
            N slope,chi=cutoff(ray.r,R(4.2),slope);
            N A=num_tanh(spline.eval(16+k)),B=num_tanh(spline.eval(24+k));
            N u=t.packet[8*e+k],v=t.packet[8*r+k];
            N raw=(A*u+B)*v,m=chi*raw;
            const N* adj=Back ? t.dmsg+82*center : nullptr;
            N seed(0);
            if constexpr(Back) {
                #pragma unroll
                for(int a=0;a<9;++a)seed+=Y[a]*adj[8*a+k];
            }
            R dn[3]={},dY[H]={};
            N gate_bar(0);
            if constexpr(Align) {
                N lambda=m*seed;
                N tau=overlap<1,Back>(t,i,j,k,Y,lambda,barT[0],barT[4],dY);
                tau+=overlap<2,Back>(t,i,j,k,Y,lambda,barT[1],barT[4],dY);
                tau+=overlap<3,Back>(t,i,j,k,Y,lambda,barT[2],barT[4],dY);
                tau+=overlap<4,Back>(t,i,j,k,Y,lambda,barT[3],barT[4],dY);
                m*=R(1)+tau;
                seed*=R(1)+tau;
            }
            if constexpr(Transport) {
                gate_bar=transport<Back>(k,ray,t.vq+8*sender,adj,chi*(B+A*u*v),field,power,dn);
            }
            if constexpr(!Back) {
                #pragma unroll
                for(int a=0;a<9;++a)M[a]+=m*Y[a];
            } else {
                N dproduct=chi*(seed+gate_bar);
                N du=dproduct*A*v;
                N dv=chi*((A*u+B)*seed+A*u*gate_bar);
                if constexpr(Align)t.dpacket[8*h+k]+=pass ? dv : du;
                else {
                    t.dpacket[8*e+k]+=du;
                    t.dpacket[8*r+k]+=dv;
                }
                if constexpr(Align)if(pass)continue;
                N dr=spline.back(16+k,dproduct*u*v*(R(1)-A*A))
                    +spline.back(24+k,chi*(v*seed+gate_bar)*(R(1)-B*B));
                if constexpr(primal) {
                    dr+=slope*(raw*seed+(B+A*u*v)*gate_bar);
                    dr=sum<8>(dr);
                    #pragma unroll
                    for(int a=0;a<9;++a)dY[a]+=sum<8>(m*adj[8*a+k]);
                    #pragma unroll
                    for(int a=0;a<3;++a)dn[a]=sum<8>(dn[a]);
                    if(!k) {
                        R dh[3];
                        harmonic_back<L>(ray.x,ray.y,ray.z,dY,dh);
                        #pragma unroll
                        for(int a=0;a<3;++a)dn[a]+=dh[a];
                        ray.add(b.dd+3*e,dr,dn);
                    }
                }
            }
        }
    }
    if constexpr(!Back) {
        N* msg=t.msg+82*i;
        #pragma unroll
        for(int a=0;a<9;++a) {
            N x=streams<8>(M[a]);
            if(lane<8)msg[8*a+k]=x;
        }
        if constexpr(Transport) {
            field=streams<8>(field);
            power=streams<8>(power);
            if(lane<8) {
                msg[72+k]=field;
                N a=sum<8>(k<3 ? power : N(0)),b2=sum<8>(k<3 ? N(0) : power);
                if(k==0)msg[80]=a;
                if(k==4)msg[81]=b2;
            }
        } else if(lane<10)msg[72+lane]=N(0);
    } else if constexpr(Transport) {
        field=streams<8>(field);
        if(lane<8)t.dvq[8*i+k]+=field;
    } else if constexpr(Align) {
        commit_overlap<1>(t,i,lane,barT[0],barT[4]);
        commit_overlap<2>(t,i,lane,barT[1],barT[4]);
        commit_overlap<3>(t,i,lane,barT[2],barT[4]);
        commit_overlap<4>(t,i,lane,barT[3],barT[4]);
    }
}

template<bool Back,bool Ridge,bool Disp,class N,class R>
inline void query(const Plan& plan,const Layout& l,const Batch<N,R>& b,const Tape<N>& t,cudaStream_t st) {
    query_kernel<Back,Ridge,Disp><<<(b.n+3)/4,128,0,st>>>(plan,l,b,t);
}

template<bool Back,class N,class R>
inline void exchange(const Plan& plan,const Batch<N,R>& b,const Tape<N>& t,cudaStream_t st) {
    int blocks=(b.n+3)/4;
    if(plan.align()) {
        exchange_kernel<Back,false,true><<<blocks,128,0,st>>>(plan,b,t,false);
        return;
    }
    // A directed pair has exactly one writer per pass; stream order joins
    // both endpoint packet cotangents without edge atomics or extra scratch.
    for(int side=0;side<(Back ? 2 : 1);++side) {
        if(plan.transport())exchange_kernel<Back,true,false><<<blocks,128,0,st>>>(plan,b,t,side);
        else exchange_kernel<Back,false,false><<<blocks,128,0,st>>>(plan,b,t,side);
    }
}
} // namespace cavity

template<bool Back,class N,class R>
inline void bridge(const Plan& plan,const Layout& l,const Batch<N,R>& b,const Tape<N>& t,cudaStream_t st) {
    if(!b.n || !plan.bridge())return;
    if constexpr(Back)cavity::exchange<true>(plan,b,t,st);
    if(plan.ridge())cavity::query<Back,true,false>(plan,l,b,t,st);
    else if(plan.dispersion())cavity::query<Back,false,true>(plan,l,b,t,st);
    else cavity::query<Back,false,false>(plan,l,b,t,st);
    if constexpr(!Back)cavity::exchange<false>(plan,b,t,st);
}
} // namespace loup_f::f4
