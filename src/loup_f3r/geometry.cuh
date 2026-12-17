#pragma once
#include "plan.hpp"
#include "../../tools/loup_f_gate1/common/loup_f_dual.cuh"

namespace f3r::detail {
using loup_f_g1::Dual;
using loup_f_g1::num_val;
using loup_f_g1::num_rsqrt;
using loup_f_g1::num_sigmoid;
using loup_f_g1::atomic_add_num;
using loup_f_g1::atomic_add_pgrad;
template<class T> using Real=typename loup_f_g1::ScalarOf<T>::type;
template<class T> constexpr bool mixed_v=!std::is_same_v<T,Real<T>>;
template<class T> struct Params {
    const Real<T>* w;
    Real<T>* grad;
    __device__ Real<T> operator[](int j) const { return w[j]; }
    __device__ void add(int j,T v) const {
        if constexpr (mixed_v<T>) atomic_add_pgrad(grad+j,v);
    }
};
__device__ inline int frame(Graph g,int i) { return g.frame ? g.frame[i] : 0; }
__device__ inline int method(Graph g,int i) { return g.heads ? g.heads[frame(g,i)] : g.head; }
__device__ inline double displacement(Graph g,int i,int e,double* d) {
    int j=g.col[e]; double r2=0;
    for (int a=0;a<3;++a) {
        d[a]=(g.xyz[3*j+a]-g.xyz[3*i+a])+(g.image ? g.image[3*e+a] : 0.);
        r2+=d[a]*d[a];
    }
    return sqrt(r2);
}
// Dual tangent d = -dL/dF_j + dL/dF_i + (dL/dW) d_ij. The upper
// triangular deformation acts on both positions AND periodic lattice images.
__device__ inline void direction(Graph g,int i,int e,Seeds seed,const double* d,double* h) {
    int j=g.col[e];
    for (int k=0;k<3;++k) h[k]=seed.force ? seed.force[3*i+k]-seed.force[3*j+k] : 0.;
    if (seed.strain) {
        const double* z=seed.strain+6*frame(g,i);
        for (int k=0;k<3;++k) h[k]+=z[k]*d[k];
        h[0]+=z[3]*d[1]+z[4]*d[2]; h[1]+=z[5]*d[2];
    }
}
// Ziegler, Biersack & Littmark (1985): use Gate 1's C2-shifted pair table.
using loup_f_g1::ZblPair;
// Cardinal cubic B-splines (de Boor, A Practical Guide to Splines) with
// 21 spans / 24 controls. Keep the C2 cutoff's triple zero explicit.
template<class T> struct Radial {
    T phi[4],env;
    int first;
};
template<class T> struct Geometry : Radial<T> { T y[81]; };
// Compute *phase* before rounding: 21*r/rc - first loses much more than
// one ulp in the outer shells if r is first narrowed to the feature type.
// The same exact four weights and slopes feed primal, strain and mixed VJP.
template<class T> __device__ void splines(T r,double rc,Radial<T>& u) {
    T t=r/rc,z=T(1)-t;
    u.env=z*z*z*(T(1)+t*(T(3)+T(6)*t));
    T x=T(21)*t;
    u.first=min(20,int(num_val(x)));
    T a=x-T(u.first),b=T(1)-a;
    u.phi[0]=b*b*b/T(6); u.phi[3]=a*a*a/T(6);
    u.phi[1]=(T(4)+a*a*(T(3)*a-T(6)))/T(6);
    u.phi[2]=(T(4)+b*b*(T(3)*b-T(6)))/T(6);
}
// Real Racah-normalized harmonics, no azimuth or frame gauge. With Jacobian
// seeds this same recurrence supplies the exact Cartesian pullback at poles.
template<bool Pull,class T> __device__ T harmonics(int L,T x,T y,T z,T* dst,const Real<T>* bar) {
    T sum=0,co=1,si=0;
    for (int m=0;m<=L;++m) {
        if (m) {
            Real<T> k=m==1 ? Real<T>(1) : sqrt(Real<T>(1)-Real<T>(.5)/m);
            T nc=(x*co-y*si)*k; si=(y*co+x*si)*k; co=nc;
        }
        T prev=0,v=1;
        for (int l=m;l<=L;++l) {
            int q=l*(l+1);
            if constexpr (!Pull) { dst[q+m]=co*v; if (m) dst[q-m]=si*v; }
            else { sum+=co*v*bar[q+m]; if (m) sum+=si*v*bar[q-m]; }
            if (l==L) break;
            T next=(T(2*l+1)*z*v-prev*sqrt(Real<T>(l*l-m*m)))*rsqrt(Real<T>((l+1)*(l+1)-m*m));
            prev=v; v=next;
        }
    }
    return sum;
}
template<class T> __global__ void prepare(Graph g,Shape s,Seeds seeds,Geometry<T>* geo,Real<T>* grad) {
    int i=blockIdx.x;
    for (int e=g.row[i]+threadIdx.x;e<g.row[i+1];e+=blockDim.x) {
        auto& u=geo[e]; double d[3],r=displacement(g,i,e,d);
        // Mark singular frames without destroying the caller's CUDA context.
        if (!(r>0.) || !isfinite(r)) {
            u.first=-1;
            if constexpr (mixed_v<T>) atomicAdd(grad,Real<T>(NAN));
            continue;
        }
        if (r>=s.rc) { u.first=-1; continue; }
        T unit[3];
        double dr=0;
        if constexpr (mixed_v<T>) {
            double h[3]; direction(g,i,e,seeds,d,h);
            dr=(d[0]*h[0]+d[1]*h[1]+d[2]*h[2])/r;
            for (int k=0;k<3;++k) unit[k]=T(d[k]/r,(h[k]-d[k]*dr/r)/r);
        } else {
            for (int k=0;k<3;++k) unit[k]=T(d[k]/r);
        }
        if constexpr (mixed_v<T>) {
            Radial<Dual<double>> basis;
            splines(Dual<double>(r,dr),s.rc,basis);
            u.first=basis.first;
            u.env=T(basis.env.v,basis.env.d);
            for (int k=0;k<4;++k) u.phi[k]=T(basis.phi[k].v,basis.phi[k].d);
        } else {
            Radial<double> basis;
            splines(r,s.rc,basis);
            u.first=basis.first; u.env=T(basis.env);
            for (int k=0;k<4;++k) u.phi[k]=T(basis.phi[k]);
        }
        harmonics<false>(s.mode>=3?8:4,unit[0],unit[1],unit[2],u.y,nullptr);
    }
}
template<class R> __global__ void forces(Graph g,Shape s,const Geometry<R>* grad,const ZblPair* pairs,Output out) {
    int i=blockIdx.x,f=frame(g,i);
    for (int e=g.row[i]+threadIdx.x;e<g.row[i+1];e+=blockDim.x) {
        int j=g.col[e]; double d[3],r=displacement(g,i,e,d);
        if (!(r>0.) || !isfinite(r)) {
            atomicAdd(out.energy+f,double(NAN));
            for (int a=0;a<3;++a) atomicAdd(out.force+3*i+a,double(NAN));
            for (int a=0;a<6;++a) atomicAdd(out.strain+6*f+a,double(NAN));
            continue;
        }
        if (r>=s.rc) continue;
        const auto& u=grad[e];
        double slope,v;
        eval_shifted_zbl(pairs[g.species[i]*s.S+g.species[j]],r,v,slope);
        if (v!=0) atomicAdd(out.energy+f,v);
        using D=Dual<R>;
        Radial<Dual<double>> radial;
        splines(Dual<double>(r,1),s.rc,radial);
        slope+=u.env*radial.env.d;
        for (int k=0;k<4;++k) slope+=u.phi[k]*radial.phi[k].d;
        double h[3],dot=0;
        for (int k=0;k<3;++k) {
            D x(d[0]/r,k==0),y(d[1]/r,k==1),z(d[2]/r,k==2);
            h[k]=harmonics<true,D>(s.mode>=3?8:4,x,y,z,nullptr,u.y).d;
            dot+=h[k]*d[k]/r;
        }
        double* W=out.strain+6*f;
        for (int k=0;k<3;++k) {
            h[k]=(slope-dot/r)*d[k]/r+h[k]/r;
            if (i!=j) { atomicAdd(out.force+3*i+k,h[k]); atomicAdd(out.force+3*j+k,-h[k]); }
            atomicAdd(W+k,h[k]*d[k]);
        }
        atomicAdd(W+3,h[0]*d[1]); atomicAdd(W+4,h[0]*d[2]); atomicAdd(W+5,h[1]*d[2]);
    }
}
} // namespace f3r::detail
