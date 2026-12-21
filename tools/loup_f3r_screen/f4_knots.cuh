// SPDX-License-Identifier: GPL-2.0-only
#pragma once
// The coordinate below is t=19r/6. Test the unwindowed radial table itself:
// an outer envelope can hide mistakes at the last knot. Compare each global
// control, not a local stencil that shifts by one control across every join.
namespace f4qa::knots {
constexpr int spans=19,controls=24,nodes=6,count=spans+1+spans*nodes;
template<class R> struct Sample {
    int first;
    R t, value[6],slope[6],dual[6],tangent[6],dual_slope[6],curvature[6];
};
// Use the very same Spline constructor as the primal and mixed CUDA paths.
// It only forms an offset into the supplied storage; no weight is modified.
template<class R> __global__ void evaluate(loup_f::f4::Plan plan,R* storage,Sample<R>* out) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if (i>=count) return;
    constexpr int grid[]={1,3,6,10,13,15};
    const int j=i-spans-1;
    const double t=j<0?double(i):j/nodes+grid[j%nodes]/16.;
    R r=R(t*6./19.);
    int sp=0;
    loup_f::f4::Batch<R,R> a{};
    loup_f::f4::Batch<Dual<R>,R> b{};
    a.sp=b.sp=&sp;a.coeff=b.coeff=b.dcoeff=storage;
    loup_f::f4::Spline<R,R> p(plan,a,0,0,r);
    loup_f::f4::Spline<Dual<R>,R> q(plan,b,0,0,Dual<R>(r,1));
    Sample<R>& s=out[i];
    s.first=(p.coeff==q.coeff && p.stride==q.stride && p.stride==plan.channels())?
        int((p.coeff-storage)/p.stride):-1;
    s.t=r*R(19./6.);
    for (int k=0;k<6;++k) {
        s.value[k]=p.w[k];s.slope[k]=p.dw[k];s.dual[k]=q.w[k].v;
        s.tangent[k]=q.w[k].d;s.dual_slope[k]=q.dw[k].v;s.curvature[k]=q.dw[k].d;
    }
}
// Quintic cardinal B-spline, truncated-power representation (de Boor,
// A Practical Guide to Splines). Differentiate in t; support [k-5,k+1].
inline long double exact(long double t,int k,int order) {
    constexpr int binomial[]={1,-6,15,-20,15,-6,1},factorial[]={1,1,2,6,24,120};
    long double x=t+5-k,sum=0;
    if (x<=0 || x>=6) return 0;
    for (int j=0;j<x;++j) {
        long double term=binomial[j];
        for (int m=0;m<5-order;++m) term*=x-j;
        sum+=term;
    }
    return sum/factorial[5-order];
}
using Limits=std::array<std::array<long double,controls>,5>;
// One-sided polynomial reconstruction at each end of a span. Six distinct
// interior evaluations determine a quintic (w) or lower (dw). For orders
// 2..4 differentiate the cubic d(dw)/dt returned by the mixed path. Four
// well-spaced nodes suffice for that cubic; never difference nearly equal
// values across a join or use the known polynomial of the native code.
template<class R> Limits limits(const Sample<R>* row,int knot) {
    Limits result{};
    constexpr long double h=6.L/19;
    for (int j=0;j<nodes;++j) {
        for (int order=0;order<=4;++order) {
            if (order>=2 && (j==2 || j==3)) continue;
            long double a=1,b=0,c=0;
            for (int m=0;m<nodes;++m) if (m!=j && !(order>=2 && (m==2 || m==3))) {
                long double u=knot-(long double)row[m].t,v=(long double)row[j].t-row[m].t;
                c=(c*u+2*b)/v;b=(b*u+a)/v;a=a*u/v;
            }
            for (int k=0;k<6;++k) {
                const auto& s=row[j];
                long double q=order==0?s.value[k]:order==1?h*s.slope[k]:h*h*s.curvature[k];
                result[order][s.first+k]+=q*(order<=2?a:order==3?b:c);
            }
        }
    }
    return result;
}
template<class R> void verify(loup_f::f4::Plan plan,R* storage) {
    Sample<R>* device=nullptr;
    LFG1_CUDA_CHECK(cudaMalloc(&device,sizeof(Sample<R>)*count));
    evaluate<<<(count+63)/64,64>>>(plan,storage,device);
    auto samples=download(device,count);
    LFG1_CUDA_CHECK(cudaFree(device));
    constexpr bool fp32=sizeof(R)==4;
    constexpr long double h=6.L/19;
    double point=0;
    for (int i=0;i<count;++i) {
        const auto& s=samples[i];
        int span=(i-spans-1)/nodes;
        require(s.first>=0 && s.first<spans && (i<=spans?(s.first==i || s.first==i-1):s.first==span),
                "incorrect radial control origin");
        for (int k=0;k<controls;++k) {
            int l=k-s.first;
            auto at=[&](const R* a){return l>=0 && l<6?a[l]:R(0);};
            // Exact physical knot, even when its rounded r lands just to
            // one side. Interior checks use the measured span coordinate.
            long double t=i<=spans?i:(long double)s.t;
            auto check=[&](long double x,int order){point=std::max(point,magnitude(double(x-exact(t,k,order))));};
            check(at(s.value),0);check(at(s.dual),0);
            check(h*at(s.slope),1);check(h*at(s.dual_slope),1);check(h*at(s.tangent),1);
            check(h*h*at(s.curvature),2);
        }
    }
    std::printf("spline_points bits=%zu count=%d value_slope_tangents=%.12g",8*sizeof(R),count,point);
    gate(point<(fp32?8e-6:1e-12));
    for (int knot=0;knot<=spans;++knot) {
        auto side=[&](int span){return limits(samples.data()+spans+1+span*nodes,knot);};
        Limits left{},right{};
        if (knot>0) left=side(knot-1);
        if (knot<spans) right=side(knot);
        double e[5]{};
        for (int order=0;order<=4;++order) for (int k=0;k<controls;++k) {
            long double expected=exact(knot,k,order);
            auto check=[&](long double x){e[order]=std::max(e[order],magnitude(double(x)));};
            if (knot>0) check(left[order][k]-expected);
            if (knot<spans) check(right[order][k]-expected);
            if (knot>0 && knot<spans) check(left[order][k]-right[order][k]);
        }
        std::printf("spline_join bits=%zu knot=%d D0=%.12g D1=%.12g D2=%.12g D3=%.12g D4=%.12g",
                    8*sizeof(R),knot,e[0],e[1],e[2],e[3],e[4]);
        gate(std::max(e[0],e[1])<(fp32?3e-6:1e-12) && std::max({e[2],e[3],e[4]})<(fp32?1e-4:1e-11));
    }
}
} // namespace f4qa::knots
