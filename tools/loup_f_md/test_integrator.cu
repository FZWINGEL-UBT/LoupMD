// SPDX-License-Identifier: GPL-2.0-only
// Isolated GPU check of the actual fused NVE steps. Only the potential
// differs from trained MD: U(x)=x^2/2 has an exact trajectory and energy.
#include <climits>
#include <cub/block/block_reduce.cuh>
#include <cuda/functional>
#include "dynamics.cuh"

namespace md {
__global__ void oscillator(const double* x,double* force,double* pe,double* r2) {
    force[0]=-x[0];
    *pe=0.5*x[0]*x[0];
    *r2=x[0]*x[0];
}

struct Errors { double state,peak; };
Errors trajectory(const Split& split,int steps,int fresh,bool sy4=false) {
    constexpr double m=2, duration=4;
    const double h=duration/steps, omega=1/std::sqrt(m);
    Device<double> x,v,x0,mass,force,energy,W,r2;
    Device<unsigned> disp;
    Device<int> rebuild;
    Device<Sample> stats;
    std::vector<double> im={1/m};
    x.upload({1,0,0}); x0.upload({1,0,0}); v.upload({0,0,0}); mass.upload({m});
    Kicks kicks(split,{m},im);
    force.upload({-1,0,0}); energy.reserve(1); W.reserve(6); r2.reserve(1);
    disp.upload({0,0,0}); rebuild.upload({0}); stats.reserve(1);
    NveState state{1,1,nullptr,0.25,force.p,energy.p,W.p,x0.p,x.p,v.p,disp.p,rebuild.p};
    int calls=0;
    auto refresh=[&](int stage) {
        oscillator<<<1,1>>>(x.p,force.p,energy.p,r2.p);
        if (stage) sample_stage<<<1,128>>>(1,r2.p,stats.p,stage);
        ++calls;
    };
    Sy4 history;
    double peak=0;
    for (int i=0;i<steps;++i) {
        if (sy4) history.step(i+1,h,state,mass.p,kicks,refresh);
        else state.step(h,kicks,refresh);
        sample<<<1,128>>>(1,mass.p,x.p,x0.p,v.p,r2.p,energy.p,stats.p,fresh>1 && (!sy4 || i<3));
        Sample y;
        stats.get(&y,1);
        require(std::isfinite(y.ke+y.pe),"nonfinite oscillator energy");
        peak=std::max(peak,std::abs(y.ke+y.pe-0.5));
    }
    require(calls==(sy4 ? steps+4*std::min(3,steps) : steps*fresh),"wrong number of new forces");
    double q,u;
    x.get(&q,1); v.get(&u,1);
    double err=std::hypot(q-std::cos(omega*duration),u/omega+std::sin(omega*duration));
    if (sy4) {
        // A multistep restart from (x,v) alone is not the inverse map.
        std::printf("sy4 steps=%d state_error=%.6g peak=%.6g new_forces=%d\n",steps,err,peak,calls);
        return {err,peak};
    }
    for (int i=0;i<steps;++i) state.step(-h,kicks,refresh);
    x.get(&q,1); v.get(&u,1);
    double reverse=std::hypot(q-1,u/omega);
    std::printf("%s steps=%d state_error=%.6g peak=%.6g reverse=%.6g\n",split.name,steps,err,peak,reverse);
    require(reverse<1e-12,"oscillator failed forward/backward reversal");
    return {err,peak};
}
} // namespace md

int main() try {
    using namespace md;
    const Errors vv=trajectory(verlet,24,1), a=trajectory(two_mn,24,2), b=trajectory(two_mn,48,2);
    const Errors c=trajectory(four_mn,24,5), d=trajectory(four_mn,48,5);
    require(c.state/d.state>15.5 && c.state/d.state<16.5,"expected fourth-order state convergence");
    require(c.peak/d.peak>15.5 && c.peak/d.peak<16.5 && c.peak<a.peak,"unexpected 4MN energy error");
    require(a.state/b.state>3.9 && a.state/b.state<4.1,"expected second-order convergence");
    // Two half-sized standard Verlet steps would give about 1/4 of this
    // oscillator's Verlet energy excursion; 2MN must do materially better.
    require(a.peak<0.1*vv.peak,"unexpected oscillator energy error");
    const Errors e=trajectory(four_mn,48,5,true), f=trajectory(four_mn,96,5,true);
    require(e.state/f.state>14 && e.state/f.state<18,"unexpected SY4 trajectory order");
    require(e.peak/f.peak>14 && e.peak/f.peak<18 && e.peak<b.peak,"unexpected SY4 physical energy error");
    std::puts("PASS: native oscillator order, energy and time reversal");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"test_integrator: %s\n",e.what());
    return 1;
}
