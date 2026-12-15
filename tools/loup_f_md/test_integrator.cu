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
Errors trajectory(bool two_mn,int steps) {
    constexpr double m=2, duration=4;
    const double h=duration/steps, omega=1/std::sqrt(m);
    Device<double> x,v,x0,mass,outer,middle,force,energy,W,r2;
    Device<unsigned> disp;
    Device<int> rebuild;
    Device<Sample> stats;
    std::vector<double> im={1/m};
    x.upload({1,0,0}); x0.upload({1,0,0}); v.upload({0,0,0}); mass.upload({m});
    upload_kicks({m},im,two_mn,outer,middle);
    force.upload({-1,0,0}); energy.reserve(1); W.reserve(6); r2.reserve(1);
    disp.upload({0,0,0}); rebuild.upload({0}); stats.reserve(1);
    NveState state{1,1,nullptr,0.25,force.p,energy.p,W.p,x0.p,x.p,v.p,disp.p,rebuild.p};
    int calls=0;
    auto refresh=[&](bool midpoint) {
        oscillator<<<1,1>>>(x.p,force.p,energy.p,r2.p);
        if (midpoint) sample_midpoint<<<1,128>>>(1,r2.p,stats.p);
        ++calls;
    };
    double peak=0;
    for (int i=0;i<steps;++i) {
        state.step(h,outer.p,middle.p,refresh);
        sample<<<1,128>>>(1,mass.p,x.p,x0.p,v.p,r2.p,energy.p,stats.p,two_mn);
        Sample y;
        stats.get(&y,1);
        require(std::isfinite(y.ke+y.pe),"nonfinite oscillator energy");
        peak=std::max(peak,std::abs(y.ke+y.pe-0.5));
    }
    require(calls==steps*(two_mn?2:1),"wrong number of new forces");
    double q,u;
    x.get(&q,1); v.get(&u,1);
    double err=std::hypot(q-std::cos(omega*duration),u/omega+std::sin(omega*duration));
    for (int i=0;i<steps;++i) state.step(-h,outer.p,middle.p,refresh);
    x.get(&q,1); v.get(&u,1);
    double reverse=std::hypot(q-1,u/omega);
    std::printf("%s steps=%d state_error=%.6g peak=%.6g reverse=%.6g\n",two_mn?"2mn":"verlet",steps,err,peak,reverse);
    require(reverse<1e-12,"oscillator failed forward/backward reversal");
    return {err,peak};
}
} // namespace md

int main() try {
    using namespace md;
    const Errors vv=trajectory(false,24), a=trajectory(true,24), b=trajectory(true,48);
    require(a.state/b.state>3.9 && a.state/b.state<4.1,"expected second-order convergence");
    // Two half-sized standard Verlet steps would give about 1/4 of this
    // oscillator's Verlet energy excursion; 2MN must do materially better.
    require(a.peak<0.1*vv.peak,"unexpected oscillator energy error");
    std::puts("PASS: native oscillator order, energy and time reversal");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"test_integrator: %s\n",e.what());
    return 1;
}
