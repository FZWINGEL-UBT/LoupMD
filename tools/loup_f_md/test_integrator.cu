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

// MA4 is not self-adjoint. Invert each K-D pair by undoing its drift
// before evaluating the force for the inverse kick at the restored x.
__global__ void undo_oscillator_drift(double* x,const double* v,double dt) {
    x[0]-=dt*v[0];
}

struct Errors { double state,peak; };
constexpr double m=2;
Errors trajectory(const Split& split,int steps,int fresh,const Multistep* method=nullptr,double duration=4) {
    const double h=duration/steps, omega=1/std::sqrt(m);
    const int warm=method ? method->startup : 0;
    const bool single=method && method!=&hm4;
    const bool extra=&split==&hy4 || &split==&lob4;
    Device<double> x,v,x0,mass,force,energy,W,r2;
    Device<unsigned> disp;
    Device<int> rebuild;
    Device<Sample> stats;
    std::vector<double> im={1/m};
    x.upload({1,0,0}); x0.upload({1,0,0}); v.upload({0,0,0}); mass.upload({m});
    Kicks kicks(split,{m},im);
    force.upload({0,0,0}); energy.reserve(1); W.reserve(6); r2.reserve(1);
    disp.upload({0,0,0}); rebuild.upload({0}); stats.reserve(1);
    NveState state{1,1,nullptr,0.25,force.p,energy.p,W.p,x0.p,x.p,v.p,disp.p,rebuild.p};
    int calls=0;
    auto refresh=[&](int stage) {
        oscillator<<<1,1>>>(x.p,force.p,energy.p,r2.p);
        if (stage) sample_stage<<<1,128>>>(1,r2.p,stats.p,stage);
        ++calls;
    };
    refresh(0); // initial evaluation, shared with the first kick
    SyHistory history;
    double peak=0;
    for (int i=0;i<steps;++i) {
        const int before=calls;
        if (method) history.step(*method,i+1,h,state,mass.p,kicks,refresh);
        else state.step(h,kicks,refresh);
        const int expected=single && i>=warm ? 1 : fresh+int(extra && i==0);
        require(calls-before==expected,"incorrect fresh force count at step "+std::to_string(i+1));
        sample<<<1,128>>>(1,mass.p,x.p,x0.p,v.p,r2.p,energy.p,stats.p,expected>1);
        Sample y;
        stats.get(&y,1);
        require(std::isfinite(y.ke+y.pe),"nonfinite oscillator energy");
        peak=std::max(peak,std::abs(y.ke+y.pe-0.5));
    }
    const int forward=calls;
    require(forward==1+(single ? steps+4*std::min(warm,steps) : steps*fresh+int(extra)),
            "wrong total force count");
    double q,u;
    x.get(&q,1); v.get(&u,1);
    double err=std::hypot(q-std::cos(omega*duration),u/omega+std::sin(omega*duration));
    if (method) {
        // A multistep restart from (x,v) alone is not the inverse map.
        std::printf("%s steps=%d state_error=%.6g peak=%.6g new_forces=%d total_forces=%d",
                    method->name,steps,err,peak,forward-1,forward);
        if (method==&sy6) std::printf(" h_omega=%.8g",h*omega);
        std::puts("");
        return {err,peak};
    }
    if (&split==&hy4) {
        // Swap half-grid history sides before reversing the extended state.
        double last;
        kicks.previous_probe.get(&last,1);
        kicks.previous_probe.upload({2*q-last-h*h*q/(4*m),0,0});
    } else if (&split==&lob4) {
        double2 last;
        kicks.probes.get(&last,1);
        auto next=lob_probes(q,h*u,-h*h*q/m,last);
        kicks.probes.upload({{next.y,next.x},{0,0},{0,0}});
    }
    for (int i=0;i<steps;++i) {
        if (split.endpoint_kick) state.step(-h,kicks,refresh);
        else for (int j=split.stages-1;j>=0;--j) {
            const double dt=h*split.drift[j];
            undo_oscillator_drift<<<1,1>>>(x.p,v.p,dt);
            refresh(0);
            loup::nve_second_half_kernel<<<1,128>>>(1,-dt,force.p,kicks.coeff[j].p,v.p,nullptr,nullptr,nullptr);
        }
    }
    require(calls-forward==steps*fresh,"wrong inverse force count");
    x.get(&q,1); v.get(&u,1);
    double reverse=std::hypot(q-1,u/omega);
    std::printf("%s steps=%d state_error=%.6g peak=%.6g reverse=%.6g new_forces=%d total_forces=%d inverse_forces=%d\n",
                split.name,steps,err,peak,reverse,forward-1,forward,calls-forward);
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
    for (const Split* split:{&ma4,&vefrl,&hfg4}) {
        const int fresh=split==&hfg4 ? 3 : 4;
        const Errors coarse=trajectory(*split,24,fresh), fine=trajectory(*split,48,fresh);
        const double state_ratio=coarse.state/fine.state, peak_ratio=coarse.peak/fine.peak;
        std::printf("%s state_order=%.5g peak_order=%.5g\n",split->name,std::log2(state_ratio),std::log2(peak_ratio));
        require(state_ratio>15.5 && state_ratio<16.5,"expected fourth-order trajectory");
        require(peak_ratio>15.5 && peak_ratio<16.5 && coarse.peak<a.peak,"unexpected fourth-order physical energy error");
    }
    const Errors l1=trajectory(lob4,48,3,nullptr,12), l2=trajectory(lob4,96,3,nullptr,12);
    require(l1.state/l2.state>12 && l1.state/l2.state<20,"unexpected LOB4 state order");
    require(l2.peak<l1.peak/10 && l2.peak<1e-6,"unexpected LOB4 physical energy convergence");
    const Errors h1=trajectory(hy4,48,2,nullptr,12), h2=trajectory(hy4,96,2,nullptr,12);
    require(h1.state/h2.state>14 && h1.state/h2.state<18,"unexpected HY4 state order");
    // Starting at rest the physical oscillator has sixth-order energy
    // amplitude error, not fourth: v_max^2 / omega^2 = (1-s/12)^3 /
    // (1-s/4+s*s/48) for unit position amplitude and s=(h*omega)^2.
    // The HFG4 startup adds a probe mismatch s^2/288, hence a leading
    // alternating velocity error of order h^5. Compare against the exact
    // discrete modes as well as their combined peak order.
    auto peak_at_rest=[](int steps) {
        const double s=144./(steps*steps*m), c=1-s/2+s*s/24, t=1-s/8;
        const double theta=std::acos(c), b=-s*s*s/(864*std::sin(theta));
        const double noise=s*s/288-t*b*std::sin(theta)/(1+c);
        double peak=0;
        for (int i=1;i<=steps;++i) {
            double co=std::cos(theta*i),si=std::sin(theta*i);
            double q=co+b*si;
            double hv=std::sin(theta)*(b*co-si)*(1+s*t/(3*(1+c)))+s/3*(i%2?-noise:noise);
            peak=std::max(peak,0.5*std::abs(q*q+hv*hv/s-1));
        }
        return peak;
    };
    require(std::abs(h1.peak-peak_at_rest(48))<1e-13 && std::abs(h2.peak-peak_at_rest(96))<1e-13,
            "HY4 disagrees with oscillator modes");
    require(h1.peak/h2.peak>30 && h1.peak/h2.peak<34,"unexpected HY4 startup energy order");
    const Errors m1=trajectory(hy4,96,2,&hm4,12), m2=trajectory(hy4,192,2,&hm4,12);
    require(m1.state/m2.state>12 && m1.state/m2.state<20,"unexpected HM4 trajectory order");
    require(m2.peak<m1.peak/10 && m2.peak<1e-6,"unexpected HM4 physical energy convergence");
    const Errors e=trajectory(four_mn,48,5,&sy4), f=trajectory(four_mn,96,5,&sy4);
    require(e.state/f.state>14 && e.state/f.state<18,"unexpected SY4 trajectory order");
    require(e.peak/f.peak>14 && e.peak/f.peak<18 && e.peak<b.peak,"unexpected SY4 physical energy error");
    // More than one period so phase error is visible above the fixed
    // five-step 4MN start. Avoid roundoff at very small h. This checks
    // the observed orders on this grid, not the asymptotic startup order.
    const Errors g=trajectory(four_mn,96,5,&sy6,12), j=trajectory(four_mn,192,5,&sy6,12);
    const double state_order=std::log2(g.state/j.state), energy_order=std::log2(g.peak/j.peak);
    std::printf("sy6 state_order=%.5g peak_order=%.5g\n",state_order,energy_order);
    require(std::abs(state_order-6)<0.2,"unexpected SY6 trajectory order");
    require(std::abs(energy_order-6)<0.2,"unexpected SY6 physical energy order");

    // The parasitic pair collides at z=-1 for h*omega=sqrt(12/17).
    // Probe the actual recurrence either side, with the same warm start.
    const double span=128*std::sqrt(m);
    const Errors inside=trajectory(four_mn,128,5,&sy6,span*0.83);
    const Errors outside=trajectory(four_mn,128,5,&sy6,span*0.85);
    require(inside.peak<0.05 && outside.peak>1,"unexpected SY6 oscillator stability boundary");
    std::puts("PASS: native oscillator order, energy and splitting inverses");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"test_integrator: %s\n",e.what());
    return 1;
}
