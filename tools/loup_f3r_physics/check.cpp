// SPDX-License-Identifier: GPL-2.0-only
// CPU only. Compare against the closed form *discrete* normal mode, not a
// second implementation of kick-drift-kick or a continuum approximation.
#include "verlet.hpp"

namespace {
using namespace physics;
constexpr double h=.09822694788464063;
const double a=kMass[1],b=kMass[8],mu=a*b/(a+b);
constexpr double amplitude=.2, phase=.39, stiffness=13;

void close(double actual,double expected) {
    if (!(std::abs(actual-expected)<1e-9))
        throw std::runtime_error("expected "+std::to_string(expected)+", got "+std::to_string(actual));
}

void oscillator(double reference,double potential) {
    const double theta=std::acos(1-h*h*stiffness/(2*mu));
    Audit audit({a,b},h);
    Endpoint prev;
    double peak=0,moment=0;
    int peak_step=0;
    constexpr int steps=40;
    for (int step=0;step<=steps;++step) {
        double t=phase+step*theta,q=amplitude*std::cos(t),v=-amplitude*std::sin(theta)*std::sin(t)/h;
        double f=-stiffness*q,r=-reference*q;
        Endpoint y{{2+mu/a*q,0,0,1-mu/b*q,0,0},{h*mu/a*v,0,0,-h*mu/b*v,0,0},
                   {f,0,0,-f,0,0},{r,0,0,-r,0,0},.5*potential*q*q,.5*mu*v*v,.5*reference*q*q};
        audit.add(y,prev);
        const double q0=amplitude*std::cos(phase),delta=500*(q*q-q0*q0);
        // K = mu * sin(theta)^2 * (amplitude^2-q^2) / (2*h^2).
        double raw=.5*(potential-mu*std::pow(std::sin(theta)/h,2))*delta;
        close(audit.last.raw,raw);
        close(audit.last.quadrature,0);
        close(audit.last.boundary,h*h*reference*reference/(8*mu)*delta);
        close(audit.last.kick,(.5*(reference-stiffness)+h*h*(stiffness*stiffness-reference*reference)/(8*mu))*delta);
        close(audit.last.readout,.5*(potential-reference)*delta);
        close(audit.last.closure,0);
        if (std::abs(raw)>std::abs(peak)) { peak=raw; peak_step=step; }
        moment+=(step-steps/2)*raw;
        if (step==1) {
            for (int field=0;field<3;++field) {
                Endpoint bad=y;
                if (field==0) bad.x[0]+=.01;
                if (field==1) bad.v[0]+=.01;
                if (field==2) bad.ke+=.01;
                Audit invalid({a,b},h);
                invalid.add(prev,{});
                try { invalid.add(bad,prev); }
                catch (const std::runtime_error&) { continue; }
                throw std::runtime_error("accepted corrupted state");
            }
        }
        prev=std::move(y);
    }
    close(audit.peak.raw,peak); close(audit.peak_step,peak_step);
    close(audit.slope(),1000*moment/5740); // sum_{-20..20} i²
}

void malformed() {
    std::string first="2\nLattice=\"4 0 0 0 4 0 0 0 4\" pbc=\"T T T\" Properties=species:S:1:pos:R:3:velocity_A_fs:R:3:pred_force:R:3 step=0 time_fs=0 pred_PE_eV=1 KE_eV=0\nH 1 0 0 0 0 0 0 0 0\nO 2 0 0 0 0 0 0 0 0\n";
    std::string next=first;
    next[next.find("step=0")+5]='1'; next[next.find("time_fs=0")+8]='1';
    for (const char* key:{"step=1","time_fs=1","4 0","O 2","velocity_A_fs","pred_force"}) {
        std::string bad=next;
        size_t k=bad.find(key);
        if (std::string(key).find('=')!=std::string::npos) bad[bad.find('=',k)+1]='2';
        else bad[k]=bad[k]=='O'?'N':'3';
        std::istringstream input(first+bad);
        Trajectory reader(input);
        Endpoint y;
        reader.read(0,y);
        try { reader.read(1,y); }
        catch (const std::runtime_error&) { continue; }
        throw std::runtime_error(std::string("accepted changed ")+key);
    }
}
} // namespace

int main() {
    oscillator(stiffness,stiffness);
    oscillator(11,12);
    malformed();
    std::puts("closed-form unequal-mass mode and malformed trajectories: OK");
}
