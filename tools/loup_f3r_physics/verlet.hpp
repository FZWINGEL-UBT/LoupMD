// SPDX-License-Identifier: GPL-2.0-only
#pragma once
#include <cuda_runtime.h> // host/device declarations in the shared ExtXYZ loader
#include "../loup_f_gate1/common/extxyz_dataset.hpp"
#include <climits>
#include <sstream>
#include <stdexcept>

namespace physics {
using namespace loup_f_g1;
using Vec = std::vector<double>;

// v is stored in the trajectory's Angstrom/fs, not the driver's internal units.
struct Endpoint {
    Vec x,v,f,ref;
    double pe,ke,energy; // recorded potential, recorded kinetic, FP64 potential
};

inline void check(bool valid,int step,const char* why) {
    if (!valid) throw std::runtime_error("step "+std::to_string(step)+": "+why);
}

// Read only the driver's lossless --trajectory layout. In particular do not
// treat pred_force as a label or silently skip missing atom records.
class Trajectory {
    std::istream& in;
    std::string line;
    std::vector<const char*> fields;
public:
    Frame initial;
    explicit Trajectory(std::istream& input):in(input) {}
    bool read(int step,Endpoint& y) {
        if (!std::getline(in,line)) {
            check(in.eof() && !in.bad(),step,"trajectory read error");
            return false;
        }
        int n;
        check(parse_strict_int(line,n) && n>1 && n<=INT_MAX/3 && std::to_string(n)==line,step,"invalid atom count");
        if (!step) { initial.n=n; initial.Z.resize(n); }
        check(initial.n==n,step,"atom count changed");
        check(bool(std::getline(in,line)),step,"missing header");
        auto field=[&](const char* name) {
            std::string value;
            check(find_kv(line,name,value),step,name);
            return value;
        };
        check(field("Properties")=="species:S:1:pos:R:3:velocity_A_fs:R:3:pred_force:R:3",step,"wrong trajectory fields or units");
        check(field("step")==std::to_string(step) && field("time_fs")==std::to_string(step),step,"need every 1 fs starting at step 0");
        check(field("pbc")=="T T T",step,"expected periodic cell");
        check(parse_strict_double(field("pred_PE_eV"),y.pe) && parse_strict_double(field("KE_eV"),y.ke),step,"invalid PE/KE");
        std::istringstream cell(field("Lattice"));
        for (double& a:initial.cell) {
            double x;
            check(bool(cell>>x) && std::isfinite(x) && (!step || a==x),step,"invalid or changed lattice");
            a=x;
        }
        check((cell>>std::ws).eof(),step,"extra lattice values");
        if (!step) {
            initial.vol=det3x3(initial.cell);
            check(std::isfinite(initial.vol) && initial.vol>1e-9,step,"invalid cell volume");
        }
        y.x.resize(3*n); y.v.resize(3*n); y.f.resize(3*n); y.ref.resize(3*n);
        for (int i=0;i<n;++i) {
            check(bool(std::getline(in,line)),step,"missing atom");
            split_atom_row(line.data(),fields);
            check(fields.size()==10,step,"expected 10 atom fields");
            const int z=symbol_to_z(fields[0]);
            check(z>0 && (!step || z==initial.Z[i]),step,"unknown or changed species");
            initial.Z[i]=z;
            for (int k=0;k<3;++k) {
                check(parse_finite_field(fields[1+k],y.x[3*i+k]) && parse_finite_field(fields[4+k],y.v[3*i+k]) &&
                      parse_finite_field(fields[7+k],y.f[3*i+k]),step,"invalid atom data");
            }
        }
        if (!step) initial.pos=y.x;
        return true;
    }
};

struct Balance {
    // All terms cumulative from t=0, in signed meV/atom.
    double raw=0,quadrature=0,boundary=0,kick=0,readout=0,closure=0;
    void print() const {
        std::printf("{\"raw\":%.17g,\"quadrature\":%.17g,\"boundary\":%.17g,\"kick\":%.17g,\"readout\":%.17g,\"closure\":%.17g}",
                    raw,quadrature,boundary,kick,readout,closure);
    }
};

struct Audit {
    const Vec mass;
    const double h,scale;
    double pe0=0,total0=0,ref0=0,work=0,extra_work=0,boundary=0,extra_boundary=0;
    double max_x=0,max_v=0,max_ke=0,max_identity=0,max_closure=0,max_kick=0,max_readout=0;
    double force2=0,signed_force=0,max_pe=0;
    double sum=0,moment=0;
    int steps=-1,peak_step=0;
    Balance peak,last;
    Audit(Vec m,double fs):mass(std::move(m)),h(fs),scale(1000./mass.size()) {}

    void add(const Endpoint& y,const Endpoint& prev) {
        const int step=++steps;
        double ke=0,trap=0,extra=0,b=0,db=0;
        for (size_t k=0;k<y.x.size();++k) {
            const double m=mass[k/3],v=y.v[k]/h;
            ke+=.5*m*v*v;
            const double error=y.f[k]-y.ref[k];
            force2+=error*error;
            signed_force+=error*((y.ref[k]>0)-(y.ref[k]<0));
            if (!step) continue;
            const double dx=y.x[k]-prev.x[k],f0=prev.f[k],f1=y.f[k],r0=prev.ref[k],r1=y.ref[k];
            const double half=prev.v[k]+.5*h*h*f0/m;
            max_x=std::max(max_x,std::abs(dx-half));
            max_v=std::max(max_v,std::abs(y.v[k]-(half+.5*h*h*f1/m)));
            // Split both the work and the squared-force boundary term. The
            // counterfactual reference forces act at *recorded* positions.
            trap+=.5*(r0+r1)*dx;
            extra+=.5*((f0-r0)+(f1-r1))*dx;
            b+=h*h/8*(r1-r0)*(r1+r0)/m;
            db+=h*h/8*((f1-r1)*(f1+r1)-(f0-r0)*(f0+r0))/m;
        }
        check(max_x<=1e-11 && max_v<=1e-12,step,"not a 1 fs velocity-Verlet drift and kick");
        max_ke=std::max(max_ke,std::abs(ke-y.ke)*scale);
        check(max_ke<1e-8,step,"kinetic energy inconsistent with velocities and masses");
        if (!step) {
            pe0=y.pe; total0=y.pe+y.ke; ref0=y.energy;
        } else {
            // Exact VV endpoint identity: dK = trap(native) + h^2 d(F²/m)/8.
            const double gap=(y.ke-prev.ke-trap-extra-b-db)*scale;
            check(std::isfinite(gap) && std::abs(gap)<1e-8,step,"kinetic work identity failed");
            max_identity=std::max(max_identity,std::abs(gap));
        }
        work+=trap; extra_work+=extra; boundary+=b; extra_boundary+=db;
        const double de=y.energy-ref0;
        max_pe=std::max(max_pe,std::abs(y.pe-y.energy)*scale);
        last.raw=(y.pe+y.ke-total0)*1000/mass.size(); // match driver's reduction order
        last.quadrature=(de+work)*scale;
        last.boundary=boundary*scale;
        last.kick=(extra_work+extra_boundary)*scale;
        last.readout=((y.pe-pe0)-de)*scale;
        last.closure=last.raw-last.quadrature-last.boundary-last.kick-last.readout;
        check(std::isfinite(force2) && std::isfinite(last.closure) && std::abs(last.closure)<1e-7,step,"cumulative work closure failed");
        if (std::abs(last.raw)>std::abs(peak.raw)) { peak_step=step; peak=last; }
        max_closure=std::max(max_closure,std::abs(last.closure));
        max_kick=std::max(max_kick,std::abs(last.kick)); max_readout=std::max(max_readout,std::abs(last.readout));
        sum+=last.raw; moment+=step*last.raw;
    }
    double slope() const { // OLS with intercept over all steps including 0, meV/atom/ps
        return 12000*(moment-.5*steps*sum)/(steps*(steps+1.)*(steps+2.));
    }
    bool failed() const { return steps==10000 && std::abs(peak.raw)>.02; }
    void print(int edges,double displacement) const {
        check(steps>=1,steps,"need at least two endpoints");
        const double count=3.*mass.size()*(steps+1.);
        std::printf("{\"N\":%zu,\"steps\":%d,\"dt_fs\":1,\"fixed_edges\":%d,\"max_displacement_A\":%.17g,"
                    "\"max_PE_error_meV_at\":%.17g,\"force_rmse_eV_A\":%.17g,\"force_signed_eV_A\":%.17g,"
                    "\"peak_step\":%d,\"max_abs_meV_at\":%.17g,\"fitted_meV_at_ps\":%.17g,\"gate10ps\":\"%s\","
                    "\"max_drift_error_A\":%.17g,\"max_kick_error_A_fs\":%.17g,\"max_KE_error_meV_at\":%.17g,"
                    "\"max_identity_meV_at\":%.17g,\"max_closure_meV_at\":%.17g,\"max_kick_meV_at\":%.17g,"
                    "\"max_readout_meV_at\":%.17g,\"at_peak_meV_at\":",mass.size(),steps,edges,displacement,
                    max_pe,std::sqrt(force2/count),signed_force/count,
                    peak_step,std::abs(peak.raw),slope(),steps!=10000?"NOT_10PS":failed()?"FAIL":"PASS",
                    max_x,max_v,max_ke,max_identity,max_closure,max_kick,max_readout);
        peak.print(); std::printf(",\"final_meV_at\":"); last.print(); std::puts("}");
    }
};
} // namespace physics
