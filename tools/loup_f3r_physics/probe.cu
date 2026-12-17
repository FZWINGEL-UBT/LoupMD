// SPDX-License-Identifier: GPL-2.0-only
// Independent fixed image replay of recorded endpoints, never an integrator.
#include "../loup_f3r_md/motion.cuh"
#include "verlet.hpp"
#include <fstream>

namespace physics {
using md::Device;
using md::require;

Vec masses(const Frame& f) {
    Vec m;
    m.reserve(f.n);
    for (int z:f.Z) m.push_back(kMass[z]);
    return m;
}

// A displacement < guard for every atom bounds the relative displacement
// by 2*guard. Retain the full CPU-enumerated superset, including periodic
// self images; Engine applies the true cutoff anew for every position.
struct Fixed {
    const Frame& start;
    const double guard;
    double max_displacement=0;
    int edges,near_cutoff=0;
    Device<int> species,row,col;
    Device<double> image,x,theta,energy,force,strain;
    f3r::Graph graph{};
    std::unique_ptr<f3r::Engine<double>> engine;

    Fixed(const f3r::Weights& w,const char* name,const Frame& f,double radius):start(f),guard(radius) {
        const auto& cfg=w.config;
        const int head=cfg.head(name);
        std::vector<int> s(f.n);
        for (int i=0;i<f.n;++i) s[i]=cfg.element(f.Z[i]);
        EdgeList csr;
        build_frame_csr(f,cfg.cutoff+2*guard+1e-8,csr);
        require(csr.col.size()<=INT_MAX/3,"too many periodic images");
        edges=int(csr.col.size());
        Vec shifts(3*edges);
        double inv[9];
        require(inv3x3(f.cell,inv),"singular cell");
        for (int i=0;i<f.n;++i) for (int e=csr.row[i];e<csr.row[i+1];++e) {
            const int j=csr.col[e];
            double d[]={csr.dx[e],csr.dy[e],csr.dz[e]};
            if (std::abs(std::hypot(d[0],d[1],d[2])-cfg.cutoff)<=guard) ++near_cutoff;
            // Recover integer lattice translations to avoid freezing roundoff
            // from the initial Cartesian subtraction, as in oracle_verlet.cu.
            for (int k=0;k<3;++k) d[k]-=f.pos[3*j+k]-f.pos[3*i+k];
            double shift[3];
            for (int k=0;k<3;++k) {
                double t=d[0]*inv[k]+d[1]*inv[3+k]+d[2]*inv[6+k];
                shift[k]=std::round(t);
                require(std::abs(t-shift[k])<1e-8,"ambiguous lattice image");
            }
            for (int k=0;k<3;++k) shifts[3*e+k]=shift[0]*f.cell[k]+shift[1]*f.cell[3+k]+shift[2]*f.cell[6+k];
        }
        theta.upload(w.theta); species.upload(s); row.upload(csr.row); col.upload(csr.col); image.upload(shifts);
        x.reserve(3*f.n); energy.reserve(1); force.reserve(3*f.n); strain.reserve(6);
        graph={f.n,edges,head,species.p,row.p,col.p,x.p,image.p};
        engine=std::make_unique<f3r::Engine<double>>(cfg,f.n,std::max(1,edges));
    }

    double evaluate(const Vec& pos,Vec& forces,int step) {
        for (int i=0;i<start.n;++i) {
            double d2=0;
            for (int k=3*i;k<3*i+3;++k) {
                const double d=pos[k]-start.pos[k]; d2+=d*d;
            }
            check(d2<guard*guard,step,"fixed-image displacement guard exceeded");
            max_displacement=std::max(max_displacement,std::sqrt(d2));
        }
        x.upload(pos);
        engine->evaluate(graph,theta.p,{energy.p,force.p,strain.p});
        force.get(forces.data(),forces.size());
        return energy.value();
    }
};

int audit(const f3r::Weights& w,const char* head,const char* path) {
    std::ifstream in(path);
    require(bool(in),"cannot open trajectory");
    Trajectory input(in);
    Endpoint prev,y;
    require(input.read(0,y),"empty trajectory");
    Fixed oracle(w,head,input.initial,2.);
    Audit a(masses(input.initial),md::fs);
    do {
        y.energy=oracle.evaluate(y.x,y.ref,a.steps+1);
        a.add(y,prev);
        std::swap(y,prev);
    } while (input.read(a.steps+1,y));
    a.print(oracle.edges,oracle.max_displacement);
    return a.failed()?2:0;
}

void emit(const Vec& v) {
    require(std::fwrite(v.data(),sizeof(double),v.size(),stdout)==v.size(),"writing harmonic tape");
}

// Native protocol consumed directly by tools/loup_f_md/harmonic.py.
void harmonic(const f3r::Weights& w,const char* head,const char* path,const char* index,int count,char** seeds) {
    int frame;
    require(parse_strict_int(index,frame) && frame>=0,"invalid frame");
    std::vector<Frame> frames;
    std::string err;
    if (!load_extxyz_checked(path,frames,head,"teacher",1.,&err)) throw std::runtime_error(err);
    require(size_t(frame)<frames.size(),"frame out of range");
    Frame f=std::move(frames[frame]); frames.clear();
    require(md::periodic(f) && f.n>1,"need periodic multi-atom input");
    constexpr double fine=1e-4,temp=300;
    // Strict displacement guard has to include the outermost stencil point.
    Fixed oracle(w,head,f,2*fine+1e-12);
    const Vec mass=masses(f);
    std::printf("{\"N\":%d,\"fs\":%.17g,\"kb\":%.17g,\"temp_K\":%.17g,\"fine_A\":%.17g,"
                "\"rc_A\":%.17g,\"fixed_edges\":%d,\"near_cutoff_edges\":%d,\"has_labels\":%d,\"variant\":%d}\n",
                f.n,md::fs,md::kb,temp,fine,w.config.cutoff,oracle.edges,oracle.near_cutoff,int(f.has_F),w.config.variant);
    emit(mass);
    if (f.has_F) emit(f.F);
    for (int i=0;i<count;++i) {
        int seed;
        require(parse_strict_int(seeds[i],seed) && seed>=0,"invalid seed");
        emit(md::velocities(mass,seed,temp));
    }
    Vec x=f.pos,force(x.size());
    auto sample=[&] {
        require(std::isfinite(oracle.evaluate(x,force,0)),"nonfinite stencil energy");
        emit(force);
    };
    for (double h:{2*fine,fine}) {
        for (size_t k=0;k<x.size();++k) {
            x[k]=f.pos[k]+h; sample();
            x[k]=f.pos[k]-h; sample();
            x[k]=f.pos[k];
        }
        sample();
    }
}
} // namespace physics

int main(int argc,char** argv) try {
    const bool work=argc>1 && std::string(argv[1])=="--work";
    md::require(work?argc==5:argc>=6,"usage: probe --work MODEL HEAD TRAJECTORY | probe MODEL HEAD XYZ FRAME SEED [SEED ...]");
    auto w=f3r::Weights::load(argv[work?2:1]);
    int status=0;
    if (work) status=physics::audit(w,argv[3],argv[4]);
    else physics::harmonic(w,argv[2],argv[3],argv[4],argc-5,argv+5);
    md::require(std::fflush(stdout)==0 && !std::ferror(stdout),"writing output");
    return status;
} catch (const std::exception& e) {
    std::fprintf(stderr,"probe: %s\n",e.what());
    return 1;
}
