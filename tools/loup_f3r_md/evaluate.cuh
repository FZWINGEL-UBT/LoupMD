// SPDX-License-Identifier: GPL-2.0-only
#pragma once
#include "periodic.cuh"
#include <memory>

namespace md {
struct CloseFile { void operator()(FILE* file) const { std::fclose(file); } };
using File=std::unique_ptr<FILE,CloseFile>;
struct Options {
    std::string ckpt,head,xyz,mode="eval",trajectory,compare,properties,precision="fp32";
    int frame=0,steps=10000,every=250,hold=0,cool=0,seed=42;
    double temp=300,end=5000,skin=.5,damp=100,pdamp=1000,pressure=1,contact=0;
    bool graph=true,benchmark=false;
    bool moving() const { return mode=="nve" || mode=="nvt" || mode=="heat" || mode=="npt"; }
};

struct Result {
    double energy;
    std::array<double,6> strain;
    std::vector<double> force;
    void print(const Frame& f,bool forces) const {
        std::printf("E_eV=%.17g %s[xx yy zz xy xz yz]",energy,f.vol>0?"stress_eV_A3":"strain_eV");
        for (double v:strain) std::printf(" %.17g",f.vol>0?v/f.vol:v);
        std::puts("");
        double sum=0,net[3]={},peak=0;
        for (int k=0;k<3*f.n;++k) {
            double v=force[k];
            sum+=v*v; net[k%3]+=v; peak=std::max(peak,std::abs(v));
        }
        std::printf("E_eV_at=%.17g F_RMS_eV_A=%.17g F_max_component_eV_A=%.17g net_F_eV_A=%.17g,%.17g,%.17g\n",
                    energy/f.n,std::sqrt(sum/(3*f.n)),peak,net[0],net[1],net[2]);
        if (forces) for (int i=0;i<f.n;++i)
            std::printf("force_eV_A %d %s %.17g %.17g %.17g\n",i,kSym[f.Z[i]],force[3*i],force[3*i+1],force[3*i+2]);
    }
};

struct Stream {
    cudaStream_t st;
    Stream() { CUDA_CHECK_THROW(cudaStreamCreate(&st)); }
    ~Stream() { cudaStreamDestroy(st); }
    void sync() const { CUDA_CHECK_THROW(cudaStreamSynchronize(st)); }
};

struct Replay {
    cudaGraphExec_t exec=nullptr;
    int launches=0;
    ~Replay() { if (exec) cudaGraphExecDestroy(exec); }
    void invalidate() {
        if (exec) CUDA_CHECK_THROW(cudaGraphExecDestroy(exec));
        exec=nullptr;
    }
    template<class Record> void run(cudaStream_t st,bool graph,Record record) {
        if (!graph) { record(); return; }
        if (!exec) {
            cudaGraph_t g;
            CUDA_CHECK_THROW(cudaStreamBeginCapture(st,cudaStreamCaptureModeThreadLocal));
            record();
            CUDA_CHECK_THROW(cudaStreamEndCapture(st,&g));
            auto status=cudaGraphInstantiate(&exec,g,0);
            CUDA_CHECK_THROW(cudaGraphDestroy(g));
            CUDA_CHECK_THROW(status);
        }
        CUDA_CHECK_THROW(cudaGraphLaunch(exec,st));
        ++launches;
    }
};

inline bool periodic(const Frame& f) { return f.pbc[0] && f.pbc[1] && f.pbc[2]; }

template<class Real> struct System : Stream {
    const f3r::Config& cfg;
    const int head;
    Device<Real> theta;
    Device<double> x,energy,force,strain;
    Device<int> species;
    Neighbors nl;
    std::unique_ptr<f3r::Engine<Real>> engine;
    int max_n=0,max_e=0;
    Replay replay;

    System(const f3r::Weights& w,const Options& o):cfg(w.config),head(cfg.head(o.head)),nl(cfg.cutoff,o.skin) {
        if constexpr (std::is_same_v<Real,double>) theta.upload(w.theta);
        else theta.upload(std::vector<Real>(w.theta.begin(),w.theta.end()));
        energy.reserve(1); strain.reserve(6);
    }
    void fit() {
        if (nl.n<=max_n && int(nl.col.capacity)<=max_e) return;
        replay.invalidate();
        max_n=std::max(nl.n,max_n); max_e=int(nl.col.capacity);
        engine.reset();
        engine=std::make_unique<f3r::Engine<Real>>(cfg,max_n,max_e);
    }
    void set(const Frame& f,bool reference=false) {
        replay.invalidate();
        std::vector<int> s(f.n);
        for (int i=0;i<f.n;++i) s[i]=cfg.element(f.Z[i]);
        x.upload(f.pos); species.upload(s); force.reserve(3*f.n);
        nl.n=f.n; nl.initial_volume=f.vol;
        if (reference || !periodic(f)) nl.reference(f);
        else nl.build(st,x.p,species.p,int(cfg.species.size()),f.cell);
        fit();
    }
    f3r::Graph graph() const {
        return {nl.n,max_e,head,species.p,nl.row.p,nl.col.p,x.p,nl.image.p};
    }
    void evaluate() { engine->evaluate(graph(),theta.p,{energy.p,force.p,strain.p},st); }
    Result result() const {
        sync();
        Result y;
        y.energy=energy.value(); strain.get(y.strain.data(),6);
        y.force.resize(3*nl.n); force.get(y.force.data(),y.force.size());
        auto finite=[](double v){return std::isfinite(v);};
        require(finite(y.energy),"nonfinite energy");
        require(std::all_of(y.strain.begin(),y.strain.end(),finite),"nonfinite strain");
        require(std::all_of(y.force.begin(),y.force.end(),finite),"nonfinite force");
        return y;
    }
};

template<class Real> void predictions(System<Real>& sys,const std::vector<Frame>& frames,const Options& o) {
    File props;
    if (!o.properties.empty()) {
        props.reset(std::fopen(o.properties.c_str(),"wx"));
        require(bool(props),"cannot create new properties file "+o.properties);
        std::fprintf(props.get(),"frame,atoms,energy_eV,xx,yy,zz,xy,xz,yz\n");
    }
    std::puts("frame,atom,Z,fx,fy,fz,pred_fx,pred_fy,pred_fz");
    for (size_t t=0;t<frames.size();++t) {
        const Frame& f=frames[t];
        require(f.has_F && f.head_name==o.head,"wrong head or missing force labels at frame "+std::to_string(t));
        sys.set(f); sys.evaluate();
        Result y=sys.result();
        if (props) {
            require(f.vol>0,"--properties requires a nonzero cell volume");
            std::fprintf(props.get(),"%zu,%d,%.17g",t,f.n,y.energy);
            for (double v:y.strain) std::fprintf(props.get(),",%.17g",v/f.vol);
            std::fputc('\n',props.get());
        }
        for (int i=0;i<f.n;++i) {
            int k=3*i;
            std::printf("%zu,%d,%d,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n",t,i,f.Z[i],
                        f.F[k],f.F[k+1],f.F[k+2],y.force[k],y.force[k+1],y.force[k+2]);
        }
    }
    if (props) require(std::fflush(props.get())==0 && !std::ferror(props.get()),"writing properties");
}

inline void contact(Frame& f,double cutoff,double distance) {
    EdgeList edges;
    build_frame_csr(f,cutoff,edges);
    int best=-1;
    double nearest=INFINITY;
    for (int i=0;i<f.n;++i) for (int e=edges.row[i];e<edges.row[i+1];++e) {
        if (edges.col[e]==i) continue;
        double r=std::hypot(edges.dx[e],edges.dy[e],edges.dz[e]);
        if (r<nearest) { nearest=r; best=e; }
    }
    require(best>=0,"no distinct pair for contact check");
    int j=edges.col[best];
    double scale=distance/nearest-1;
    f.pos[3*j]+=scale*edges.dx[best]; f.pos[3*j+1]+=scale*edges.dy[best]; f.pos[3*j+2]+=scale*edges.dz[best];
    std::printf("contact perturbation original_A=%.9g target_A=%.9g moved_atom=%d\n",nearest,distance,j);
}

// Check the device builder against independent CPU enumeration (including
// periodic self images). Differentiate the FP64 *complete* potential, not
// the residual or the reference labels. Tensor checks are on tensile stress.
template<class Real> bool check(System<Real>& sys,const f3r::Weights& w,const Options& o,const Frame& f,const Result& y) {
    System<double> oracle(w,o);
    oracle.set(f,true); oracle.evaluate();
    const Result ref=oracle.result();
    System<float> single(w,o);
    single.set(f,true); single.evaluate();
    const Result baseline=single.result();
    auto error=[&](const Result& z,const Result& exact) {
        double mse=0,bias=0,stress=0,sum[3]={},net=0;
        for (int i=0;i<3*f.n;++i) {
            double d=z.force[i]-exact.force[i];
            mse+=d*d; bias+=d*((exact.force[i]>0)-(exact.force[i]<0));
            sum[i%3]+=z.force[i];
        }
        for (int k=0;k<6;++k) stress=std::max(stress,std::abs(z.strain[k]-exact.strain[k])/f.vol);
        for (double v:sum) net=std::max(net,std::abs(v)/f.n);
        return std::array<double,5>{std::abs(z.energy-exact.energy)/f.n,std::sqrt(mse/(3*f.n)),stress,bias/(3*f.n),net};
    };
    auto b=error(baseline,ref), d=error(y,ref);
    double te=std::max(3*b[0],1e-5),tf=std::max(3*b[1],1e-5),ts=std::max(3*b[2],1e-7);
    bool ok=d[0]<=te && d[1]<=tf && d[2]<=ts && d[4]<=tf;
    std::printf("vs_fp64 E_eV_at=%.9g F_RMSE_eV_A=%.9g S_max_eV_A3=%.9g F_signed=%.9g net_F_at=%.9g limits=%.9g,%.9g,%.9g %s\n",
                d[0],d[1],d[2],d[3],d[4],te,tf,ts,ok?"PASS":"FAIL");
    const int component=int(std::max_element(ref.force.begin(),ref.force.end(),
        [](double a,double b){return std::abs(a)<std::abs(b);})-ref.force.begin());
    constexpr int a[]={0,1,2,0,0,1},baxis[]={0,1,2,1,2,2};
    double df=0,ds=0;
    bool fd=true;
    for (int k=-1;k<6;++k) {
        const double h=k<0?1e-5:2e-6;
        auto energy=[&](double eps) {
            Frame q=f;
            if (k<0) q.pos[component]+=eps;
            else {
                for (int i=0;i<f.n;++i) q.pos[3*i+a[k]]+=eps*f.pos[3*i+baxis[k]];
                for (int i=0;i<3;++i) q.cell[3*i+a[k]]+=eps*f.cell[3*i+baxis[k]];
            }
            oracle.set(q,true); oracle.evaluate(); oracle.sync();
            return oracle.energy.value();
        };
        double slope=(energy(h)-energy(-h))/(2*h);
        if (k<0) {
            df=std::abs(slope+y.force[component]);
            fd &= df<=std::max(5*tf,1e-6*std::abs(slope));
        } else {
            double err=std::abs(slope-y.strain[k])/f.vol;
            ds=std::max(ds,err);
            fd &= err<=std::max(2*ts,1e-6*std::abs(slope)/f.vol);
        }
    }
    std::printf("fp64_energy_FD component=%d abs_dF=%.9g max_dS6=%.9g frame=%d %s\n",component,df,ds,o.frame,fd?"PASS":"FAIL");
    // Same Householder reflection and rotation as tools/loup_f_md. Move
    // the cell with the atoms, and transform both indices of the stress.
    for (int sign:{1,-1}) {
        Frame q=f;
        Result expected=y;
        double r[3][3];
        for (int i=0;i<3;++i) for (int j=0;j<3;++j)
            r[i][j]=sign*((i==j?1.:0.)-(i+1)*(j+1)/7.);
        auto rotate=[&](const double* src,double* dst) {
            for (int i=0;i<3;++i) dst[i]=r[i][0]*src[0]+r[i][1]*src[1]+r[i][2]*src[2];
        };
        for (int i=0;i<f.n;++i) {
            rotate(&f.pos[3*i],&q.pos[3*i]);
            rotate(&y.force[3*i],&expected.force[3*i]);
        }
        for (int i=0;i<3;++i) rotate(f.cell+3*i,q.cell+3*i);
        constexpr int voigt[3][3]={{0,3,4},{3,1,5},{4,5,2}};
        expected.strain.fill(0);
        for (int i=0;i<3;++i) for (int j=i;j<3;++j)
            for (int u=0;u<3;++u) for (int v=0;v<3;++v)
                expected.strain[voigt[i][j]]+=r[i][u]*r[j][v]*y.strain[voigt[u][v]];
        sys.set(q); sys.evaluate();
        auto e=error(sys.result(),expected);
        bool covariant=e[0]<=2*te && e[1]<=2*tf && e[2]<=2*ts;
        std::printf("O3 det=%d E_eV_at=%.9g F_RMSE_eV_A=%.9g S_max_eV_A3=%.9g %s\n",
                    -sign,e[0],e[1],e[2],covariant?"PASS":"FAIL");
        ok &= covariant;
    }
    return ok && fd;
}
} // namespace md
