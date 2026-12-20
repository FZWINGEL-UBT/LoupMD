#pragma once
#include "dynamics.cuh"

namespace md {
// Reference only. No init(), random weights, dual evaluations or optimizer.
// Gate 1 evaluates the learned residual: its labels have ZBL and E0 removed.
template<class T> struct Oracle {
    LoupFModel<T> model;
    DevBatch<T> batch;
    Device<T> ema;
    ZblTable core;
    explicit Oracle(const Checkpoint& ck) : core(ck.cfg.zbl_on,ck.vocab) {
        model.cfg=ck.cfg; model.vocab=ck.vocab;
        if (ck.cfg.facto_s) model.facto.init(ck.vocab);
        if (ck.cfg.f4) model.cavity.init(ck.vocab,ck.cfg.f4);
        if (ck.cfg.shell_phase>=2) upload_shell_radii();
        ema.upload(std::vector<T>(ck.dE.begin(),ck.dE.end()));
    }
    ~Oracle() { batch.free_all(); }
    Result eval(Frame& f) {
        const auto& c=model.cfg;
        if (c.facto_s || c.f4) prepare_frame(f,c.rc1,c.rc2,0.,false,core);
        else {
            build_frame_csr(f,c.rc1,f.csr1); build_frame_csr(f,c.rc2,f.csr2);
            precompute_frame_zbl(f,core);
        }
        batch.upload({&f},model.vocab);
        model.eval_primal(batch,ema.p,true,false);
        T E,W[6]; std::vector<T> F(3*f.n);
        CUDA_CHECK_THROW(cudaMemcpy(&E,model.d_E,sizeof(T),cudaMemcpyDeviceToHost));
        CUDA_CHECK_THROW(cudaMemcpy(W,model.d_W6,sizeof(W),cudaMemcpyDeviceToHost));
        CUDA_CHECK_THROW(cudaMemcpy(F.data(),model.d_F,F.size()*sizeof(T),cudaMemcpyDeviceToHost));
        Result y(f.n);
        y.E=double(E)+f.E_zbl;
        for (int sp:f.sp) y.E+=model.vocab.e0[f.head_id*c.S+sp];
        for (int k=0;k<6;++k) y.stress[k]=(W[k]+f.W_zbl[k])/f.vol;
        for (size_t k=0;k<F.size();++k) y.force[k]=F[k]+f.F_zbl[k];
        y.check();
        return y;
    }
};

struct Error {
    double E=0,F=0,S=0,bias=0,net=0;
    Error(const Result& y,const Result& ref) {
        const size_t n=y.force.size()/3;
        E=std::abs(y.E-ref.E)/n;
        double sum[3]={};
        for (size_t k=0;k<3*n;++k) {
            double d=y.force[k]-ref.force[k];
            F+=d*d; bias+=d*((ref.force[k]>0)-(ref.force[k]<0));
            sum[k%3]+=y.force[k];
        }
        F=std::sqrt(F/(3*n)); bias/=3*n;
        for (auto v:sum) net=std::max(net,std::abs(v)/n);
        for (int k=0;k<6;++k) S=std::max(S,std::abs(y.stress[k]-ref.stress[k]));
    }
};

// A dense orthogonal map with det -1 (Householder about [1,2,3]),
// and its negative, a proper rotation. Transform the lattice too: the
// fractional coordinates and every image of the periodic cell stay paired.
inline Error symmetry(const Checkpoint& ck,const Frame& f,const Options& opt,const Result& y,int sign) {
    double R[3][3];
    for (int i=0;i<3;++i) for (int j=0;j<3;++j)
        R[i][j]=sign*((i==j ? 1. : 0.)-(i+1)*(j+1)/7.);
    auto transform=[&](const double* src,double* dst) {
        for (int i=0;i<3;++i) dst[i]=R[i][0]*src[0]+R[i][1]*src[1]+R[i][2]*src[2];
    };
    Frame q;
    q.n=f.n; q.Z=f.Z; q.sp=f.sp; q.head_id=f.head_id; q.pos.resize(3*f.n); q.vol=f.vol;
    Result expected(f.n);
    expected.E=y.E;
    for (int i=0;i<f.n;++i) {
        transform(&f.pos[3*i],&q.pos[3*i]);
        transform(&y.force[3*i],&expected.force[3*i]);
    }
    for (int i=0;i<3;++i) transform(f.cell+3*i,q.cell+3*i);
    constexpr int voigt[3][3]={{0,3,4},{3,1,5},{4,5,2}};
    for (int i=0;i<3;++i) for (int j=i;j<3;++j)
        for (int a=0;a<3;++a) for (int b=0;b<3;++b)
            expected.stress[voigt[i][j]]+=R[i][a]*y.stress[voigt[a][b]]*R[j][b];
    System rotated(ck,q,opt);
    return Error(rotated.result(),expected);
}

inline bool check(const Checkpoint& ck,Frame f,const Options& opt,const Result& y) {
    Oracle<double> fp64(ck);
    Oracle<float> fp32(ck);
    const Result ref=fp64.eval(f);
    const Error baseline(fp32.eval(f),ref), d(y,ref);
    const double tolE=std::max(3*baseline.E,1e-5), tolF=std::max(3*baseline.F,1e-5), tolS=std::max(3*baseline.S,1e-7);
    bool ok=d.E<=tolE && d.F<=tolF && d.S<=tolS && d.net<=tolF;
    std::printf("vs_fp64 E_eV_at=%.5g F_RMSE_eV_A=%.5g S_max_eV_A3=%.5g F_signed=%.5g net_F_at=%.5g limits=%.5g,%.5g,%.5g %s\n",
                d.E,d.F,d.S,d.bias,d.net,tolE,tolF,tolS,ok?"PASS":"FAIL");
    // Central differences on the complete energy at fixed fractional
    // coordinates for strain. A single shear epsilon_ab varies x_a by h*x_b.
    constexpr int a[6]={0,1,2,0,0,1}, b[6]={0,1,2,1,2,2};
    int component=int(std::max_element(ref.force.begin(),ref.force.end(),
        [](double x,double y){return std::abs(x)<std::abs(y);})-ref.force.begin());
    double force_err=0, stress_err=0;
    bool fd_ok=true;
    for (int k=-1;k<6;++k) {
        double h=k<0 ? 1e-5 : 2e-6;
        auto energy=[&](double eps) {
            Frame q;
            q.n=f.n; q.Z=f.Z; q.sp=f.sp; q.head_id=f.head_id; q.pos=f.pos;
            std::copy_n(f.cell,9,q.cell);
            if (k<0) q.pos[component]+=eps;
            else {
                for (int i=0;i<q.n;++i) q.pos[3*i+a[k]]+=eps*f.pos[3*i+b[k]];
                for (int i=0;i<3;++i) q.cell[3*i+a[k]]+=eps*f.cell[3*i+b[k]];
            }
            q.vol=std::abs(det3x3(q.cell));
            return fp64.eval(q).E;
        };
        double slope=(energy(h)-energy(-h))/(2*h);
        if (k<0) {
            force_err=std::abs(slope+y.force[component]);
            fd_ok &= force_err<=std::max(5*tolF,1e-6*std::abs(slope));
        } else {
            double err=std::abs(slope/f.vol-y.stress[k]);
            stress_err=std::max(stress_err,err);
            fd_ok &= err<=std::max(2*tolS,1e-6*std::abs(slope/f.vol));
        }
    }
    std::printf("fp64_energy_FD component=%d abs_dF=%.6g max_dS6=%.6g frame=%d %s\n",
                component,force_err,stress_err,opt.frame,fd_ok?"PASS":"FAIL");
    ok &= fd_ok;
    // Each side is an independent FP32 evaluation, hence the triangle bound.
    for (int sign:{1,-1}) {
        const Error e=symmetry(ck,f,opt,y,sign);
        bool covariant=e.E<=2*tolE && e.F<=2*tolF && e.S<=2*tolS;
        std::printf("O3 det=%d E_eV_at=%.6g F_RMSE_eV_A=%.6g S_max_eV_A3=%.6g %s\n",
                    -sign,e.E,e.F,e.S,covariant?"PASS":"FAIL");
        ok &= covariant;
    }
    return ok;
}

// Perturb a real cell along its shortest distinct-atom bond (including
// periodic images). Keep the original lattice, all other atoms and species.
inline void contact(Frame& f,double cutoff,double distance) {
    EdgeList edges;
    build_frame_csr(f,cutoff,edges);
    int best=-1;
    double nearest=1e300;
    for (int i=0;i<f.n;++i) for (int e=edges.row[i];e<edges.row[i+1];++e) {
        if (edges.col[e]==i) continue;
        double r=std::hypot(edges.dx[e],edges.dy[e],edges.dz[e]);
        if (r<nearest) { nearest=r; best=e; }
    }
    require(best>=0,"no distinct pair for contact check");
    int j=edges.col[best];
    double scale=distance/nearest-1;
    f.pos[3*j]+=scale*edges.dx[best]; f.pos[3*j+1]+=scale*edges.dy[best]; f.pos[3*j+2]+=scale*edges.dz[best];
    std::printf("contact perturbation original_A=%.7g target_A=%.7g moved_atom=%d\n",nearest,distance,j);
}
} // namespace md
