// SPDX-License-Identifier: GPL-2.0-only
// Nonlinear Gate 1 FP64 EMA + core. Diagnostic only: this is not the MD gate.
// oracle_verlet CHECKPOINT HEAD XYZ FRAME SEED [SEED ...] [--trace NEW.csv]
#include <climits>
#include <memory>
#include <cub/block/block_reduce.cuh>
#include <cuda/functional>
#include "check.cuh"

namespace md {
namespace {
constexpr int steps=10000, interval=250;
constexpr double guard=2.0, temp=300;  // Angstrom from the unwrapped start, K
using Vec = std::array<double,3>;

struct Contacts {
    double nearest2=INFINITY;
    int changes[3]={}; // directed entries crossing rc1, rc2, pair-specific core radius
    int near=0, active_core=0;
};

// Keep a fixed *superset*, never fixed active edges. If |u_i| < guard then
// |u_j-u_i| < 2*guard. Every active (i,j,lattice shift) is therefore in
// this list. Filtering preserves the exact order of build_frame_csr, including
// multiple copies of a neighbor in a small cell. No minimum-image folding.
struct Images {
    EdgeList edges;
    std::vector<unsigned char> previous;
    const std::vector<double> start;
    const double rc1,rc2;
    const LoupFConfig& cfg;
    const ZblTable& core;

    Images(const Frame& f,const LoupFConfig& c,const ZblTable& z)
        : start(f.pos),rc1(c.rc1),rc2(c.rc2),cfg(c),core(z) {
        double radius=std::max(rc1,rc2);
        if (core.mode) for (int a:f.sp) for (int b:f.sp)
            require(core(a,b).rs<=radius,"analytic core extends beyond Gate 1 cutoff");
        build_frame_csr(f,radius+2*guard+1e-8,edges);
        previous.resize(edges.col.size());
        // Recover integer triples once, then use the builder's exact order of
        // operations for each translation. Merely subtracting initial positions
        // leaves roundoff in the translations at a cutoff.
        double inv[9];
        require(inv3x3(f.cell,inv),"singular cell");
        for (int i=0;i<f.n;++i) for (int e=edges.row[i];e<edges.row[i+1];++e) {
            int j=edges.col[e];
            double x=edges.dx[e]-(start[3*j]-start[3*i]);
            double y=edges.dy[e]-(start[3*j+1]-start[3*i+1]);
            double z=edges.dz[e]-(start[3*j+2]-start[3*i+2]);
            int s[3];
            for (int k=0;k<3;++k) {
                double t=x*inv[k]+y*inv[3+k]+z*inv[6+k];
                s[k]=int(std::round(t));
                require(std::abs(t-s[k])<1e-8,"ambiguous image shift");
            }
            auto shift=[&](int k) { return s[0]*f.cell[k]+s[1]*f.cell[3+k]+s[2]*f.cell[6+k]; };
            edges.dx[e]=shift(0); edges.dy[e]=shift(1); edges.dz[e]=shift(2);
        }
    }

    Contacts filter(Frame& f,int step,double& max_displacement2) {
        for (int i=0;i<f.n;++i) {
            double d2=0;
            for (int k=3*i;k<3*i+3;++k) {
                double d=f.pos[k]-start[k]; d2+=d*d;
            }
            if (!(d2<guard*guard)) throw std::runtime_error("fixed image guard failed at step "+
                std::to_string(step)+" atom "+std::to_string(i)+" displacement_A="+std::to_string(std::sqrt(d2)));
            max_displacement2=std::max(max_displacement2,d2);
        }
        auto clear=[&](EdgeList& a,double rc) {
            a.cutoff=rc; a.row.resize(f.n+1); a.row[0]=0;
            a.col.clear(); a.dx.clear(); a.dy.clear(); a.dz.clear();
        };
        clear(f.csr1,rc1); clear(f.csr2,rc2);
        Contacts stat;
        for (int i=0;i<f.n;++i) {
            for (int e=edges.row[i];e<edges.row[i+1];++e) {
                int j=edges.col[e];
                double x=f.pos[3*j]-f.pos[3*i]+edges.dx[e];
                double y=f.pos[3*j+1]-f.pos[3*i+1]+edges.dy[e];
                double z=f.pos[3*j+2]-f.pos[3*i+2]+edges.dz[e];
                double r2=x*x+y*y+z*z;
                stat.nearest2=std::min(stat.nearest2,r2);
                auto append=[&](EdgeList& a) {
                    a.col.push_back(j); a.dx.push_back(x); a.dy.push_back(y); a.dz.push_back(z);
                };
                unsigned mask=0;
                // Keep the entire CSR for ZBL and the rebuilt-list comparison.
                // Count physical S1 crossings, not crossings of the list bound.
                if (r2<rc1*rc1) append(f.csr1);
                const double support=cfg.s1_radius(f.sp[i],f.sp[j]);
                if (r2<support*support) mask|=1;
                if (r2<rc2*rc2) { append(f.csr2); mask|=2; }
                double rs=core.mode ? core(f.sp[i],f.sp[j]).rs : 0;
                if (r2<rs*rs) { ++stat.active_core; mask|=4; }
                if (std::abs(r2-support*support)<1e-8 || std::abs(r2-rc2*rc2)<1e-8 ||
                    (core.mode && std::abs(r2-rs*rs)<1e-8)) ++stat.near;
                unsigned changed=previous[e]^mask;
                if (step && changed) for (int k=0;k<3;++k) stat.changes[k]+=(changed>>k)&1;
                previous[e]=mask;
            }
            f.csr1.row[i+1]=int(f.csr1.col.size()); f.csr2.row[i+1]=int(f.csr2.col.size());
        }
        require(stat.nearest2>1e-12 && stat.nearest2<std::max(rc1*rc1,rc2*rc2),
                "coincident atoms or nearest image outside guaranteed radius");
        return stat;
    }
};

// Same primal as Oracle<double>::eval but using the filtered neighbors and
// persistent output buffers. E0 is restored once, and the analytic core is
// recomputed from the larger active list on every single force call.
struct Evaluator {
    Oracle<double> fp;
    const std::vector<const Frame*> frame;
    int checks=0;
    double err_e=0,err_f=0,err_s=0;

    Evaluator(const Checkpoint& ck,Frame& f):fp(ck),frame{&f} {}

    void evaluate(Frame& f,Result& y,bool check_now) {
        auto& m=fp.model;
        precompute_frame_zbl(f,fp.core);
        fp.batch.upload(frame,m.vocab);
        m.eval_primal(fp.batch,fp.ema.p,true,false);
        CUDA_CHECK_THROW(cudaMemcpy(&y.E,m.d_E,sizeof(double),cudaMemcpyDeviceToHost));
        CUDA_CHECK_THROW(cudaMemcpy(y.force.data(),m.d_F,y.force.size()*sizeof(double),cudaMemcpyDeviceToHost));
        y.E+=f.E_zbl;
        for (int sp:f.sp) y.E+=m.vocab.e0[f.head_id*m.cfg.S+sp];
        for (size_t k=0;k<y.force.size();++k) y.force[k]+=f.F_zbl[k];
        if (check_now) {
            CUDA_CHECK_THROW(cudaMemcpy(y.stress.data(),m.d_W6,6*sizeof(double),cudaMemcpyDeviceToHost));
            for (int k=0;k<6;++k) y.stress[k]=(y.stress[k]+f.W_zbl[k])/f.vol;
        }
        y.check();
        if (!check_now) return;
        // Independent, fresh arbitrary-image enumeration at exactly the same
        // coordinates. Do not feed this second evaluation to either kick.
        Frame q;
        q.n=f.n; q.head_id=f.head_id; q.vol=f.vol; q.pos=f.pos; q.sp=f.sp; q.Z=f.Z;
        std::copy_n(f.cell,9,q.cell);
        Result rebuilt=fp.eval(q);
        auto equal=[](const EdgeList& a,const EdgeList& b) {
            return a.row==b.row && a.col==b.col && a.dx==b.dx && a.dy==b.dy && a.dz==b.dz;
        };
        require(equal(f.csr1,q.csr1) && equal(f.csr2,q.csr2),"filtered and rebuilt active images disagree");
        require(f.E_zbl==q.E_zbl && f.F_zbl==q.F_zbl && std::equal(f.W_zbl,f.W_zbl+6,q.W_zbl),
                "filtered and rebuilt analytic core disagree");
        ++checks;
        err_e=std::max(err_e,std::abs(y.E-rebuilt.E)/f.n);
        for (size_t k=0;k<y.force.size();++k) err_f=std::max(err_f,std::abs(y.force[k]-rebuilt.force[k]));
        for (int k=0;k<6;++k) err_s=std::max(err_s,std::abs(y.stress[k]-rebuilt.stress[k]));
        require(err_e<=1e-9 && err_f<=1e-8 && err_s<=1e-10,"FP64 snapshot E/F/stress mismatch");
    }
};

void trajectory(Evaluator& oracle,Images& images,Frame& f,const std::vector<double>& mass,int seed,FILE* trace) {
    const int n=f.n;
    const double unit=1000./n,dt=fs;
    f.pos=images.start;
    auto v=initial_velocities(mass,seed,temp);
    std::vector<double> im(n),dx(3*n);
    for (int i=0;i<n;++i) im[i]=1/mass[i];
    Result prev(n),now(n);
    oracle.checks=0;
    oracle.err_e=oracle.err_f=oracle.err_s=0;
    double initial=0,peak=0,signed_peak=0,de=0,sum=0,sum_t=0,nearest=INFINITY,max_disp2=0;
    double prev_ke=0,prev_g=0,work_sum=0,work_peak=0,work_rms=0,identity=0,max_net=0,temperature=0;
    int peak_step=0,near_steps=0,cross[3]={};
    Vec net_sum{};
    for (int step=0;step<=steps;++step) {
        if (step) for (int k=0;k<3*n;++k) {
            v[k]+=0.5*dt*im[k/3]*prev.force[k];
            dx[k]=dt*v[k]; f.pos[k]+=dx[k];
        }
        Contacts contacts=images.filter(f,step,max_disp2);
        bool inspect=step%interval==0 || step==1 || contacts.near;
        near_steps+=(contacts.near!=0);
        for (int k=0;k<3;++k) {
            if (contacts.changes[k] && !cross[k]) inspect=true;
            cross[k]+=contacts.changes[k];
        }
        oracle.evaluate(f,now,inspect);
        double ke=0,work=0,g=0;
        Vec net{};
        for (int k=0;k<3*n;++k) {
            double force=now.force[k];
            if (step) {
                v[k]+=0.5*dt*im[k/3]*force;
                work+=0.5*(prev.force[k]+force)*dx[k];
            }
            g+=force*force*im[k/3];
            net[k%3]+=force;
            ke+=0.5*mass[k/3]*v[k]*v[k];
        }
        require(std::isfinite(ke+now.E+g),"nonfinite trajectory");
        for (int k=0;k<3;++k) net_sum[k]+=net[k];
        max_net=std::max(max_net,std::hypot(net[0],net[1],net[2]));
        if (!step) initial=now.E+ke;
        temperature=2*ke/((3*n-3)*kb);
        de=(now.E+ke-initial)*unit;
        sum+=de; sum_t+=step*de;
        if (std::abs(de)>peak) { peak=std::abs(de); peak_step=step; signed_peak=de; }
        double min_r=std::sqrt(contacts.nearest2);
        nearest=std::min(nearest,min_r);
        // For kick-drift-kick, dKE = (F0+F1).dx/2 + h^2*d(F.M^-1.F)/8.
        // Separate endpoint force quadrature error from this kinetic term.
        // Neither is a correction to the reported physical PE+KE excursion.
        double defect=step ? (now.E-prev.E+work)*unit : 0;
        double term=step ? dt*dt*(g-prev_g)*unit/8 : 0;
        if (step) identity=std::max(identity,std::abs((ke-prev_ke-work)*unit-term));
        work_sum+=work; work_peak=std::max(work_peak,std::abs(defect)); work_rms+=defect*defect;
        if (trace) std::fprintf(trace,"%d,%d,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,"
                "%zu,%zu,%d,%d,%d,%d,%d,%d\n",seed,step,now.E,ke,de,temperature,min_r,net[0],net[1],net[2],work,
                defect,term,f.csr1.col.size(),f.csr2.col.size(),contacts.active_core,contacts.changes[0],
                contacts.changes[1],contacts.changes[2],contacts.near,int(inspect));
        std::swap(prev,now); prev_ke=ke; prev_g=g;
    }
    require(identity<1e-9,"Verlet step work identity failed");
    const double fitted=12*(sum_t-steps*0.5*sum)/((steps+1.)*(steps+2.));
    for (double& a:net_sum) a/=steps+1;
    std::printf("{\"scope\":\"nonlinear FP64 EMA diagnostic, not MD gate\",\"N\":%d,\"velocity_seed\":%d,"
        "\"steps\":%d,\"dt_fs\":1,\"temp_K\":300,\"peak_step\":%d,\"max_abs_meV_at\":%.17g,"
        "\"signed_peak_meV_at\":%.17g,\"final_meV_at\":%.17g,\"fitted_meV_at\":%.17g,\"fitted_meV_at_ps\":%.17g,"
        "\"closest_A\":%.17g,\"final_K\":%.17g,\"mean_net_F_eV_A\":[%.17g,%.17g,%.17g],\"max_net_F_norm_eV_A\":%.17g,"
        "\"trapezoid_work_eV\":%.17g,\"max_abs_step_dPE_plus_work_meV_at\":%.17g,\"rms_step_dPE_plus_work_meV_at\":%.17g,"
        "\"max_step_identity_error_meV_at\":%.17g,\"guard_A\":%.17g,\"max_displacement_A\":%.17g,\"candidate_images\":%zu,"
        "\"rc_A\":[%.17g,%.17g],\"zbl\":%d,\"crossings_rc1_rc2_zbl\":[%d,%d,%d],\"near_cutoff_steps\":%d,"
        "\"rebuilt_checks\":%d,\"max_dE_eV_at\":%.17g,\"max_dF_eV_A\":%.17g,\"max_dS_eV_A3\":%.17g}\n",
        n,seed,steps,peak_step,peak,signed_peak,de,fitted,fitted*1000/steps,nearest,temperature,
        net_sum[0],net_sum[1],net_sum[2],max_net,work_sum,work_peak,std::sqrt(work_rms/steps),identity,
        guard,std::sqrt(max_disp2),images.edges.col.size(),images.rc1,images.rc2,images.core.mode,
        cross[0],cross[1],cross[2],near_steps,oracle.checks,oracle.err_e,oracle.err_f,oracle.err_s);
    require(std::fflush(stdout)==0 && !std::ferror(stdout),"writing summary");
}
} // namespace
} // namespace md

int main(int argc,char** argv) try {
    using namespace md;
    const char* usage="usage: oracle_verlet CHECKPOINT HEAD XYZ FRAME SEED [SEED ...] [--trace NEW.csv]";
    const char* path=nullptr;
    if (argc>=8 && std::string(argv[argc-2])=="--trace") { path=argv[argc-1]; argc-=2; }
    require(argc>=6,usage);
    int index;
    require(parse_strict_int(argv[4],index) && index>=0,"invalid frame");
    std::vector<int> seeds;
    for (int i=5;i<argc;++i) {
        int seed;
        require(parse_strict_int(argv[i],seed) && seed>=0 && seed<INT_MAX,"invalid seed");
        seeds.push_back(seed);
    }
    Checkpoint ck;
    int head=read_checkpoint(argv[1],argv[2],ck);
    auto frames=load_extxyz(argv[3],argv[2]);
    require(index<int(frames.size()),"frame out of range");
    Frame f=std::move(frames[index]); frames.clear();
    require(f.n==40 && f.pbc[0] && f.pbc[1] && f.pbc[2],"expected periodic 40-atom probe");
    f.head_id=head;
    std::vector<double> mass;
    for (int z:f.Z) {
        int sp=ck.vocab.z_to_sp[z];
        require(sp>=0,"unknown species Z="+std::to_string(z));
        f.sp.push_back(sp); mass.push_back(kMass[z]);
    }
    upload_gaunt_tables(0,ck.cfg.extra_gaunt);
    Evaluator oracle(ck,f);
    Images images(f,ck.cfg,oracle.fp.core);
    std::unique_ptr<FILE,decltype(&std::fclose)> trace(nullptr,&std::fclose);
    if (path) {
        trace.reset(std::fopen(path,"wx"));
        require(bool(trace),"cannot create new trace file");
        std::fputs("velocity_seed,step,PE_eV,KE_eV,dE_meV_at,T_K,min_A,net_Fx_eV_A,net_Fy_eV_A,net_Fz_eV_A,"
                   "work_eV,dPE_plus_work_meV_at,kinetic_term_meV_at,edges1,edges2,zbl_edges,changes1,changes2,"
                   "changes_zbl,near_cutoff_r2_1e-8_A2,rebuilt_check\n",trace.get());
    }
    for (int seed:seeds) {
        std::fprintf(stderr,"oracle_verlet: %s EMA %s head=%s frame=%d seed=%d\n",
                     ck.cfg.checkpoint_magic(),argv[1],argv[2],index,seed);
        trajectory(oracle,images,f,mass,seed,trace.get());
        if (trace) require(std::fflush(trace.get())==0 && !std::ferror(trace.get()),"writing trace");
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"oracle_verlet: %s\n",e.what());
    return 1;
}
