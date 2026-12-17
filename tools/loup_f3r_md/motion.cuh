// SPDX-License-Identifier: GPL-2.0-only
#pragma once
#include "evaluate.cuh"
#include "integrator.cu"
#include <chrono>
#include <random>
#include <cub/block/block_reduce.cuh>

namespace md {
// Same units, COM removal, RNG and 3N-3 initialization as tools/loup_f_md.
constexpr double fs=.09822694788464063,kb=8.617330337217213e-5;
inline std::vector<double> velocities(const std::vector<double>& m,int seed,double temp) {
    const int n=int(m.size());
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> normal;
    std::vector<double> v(3*n);
    double momentum[3]={},total=0,twoke=0;
    for (int i=0;i<n;++i) {
        total+=m[i];
        for (int k=0;k<3;++k) {
            v[3*i+k]=normal(rng)*std::sqrt(1/m[i]);
            momentum[k]+=m[i]*v[3*i+k];
        }
    }
    for (int k=0;k<3*n;++k) { v[k]-=momentum[k%3]/total; twoke+=m[k/3]*v[k]*v[k]; }
    for (double& x:v) x*=std::sqrt((3*n-3)*kb*temp/twoke);
    return v;
}

// Engine tensor storage is triangular; F3R stores the three diagonals first.
__global__ void mtk_virial(const double* strain,double* w) {
    w[0]=strain[0]; w[1]=strain[3]; w[2]=strain[4]; w[3]=strain[1]; w[4]=strain[5]; w[5]=strain[2];
}

struct Pair { double r2; int i,j; };
__global__ void nearest(f3r::Graph g,Pair* pairs) {
    const int i=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x%32;
    if (i>=g.n) return;
    double best=INFINITY;
    int atom=-1;
    for (int e=g.row[i]+lane;e<g.row[i+1];e+=32) {
        const int j=g.col[e];
        double r2=0;
        for (int k=0;k<3;++k) {
            double d=g.xyz[3*j+k]-g.xyz[3*i+k]+g.image[3*e+k];
            r2+=d*d;
        }
        if (r2<best) { best=r2; atom=j; }
    }
    for (int d=16;d;d/=2) {
        double r=__shfl_down_sync(0xffffffff,best,d);
        int j=__shfl_down_sync(0xffffffff,atom,d);
        if (r<best) { best=r; atom=j; }
    }
    if (!lane) pairs[i]={best,i,atom};
}

struct Sum {
    double ke,msd,escaped;
    Pair pair;
};
struct Add {
    __device__ Sum operator()(Sum a,Sum b) const {
        return {a.ke+b.ke,a.msd+b.msd,a.escaped+b.escaped,a.pair.r2<=b.pair.r2?a.pair:b.pair};
    }
};
struct Stats {
    int samples,peak_step,closest_step,invalid;
    double pe,ke,delta,from_start,peak,sum,moment,msd,escaped,min_r,pressure,volume;
    Pair closest;
};
// Every physical endpoint contributes, independently of trajectory/report
// cadence. A single block owns the accumulator, including t=0 and the peak.
__global__ void observe(int n,const double* m,const double* x,const double* x0,const double* v,
                        const Pair* pairs,const double* pe,const double* strain,const loup::CellDev* cell,Stats* stats,int* bad) {
    Sum z{0,0,0,{INFINITY,-1,-1}};
    for (int i=threadIdx.x;i<n;i+=blockDim.x) {
        double d2=0;
        for (int k=3*i;k<3*i+3;++k) {
            z.ke+=.5*m[i]*v[k]*v[k];
            double d=x[k]-x0[k]; d2+=d*d;
        }
        z.msd+=d2; z.escaped+=d2>1;
        if (pairs[i].r2<z.pair.r2) z.pair=pairs[i];
    }
    using Reduce=cub::BlockReduce<Sum,256>;
    __shared__ typename Reduce::TempStorage tmp;
    z=Reduce(tmp).Reduce(z,Add{});
    if (threadIdx.x) return;
    Stats& s=*stats;
    const int step=s.samples++;
    s.pe=*pe; s.ke=z.ke; s.msd=z.msd/n; s.escaped=z.escaped/n; s.min_r=sqrt(z.pair.r2);
    s.volume=cell->volume;
    s.pressure=loup::LMP_NKTV2P*(2*z.ke-strain[0]-strain[1]-strain[2])/(3*s.volume);
    if (!step) s.from_start=s.pe+s.ke;
    s.delta=(s.pe+s.ke-s.from_start)*1000/n;
    s.sum+=s.delta; s.moment+=step*s.delta;
    if (fabs(s.delta)>s.peak) { s.peak=fabs(s.delta); s.peak_step=step; }
    if (!step || z.pair.r2<s.closest.r2) { s.closest=z.pair; s.closest_step=step; }
    double test=s.delta+s.msd+s.pressure;
    for (int k=0;k<6;++k) test+=strain[k];
    if (!isfinite(test) || s.min_r<=1e-6) *bad=s.invalid=step+1;
}

struct Trajectory {
    File file;
    std::vector<double> data;
    Trajectory(const std::string& path,int n) {
        if (path.empty()) return;
        file.reset(std::fopen(path.c_str(),"wx"));
        require(bool(file),"cannot create new trajectory "+path);
        data.resize(size_t(n)*9);
    }
    template<class Real> void write(const Frame& f,int step,const Stats& y,const System<Real>& sys,const Device<double>& vel) {
        if (!file) return;
        const size_t size=size_t(f.n)*3;
        double* x=data.data(); double* v=x+size; double* g=v+size;
        sys.x.get(x,size); vel.get(v,size); sys.force.get(g,size);
        auto cell=sys.nl.cell.value();
        auto w=std::array<double,6>{}; sys.strain.get(w.data(),6);
        FILE* out=file.get();
        std::fprintf(out,"%d\nLattice=\"",f.n);
        for (int k=0;k<9;++k) std::fprintf(out,"%s%.17g",k?" ":"",cell.h[k]);
        std::fprintf(out,"\" pbc=\"T T T\" Properties=species:S:1:pos:R:3:velocity_A_fs:R:3:pred_force:R:3"
                         " step=%d time_fs=%d pred_PE_eV=%.17g KE_eV=%.17g pred_stress_eV_A3=\"",step,step,y.pe,y.ke);
        for (int k=0;k<6;++k) std::fprintf(out,"%s%.17g",k?" ":"",w[k]/y.volume);
        std::fprintf(out,"\"\n");
        for (int i=0;i<f.n;++i) {
            const int j=3*i;
            std::fprintf(out,"%s %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g\n",
                         kSym[f.Z[i]],x[j],x[j+1],x[j+2],fs*v[j],fs*v[j+1],fs*v[j+2],g[j],g[j+1],g[j+2]);
        }
        require(std::fflush(out)==0 && !std::ferror(out),"writing trajectory");
    }
};

struct Timing {
    using Clock=std::chrono::steady_clock;
    Clock::time_point start;
    double seconds=0;
    int builds=0,launches=0,samples=0;
    size_t min_free=SIZE_MAX,total=0;
    void sample() {
        size_t available;
        CUDA_CHECK_THROW(cudaMemGetInfo(&available,&total));
        min_free=std::min(min_free,available); ++samples;
    }
};

template<class Real> bool run(System<Real>& sys,const Frame& f,const Options& o,Timing& timing) {
    const bool npt=o.mode=="npt",langevin=o.mode=="heat" || o.mode=="nvt";
    const int n=f.n,blocks=(n+127)/128,dof=3*n-3,top=o.steps+o.hold,steps=top+o.cool;
    const double gamma=1/(o.damp*fs),noise=std::sqrt(24*gamma*kb/fs);
    const double rate=o.mode=="heat"?(o.end-o.temp)/o.steps:0,cooling=o.cool?(o.temp-o.end)/o.cool:0;
    const double pressure=o.pressure/loup::LMP_NKTV2P,rp=kb*o.temp*(o.pdamp*fs)*(o.pdamp*fs);
    constexpr int chain=3,loops=1;
    auto st=sys.st;
    auto& nl=sys.nl;
    auto *x=sys.x.p,*force=sys.force.p,*strain=sys.strain.p;
    Device<double> mass,inv,vel,start,target,bath,com,rnd,state,work,w;
    Device<unsigned long long> counter;
    Device<unsigned> disp;
    Device<Stats> stats;
    Device<Pair> pairs;
    std::vector<double> m(n),im(n);
    for (int i=0;i<n;++i) { m[i]=kMass[f.Z[i]]; im[i]=1/m[i]; }
    mass.upload(m); inv.upload(im); vel.upload(velocities(m,o.seed,o.temp)); start.upload(f.pos);
    pairs.reserve(n); stats.clear(1,st); disp.clear(3,st);
    Trajectory trajectory(o.trajectory,n);
    if (langevin || npt) target.upload({o.temp+rate,rate});
    if (langevin) {
        counter.clear(1,st); com.clear(3,st); rnd.reserve(3*n); bath.reserve(3*n);
        loup::langevin_setup_fixcom_noise_kernel<<<blocks,128,0,st>>>(n,noise,o.temp,o.seed,counter.p,
            mass.p,inv.p,rnd.p,com.p);
        loup::langevin_setup_fixcom_apply_kernel<<<blocks,128,0,st>>>(n,gamma,1./n,com.p,mass.p,inv.p,
            vel.p,rnd.p,bath.p,0,nullptr);
    } else if (npt) {
        state.clear(loup::kMtkChains+4*chain,st); work.clear(loup::kMtkK+6,st); w.reserve(6);
        mtk_virial<<<1,1,0,st>>>(strain,w.p);
    }
    auto sample=[&] {
        nearest<<<(n+3)/4,128,0,st>>>(sys.graph(),pairs.p);
        observe<<<1,256,0,st>>>(n,mass.p,x,start.p,vel.p,pairs.p,sys.energy.p,strain,nl.cell.p,stats.p,nl.rebuild.p+1);
    };
    auto predict=[&] {
        if (npt) {
            loup::kinetic_tensor_kernel<<<blocks,128,0,st>>>(n,mass.p,vel.p,work.p+loup::kMtkK);
            loup::mtk_first_kernel<<<1,1,0,st>>>(0,n,fs,chain,loops,chain,loops,dof,o.damp*fs,rp,(n+1)*rp,
                kb,pressure,target.p,state.p,work.p,w.p,nl.cell.p);
            loup::mtk_first_atoms_kernel<<<blocks,128,0,st>>>(0,n,fs,work.p,force,inv.p,x,vel.p,disp.p);
            loup::cell_derive_kernel<<<1,1,0,st>>>(nl.cell.p,nl.rebuild.p);
            loup::check_skin_cell_kernel<<<blocks,128,0,st>>>(n,x,nl.ref.p,nl.cell.p,nl.rebuild.p);
        } else if (langevin) {
            loup::langevin_first_half_skin_zero_kernel<<<blocks,128,0,st>>>(n,fs,o.skin/2,force,bath.p,
                sys.energy.p,strain,inv.p,nl.ref.p,x,vel.p,nullptr,disp.p,nl.rebuild.p,nullptr);
        } else {
            loup::nve_first_half_skin_zero_kernel<<<blocks,128,0,st>>>(n,fs,o.skin/2,force,sys.energy.p,strain,
                inv.p,nl.ref.p,x,vel.p,nullptr,disp.p,nl.rebuild.p,nullptr);
        }
    };
    auto finish=[&] {
        if (npt) nl.images(st);
        sys.evaluate();
        if (npt) {
            mtk_virial<<<1,1,0,st>>>(strain,w.p);
            loup::mtk_kick_kernel<<<blocks,128,0,st>>>(0,n,fs,work.p,force,inv.p,vel.p);
            loup::kinetic_tensor_kernel<<<blocks,128,0,st>>>(n,mass.p,vel.p,work.p+loup::kMtkK);
            loup::mtk_second_kernel<<<1,1,0,st>>>(0,n,fs,chain,loops,chain,loops,dof,o.damp*fs,rp,(n+1)*rp,
                kb,pressure,target.p,state.p,work.p,w.p,nl.cell.p);
            loup::scale_velocities_kernel<<<blocks,128,0,st>>>(n,work.p,vel.p,nullptr);
        } else if (langevin) {
            com.clear(3,st);
            loup::langevin_second_half_fixcom_noise_kernel<<<blocks,128,0,st>>>(n,noise,target.p,o.seed,
                counter.p,mass.p,inv.p,rnd.p,com.p,nullptr);
            loup::langevin_second_half_fixcom_apply_kernel<<<blocks,128,0,st>>>(n,fs,gamma,1./n,1,com.p,
                force,mass.p,inv.p,rnd.p,bath.p,vel.p,counter.p,target.p,nullptr,nullptr);
        } else {
            loup::nve_second_half_kernel<<<blocks,128,0,st>>>(n,fs,force,inv.p,vel.p,nullptr,nullptr,nullptr);
        }
        sample();
    };
    std::printf("integrator=%s dt_fs=1 fresh_forces_per_step=1 initial_forces=1 total_forces=%lld seed=%d skin_A=%.9g\n",
                npt?"mtk-iso":langevin?"langevin":"verlet",1LL+steps,o.seed,o.skin);
    Stats y{};
    Replay drift;
    for (int step=0;step<=steps;++step) {
        if (!step) sample();
        else {
            if (step==top+1) target.upload({o.end+cooling,cooling});
            else if (step==o.steps+1) target.upload({o.end,0.});
            if (npt) drift.run(st,o.graph,predict);
            else predict();
            // Exactly one small host verdict before each force; no position
            // transfer. Grow graph/engine only if the list outgrows capacity.
            int flag[2];
            CUDA_CHECK_THROW(cudaMemcpyAsync(flag,nl.rebuild.p,sizeof(flag),cudaMemcpyDeviceToHost,st));
            sys.sync();
            if (flag[1]) throw std::runtime_error("invalid MD state at step "+std::to_string(flag[1]-1));
            if (flag[0]) {
                require(!(flag[0]&8),"NPT volume diverged at step "+std::to_string(step));
                if (npt) {
                    auto cell=nl.cell.value();
                    nl.build(st,x,sys.species.p,int(sys.cfg.species.size()),cell.h,true);
                } else nl.build(st,x,sys.species.p,int(sys.cfg.species.size()),f.cell);
                sys.fit();
            }
            sys.replay.run(st,o.graph,finish);
        }
        if (step%o.every && step!=steps && step!=o.steps && step!=top) continue;
        sys.sync(); y=stats.value();
        require(!y.invalid,"invalid MD state at step "+std::to_string(y.invalid-1));
        require(y.samples==step+1,"missing physical endpoint");
        const double target_K=step<=o.steps ? o.temp+rate*step : o.end+cooling*std::max(0,step-top);
        trajectory.write(f,step,y,sys,vel);
        std::printf("%s step=%d ps=%.6f target_K=%.6g T_K=%.10g PE_eV=%.17g KE_eV=%.17g dE_meV_at=%.12g min_A=%.9g MSD_A2=%.9g fraction_gt_1A=%.8g volume_A3=%.15g P_bar=%.12g\n",
                    o.mode.c_str(),step,step*.001,target_K,2*y.ke/(kb*dof),y.pe,y.ke,y.delta,y.min_r,y.msd,y.escaped,y.volume,y.pressure);
        std::fflush(stdout);
        if (o.benchmark && step>=o.every) {
            timing.sample();
            if (step==o.every) {
                timing.builds=nl.builds; timing.launches=sys.replay.launches;
                timing.start=Timing::Clock::now();
            }
        }
    }
    if (o.benchmark) {
        timing.seconds=std::chrono::duration<double>(Timing::Clock::now()-timing.start).count();
        timing.builds=nl.builds-timing.builds;
        timing.launches=sys.replay.launches-timing.launches;
    }
    sys.replay.invalidate();
    std::printf("steps=%d elapsed_ps=%.6f rebuilds=%d closest_A=%.12g samples=%d\n",steps,steps*.001,nl.builds,std::sqrt(y.closest.r2),y.samples);
    if (y.closest.i>=0) std::printf("closest_pair=%s-%s atoms=%d,%d step=%d separation_A=%.12g\n",
        kSym[f.Z[y.closest.i]],kSym[f.Z[y.closest.j]],y.closest.i,y.closest.j,y.closest_step,std::sqrt(y.closest.r2));
    if (o.mode!="nve") return true;
    const double fitted=12*(y.moment-steps*.5*y.sum)/((steps+1.)*(steps+2.));
    const bool ok=y.peak<=.02;
    std::printf("NVE final_meV_at=%.12g max_abs_meV_at=%.12g fitted_meV_at=%.12g fitted_meV_at_ps=%.12g gate10ps=%s peak_step=%d\n",
                y.delta,y.peak,fitted,fitted*1000/steps,steps!=10000?"NOT_10PS":ok?"PASS":"FAIL",y.peak_step);
    return steps!=10000 || ok;
}
} // namespace md
