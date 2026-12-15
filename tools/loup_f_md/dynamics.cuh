// SPDX-License-Identifier: GPL-2.0-only
#pragma once
#include "neighbors.cuh"
#include "integrator.cu"
#include <array>
#include <random>

namespace md {
constexpr double fs = 0.09822694788464063, kb = 8.617330337217213e-5; // src/engine.cu ASE units
struct Options {
    std::string ckpt, xyz, head, mode="eval";
    int frame=0, steps=0, every=250, seed=42;
    double dt=1, temp=300, end=5000, damp=100, skin=0.5;
    bool graph=true, two_mn=false;
};

struct Result {
    double E=0;
    std::array<double,6> stress{};
    std::vector<double> force;
    explicit Result(int n):force(3*n){}
    void check() const {
        require(std::isfinite(E),"nonfinite energy");
        for (auto v:force) require(std::isfinite(v),"nonfinite force");
        for (auto v:stress) require(std::isfinite(v),"nonfinite stress");
    }
};

// Omelyan, Mryglod & Folk, Phys. Rev. E 65, 056706 (2002),
// doi:10.1103/PhysRevE.65.056706, Eqs. (13), (16) (kick-first form).
// A fused drift of length h/2 includes a kick of h/4. Scale only its
// acceleration coefficients, not the physical masses used for KE.
constexpr double lambda_2mn=0.1931833275037836;
inline void upload_kicks(const std::vector<double>& mass,std::vector<double>& inv_mass,
                         bool two_mn,Device<double>& outer,Device<double>& middle) {
    if (two_mn) {
        for (size_t i=0;i<mass.size();++i) inv_mass[i]=4*(1-2*lambda_2mn)/mass[i];
        middle.upload(inv_mass);
        for (size_t i=0;i<mass.size();++i) inv_mass[i]=4*lambda_2mn/mass[i];
    }
    outer.upload(inv_mass);
}

struct NveState {
    int n, blocks;
    cudaStream_t stream;
    double half_skin;
    double *forces, *energy, *virial;
    const double* ref;
    double *pos, *vel;
    unsigned* disp;
    int* rebuild;

    // One fresh full force after each drift. The endpoint force survives
    // the last kick, supplying the initial kick of the next physical step.
    template<class Refresh>
    void step(double dt,const double* outer,const double* middle,Refresh&& refresh) const {
        const double drift=middle ? dt/2 : dt;
        auto kick_drift=[&](const double* coeff) {
            loup::nve_first_half_skin_zero_kernel<<<blocks,128,0,stream>>>(n,drift,half_skin,forces,
                energy,virial,coeff,ref,pos,vel,nullptr,disp,rebuild,nullptr);
        };
        kick_drift(outer);
        refresh(middle!=nullptr);
        if (middle) {
            kick_drift(middle);
            refresh(false);
        }
        loup::nve_second_half_kernel<<<blocks,128,0,stream>>>(n,drift,forces,outer,vel,nullptr,nullptr,nullptr);
    }
};

struct Sample { double pe,ke,msd,escaped,min_r; };
// Record only the midpoint separation. PE and KE are *never* sampled
// at a fractional step.
__global__ void sample_midpoint(int n,const double* r2,Sample* out) {
    double nearest=1e300;
    for (int i=threadIdx.x;i<n;i+=blockDim.x) nearest=fmin(nearest,r2[i]);
    using Reduce=cub::BlockReduce<double,128>;
    __shared__ typename Reduce::TempStorage tmp;
    nearest=Reduce(tmp).Reduce(nearest,::cuda::minimum<>{});
    if (!threadIdx.x) out->min_r=sqrt(nearest);
}

// Unwrapped displacement from step 0: COM is removed initially, and the
// Langevin random force has zero sum. Report mobility, not a phase label.
__global__ void sample(int n,const double* mass,const double* pos,const double* start,const double* vel,
                       const double* r2,const double* pe,Sample* out,bool include_midpoint) {
    double ke=0, msd=0, escaped=0, nearest=1e300;
    for (int i=threadIdx.x;i<n;i+=blockDim.x) {
        double d2=0;
        for (int k=3*i;k<3*i+3;++k) {
            ke+=0.5*mass[i]*vel[k]*vel[k];
            double d=pos[k]-start[k]; d2+=d*d;
        }
        msd+=d2; escaped+=d2>1; nearest=fmin(nearest,r2[i]);
    }
    using Reduce=cub::BlockReduce<double,128>;
    __shared__ typename Reduce::TempStorage tmp;
    ke=Reduce(tmp).Sum(ke); __syncthreads();
    msd=Reduce(tmp).Sum(msd); __syncthreads();
    escaped=Reduce(tmp).Sum(escaped); __syncthreads();
    nearest=Reduce(tmp).Reduce(nearest,::cuda::minimum<>{});
    if (!threadIdx.x) {
        double r=sqrt(nearest);
        if (include_midpoint) r=fmin(r,out->min_r);
        *out={*pe,ke,msd/n,escaped/n,r};
    }
}

// Heating only: resolve the identity on new record lows, using the exact
// image/FP64 displacement chosen by the force kernel. No per-step pair copy.
__global__ void heating_pair(int n,loup::CellMat64 cell,const int* row,const uint32_t* col,
        const int* shifts,const double* pos,const double* min_r2,int2* pair) {
    int i=0;
    for (int k=1;k<n;++k) if (min_r2[k]<min_r2[i]) i=k;
    double best=1e300;
    for (int e=row[i];e<row[i+1];++e) {
        const int j=col[e];
        double d[3];
        double r2=edge_r2(cell,shifts,pos,e,i,j,d);
        if (r2<best) { best=r2; *pair=make_int2(i,j); }
    }
}

class System {
    int n;
    Potential model;
    Neighbors nl;
    Device<double> pos;
    cudaStream_t st=nullptr;
    cudaGraphExec_t graph=nullptr;
    bool capture;
    void force() {
        if (!graph) {
            if (capture) CUDA_CHECK_THROW(cudaStreamBeginCapture(st,cudaStreamCaptureModeThreadLocal));
            model.record(st,nl.cell,pos.p,nl.row.p,nl.col.p,nl.shifts.p);
            if (capture) {
                cudaGraph_t g;
                CUDA_CHECK_THROW(cudaStreamEndCapture(st,&g));
                CUDA_CHECK_THROW(cudaGraphInstantiate(&graph,g,0));
                CUDA_CHECK_THROW(cudaGraphDestroy(g));
            }
        }
        if (graph) CUDA_CHECK_THROW(cudaGraphLaunch(graph,st));
    }
public:
    System(const Checkpoint& ck,const Frame& f,const Options& opt)
        :n(f.n),model(ck,f),nl(f,std::max(ck.cfg.rc1,ck.cfg.rc2),opt.skin),capture(opt.graph) {
        pos.upload(f.pos);
        CUDA_CHECK_THROW(cudaStreamCreate(&st));
        nl.build(st,pos.p,model);
        force();
    }
    ~System() {
        if (graph) cudaGraphExecDestroy(graph);
        if (st) cudaStreamDestroy(st);
    }
    Result result() {
        CUDA_CHECK_THROW(cudaStreamSynchronize(st));
        Result y(n);
        model.energy.get(&y.E,1); model.W.get(y.stress.data(),6); model.forces.get(y.force.data(),3*n);
        for (double& s:y.stress) s/=nl.volume;
        y.check();
        return y;
    }

    bool run(const Frame& f,const Options& opt) {
        require(n>1,"MD requires at least two atoms");
        const bool heating=opt.mode=="heat";
        const int steps=opt.steps ? opt.steps : int(std::llround(10000/opt.dt));
        const double dt=opt.dt*fs, gamma=1/(opt.damp*fs), noise=sqrt(24*gamma*kb/dt);
        const double rate=heating ? (opt.end-opt.temp)/steps : 0;
        const int blocks=(n+127)/128, dof=3*n-3;
        std::mt19937_64 rng(opt.seed);
        std::normal_distribution<double> normal;
        std::vector<double> m(n),im(n),v(3*n);
        double momentum[3]={},total=0,twoke=0;
        for (int i=0;i<n;++i) {
            m[i]=kMass[f.Z[i]]; im[i]=1/m[i]; total+=m[i];
            for (int k=0;k<3;++k) {
                v[3*i+k]=normal(rng)*sqrt(im[i]);
                momentum[k]+=m[i]*v[3*i+k];
            }
        }
        for (int k=0;k<3*n;++k) { v[k]-=momentum[k%3]/total; twoke+=m[k/3]*v[k]*v[k]; }
        for (double& x:v) x*=sqrt(dof*kb*opt.temp/twoke);
        Device<double> mass,inv,middle,vel,start,com,rnd,bath,target;
        Device<unsigned long long> counter;
        Device<unsigned> disp;
        Device<Sample> stats;
        Device<int2> closest_pair;
        int closest_step=-1;
        mass.upload(m); upload_kicks(m,im,opt.two_mn,inv,middle); vel.upload(v); start.upload(f.pos);
        stats.reserve(1); disp.reserve(3); disp.zero(3,st);
        if (heating) {
            closest_pair.reserve(1);
            target.upload({opt.temp+rate,rate}); counter.upload({0});
            com.reserve(3); rnd.reserve(3*n); bath.reserve(3*n); com.zero(3,st);
            loup::langevin_setup_fixcom_noise_kernel<<<blocks,128,0,st>>>(n,noise,opt.temp,opt.seed,counter.p,
                mass.p,inv.p,rnd.p,com.p);
            loup::langevin_setup_fixcom_apply_kernel<<<blocks,128,0,st>>>(n,gamma,1./n,com.p,mass.p,inv.p,
                vel.p,rnd.p,bath.p,0,nullptr);
        }
        if (opt.two_mn)
            std::printf("integrator=2mn dt_fs=%.12g fresh_forces_per_step=2 initial_forces=1 min_stages=midpoint+endpoint\n",
                opt.dt);
        NveState nve{n,blocks,st,nl.skin/2,model.forces.p,model.energy.p,model.W.p,nl.ref.p,
                     pos.p,vel.p,disp.p,nl.rebuild.p};
        auto refresh=[&](bool midpoint) {
            if (nl.expired(st)) {
                size_t cap=nl.col.capacity;
                nl.build(st,pos.p,model);
                if (cap!=nl.col.capacity && graph) {
                    CUDA_CHECK_THROW(cudaGraphExecDestroy(graph)); graph=nullptr;
                }
            }
            force();
            if (midpoint) sample_midpoint<<<1,128,0,st>>>(n,model.min_r2.p,stats.p);
        };
        double e_initial=0, excursion=0, delta=0, sum=0, sum_t=0, lowest=1e300;
        for (int step=0;step<=steps;++step) {
            if (step) {
                if (heating) {
                    loup::langevin_first_half_skin_zero_kernel<<<blocks,128,0,st>>>(n,dt,nl.skin/2,
                        model.forces.p,bath.p,model.energy.p,model.W.p,inv.p,nl.ref.p,pos.p,vel.p,
                        nullptr,disp.p,nl.rebuild.p,nullptr);
                    refresh(false);
                    com.zero(3,st);
                    loup::langevin_second_half_fixcom_noise_kernel<<<blocks,128,0,st>>>(n,noise,target.p,opt.seed,
                        counter.p,mass.p,inv.p,rnd.p,com.p,nullptr);
                    loup::langevin_second_half_fixcom_apply_kernel<<<blocks,128,0,st>>>(n,dt,gamma,1./n,1,com.p,
                        model.forces.p,mass.p,inv.p,rnd.p,bath.p,vel.p,counter.p,target.p,nullptr,nullptr);
                } else nve.step(dt,inv.p,middle.p,refresh);
            }
            sample<<<1,128,0,st>>>(n,mass.p,pos.p,start.p,vel.p,model.min_r2.p,model.energy.p,stats.p,opt.two_mn && step);
            Sample y;
            CUDA_CHECK_THROW(cudaMemcpyAsync(&y,stats.p,sizeof(y),cudaMemcpyDeviceToHost,st));
            CUDA_CHECK_THROW(cudaStreamSynchronize(st));
            require(std::isfinite(y.ke+y.pe+y.msd) && y.min_r>1e-6,"invalid MD state at step "+std::to_string(step));
            if (!step) e_initial=y.pe+y.ke;
            delta=(y.pe+y.ke-e_initial)*1000/n;
            sum+=delta; sum_t+=step*delta;
            if (heating && y.min_r<lowest && y.min_r<1e150) {
                heating_pair<<<1,1,0,st>>>(n,nl.cell,nl.row.p,nl.col.p,nl.shifts.p,pos.p,model.min_r2.p,closest_pair.p);
                closest_step=step;
            }
            lowest=std::min(lowest,y.min_r); excursion=std::max(excursion,std::abs(delta));
            if (step%opt.every==0 || step==steps) {
                std::printf("%s step=%d ps=%.6f target_K=%.3f T_K=%.4f PE_eV=%.12g KE_eV=%.10g dE_meV_at=%.8g min_A=%.6g MSD_A2=%.7g fraction_gt_1A=%.5g\n",
                    heating?"heat":"nve",step,step*opt.dt/1000,opt.temp+rate*step,2*y.ke/(kb*dof),y.pe,y.ke,delta,y.min_r,y.msd,y.escaped);
                std::fflush(stdout);
            }
        }
        const double fitted=12*(sum_t-steps*0.5*sum)/((steps+1.)*(steps+2.)); // OLS slope times total span
        std::printf("steps=%d elapsed_ps=%.6f rebuilds=%d closest_A=%.6g\n",steps,steps*opt.dt/1000,nl.builds,lowest);
        if (heating) {
            if (closest_step>=0) {
                int2 pair;
                CUDA_CHECK_THROW(cudaStreamSynchronize(st));
                closest_pair.get(&pair,1);
                std::printf("closest_pair=%s-%s atoms=%d,%d step=%d separation_A=%.9g\n",
                    kSym[f.Z[pair.x]],kSym[f.Z[pair.y]],pair.x,pair.y,closest_step,lowest);
            }
            return true;
        }
        const bool full=std::abs(steps*opt.dt-10000)<1e-6;
        const bool ok=excursion<=0.02;
        std::printf("NVE final_meV_at=%.8g max_abs_meV_at=%.8g fitted_meV_at=%.8g fitted_meV_at_ps=%.8g %s=%s\n",
                    delta,excursion,fitted,fitted*1000/(steps*opt.dt),
                    opt.two_mn?"verlet_gate10ps=NOT_RUN 2mn_peak10ps":"gate10ps",!full?"NOT_10PS":ok?"PASS":"FAIL");
        return !full || ok;
    }
};
} // namespace md
