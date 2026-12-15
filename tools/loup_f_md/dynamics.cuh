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
    bool graph=true;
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

struct Sample { double pe,ke,msd,escaped,min_r; };
// Unwrapped displacement from step 0: COM is removed initially, and the
// Langevin random force has zero sum. Report mobility, not a phase label.
__global__ void sample(int n,const double* mass,const double* pos,const double* start,const double* vel,
                       const double* r2,const double* pe,Sample* out) {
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
    if (!threadIdx.x) *out={*pe,ke,msd/n,escaped/n,sqrt(nearest)};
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
        Device<double> mass,inv,vel,start,com,rnd,bath,target;
        Device<unsigned long long> counter;
        Device<unsigned> disp;
        Device<Sample> stats;
        mass.upload(m); inv.upload(im); vel.upload(v); start.upload(f.pos);
        stats.reserve(1); disp.reserve(3); disp.zero(3,st);
        if (heating) {
            target.upload({opt.temp+rate,rate}); counter.upload({0});
            com.reserve(3); rnd.reserve(3*n); bath.reserve(3*n); com.zero(3,st);
            loup::langevin_setup_fixcom_noise_kernel<<<blocks,128,0,st>>>(n,noise,opt.temp,opt.seed,counter.p,
                mass.p,inv.p,rnd.p,com.p);
            loup::langevin_setup_fixcom_apply_kernel<<<blocks,128,0,st>>>(n,gamma,1./n,com.p,mass.p,inv.p,
                vel.p,rnd.p,bath.p,0,nullptr);
        }
        double e_initial=0, excursion=0, delta=0, sum=0, sum_t=0, lowest=1e300;
        for (int step=0;step<=steps;++step) {
            if (step) {
                if (heating) loup::langevin_first_half_skin_zero_kernel<<<blocks,128,0,st>>>(n,dt,nl.skin/2,
                    model.forces.p,bath.p,model.energy.p,model.W.p,inv.p,nl.ref.p,pos.p,vel.p,
                    nullptr,disp.p,nl.rebuild.p,nullptr);
                else loup::nve_first_half_skin_zero_kernel<<<blocks,128,0,st>>>(n,dt,nl.skin/2,model.forces.p,
                    model.energy.p,model.W.p,inv.p,nl.ref.p,pos.p,vel.p,nullptr,disp.p,nl.rebuild.p,nullptr);
                if (nl.expired(st)) {
                    size_t cap=nl.col.capacity;
                    nl.build(st,pos.p,model);
                    if (cap!=nl.col.capacity && graph) {
                        CUDA_CHECK_THROW(cudaGraphExecDestroy(graph)); graph=nullptr;
                    }
                }
                force();
                if (heating) {
                    com.zero(3,st);
                    loup::langevin_second_half_fixcom_noise_kernel<<<blocks,128,0,st>>>(n,noise,target.p,opt.seed,
                        counter.p,mass.p,inv.p,rnd.p,com.p,nullptr);
                    loup::langevin_second_half_fixcom_apply_kernel<<<blocks,128,0,st>>>(n,dt,gamma,1./n,1,com.p,
                        model.forces.p,mass.p,inv.p,rnd.p,bath.p,vel.p,counter.p,target.p,nullptr,nullptr);
                } else loup::nve_second_half_kernel<<<blocks,128,0,st>>>(n,dt,model.forces.p,inv.p,vel.p,nullptr,nullptr,nullptr);
            }
            sample<<<1,128,0,st>>>(n,mass.p,pos.p,start.p,vel.p,model.min_r2.p,model.energy.p,stats.p);
            Sample y;
            CUDA_CHECK_THROW(cudaMemcpyAsync(&y,stats.p,sizeof(y),cudaMemcpyDeviceToHost,st));
            CUDA_CHECK_THROW(cudaStreamSynchronize(st));
            require(std::isfinite(y.ke+y.pe+y.msd) && y.min_r>1e-6,"invalid MD state at step "+std::to_string(step));
            if (!step) e_initial=y.pe+y.ke;
            delta=(y.pe+y.ke-e_initial)*1000/n;
            sum+=delta; sum_t+=step*delta;
            lowest=std::min(lowest,y.min_r); excursion=std::max(excursion,std::abs(delta));
            if (step%opt.every==0 || step==steps) {
                std::printf("%s step=%d ps=%.6f target_K=%.3f T_K=%.4f PE_eV=%.12g KE_eV=%.10g dE_meV_at=%.8g min_A=%.6g MSD_A2=%.7g fraction_gt_1A=%.5g\n",
                    heating?"heat":"nve",step,step*opt.dt/1000,opt.temp+rate*step,2*y.ke/(kb*dof),y.pe,y.ke,delta,y.min_r,y.msd,y.escaped);
                std::fflush(stdout);
            }
        }
        const double fitted=12*(sum_t-steps*0.5*sum)/((steps+1.)*(steps+2.)); // OLS slope times total span
        std::printf("steps=%d elapsed_ps=%.6f rebuilds=%d closest_A=%.6g\n",steps,steps*opt.dt/1000,nl.builds,lowest);
        if (heating) return true;
        const bool full=std::abs(steps*opt.dt-10000)<1e-6;
        const bool ok=excursion<=0.02;
        std::printf("NVE final_meV_at=%.8g max_abs_meV_at=%.8g fitted_meV_at=%.8g fitted_meV_at_ps=%.8g gate10ps=%s\n",
                    delta,excursion,fitted,fitted*1000/(steps*opt.dt),!full?"NOT_10PS":ok?"PASS":"FAIL");
        return !full || ok;
    }
};
} // namespace md
