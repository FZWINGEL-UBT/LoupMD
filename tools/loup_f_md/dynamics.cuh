// SPDX-License-Identifier: GPL-2.0-only
#pragma once
#include "neighbors.cuh"
#include "integrator.cu"
#include <array>
#include <random>

namespace md {
constexpr double fs = 0.09822694788464063, kb = 8.617330337217213e-5; // src/engine.cu ASE units

// Kick-first, symmetric NVE splittings. Each stage is K(kick*h) D(drift*h);
// the final unpaired kick repeats kick[0] at the endpoint.
struct Split {
    const char* name;
    int stages;
    double kick[5],drift[5];
};
constexpr Split verlet={"verlet",1,{0.5},{1}};
// Omelyan, Mryglod & Folk, Phys. Rev. E 65, 056706 (2002),
// doi:10.1103/PhysRevE.65.056706, Eqs. (13), (16) (kick-first form).
constexpr double lambda_2mn=0.1931833275037836;
constexpr Split two_mn={"2mn",2,{lambda_2mn,1-2*lambda_2mn},{0.5,0.5}};

// Omelyan, Mryglod & Folk, 4MN5FV as tabulated by Takaishi & de Forcrand,
// arXiv:hep-lat/0505020, Eqs. (24)–(25). Negative coefficients are essential.
constexpr Split four_mn=[] {
    constexpr double theta=0.08398315262876693, rho=0.2539785108410595;
    constexpr double lambda=0.6822365335719091, mu=-0.03230286765269967;
    constexpr double inner=0.5-lambda-theta;
    return Split{"4mn",5,{theta,lambda,inner,inner,lambda},{rho,mu,1-2*(mu+rho),mu,rho}};
}();

struct Options {
    std::string ckpt, xyz, head, mode="eval";
    int frame=0, steps=0, every=250, seed=42;
    double dt=1, temp=300, end=5000, damp=100, skin=0.5;
    bool graph=true;
    const Split* integrator=&verlet;
    bool sy4=false;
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

struct Kicks {
    const Split& scheme;
    Device<double> coeff[5];

    // The fused kernel kicks for half the drift length. Scale only its
    // acceleration coefficients, never the masses used for physical KE.
    Kicks(const Split& s,const std::vector<double>& mass,std::vector<double>& inv_mass):scheme(s) {
        for (int j=0;j<s.stages;++j) {
            if (s.stages>1) {
                const double scale=2*s.kick[j]/s.drift[j];
                for (size_t i=0;i<mass.size();++i) inv_mass[i]=scale/mass[i];
            }
            coeff[j].upload(inv_mass);
        }
    }
};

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
    void step(double dt,const Kicks& kicks,Refresh&& refresh) const {
        const Split& s=kicks.scheme;
        for (int j=0;j<s.stages;++j) {
            loup::nve_first_half_skin_zero_kernel<<<blocks,128,0,stream>>>(n,dt*s.drift[j],half_skin,forces,
                energy,virial,kicks.coeff[j].p,ref,pos,vel,nullptr,disp,rebuild,nullptr);
            refresh(j+1<s.stages ? j+1 : 0); // 1-based internal stage, or 0 at endpoint
        }
        loup::nve_second_half_kernel<<<blocks,128,0,stream>>>(n,dt*s.drift[0],forces,
            kicks.coeff[0].p,vel,nullptr,nullptr,nullptr);
    }
};

// Explicit symmetric four-step, fourth order. See Quinlan (1999),
// https://arxiv.org/abs/astro-ph/9901136, eqs. (2), (7), (10) and the
// warning on parasitic modes. Choose rho=(z-1)^2(z^2+z+1); matching
// through h^4 fixes beta=(0,5/4,1/2,5/4,0). Not a Verlet splitting.
// Each slot holds (x_{i+1}-x_i, h^2 a_i), with unwrapped coordinates.
__global__ void sy4_begin(int n,double h2,const double* mass,const double* force,
                          const double* pos,double2* slot) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    double scale=h2/mass[i];
    for (int k=3*i;k<3*i+3;++k) slot[k]=make_double2(pos[k],scale*force[k]);
}

__global__ void sy4_end(int n,const double* pos,double2* slot) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    for (int k=3*i;k<3*i+3;++k) slot[k].x=pos[k]-slot[k].x;
}

__global__ void sy4_drift(int n,double h2,const double* mass,const double* force,
                          const double* ref,double* pos,double limit2,int* rebuild,
                          double2* oldest,const double2* middle,const double2* newest) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    double scale=h2/mass[i],r2=0;
    for (int k=3*i;k<3*i+3;++k) {
        double a=scale*force[k];
        double dx=oldest[k].x+1.25*(a+middle[k].y)+0.5*newest[k].y;
        oldest[k]=make_double2(dx,a);
        pos[k]+=dx;
        double dr=pos[k]-ref[k];
        r2+=dr*dr;
    }
    if (r2>limit2) atomicExch(rebuild,1);
}

// Physical endpoint velocity from the last three displacements and
// integral_0^3 (1-u/3) a(t-u*h) du using cubic interpolation at u=0..3.
// No shadow energy or rescaling. This estimate never feeds back into x.
__global__ void sy4_velocity(int n,double h,const double* mass,const double* force,
                             double* vel,const double2* prev,const double2* prev2,const double2* prev3) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    double scale=h*h/mass[i];
    for (int k=3*i;k<3*i+3;++k) {
        const double2 a=prev[k],b=prev2[k],c=prev3[k];
        vel[k]=((a.x+b.x+c.x)/3+(13*scale*force[k]+36*a.y+9*b.y+2*c.y)/40)/h;
    }
}

struct Sy4 {
    Device<double2> history[3];
    template<class Refresh>
    void step(int index,double dt,const NveState& s,const double* mass,const Kicks& startup,Refresh&& refresh) {
        int j=(index-1)%3;
        if (index<=3) {
            history[j].reserve(3*s.n);
            auto* slot=history[j].p;
            sy4_begin<<<s.blocks,128,0,s.stream>>>(s.n,dt*dt,mass,s.forces,s.pos,slot);
            s.step(dt,startup,refresh);
            sy4_end<<<s.blocks,128,0,s.stream>>>(s.n,s.pos,slot);
            return;
        }
        auto *a=history[j].p,*b=history[(j+1)%3].p,*c=history[(j+2)%3].p;
        sy4_drift<<<s.blocks,128,0,s.stream>>>(s.n,dt*dt,mass,s.forces,s.ref,s.pos,
                                              s.half_skin*s.half_skin,s.rebuild,a,b,c);
        refresh(0);
        sy4_velocity<<<s.blocks,128,0,s.stream>>>(s.n,dt,mass,s.forces,s.vel,a,c,b);
    }
};

struct Sample { double pe,ke,msd,escaped,min_r; };
// Only separation is sampled at internal stages. The first stage of
// each step starts a new minimum, which the endpoint also contributes to.
__global__ void sample_stage(int n,const double* r2,Sample* out,int stage) {
    double nearest=1e300;
    for (int i=threadIdx.x;i<n;i+=blockDim.x) nearest=fmin(nearest,r2[i]);
    using Reduce=cub::BlockReduce<double,128>;
    __shared__ typename Reduce::TempStorage tmp;
    nearest=Reduce(tmp).Reduce(nearest,::cuda::minimum<>{});
    if (!threadIdx.x) {
        double r=sqrt(nearest);
        out->min_r=stage==1 ? r : fmin(r,out->min_r);
    }
}

// Unwrapped displacement from step 0: COM is removed initially, and the
// Langevin random force has zero sum. Report mobility, not a phase label.
__global__ void sample(int n,const double* mass,const double* pos,const double* start,const double* vel,
                       const double* r2,const double* pe,Sample* out,bool include_stages) {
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
        if (include_stages) r=fmin(r,out->min_r);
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

// Share the exact thermal start with the FP64 local quadratic diagnostic.
inline std::vector<double> initial_velocities(const std::vector<double>& m,int seed,double temp) {
    const int n=int(m.size()), dof=3*n-3;
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> normal;
    std::vector<double> v(3*n);
    double momentum[3]={},total=0,twoke=0;
    for (int i=0;i<n;++i) {
        double im=1/m[i]; total+=m[i];
        for (int k=0;k<3;++k) {
            v[3*i+k]=normal(rng)*sqrt(im);
            momentum[k]+=m[i]*v[3*i+k];
        }
    }
    for (int k=0;k<3*n;++k) { v[k]-=momentum[k%3]/total; twoke+=m[k/3]*v[k]*v[k]; }
    for (double& x:v) x*=sqrt(dof*kb*temp/twoke);
    return v;
}

// A local model doesn't need rc2 outside the support of the analytic core.
inline double interaction_radius(const LoupFConfig& c,const Frame& f) {
    if (c.p_dim) return std::max(c.rc1,c.rc2);
    double r=c.rc1;
    if (c.zbl_on) for (int z:f.Z)
        r=std::max(r,make_zbl_pair(z,z,c.zbl_on).rs);
    return r;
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
        :n(f.n),model(ck,f),nl(f,interaction_radius(ck.cfg,f),opt.skin),capture(opt.graph) {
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
        std::vector<double> m(n),im(n);
        for (int i=0;i<n;++i) { m[i]=kMass[f.Z[i]]; im[i]=1/m[i]; }
        const auto v=initial_velocities(m,opt.seed,opt.temp);
        Device<double> mass,vel,start,com,rnd,bath,target;
        Device<unsigned long long> counter;
        Device<unsigned> disp;
        Device<Sample> stats;
        Device<int2> closest_pair;
        int closest_step=-1;
        Sy4 history;
        const Split& split=opt.sy4 ? four_mn : *opt.integrator;
        Kicks kicks(split,m,im);
        auto& inv=kicks.coeff[0]; // heat uses the unscaled Verlet inverse masses
        mass.upload(m); vel.upload(v); start.upload(f.pos);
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
        if (opt.sy4)
            std::printf("integrator=sy4 dt_fs=%.12g fresh_forces_per_step=1 initial_forces=1 startup=4mn startup_steps=%d total_forces=%lld\n",
                opt.dt,std::min(3,steps),1LL+steps+4*std::min(3,steps));
        else if (split.stages>1)
            std::printf("integrator=%s dt_fs=%.12g fresh_forces_per_step=%d initial_forces=1 min_stages=%s\n",
                split.name,opt.dt,split.stages,split.stages==2?"midpoint+endpoint":"all");
        NveState nve{n,blocks,st,nl.skin/2,model.forces.p,model.energy.p,model.W.p,nl.ref.p,
                     pos.p,vel.p,disp.p,nl.rebuild.p};
        auto refresh=[&](int stage) {
            if (nl.expired(st)) {
                size_t cap=nl.col.capacity;
                nl.build(st,pos.p,model);
                if (cap!=nl.col.capacity && graph) {
                    CUDA_CHECK_THROW(cudaGraphExecDestroy(graph)); graph=nullptr;
                }
            }
            force();
            if (stage) sample_stage<<<1,128,0,st>>>(n,model.min_r2.p,stats.p,stage);
        };
        double e_initial=0, excursion=0, delta=0, sum=0, sum_t=0, lowest=1e300;
        for (int step=0;step<=steps;++step) {
            if (step) {
                if (heating) {
                    loup::langevin_first_half_skin_zero_kernel<<<blocks,128,0,st>>>(n,dt,nl.skin/2,
                        model.forces.p,bath.p,model.energy.p,model.W.p,inv.p,nl.ref.p,pos.p,vel.p,
                        nullptr,disp.p,nl.rebuild.p,nullptr);
                    refresh(0);
                    com.zero(3,st);
                    loup::langevin_second_half_fixcom_noise_kernel<<<blocks,128,0,st>>>(n,noise,target.p,opt.seed,
                        counter.p,mass.p,inv.p,rnd.p,com.p,nullptr);
                    loup::langevin_second_half_fixcom_apply_kernel<<<blocks,128,0,st>>>(n,dt,gamma,1./n,1,com.p,
                        model.forces.p,mass.p,inv.p,rnd.p,bath.p,vel.p,counter.p,target.p,nullptr,nullptr);
                } else if (opt.sy4) history.step(step,dt,nve,mass.p,kicks,refresh);
                else nve.step(dt,kicks,refresh);
            }
            const bool internal=split.stages>1 && step && (!opt.sy4 || step<=3);
            sample<<<1,128,0,st>>>(n,mass.p,pos.p,start.p,vel.p,model.min_r2.p,model.energy.p,stats.p,internal);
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
        std::printf("NVE final_meV_at=%.8g max_abs_meV_at=%.8g fitted_meV_at=%.8g fitted_meV_at_ps=%.8g ",
                    delta,excursion,fitted,fitted*1000/(steps*opt.dt));
        if (split.stages==1) std::printf("gate10ps=");
        else std::printf("verlet_gate10ps=NOT_RUN %s_peak10ps=",opt.sy4?"sy4":split.name);
        std::puts(!full?"NOT_10PS":ok?"PASS":"FAIL");
        return !full || ok;
    }
};
} // namespace md
