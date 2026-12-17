// SPDX-License-Identifier: GPL-2.0-only
#pragma once
#include "neighbors.cuh"
#include "integrator.cu"
#include <array>
#include <chrono>
#include <climits>
#include <memory>
#include <random>

namespace md {
constexpr double fs = 0.09822694788464063, kb = 8.617330337217213e-5; // src/engine.cu ASE units

// Kick-first NVE splittings. Each stage is K(kick*h) D(drift*h).
// Palindromes repeat kick[0] at the endpoint; asymmetric MA4 ends on D.
struct Split {
    const char* name;
    int stages;
    double kick[5],drift[5];
    bool endpoint_kick=true;
    bool midpoint_probe=false;
    bool reflect_probe=false;
    int fresh() const { return stages+int(midpoint_probe && !reflect_probe); }
};
constexpr Split verlet={"verlet",1,{0.5},{1}};
// Omelyan, Mryglod & Folk, Phys. Rev. E 65, 056706 (2002),
// doi:10.1103/PhysRevE.65.056706, Eqs. (13), (16) (kick-first form).
constexpr double lambda_2mn=0.1931833275037836;
constexpr Split two_mn={"2mn",2,{lambda_2mn,1-2*lambda_2mn},{0.5,0.5}};

// Hessian-free force-gradient integrators, arXiv:2403.10370v2, Eq. (24).
// Reversible, NOT symplectic: check secular drift as well as peak error.
constexpr Split hfg4={"hfg4",2,{1./6,2./3},{0.5,0.5},true,true};
// HY4: one HFG4 startup, then a symmetric off-grid recurrence. Never
// substitute the probe energy for the energy at the physical endpoint.
constexpr Split hy4={"hy4",2,{1./6,2./3},{0.5,0.5},true,true,true};

// Four-point Gauss-Lobatto endpoint quadrature. Unlike a splitting, the
// two internal forces use reflected Taylor probes (see README, LOB4).
constexpr double lob_c=(5.-2.2360679774997896964)/10, lob_d=1-lob_c;
constexpr double lob_edge=1./12, lob_inner=5./12;
constexpr Split lob4={"lob4",3,{lob_edge,lob_inner,lob_inner},{lob_c,lob_d-lob_c,lob_c}};

// McLachlan & Atela, Nonlinearity 5, 541 (1992), doi:10.1088/0951-7715/5/2/011.
// Quadratic kinetic energy; b = kick, a = drift as in arXiv:0711.3466, Eq. (7).
constexpr Split ma4={"ma4",4,
    {0.1344961992774310892,-0.2248198030794208058,0.7563200005156682911,0.3340036032863214255},
    {0.5153528374311229364,-0.0857820194129736460,0.4415830236164665242,0.1288461583653841854},
    false};

// Velocity-optimized EFRL, Omelyan, Mryglod & Folk, arXiv:cond-mat/0110585,
// Eqs. (19), (21), not the general Eq. (17) coefficients of the old screen.
constexpr Split vefrl=[] {
    constexpr double xi=0.1644986515575760, chi=1.235692651138917, lambda=-0.02094333910398989;
    return Split{"vefrl",4,{xi,chi,1-2*(chi+xi),chi},{0.5-lambda,lambda,lambda,0.5-lambda}};
}();

// Omelyan, Mryglod & Folk, 4MN5FV as tabulated by Takaishi & de Forcrand,
// arXiv:hep-lat/0505020, Eqs. (24)–(25). Negative coefficients are essential.
constexpr Split four_mn=[] {
    constexpr double theta=0.08398315262876693, rho=0.2539785108410595;
    constexpr double lambda=0.6822365335719091, mu=-0.03230286765269967;
    constexpr double inner=0.5-lambda-theta;
    return Split{"4mn",5,{theta,lambda,inner,inner,lambda},{rho,mu,1-2*(mu+rho),mu,rho}};
}();

struct Multistep {
    const char* name;
    int startup; // number of starter steps, also the displacement history length
};
constexpr Multistep sy4={"sy4",3}, sy6={"sy6",5}, hm4={"hm4",3};

struct Options {
    std::string ckpt, xyz, head, mode="eval", trajectory;
    int frame=0, steps=0, every=250, seed=42, hold=0, cool=0;
    double dt=1, temp=300, end=5000, damp=100, skin=0.5;
    bool graph=true;
    const Split* integrator=&verlet;
    const Multistep* multistep=nullptr;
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
    Device<double> midpoint,previous_probe;
    Device<double2> probes;
    bool seeded=false;

    // The fused kernel kicks for half the drift length. Scale only its
    // acceleration coefficients, never the masses used for physical KE.
    Kicks(const Split& s,const std::vector<double>& mass,std::vector<double>& inv_mass):scheme(s) {
        if (&s==&lob4) {
            probes.reserve(3*mass.size());
            midpoint.reserve(3*mass.size());
            coeff[0].upload(inv_mass);
            return;
        }
        if (s.midpoint_probe) midpoint.reserve(3*mass.size());
        if (s.reflect_probe) previous_probe.reserve(3*mass.size());
        for (int j=0;j<s.stages;++j) {
            if (s.stages>1) {
                const double scale=2*s.kick[j]/s.drift[j];
                for (size_t i=0;i<mass.size();++i) inv_mass[i]=scale/mass[i];
            }
            coeff[j].upload(inv_mass);
        }
    }
};

// Shift only the force evaluation, not the physical drift. A probe can
// expire the neighbor list even when the two physical endpoints do not.
__global__ void probe_midpoint(int n,double scale,const double* coeff,const double* forces,
                               const double* ref,double* pos,double* saved,double limit2,int* rebuild,
                               double* initial_probe) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    double d2=0;
    for (int k=3*i;k<3*i+3;++k) {
        saved[k]=pos[k];
        pos[k]+=scale*coeff[i]*forces[k];
        if (initial_probe) initial_probe[k]=pos[k];
        double d=pos[k]-ref[k];
        d2+=d*d;
    }
    if (d2>limit2) atomicExch(rebuild,1);
}

// The exact half-grid positions obey m+ + m- = 2x + h^2 a/4 + O(h^4).
// Replace the HFG4 internal force argument, not the physical drift. The
// previous probe is a recurrence variable, NOT an interpolated force.
__global__ void reflect_midpoint(int n,double h,const double* coeff,const double* force,
                                 const double* ref,double* pos,double* vel,double* previous,
                                 double* saved,double limit2,int* rebuild) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    double d2=0;
    for (int k=3*i;k<3*i+3;++k) {
        double x=pos[k];
        double dv=(h/4)*coeff[i]*force[k]; // h*a_n/6
        vel[k]+=dv;
        saved[k]=x+(h/2)*vel[k];
        double probe=x+(x-previous[k])+(1.5*h)*dv;
        previous[k]=pos[k]=probe;
        double dr=probe-ref[k];
        d2+=dr*dr;
    }
    if (d2>limit2) atomicExch(rebuild,1);
}

// Reflect the incoming residual across the plane normal to (c^3,d^3).
// With signed step h, u=h*v and a=h^2*F/m, the cubic Taylor coefficients
// are odd under reversal. Unlike independent reflections the homogeneous
// history map is a rotation with neither a stationary nor alternating root.
__host__ __device__ inline double2 lob_probes(double x,double u,double a,double2 prev) {
    constexpr double c=lob_c,d=lob_d,p=c*c*c,q=d*d*d;
    double rc=prev.y-x+c*u-0.5*c*c*a, rd=prev.x-x+d*u-0.5*d*d*a;
    double s=2*(rc*p+rd*q)/(p*p+q*q);
    return make_double2(x+(c*u+0.5*c*c*a+rc-p*s),x+(d*u+0.5*d*d*a+rd-q*s));
}

// First call only: a Taylor prediction at c estimates the jerk. Store
// (x0, h^2*a0) in the not-yet-initialized probe pair until it is consumed.
enum class LobStage { Trial, Seed, Predict, Second, End };
template<LobStage Stage>
__global__ void lob_drift(int n,double h,const double* inv,const double* force,const double* ref,
                          double* pos,double* vel,double2* history,double* end,double limit2,int* rebuild) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    constexpr double c=lob_c,d=lob_d,b=lob_inner;
    double r2=0;
    for (int k=3*i;k<3*i+3;++k) {
        double a=h*h*inv[i]*force[k];
        if constexpr (Stage==LobStage::Trial) {
            history[k]=make_double2(pos[k],a);
            pos[k]+=c*h*vel[k]+0.5*c*c*a;
        } else if constexpr (Stage==LobStage::Seed || Stage==LobStage::Predict) {
            double x=pos[k],u=h*vel[k];
            double2 probe;
            if constexpr (Stage==LobStage::Seed) {
                x=history[k].x;
                double jerk=(a-history[k].y)/c;
                a=history[k].y;
                probe=make_double2(x+c*(u+c*(a/2+c*jerk/6)),x+d*(u+d*(a/2+d*jerk/6)));
            } else probe=lob_probes(x,u,a,history[k]);
            history[k]=probe;
            pos[k]=probe.x;
            vel[k]+=lob_edge*a/h;
            end[k]=x+h*vel[k];
        } else {
            vel[k]+=b*a/h;
            if constexpr (Stage==LobStage::Second) {
                end[k]+=b*d*a;
                pos[k]=history[k].y;
            } else pos[k]=end[k]+b*c*a;
        }
        double r=pos[k]-ref[k];
        r2+=r*r;
    }
    if (r2>limit2) atomicExch(rebuild,1);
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

    // One fresh full force after each drift. The endpoint force supplies
    // the next initial kick whether or not this step has a final kick.
    template<class Refresh>
    void step(double dt,Kicks& kicks,Refresh&& refresh) const {
        const Split& s=kicks.scheme;
        if (&s==&lob4) {
            int stage=0;
            auto run=[&](auto tag) {
                constexpr LobStage phase=decltype(tag)::value;
                lob_drift<phase><<<blocks,128,0,stream>>>(n,dt,kicks.coeff[0].p,forces,ref,pos,vel,
                    kicks.probes.p,kicks.midpoint.p,half_skin*half_skin,rebuild);
                refresh(phase==LobStage::End ? 0 : ++stage);
            };
            if (!kicks.seeded) {
                run(std::integral_constant<LobStage,LobStage::Trial>{});
                run(std::integral_constant<LobStage,LobStage::Seed>{});
                kicks.seeded=true;
            } else run(std::integral_constant<LobStage,LobStage::Predict>{});
            run(std::integral_constant<LobStage,LobStage::Second>{});
            run(std::integral_constant<LobStage,LobStage::End>{});
            loup::nve_second_half_kernel<<<blocks,128,0,stream>>>(n,dt*2*s.kick[0],forces,
                kicks.coeff[0].p,vel,nullptr,nullptr,nullptr);
            return;
        }
        for (int j=0;j<s.stages;++j) {
            if (j==0 && s.reflect_probe && kicks.seeded) {
                reflect_midpoint<<<blocks,128,0,stream>>>(n,dt,kicks.coeff[0].p,forces,ref,pos,vel,
                    kicks.previous_probe.p,kicks.midpoint.p,half_skin*half_skin,rebuild);
                refresh(1);
                CUDA_CHECK_THROW(cudaMemcpyAsync(pos,kicks.midpoint.p,3*n*sizeof(double),
                                                 cudaMemcpyDeviceToDevice,stream));
                continue;
            }
            loup::nve_first_half_skin_zero_kernel<<<blocks,128,0,stream>>>(n,dt*s.drift[j],half_skin,forces,
                energy,virial,kicks.coeff[j].p,ref,pos,vel,nullptr,disp,rebuild,nullptr);
            refresh(j+1<s.stages ? j+1 : 0); // 1-based internal stage, or 0 at endpoint
            if (s.midpoint_probe && j==0) {
                // q* = q_mid + h² M⁻¹ F(q_mid)/24. Undo the kick scaling
                // of coeff[0] so that this uses the actual inverse mass.
                double scale=dt*dt/24*(s.drift[0]/(2*s.kick[0]));
                probe_midpoint<<<blocks,128,0,stream>>>(n,scale,kicks.coeff[0].p,forces,ref,pos,
                                                        kicks.midpoint.p,half_skin*half_skin,rebuild,
                                                        kicks.previous_probe.p);
                kicks.seeded=s.reflect_probe;
                refresh(2);
                CUDA_CHECK_THROW(cudaMemcpyAsync(pos,kicks.midpoint.p,3*n*sizeof(double),
                                                 cudaMemcpyDeviceToDevice,stream));
            }
        }
        if (s.endpoint_kick)
            loup::nve_second_half_kernel<<<blocks,128,0,stream>>>(n,dt*s.drift[0],forces,
                kicks.coeff[0].p,vel,nullptr,nullptr,nullptr);
    }
};

// Multistep history stores (x_{i+1}-x_i, h^2 a_i), unwrapped.
// The startup supplies real endpoint displacements and forces.
__global__ void sy_begin(int n,double h2,const double* mass,const double* force,
                         const double* pos,double2* slot) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    double scale=h2/mass[i];
    for (int k=3*i;k<3*i+3;++k) slot[k]=make_double2(pos[k],scale*force[k]);
}

__global__ void sy_end(int n,const double* pos,double2* slot) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    for (int k=3*i;k<3*i+3;++k) slot[k].x=pos[k]-slot[k].x;
}

// Explicit symmetric four-step, fourth order. See Quinlan (1999),
// https://arxiv.org/abs/astro-ph/9901136, eqs. (2), (7), (10) and the
// warning on parasitic modes. Choose rho=(z-1)^2(z^2+z+1); matching
// through h^4 fixes beta=(0,5/4,1/2,5/4,0). Not a Verlet splitting.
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

// Six-step variant derived here using Quinlan (1999), astro-ph/9901136,
// Secs. 2, 3 and 5. rho=(z-1)(z^5-1) has four simple parasitic roots.
// Matching through h^6 gives 48 beta=(0,67,-8,122,-8,67,0).
// The linear oscillator interval ends at (h omega)^2=12/17, not a
// guarantee against nonlinear resonances even inside the interval.
__global__ void sy6_drift(int n,double h2,const double* mass,const double* force,
                          const double* ref,double* pos,double limit2,int* rebuild,
                          double2* oldest,const double2* lag4,const double2* lag3,
                          const double2* lag2,const double2* lag1) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    double scale=h2/mass[i],r2=0;
    for (int k=3*i;k<3*i+3;++k) {
        double a=scale*force[k];
        double dx=oldest[k].x+(67*(a+lag4[k].y)-8*(lag1[k].y+lag3[k].y)+122*lag2[k].y)/48;
        oldest[k]=make_double2(dx,a);
        pos[k]+=dx;
        double dr=pos[k]-ref[k];
        r2+=dr*dr;
    }
    if (r2>limit2) atomicExch(rebuild,1);
}

// Endpoint v = mean displacement / h + h integral_0^5 (1-u/5) a(t-u*h) du.
// Integrate the degree-five interpolant at u=0..5. This physical velocity
// is only for observations, not a recurrence variable or energy correction.
__global__ void sy6_velocity(int n,double h,const double* mass,const double* force,
                             double* vel,const double2* prev,const double2* prev2,
                             const double2* prev3,const double2* prev4,const double2* prev5) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    double scale=h*h/mass[i];
    for (int k=3*i;k<3*i+3;++k) {
        const double2 a=prev[k],b=prev2[k],c=prev3[k],d=prev4[k],e=prev5[k];
        double mean=(a.x+b.x+c.x+d.x+e.x)/5;
        double acc=(610*scale*force[k]+2375*a.y+500*b.y+1250*c.y+250*d.y+55*e.y)/2016;
        vel[k]=(mean+acc)/h;
    }
}

// Hybrid extension of SY4 (Quinlan 1999, astro-ph/9901136, eq. 2).
// The endpoint and midpoint force weights each sum to 3/2, so a
// one-cycle-per-step sinusoidal forcing cancels on the exact time grid.
// A reflected midpoint is a probe, not a second physical time step.
__global__ void hm4_seed(int n,double h2,const double* mass,const double* force,double* mid) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    double scale=h2/mass[i];
    for (int k=3*i;k<3*i+3;++k) mid[k]=scale*force[k];
}

__global__ void hm4_probe(int n,double h2,const double* mass,const double* force,
                          const double* ref,double* pos,double* saved,double* previous,
                          double* accel,double limit2,int* rebuild) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    double scale=h2/mass[i],r2=0;
    for (int k=3*i;k<3*i+3;++k) {
        double x=pos[k],a=scale*force[k];
        saved[k]=x;
        accel[k]=a;
        previous[k]=pos[k]=x+(x-previous[k])+a/4;
        double dr=pos[k]-ref[k];
        r2+=dr*dr;
    }
    if (r2>limit2) atomicExch(rebuild,1);
}

__global__ void hm4_end(int n,double h2,const double* mass,const double* force,
                        const double* ref,double* pos,const double* saved,const double* accel,
                        double2* oldest,const double2* lag2,const double2* lag1,
                        double* m3,const double* m2,const double* m1,double limit2,int* rebuild) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    double scale=h2/mass[i],r2=0;
    for (int k=3*i;k<3*i+3;++k) {
        double p=scale*force[k],a=accel[k];
        double dx=oldest[k].x+(9*(a+lag2[k].y)+6*lag1[k].y)/16
                            +(p+m3[k]+2*(m1[k]+m2[k]))/4;
        oldest[k]=make_double2(dx,a);
        m3[k]=p;
        pos[k]=saved[k]+dx;
        double dr=pos[k]-ref[k];
        r2+=dr*dr;
    }
    if (r2>limit2) atomicExch(rebuild,1);
}

// Apply the closed seven-point Newton-Cotes rule over the last three
// intervals to (1-u/3) a(t-u*h). The oldest endpoint has zero weight.
__global__ void hm4_velocity(int n,double h,const double* mass,const double* force,double* vel,
                             const double2* a,const double2* b,const double2* c,
                             const double* p,const double* q,const double* r) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    double scale=h*h/mass[i];
    for (int k=3*i;k<3*i+3;++k) {
        double mean=(a[k].x+b[k].x+c[k].x)/3;
        double acc=(41*scale*force[k]+180*p[k]+18*a[k].y+136*q[k]+9*b[k].y+36*r[k])/280;
        vel[k]=(mean+acc)/h;
    }
}

struct SyHistory {
    Device<double2> history[sy6.startup];
    Device<double> mid[hm4.startup];
    template<class Refresh>
    void step(const Multistep& method,int index,double dt,const NveState& s,const double* mass,
              Kicks& startup,Refresh&& refresh) {
        const int depth=method.startup, j=(index-1)%depth;
        if (index<=depth) {
            history[j].reserve(3*s.n);
            auto* slot=history[j].p;
            sy_begin<<<s.blocks,128,0,s.stream>>>(s.n,dt*dt,mass,s.forces,s.pos,slot);
            if (&method==&hm4) {
                mid[j].reserve(3*s.n);
                // HFG4 first uses a trial, then evaluates the shifted probe.
                // HY4 thereafter has exactly one internal evaluation.
                s.step(dt,startup,[&](int stage) {
                    refresh(stage);
                    if (stage==(index==1 ? 2 : 1))
                        hm4_seed<<<s.blocks,128,0,s.stream>>>(s.n,dt*dt,mass,s.forces,mid[j].p);
                });
            } else s.step(dt,startup,refresh);
            sy_end<<<s.blocks,128,0,s.stream>>>(s.n,s.pos,slot);
            return;
        }
        // Drift overwrites the oldest slot with the newest displacement
        // and its starting acceleration. Velocity then reads newest first.
        auto *a=history[j].p,*b=history[(j+1)%depth].p,*c=history[(j+2)%depth].p;
        if (&method==&hm4) {
            auto *p=mid[j].p,*q=mid[(j+1)%depth].p,*r=mid[(j+2)%depth].p;
            double limit2=s.half_skin*s.half_skin;
            // Velocity is reconstructed at the endpoint, so its slot is
            // free for the starting acceleration during the two evaluations.
            hm4_probe<<<s.blocks,128,0,s.stream>>>(s.n,dt*dt,mass,s.forces,s.ref,s.pos,startup.midpoint.p,
                                                  startup.previous_probe.p,s.vel,limit2,s.rebuild);
            refresh(1);
            hm4_end<<<s.blocks,128,0,s.stream>>>(s.n,dt*dt,mass,s.forces,s.ref,s.pos,startup.midpoint.p,
                                                s.vel,a,b,c,p,q,r,limit2,s.rebuild);
            refresh(0);
            hm4_velocity<<<s.blocks,128,0,s.stream>>>(s.n,dt,mass,s.forces,s.vel,a,c,b,p,r,q);
        } else if (depth==sy4.startup) {
            sy4_drift<<<s.blocks,128,0,s.stream>>>(s.n,dt*dt,mass,s.forces,s.ref,s.pos,
                                                  s.half_skin*s.half_skin,s.rebuild,a,b,c);
            refresh(0);
            sy4_velocity<<<s.blocks,128,0,s.stream>>>(s.n,dt,mass,s.forces,s.vel,a,c,b);
        } else {
            auto *d=history[(j+3)%depth].p,*e=history[(j+4)%depth].p;
            sy6_drift<<<s.blocks,128,0,s.stream>>>(s.n,dt*dt,mass,s.forces,s.ref,s.pos,
                                                  s.half_skin*s.half_skin,s.rebuild,a,b,c,d,e);
            refresh(0);
            sy6_velocity<<<s.blocks,128,0,s.stream>>>(s.n,dt,mass,s.forces,s.vel,a,e,d,c,b);
        }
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

// Comparison only. Sample device-wide free memory at synchronized report
// boundaries, not in the inner force loop. This is not an allocation peak.
struct NveTiming {
    using Clock=std::chrono::steady_clock;
    Clock::time_point start;
    double seconds=0;
    size_t min_free=SIZE_MAX,total=0;
    int samples=0,rebuilds=0;
    long long total_forces=0,timed_forces=0,graph_launches=0;

    void boundary(int builds,long long calls,long long launches) {
        size_t available;
        CUDA_CHECK_THROW(cudaMemGetInfo(&available,&total));
        min_free=std::min(min_free,available);
        if (++samples==1) {
            rebuilds=builds;
            timed_forces=calls;
            graph_launches=launches;
            start=Clock::now();
        }
    }
    void finish(int builds,long long calls,long long launches) {
        seconds=std::chrono::duration<double>(Clock::now()-start).count();
        rebuilds=builds-rebuilds;
        total_forces=calls;
        timed_forces=calls-timed_forces;
        graph_launches=launches-graph_launches;
    }
};

// Snapshot fields are deliberately not ExtXYZ training labels. Preserve
// unwrapped positions and physical endpoint velocities for transport analysis.
class Trajectory {
    std::unique_ptr<FILE,decltype(&std::fclose)> file{nullptr,&std::fclose};
    std::vector<double> data;
public:
    Trajectory(const std::string& path,int n) {
        if (path.empty()) return;
        file.reset(std::fopen(path.c_str(),"wx"));
        require(bool(file),"cannot create new trajectory "+path);
        data.resize(size_t(n)*9);
    }
    void write(const Frame& f,int step,double time_fs,const Sample& y,
               const Device<double>& pos,const Device<double>& vel,const Device<double>& force) {
        if (!file) return;
        const size_t size=size_t(f.n)*3;
        double* x=data.data();
        double* v=x+size;
        double* g=v+size;
        pos.get(x,size);
        vel.get(v,size);
        force.get(g,size);
        FILE* out=file.get();
        std::fprintf(out,"%d\nLattice=\"",f.n);
        for (int k=0;k<9;++k) std::fprintf(out,"%s%.17g",k?" ":"",f.cell[k]);
        std::fprintf(out,"\" pbc=\"T T T\" Properties=species:S:1:pos:R:3:velocity_A_fs:R:3:pred_force:R:3"
                         " step=%d time_fs=%.17g pred_PE_eV=%.17g KE_eV=%.17g\n",step,time_fs,y.pe,y.ke);
        for (int i=0;i<f.n;++i) {
            const int j=3*i;
            std::fprintf(out,"%s %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g\n",
                         kSym[f.Z[i]],x[j],x[j+1],x[j+2],fs*v[j],fs*v[j+1],fs*v[j+2],g[j],g[j+1],g[j+2]);
        }
        require(std::fflush(out)==0 && !std::ferror(out),"writing trajectory");
    }
};

class System {
    int n;
    Potential model;
    Neighbors nl;
    Device<double> pos;
    cudaStream_t st=nullptr;
    cudaGraphExec_t graph=nullptr;
    bool capture;
    long long force_calls=0,graph_launches=0;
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
        if (graph) {
            CUDA_CHECK_THROW(cudaGraphLaunch(graph,st));
            ++graph_launches;
        }
        ++force_calls;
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

    // The optional observer records the actual internal probes for
    // oracle_work. Production specializations have no observer calls.
    template<class Audit=void>
    bool run(const Frame& f,const Options& opt,NveTiming* timing=nullptr,Audit* audit=nullptr) {
        require(n>1,"MD requires at least two atoms");
        const bool heating=opt.mode=="heat";
        const long long ramp=opt.steps ? opt.steps : std::llround(10000/opt.dt);
        require(ramp+opt.hold+opt.cool<INT_MAX,"too many MD steps");
        const int top=int(ramp)+opt.hold, steps=top+opt.cool;
        const double dt=opt.dt*fs, gamma=1/(opt.damp*fs), noise=sqrt(24*gamma*kb/dt);
        const double rate=heating ? (opt.end-opt.temp)/ramp : 0;
        const double cooling=opt.cool ? (opt.temp-opt.end)/opt.cool : 0;
        Trajectory snapshots(opt.trajectory,n);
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
        SyHistory history;
        const auto* method=opt.multistep;
        const Split& split=method==&hm4 ? hy4 : method ? four_mn : *opt.integrator;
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
        if (method==&hm4) {
            std::printf("integrator=hm4 dt_fs=%.12g fresh_forces_per_step=2 initial_forces=1 startup=hy4 startup_steps=%d min_stages=all total_forces=%lld\n",
                        opt.dt,std::min(method->startup,steps),2LL+2LL*steps);
        } else if (method) {
            const int warm=std::min(method->startup,steps);
            std::printf("integrator=%s dt_fs=%.12g fresh_forces_per_step=1 initial_forces=1 startup=4mn startup_steps=%d total_forces=%lld\n",
                method->name,opt.dt,warm,1LL+steps+(four_mn.stages-1LL)*warm);
        } else if (&split==&lob4) {
            std::printf("integrator=lob4 dt_fs=%.12g fresh_forces_per_step=3 initial_forces=1 startup=jerk startup_steps=1 min_stages=all total_forces=%lld\n",
                        opt.dt,2LL+3LL*steps);
        } else if (split.reflect_probe) {
            std::printf("integrator=%s dt_fs=%.12g fresh_forces_per_step=2 initial_forces=1 startup=hfg4 startup_steps=1 min_stages=all total_forces=%lld\n",
                split.name,opt.dt,2LL+2LL*steps);
        } else if (split.stages>1)
            std::printf("integrator=%s dt_fs=%.12g fresh_forces_per_step=%d initial_forces=1 min_stages=%s total_forces=%lld\n",
                split.name,opt.dt,split.fresh(),split.fresh()==2?"midpoint+endpoint":"all",1LL+1LL*steps*split.fresh());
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
            if constexpr (!std::is_void_v<Audit>)
                if (stage) audit->record(st,pos.p,model.forces.p,stage);
        };
        double e_initial=0, excursion=0, delta=0, sum=0, sum_t=0, lowest=1e300;
        for (int step=0;step<=steps;++step) {
            if (step) {
                if (heating) {
                    // The preceding sample synchronized the stream. Change only
                    // the target schedule, retaining the bath, RNG and velocities.
                    if (step==top+1) target.upload({opt.end+cooling,cooling});
                    else if (step==ramp+1) target.upload({opt.end,0.});
                    loup::langevin_first_half_skin_zero_kernel<<<blocks,128,0,st>>>(n,dt,nl.skin/2,
                        model.forces.p,bath.p,model.energy.p,model.W.p,inv.p,nl.ref.p,pos.p,vel.p,
                        nullptr,disp.p,nl.rebuild.p,nullptr);
                    refresh(0);
                    com.zero(3,st);
                    loup::langevin_second_half_fixcom_noise_kernel<<<blocks,128,0,st>>>(n,noise,target.p,opt.seed,
                        counter.p,mass.p,inv.p,rnd.p,com.p,nullptr);
                    loup::langevin_second_half_fixcom_apply_kernel<<<blocks,128,0,st>>>(n,dt,gamma,1./n,1,com.p,
                        model.forces.p,mass.p,inv.p,rnd.p,bath.p,vel.p,counter.p,target.p,nullptr,nullptr);
                } else if (method) history.step(*method,step,dt,nve,mass.p,kicks,refresh);
                else nve.step(dt,kicks,refresh);
            }
            const bool internal=split.stages>1 && step && (!method || method==&hm4 || step<=method->startup);
            sample<<<1,128,0,st>>>(n,mass.p,pos.p,start.p,vel.p,model.min_r2.p,model.energy.p,stats.p,internal);
            Sample y;
            CUDA_CHECK_THROW(cudaMemcpyAsync(&y,stats.p,sizeof(y),cudaMemcpyDeviceToHost,st));
            CUDA_CHECK_THROW(cudaStreamSynchronize(st));
            require(std::isfinite(y.ke+y.pe+y.msd) && y.min_r>1e-6,"invalid MD state at step "+std::to_string(step));
            if constexpr (!std::is_void_v<Audit>)
                audit->record(st,pos.p,model.forces.p,0,vel.p,&y);
            if (!step) e_initial=y.pe+y.ke;
            delta=(y.pe+y.ke-e_initial)*1000/n;
            sum+=delta; sum_t+=step*delta;
            if (heating && y.min_r<lowest && y.min_r<1e150) {
                heating_pair<<<1,1,0,st>>>(n,nl.cell,nl.row.p,nl.col.p,nl.shifts.p,pos.p,model.min_r2.p,closest_pair.p);
                closest_step=step;
            }
            lowest=std::min(lowest,y.min_r); excursion=std::max(excursion,std::abs(delta));
            if (step%opt.every==0 || step==steps || step==ramp || step==top) {
                const double target_K=step<=ramp ? opt.temp+rate*step : opt.end+cooling*std::max(0,step-top);
                snapshots.write(f,step,step*opt.dt,y,pos,vel,model.forces);
                std::printf("%s step=%d ps=%.6f target_K=%.3f T_K=%.4f PE_eV=%.12g KE_eV=%.10g dE_meV_at=%.8g min_A=%.6g MSD_A2=%.7g fraction_gt_1A=%.5g\n",
                    heating?"heat":"nve",step,step*opt.dt/1000,target_K,2*y.ke/(kb*dof),y.pe,y.ke,delta,y.min_r,y.msd,y.escaped);
                std::fflush(stdout);
                if (timing && step>=opt.every) timing->boundary(nl.builds,force_calls,graph_launches);
            }
        }
        if (timing) timing->finish(nl.builds,force_calls,graph_launches);
        if constexpr (!std::is_void_v<Audit>) audit->finish(st);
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
        else std::printf("verlet_gate10ps=NOT_RUN %s_peak10ps=",method?method->name:split.name);
        std::puts(!full?"NOT_10PS":ok?"PASS":"FAIL");
        return !full || ok;
    }
};
} // namespace md
