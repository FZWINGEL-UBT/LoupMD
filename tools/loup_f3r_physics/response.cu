// SPDX-License-Identifier: GPL-2.0-only
// Synthetic fixed-charge counterexample, not electronic-structure labels.
// Compare a rigid translation derivative with the native sum of atomic forces.
#include "loup_f3r_md/evaluate.cuh"

namespace {
using md::require;
constexpr double bond=2.5; // Angstrom; identical rigid Sr/O motifs
struct Interaction { double energy, force; }; // eV and eV/Angstrom

// Coulomb's law in vacuum. Each motif has fictitious +1 and -1 charges;
// only the four cross terms survive the subtraction of monomer energies.
// Like charges are across the short sides for parallel, diagonals otherwise.
Interaction coulomb(double d,int orientation) {
    constexpr double ke=14.39964547842567; // eV Angstrom / e^2
    double r=std::hypot(d,bond), scale=2*orientation*ke;
    return {scale*(1/d-1/r),scale*(1/(d*d)-d/(r*r*r))};
}

md::Frame geometry(double d,int orientation) {
    md::Frame f;
    std::fill_n(f.pbc,3,0);
    f.Z={38,8};
    f.pos={0,-bond/2,0, 0,bond/2,0};
    if (orientation) {
        f.Z.insert(f.Z.end(),{38,8});
        f.pos.insert(f.pos.end(),{d,-orientation*bond/2,0, d,orientation*bond/2,0});
    }
    f.n=int(f.Z.size());
    return f;
}

// Fourth-order centered stencil on the separation, not a differentiation of
// the force expression. Use it away from cutoff crossings (only C2 there).
template<class Energy> double force_fd(Energy energy,double d) {
    constexpr double h=1e-3;
    return (8*(energy(d-h)-energy(d+h))-(energy(d-2*h)-energy(d+2*h)))/(12*h);
}

void audit(const f3r::Weights& model,const char* head) {
    const auto& cfg=model.config;
    const double rc=cfg.cutoff;
    constexpr double inside=3.75;
    require(rc>std::hypot(inside,bond),"short-range control requires all four cross contacts");
    md::Options options;
    options.head=head;
    md::System<double> sys(model,options);
    auto eval=[&](const md::Frame& f) {
        sys.set(f); sys.evaluate();
        return sys.result();
    };
    const auto mono=eval(geometry(0,0));
    double max_fd=0,max_ref_fd=0,max_sym=0,max_tail_e=0,max_tail_f=0;
    for (int sign:{1,-1}) {
        auto energy=[&](double d) { return eval(geometry(d,sign)).energy; };
        auto reference=[&](double d) { return coulomb(d,sign).energy; };
        Interaction near{};
        for (double d:{inside,rc-.04,rc-.004,rc,rc+.004,rc+1,2*rc}) {
            auto f=geometry(d,sign);
            auto y=eval(f);
            Interaction native{y.energy-2*mono.energy,y.force[6]+y.force[9]};
            Interaction ref=coulomb(d,sign);
            require(sign*ref.force>0 && sign*ref.energy>0,"lost analytic response");
            std::printf("R%d,%s,%s,%.8f,%.12g,%.12g,%.12g,%.12g\n",cfg.variant,head,
                        sign>0?"parallel":"antiparallel",d,native.energy,native.force,ref.energy,ref.force);
            for (int a=0;a<3;++a) {
                double net=0;
                for (int i=0;i<4;++i) net+=y.force[3*i+a];
                max_sym=std::max(max_sym,std::abs(net));
            }
            if (d==inside || d==rc-.04 || d==rc+1) {
                max_fd=std::max(max_fd,std::abs(force_fd(energy,d)-native.force));
                max_ref_fd=std::max(max_ref_fd,std::abs(force_fd(reference,d)-ref.force));
                // Rotate +90 degrees about z and translate both motifs.
                for (int i=0;i<12;i+=3) {
                    double x=f.pos[i];
                    f.pos[i]=1.75-f.pos[i+1]; f.pos[i+1]=.25+x; f.pos[i+2]=.75;
                }
                const auto t=eval(f);
                max_sym=std::max(max_sym,std::abs(t.energy-y.energy));
                for (int i=0;i<12;i+=3)
                    max_sym=std::max({max_sym,std::abs(t.force[i]+y.force[i+1]),
                                      std::abs(t.force[i+1]-y.force[i]),std::abs(t.force[i+2]-y.force[i+2])});
            }
            if (d==inside)
                require(std::abs(native.energy)>1e-8 && std::abs(native.force)>1e-8,"inactive connected control");
            if (d==rc-.04) near=native;
            if (d==rc-.004) {
                require(std::abs(native.energy)<=.01*std::abs(near.energy)+1e-11,"energy jump at cutoff");
                require(std::abs(native.force)<=.05*std::abs(near.force)+1e-11,"force jump at cutoff");
            }
            if (d>=rc) {
                max_tail_e=std::max(max_tail_e,std::abs(native.energy));
                // Check all atoms: cancellation of the net force alone would
                // not exclude an induced change of the internal bond forces.
                for (int i=0;i<12;++i) {
                    int mirror=(i>=6 && i%3==1) ? sign : 1;
                    max_tail_f=std::max(max_tail_f,std::abs(y.force[i]-mirror*mono.force[i%6]));
                }
            }
        }
    }
    std::fprintf(stderr,"R%d max_abs native_FD=%.4g Coulomb_FD=%.4g symmetry=%.4g tail_E=%.4g tail_F_component=%.4g\n",
                 cfg.variant,max_fd,max_ref_fd,max_sym,max_tail_e,max_tail_f);
    require(max_fd<1e-8 && max_ref_fd<1e-9,"rigid translation derivative mismatch");
    require(max_sym<1e-10,"rigid symmetry or force balance mismatch");
    require(max_tail_e<1e-10 && max_tail_f<1e-10,"interaction survived graph disconnection");
}
} // namespace

int main(int argc,char** argv) try {
    require(argc>=3,"usage: response HEAD MODEL [MODEL ...]");
    std::puts("variant,head,orientation,d_A,native_E_eV,native_F_eV_A,coulomb_E_eV,coulomb_F_eV_A");
    for (int i=2;i<argc;++i) audit(f3r::Weights::load(argv[i]),argv[1]);
    require(std::fflush(stdout)==0 && !std::ferror(stdout),"writing response table");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"response: %s\n",e.what());
    return 1;
}
