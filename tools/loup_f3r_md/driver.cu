// SPDX-License-Identifier: GPL-2.0-only
// Standalone F3R deployment: no optimizer, checkpoint initialization or training.
#include "motion.cuh"
#include <fstream>
#include <set>

namespace md {
static Options options(int argc,char** argv) {
    Options o;
    std::set<std::string> seen;
    for (int i=1;i<argc;++i) {
        std::string flag=argv[i];
        if (flag=="--help") {
            std::puts("loup_f3r_md --ckpt MODEL --head NAME --xyz FILE [--frame 0] [--precision fp32|fp64]\n"
                "  --mode eval (default) | check [--contact A] | forces [--properties NEW.csv]\n"
                "  --mode nve|nvt|heat|npt [--steps 10000] [--every 250] [--temp 300] [--seed 42]\n"
                "  MD: [--trajectory NEW.xyz] [--skin 0.5] [--no-graph] [--dt-fs 1]\n"
                "  nve: [--integrator verlet] [--benchmark | --compare-ckpt MODEL]\n"
                "  nvt/heat/npt: [--damp-fs 100]; heat: [--end-temp 5000] [--hold-steps N] [--cool-steps N]\n"
                "  npt: [--pressure-bar 1] [--pdamp-fs 1000] (isotropic MTK)\n"
                "  forces: writes all labeled frames to stdout as paired_screen CSV");
            std::exit(0);
        }
        require(seen.insert(flag).second,"duplicate option: "+flag);
        if (flag=="--no-graph") { o.graph=false; continue; }
        if (flag=="--benchmark") { o.benchmark=true; continue; }
        require(++i<argc,"missing value: "+flag);
        std::string v=argv[i];
        require(!v.empty(),"empty value: "+flag);
        auto integer=[&](int lo) { int n; require(parse_strict_int(v,n) && n>=lo && n<INT_MAX,"invalid "+flag); return n; };
        auto real=[&](bool positive=true) { double d; require(parse_strict_double(v,d) && (!positive || d>0),"invalid "+flag); return d; };
        if (flag=="--ckpt") o.ckpt=v;
        else if (flag=="--head") o.head=v;
        else if (flag=="--xyz") o.xyz=v;
        else if (flag=="--mode") o.mode=v;
        else if (flag=="--precision") o.precision=v;
        else if (flag=="--frame") o.frame=integer(0);
        else if (flag=="--steps") o.steps=integer(1);
        else if (flag=="--hold-steps") o.hold=integer(1);
        else if (flag=="--cool-steps") o.cool=integer(1);
        else if (flag=="--every") o.every=integer(1);
        else if (flag=="--seed") o.seed=integer(0);
        else if (flag=="--skin") o.skin=real();
        else if (flag=="--dt-fs") require(real()==1,"requires --dt-fs 1");
        else if (flag=="--integrator") require(v=="verlet","only velocity Verlet is supported for NVE");
        else if (flag=="--temp") o.temp=real();
        else if (flag=="--end-temp") o.end=real();
        else if (flag=="--damp-fs") o.damp=real();
        else if (flag=="--pressure-bar") o.pressure=real(false);
        else if (flag=="--pdamp-fs") o.pdamp=real();
        else if (flag=="--trajectory") o.trajectory=v;
        else if (flag=="--compare-ckpt") { o.compare=v; o.benchmark=true; }
        else if (flag=="--properties") o.properties=v;
        else if (flag=="--contact") o.contact=real();
        else throw std::runtime_error("unknown option: "+flag);
    }
    require(!o.ckpt.empty() && !o.head.empty() && !o.xyz.empty(),"--ckpt, --head and --xyz required (see --help)");
    require(o.precision=="fp32" || o.precision=="fp64","invalid --precision");
    require(o.moving() || o.mode=="eval" || o.mode=="check" || o.mode=="forces","invalid --mode");
    require(o.mode=="check" || !o.contact,"--contact requires check");
    require(o.mode=="forces" || o.properties.empty(),"--properties requires forces");
    require(o.mode!="forces" || !seen.count("--frame"),"forces uses all frames");
    if (!o.moving()) for (auto flag:{"--steps","--every","--dt-fs","--temp","--seed","--trajectory"})
        require(!seen.count(flag),std::string(flag)+" requires MD");
    require(o.mode=="nve" || (!o.benchmark && !seen.count("--integrator")),"benchmark and integrator options require nve");
    require(!o.benchmark || (o.steps>=2LL*o.every && o.trajectory.empty()),"benchmark needs steps >= 2*every and no trajectory");
    require((o.moving() && o.mode!="nve") || !seen.count("--damp-fs"),"--damp-fs requires a thermostat");
    require(o.mode=="heat" || (!seen.count("--end-temp") && !o.hold && !o.cool),"temperature schedule requires heat");
    require(o.mode=="npt" || (!seen.count("--pdamp-fs") && !seen.count("--pressure-bar")),"pressure settings require npt");
    require(!o.cool || o.end>o.temp,"--cool-steps requires --end-temp above --temp");
    require(1LL+o.steps+o.hold+o.cool<INT_MAX,"too many MD steps");
    return o;
}

// Same non-cryptographic identity tag as tools/loup_f_md, for timing logs.
static unsigned long long fingerprint(const std::string& path) {
    std::ifstream in(path,std::ios::binary);
    unsigned long long hash=1469598103934665603ULL;
    char buf[65536];
    while (in.read(buf,sizeof(buf)) || in.gcount()) {
        for (std::streamsize i=0;i<in.gcount();++i)
            hash=(hash^static_cast<unsigned char>(buf[i]))*1099511628211ULL;
    }
    require(in.eof() && !in.bad(),"cannot fingerprint "+path);
    return hash;
}

template<class Real> int execute(const Options& o,const f3r::Weights& w,const Frame& f,Timing& timing) {
    System<Real> sys(w,o);
    sys.set(f);
    // MD captures the steady endpoint including the final kick and diagnostics.
    if (o.moving()) sys.evaluate();
    else sys.replay.run(sys.st,o.graph,[&]{sys.evaluate();});
    Result y=sys.result();
    std::printf("F3R variant=R%d head=%s head_id=%d precision=%s N=%d frame=%d cutoff_A=%.12g list_edges=%d graph=%d\n",
                w.config.variant,o.head.c_str(),sys.head,o.precision.c_str(),f.n,o.frame,w.config.cutoff,sys.nl.edges,int(o.graph));
    y.print(f,o.mode=="eval");
    if (o.mode=="check") return check(sys,w,o,f,y)?0:2;
    if (o.moving()) return run(sys,f,o,timing)?0:2;
    return 0;
}

template<class Real> int dispatch(const Options& o,std::vector<Frame>& frames) {
    auto w=f3r::Weights::load(o.ckpt);
    if (o.mode=="forces") {
        System<Real> sys(w,o);
        predictions(sys,frames,o);
        return 0;
    }
    require(size_t(o.frame)<frames.size(),"frame out of range");
    Frame f=std::move(frames[o.frame]); frames.clear();
    if (o.moving() || o.mode=="check") require(periodic(f),"MD and check require three periodic axes");
    require(!o.moving() || f.n>1,"MD requires at least two atoms");
    if (o.contact) contact(f,w.config.cutoff,o.contact);
    Timing timing;
    if (!o.benchmark) return execute<Real>(o,w,f,timing);
    f3r::Weights other;
    if (!o.compare.empty()) other=f3r::Weights::load(o.compare);
    const auto build=fingerprint("/proc/self/exe"),a=fingerprint(o.ckpt),b=o.compare.empty()?0ULL:fingerprint(o.compare);
    int device,driver,runtime;
    cudaDeviceProp gpu;
    CUDA_CHECK_THROW(cudaGetDevice(&device));
    CUDA_CHECK_THROW(cudaGetDeviceProperties(&gpu,device));
    CUDA_CHECK_THROW(cudaDriverGetVersion(&driver)); CUDA_CHECK_THROW(cudaRuntimeGetVersion(&runtime));
    const char* order=o.compare.empty()?"A":"ABBABAAB";
    std::printf("compare order=%s build_id=%016llx A_id=%016llx B_id=%016llx xyz_id=%016llx device=%d sm=%d%d driver=%d runtime=%d gpu=\"%s\"\n",
                order,build,a,b,fingerprint(o.xyz),device,gpu.major,gpu.minor,driver,runtime,gpu.name);
    const int timed=o.steps-o.every;
    double seconds[2][2]={};
    int status=0;
    for (int i=0;order[i];++i) {
        bool side=order[i]=='B';
        timing=Timing{};
        std::printf("compare run=%d arm=%c\n",i+1,order[i]);
        status=std::max(status,execute<Real>(o,side?other:w,f,timing));
        seconds[i/4][side]+=timing.seconds;
        double rate=timed/timing.seconds;
        std::printf("nve_clock run=%d arm=%c build_id=%016llx ckpt_id=%016llx N=%d warm_steps=%d timed_steps=%d wall_s=%.12g steps_s=%.12g ns_day=%.12g ns_atom_step=%.12g total_forces=%d timed_forces=%d timed_graph_launches=%d timed_rebuilds=%d memory_samples=%d min_free_bytes=%zu total_bytes=%zu max_sampled_used_bytes=%zu\n",
                    i+1,order[i],build,side?b:a,f.n,o.every,timed,timing.seconds,rate,rate*.0864,1e9/(rate*f.n),
                    1+o.steps,timed,timing.launches,timing.builds,timing.samples,timing.min_free,timing.total,timing.total-timing.min_free);
        std::fflush(stdout);
    }
    if (!o.compare.empty()) std::printf("nve_ratio ABBA_B_over_A=%.9g BAAB_B_over_A=%.9g all_B_over_A=%.9g\n",
        seconds[0][1]/seconds[0][0],seconds[1][1]/seconds[1][0],(seconds[0][1]+seconds[1][1])/(seconds[0][0]+seconds[1][0]));
    return status;
}
} // namespace md

int main(int argc,char** argv) try {
    using namespace md;
    const Options o=options(argc,argv);
    std::vector<Frame> frames;
    std::string error;
    if (!load_extxyz_checked(o.xyz,frames,o.head,"teacher",1.,&error)) throw std::runtime_error(error);
    int status=o.precision=="fp64"?dispatch<double>(o,frames):dispatch<float>(o,frames);
    require(std::fflush(stdout)==0 && !std::ferror(stdout),"writing output");
    return status;
} catch (const std::exception& e) {
    std::fprintf(stderr,"loup_f3r_md: %s\n",e.what());
    return 1;
}
