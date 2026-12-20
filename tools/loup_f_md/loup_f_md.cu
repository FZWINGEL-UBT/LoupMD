// SPDX-License-Identifier: GPL-2.0-only
// Standalone trained Loup-F evaluator. Never installed into libloupmd.
#include <climits>
#include <cub/block/block_reduce.cuh>
#include <cuda/functional>
#include <fstream>
#include <set>
#include "check.cuh"

namespace md {
// Same file fingerprint as src/engine.cu::fnv1a_file. An identity tag for
// repeated builds, not a cryptographic checksum. Never in the timed region.
static unsigned long long file_id(const std::string& path) {
    std::ifstream in(path,std::ios::binary);
    require(in.is_open(),"cannot fingerprint "+path);
    unsigned long long hash=1469598103934665603ULL;
    char buf[65536];
    while (in.read(buf,sizeof(buf)) || in.gcount()) {
        for (std::streamsize i=0;i<in.gcount();++i)
            hash=(hash^static_cast<unsigned char>(buf[i]))*1099511628211ULL;
    }
    require(in.eof() && !in.bad(),"error fingerprinting "+path);
    return hash;
}

static std::vector<int> species(const Frame& f,const Checkpoint& ck) {
    std::vector<int> ids;
    ids.reserve(f.n);
    for (int z:f.Z) {
        int sp=ck.vocab.z_to_sp[z];
        require(sp>=0,"unknown species Z="+std::to_string(z));
        ids.push_back(sp);
    }
    return ids;
}

// Only one live System across checkpoints: force kernels read device
// constants. Destroy the graph, stream, model and neighbor list on return,
// even for consecutive runs of the same arm.
static int evaluate(const Options& o,const std::string& model_path,const Checkpoint& ck,Frame& f,
                    double close,NveTiming* timing=nullptr) {
    if (close) contact(f,std::max(ck.cfg.rc1,ck.cfg.rc2),close);
    const char* path = ck.cfg.f4 ? "Cavity" : !ck.cfg.p_dim ? "local" : ck.cfg.field_energy() ? "P14-field" :
                       ck.cfg.radial_bank() ? "radial" : "P14-SIMT8";
    std::printf("%s EMA %s head=%s regime=%d S=%d N=%d frame=%d rc1=%.7g rc2=%.7g scale=%.9g ZBL=%d analytic %s FP32 graph=%d refine=%d ordered=%d\n",
        ck.cfg.checkpoint_magic(),model_path.c_str(),o.head.c_str(),ck.cfg.s1_regime,ck.cfg.S,f.n,
        o.frame,ck.cfg.rc1,ck.cfg.rc2,ck.cfg.scale,ck.cfg.zbl_on,path,int(o.graph),ck.cfg.refine,ck.cfg.ordered);
    std::printf("[S1] Site joint=%d\n",ck.cfg.site_joint);
    std::printf("[S1] Angular transport=%d\n",ck.cfg.angular_transport);
    std::printf("[S1] ACE backbone=%d\n",ck.cfg.ace_backbone);
    std::printf("[S1] ACE high=%d\n",ck.cfg.ace_high);
    if (ck.cfg.mirap_s) std::puts("[S1] MIRAP-S=1");
    if (ck.cfg.mirap_m) std::puts("[S1] MIRAP-M=1");
    if (ck.cfg.facto_s) std::puts("[S1] FACTO-S=1 reconstruction");
    if (ck.cfg.f4) std::printf("[S1] F4=Cavity-v3 variant=%c\n",'A'+ck.cfg.f4-1);
    std::printf("[S2] Bond joint=%d\n",ck.cfg.bond_joint);
    std::printf("[S2] Scalar joint=%d\n",ck.cfg.scalar_joint);
    System system(ck,f,o);
    Result y=system.result();
    std::printf("E_eV=%.15g stress_eV_A3[xx yy zz xy xz yz]",y.E);
    for (double s:y.stress) std::printf(" %.12g",s);
    std::puts("");
    if (o.mode=="check") return check(ck,std::move(f),o,y) ? 0 : 2;
    if (o.mode!="eval") return system.run(f,o,timing) ? 0 : 2;
    for (int i=0;i<f.n;++i) std::printf("force_eV_A %d %s %.12g %.12g %.12g\n",i,kSym[f.Z[i]],y.force[3*i],y.force[3*i+1],y.force[3*i+2]);
    return 0;
}

static int compare_nve(const Options& o,const std::string& other,const Checkpoint& a,Frame& f) {
    Checkpoint b;
    const int head_a=f.head_id, head_b=read_checkpoint(other,o.head,b);
    auto other_species=species(f,b);
    const auto build=file_id("/proc/self/exe"), id_a=file_id(o.ckpt), id_b=file_id(other);
    int device,driver,runtime;
    cudaDeviceProp gpu;
    CUDA_CHECK_THROW(cudaGetDevice(&device));
    CUDA_CHECK_THROW(cudaGetDeviceProperties(&gpu,device));
    CUDA_CHECK_THROW(cudaDriverGetVersion(&driver));
    CUDA_CHECK_THROW(cudaRuntimeGetVersion(&runtime));
    constexpr char order[]="ABBABAAB";
    const int timed=o.steps-o.every;
    std::printf("compare order=%s build_id=%016llx A_id=%016llx B_id=%016llx xyz_id=%016llx "
                "device=%d sm=%d%d driver=%d runtime=%d gpu=\"%s\"\n",
                order,build,id_a,id_b,file_id(o.xyz),device,gpu.major,gpu.minor,driver,runtime,gpu.name);
    std::printf("compare head=%s frame=%d N=%d seed=%d temp_K=%.12g dt_fs=%.12g skin_A=%.12g "
                "integrator=%s graph=%d steps=%d warm_steps=%d timed_steps=%d\n",
                o.head.c_str(),o.frame,f.n,o.seed,o.temp,o.dt,o.skin,
                o.multistep?o.multistep->name:o.integrator->name,int(o.graph),o.steps,o.every,timed);
    double seconds[2][2]={};
    int status=0;
    for (int i=0;order[i];++i) {
        const bool side_b=order[i]=='B';
        if (i && order[i]!=order[i-1]) f.sp.swap(other_species);
        f.head_id=side_b ? head_b : head_a;
        std::printf("compare run=%d arm=%c head_id=%d\n",i+1,order[i],f.head_id);
        NveTiming t;
        // A failed conservation gate must not silently truncate the mirror.
        status=std::max(status,evaluate(o,side_b?other:o.ckpt,side_b?b:a,f,0,&t));
        seconds[i/4][side_b]+=t.seconds;
        const double rate=timed/t.seconds;
        std::printf("nve_clock run=%d arm=%c build_id=%016llx ckpt_id=%016llx N=%d warm_steps=%d timed_steps=%d "
                    "wall_s=%.9g steps_s=%.9g ns_day=%.9g ns_atom_step=%.9g total_forces=%lld timed_forces=%lld "
                    "timed_graph_launches=%lld timed_rebuilds=%d memory_samples=%d min_free_bytes=%zu "
                    "total_bytes=%zu max_sampled_used_bytes=%zu\n",
                    i+1,order[i],build,side_b?id_b:id_a,f.n,o.every,timed,t.seconds,rate,rate*o.dt*0.0864,
                    1e9/(rate*f.n),t.total_forces,t.timed_forces,t.graph_launches,t.rebuilds,t.samples,
                    t.min_free,t.total,t.total-t.min_free);
        std::fflush(stdout);
    }
    std::printf("nve_ratio ABBA_B_over_A=%.9g BAAB_B_over_A=%.9g all_B_over_A=%.9g\n",
                seconds[0][1]/seconds[0][0],seconds[1][1]/seconds[1][0],
                (seconds[0][1]+seconds[1][1])/(seconds[0][0]+seconds[1][0]));
    return status;
}
} // namespace md

int main(int argc,char** argv) try {
    using namespace md;
    Options o;
    std::string compare;
    double close=0;
    std::set<std::string> seen;
    for (int i=1;i<argc;++i) {
        std::string flag=argv[i];
        if (flag=="--help") {
            std::puts("loup_f_md --ckpt MODEL.loupf --head NAME --xyz FILE [--frame 0] [--mode eval|check|nve|heat]\n"
                      "  eval prints full energy, stress and forces. check compares EMA with Gate 1 FP64 + ZBL/E0 and finite differences.\n"
                      "  check: [--contact 0.8] perturb the nearest pair of the input cell (angstrom).\n"
                      "  nve/heat: [--steps N (default 10 ps)] [--dt-fs 1] [--temp 300] [--seed 42] [--every 250]\n"
                      "  nve/heat: [--trajectory NEW.xyz] write unwrapped ExtXYZ at reports; not with --compare-ckpt.\n"
                      "  nve only: [--integrator verlet|2mn|4mn|ma4|vefrl|hfg4|hy4|hm4|lob4|sy4|sy6] default verlet; 2mn/4mn use 2/5 fresh forces per step.\n"
                      "  Experimental hfg4: 3 fresh forces per step; reversible, non-symplectic.\n"
                      "  Experimental hy4: 1 HFG4 startup step then 2 fresh forces per step; requires 1 fs.\n"
                      "  Experimental hm4: 3 HY4 starter steps then a symmetric two-force recurrence; requires 1 fs.\n"
                      "  Experimental lob4: one extra jerk probe then 3 fresh forces per step; requires 1 fs.\n"
                      "  Experimental ma4 (asymmetric) and vefrl (symmetric): 4 fresh forces per step.\n"
                      "  Experimental sy4/sy6: 3/5 steps of 4mn then 1 new force per step. sy6 requires 1 fs.\n"
                      "  Only verlet runs the Verlet gate.\n"
                      "  nve only: [--compare-ckpt MODEL.loupf] mirrored ABBA BAAB wall timing; requires --steps >= 2*--every.\n"
                      "  heat: [--end-temp 5000] [--damp-fs 100] Langevin ramp. [--hold-steps N] then [--cool-steps N]\n"
                      "  append a hold at end temperature and a return ramp to the initial target. All: [--skin 0.5] [--no-graph]");
            return 0;
        }
        require(seen.insert(flag).second,"duplicate option: "+flag);
        if (flag=="--no-graph") { o.graph=false; continue; }
        require(++i<argc,"missing value: "+flag);
        std::string v=argv[i];
        auto integer=[&](int lo) { int n; require(parse_strict_int(v,n) && n>=lo && n<INT_MAX,"invalid "+flag); return n; };
        auto positive=[&]() { double d; require(parse_strict_double(v,d) && d>0,"invalid "+flag); return d; };
        if (flag=="--ckpt") o.ckpt=v;
        else if (flag=="--compare-ckpt") {
            require(!v.empty(),"empty --compare-ckpt");
            compare=v;
        }
        else if (flag=="--xyz") o.xyz=v;
        else if (flag=="--head") o.head=v;
        else if (flag=="--mode") o.mode=v;
        else if (flag=="--integrator") {
            if (v==verlet.name) o.integrator=&verlet;
            else if (v==two_mn.name) o.integrator=&two_mn;
            else if (v==hfg4.name) o.integrator=&hfg4;
            else if (v==hy4.name) o.integrator=&hy4;
            else if (v==lob4.name) o.integrator=&lob4;
            else if (v==four_mn.name) o.integrator=&four_mn;
            else if (v==ma4.name) o.integrator=&ma4;
            else if (v==vefrl.name) o.integrator=&vefrl;
            else if (v==sy4.name) o.multistep=&sy4;
            else if (v==hm4.name) o.multistep=&hm4;
            else if (v==sy6.name) o.multistep=&sy6;
            else throw std::runtime_error("--integrator must be verlet, 2mn, 4mn, ma4, vefrl, hfg4, hy4, hm4, lob4, sy4 or sy6");
        }
        else if (flag=="--frame") o.frame=integer(0);
        else if (flag=="--steps") o.steps=integer(1);
        else if (flag=="--hold-steps") o.hold=integer(1);
        else if (flag=="--cool-steps") o.cool=integer(1);
        else if (flag=="--trajectory") {
            require(!v.empty(),"empty --trajectory");
            o.trajectory=v;
        }
        else if (flag=="--every") o.every=integer(1);
        else if (flag=="--seed") o.seed=integer(0);
        else if (flag=="--skin") o.skin=positive();
        else if (flag=="--dt-fs") o.dt=positive();
        else if (flag=="--temp") o.temp=positive();
        else if (flag=="--end-temp") o.end=positive();
        else if (flag=="--damp-fs") o.damp=positive();
        else if (flag=="--contact") close=positive();
        else throw std::runtime_error("unknown option: "+flag);
    }
    require(!o.ckpt.empty() && !o.xyz.empty() && !o.head.empty(),"--ckpt, --xyz and --head required (see --help)");
    const bool run=o.mode=="nve" || o.mode=="heat";
    require(run || o.mode=="eval" || o.mode=="check","invalid --mode");
    require(o.dt<=1 && 10000/o.dt<INT_MAX,"require dt in (0,1] fs and 10 ps representable");
    require(o.mode=="check" || !close,"--contact requires check mode");
    require(o.mode=="nve" || !seen.count("--integrator"),"--integrator requires nve mode");
    if (!compare.empty()) {
        require(o.mode=="nve","--compare-ckpt requires nve mode");
        require(o.trajectory.empty(),"--trajectory is not supported with --compare-ckpt");
        require(o.steps>=2LL*o.every,"--compare-ckpt requires explicit --steps >= 2*--every");
    }
    require(o.multistep!=&sy6 || o.dt==1,"sy6 requires --dt-fs 1");
    require(o.multistep!=&hm4 || o.dt==1,"hm4 requires --dt-fs 1");
    require(o.integrator!=&hy4 || o.dt==1,"hy4 requires --dt-fs 1");
    require(o.integrator!=&lob4 || o.dt==1,"lob4 requires --dt-fs 1");
    require(run || o.trajectory.empty(),"--trajectory requires nve or heat mode");
    require(o.mode=="heat" || (!seen.count("--end-temp") && !seen.count("--damp-fs") && !o.hold && !o.cool),
            "heating settings require heat mode");
    require(!o.cool || o.end>o.temp,"--cool-steps requires --end-temp above --temp");
    if (!run) for (auto flag:{"--steps","--every","--dt-fs","--temp","--seed"})
        require(!seen.count(flag),std::string(flag)+" requires MD mode");
    Checkpoint ck;
    int head=read_checkpoint(o.ckpt,o.head,ck);
    auto frames=load_extxyz(o.xyz,o.head);
    require(o.frame<int(frames.size()),"frame out of range");
    Frame f=std::move(frames[o.frame]); frames.clear();
    f.head_id=head;
    f.sp=species(f,ck);
    if (!compare.empty()) return compare_nve(o,compare,ck,f);
    return evaluate(o,o.ckpt,ck,f,close);
} catch (const std::exception& e) {
    std::fprintf(stderr,"loup_f_md: %s\n",e.what());
    return 1;
}
