// SPDX-License-Identifier: GPL-2.0-only
// Standalone trained Loup-F evaluator. Never installed into libloupmd.
#include <climits>
#include <cub/block/block_reduce.cuh>
#include <cuda/functional>
#include <set>
#include "check.cuh"

int main(int argc,char** argv) try {
    using namespace md;
    Options o;
    double close=0;
    std::set<std::string> seen;
    for (int i=1;i<argc;++i) {
        std::string flag=argv[i];
        if (flag=="--help") {
            std::puts("loup_f_md --ckpt MODEL.loupf --head NAME --xyz FILE [--frame 0] [--mode eval|check|nve|heat]\n"
                      "  eval prints full energy, stress and forces. check compares EMA with Gate 1 FP64 + ZBL/E0 and finite differences.\n"
                      "  check: [--contact 0.8] perturb the nearest pair of the input cell (angstrom).\n"
                      "  nve/heat: [--steps N (default 10 ps)] [--dt-fs 1] [--temp 300] [--seed 42] [--every 250]\n"
                      "  nve only: [--integrator verlet|2mn|4mn|sy4] default verlet; 2mn/4mn use 2/5 fresh forces per step.\n"
                      "  Experimental sy4: 3 steps of 4mn then 1 new force per step. Only verlet runs the Verlet gate.\n"
                      "  heat: [--end-temp 5000] [--damp-fs 100] Langevin heating ramp. All: [--skin 0.5] [--no-graph]");
            return 0;
        }
        require(seen.insert(flag).second,"duplicate option: "+flag);
        if (flag=="--no-graph") { o.graph=false; continue; }
        require(++i<argc,"missing value: "+flag);
        std::string v=argv[i];
        auto integer=[&](int lo) { int n; require(parse_strict_int(v,n) && n>=lo && n<INT_MAX,"invalid "+flag); return n; };
        auto positive=[&]() { double d; require(parse_strict_double(v,d) && d>0,"invalid "+flag); return d; };
        if (flag=="--ckpt") o.ckpt=v;
        else if (flag=="--xyz") o.xyz=v;
        else if (flag=="--head") o.head=v;
        else if (flag=="--mode") o.mode=v;
        else if (flag=="--integrator") {
            if (v==verlet.name) o.integrator=&verlet;
            else if (v==two_mn.name) o.integrator=&two_mn;
            else if (v==four_mn.name) o.integrator=&four_mn;
            else if (v=="sy4") o.sy4=true;
            else throw std::runtime_error("--integrator must be verlet, 2mn, 4mn or sy4");
        }
        else if (flag=="--frame") o.frame=integer(0);
        else if (flag=="--steps") o.steps=integer(1);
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
    require(o.mode=="heat" || (!seen.count("--end-temp") && !seen.count("--damp-fs")),"heating settings require heat mode");
    if (!run) for (auto flag:{"--steps","--every","--dt-fs","--temp","--seed"})
        require(!seen.count(flag),std::string(flag)+" requires MD mode");
    Checkpoint ck;
    int head=read_checkpoint(o.ckpt,o.head,ck);
    auto frames=load_extxyz(o.xyz,o.head);
    require(o.frame<int(frames.size()),"frame out of range");
    Frame f=std::move(frames[o.frame]); frames.clear();
    f.head_id=head;
    for (int z:f.Z) {
        int sp=ck.vocab.z_to_sp[z];
        require(sp>=0,"unknown species Z="+std::to_string(z));
        f.sp.push_back(sp);
    }
    if (close) contact(f,std::max(ck.cfg.rc1,ck.cfg.rc2),close);
    const char* path = !ck.cfg.p_dim ? "local" : ck.cfg.radial_bank() ? "radial" : "P14-SIMT8";
    std::printf("%s EMA %s head=%s regime=%d S=%d N=%d frame=%d rc1=%.7g rc2=%.7g scale=%.9g ZBL=%d analytic %s FP32 graph=%d refine=%d ordered=%d\n",
        ck.cfg.checkpoint_magic(),o.ckpt.c_str(),o.head.c_str(),ck.cfg.s1_regime,ck.cfg.S,f.n,
        o.frame,ck.cfg.rc1,ck.cfg.rc2,ck.cfg.scale,ck.cfg.zbl_on,path,int(o.graph),ck.cfg.refine,ck.cfg.ordered);
    System system(ck,f,o);
    Result y=system.result();
    std::printf("E_eV=%.15g stress_eV_A3[xx yy zz xy xz yz]",y.E);
    for (double s:y.stress) std::printf(" %.12g",s);
    std::puts("");
    if (o.mode=="check") return check(ck,std::move(f),o,y) ? 0 : 2;
    if (run) return system.run(f,o) ? 0 : 2;
    for (int i=0;i<f.n;++i) std::printf("force_eV_A %d %s %.12g %.12g %.12g\n",i,kSym[f.Z[i]],y.force[3*i],y.force[3*i+1],y.force[3*i+2]);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"loup_f_md: %s\n",e.what());
    return 1;
}
