// SPDX-License-Identifier: GPL-2.0-only
// Independent fixed-geometry property probes, not a throughput harness.
#include <climits>
#include <cub/block/block_reduce.cuh>
#include <cuda/functional>
#include "check.cuh"

int main(int argc, char** argv) try {
    using namespace md;
    require(argc==4,"usage: oracle_panel CHECKPOINT HEAD PANEL.xyz");
    Checkpoint ck;
    read_checkpoint(argv[1],argv[2],ck);
    std::vector<Frame> frames;
    std::string err;
    if (!read_extxyz_checked(argv[3],ck.vocab,argv[2],1.,false,frames,&err))
        throw std::runtime_error(err);
    require(!frames.empty(),"empty panel");
    upload_gaunt_tables(0,ck.cfg.extra_gaunt);
    Oracle<double> oracle(ck);
    std::puts("frame,atoms,Z,volume_A3,energy_eV,pressure_eV_A3,force_rms_eV_A");
    for (size_t j=0; j<frames.size(); ++j) {
        Frame& f=frames[j];
        require(f.n>0 && f.pbc[0] && f.pbc[1] && f.pbc[2],"expected nonempty periodic structure");
        const auto y=oracle.eval(f);
        const auto& s=y.stress;
        const double p=-(s[0]+s[1]+s[2])/3;
        const double ff=std::inner_product(y.force.begin(),y.force.end(),y.force.begin(),0.);
        const int z=std::all_of(f.Z.begin(),f.Z.end(),[&](int a){return a==f.Z[0];}) ? f.Z[0] : 0;
        std::printf("%zu,%d,%d,%.17g,%.17g,%.17g,%.17g\n",j,f.n,z,f.vol,y.E,p,std::sqrt(ff/y.force.size()));
    }
    return std::fflush(stdout)!=0 || std::ferror(stdout);
} catch (const std::exception& e) {
    std::fprintf(stderr,"oracle_panel: %s\n",e.what());
    return 1;
}
