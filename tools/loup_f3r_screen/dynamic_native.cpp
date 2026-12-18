// SPDX-License-Identifier: GPL-2.0-only
// CPU only: parse the separate OMat trajectory release exactly as a V42
// --load-ckpt fit would. No new species or heads may be created here.
#include "common/extxyz_dataset.hpp"
#include <iostream>
#include <sstream>

using namespace loup_f_g1;

int main(int argc,char** argv) {
    if (argc!=3) return 2;
    Vocab vocab;
    std::istringstream species(argv[2]);
    int z;
    while (species>>z) vocab.get_or_add_z(z);
    vocab.get_or_add_head("matpes",1.);
    vocab.get_or_add_head("omat24",1.);
    if (vocab.S!=83) return 3;
    std::string err;
    std::vector<Frame> frames;
    if (!read_extxyz_checked(argv[1],vocab,"omat24",1.,false,frames,&err,4)) {
        std::cerr<<err<<'\n';
        return 4;
    }
    if (vocab.S!=83 || vocab.n_heads!=2 || frames.empty()) return 5;
    for (size_t i=0;i<frames.size();++i) {
        const auto& f=frames[i];
        if (f.head_id!=1 || f.head_name!="omat24" || !f.has_E || !f.has_F || !f.has_S ||
            !std::isfinite(f.vol) || f.vol<=1e-9 || !std::isfinite(float(f.weight)) ||
            float(f.weight)<=0 || f.n<2 || f.n>120) {
            std::cerr<<"Wrong head, label mask, size or weight at frame "<<i<<'\n';
            return 6;
        }
        int low=0,high=0;
        double peak2=0;
        for (int j=0;j<f.n;++j) {
            if (vocab.sp_z[f.sp[j]]!=f.Z[j]) return 7;
            const double* v=&f.F[3*j];
            const double f2=v[0]*v[0]+v[1]*v[1]+v[2]*v[2];
            low+=f2<.25; high+=f2>=25.; peak2=std::max(peak2,f2);
        }
        std::printf("%zu,%d,%d,%d,%.17g,%.17g\n",i,f.n,low,high,std::sqrt(peak2),f.weight);
    }
    return std::ferror(stdout)!=0;
}
