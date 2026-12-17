// SPDX-License-Identifier: GPL-2.0-only
// Offline parameter interventions only. Do not remove the shared receiver,
// sender, radial, attention, count or output maps: that would mute other paths.
#include "loup_f3r/weights.hpp"
#include <cstdio>
#include <cstring>

namespace {
struct Path {
    int lo=-1, hi=-1, out=-1;  // unordered input degrees, output parity sector
    bool mute(const std::string& mode) const {
        if (mode=="joint_22") return lo==2 && hi==2;
        if (mode=="joint_except_22") return lo!=2 || hi!=2;
        if (mode=="mute_00") return hi==0;
        if (mode=="mute_02_22") return (lo==0 || lo==2) && hi==2;
        if (mode=="keep_low") return hi>2;
        if (mode=="keep_high") return hi<=2;
        if (mode=="keep_high_high") return lo<=2;
        if (mode=="keep_low_cross") return hi>2 || lo!=0 || hi==0;
        if (mode=="keep_low_nonscalar") return hi>2 || lo==0;
        if (mode=="keep_low_scalar_out") return hi>2 || out!=0;
        if (mode=="keep_scalar_out") return out!=0;
        f3r::detail::require(mode.size()==7 && mode.substr(0,5)=="keep_", "unknown intervention");
        return lo!=mode[5]-'0' || hi!=mode[6]-'0';
    }
};
}

int main(int argc, char** argv) try {
    using namespace f3r;
    using detail::require;
    require(argc==3,"usage: curve_mute ema-512.f3r empty-output-directory");
    const auto source=Weights::load(argv[1]);
    const auto& c=source.config;
    require(c.variant==6,"expected R6");
    Layout layout(c);
    // Mask entire ordered CG paths across all magnetic components and
    // latent channels. A scalar output means sector 0, not pseudoscalar 5.
    const auto& cg=detail::product();
    std::vector<Path> paths(cg.paths);
    for (int q=0;q<detail::components;++q) for (int i=cg.row[q];i<cg.row[q+1];++i) {
        auto t=cg.terms[i];
        int a=detail::sector(t.a)%5, b=detail::sector(t.b)%5;
        auto& p=paths[t.path];
        Path path{std::min(a,b),std::max(a,b),detail::sector(q)};
        require(p.lo==-1 || (p.lo==path.lo && p.hi==path.hi && p.out==path.out),"inconsistent CG path");
        p=path;
    }
    for (auto p:paths) require(p.lo>=0,"empty CG path");
    for (std::string mode:{"joint","dynamic","both","static","joint_22","joint_except_22",
                           "mute_00","mute_02_22","keep_00","keep_01","keep_11","keep_02","keep_12",
                           "keep_low","keep_high","keep_high_high","keep_low_cross","keep_low_nonscalar",
                           "keep_low_scalar_out","keep_scalar_out"}) {
        auto edited=source;
        int blocks=0,changed=0;
        for (auto& b:layout.blocks) {
            auto family=b.name.substr(b.name.rfind('.')+1);
            bool partial=mode!="joint" && mode!="dynamic" && mode!="both" && mode!="static";
            if (!(family==mode || (mode=="both" && (family=="joint" || family=="dynamic")) ||
                  (partial && family=="joint"))) continue;
            require(b.name.rfind("transport",0)==0 && b.cols==c.rank,"wrong transport layout");
            ++blocks;
            for (int row=0;row<b.rows;++row) {
                if (partial && !paths.at(row).mute(mode)) continue;
                for (int j=0;j<b.cols;++j) {
                    auto& value=edited.theta[b.offset+row*b.cols+j];
                    changed+=value!=0;
                    value=0;
                }
            }
        }
        require(blocks==(mode=="both"?6:3) && changed>0,"incomplete or inert intervention");
        auto file=std::string(argv[2])+"/"+mode+".f3r";
        require(!std::ifstream(file).good(),"refusing to overwrite output");
        edited.save(file);
        auto check=Weights::load(file);
        const auto& d=check.config;
        require(c.variant==d.variant && c.width==d.width && c.rank==d.rank && c.chemical==d.chemical &&
                c.cutoff==d.cutoff && c.species==d.species && c.heads==d.heads &&
                !std::memcmp(c.e0.data(),d.e0.data(),c.e0.size()*sizeof(double)) &&
                !std::memcmp(edited.theta.data(),check.theta.data(),layout.size*sizeof(double)),
                "checkpoint round trip changed weights or metadata");
        std::printf("%s %d\n",mode.c_str(),changed);
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
