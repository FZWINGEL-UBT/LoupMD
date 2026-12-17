#pragma once
#include "engine.cuh"
#include "couplings.hpp"
#include "../../tools/loup_f_gate1/common/extxyz_dataset.hpp"
#include <set>
#include <stdexcept>

namespace f3r::detail {
inline void require(bool ok,const char* why) { if (!ok) throw std::invalid_argument(why); }
struct Shape {
    int w[10], base[10], channel[10];
    int S=0,C=0,K=0,W=0,H=0,mode=0;
    int element=0,method=0,radial=0,order=0;
    double rc=0;
    __host__ __device__ int offset(int s,int m=0) const { return base[s]+m*w[s]; }
};
struct Local {
    int left[10],right[10],mix[10],gate,quad,cubic,quartic,energy=-1;
};
struct Edge {
    int sender[10]{},receiver[10]{},out[10]{};
    int radial,attention,stat,dynamic=-1,joint=-1,coord;
};
inline bool communicate(int block) { return block==1 || block==3 || block==4; }
struct Plan {
    Shape s;
    Local local[6]{};
    Edge edge[3]{};
    int count=0;
    explicit Plan(const Config& cfg, Layout* layout=nullptr) {
        require(cfg.variant>=1 && cfg.variant<=6,"expected R1..R6");
        require(std::isfinite(cfg.cutoff),"invalid cutoff");
        require(cfg.width[1]>=3,"chiral density requires three independent vectors");
        require(cfg.rank>=1 && cfg.rank<=128,"bad projection rank");
        require(cfg.chemical>=1 && cfg.chemical<=cfg.width[0],"chemical width must fit scalar sector");
        require(!cfg.species.empty() && cfg.species.size()<=89 && !cfg.heads.empty() && cfg.heads.size()<=256,"bad vocabulary size");
        std::set<int> numbers;
        for (auto z:cfg.species) {
            require(z>=1 && z<=89 && numbers.insert(z).second,"invalid or duplicate species (H..Ac)");
            require(cfg.cutoff>=1.8*loup_f_g1::kCovRad[z],"cutoff truncates shifted ZBL core");
        }
        std::set<std::string> names;
        for (const auto& h:cfg.heads) require(!h.empty() && h.size()<=255 && names.insert(h).second,"invalid or duplicate method");
        require(cfg.e0.size()==cfg.species.size()*cfg.heads.size(),"expected complete E0 table");
        for (double v:cfg.e0) require(std::isfinite(v),"non-finite E0");
        s.mode=cfg.variant; s.rc=cfg.cutoff;
        s.S=int(cfg.species.size()); s.C=cfg.chemical; s.K=cfg.rank;
        for (int l=0;l<10;++l) {
            int w=l<5 ? cfg.width[l] : s.K;
            require(w>=1 && w<=1024,"invalid irrep width");
            s.w[l]=w; s.base[l]=s.W; s.channel[l]=s.H;
            s.W+=w*(2*(l%5)+1); s.H+=w;
        }
        auto add=[&](std::string name,int r,int c) {
            int start=count;
            if (layout) layout->blocks.push_back({std::move(name),start,r,c});
            count+=r*c;
            return start;
        };
        int K=s.K;
        s.element=add("element",s.S,s.C);
        s.method=add("method",int(cfg.heads.size()),s.C);
        s.radial=add("density.radial",24,s.channel[5]);
        s.order=add("density.order",2,s.channel[5]);
        for (int t=0,b=0;t<6;++t) {
            auto& L=local[t];
            auto pre="local"+std::to_string(t+1)+".";
            for (int l=0;l<10;++l) {
                int w=s.w[l]; auto sec=pre+std::to_string(l)+".";
                L.left[l]=add(sec+"left",w,K);
                L.right[l]=add(sec+"right",w,K);
                L.mix[l]=add(sec+"mix",w+(l<5?w:0)+3*K,w);
            }
            L.gate=add(pre+"gate",s.w[0],s.H);
            L.quad=add(pre+"quad",product().paths,K);
            L.cubic=add(pre+"cubic",product().paths,K);
            L.quartic=add(pre+"quartic",product().paths,K);
            if (t==1 || t==3 || t==5) L.energy=add(pre+"energy",int(cfg.heads.size()),s.H);
            if (s.mode==1 || !communicate(t)) continue;
            auto& E=edge[b++];
            pre="transport"+std::to_string(b)+".";
            int sectors=s.mode==2 ? 1 : 10;
            for (int l=0;l<sectors;++l) {
                auto sec=pre+std::to_string(l)+".";
                E.sender[l]=add(sec+"sender",s.w[l],K);
                if (s.mode>=5 || (s.mode==4 && l<=1)) E.receiver[l]=add(sec+"receiver",s.w[l],K);
                E.out[l]=add(sec+"out",2*K,s.w[l]);
            }
            E.radial=add(pre+"radial",24,K);
            E.attention=add(pre+"attention",2,K);
            E.stat=add(pre+"static",s.mode==2 ? 1 : transport().paths,K);
            if (s.mode==4 || s.mode==6) E.dynamic=add(pre+"dynamic",transport().paths,K);
            if (s.mode>=5) E.joint=add(pre+"joint",product().paths,K);
            E.coord=add(pre+"coord",1,s.w[0]);
        }
        if (layout) layout->size=count;
    }
};
} // namespace f3r::detail
