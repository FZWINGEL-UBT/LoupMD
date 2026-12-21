// SPDX-License-Identifier: GPL-2.0-only
#pragma once
#include "ace_checks.cuh"
#include "f4_oracle.cuh"

namespace f4qa {
namespace ref=f4_oracle;
inline int variant(const Probe& p) {return p.ck.cfg.f4;}
inline ref::Layout layout(const Probe& p) {return {variant(p),p.ck.cfg.S,p.ck.cfg.n_heads};}
inline Checkpoint load(const char* path) {
    Checkpoint ck;
    std::string err;
    if (!LoupFModel<double>::read_ckpt_file(path,ck,&err)) throw std::runtime_error(err);
    const auto& c=ck.cfg;
    require(c.f4>=1 && c.f4<=8 && c.zbl_on==4 && c.rc1==6 && c.n_heads>0 &&
            c.off.total==ref::Layout(c.f4,c.S,c.n_heads).total && int(ck.dE.size())==c.off.total,
            "expected V49 checkpoint with complete EMA");
    for (double v:ck.dE) magnitude(v);
    return ck;
}
inline Frame cluster(std::vector<int> z,Values pos) {
    Frame f;
    f.n=int(z.size());f.Z=std::move(z);f.pos=std::move(pos);
    f.cell[0]=f.cell[4]=f.cell[8]=24.;
    return f;
}
inline void prepare(Probe& p,Frame& f,int head) {
    const auto& v=p.ck.vocab;
    f.head_id=head;f.head_name=v.head_names.at(head);
    f.sp.resize(f.n);
    for (int i=0;i<f.n;++i) {
        f.sp[i]=v.z_to_sp[f.Z[i]];
        require(f.sp[i]>=0,"missing atom Z="+std::to_string(f.Z[i]));
    }
    f.has_E=f.has_F=f.has_S=true;f.weight=1;f.F.assign(3*f.n,0.);
    p.geometry(f);
}
inline ref::Result reference(const Probe& p,const Frame& f) {
    return ref::evaluate(f,layout(p),p.ck.dE.data(),ref::Direction(f.n));
}
// Only valid after a forward-only pass; force reduction reuses the arena.
inline double activation(const Probe& p,bool post,int atom,int k) {
    auto t=p.model.cavity.primal_tape();
    require(!post || variant(p)!=1,"A has no message tape");
    return download((post?t.y:t.x)+128*atom+k,1)[0];
}
inline double peak_abs(const Values& y) {
    double n=0;
    for (double v:y) n=std::max(n,magnitude(v));
    return n;
}
// The atom features and both directions of every active packet are checked
// separately. An inactive learned readout cannot make bad edge algebra pass.
inline void trace(const Probe& p,const Frame& f,const ref::Result& z) {
    auto t=p.model.cavity.primal_tape();
    const auto d=layout(p);
    auto fields=[&](const double* ptr,auto member) {
        int width=int((z.site.front().*member).size());
        auto a=download(ptr,f.n*width);
        double peak=0;
        for (int i=0;i<f.n;++i) for (int k=0;k<width;++k)
            peak=std::max(peak,magnitude((z.site[i].*member)[k].v-a[i*width+k]));
        return peak;
    };
    double x=fields(t.x,&ref::Site::x),h=fields(t.h,&ref::Site::h),last=fields(t.z,&ref::Site::z);
    double y=d.bridge?fields(t.y,&ref::Site::y):0;
    const int ne=p.batch.E1;
    const auto& csr=f.csr1;
    require(ne==int(csr.col.size()),"unexpected single-frame edge count");
    auto fetch=[](const double* ptr,int count){return count?download(ptr,count):Values{};};
    Values packets=fetch(t.packet,d.bridge?ne*8:0),ridge=fetch(t.ridge,d.regression?ne*17:0);
    int nk=d.variant==8?136:36,stride=d.variant==8?233:161;
    Values K=fetch(t.K,d.regression?nk*f.n:0),solve=fetch(t.solve,d.regression?stride*f.n:0);
    double packet=0,score=0,gram=0,norm=0;
    int pairs=0;
    for (int i=0;i<f.n;++i) {
        const auto& s=z.site[i];
        if (d.regression) {
            for (int k=0;k<nk;++k) gram=std::max(gram,magnitude(s.K[k].v-K[i*nk+k]));
            for (int k=0;k<8;++k) norm=std::max(norm,magnitude(s.invD[k].v-solve[(i+1)*stride-8+k]));
        }
        require(csr.row[i+1]-csr.row[i]==int(s.edges.size()),"host enumeration differs from production topology");
        for (const auto& bond:s.edges) {
            int j=csr.row[i];
            for (;j<csr.row[i+1];++j) if (csr.col[j]==bond.j &&
                std::abs(csr.dx[j]-bond.r.v*bond.n[0].v)<1e-11 &&
                std::abs(csr.dy[j]-bond.r.v*bond.n[1].v)<1e-11 &&
                std::abs(csr.dz[j]-bond.r.v*bond.n[2].v)<1e-11) break;
            require(j<csr.row[i+1],"missing periodic image");
            if (d.bridge && bond.r.v<4.2) {
                ++pairs;
                for (int k=0;k<8;++k) packet=std::max(packet,magnitude(bond.packet[k].v-packets[8*j+k]));
            }
            if (d.regression) {
                score=std::max(score,magnitude(bond.rho[0].v-ridge[17*j]));
                for (int k=0;k<8;++k) score=std::max({score,magnitude(bond.contrast[k].v-ridge[17*j+k+1]),
                    magnitude(ref::value(bond,k).v-ridge[17*j+k+9])});
            }
        }
    }
    std::printf("trace edges=%d packets=%d x=%.12g h=%.12g y=%.12g z=%.12g packet=%.12g ridge=%.12g K=%.12g invD=%.12g",
                ne,pairs,x,h,y,last,packet,score,gram,norm);
    gate(std::max({x,h,y,last,packet,score,gram,norm})<1e-11);
}
inline Prediction check_frame(Probe& p,Frame& f,int head,bool all=true) {
    prepare(p,f,head);
    auto y=p.predict();
    p.model.eval_primal(p.batch,p.model.d_P,false);
    auto unseeded=download(p.model.d_E,1)[0];
    auto d=layout(p);
    int strongest=0;
    for (int i=1;i<3*f.n;++i) if (magnitude(y.f[i])>magnitude(y.f[strongest])) strongest=i;
    double de=0,dc=0,df=0,dw=0,cf=0,cw=0;
    for (int m=0;m<std::max(6,all?3*f.n:1);++m) {
        ref::Direction u(f.n);
        int i=all?m:strongest;
        if (i<3*f.n) u.displacement[i]=1;
        if (m<6) u.strain[3*ab[m][0]+ab[m][1]]=1;
        auto z=ref::evaluate(f,d,p.ck.dE.data(),u);
        if (!m) {
            de=std::max(magnitude(z.energy.v-y.e),magnitude(z.energy.v-unseeded));
            dc=magnitude(z.core.v-f.E_zbl)/std::max(1.,std::abs(z.core.v));
            trace(p,f,z);
        }
        if (i<3*f.n) {
            df=std::max(df,magnitude(z.energy.f+y.f[i]));
            cf=std::max(cf,magnitude(z.core.f+f.F_zbl[i])/std::max(1.,std::abs(z.core.f)));
        }
        if (m<6) {
            dw=std::max(dw,magnitude(z.energy.w-y.w[m]));
            cw=std::max(cw,magnitude(z.core.w-f.W_zbl[m])/std::max(1.,std::abs(z.core.w)));
        }
    }
    std::printf("oracle n=%d head=%d cartesian=%d E=%.12g F=%.12g W=%.12g core_E=%.12g core_F=%.12g core_W=%.12g",
                f.n,head,all?3*f.n:1,de,df,dw,dc,cf,cw);
    gate(std::max({de,df,dw,dc,cf,cw})<1e-11);
    return y;
}
} // namespace f4qa
