// SPDX-License-Identifier: GPL-2.0-only
// Wu et al., arXiv:2612.16718, S1H Eq. S29 and Table S1. Independent
// loss oracle on physical labels; no trainer reduction or derivative helpers.
#include "ace_checks.cuh"

namespace {
using Frames=std::vector<Frame>;
using Model=LoupFModel<double>;
struct Recipe {
    const char* name;
    bool robust,per_atom,global;
    V3 weights;
    int sites;
};
// O and A change SOAP, not the C objective. X changes SOAP, not P.
constexpr V3 legacy={1,20,100},paper={20,20,5};
constexpr Recipe arms[]={
    {"C",false,false,false,legacy,12}, {"W",false,false,false,paper,12},
    {"R",true,false,false,legacy,12}, {"N",false,true,true,legacy,0},
    {"P",true,true,true,paper,0}
};
constexpr Recipe additional[]={
    {"frame",false,false,false,legacy,0}, {"frame_abs",true,false,false,paper,0},
    {"frame_W",false,true,false,paper,12}, {"frame_abs_W",true,true,false,paper,12},
    {"atoms_S",false,false,true,paper,0}, {"atoms_abs_S",true,false,true,paper,0}
};
struct Fields3 { Values e,f,w; };
struct Answer {double loss; Fields3 seed;};

std::vector<const Frame*> pointers(const Frames& fs) {
    std::vector<const Frame*> ptr;
    for (const auto& f:fs) ptr.push_back(&f);
    return ptr;
}
std::array<int,3> counts(const Frames& fs) {
    std::array<int,3> n{};
    for (const auto& f:fs) {
        n[0]+=f.has_E; n[1]+=f.has_F?f.n:0; n[2]+=f.has_S && f.vol>1e-9;
    }
    return n;
}

// Reference works in total physical units (including frozen baselines).
// Paper virial is -dE/dstrain, whereas stored ASE stress is +dE/dstrain/V.
// Form both operands in paper convention, including the off-diagonal signs.
double reference(const Frames& fs,const Fields3& y,const Recipe& r) {
    V3 sum{};
    const auto n=counts(fs);
    auto penalty=[&](double v){return r.robust?std::abs(v):v*v;};
    int atom=0;
    for (size_t j=0;j<fs.size();++j) {
        const auto& f=fs[j];
        if (f.has_E) sum[0]+=f.weight*penalty((y.e[j]-f.E)/f.n);
        if (f.has_F) {
            double force=0;
            for (int i=0;i<f.n;++i) {
                int k=3*(atom+i),l=3*i;
                double norm=std::hypot(y.f[k]-f.F[l],y.f[k+1]-f.F[l+1],y.f[k+2]-f.F[l+2]);
                force+=r.robust?norm:norm*norm/3;
            }
            sum[1]+=f.weight*force/(r.global?1:(r.sites?r.sites:f.n));
        }
        if (f.has_S && f.vol>1e-9) {
            double stress=0;
            for (int k=0;k<6;++k) {
                double predicted=-y.w[6*j+k];
                double label=-f.vol*f.S[3*ab[k][0]+ab[k][1]];
                stress+=penalty((predicted-label)/(r.per_atom?f.n:f.vol));
            }
            sum[2]+=f.weight*stress/6;
        }
        atom+=f.n;
    }
    // Native accumulation is a sum per batch. For the global objective it
    // is B times the labelled mean, not a division by total frame weight.
    if (r.global) for (int i=0;i<3;++i) sum[i]=n[i]?sum[i]*fs.size()/n[i]:0;
    return inner(sum,r.weights);
}

void configure(Model& m,const Recipe& r) {
    m.objective={r.robust,r.per_atom,r.global};
    m.force_sites=r.sites;
}
void check_counts(const Frames& fs,const DevBatch<double>& b) {
    auto label=download(b.labels(),3);
    require(std::equal(label.begin(),label.end(),counts(fs).begin()),"stale or weighted label counts");
}
Answer direct(Probe& p,const Frames& fs,const Fields3& y,const Recipe& r) {
    auto& b=p.batch;
    auto& m=p.model;
    configure(m,r);
    b.upload(pointers(fs),p.ck.vocab);
    check_counts(fs,b);
    m.ensure_scratch(b.B,b.N);
    upload(m.d_E,y.e.data(),y.e.size());upload(m.d_F,y.f.data(),y.f.size());upload(m.d_W6,y.w.data(),y.w.size());
    LFG1_CUDA_CHECK(cudaMemset(m.d_loss,0,sizeof(double)));
    k_g1_loss_and_seeds<double><<<(b.N+127)/128,128>>>(b.B,b.N,r.weights[0],r.weights[1],r.weights[2],
        b.fr_n,b.fr_hasE,b.fr_hasF,b.fr_hasS,b.fr_w,b.fr_vol,m.d_E,b.fr_Eref,m.d_W6,b.fr_Sref,
        b.atom_fr,m.d_F,b.at_Fref,m.d_loss,m.d_hatEd,m.d_u_at,m.d_U_fr,m.force_sites,0.,0.,
        b.fr_hd,-1,0.,m.objective,b.labels());
    auto hat=download(m.d_hatEd,b.B);
    Answer result{download(m.d_loss,1)[0],{{},download(m.d_u_at,3*b.N),download(m.d_U_fr,6*b.B)}};
    for (auto h:hat) {require(h.v==1,"bad energy dual value");result.seed.e.push_back(h.d);}
    for (double& v:result.seed.f) v=-v;
    for (int i=0;i<6*b.B;++i) if (i%6>=3) result.seed.w[i]*=2;
    return result;
}

// Dyadic fixtures keep exact equality after device label construction.
// These are direct loss tests, independent of geometry inference. The
// checkpoint copy used here has E0 cleared and no pair baseline is supplied.
struct Sample {Frames frames;Fields3 y;};
Sample sample() {
    Sample s;
    for (int j=0;j<3;++j) {
        Frame& f=s.frames.emplace_back();
        f.n=std::array{2,5,7}[j];
        f.head_id=j%2; f.weight=std::array{.25,1.375,.875}[j];
        f.cell[0]=f.cell[4]=f.cell[8]=4<<j;
        f.vol=std::abs(det3x3(f.cell));
        f.sp.assign(f.n,0);f.has_E=f.has_S=f.has_F=true;
        f.csr1.row.assign(f.n+1,0);
        f.E=(j+1)*.5;s.y.e.push_back(f.E+(j%2?-.25:.5));
        for (int i=0;i<3*f.n;++i) {
            f.pos.push_back(.125*(i+1));
            f.F.push_back(.25*((i+j)%5-2));
            s.y.f.push_back(f.F.back()+.0625*(i%2?1:-1)*(2+i%4));
        }
        for (int k=0;k<6;++k) {
            double label=(k+1)*(j+1)*.125;
            f.S[3*ab[k][0]+ab[k][1]]=f.S[3*ab[k][1]+ab[k][0]]=label/f.vol;
            s.y.w.push_back(label+.125*(k%2?1:-1)*(j+1));
        }
    }
    return s;
}
void rotate(Values& a) {
    // Orthogonal, non-axis-aligned. Component-wise MAE is not invariant.
    for (size_t k=0;k<a.size();k+=3) {
        V3 y=apply_matrix({.36,-.48,.8,.8,.6,0,-.48,.64,.6},a.data()+k);
        std::copy(y.begin(),y.end(),a.begin()+k);
    }
}
void masks(Frames& fs) {
    fs[0].has_S=false; fs[1].has_F=false; fs[2].has_E=fs[2].has_S=false;
}
void scalar(Probe& p,const Recipe& r,const char* name,Sample& s) {
    auto y=direct(p,s.frames,s.y,r);
    double expected=reference(s.frames,s.y,r);
    double err=magnitude(y.loss-expected)/std::max(1.,std::abs(expected)),peak=0;
    int probes=0;
    auto derivatives=[&](Values& x,const Values& seed) {
        require(x.size()==seed.size(),"seed shape");
        for (size_t i=0;i<x.size();++i) {
            const double x0=x[i],h=1./1024;
            auto at=[&](double t){x[i]=x0+t;return reference(s.frames,s.y,r);};
            double fd=(8*(at(h/2)-at(-h/2))-(at(h)-at(-h)))/(6*h);
            x[i]=x0;
            peak=std::max(peak,magnitude(seed[i]-fd)/std::max(1.,std::abs(fd)));
            if (fd==0) require(seed[i]==0,"missing or exact-zero target has nonzero subgradient");
            ++probes;
        }
    };
    derivatives(s.y.e,y.seed.e);derivatives(s.y.f,y.seed.f);derivatives(s.y.w,y.seed.w);
    auto n=counts(s.frames);
    std::printf("scalar recipe=%s case=%s counts=%d,%d,%d loss=%.12g error=%.12g probes=%d seedFD=%.12g",
                r.name,name,n[0],n[1],n[2],y.loss,err,probes,peak);
    gate(err<1e-12 && peak<1e-8);
}

void reductions(Checkpoint& ck) {
    std::fill(ck.vocab.e0.begin(),ck.vocab.e0.end(),0.);
    Probe p(ck);
    auto base=sample(),masked=base,zero=base,none=base,invalid=base,rot=base,units=base,twice=base;
    masks(masked.frames);
    invalid.frames[1].vol=0; invalid.frames[0].weight=0;
    for (auto& f:none.frames) f.has_E=f.has_F=f.has_S=false;
    zero.y={};
    for (auto& f:zero.frames) {
        zero.y.e.push_back(f.E);
        zero.y.f.insert(zero.y.f.end(),f.F.begin(),f.F.end());
        for (const auto& k:ab) zero.y.w.push_back(f.S[3*k[0]+k[1]]*f.vol);
    }
    rotate(rot.y.f);
    for (auto& f:rot.frames) rotate(f.F);
    // Change the length unit by 2 and the energy unit by 8. F scales by 4,
    // W by 8, V by 8; stress is unchanged. Compensate only via loss weights.
    for (auto& f:units.frames) {
        for (auto& x:f.cell) x*=2;
        for (auto& x:f.pos) x*=2;
        f.vol=std::abs(det3x3(f.cell)); f.E*=8;
        for (double& x:f.F) x*=4;
    }
    for (double& x:units.y.e) x*=8;
    for (double& x:units.y.w) x*=8;
    for (double& x:units.y.f) x*=4;
    auto append=[](auto& out,const auto& extra){out.insert(out.end(),extra.begin(),extra.end());};
    append(twice.frames,base.frames);append(twice.y.e,base.y.e);append(twice.y.w,base.y.w);append(twice.y.f,base.y.f);
    for (const auto& r:arms) {
        scalar(p,r,"all",base);scalar(p,r,"masked",masked);scalar(p,r,"empty",none);
        scalar(p,r,"equal",zero);scalar(p,r,"invalid_volume_zero_weight",invalid);
        for (int i=0;i<3;++i) {
            auto missing=base;
            for (auto& f:missing.frames) (i==0?f.has_E:(i==1?f.has_F:f.has_S))=false;
            scalar(p,r,channel[i],missing);
        }
        auto a=direct(p,base.frames,base.y,r),b=direct(p,rot.frames,rot.y,r);
        rotate(a.seed.f);
        double covariance=maxdiff(a.seed.f,b.seed.f),rotation=magnitude(a.loss-b.loss);
        Recipe scaled=r;
        for (int j=0;j<3;++j) scaled.weights[j]/=std::pow(j==0?8:j==1?4:r.per_atom?8:1,r.robust?1:2);
        auto u=direct(p,units.frames,units.y,scaled),d=direct(p,twice.frames,twice.y,r);
        double conversion=magnitude(u.loss-a.loss),duplicate=magnitude(d.loss-2*a.loss);
        std::printf("equivalence recipe=%s force=%.12g rotate=%.12g units=%.12g duplicate=%.12g",
                    r.name,covariance,rotation,conversion,duplicate);
        gate(std::max({rotation,covariance,conversion,duplicate})<1e-11);
    }
    for (const auto& r:additional) scalar(p,r,"masked",masked);
    // Distinguish the selected subgradient at the cusp from epsilon smoothing.
    constexpr double tiny=0x1p-38;
    zero.y.f[0]+=tiny;zero.y.e[0]-=tiny;zero.y.w[4]+=tiny;
    auto a=direct(p,zero.frames,zero.y,arms[4]);
    double error=std::max({magnitude(a.seed.e[0]+2.5),magnitude(a.seed.f[0]-15./14),magnitude(a.seed.w[4]-5./48)});
    std::printf("cusp epsilon=%.12g seed_error=%.12g",tiny,error);
    gate(error<1e-12 && a.seed.f[1]==0 && a.seed.w[5]==0);
}

// All trained checks pass full physical labels through the production upload,
// including nonzero E0, pair energy, endpoint forces and pressure corrections.
Fields3 physical_values(Probe& p,const Frames& fs) {
    auto& m=p.model;
    m.eval_primal(p.batch,m.d_P);
    Fields3 y{download(m.d_E,p.batch.B),download(m.d_F,3*p.batch.N),download(m.d_W6,6*p.batch.B)};
    const auto& v=p.ck.vocab;
    int offset=0;
    for (size_t j=0;j<fs.size();++j) {
        const auto& f=fs[j];
        y.e[j]+=f.E_zbl;
        for (int t:f.sp) y.e[j]+=v.e0[f.head_id*v.S+t];
        for (double x:f.F_zbl) y.f[offset++]+=x;
        for (int k=0;k<6;++k) y.w[6*j+k]+=f.W_zbl[k];
    }
    return y;
}
Frames training_fixture(Probe& p) {
    Frames fs(3,fixture());
    const auto& c=p.ck.cfg;
    for (int j=0;j<3;++j) {
        auto& f=fs[j];
        f.n=std::array{2,5,7}[j]; f.Z.resize(f.n); f.pos.resize(3*f.n);
        assign_frame(f,p.ck.vocab); f.head_id=j%2; f.head_name=p.ck.vocab.head_names[f.head_id];
        for (double& x:f.cell) x*=1.35+.19*j;
        f.vol=std::abs(det3x3(f.cell));
        if (j==1) md::contact(f,c.rc1,.8);
        f.weight=std::array{.25,1.375,.875}[j];
        prepare_frame(f,c.rc1,c.rc2,0,!c.mirap_s,p.core);
    }
    p.batch.upload(pointers(fs),p.ck.vocab);
    auto y=physical_values(p,fs);
    int i=0;
    for (int j=0;j<3;++j) {
        auto& f=fs[j];
        f.E=y.e[j]+(j%2?.13:-.11)*f.n;
        for (double& x:f.F) {x=y.f[i]+.37*std::cos(.713*i);++i;}
        for (int k=0;k<6;++k) {
            double label=(y.w[6*j+k]+(k%2?.31:-.29)*f.n)/f.vol;
            f.S[3*ab[k][0]+ab[k][1]]=f.S[3*ab[k][1]+ab[k][0]]=label;
        }
    }
    return fs;
}
struct Result {double loss; Values g;};
Result eager(Probe& p,const Frames& fs,const Recipe& r) {
    configure(p.model,r);
    p.batch.upload(pointers(fs),p.ck.vocab);
    check_counts(fs,p.batch);
    double loss=p.model.forward_backward_loss(p.batch,r.weights[0],r.weights[1],r.weights[2]);
    double expected=reference(fs,physical_values(p,fs),r);
    double err=magnitude(loss-expected)/std::max(1.,std::abs(expected));
    std::printf("trained recipe=%s loss=%.12g error=%.12g",r.name,loss,err);
    gate(err<1e-11);
    return {loss,download(p.model.d_gP,p.ck.cfg.off.total)};
}

// Perturb all trainable parameters along two deterministic directions; the
// finite difference does not call the device loss, only the trained primal.
void differences(Probe& p,LoupFModel<float>& fast,DevBatch<float>& fb,const Frames& fs,Recipe r,int seed) {
    if (seed<3) for (int j=0;j<3;++j) if (j!=seed) r.weights[j]=0;
    auto y=eager(p,fs,r);
    fast.objective=p.model.objective;
    fast.force_sites=r.sites;
    double loss32=fast.forward_backward_loss(fb,r.weights[0],r.weights[1],r.weights[2]);
    auto gf=download(fast.d_gP,y.g.size());
    double square=0,gg=0,bias=0;
    for (size_t k=0;k<gf.size();++k) {
        double delta=gf[k]-y.g[k];
        square+=delta*delta;gg+=y.g[k]*y.g[k];bias+=delta*((y.g[k]>0)-(y.g[k]<0));
    }
    double norm=std::sqrt(gg),error=std::sqrt(square);
    std::printf("precision recipe=%s seed=%d loss32=%.12g norm=%.12g relL2=%.12g signed=%.12g",
                r.name,seed,loss32,norm,error/norm,bias/gf.size());
    gate(norm>0 && std::isfinite(loss32) && magnitude(loss32-y.loss)<5e-4*y.loss+1e-7 && error<5e-4*norm+1e-7);
    const auto& w=p.ck.dE;
    Values direction(w.size()),trial(w.size());
    for (int dir=0;dir<2;++dir) {
        double length=0;
        for (size_t i=0;i<w.size();++i) {
            direction[i]=std::sin((i+1)*(dir?.917:1.715));
            length+=direction[i]*direction[i];
        }
        double ad=std::inner_product(direction.begin(),direction.end(),y.g.begin(),0.)/std::sqrt(length);
        auto at=[&](double h) {
            double scale=h/std::sqrt(length);
            for (size_t i=0;i<w.size();++i) trial[i]=w[i]+scale*direction[i];
            upload(p.model.d_P,trial.data(),trial.size());
            return reference(fs,physical_values(p,fs),r);
        };
        const double h=1e-3;
        double coarse=at(h)-at(-h),fine=at(.5*h)-at(-.5*h);
        double fd=(8*fine-coarse)/(6*h);
        double relative=magnitude(ad-fd)/std::max(1e-4,std::abs(fd));
        std::printf("parameter recipe=%s seed=%d dir=%d ad=%.12g fd=%.12g relative=%.12g",r.name,seed,dir,ad,fd,relative);
        gate(relative<1e-6);
    }
    upload(p.model.d_P,w.data(),w.size());
}

void replay(Probe& p,Frames fs,const Recipe& r) {
    auto& m=p.model;
    auto original=eager(p,fs,r);
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    auto stream=cudaStreamPerThread;
    LFG1_CUDA_CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
    m.forward_backward_loss_async(p.batch,r.weights[0],r.weights[1],r.weights[2]);
    LFG1_CUDA_CHECK(cudaStreamEndCapture(stream,&graph));
    LFG1_CUDA_CHECK(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0));
    LFG1_CUDA_CHECK(cudaGraphDestroy(graph));
    auto check=[&](const Result& expected) {
        LFG1_CUDA_CHECK(cudaMemsetAsync(m.d_gP,0xff,m.cfg.off.total*sizeof(double),stream));
        LFG1_CUDA_CHECK(cudaGraphLaunch(exec,stream));
        double loss=download(m.d_loss,1)[0];
        double de=magnitude(loss-expected.loss),dg=maxdiff(expected.g,download(m.d_gP,m.cfg.off.total));
        auto n=counts(fs);
        std::printf("graph recipe=%s counts=%d,%d,%d loss=%.12g gradient=%.12g",r.name,n[0],n[1],n[2],de,dg);
        gate(de<1e-11 && dg<1e-10);
    };
    check(original);
    masks(fs);
    fs[0].weight=2.25;
    check(eager(p,fs,r));
    std::reverse(fs.begin(),fs.end());
    fs[1].has_S=false;
    check(eager(p,fs,r));
    LFG1_CUDA_CHECK(cudaGraphExecDestroy(exec));
}

void trained(const Checkpoint& ck) {
    Probe p(ck);
    auto full=training_fixture(p),partial=full;
    masks(partial);
    LoupFModel<float> fast;
    fast.init(ck.cfg,ck.vocab,1);fast.cfg=ck.cfg;
    std::vector<float> fp(ck.dE.begin(),ck.dE.end());
    upload(fast.d_P,fp.data(),fp.size());
    DevBatch<float> fb;
    fb.upload(pointers(partial),ck.vocab);
    for (const auto& r:arms) {
        for (int j=0;j<4;++j) differences(p,fast,fb,partial,r,j);
        replay(p,full,r);
    }
    for (const auto& r:additional) {
        differences(p,fast,fb,partial,r,3);
        replay(p,full,r);
    }
}
} // namespace

int main(int argc,char** argv) try {
    if (argc!=3) throw std::runtime_error("usage: s29_check trained-V44.loupf trained-MIRAP-S.loupf");
    auto backbone=read(argv[1]);
    require(backbone.cfg.ace_backbone && !backbone.cfg.ace_high,"expected V44");
    Checkpoint s;
    std::string err;
    if (!Model::read_ckpt_file(argv[2],s,&err)) throw std::runtime_error(err);
    require(s.cfg.mirap_s && s.cfg.zbl_on==3 && backbone.cfg.n_heads==2 && s.cfg.n_heads==2,"expected T heads");
    std::printf("architecture=V44\n"); trained(backbone); reductions(backbone);
    std::printf("architecture=MIRAP-S\n"); trained(s); reductions(s);
    std::printf("s29_check %s\n",passed?"PASS":"FAIL");
    return passed?0:2;
} catch (const std::exception& e) {
    std::fprintf(stderr,"s29_check: %s\n",e.what());
    return 1;
}
