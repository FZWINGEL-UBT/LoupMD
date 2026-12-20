// SPDX-License-Identifier: GPL-2.0-only
// MIRAP-S, Wu et al. arXiv:2612.16718, S1A–C,F and Table S2. Qualification
// only. The separate public-text driver tests upstream folded weights.
#include "ace_checks.cuh"
#include "mirap_oracle.cuh"

namespace {
namespace ref=mirap_oracle;
using Frames=std::vector<const Frame*>;

Checkpoint load_mirap(const char* file) {
    Checkpoint ck;
    std::string err;
    if (!LoupFModel<double>::read_ckpt_file(file,ck,&err)) throw std::runtime_error(err);
    const auto& c=ck.cfg;
    const ref::Layout d(c.S,c.n_heads);
    require(c.mirap_s && c.zbl_on==3 && c.rc1==6 && c.rc2==5 && c.n_heads==2 && c.S==83 &&
            c.off.total==d.total && ck.vocab.mirap_stats.size()==238,"expected T MIRAP-S");
    require(std::all_of(c.sp_lmax,c.sp_lmax+c.S,[](int k){return k==3;}),"element-specific angular pruning");
    for (double v:ck.dE) magnitude(v);
    for (int k=0;k<119;++k) {
        magnitude(ck.vocab.mirap_stats[k]);
        require(magnitude(ck.vocab.mirap_stats[119+k])>0 && ck.vocab.mirap_stats[119+k]>0,"invalid S12 scale");
    }
    return ck;
}

void prepare(Probe& p,Frame& f,int head) {
    assign_frame(f,p.ck.vocab);
    f.head_id=head;
    f.head_name=p.ck.vocab.head_names[head];
    f.vol=std::abs(det3x3(f.cell));
    prepare_frame(f,6.,5.,0,false,p.core);
    p.batch.upload({&f},p.ck.vocab);
}

ref::Result cpu(const Probe& p,const Frame& f) {
    const auto& ck=p.ck;
    return ref::evaluate(f,ref::Layout(ck.cfg.S,ck.cfg.n_heads),ck.dE.data(),ck.vocab.mirap_stats.data());
}

Values alpha(Probe& p,int i) {
    return download(p.model.d_mirap_merged+i*mirap::fitting::stride+48,8);
}

void inputs(Probe& p,const Frame& f,const Prediction& y,const ref::Result& oracle) {
    auto& m=p.model;
    double da=0,dq=0,dgate=0;
    auto g=alpha(p,0);
    for (int i=0;i<8;++i) dgate=std::max(dgate,magnitude(g[i]-oracle.alpha[i]));
    // Reverse may reuse the forward tensors. Request raw features explicitly.
    m.eval_stage1(p.batch,m.d_P,true,true);
    auto a=download(reinterpret_cast<double*>(m.d_G1d),100*f.n);
    auto q=download(reinterpret_cast<double*>(m.d_mirap_q),119*f.n);
    for (int i=0;i<f.n;++i) {
        for (int k=0;k<100;++k) da=std::max(da,magnitude(a[100*i+k]-oracle.a[i][k]));
        for (int k=0;k<119;++k) dq=std::max(dq,magnitude(q[119*i+k]-oracle.q[i][k]));
    }
    const double de=magnitude(y.e-oracle.energy),dc=magnitude(f.E_zbl-oracle.core);
    std::printf("oracle n=%d head=%d A=%.12g q=%.12g alpha=%.12g E=%.12g core=%.12g",f.n,f.head_id,da,dq,dgate,de,dc);
    gate(da<1e-11 && dq<1e-11 && dgate<1e-12 && de<1e-11 && dc<1e-11);
}

// Differentiate the independent CPU energy including image displacements.
// Keep residual and ZBL separate so a large core or E0 cannot hide a defect.
void slopes(const Probe& p,const Frame& f,const Prediction& y,bool full) {
    int strongest=0;
    for (int i=1;i<3*f.n;++i) if (std::abs(y.f[i])>std::abs(y.f[strongest])) strongest=i;
    Frame q=f;
    for (int k=-3*f.n;k<6;++k) {
        if (k<0 && !full && -1-k!=strongest) continue;
        auto energy=[&](double h) {
            q.pos=f.pos;
            std::copy_n(f.cell,9,q.cell);
            if (k<0) q.pos[-1-k]+=h;
            else {
                int i=ab[k][0],j=ab[k][1];
                for (int n=0;n<f.n;++n) q.pos[3*n+i]+=h*f.pos[3*n+j];
                for (int n=0;n<3;++n) q.cell[3*n+i]+=h*f.cell[3*n+j];
            }
            auto z=cpu(p,q);
            return std::array<double,2>{z.energy,z.core};
        };
        double h=k<0?4e-4:8e-5;
        auto a=energy(h),b=energy(-h),c=energy(h/2),d=energy(-h/2);
        auto slope=[&](int i){return (8*(c[i]-d[i])-(a[i]-b[i]))/(6*h);};
        double fd=slope(0),ad=k<0?-y.f[-1-k]:y.w[k];
        double core=slope(1),analytic=k<0?-f.F_zbl[-1-k]:f.W_zbl[k];
        double err=magnitude(fd-ad)/std::max(1e-6,std::abs(fd));
        double dz=magnitude(core-analytic)/std::max(1.,std::abs(core));
        std::printf("geometry derivative=%s index=%d ad=%.12g fd=%.12g relative=%.12g core_relative=%.12g",k<0?"-F":"W",k<0?-1-k:k,ad,fd,err,dz);
        gate(err<1e-6 && dz<1e-6);
    }
}

// Verify each branch, not merely a nonzero global gradient. Directions use
// absolute coefficient indices and are independent of the analytic answer.
std::vector<Block> groups(const ref::Layout& d,const Frame& f) {
    std::vector<Block> out;
    Block zero{"unrepresented",{},1,false};
    std::set<int> active(f.sp.begin(),f.sp.end());
    auto add=[&](const std::string& name,int offset,int size,bool live=true) {
        if (!live) {zero.add(offset,size);return;}
        out.push_back({name,{}});
        out.back().add(offset,size);
        // Every live group has two independent directions and both halves
        // must independently excite the E, F and S adjoints.
        out.back().ranks=2;
    };
    for (auto z:{d.radial,d.angular}) {
        std::string part=z.n==16?"R.":"A.";
        add(part+"W",z.w,z.n*9);
        add(part+"V",z.v,36);
        for (int i=0;i<d.species;++i) {
            const auto t=part+std::to_string(i);
            add(t+".gamma",z.gamma+i*z.n,z.n,active.count(i));
            add(t+".beta",z.beta+i*z.n,z.n,active.count(i));
            add(t+".U",z.u+i*z.n*4,z.n*4,active.count(i));
        }
    }
    int index=d.desc;
    for (int n:{8,6,4}) {add("mix."+std::to_string(n),index,n*n);index+=n*n;}
    for (int n:{16,12,4}) {add("probe."+std::to_string(n),index,n);index+=n;}
    require(index==d.fit,"incomplete descriptor layout");
    for (int i=0;i<d.species;++i) {
        std::string type=std::to_string(i);
        add("embedding."+type,d.emb+32*i,32,active.count(i));
        add("composition."+type,d.composition+16*i,16,active.count(i));
        for (int h=0;h<d.heads;++h) {
            int row=h*d.species+i;
            bool live=h==f.head_id && active.count(i);
            add("readout."+type,d.w+128*row,128,live);
            add("linear."+type,d.v+119*row,119,live);
        }
    }
    add("gate.W1",d.g1,16*32); add("gate.b1",d.a1,32);
    add("gate.W2",d.g2,32*8); add("gate.b2",d.a2,8);
    for (int e=0;e<8;++e) {
        std::string expert="expert."+std::to_string(e);
        add(expert+".q",d.w1+e*151*128,119*128);
        add(expert+".type",d.w1+(e*151+119)*128,32*128);
        add(expert+".b1",d.b1+e*128,128);
        add(expert+".W2",d.w2+e*128*128,128*128);
        add(expert+".b2",d.b2+e*128,128);
    }
    out.push_back(std::move(zero));
    std::vector<unsigned char> covered(d.total);
    for (auto& b:out) for (int i:b.coefficients) require(!covered.at(i)++,"overlapping derivative blocks");
    require(std::all_of(covered.begin(),covered.end(),[](auto n){return n==1;}),"missing derivative block");
    return out;
}

// Two independently gated compositions with identical shapes. Pack them
// both ways and change the composition in-place between graph replays.
struct Packed {
    Values e,f,w,g,alpha;
};
Packed batch(Probe& p,const Frames& fs) {
    auto& m=p.model;
    p.batch.upload(fs,p.ck.vocab);
    m.eval_primal(p.batch,m.d_P);
    Packed r;
    r.e=download(m.d_E,p.batch.B);
    r.f=download(m.d_F,3*p.batch.N);
    r.w=download(m.d_W6,6*p.batch.B);
    for (int j=0;j<p.batch.B;++j) {
        auto a=alpha(p,j);
        r.alpha.insert(r.alpha.end(),a.begin(),a.end());
    }
    // Fixed residuals per frame; the uploaded head and frame weights must
    // be used exactly once. No E0 cancellation in the mixed derivative.
    auto te=r.e,tf=r.f,tw=r.w;
    int off=0;
    for (int j=0;j<p.batch.B;++j) {
        te[j]-=.13*fs[j]->n;
        for (int i=0;i<3*fs[j]->n;++i) tf[off++] -= .11*std::sin(1.37*(i+1));
        for (int i=0;i<6;++i) tw[6*j+i]-=fs[j]->vol*.007*(i%2?-1:1)*(i+1)/6;
    }
    upload(p.batch.fr_Eref,te.data(),te.size());
    upload(p.batch.at_Fref,tf.data(),tf.size());
    upload(p.batch.fr_Sref,tw.data(),tw.size());
    require(std::isfinite(m.forward_backward_loss(p.batch,1.,20.,100.)),"nonfinite packed loss");
    r.g=download(m.d_gP,m.cfg.off.total);
    return r;
}

void replay(Probe& p,const Frame& a,const Frame& b) {
    auto& m=p.model;
    // Capture after warmup and replay after a same-shape composition and
    // head swap. The same allocation must be read with new atom/edge data.
    auto ab=batch(p,{&a,&b});
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    auto stream=cudaStreamPerThread;
    LFG1_CUDA_CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
    m.forward_backward_loss_async(p.batch,1.,20.,100.);
    LFG1_CUDA_CHECK(cudaStreamEndCapture(stream,&graph));
    LFG1_CUDA_CHECK(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0));
    LFG1_CUDA_CHECK(cudaGraphDestroy(graph));
    auto check=[&](const Packed& y) {
        // Poison the whole frame cache; an omitted merge or transpose must
        // not be rescued by a previous call on the same composition.
        LFG1_CUDA_CHECK(cudaMemsetAsync(m.d_mirap_merged,0xff,2*mirap::fitting::stride*sizeof(double),stream));
        LFG1_CUDA_CHECK(cudaGraphLaunch(exec,stream));
        auto g=alpha(p,0),other=alpha(p,1);
        g.insert(g.end(),other.begin(),other.end());
        double dg=maxdiff(g,y.alpha),de=maxdiff(download(m.d_E,2),y.e),
               df=maxdiff(download(m.d_F,y.f.size()),y.f),dw=maxdiff(download(m.d_W6,12),y.w),
               dp=maxdiff(download(m.d_gP,m.cfg.off.total),y.g);
        std::printf("graph E=%.12g F=%.12g W=%.12g alpha=%.12g gradient=%.12g",de,df,dw,dg,dp);
        gate(std::max({de,df,dw,dg,dp})<1e-11);
    };
    check(ab);
    check(batch(p,{&b,&a}));
    LFG1_CUDA_CHECK(cudaGraphExecDestroy(exec));
}
void isolation(Probe& p,Frame a) {
    Frame b=a;
    for (int& z:b.Z) z=z==8?14:8;
    prepare(p,a,0);prepare(p,b,1);
    a.weight=.67; b.weight=1.28;
    auto first=batch(p,{&a}),second=batch(p,{&b});
    double gap=maxdiff(first.alpha,second.alpha);
    std::printf("composition alpha_gap=%.12g",gap); gate(gap>1e-9);
    // The change in geometry below is isolated to the second frame. Its
    // weight is zero only on the last pass; it must not affect any dL/dθ.
    auto check=[&](const Frames& inputs,const Packed& x,const Packed& y,bool disabled) {
        auto z=batch(p,inputs);
        auto joined=[](const Values& a,const Values& b) {
            Values out=a;out.insert(out.end(),b.begin(),b.end());return out;
        };
        double e=maxdiff(z.e,joined(x.e,y.e)),f=maxdiff(z.f,joined(x.f,y.f)),w=maxdiff(z.w,joined(x.w,y.w));
        double ag=maxdiff(z.alpha,joined(x.alpha,y.alpha)),dg=0;
        for (size_t j=0;j<z.g.size();++j) dg=std::max(dg,magnitude(z.g[j]-x.g[j]-(disabled?0:y.g[j])));
        std::printf("packed n=%d disabled=%d E=%.12g F=%.12g W=%.12g alpha=%.12g gradient=%.12g",p.batch.N,int(disabled),e,f,w,ag,dg);
        gate(std::max({e,f,w,ag,dg})<1e-11);
    };
    check({&a,&b},first,second,false);
    check({&b,&a},second,first,false);
    replay(p,a,b);
    Frame other=b;
    md::contact(other,6.,.8);
    prepare(p,other,1);other.weight=b.weight;
    auto changed=batch(p,{&other});
    other.weight=0;
    check({&a,&other},first,changed,true);
    // Unequal atom counts and a frame with no edges test the packed pointers.
    Frame single;
    single.n=1;single.Z={8};single.pos={.3,.3,.3};
    prepare(p,single,1);
    auto one=batch(p,{&single});
    check({&single,&a},one,first,false);
    check({&a,&single},first,one,false);
}

void replicate(Probe& p,Frame f) {
    prepare(p,f,0);
    auto y=p.predict();auto a=alpha(p,0);
    Frame q=f;
    for (int i=0;i<f.n;++i) {
        q.Z.push_back(f.Z[i]);
        for (int j=0;j<3;++j) q.pos.push_back(f.pos[3*i+j]+f.cell[j]);
    }
    for (int j=0;j<3;++j) q.cell[j]*=2;
    q.n*=2;
    prepare(p,q,0);
    auto z=p.predict();
    double de=magnitude(z.e-2*y.e),df=0,dw=0,dg=maxdiff(alpha(p,0),a);
    for (int j=0;j<3*q.n;++j) df=std::max(df,magnitude(z.f[j]-y.f[j%(3*f.n)]));
    for (int j=0;j<6;++j) dw=std::max(dw,magnitude(z.w[j]-2*y.w[j]));
    std::printf("replication E=%.12g F=%.12g W=%.12g alpha=%.12g",de,df,dw,dg);
    gate(std::max({de,df,dw,dg})<1e-11);
}

void activity(Probe& p,const ref::Layout& d,const Frame& f) {
    const auto& w=p.ck.dE;
    auto original=p.predict();
    for (auto [off,n]:{std::pair{d.w1,151*128},std::pair{d.w2,128*128}}) {
        double least=1e300;
        for (int i=0;i<8;++i) for (int j=0;j<i;++j) {
            double peak=0;
            for (int k=0;k<n;++k) peak=std::max(peak,magnitude(w[off+i*n+k]-w[off+j*n+k]));
            least=std::min(least,peak);
        }
        std::printf("experts offset=%d min_pair_gap=%.12g",off,least);gate(least>1e-10);
    }
    auto cut=[&](const char* name,int begin,int end) {
        auto* dst=p.model.d_P+begin;
        LFG1_CUDA_CHECK(cudaMemset(dst,0,sizeof(double)*(end-begin)));
        auto altered=p.predict();
        double df=maxdiff(original.f,altered.f),dw=maxdiff(original.w,altered.w);
        std::printf("mute part=%s E=%.12g F=%.12g W=%.12g",name,magnitude(original.e-altered.e),df,dw);
        gate(df>1e-10 && dw>1e-10);
        upload(dst,w.data()+begin,end-begin);
    };
    cut("uniform_gate",d.g2,d.w1);
    cut("type_embedding",d.emb,d.composition);
    cut("linear",d.v,d.total);
    cut("nonlinear",d.w,d.v);
    cut("radial_film",d.radial.gamma,d.radial.end);
    cut("angular_film",d.angular.gamma,d.angular.end);
    cut("radial_modes",d.radial.v,d.radial.gamma);
    cut("angular_modes",d.angular.v,d.angular.gamma);
    cut("mixers",d.desc,d.desc+116);
    cut("probes",d.desc+116,d.fit);
    auto restored=p.predict();
    std::printf("restore n=%d",f.n);gate(maxdiff(original.f,restored.f)<1e-11);
}

// Null all neural output weights, then select just one of S6's two real
// coordination features. This catches a stopped denominator or swapped lists.
void denominators(Probe& p,const ref::Layout& d,Frame f) {
    prepare(p,f,0);
    const auto& stats=p.ck.vocab.mirap_stats;
    auto* dst=p.model.d_P;
    LFG1_CUDA_CHECK(cudaMemset(dst+d.w,0,(d.total-d.w)*sizeof(double)));
    for (int k:{117,118}) {
        double coeff=1/stats[k+119];
        for (int sp:std::set<int>(f.sp.begin(),f.sp.end())) upload(dst+d.v+119*sp+k,&coeff,1);
        auto y=p.predict();
        const auto g=gradients(p.model,p.batch,Objective(f,y));
        // d(sum s)/dFiLM is exactly zero in all three mixed objectives.
        double dead=0;
        for (const auto& grad:g) for (int j=0;j<d.w;++j) dead=std::max(dead,magnitude(grad[j]));
        auto energy=[&](double delta) {
            f.pos[0]+=delta;
            auto result=cpu(p,f);
            f.pos[0]-=delta;
            double total=0;
            for (auto& q:result.q) total+=q[k]-stats[k];
            return total;
        };
        double h=1e-4,fd=(energy(h)-energy(-h))/(2*h),err=magnitude(fd+y.f[0]);
        std::printf("normalizer q=%d slope=%.12g error=%.12g forbidden=%.12g",k,fd,err,dead);
        gate(dead==0 && magnitude(fd)>1e-7 && err<1e-8 && magnitude(y.e-energy(0))<1e-11);
        LFG1_CUDA_CHECK(cudaMemset(dst+d.v,0,(d.total-d.v)*sizeof(double)));
    }
    upload(dst+d.w,p.ck.dE.data()+d.w,d.total-d.w);
}

void run(char** args) {
    auto initial=load_mirap(args[1]),trained=load_mirap(args[2]);
    const auto& c=trained.cfg;
    const ref::Layout d(c.S,c.n_heads);
    require(initial.vocab.sp_z==trained.vocab.sp_z && initial.vocab.head_names==trained.vocab.head_names &&
            initial.vocab.mirap_stats==trained.vocab.mirap_stats && initial.vocab.e0==trained.vocab.e0,
            "vocabulary, E0 or S12 drift");
    for (auto w:{&initial.dP,&initial.dE}) {
        require(std::all_of(w->begin()+d.b1,w->begin()+d.w2,[](double x){return x==0;}) &&
                std::all_of(w->begin()+d.b2,w->begin()+d.w,[](double x){return x==0;}),"nonzero initial bias");
        require(std::all_of(w->begin()+d.w,w->end(),[](double x){return x==0;}),"nonzero initial readout");
        for (auto [start,n]:{std::pair{d.w1,151*128},std::pair{d.w2,128*128}})
            for (int k=1;k<8;++k) require(std::equal(w->begin()+start,w->begin()+start+n,w->begin()+start+k*n),
                                        "initial experts not equal");
    }
    Frame odd=fixture();
    {
        Probe start(initial);prepare(start,odd,0);
        auto y=start.predict();
        inputs(start,odd,y,cpu(start,odd));
        std::printf("start residual=%.12g",y.e);
        gate(y.e==0 && maxdiff(y.f,Values(y.f.size()))==0 && maxdiff(y.w,Values(6))==0);
        auto g=gradients(start.model,start.batch,Objective(odd,y));
        for (int j=0;j<3;++j) {
            double dead=0,hidden=0,linear=0;
            for (int i=0;i<d.total;++i) {
                double& peak=i<d.w?dead:(i<d.v?hidden:linear);
                peak=std::max(peak,magnitude(g[j][i]));
            }
            std::printf("start seed=%s upstream=%.12g nonlinear=%.12g linear=%.12g",channel[j],dead,hidden,linear);
            gate(dead==0 && hidden>0 && linear>0);
        }
    }
    Probe p(trained);
    for (int id=0;id<3;++id) {
        Frame nominal=id==0?odd:load_extxyz(args[id+2],"matpes").at(0);
        for (int contact:{0,1}) {
            Frame f=nominal;
            if (contact) md::contact(f,6.,.8);
            int head=id==0?contact:0;
            std::printf("case fixture=%d contact=%d head=%d\n",id,contact,head);
            prepare(p,f,head);
            auto y=p.predict();
            inputs(p,f,y,cpu(p,f));
            slopes(p,f,y,id==0);
            if (!id) {
                int self=0;
                for (int i=0;i<f.n;++i) for (int k=f.csr1.row[i];k<f.csr1.row[i+1];++k) self+=f.csr1.col[k]==i;
                require(self>0,"missing self images");
                std::printf("self_images=%d\n",self);
                activity(p,d,f);
                derivatives(p,f,groups(d,f));
            }
            symmetry(p,f,y);
        }
    }
    denominators(p,d,odd);
    replicate(p,odd);
    isolation(p,odd);
    Frame pair;
    pair.n=2;pair.Z={8,14};pair.pos={0,0,0,5.47,0,0};
    pair.cell[0]=pair.cell[4]=pair.cell[8]=16;
    prepare(p,pair,0);
    auto y=p.predict();
    auto oracle=cpu(p,pair);
    inputs(p,pair,y,oracle);
    slopes(p,pair,y,true);
    require(pair.csr1.col.size()==2 && oracle.a[0][99]==.5 && oracle.a[0][98]>.5,"radial-only shell not isolated");
    pair.pos[3]=6.2;
    prepare(p,pair,0);
    y=p.predict();inputs(p,pair,y,cpu(p,pair));
    std::printf("isolated edges=%zu",pair.csr1.col.size());
    gate(pair.csr1.col.empty() && maxdiff(y.f,Values(6))==0 && maxdiff(y.w,Values(6))==0);
}
} // namespace

int main(int argc,char** argv) try {
    if (argc!=5) throw std::runtime_error("usage: mirap_check epoch-0.loupf trained.loupf sto-40.xyz Si12O4.xyz");
    run(argv);
    std::printf("mirap_check %s\n",passed?"PASS":"FAIL");
    return passed?0:2;
} catch (const std::exception& e) {
    std::fprintf(stderr,"mirap_check: %s\n",e.what());
    return 1;
}
