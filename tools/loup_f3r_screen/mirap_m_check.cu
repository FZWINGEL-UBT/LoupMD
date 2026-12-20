// SPDX-License-Identifier: GPL-2.0-only
// MIRAP-M (Wu et al., arXiv:2612.16718, S1A-C,F,H, Table S2).
// Packed numerical qualification only; no optimizer updates.
#include "ace_checks.cuh"
#include "mirap_m_oracle.cuh"

namespace {
namespace ref=mirap_m_oracle;
using Layout=ref::Layout;
using Frames=std::vector<const Frame*>;
constexpr size_t stride=56+2*(426+257)*256;

Checkpoint load_m(const char* path) {
    Checkpoint ck;
    std::string err;
    if (!LoupFModel<double>::read_ckpt_file(path,ck,&err)) throw std::runtime_error(err);
    const auto& c=ck.cfg;
    require(c.mirap_m==1 && !c.mirap_s && c.zbl_on==3 && c.S==83 && c.n_heads==2 && c.rc1==6 && c.rc2==5 &&
            c.off.total==Layout(c.S,c.n_heads).total && ck.vocab.mirap_stats.size()==786,"expected two-head V47");
    require(std::all_of(c.sp_lmax,c.sp_lmax+c.S,[](int l){return l==4;}),"truncated element");
    for (double v:ck.dE) magnitude(v);
    for (int j=0;j<393;++j) {
        magnitude(ck.vocab.mirap_stats[j]);
        require(ck.vocab.mirap_stats[j+393]>0 && std::isfinite(ck.vocab.mirap_stats[j+393]),"invalid S12");
    }
    return ck;
}
void prepare(Probe& p,Frame& f,int head) {
    assign_frame(f,p.ck.vocab);
    f.head_id=head; f.head_name=p.ck.vocab.head_names[head];
    f.vol=std::abs(det3x3(f.cell));
    prepare_frame(f,6.,5.,0,false,p.core);
    p.batch.upload({&f},p.ck.vocab);
}
ref::Result cpu(const Probe& p,const Frame& f,const Values& w) {
    return ref::evaluate(f,Layout(p.ck.cfg.S,p.ck.cfg.n_heads),w.data(),p.ck.vocab.mirap_stats.data());
}
Values alpha(Probe& p,int i) {return download(p.model.d_mirap_merged+i*stride+48,8);}

// The five probe triples containing l=4, the l=4 diagonal and the
// same-channel 134. Cutting M4 must change neither lower-order raw q nor α.
constexpr int high[][2]={{229,245},{265,285},{297,309},{309,315},{315,319},{343,349},{385,391}};
Values inputs(Probe& p,const Frame& f,const Prediction& y,const Values& w) {
    auto z=cpu(p,f,w);
    auto g=alpha(p,0);
    auto& m=p.model;
    m.eval_stage1(p.batch,m.d_P,true,true);
    auto a=download(reinterpret_cast<double*>(m.d_G1d),222*f.n);
    auto q=download(reinterpret_cast<double*>(m.d_mirap_q),393*f.n);
    double da=0,dq=0,dg=0,dl4=0;
    for (int j=0;j<8;++j) dg=std::max(dg,magnitude(z.alpha[j]-g[j]));
    for (int i=0;i<f.n;++i) {
        for (int j=0;j<222;++j) {
            double e=magnitude(a[222*i+j]-z.a[i][j]);
            da=std::max(da,e);
            if (j>=166 && j<220) dl4=std::max(dl4,e);
        }
        for (int j=0;j<393;++j) dq=std::max(dq,magnitude(q[393*i+j]-z.q[i][j]));
    }
    double de=magnitude(z.energy-y.e),dc=magnitude(z.core-f.E_zbl);
    std::printf("oracle n=%d head=%d A=%.12g A4=%.12g q=%.12g alpha=%.12g E=%.12g core=%.12g",f.n,f.head_id,da,dl4,dq,dg,de,dc);
    gate(std::max({da,dq,de,dc})<1e-11 && dg<1e-12);
    return q;
}

void slopes(const Probe& p,const Frame& f,const Prediction& y,const Values& w,bool full) {
    Frame q=f;
    int strongest=0;
    for (int j=1;j<3*f.n;++j) if (magnitude(y.f[j])>magnitude(y.f[strongest])) strongest=j;
    for (int k=-3*f.n;k<6;++k) {
        if (k<0 && !full && -k-1!=strongest) continue;
        auto energy=[&](double h) {
            q.pos=f.pos;
            std::copy_n(f.cell,9,q.cell);
            if (k<0) q.pos[-k-1]+=h;
            else {
                int i=ab[k][0],j=ab[k][1];
                for (int n=0;n<f.n;++n) q.pos[3*n+i]+=h*f.pos[3*n+j];
                for (int n=0;n<3;++n) q.cell[3*n+i]+=h*f.cell[3*n+j];
            }
            auto z=cpu(p,q,w);
            return std::array<double,2>{z.energy,z.core};
        };
        double h=k<0?4e-4:8e-5;
        auto a=energy(h),b=energy(-h),c=energy(h/2),d=energy(-h/2);
        auto fd=[&](int i){return (8*(c[i]-d[i])-(a[i]-b[i]))/(6*h);};
        double ad=k<0?-y.f[-1-k]:y.w[k],core=k<0?-f.F_zbl[-1-k]:f.W_zbl[k];
        double err=magnitude(fd(0)-ad)/std::max(1e-6,std::abs(fd(0)));
        double dz=magnitude(fd(1)-core)/std::max(1.,std::abs(fd(1)));
        std::printf("geometry key=%d ad=%.12g fd=%.12g relative=%.12g core=%.12g",k,ad,fd(0),err,dz);
        gate(err<1e-6 && dz<1e-6);
    }
}

void counterfactual(Probe& p,const Layout& d,const Frame& f,const Prediction& before,const Values& raw) {
    auto& m=p.model;
    const int start=d.desc+308;
    Values w=p.ck.dE;
    // X4 + X4 M4 = 0 identically, including its geometric tangent. Do not
    // erase standardization means, or zero the shared angular radial basis.
    for (int i=0;i<36;++i) w[start+i]=i%7==0?-1.:0.;
    upload(m.d_P+start,w.data()+start,36);
    auto y=p.predict();
    auto cut=inputs(p,f,y,w);
    std::array<bool,393> affected{};
    for (auto& range:high) {
        double active=0,forbidden=0;
        for (int j=range[0];j<range[1];++j) {
            affected[j]=true;
            for (int i=0;i<f.n;++i) {
                active=std::max(active,magnitude(raw[393*i+j]));
                forbidden=std::max(forbidden,magnitude(cut[393*i+j]));
            }
        }
        std::printf("l4_block begin=%d end=%d peak=%.12g forbidden=%.12g",range[0],range[1],active,forbidden);
        gate(active>1e-12 && forbidden==0);
    }
    double low=0;
    for (size_t j=0;j<cut.size();++j) if (!affected[j%393]) low=std::max(low,magnitude(raw[j]-cut[j]));
    double de=magnitude(before.e-y.e),df=maxdiff(before.f,y.f),dw=maxdiff(before.w,y.w);
    std::printf("l4_zero low=%.12g dE=%.12g dF=%.12g dW=%.12g",low,de,df,dw);
    gate(low<1e-12 && de>1e-10 && df>1e-10 && dw>1e-10);
    slopes(p,f,y,w,false);
    upload(m.d_P+start,p.ck.dE.data()+start,36);
    auto restored=p.predict();
    std::printf("restore F=%.12g",maxdiff(restored.f,before.f));gate(maxdiff(restored.f,before.f)<1e-11);
}

// Complete disjoint cover of the flat ABI. Hidden weights are stored as
// expert × two output slabs × input rows × 128. Split the rows into SOAP
// tiles plus the separate residual descriptor and embedding groups.
std::vector<Block> blocks_m(const Layout& d,const Frame& f) {
    std::vector<Block> out;
    Block zero{"inactive",{},1,false};
    const std::set<int> active(f.sp.begin(),f.sp.end());
    auto add=[&](const std::string& name,int first,int count,bool on=true) {
        if (!on) {zero.add(first,count);return;}
        out.push_back({name,{}});out.back().add(first,count);
    };
    for (auto z:{d.radial,d.angular}) {
        std::string name=z.n==24?"R.":"A.";
        add(name+"W",z.w,9*z.n);add(name+"V",z.v,36);
        for (int s=0;s<d.species;++s) {
            auto tag=name+std::to_string(s);
            add(tag+".gamma",z.gamma+s*z.n,z.n,active.count(s));
            add(tag+".beta",z.beta+s*z.n,z.n,active.count(s));
            add(tag+".U",z.u+s*z.n*4,z.n*4,active.count(s));
        }
    }
    int next=d.desc;
    for (int l=1;l<=4;++l) {
        int n=ref::width[l]*ref::width[l];add("M"+std::to_string(l),next,n);next+=n;
    }
    for (int l=1;l<=4;++l) {
        int n=ref::width[l]*ref::rank[l];add("V"+std::to_string(l),next,n);next+=n;
    }
    require(next==d.fit,"wrong mixing layout");
    for (int i=0;i<d.species;++i) {
        auto type=std::to_string(i);
        add("embedding."+type,d.emb+32*i,32,active.count(i));
        add("composition."+type,d.composition+16*i,16,active.count(i));
        for (int h=0;h<d.heads;++h) {
            int row=h*d.species+i;
            bool live=h==f.head_id && active.count(i);
            add("readout."+type,d.w+256*row,256,live);
            add("linear."+type,d.v+393*row,393,live);
        }
    }
    add("gate.W1",d.g1,16*32);add("gate.b1",d.a1,32);
    add("gate.W2",d.g2,32*8);add("gate.b2",d.a2,8);
    for (int k=0;k<16;++k) {
        std::string tag="e"+std::to_string(k/2)+".s"+std::to_string(k%2);
        int row=0;
        for (int rows:{99,98,98,98}) {
            add(tag+".q"+std::to_string(row),d.w1+128*(425*k+row),128*rows);
            row+=rows;
        }
        add(tag+".type",d.w1+128*(425*k+393),32*128);
        add(tag+".b1",d.b1+k*128,128);
        for (int j=0;j<2;++j) add(tag+".W2."+std::to_string(j),d.w2+128*(256*k+128*j),128*128);
        add(tag+".b2",d.b2+k*128,128);
    }
    out.push_back(std::move(zero));
    std::vector<unsigned char> covered(d.total);
    for (auto& b:out) for (int i:b.coefficients) require(!covered.at(i)++,"overlapping derivative blocks");
    require(std::all_of(covered.begin(),covered.end(),[](auto n){return n==1;}),"missing derivative block");
    return out;
}

// Fixed residuals exclude E0 and the core. Work with differences of losses,
// factored before summation; the P vector loss uses a difference of norms.
struct Targets {
    double e,vol;
    int n;
    Values f,w;
    bool paper;
    Targets(const Frame& x,Prediction y,bool mode):e(y.e-.13*x.n),vol(x.vol),n(x.n),f(std::move(y.f)),w(std::move(y.w)),paper(mode) {
        for (int i=0;i<3*n;++i) f[i]-=.31*std::sin(1.37*(i+1));
        for (int i=0;i<6;++i) w[i]-=(i%2?-.21:.19)*n;
    }
    template<class T> void upload_to(DevBatch<T>& b) const {
        T energy=e;
        upload(b.fr_Eref,&energy,1);
        upload(b.at_Fref,std::vector<T>(f.begin(),f.end()).data(),f.size());
        upload(b.fr_Sref,std::vector<T>(w.begin(),w.end()).data(),6);
    }
    V3 difference(const Prediction& a,const Prediction& b) const {
        auto square=[](double x,double y,double t){return (x-y)*((x-t)+(y-t));};
        auto l1=[](double x,double y,double t){return (x>=t)==(y>=t)?(x>=t?x-y:y-x):std::abs(x-t)-std::abs(y-t);};
        V3 v{};
        v[0]=paper?20*l1(a.e,b.e,e)/n:square(a.e,b.e,e)/(n*n);
        for (int i=0;i<3*n;i+=3) {
            double change=0;
            for (int j=i;j<i+3;++j) change+=square(a.f[j],b.f[j],f[j]);
            auto norm=[&](const Values& y){return std::hypot(y[i]-f[i],y[i+1]-f[i+1],y[i+2]-f[i+2]);};
            v[1]+=20*change/(paper?n*(norm(a.f)+norm(b.f)):36.);
        }
        for (int i=0;i<6;++i) v[2]+=paper?5*l1(a.w[i],b.w[i],w[i])/(6*n):100*square(a.w[i],b.w[i],w[i])/(6*vol*vol);
        return v;
    }
};
template<class R> void configure(LoupFModel<R>& m,bool paper) {
    m.objective={paper,paper,paper};m.force_sites=paper?0:12;
}
template<class R> Gradients mixed(LoupFModel<R>& m,DevBatch<R>& b,const Targets& t) {
    configure(m,t.paper);t.upload_to(b);
    Gradients out;
    for (int j=0;j<3;++j) {
        double loss=m.forward_backward_loss(b,j==0?(t.paper?20:1):0,j==1?20:0,j==2?(t.paper?5:100):0);
        require(loss>0 && std::isfinite(loss),"inactive objective");
        auto g=download(m.d_gP,m.cfg.off.total);
        if constexpr (std::is_same_v<R,double>) out[j]=std::move(g);
        else out[j].assign(g.begin(),g.end());
    }
    return out;
}
void check_blocks(Probe& p,LoupFModel<float>& fast,const Frame& f,bool paper,const Layout& d) {
    Targets t(f,p.predict(),paper);
    auto g=mixed(p.model,p.batch,t);
    DevBatch<float> fb;
    fb.upload({&f},p.ck.vocab);
    auto fp=mixed(fast,fb,t);
    const auto& w=p.ck.dE;
    for (auto& b:blocks_m(d,f)) {
        const auto& idx=b.coefficients;
        if (!b.active) {
            double dead=0;
            for (int i:idx) for (int j=0;j<3;++j) dead=std::max({dead,magnitude(g[j][i]),magnitude(fp[j][i])});
            std::printf("inactive count=%zu peak=%.12g",idx.size(),dead);gate(dead==0);
            continue;
        }
        const int offset=idx.front(),size=int(idx.size());
        for (int j=0;j<3;++j) {
            double norm=0,err=0,bias=0;
            for (int i:idx) {
                double x=g[j][i],delta=fp[j][i]-x;
                norm+=x*x;err+=delta*delta;bias+=delta*((x>0)-(x<0));
            }
            norm=std::sqrt(norm);err=std::sqrt(err);
            std::printf("precision block=%s seed=%s norm=%.12g relL2=%.12g signed=%.12g",b.name.c_str(),channel[j],norm,err/norm,bias/size);
            gate(norm>0 && std::isfinite(norm) && err<=5e-4*norm+1e-7);
        }
        Values v(size),trial(size);
        for (int dir=0;dir<2;++dir) {
            double norm=0;
            for (int k=0;k<size;++k) {v[k]=std::sin((offset+k+1)*(dir?.917:1.715));norm+=v[k]*v[k];}
            norm=std::sqrt(norm);
            V3 ad{};
            for (int k=0;k<size;++k) {
                v[k]/=norm;
                for (int j=0;j<3;++j) ad[j]+=v[k]*g[j][offset+k];
            }
            auto at=[&](double h) {
                for (int k=0;k<size;++k) trial[k]=w[offset+k]+h*v[k];
                upload(p.model.d_P+offset,trial.data(),size);
                return p.predict();
            };
            const double h=1e-3;
            auto coarse=t.difference(at(h),at(-h));
            auto fine=t.difference(at(.5*h),at(-.5*h));
            upload(p.model.d_P+offset,w.data()+offset,size);
            for (int j=0;j<3;++j) {
                double fd=(8*fine[j]-coarse[j])/(6*h),rel=magnitude(fd-ad[j])/std::max(1e-4,std::abs(fd));
                std::printf("fd block=%s dir=%d seed=%s ad=%.12g fd=%.12g relative=%.12g",b.name.c_str(),dir,channel[j],ad[j],fd,rel);
                gate(rel<1e-6);
            }
        }
    }
}

struct Packed {
    Values e,f,w,g,alpha;
    double loss;
};
Packed fetch(Probe& p) {
    auto& m=p.model;
    Packed y;
    y.e=download(m.d_E,p.batch.B);y.f=download(m.d_F,3*p.batch.N);y.w=download(m.d_W6,6*p.batch.B);
    y.g=download(m.d_gP,m.cfg.off.total);y.loss=download(m.d_loss,1)[0];
    for (int i=0;i<p.batch.B;++i) {
        auto a=alpha(p,i);
        y.alpha.insert(y.alpha.end(),a.begin(),a.end());
    }
    return y;
}
Packed packed(Probe& p,const Frames& fs,const V3& lambda) {
    p.batch.upload(fs,p.ck.vocab);
    p.model.eval_primal(p.batch,p.model.d_P);
    auto energies=download(p.model.d_E,p.batch.B);
    auto force=download(p.model.d_F,3*p.batch.N);
    auto w=download(p.model.d_W6,6*p.batch.B);
    int offset=0;
    for (size_t j=0;j<fs.size();++j) {
        for (int i=0;i<3*fs[j]->n;++i) force[offset++]-=.31*std::sin(1.37*(i+1));
        energies[j]-=.13*fs[j]->n;
        for (int i=0;i<6;++i) w[6*j+i]-=(i%2?-.21:.19)*fs[j]->n;
    }
    upload(p.batch.fr_Eref,energies.data(),energies.size());
    upload(p.batch.at_Fref,force.data(),force.size());
    upload(p.batch.fr_Sref,w.data(),w.size());
    p.model.forward_backward_loss_async(p.batch,lambda[0],lambda[1],lambda[2]);
    return fetch(p);
}
void compare(const char* label,const Packed& x,const Packed& y) {
    double de=maxdiff(x.e,y.e),df=maxdiff(x.f,y.f),dw=maxdiff(x.w,y.w),da=maxdiff(x.alpha,y.alpha);
    double dg=maxdiff(x.g,y.g),dl=magnitude(x.loss-y.loss);
    std::printf("%s E=%.12g F=%.12g W=%.12g alpha=%.12g gradient=%.12g loss=%.12g",label,de,df,dw,da,dg,dl);
    gate(std::max({de,df,dw,da,dl})<1e-11 && dg<1e-10);
}
void isolate(Probe& p,bool paper) {
    configure(p.model,paper);
    Frame a=fixture(),b=a,c=a,s;
    b.pos[1]+=.31; b.pos[8]-=.12;
    for (int& z:c.Z) z=z==8?14:8;
    s.Z={8};s.n=1;s.pos={0,0,0};
    prepare(p,a,0);prepare(p,b,0);prepare(p,c,1);prepare(p,s,1);
    a.weight=.625;b.weight=1.125;c.weight=1.75;s.weight=.375;
    auto solo=[&](const Frames& fs) {
        int e=0,n=0,w=0;
        for (auto f:fs) {e+=f->has_E;n+=f->has_F?f->n:0;w+=f->has_S;}
        // P is B times the labelled mean. A separately evaluated frame
        // therefore has a different coefficient for each loss channel.
        Packed sum;
        sum.loss=0;sum.g.assign(p.ck.cfg.off.total,0.);
        double count=fs.size();
        for (auto f:fs) {
            V3 weights=paper?V3{e?20*count/e:0,n?20*count*f->n/n:0,w?5*count/w:0}:V3{1,20,100};
            auto x=packed(p,{f},weights);
            auto add=[](Values& y,const Values& z){y.insert(y.end(),z.begin(),z.end());};
            add(sum.e,x.e);add(sum.f,x.f);add(sum.w,x.w);add(sum.alpha,x.alpha);
            for (size_t j=0;j<x.g.size();++j) sum.g[j]+=x.g[j];
            sum.loss+=x.loss;
        }
        return sum;
    };
    const V3 weights=paper?V3{20,20,5}:V3{1,20,100};
    Frames first={&a,&b,&c,&s};
    auto ref=solo(first),y=packed(p,first,weights);
    compare("packed",ref,y);
    double same=0,different=0;
    for (int j=0;j<8;++j) {
        same=std::max(same,magnitude(y.alpha[j]-y.alpha[8+j]));
        different=std::max(different,magnitude(y.alpha[j]-y.alpha[16+j]));
    }
    std::printf("composition same=%.12g different=%.12g rearranged_E=%.12g",same,different,magnitude(y.e[0]-y.e[1]));
    gate(same<1e-13 && different>1e-8 && magnitude(y.e[0]-y.e[1])>1e-9);
    auto& m=p.model;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    auto stream=cudaStreamPerThread;
    LFG1_CUDA_CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
    m.forward_backward_loss_async(p.batch,weights[0],weights[1],weights[2]);
    LFG1_CUDA_CHECK(cudaStreamEndCapture(stream,&graph));
    LFG1_CUDA_CHECK(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0));
    LFG1_CUDA_CHECK(cudaGraphDestroy(graph));
    auto replay=[&](const Packed& expected) {
        LFG1_CUDA_CHECK(cudaMemsetAsync(m.d_mirap_merged,0xff,p.batch.B*stride*sizeof(double),stream));
        LFG1_CUDA_CHECK(cudaMemsetAsync(m.d_gP,0xff,m.cfg.off.total*sizeof(double),stream));
        LFG1_CUDA_CHECK(cudaGraphLaunch(exec,stream));
        compare("graph",expected,fetch(p));
    };
    replay(y);
    c.has_E=false;a.has_F=false;s.has_S=false;b.weight=0;
    Frames reverse={&s,&c,&b,&a};
    auto single=solo(reverse),changed=packed(p,reverse,weights);
    compare("packed",single,changed);
    replay(changed);
    LFG1_CUDA_CHECK(cudaGraphExecDestroy(exec));
}

void replication(Probe& p) {
    auto f=fixture();prepare(p,f,0);
    auto y=p.predict();auto a=alpha(p,0);
    auto q=f;
    for (int i=0;i<f.n;++i) {
        q.Z.push_back(f.Z[i]);
        for (int k=0;k<3;++k) q.pos.push_back(f.pos[3*i+k]+f.cell[k]);
    }
    q.n*=2;
    for (int k=0;k<3;++k) q.cell[k]*=2;
    prepare(p,q,0);auto z=p.predict();
    double df=0,dw=0,de=magnitude(z.e-2*y.e),da=maxdiff(alpha(p,0),a);
    for (int k=0;k<3*q.n;++k) df=std::max(df,magnitude(z.f[k]-y.f[k%(3*f.n)]));
    for (int k=0;k<6;++k) dw=std::max(dw,magnitude(z.w[k]-2*y.w[k]));
    std::printf("replication E=%.12g F=%.12g W=%.12g alpha=%.12g",de,df,dw,da);
    gate(std::max({de,df,dw,da})<1e-11);
}

// The third neighbor gives the angular moments a nonzero background as the
// moving Si crosses 5 Å; it is always outside the moving atom's 6 Å shell.
// One-sided fourth-order slopes avoid straddling a merely C1 envelope.
void boundaries(Probe& p) {
    Frame f;
    f.n=3;f.Z={8,14,22};f.pos={0,0,0,5,0,0,-1.42,1.27,.13};
    f.cell[0]=f.cell[4]=f.cell[8]=24;
    for (double cutoff:{5.,6.}) {
        auto energy=[&](double r) {
            f.pos[3]=r;
            return cpu(p,f,p.ck.dE).energy;
        };
        for (double delta:{-.025,0.,.025}) {
            double r=cutoff+delta;
            f.pos[3]=r;prepare(p,f,0);
            auto y=p.predict();
            auto q=inputs(p,f,y,p.ck.dE);
            double center=energy(r),worst=0;
            for (double h:{-.001,.001}) {
                double d=(-25*center+48*energy(r+h)-36*energy(r+2*h)+16*energy(r+3*h)-3*energy(r+4*h))/(12*h);
                worst=std::max(worst,magnitude(d+y.f[3]));
            }
            double angular=0;
            for (int i=24;i<391;++i) angular=std::max(angular,magnitude(q[393+i]));
            bool shell=(r<5?angular>0:angular==0) && (r<6?magnitude(y.f[3])>1e-10:y.f[3]==0);
            std::printf("boundary r=%.5g force=%.12g angular=%.12g error=%.12g",r,y.f[3],angular,worst);
            gate(shell && worst<1e-8);
        }
    }
}

void qualify(const Checkpoint& start,const Checkpoint& ck,bool paper,char** argv) {
    require(start.vocab.mirap_stats==ck.vocab.mirap_stats && start.vocab.e0==ck.vocab.e0 &&
        start.vocab.head_names==ck.vocab.head_names && start.vocab.sp_z==ck.vocab.sp_z,"S12, E0 or vocabulary drift");
    Layout d(ck.cfg.S,ck.cfg.n_heads);
    std::printf("recipe=%s params=%d\n",paper?"P":"C",d.total);
    Probe p(ck);
    LoupFModel<float> fast;
    fast.init(ck.cfg,ck.vocab,1);fast.cfg=ck.cfg;
    std::vector<float> fp(ck.dE.begin(),ck.dE.end());
    upload(fast.d_P,fp.data(),fp.size());
    for (auto [off,n]:{std::pair{d.w1,425*256},std::pair{d.w2,256*256}}) {
        double smallest=1e300;
        for (int k=0;k<8;++k) for (int j=0;j<k;++j) {
            double diff=0;
            for (int i=0;i<n;++i) diff=std::max(diff,magnitude(ck.dE[off+k*n+i]-ck.dE[off+j*n+i]));
            smallest=std::min(smallest,diff);
        }
        std::printf("expert offset=%d min_gap=%.12g",off,smallest);gate(smallest>1e-10);
    }
    for (int id=0;id<3;++id) {
        auto base=id?load_extxyz(argv[3+id],"matpes").at(0):fixture();
        for (int contact:{0,1}) {
            Frame f=base;
            if (contact) md::contact(f,6.,.8);
            prepare(p,f,id?0:contact);
            auto y=p.predict();
            auto q=inputs(p,f,y,ck.dE);
            slopes(p,f,y,ck.dE,!id);
            if (!id) {
                counterfactual(p,d,f,y,q);
                check_blocks(p,fast,f,paper,d);
            }
            symmetry(p,f,y);
        }
    }
    isolate(p,paper);replication(p);boundaries(p);
}
} // namespace

int main(int argc,char** argv) try {
    if (argc!=6) throw std::runtime_error("usage: mirap_m_check epoch0.loupf trained-C.loupf trained-P.loupf sto-40.xyz Si12O4.xyz");
    auto start=load_m(argv[1]),c=load_m(argv[2]),p=load_m(argv[3]);
    require(c.dE!=p.dE,"duplicated trained EMA");
    Layout d(start.cfg.S,start.cfg.n_heads);
    for (auto w:{&start.dP,&start.dE}) {
        require(std::all_of(w->begin()+d.w,w->end(),[](double x){return x==0;}),"nonzero readout at initialization");
        for (auto [off,n]:{std::pair{d.w1,425*256},std::pair{d.w2,256*256}})
            for (int k=1;k<8;++k) require(std::equal(w->begin()+off,w->begin()+off+n,w->begin()+off+n*k),"unequal initial experts");
    }
    qualify(start,c,false,argv);qualify(start,p,true,argv);
    std::printf("mirap_m_check %s\n",passed?"PASS":"FAIL");
    return passed?0:2;
} catch (const std::exception& e) {
    std::fprintf(stderr,"mirap_m_check: %s\n",e.what());return 1;
}
