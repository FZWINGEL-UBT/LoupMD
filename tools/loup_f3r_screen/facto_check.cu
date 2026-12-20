// SPDX-License-Identifier: GPL-2.0-only
// Independent numerical checks for the FACTO-S reconstruction, NOT upstream
// weight parity. Liu et al., https://arxiv.org/abs/2611.03276v2 §2.1/Table A1.
#include "ace_checks.cuh"
#include "facto_oracle.cuh"

namespace {
namespace host=facto_oracle;
using host::Layout;
constexpr int scalar=host::D,tensor=host::M,channels=host::C,layers=host::K;
using Frames=std::vector<const Frame*>;

Checkpoint load_facto(const char* path) {
    Checkpoint ck;
    std::string err;
    if (!LoupFModel<double>::read_ckpt_file(path,ck,&err)) throw std::runtime_error(err);
    const auto& c=ck.cfg;
    require(c.facto_s==1 && c.zbl_on==4 && c.S==83 && c.n_heads==2 && c.rc1==6 &&
            c.off.total==Layout(c.S,c.n_heads,0).total,"expected two-head V48 FACTO-S reconstruction");
    for (double v:ck.dE) magnitude(v);
    return ck;
}
void prepare(Probe& p,Frame& f,int head) {
    assign_frame(f,p.ck.vocab);
    f.head_id=head;f.head_name=p.ck.vocab.head_names[head];
    p.geometry(f);
}
Layout layout(const Probe& p,const Frame& f) {return {p.ck.cfg.S,p.ck.cfg.n_heads,f.head_id};}
double peak(const Values& y) {
    double n=0;
    for (double v:y) n=std::max(n,magnitude(v));
    return n;
}
Frame cluster(std::vector<int> z,Values pos) {
    Frame f;
    f.n=int(z.size());f.Z=std::move(z);f.pos=std::move(pos);
    std::fill_n(f.cell,9,0.);f.cell[0]=f.cell[4]=f.cell[8]=24.;
    return f;
}

// Inspect the forward tape before any VJP is allowed to reuse its storage.
// Compare signed components as well as each degree's normalization. The
// convention here is m=-l..l, sin then cos, no Condon-Shortley phase.
void trace(Probe& p,const Frame& f,const Values& params,const Prediction& y,int cut=0,bool octahedron=false) {
    auto d=layout(p,f);
    auto z=host::evaluate(f,d,params.data(),true);
    auto& m=p.model;
    m.eval_primal(p.batch,m.d_P,false);
    auto& a=m.facto.atoms;
    double dh=maxdiff(z.initial,download(a.h[0].v,f.n*scalar)),dx=0,dn=0,dt=0,du=0,dd=0;
    double live[5]{},center[5]{};
    for (int t=0;t<layers;++t) {
        auto& step=z.step[t];
        dh=std::max(dh,maxdiff(step.h,download(a.h[t+1].v,f.n*scalar)));
        dx=std::max(dx,maxdiff(step.x,download(a.b[t].x.v,f.n*scalar)));
        dn=std::max(dn,maxdiff(step.norm_h,download(a.b[t].hn.v,f.n*scalar)));
        if (!t) continue;
        auto raw=download(a.tensor[t].v,f.n*tensor);
        dd=std::max(dd,maxdiff(step.feedback,download(a.b[t].dot.v,f.n*channels)));
        dt=std::max(dt,maxdiff(z.step[t-1].t,raw));
        for (int l=1;l<=4;++l) {
            int n=(2*l+1)*host::width[l];
            auto norm=download(a.b[t].tn[l-1].v,f.n*n);
            for (int i=0;i<f.n;++i) for (int j=0;j<n;++j) {
                int k=i*tensor+host::components[l]+j;
                live[l]=std::max(live[l],magnitude(raw[k]));
                if (!i) center[l]=std::max(center[l],magnitude(raw[k]));
                du=std::max(du,magnitude(step.norm_t[k]-norm[i*n+j]));
            }
        }
    }
    double de=magnitude(z.energy-y.e),dc=magnitude(z.core-f.E_zbl);
    double forward=magnitude(z.energy-download(m.d_E,1)[0]);
    std::printf("oracle n=%d head=%d cut=%d E=%.12g core=%.12g h=%.12g x=%.12g hnorm=%.12g T=%.12g Tnorm=%.12g dot=%.12g forward=%.12g",f.n,f.head_id,cut,de,dc,dh,dx,dn,dt,du,dd,forward);
    gate(std::max({de,dc,dh,dx,dn,dt,du,dd,forward})<1e-11);
    for (int l=1;l<=4;++l) {
        std::printf("activation degree=%d peak=%.12g center=%.12g",l,live[l],center[l]);
        gate((cut==l?live[l]==0:live[l]>1e-10) && (!octahedron || (l==4?center[l]>1e-10:center[l]<1e-12)));
    }
    if (!cut && !octahedron && f.n==7) {
        double uncoupled=host::evaluate(f,d,params.data(),false,false).energy;
        double gap=magnitude(uncoupled-y.e);
        std::printf("remove_nu E_gap=%.12g",gap);gate(gap>1e-9);
    }
}

// Compare derivatives of the independent host energy, including lattice
// derivatives (the off-diagonal entries are simple shear, not twice shear).
void slopes(const Probe& p,const Frame& f,const Prediction& y,bool full) {
    auto d=layout(p,f);
    int strongest=0;
    for (int i=1;i<3*f.n;++i) if (magnitude(y.f[i])>magnitude(y.f[strongest])) strongest=i;
    for (int key=-3*f.n;key<6;++key) {
        if (key<0 && !full && -key-1!=strongest) continue;
        auto at=[&](double h) {
            Frame q;
            q.n=f.n;q.sp=f.sp;q.Z=f.Z;q.pos=f.pos;
            std::copy_n(f.cell,9,q.cell);
            if (key<0) q.pos[-key-1]+=h;
            else {
                int a=ab[key][0],b=ab[key][1];
                for (int j=0;j<f.n;++j) q.pos[3*j+a]+=h*f.pos[3*j+b];
                for (int j=0;j<3;++j) q.cell[3*j+a]+=h*f.cell[3*j+b];
            }
            auto z=host::evaluate(q,d,p.ck.dE.data());
            return std::array<double,2>{z.energy,z.core};
        };
        double h=key<0?4e-4:8e-5;
        auto large=at(h),small=at(.5*h),neg_large=at(-h),neg_small=at(-.5*h);
        auto fd=[&](int i){return (8*(small[i]-neg_small[i])-(large[i]-neg_large[i]))/(6*h);};
        double ad=key<0?-y.f[-1-key]:y.w[key],core=key<0?-f.F_zbl[-1-key]:f.W_zbl[key];
        double err=magnitude(fd(0)-ad)/std::max(1e-6,std::abs(fd(0)));
        double dz=magnitude(fd(1)-core)/std::max(1.,std::abs(fd(1)));
        std::printf("geometry key=%d ad=%.12g fd=%.12g relative=%.12g core=%.12g",key,ad,fd(0),err,dz);
        gate(err<1e-6 && dz<1e-6);
    }
}
void interventions(Probe& p,const Frame& f,const Prediction& y) {
    auto d=layout(p,f);
    auto& w=p.ck.dE;
    auto trial=w;
    auto* v=p.model.d_P;
    auto change=[&](int offset,int size) {
        upload(v+offset,trial.data()+offset,size);
        return p.predict();
    };
    for (int l=1;l<=4;++l) {
        for (int k=0;k<32;++k) std::fill_n(trial.data()+d.radial+k*624+384+host::first[l],host::width[l],0.);
        auto z=change(d.radial,32*624);
        trace(p,f,trial,z,l);
        double de=magnitude(z.e-y.e),df=maxdiff(z.f,y.f),dw=maxdiff(z.w,y.w);
        std::printf("zero_xi degree=%d E=%.12g F=%.12g W=%.12g",l,de,df,dw);
        gate(std::min({de,df,dw})>1e-10);
        std::copy_n(w.data()+d.radial,32*624,trial.data()+d.radial);
    }
    upload(v+d.radial,w.data()+d.radial,32*624);
    // Eq. (12) deletes the last B intercept exactly. Perturbing it must
    // affect both h and h_iso identically and leave all observables fixed.
    int gauge=d.layer[4].babp+scalar;
    for (int i=0;i<scalar;++i) trial[gauge+i]+=std::sin(1.+i);
    auto z=change(gauge,scalar);
    double gap=std::max({magnitude(z.e-y.e),maxdiff(z.f,y.f),maxdiff(z.w,y.w)});
    std::printf("last_B_bias gap=%.12g",gap);gate(gap<1e-11);
    upload(v+gauge,w.data()+gauge,scalar);
}

void boundaries(Probe& p) {
    auto f=cluster({8,14,22},{0,0,0,1,0,0,-1.42,1.27,.13});
    for (double r:{.8,.975,1.,1.025,5.975,6.,6.025}) {
        f.pos[3]=r;prepare(p,f,0);
        auto y=p.predict();auto d=layout(p,f);
        auto at=[&](double h) {f.pos[3]=r+h;return host::evaluate(f,d,p.ck.dE.data()).energy;};
        double worst=0,center=at(0.);
        // At Rs the C3 envelope has a discontinuous fourth derivative.
        // Extrapolate independently from each side; never straddle the join.
        for (double h:{-.0005,.0005}) {
            double one=at(h)-center,two=at(2*h)-center;
            double coarse=(48*one-36*two+16*(at(3*h)-center)-3*(at(4*h)-center))/(12*h);
            double fine=(48*(at(.5*h)-center)-36*one+16*(at(1.5*h)-center)-3*two)/(6*h);
            double fd=(16*fine-coarse)/15;
            worst=std::max(worst,magnitude(fd+y.f[3]));
        }
        std::printf("boundary r=%.4g force=%.12g abs=%.12g",r,y.f[3],worst);
        gate(magnitude(center-y.e)<1e-11 && worst<1e-8 && (r>=6?y.f[3]==0:magnitude(y.f[3])>1e-12));
    }
    auto oct=cluster({8,14,14,14,14,14,14},{0,0,0, 2,0,0,-2,0,0, 0,2,0,0,-2,0, 0,0,2,0,0,-2});
    prepare(p,oct,1);
    double err=host::addition_error(host::images(oct));
    std::printf("addition octahedron=%.12g",err);gate(err<1e-13);
    trace(p,oct,p.ck.dE,p.predict(),0,true);
}

enum class Role { live, absent, gauge, shift };
struct Tile {
    std::string name;
    int start,rows,cols,pitch;
    Role role;
    int index(int j) const {return start+(j/cols)*pitch+j%cols;}
};

// Split the fused matrices at semantic boundaries before tiling. The final
// layout coverage assertion includes inactive features, not only live rows.
std::vector<Tile> partitions(const Layout& d,const Frame& f,int species,int heads) {
    std::vector<Tile> out;
    using std::to_string;
    auto matrix=[&](std::string name,int off,int height,int width,int stride,Role role=Role::live) {
        for (int i=0;i<height;i+=128) for (int j=0;j<width;j+=128)
            out.push_back({name+"."+to_string(i)+"."+to_string(j),off+stride*i+j,
                           std::min(height-i,128),std::min(width-j,128),stride,role});
    };
    auto vec=[&](std::string name,int off,int width,Role role=Role::live) {
        out.push_back({std::move(name),off,1,width,width,role});
    };
    matrix("rho",d.radial,32,scalar,624);
    vec("rho_bias",d.bradial,scalar);
    for (int l=1;l<=4;++l)
        matrix("xi"+to_string(l),d.radial+scalar+host::first[l],32,host::width[l],624);
    bool active[31]{};
    for (int z:f.Z) {
        double feature[31];
        require(loup_f::facto::reconstructed_element(z,feature),"element missing");
        for (int k=0;k<31;++k) active[k]|=feature[k]!=0;
    }
    for (int k=0;k<31;++k)
        vec("element"+to_string(k),d.elem+scalar*k,scalar,active[k]?Role::live:Role::absent);
    vec("element_bias",d.belem,scalar);
    for (int t=0;t<layers;++t) {
        const auto& a=d.layer[t];
        std::string tag="t"+to_string(t)+".";
        vec(tag+"gamma",a.gh,scalar);
        auto affine=[&](const std::string& name,int w,int b,int cols,int pitch,Role role=Role::live) {
            matrix(tag+name,w,scalar,cols,pitch);
            vec(tag+name+"_bias",b,cols,role);
        };
        affine("Q",a.qkv,a.bqkv,scalar,640);
        affine("K",a.qkv+384,a.bqkv+384,128,640);
        affine("V",a.qkv+512,a.bqkv+512,128,640);
        affine("X",a.x,a.bx,scalar,scalar);
        int cols=t==0?624:t==4?768:1008;
        if (t) affine("A",a.abp,a.babp,scalar,cols);
        affine("B",a.abp+(t?384:0),a.babp+(t?384:0),scalar,cols,t==4?Role::gauge:Role::live);
        for (int l=1;l<=4;++l) {
            int k=host::first[l],n=host::width[l];
            auto suffix=to_string(l);
            if (t<4) {
                int off=cols-channels+k;
                affine("P"+suffix,a.abp+off,a.babp+off,n,cols);
            }
            if (!t) continue;
            vec(tag+"gain"+suffix,a.gt+k,n);
            matrix(tag+"U"+suffix,a.uv[l],n,n,2*n);
            matrix(tag+"V_tensor"+suffix,a.uv[l]+n,n,n,2*n);
            matrix(tag+"feedback"+suffix,a.f+k*scalar,n,scalar,scalar);
        }
        if (t) vec(tag+"feedback_bias",a.bf,scalar);
    }
    std::set<int> present(f.sp.begin(),f.sp.end());
    for (int h=0;h<heads;++h) {
        Layout head(species,heads,h);
        auto tag="h"+to_string(h)+".";
        for (int t=0;t<layers;++t)
            vec(tag+"readout"+to_string(t),head.readout+t*scalar,scalar,h==f.head_id?Role::live:Role::absent);
        for (int s=0;s<species;++s) {
            bool live=h==f.head_id && present.count(s);
            vec(tag+"scale"+to_string(s),head.scale+s,1,live?Role::live:Role::absent);
            vec(tag+"shift"+to_string(s),head.shift+s,1,live?Role::shift:Role::absent);
        }
    }
    std::vector<unsigned char> used(d.total);
    for (const auto& t:out) for (int j=0;j<t.rows*t.cols;++j) ++used.at(t.index(j));
    require(std::all_of(used.begin(),used.end(),[](int n){return n==1;}),"gap/overlap in independent tile partition");
    return out;
}

// Learned residuals are in eV, eV/Å, and virial eV. Fixed E0 and the core
// never enter loss differences. Factor square and norm differences first.
struct Labels {
    Prediction ref;
    int n;
    double vol;
    Labels(const Frame& f,Prediction y):ref(std::move(y)),n(f.n),vol(f.vol) {
        ref.e-=.13*n;
        for (int k=0;k<3*n;++k) ref.f[k]-=.31*std::sin(1.37*(k+1));
        for (int k=0;k<6;++k) ref.w[k]-=(k%2?-.21:.19)*n;
    }
    template<class T> void put(DevBatch<T>& b,int frame=0,int atom=0) const {
        T e=ref.e;
        upload(b.fr_Eref+frame,&e,1);
        auto send=[](T* dst,const Values& src) {
            if constexpr (std::is_same_v<T,double>) upload(dst,src.data(),src.size());
            else upload(dst,std::vector<T>(src.begin(),src.end()).data(),src.size());
        };
        send(b.at_Fref+3*atom,ref.f);
        send(b.fr_Sref+6*frame,ref.w);
    }
    V3 diff(const Prediction& a,const Prediction& b,bool paper) const {
        auto square=[](double x,double y,double t){return (x-y)*((x-t)+(y-t));};
        auto absolute=[](double x,double y,double t){
            return (x>=t)==(y>=t)?(x>=t?x-y:y-x):std::abs(x-t)-std::abs(y-t);
        };
        V3 v{};
        v[0]=paper?20*absolute(a.e,b.e,ref.e)/n:square(a.e,b.e,ref.e)/(n*n);
        for (int i=0;i<3*n;i+=3) {
            double change=0;
            for (int j=i;j<i+3;++j) change+=square(a.f[j],b.f[j],ref.f[j]);
            auto length=[&](const Values& y){return std::hypot(y[i]-ref.f[i],y[i+1]-ref.f[i+1],y[i+2]-ref.f[i+2]);};
            v[1]+=20*change/(paper?n*(length(a.f)+length(b.f)):36.);
        }
        for (int k=0;k<6;++k)
            v[2]+=paper?5*absolute(a.w[k],b.w[k],ref.w[k])/(6*n):100*square(a.w[k],b.w[k],ref.w[k])/(6*vol*vol);
        return v;
    }
};
template<class R> void configure(LoupFModel<R>& m,bool paper) {
    m.objective={paper,paper,paper};m.force_sites=paper?0:12;
}
V3 weights(bool paper) {return paper?V3{20.,20.,5.}:V3{1.,20.,100.};}
template<class R> auto gradient(LoupFModel<R>& m,DevBatch<R>& b,const Labels& t,bool paper) {
    configure(m,paper);t.put(b);
    std::array<std::vector<R>,3> g;
    for (int k=0;k<3;++k) {
        V3 w{};
        w[k]=weights(paper)[k];
        double loss=m.forward_backward_loss(b,w[0],w[1],w[2]);
        require(loss>0 && std::isfinite(loss),"inactive objective");
        g[k]=download(m.d_gP,m.cfg.off.total);
    }
    return g;
}
void directions(Probe& p,const Frame& f,bool paper,LoupFModel<float>& fast) {
    auto d=layout(p,f);
    Labels labels(f,p.predict());
    auto g=gradient(p.model,p.batch,labels,paper);
    DevBatch<float> fb;
    fb.upload({&f},p.ck.vocab);
    auto fp=gradient(fast,fb,labels,paper);
    int inactive=0,live=0;
    double forbidden=0;
    for (const auto& tile:partitions(d,f,p.ck.cfg.S,p.ck.cfg.n_heads)) {
        const int n=tile.rows*tile.cols;
        if (tile.role==Role::absent) {
            for (int i=0;i<n;++i) for (int j=0;j<3;++j) {
                int k=tile.index(i);
                forbidden=std::max({forbidden,magnitude(g[j][k]),magnitude(fp[j][k])});
            }
            inactive+=n;
            continue;
        }
        live+=tile.role!=Role::gauge;
        for (int j=0;j<3;++j) {
            double norm=0,err=0,bias=0;
            for (int i=0;i<n;++i) {
                int k=tile.index(i);
                double x=g[j][k],delta=fp[j][k]-x;
                norm+=x*x;err+=delta*delta;bias+=delta*((x>0)-(x<0));
            }
            norm=std::sqrt(norm);err=std::sqrt(err);
            if (tile.role==Role::gauge || (tile.role==Role::shift && j)) {
                std::printf("null block=%s seed=%s norm=%.12g error=%.12g",tile.name.c_str(),channel[j],norm,err);
                gate(tile.role==Role::gauge?(norm<1e-11 && err<1e-7):(norm==0 && err==0));
                continue;
            }
            if (tile.role==Role::shift) {
                double count=std::count(f.sp.begin(),f.sp.end(),tile.start-d.shift);
                require(magnitude(g[j][tile.start]-(paper?20.:.26)*count/f.n)<1e-12,"shift count");
            }
            std::printf("precision block=%s seed=%s norm=%.12g relL2=%.12g signed=%.12g",tile.name.c_str(),channel[j],norm,norm?err/norm:0.,bias/n);
            gate(norm>0 && std::isfinite(norm) && err<=5e-4*norm+1e-7);
        }
        if (tile.role==Role::gauge) continue;
        const double* w=p.ck.dE.data()+tile.start;
        double* dest=p.model.d_P+tile.start;
        auto transfer=[&](const double* src,int pitch){
            LFG1_CUDA_CHECK(cudaMemcpy2D(dest,tile.pitch*sizeof(double),src,pitch*sizeof(double),
                                         tile.cols*sizeof(double),tile.rows,cudaMemcpyHostToDevice));
        };
        Values v(n),trial(n);
        for (int dir=0;dir<(n==1?1:2);++dir) {
            double norm=0;
            for (int i=0;i<n;++i) {v[i]=std::sin((tile.index(i)+1)*(dir?.917:1.715));norm+=v[i]*v[i];}
            norm=std::sqrt(norm);
            V3 ad{};
            for (int i=0;i<n;++i) {
                v[i]/=norm;
                for (int j=0;j<3;++j) ad[j]+=v[i]*g[j][tile.index(i)];
            }
            auto at=[&](double h) {
                for (int i=0;i<n;++i) trial[i]=p.ck.dE[tile.index(i)]+h*v[i];
                transfer(trial.data(),tile.cols);
                return p.predict();
            };
            const double h=1e-3;
            auto coarse=labels.diff(at(h),at(-h),paper);
            auto fine=labels.diff(at(.5*h),at(-.5*h),paper);
            transfer(w,tile.pitch);
            for (int j=0;j<3;++j) {
                double fd=(8*fine[j]-coarse[j])/(6*h),rel=magnitude(fd-ad[j])/std::max(1e-4,std::abs(fd));
                std::printf("fd block=%s dir=%d seed=%s ad=%.12g fd=%.12g relative=%.12g",tile.name.c_str(),dir,channel[j],ad[j],fd,rel);
                gate(rel<1e-6);
            }
        }
    }
    std::printf("coverage live=%d inactive=%d peak=%.12g",live,inactive,forbidden);gate(forbidden==0);
}

// On an isolated site E-E0 = delta. Every other coefficient, including
// species-dependent scale and every hidden bias, has identically zero pullback.
void isolated(Probe& p,bool paper) {
    for (int h:{0,1}) for (int z:{8,14,22,38}) {
        auto f=cluster({z},{.7,1.3,1.9});
        prepare(p,f,h);
        auto y=p.predict();
        auto d=layout(p,f);
        int target=d.shift+f.sp[0];
        double de=magnitude(y.e-p.ck.dE[target]);
        auto g=gradient(p.model,p.batch,Labels(f,y),paper);
        double miss=magnitude(g[0][target]-(paper?20.:.26));
        g[0][target]=0;
        double leak=std::max({peak(g[0]),peak(g[1]),peak(g[2])});
        std::printf("isolated head=%d Z=%d E=%.12g F=%.12g W=%.12g delta=%.12g leak=%.12g",h,z,de,peak(y.f),peak(y.w),miss,leak);
        gate(std::max({de,miss,leak})<1e-11 && peak(y.f)==0 && peak(y.w)==0);
    }
}

struct BatchResult {
    Values e,f,w,g;
    double loss=0;
};
BatchResult fetch(Probe& p) {
    auto& m=p.model;
    return {download(m.d_E,p.batch.B),download(m.d_F,3*p.batch.N),download(m.d_W6,6*p.batch.B),
            download(m.d_gP,m.cfg.off.total),download(m.d_loss,1)[0]};
}
BatchResult run(Probe& p,const Frames& fs,const V3& lambda) {
    p.batch.upload(fs,p.ck.vocab);
    auto& m=p.model;
    m.eval_primal(p.batch,m.d_P);
    auto energy=download(m.d_E,p.batch.B);
    int atom=0;
    for (int j=0;j<p.batch.B;++j) {
        Prediction y{energy[j],download(m.d_F+3*atom,3*fs[j]->n),download(m.d_W6+6*j,6)};
        Labels(*fs[j],std::move(y)).put(p.batch,j,atom);
        atom+=fs[j]->n;
    }
    m.forward_backward_loss_async(p.batch,lambda[0],lambda[1],lambda[2]);
    return fetch(p);
}
BatchResult separate(Probe& p,const Frames& fs,bool paper) {
    int e=0,n=0,w=0;
    for (auto f:fs) {e+=f->has_E;n+=f->has_F?f->n:0;w+=f->has_S;}
    BatchResult sum;
    sum.g.assign(p.ck.cfg.off.total,0.);
    double count=fs.size();
    for (auto f:fs) {
        // P uses B times the labelled mean, not the sum of frame means.
        V3 lambda=paper?V3{e?20*count/e:0,n?20*count*f->n/n:0,w?5*count/w:0}:weights(false);
        auto y=run(p,{f},lambda);
        auto append=[](Values& a,const Values& b){a.insert(a.end(),b.begin(),b.end());};
        append(sum.e,y.e);append(sum.f,y.f);append(sum.w,y.w);
        for (size_t j=0;j<y.g.size();++j) sum.g[j]+=y.g[j];
        sum.loss+=y.loss;
    }
    return sum;
}
void compare(const char* label,const BatchResult& x,const BatchResult& y) {
    double de=maxdiff(x.e,y.e),df=maxdiff(x.f,y.f),dw=maxdiff(x.w,y.w);
    double dg=maxdiff(x.g,y.g),dl=magnitude(x.loss-y.loss);
    std::printf("%s E=%.12g F=%.12g W=%.12g gradient=%.12g loss=%.12g",label,de,df,dw,dg,dl);
    gate(std::max({de,df,dw,dl})<1e-11 && dg<1e-10);
}
void packed(Probe& p,bool paper) {
    auto& m=p.model;
    configure(m,paper);
    auto a=fixture(),b=a,c=cluster({8,8,14},{0,0,0,.8,0,0,1.3,1.5,.4}),s=cluster({14},{0,0,0});
    prepare(p,a,0);prepare(p,b,1);prepare(p,c,1);prepare(p,s,0);
    a.weight=.625;b.weight=1.125;c.weight=1.75;s.weight=.375;
    auto w=weights(paper);
    Frames fs={&a,&b,&c,&s};
    auto ref=separate(p,fs,paper),y=run(p,fs,w);
    compare("packed",ref,y);
    double gap=magnitude(y.e[0]-y.e[1]);
    std::printf("head_gap dE=%.12g",gap);gate(gap>1e-9);
    auto stream=cudaStreamPerThread;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    LFG1_CUDA_CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
    m.forward_backward_loss_async(p.batch,w[0],w[1],w[2]);
    LFG1_CUDA_CHECK(cudaStreamEndCapture(stream,&graph));
    LFG1_CUDA_CHECK(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0));
    LFG1_CUDA_CHECK(cudaGraphDestroy(graph));
    auto replay=[&](const BatchResult& expected) {
        auto& tape=m.facto.atoms;
        int nt=p.batch.N+m.cfg.S;
        LFG1_CUDA_CHECK(cudaMemsetAsync(tape.h[0].v,0xff,nt*scalar*sizeof(double),stream));
        LFG1_CUDA_CHECK(cudaMemsetAsync(tape.tensor[1].v,0xff,nt*tensor*sizeof(double),stream));
        LFG1_CUDA_CHECK(cudaMemsetAsync(m.d_gP,0xff,m.cfg.off.total*sizeof(double),stream));
        LFG1_CUDA_CHECK(cudaGraphLaunch(exec,stream));
        compare("graph",expected,fetch(p));
    };
    replay(y);
    c.has_E=false;a.has_F=false;s.has_S=false;b.weight=0;
    Frames reverse={&s,&c,&b,&a};
    auto singles=separate(p,reverse,paper),changed=run(p,reverse,w);
    compare("packed",singles,changed);
    replay(changed);
    LFG1_CUDA_CHECK(cudaGraphExecDestroy(exec));
}
void replicate(Probe& p) {
    auto f=fixture();prepare(p,f,0);
    auto y=p.predict();
    auto q=f;
    for (int i=0;i<f.n;++i) {
        q.Z.push_back(f.Z[i]);
        for (int k=0;k<3;++k) q.pos.push_back(f.pos[3*i+k]+f.cell[k]);
    }
    q.n*=2;
    for (int k=0;k<3;++k) q.cell[k]*=2;
    prepare(p,q,0);auto z=p.predict();
    double df=0,dw=0,de=magnitude(z.e-2*y.e);
    for (int k=0;k<3*q.n;++k) df=std::max(df,magnitude(z.f[k]-y.f[k%(3*f.n)]));
    for (int k=0;k<6;++k) dw=std::max(dw,magnitude(z.w[k]-2*y.w[k]));
    std::printf("replication E=%.12g F=%.12g W=%.12g",de,df,dw);
    gate(std::max({de,df,dw})<1e-11);
}

// The two split-plane layouts use different cuBLAS paths. Check the adjoint
// ordering and accumulation with rectangular, exactly representable data.
template<class R> void gemm(R* scratch) {
    namespace fc=loup_f::facto;
    fc::Gemm g;
    g.init(cudaStreamPerThread);
    constexpr int n=3,a=5,b=7;
    for (int pad:{0,4}) {
        auto alloc=scratch;
        auto pair=[&](int size,bool flip) {
            R *v=alloc,*d=v+size+pad;
            alloc=d+size;
            return flip?fc::View<R>{d,v}:fc::View<R>{v,d};
        };
        auto x=pair(n*a,false),y=pair(n*b,false),by=pair(n*b,true),bx=pair(n*a,true);
        R *w=alloc,*gw=alloc+a*b;
        auto fill=[](R* v,int size,int seed) {
            std::vector<R> values(size);
            for (int i=0;i<size;++i) values[i]=R((seed*(i+3))%29-13)/16;
            upload(v,values.data(),size);
            return values;
        };
        auto xv=fill(x.v,n*a,3),xd=fill(x.d,n*a,7),yv=fill(by.v,n*b,11),yd=fill(by.d,n*b,13);
        auto matrix=fill(w,a*b,17),expect=fill(gw,a*b,19);
        g.forward(n,a,b,x,w,y);
        g.reverse(n,a,b,x,w,by,bx,gw);
        auto f=download(y.v,n*b),df=download(y.d,n*b),r=download(bx.v,n*a),dr=download(bx.d,n*a);
        for (int i=0;i<n;++i) for (int j=0;j<a;++j) for (int k=0;k<b;++k) {
            int u=i*a+j,v=i*b+k,s=j*b+k;
            f[v]-=xv[u]*matrix[s];df[v]-=xd[u]*matrix[s];
            r[u]-=yv[v]*matrix[s];dr[u]-=yd[v]*matrix[s];
            expect[s]+=xv[u]*yd[v]+xd[u]*yv[v];
        }
        auto zero=[](const auto& z){return std::all_of(z.begin(),z.end(),[](R x){return x==0;});};
        std::printf("gemm precision=%zu pad=%d",8*sizeof(R),pad);
        gate(zero(f) && zero(df) && zero(r) && zero(dr) && download(gw,a*b)==expect);
    }
}

void qualify(const Checkpoint& start,const Checkpoint& ck,bool paper,char** argv) {
    require(start.vocab.e0==ck.vocab.e0 && start.vocab.head_names==ck.vocab.head_names &&
            start.vocab.sp_z==ck.vocab.sp_z && start.dE!=ck.dE,"untrained or changed reference");
    std::printf("recipe=%s params=%d\n",paper?"P":"C",ck.cfg.off.total);
    Probe p(ck);
    LoupFModel<float> fast;
    fast.init(ck.cfg,ck.vocab,1);fast.cfg=ck.cfg;
    std::vector<float> fp(ck.dE.begin(),ck.dE.end());
    upload(fast.d_P,fp.data(),fp.size());
    if (!paper) {gemm(p.model.d_gP);gemm(fast.d_gP);}
    for (int id=0;id<3;++id) {
        auto base=id?load_extxyz(argv[3+id],"matpes").at(0):fixture();
        for (int contact:{0,1}) {
            Frame f=base;
            if (contact) md::contact(f,6.,.8);
            prepare(p,f,id?0:contact);
            auto y=p.predict();
            trace(p,f,ck.dE,y);
            slopes(p,f,y,!id);
            if (!id) {
                double err=host::addition_error(host::images(f));
                std::printf("fixture addition=%.12g",err);gate(err<1e-13);
                interventions(p,f,y);
                directions(p,f,paper,fast);
            }
            symmetry(p,f,y);
        }
    }
    isolated(p,paper);boundaries(p);replicate(p);packed(p,paper);
}
} // namespace

int main(int argc,char** argv) try {
    if (argc!=6) throw std::runtime_error("usage: facto_check epoch0.loupf trained-C.loupf trained-P.loupf sto-40.xyz Si12O4.xyz");
    auto start=load_facto(argv[1]),c=load_facto(argv[2]),p=load_facto(argv[3]);
    require(c.dE!=p.dE,"duplicate trained checkpoints");
    Layout d(83,2,0);
    for (auto v:{&start.dP,&start.dE}) {
        for (int k=0;k<166;++k)
            require((*v)[d.scale+k]==1 && (*v)[d.shift+k]==0,"element calibration at initialization");
        require(std::equal(v->begin()+d.readout,v->begin()+d.readout+1920,v->begin()+d.readout+1920),"unmatched initial heads");
        for (int t=0;t<layers;++t) {
            auto& l=d.layer[t];
            for (int i=0;i<scalar;++i) require((*v)[l.gh+i]==1,"initial scalar gain");
            if (t) for (int i=0;i<channels;++i) require((*v)[l.gt+i]==1,"initial tensor gain");
        }
    }
    qualify(start,c,false,argv);qualify(start,p,true,argv);
    std::printf("facto_check %s\n",passed?"PASS":"FAIL");
    return passed?0:2;
} catch (const std::exception& e) {
    std::fprintf(stderr,"facto_check: %s\n",e.what());return 1;
}
