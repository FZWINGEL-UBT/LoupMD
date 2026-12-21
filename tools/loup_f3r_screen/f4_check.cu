// SPDX-License-Identifier: GPL-2.0-only
// Independent trained Cavity A-H qualification, not an MD or training driver.
#include "f4_checks.cuh"
#include "f4_geometry.cuh"
#include "f4_knots.cuh"

// Bind the independent target in ace_checks.cuh's scope, not the trainer's
// loup_f_g1::Objective imported alongside the device model.
namespace { using F4LossTarget = Objective; }

namespace f4qa {
enum class Role { live, shift, absent };
struct Tile {
    std::string name;
    int start,rows,cols,stride;
    Role role;
    int at(int i) const {return start+(i/cols)*stride+i%cols;}
};
// Separate chemistry, angle, packet and readout pathways, including the
// small transverse cross terms. No score for unobserved species/head rows.
std::vector<Tile> partitions(const ref::Layout& d,const Frame& f) {
    std::vector<Tile> tiles;
    auto block=[&](std::string name,int offset,int rows,int cols,int stride=0,Role role=Role::live) {
        tiles.push_back({std::move(name),offset,rows,cols,stride?stride:cols,role});
    };
    using std::to_string;
    std::set<int> present(f.sp.begin(),f.sp.end());
    for (int s=0;s<d.s;++s)
        block("emb."+to_string(s),d.emb+s*48,1,48,0,present.count(s)?Role::live:Role::absent);
    bool active[31]{};
    for (int z:f.Z) {
        double prior[31];
        require(loup_f::facto::reconstructed_element(z,prior),"invalid atomic number");
        for (int k=0;k<31;++k) active[k]|=prior[k]!=0;
    }
    for (int k=0;k<31;++k)
        block("prior."+to_string(k),d.priorW+48*k,1,48,0,active[k]?Role::live:Role::absent);
    block("left",d.left,48,16);block("right",d.right,48,16);
    auto radial=[&](const std::string& tag,int start,int rows) {
        auto split=[&](const char* name,int offset,int width) {block(tag+name,start+offset,rows,width,d.width);};
        split("raw",0,8);
        if (d.bridge) {
            split("even.y",8,4);split("odd.y",12,4);split("A",16,8);split("B",24,8);
            if (!d.regression) {split("wE",32,1);split("wO",33,1);split("gamma",34,1);split("alpha",35,1);}
        }
    };
    radial("base.",d.base,24);radial("mode.",d.mode,16*24);
    auto feature=[&](const std::string& name,int first,int count,bool post=false) {
        block((post?"wy.":"wx.")+name,(post?d.wy:d.wx)+128*first,count,128);
    };
    for (int post=0;post<=int(d.bridge);++post) {
        feature("scalar",0,8,post);feature("vector",8,36,post);feature("tensor",44,36,post);
    }
    for (int l=1;l<=4;++l) feature("power"+to_string(l),79+l,1);
    feature("cubic",84,4);feature("quartic",88,4);
    if (d.regression) feature("response",92,36);
    else {
        feature("cubic2",92,4);feature("quartic2",96,4);feature("cross1",100,8);feature("cross2",108,8);
        feature("mass",116,10);feature("geom3",126,1);feature("geom4",127,1);
    }
    block("we",d.we,48,128);block("wh",d.wh,128,128);block("b2",d.b2,1,128);
    if (d.bridge) {
        for (int k=0;k<d.context;k+=8) {
            block("wc."+to_string(k),d.wc+k,128,8,d.context);
            block("bc."+to_string(k),d.bc+k,1,8);
        }
        for (int k=80;k<120;k+=8) feature("mixed"+to_string(k),k,8,true);
        if (d.transport) for (int k=120;k<128;++k) feature("transverse"+to_string(k),k,1,true);
        else feature("axial",120,8,true);
        for (int k=0;k<d.total-d.qgain;k+=4) block("qgain."+to_string(k),d.qgain+k,1,4);
    }
    for (int h=0;h<d.heads;++h) {
        Role role=h==f.head_id?Role::live:Role::absent;
        auto tag="h"+to_string(h)+".";
        block(tag+"b1",d.b1+128*h,1,128,0,role);
        block(tag+"read1",d.read1+128*h,1,128,0,role);
        block(tag+"read2",d.read2+128*h,1,128,0,role);
        for (int s=0;s<d.s;++s)
            block(tag+"shift."+to_string(s),d.shift+h*d.s+s,1,1,0,
                  role==Role::live && present.count(s)?Role::shift:Role::absent);
    }
    std::vector<int> seen(d.total);
    for (const auto& t:tiles) for (int j=0;j<t.rows*t.cols;++j) ++seen.at(t.at(j));
    require(std::all_of(seen.begin(),seen.end(),[](int n){return n==1;}),"parameter overlap or gap");
    return tiles;
}

// Differentiating the linearization at the unperturbed prediction gives the
// exact loss VJP. The reference does not use GPU forces at perturbed weights:
// each CPU pass provides E and both tangent projections, with no E0 or core.
void directions(Probe& p,Frame& f,LoupFModel<float>& fast) {
    auto y=p.predict();
    F4LossTarget target(f,y);
    auto g=gradients(p.model,p.batch,target);
    DevBatch<float> batch;
    batch.upload({&f},p.ck.vocab);
    auto low=gradients(fast,batch,target);
    batch.free_all();
    const auto d=layout(p);
    const auto& weights=p.ck.dE;
    Values w=weights;
    ref::Direction seed(f.n);
    for (int i=0;i<3*f.n;++i) seed.displacement[i]=-40*(y.f[i]-target.force[i])/36;
    for (int i=0;i<6;++i) seed.strain[3*ab[i][0]+ab[i][1]]=200*(y.w[i]-target.virial[i])/(6*f.vol*f.vol);
    double energy=2*(y.e-target.energy)/(f.n*f.n);
    auto baseline=ref::evaluate(f,d,w.data(),seed,d.regression);
    double fproj=-std::inner_product(y.f.begin(),y.f.end(),seed.displacement.begin(),0.),sproj=0;
    size_t deletions=0;
    for (const auto& s:baseline.site) deletions+=s.edges.size();
    for (int k=0;k<6;++k) sproj+=y.w[k]*seed.strain[3*ab[k][0]+ab[k][1]];
    double df=magnitude(fproj-baseline.energy.f),ds=magnitude(sproj-baseline.energy.w);
    std::printf("loss_tangents head=%d F=%.12g S=%.12g ridge_deletions=%zu",f.head_id,df,ds,d.regression?deletions:0);
    gate(df<1e-11 && ds<1e-11 && deletions>0);
    int live=0,unused=0,diffs=0;
    double leak=0;
    for (const auto& t:partitions(d,f)) {
        int n=t.rows*t.cols;
        if (t.role==Role::absent) {
            unused+=n;
            for (int k=0;k<n;++k) for (int j=0;j<3;++j)
                leak=std::max({leak,magnitude(g[j][t.at(k)]),magnitude(low[j][t.at(k)])});
            continue;
        }
        ++live;
        for (int j=0;j<3;++j) {
            double norm=0,error=0,bias=0;
            for (int k=0;k<n;++k) {
                int i=t.at(k);
                double x=g[j][i],delta=low[j][i]-x;
                norm+=x*x;error+=delta*delta;bias+=delta*((x>0)-(x<0));
            }
            norm=std::sqrt(norm);error=std::sqrt(error);
            bool constant=t.role==Role::shift && j!=0;
            std::printf("precision block=%s seed=%s norm=%.12g relL2=%.12g signed=%.12g%s",t.name.c_str(),channel[j],norm,
                        norm?error/norm:0,bias/n,constant?" shift_zero":norm?"":" DEAD");
            gate(constant?(norm==0 && error==0):(norm>0 && std::isfinite(norm) && error<=5e-4*norm+1e-7));
        }
        Values v(n);
        for (int dir=0;dir<(n==1?1:2);++dir) {
            double length=0;
            for (int k=0;k<n;++k) {v[k]=std::sin((t.at(k)+1)*(dir?.917:1.715));length+=v[k]*v[k];}
            length=std::sqrt(length);
            V3 ad{};
            for (int k=0;k<n;++k) {
                v[k]/=length;
                for (int j=0;j<3;++j) ad[j]+=v[k]*g[j][t.at(k)];
            }
            auto at=[&](double h){
                for (int k=0;k<n;++k) w[t.at(k)]=weights[t.at(k)]+h*v[k];
                return ref::evaluate(f,d,w.data(),seed).energy;
            };
            constexpr double h=1e-3;
            auto plus=at(h),minus=at(-h),half=at(h/2),negative=at(-h/2);
            for (int k=0;k<n;++k) w[t.at(k)]=weights[t.at(k)];
            auto diff=(8*(half-negative)-(plus-minus))/(6*h);
            V3 fd={energy*diff.v,diff.f,diff.w};
            for (int j=0;j<3;++j) {
                double rel=magnitude(fd[j]-ad[j])/std::max(1e-4,std::abs(fd[j]));
                std::printf("fd block=%s dir=%d seed=%s ad=%.12g fd=%.12g relative=%.12g",t.name.c_str(),dir,channel[j],ad[j],fd[j],rel);
                gate(rel<1e-6);++diffs;
            }
        }
    }
    std::printf("coverage head=%d blocks=%d fd=%d absent=%d leak=%.12g",f.head_id,live,diffs,unused,leak);gate(leak==0);
}

void isolated(Probe& p,int head) {
    auto f=cluster({8},{.3,.5,.7});
    auto y=check_frame(p,f,head);
    auto d=layout(p);
    int delta=d.shift+head*d.s+f.sp[0];
    F4LossTarget t(f,y);t.seed(p.batch);
    p.model.forward_backward_loss(p.batch,1.,20.,100.);
    auto g=download(p.model.d_gP,d.total);
    double err=magnitude(g[delta]-.26);g[delta]=0;
    double leak=peak_abs(g);
    std::printf("isolated head=%d shift_error=%.12g leakage=%.12g",head,err,leak);
    gate(magnitude(y.e-p.ck.dE[delta])<1e-12 && peak_abs(y.f)==0 && peak_abs(y.w)==0 && err<1e-12 && leak<1e-11);
}
void boundaries(Probe& p) {
    auto f=cluster({8,14},{0,0,0,1.9,0,0});
    for (double r:{.8,1.9,6.*7/19,4.2,6.}) {
        f.pos[3]=r;
        auto y=check_frame(p,f,0);
        auto z=reference(p,f);
        if (r<4.2 && !layout(p).regression) for (const auto& s:z.site) {
            require(s.edges.size()==1,"single-bond fixture");
            const auto& e=s.edges.front();
            for (int h=0;h<2;++h) require(e.rho[h].v==0 && e.variance[h].v==0,"isolated support");
            for (auto v:e.contrast) require(v.v==0,"isolated contrast");
        }
        // Independent one-sided fourth-order formulas do not straddle the
        // C3 envelope join. The hard radial core is separate from this FD.
        auto energy=[&](double a) {f.pos[3]=r+a;return reference(p,f).energy.v-z.energy.v;};
        double peak=0;
        for (double h:{-.0005,.0005}) {
            auto slope=[&](double u){return (48*energy(u)-36*energy(2*u)+16*energy(3*u)-3*energy(4*u))/(12*u);};
            double fd=(16*slope(h/2)-slope(h))/15;
            peak=std::max(peak,magnitude(fd+y.f[3]));
        }
        double outward=y.f[3]+f.F_zbl[3];
        std::printf("boundary r=%.12g learned_F=%.12g total_F=%.12g one_sided=%.12g",r,y.f[3],outward,peak);
        gate(peak<1e-8 && (r==6?y.f[3]==0:magnitude(y.f[3])>1e-12) && (r!=.8 || outward>0));
    }
}

// A fresh heterogeneous batch must give the sum of the same single-frame
// C losses and gradients. Replay a changed order and label mask without
// changing any launch shape, including edge count and empty CSR rows.
using Frames=std::vector<const Frame*>;
struct Draw {Values e,f,w,g;double loss;};
Draw fetch(Probe& p) {
    auto& m=p.model;
    return {download(m.d_E,p.batch.B),download(m.d_F,3*p.batch.N),download(m.d_W6,6*p.batch.B),
            download(m.d_gP,m.cfg.off.total),download(m.d_loss,1)[0]};
}
Draw run(Probe& p,const Frames& fs) {
    p.batch.upload(fs,p.ck.vocab);
    p.model.eval_primal(p.batch,p.model.d_P);
    auto energy=download(p.model.d_E,p.batch.B);
    auto force=download(p.model.d_F,3*p.batch.N);
    auto virial=download(p.model.d_W6,6*p.batch.B);
    int atom=0;
    for (int k=0;k<p.batch.B;++k) {
        energy[k]-=.13*fs[k]->n;
        for (int i=0;i<3*fs[k]->n;++i) force[3*atom+i]-=.11*std::sin(1.37*(i+1));
        for (int j=0;j<6;++j) virial[6*k+j]-=fs[k]->vol*.007*(j%2?-1:1)*(j+1)/6;
        atom+=fs[k]->n;
    }
    upload(p.batch.fr_Eref,energy.data(),energy.size());
    upload(p.batch.at_Fref,force.data(),force.size());
    upload(p.batch.fr_Sref,virial.data(),virial.size());
    p.model.forward_backward_loss_async(p.batch,1.,20.,100.);
    return fetch(p);
}
Draw separate(Probe& p,const Frames& fs) {
    Draw all{};
    all.g.resize(p.ck.cfg.off.total);
    auto append=[](Values& a,const Values& b){a.insert(a.end(),b.begin(),b.end());};
    for (auto f:fs) {
        auto y=run(p,{f});
        append(all.e,y.e);append(all.f,y.f);append(all.w,y.w);all.loss+=y.loss;
        for (size_t j=0;j<y.g.size();++j) all.g[j]+=y.g[j];
    }
    return all;
}
void compare(const char* label,const Draw& a,const Draw& b) {
    double de=maxdiff(a.e,b.e),df=maxdiff(a.f,b.f),dw=maxdiff(a.w,b.w),dg=maxdiff(a.g,b.g),dl=magnitude(a.loss-b.loss);
    std::printf("%s E=%.12g F=%.12g W=%.12g gradient=%.12g loss=%.12g",label,de,df,dw,dg,dl);
    gate(std::max({de,df,dw,dl})<1e-11 && dg<1e-10);
}
void packed(Probe& p) {
    auto& m=p.model;
    int last=p.ck.cfg.n_heads-1;
    auto a=fixture(),b=a,c=cluster({8,14,22},{0,0,0,1.7,.3,.2,-.8,1.9,.4}),s=cluster({38},{0,0,0});
    prepare(p,a,0);prepare(p,b,last);prepare(p,c,last);prepare(p,s,0);
    a.weight=.625;b.weight=1.125;c.weight=1.75;s.weight=.375;
    Frames fs={&a,&b,&c,&s};
    auto singles=separate(p,fs),eager=run(p,fs);
    compare("packed",singles,eager);
    if (last) {
        double gap=magnitude(eager.e[0]-eager.e[1]);
        std::printf("heads gap=%.12g",gap);gate(gap>1e-9);
    }
    auto stream=cudaStreamPerThread;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    LFG1_CUDA_CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
    m.forward_backward_loss_async(p.batch,1.,20.,100.);
    LFG1_CUDA_CHECK(cudaStreamEndCapture(stream,&graph));
    LFG1_CUDA_CHECK(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0));
    LFG1_CUDA_CHECK(cudaGraphDestroy(graph));
    auto replay=[&](const Draw& expected) {
        LFG1_CUDA_CHECK(cudaMemsetAsync(m.d_gP,0xff,m.cfg.off.total*sizeof(double),stream));
        LFG1_CUDA_CHECK(cudaMemsetAsync(m.d_E,0xff,p.batch.B*sizeof(double),stream));
        LFG1_CUDA_CHECK(cudaGraphLaunch(exec,stream));
        compare("graph",expected,fetch(p));
    };
    replay(eager);
    c.has_E=false;a.has_F=false;s.has_S=false;b.weight=0;
    std::reverse(fs.begin(),fs.end());
    singles=separate(p,fs);eager=run(p,fs);
    compare("packed_changed",singles,eager);replay(eager);
    LFG1_CUDA_CHECK(cudaGraphExecDestroy(exec));
}

void qualify(const Checkpoint& start,const Checkpoint& ck,int arm) {
    require(start.cfg.f4==arm && ck.cfg.f4==arm && start.vocab.e0==ck.vocab.e0 &&
            start.vocab.head_names==ck.vocab.head_names && start.vocab.sp_z==ck.vocab.sp_z &&
            start.dE!=ck.dE && start.dP!=ck.dP,"wrong arm, changed reference or untrained checkpoint");
    std::printf("f4_check variant=%c heads=%d parameters=%d\n",'A'+arm-1,ck.cfg.n_heads,ck.cfg.off.total);
    Probe p(ck);
    LoupFModel<float> fast;
    fast.init(ck.cfg,ck.vocab,1);fast.cfg=ck.cfg;fast.force_sites=12;
    std::vector<float> fp(ck.dE.begin(),ck.dE.end());
    upload(fast.d_P,fp.data(),fp.size());
    knots::verify(ck.cfg.f4_plan(),p.model.d_P);
    knots::verify(ck.cfg.f4_plan(),fast.d_P);
    for (int h=0;h<ck.cfg.n_heads;++h) {
        isolated(p,h);
        auto periodic=fixture();
        check_frame(p,periodic,h);
        md::contact(periodic,6.,.8);
        check_frame(p,periodic,h);
        // Small fully asymmetric mixed-gradient fixture: four species,
        // 0.8 Å compression, near and far keys, and skew periodic images.
        auto f=cluster({8,22,14,38,8},{.1,.3,.5, .9,.3,.5, .7,2.4,.8, 2.9,1.7,2.3, .2,1.1,3.8});
        f.cell[0]=6.4;f.cell[1]=.17;f.cell[4]=6.7;f.cell[8]=5.65;
        check_frame(p,f,h);
        directions(p,f,fast);
    }
    boundaries(p);packed(p);geometry_suite(p);
}
} // namespace f4qa

int main(int argc,char** argv) try {
    if (argc!=4 || std::strlen(argv[1])!=1 || argv[1][0]<'A' || argv[1][0]>'H')
        throw std::runtime_error("usage: f4_check <A-H> epoch-0.loupf trained.loupf");
    f4qa::qualify(f4qa::load(argv[2]),f4qa::load(argv[3]),argv[1][0]-'A'+1);
    std::printf("f4_check %s\n",passed?"PASS":"FAIL");
    return passed?0:2;
} catch (const std::exception& e) {
    std::fprintf(stderr,"f4_check: %s\n",e.what());return 1;
}
