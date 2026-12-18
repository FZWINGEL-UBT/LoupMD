// SPDX-License-Identifier: GPL-2.0-only
// Independent Cartesian V45 oracle, exposure controls and trained mixed VJPs.
#include "ace_checks.cuh"

namespace {
using Oct = std::array<double,27>;
using Hex = std::array<double,81>;

// Recover the isometric Cartesian bases by polarization, using only the raw
// SH convention at the edge interface. No production CG coefficients, sparse
// tables or high-order forward/backward routines enter the oracle.
template<int L,int N> auto basis() {
    constexpr int width=2*L+1;
    std::array<std::array<double,N>,width> columns{};
    constexpr int permutations=L==3?6:24;
    const double scale=std::sqrt(L==3?35./2:315./8);
    for (int j=0;j<N;++j) for (int mask=0;mask<(1<<L);++mask) {
        V3 u{};
        int sign=1,k=j;
        for (int m=0;m<L;++m,k/=3) {
            int s=mask&(1<<m)?-1:1;
            u[k%3]+=s; sign*=s;
        }
        double length=std::sqrt(inner(u,u));
        if (!length) continue;
        for (double& x:u) x/=length;
        double y[width];
        if constexpr (L==3) loup_f::eval_sh3_val(u[0],u[1],u[2],y);
        else loup_f::eval_sh4_val(u[0],u[1],u[2],y);
        double w=sign*std::pow(length,L)/(scale*permutations*(1<<L));
        for (int m=0;m<width;++m) columns[m][j]+=w*y[m];
    }
    for (int i=0;i<width;++i) for (int j=0;j<width;++j)
        require(magnitude(inner(columns[i],columns[j])-(i==j))<1e-13,"nonisometric SH basis");
    return columns;
}

template<size_t N,size_t D>
std::array<double,N> combine(const double* raw,const double* p,int copies,
                             const std::array<std::array<double,N>,D>& basis) {
    std::array<double,N> result{};
    for (size_t j=0;j<D;++j) {
        double coeff=0;
        for (int k=0;k<copies;++k) coeff+=p[k]*raw[D*k+j];
        for (size_t k=0;k<N;++k) result[k]+=coeff*basis[j][k];
    }
    normalize(result);
    return result;
}

Fields high_fields(const double* g,const double* p) {
    static const auto oct=basis<3,27>();
    static const auto hex=basis<4,81>();
    using L=EdgeS1D;
    const Oct o=combine(g+L::OFF3,p+18,4,oct);
    const Hex h=combine(g+L::OFF4,p+22,2,hex);
    V3 x{};
    Mat q{},r{},t{},d{},m{},a{};
    for (int k=0;k<6;++k) {
        for (int j=0;j<3;++j) x[j]+=p[k]*g[L::OFF1+3*k+j];
        const auto* v=g+L::OFF2+5*k;
        const double xx=v[0]/std::sqrt(2.),zz=v[1]/std::sqrt(6.);
        const double xy=v[2]/std::sqrt(2.),xz=v[3]/std::sqrt(2.),yz=v[4]/std::sqrt(2.);
        const Mat b={xx-zz,xy,xz,xy,-xx-zz,yz,xz,yz,2*zz};
        for (int j=0;j<9;++j) { q[j]+=p[k+6]*b[j]; r[j]+=p[k+12]*b[j]; }
    }
    normalize(x); normalize(q); normalize(r);
    for (int i=0;i<3;++i) for (int j=0;j<3;++j) {
        int b=3*i+j;
        for (int k=0;k<3;++k) {
            t[b]+=o[3*b+k]*x[k];
            m[b]+=.5*(q[3*i+k]*r[3*j+k]+r[3*i+k]*q[3*j+k]);
        }
        for (int k=0;k<9;++k) d[b]+=h[9*b+k]*q[k];
        for (int k=0;k<27;++k) a[b]+=2*h[27*i+k]*h[27*j+k];
        for (int k=0;k<9;++k) a[b]+=std::sqrt(75./28)*o[9*i+k]*o[9*j+k];
    }
    for (auto v:{&m,&a}) {
        double trace=((*v)[0]+(*v)[4]+(*v)[8])/3;
        for (int i=0;i<3;++i) (*v)[4*i]-=trace;
    }
    double cubic=0;
    for (int i=0;i<9;++i) for (int j=0;j<9;++j) for (int k=0;k<9;++k)
        cubic+=2*h[9*i+j]*h[9*j+k]*h[9*k+i];
    double s=std::inner_product(p+24,p+34,g,0.);
    Fields fields={inner(t,q),inner(d,r),inner(a,q),cubic,inner(t,d),inner(d,m),inner(a,m),inner(a,d)};
    for (double& v:fields) v*=1+s/std::hypot(1.,s);
    return fields;
}

Values reference(const Probe& p,const Frame& f,const Values& raw) {
    const auto& c=p.ck.cfg;
    Values y(64*f.n);
    for (int i=0;i<f.n;++i) for (int r=0;r<8;++r) {
        auto z=high_fields(raw.data()+i*c.M1,p.ck.dE.data()+c.high_offset(f.sp[i])+34*r);
        std::copy(z.begin(),z.end(),y.begin()+64*i+8*r);
    }
    return y;
}

// Synthetic site densities only, not a purported pair of realizable cells.
// A cubic sum of orthogonal axes gives an isotropic H_iabc H_jabc, but
// tr(H^3) retains its sign. Inject it with identical live low-order content
// (zero) in both cases. Read the actual legacy Gram tap and both product taps.
void sign_control(Probe& p,Frame& f) {
    auto& m=p.model;
    p.geometry(f);
    p.predict();
    const int n=f.n;
    auto* phi=reinterpret_cast<double*>(m.d_ace);
    Values density(n*m.cfg.M1);
    for (int i=0;i<n;++i) for (int a=0;a<3;++a) {
        double y[9];
        loup_f::eval_sh4_val(double(a==0),double(a==1),double(a==2),y);
        for (int j=0;j<9;++j) density[i*m.cfg.M1+EdgeS1D::OFF4+j]+=y[j];
    }
    Values gram,low,positive;
    for (int sign:{1,-1}) {
        if (sign<0) for (auto& x:density) x=-x;
        upload(m.d_G1,density.data(),density.size());
        LFG1_CUDA_CHECK(cudaMemset(m.d_E,0,sizeof(double)));
        m.site_forward<double>(p.batch,m.d_P,m.d_G1,m.d_hG1,m.d_X,m.d_w,m.d_E);
        auto legacy=download(m.d_hG1,80*n),old=download(phi,128*n),high=download(phi+128*n,64*n);
        auto ref=reference(p,f,density);
        double err=maxdiff(high,ref),signal=0,other=0;
        for (int j=0;j<64*n;++j) {
            if (j%8==3) signal=std::max(signal,magnitude(high[j]));
            else other=std::max(other,magnitude(high[j]));
        }
        std::printf("sign_control sign=%d cubic_peak=%.12g other=%.12g cart_error=%.12g",sign,signal,other,err);
        gate(err<1e-11 && signal>1e-5 && other<1e-13);
        if (sign>0) {gram=std::move(legacy);low=std::move(old);positive=std::move(high);}
        else {
            double odd=0;
            for (int j=0;j<64*n;++j) odd=std::max(odd,magnitude(positive[j]+high[j]));
            double dg=maxdiff(legacy,gram),db=maxdiff(old,low),change=maxdiff(positive,high);
            std::printf("sign_control gram_delta=%.12g low_delta=%.12g high_delta=%.12g odd_error=%.12g",dg,db,change,odd);
            gate(dg<1e-13 && db<1e-13 && change>1e-5 && odd<1e-11);
        }
    }
}

bool reachable(int l,int field) {
    return l>=4 || (l==3 && (field==0 || field==2 || field==6));
}

std::vector<Block> high_blocks(const LoupFConfig& c,const Frame& f) {
    std::vector<Block> out;
    int highest=0;
    for (int sp:std::set<int>(f.sp.begin(),f.sp.end())) {
        const int l=c.sp_lmax[sp];
        highest=std::max(l,highest);
        const char* names[]={"x","Q","R","O","H","gate"};
        const int at[]={0,6,12,18,22,24,34};
        for (int j=0;j<6;++j) {
            Block b{"high.Z"+std::to_string(c.sp_z[sp])+"."+names[j],{},8,l>=(j==4?4:3)};
            for (int r=0;r<8;++r) b.add(c.high_offset(sp)+34*r+at[j],at[j+1]-at[j]);
            out.push_back(std::move(b));
        }
    }
    for (int j=0;j<8;++j) {
        Block b{"high.phi"+std::to_string(j),{},8,reachable(highest,j)};
        for (int r=0;r<8;++r) b.add(c.high_offset(c.S)+(8*r+j)*80,80);
        out.push_back(std::move(b));
    }
    return out;
}

// The packed MD pair loop uses max(l_i,l_j). A structurally forbidden
// adjoint on the lower-order center could then spill into a real force.
void mixed_masks(Probe& p,const Frame& f) {
    auto& m=p.model;
    const auto& c=m.cfg;
    int pairs[2]={};
    for (int i=0;i<f.n;++i) {
        int l=c.sp_lmax[f.sp[i]];
        if (l==4) continue;
        for (int k=f.csr1.row[i];k<f.csr1.row[i+1];++k)
            pairs[l-2]+=c.sp_lmax[f.sp[f.csr1.col[k]]]==4;
    }
    require(pairs[0]>0 && pairs[1]>0,"missing mixed angular edges");
    Values seed(64*f.n);
    for (int j=0;j<int(seed.size());++j) seed[j]=std::sin(.319*(j+1));
    auto* phi=reinterpret_cast<double*>(m.d_ace)+128*f.n;
    upload(phi,seed.data(),seed.size());
    LFG1_CUDA_CHECK(cudaMemset(m.d_hG1,0,f.n*c.M1*sizeof(double)));
    ace_high::products<true,double,double>(f.n,p.batch.atom_sp,m.d_P+c.high_offset(),m.d_G1,m.d_hG1,phi,nullptr,nullptr,c);
    auto grad=download(m.d_hG1,f.n*c.M1);
    double forbidden=0,live[2]={};
    for (int i=0;i<f.n;++i) for (int j=EdgeS1D::OFF3;j<c.M1;++j) {
        int l=j<EdgeS1D::OFF4?3:4;
        double& peak=l>c.sp_lmax[f.sp[i]]?forbidden:live[l-3];
        peak=std::max(peak,magnitude(grad[i*c.M1+j]));
    }
    std::printf("mixed_mask pairs24=%d pairs34=%d forbidden=%.12g activeO=%.12g activeH=%.12g",
                pairs[0],pairs[1],forbidden,live[0],live[1]);
    gate(forbidden==0 && live[0]>1e-10 && live[1]>1e-10);
}

// Compare every raw high scalar, then remove exactly one output family at
// a time. This must change the trained prediction as well as the site tape.
void high_products(Probe& p,const Frame& f) {
    auto& m=p.model;
    const auto& c=p.ck.cfg;
    const auto& weights=p.ck.dE;
    const int w=c.high_offset(c.S);
    m.eval_primal(p.batch,m.d_P,false);
    auto raw=download(m.d_G1,f.n*c.M1);
    auto gpu=download(reinterpret_cast<double*>(m.d_ace)+128*f.n,64*f.n);
    auto ref=reference(p,f,raw);
    double err=maxdiff(gpu,ref),inactive=0;
    int highest=0;
    for (int i=0;i<f.n;++i) {
        int l=c.sp_lmax[f.sp[i]];
        highest=std::max(highest,l);
        for (int j=0;j<64;++j) if (!reachable(l,j%8))
            inactive=std::max(inactive,magnitude(gpu[64*i+j]));
    }
    std::printf("high_cartesian n=%d highest=%d phi_max_error=%.12g forbidden=%.12g",f.n,highest,err,inactive);
    gate(err<1e-11 && inactive==0);
    auto before=p.input();
    auto full=p.predict();
    Values selected(64*80);
    for (int cut=-1;cut<8;++cut) {
        std::copy(weights.begin()+w,weights.end(),selected.begin());
        for (int j=0;j<64;++j) if (cut<0 || j%8==cut) std::fill_n(selected.begin()+80*j,80,0.);
        upload(m.d_P+w,selected.data(),selected.size());
        auto base=p.input();
        auto y=p.predict();
        double affine=0,signal=0;
        for (int i=0;i<f.n;++i) for (int d=0;d<80;++d) {
            double expected=0;
            for (int j=0;j<64;++j) if (cut<0 || j%8==cut) expected+=ref[64*i+j]*weights[w+80*j+d];
            double actual=before[80*i+d].v-base[80*i+d].v;
            affine=std::max(affine,magnitude(expected-actual));
            signal=std::max(signal,magnitude(actual));
        }
        bool active=reachable(highest,cut<0?0:cut);
        double df=maxdiff(y.f,full.f),de=magnitude(full.e-y.e),dw=maxdiff(y.w,full.w);
        std::printf("high_mute field=%d active=%d input_max_error=%.12g input_peak=%.12g dE=%.12g max_dF=%.12g max_dW=%.12g",
                    cut,int(active),affine,signal,de,df,dw);
        gate(affine<1e-11 && (active?(signal>1e-10 && df>1e-10):std::max({signal,df,de,dw})<1e-11));
    }
    upload(m.d_P+w,weights.data()+w,selected.size());
}

Frame cell(int id,char** argv) {
    if (id==1 || id==2) return load_extxyz(argv[id+7],"matpes").at(0);
    auto f=fixture();
    if (id==3) f.Z={22,25,26,28,22,26,22}; // four independent active H rows
    if (id==4) std::fill(f.Z.begin(),f.Z.end(),38); // Sr: no O/H emission
    return f;
}

void growth(int seed,const Checkpoint& parent,const Checkpoint& lift,char** argv) {
    const auto& c=lift.cfg;
    require(parent.cfg.ace_backbone && !parent.cfg.ace_high && c.ace_backbone && c.ace_high &&
            parent.cfg.off.total==c.high_offset() && c.high_offset(c.S)==c.high_offset()+c.S*8*34 &&
            c.off.total==c.high_offset(c.S)+64*80,"wrong B to C layout");
    require(parent.vocab.e0==lift.vocab.e0 && parent.vocab.sp_z==lift.vocab.sp_z && parent.vocab.head_names==lift.vocab.head_names &&
            std::equal(parent.cfg.sp_lmax,parent.cfg.sp_lmax+c.S,c.sp_lmax) &&
            std::equal(parent.cfg.mu1,parent.cfg.mu1+80,c.mu1) && std::equal(parent.cfg.istd1,parent.cfg.istd1+80,c.istd1) &&
            std::equal(parent.dP.begin(),parent.dP.end(),lift.dP.begin()) &&
            std::equal(parent.dE.begin(),parent.dE.end(),lift.dE.begin()),"B prefix or statistics changed");
    for (const Values* v:{&lift.dE,&lift.dP})
        require(std::all_of(v->begin()+c.high_offset(c.S),v->end(),[](double x){return x==0;}),"high lift mixer not zero");
    Probe base(parent),grown(lift);
    for (int id=0;id<3;++id) for (int close=0;close<2;++close) {
        Frame f=cell(id,argv);
        assign_frame(f,parent.vocab);
        if (close) md::contact(f,c.rc2,.8);
        base.geometry(f); auto y=base.predict();
        grown.geometry(f); auto z=grown.predict();
        double e=magnitude(y.e-z.e),df=maxdiff(y.f,z.f),dw=maxdiff(y.w,z.w),ds=dw/f.vol;
        std::printf("lift seed=%d cell=%d close=%d E=%.17g F=%.17g W=%.17g S=%.17g",seed,id,close,e,df,dw,ds);
        gate(std::max({e,df,dw,ds})<1e-11);
        if (id || close) continue;
        auto g=gradients(grown.model,grown.batch,Objective(f,y));
        for (int j=0;j<3;++j) {
            double chem=0,mix=0;
            for (int i=c.high_offset();i<c.high_offset(c.S);++i) chem=std::max(chem,magnitude(g[j][i]));
            for (int i=c.high_offset(c.S);i<c.off.total;++i) mix+=g[j][i]*g[j][i];
            std::printf("lift_gradient seed=%d component=%s chemistry=%.17g mixer=%.17g",seed,channel[j],chem,std::sqrt(mix));
            gate(chem==0 && mix>0 && std::isfinite(mix));
        }
    }
}

void run(char** argv) {
    for (int k=0;k<3;++k) growth(42+k,read(argv[1+2*k]),read(argv[2+2*k]),argv);
    auto trained=read(argv[7]),lift=read(argv[2]);
    const auto& c=trained.cfg;
    require(c.ace_high && c.ace_backbone && c.off.total==lift.cfg.off.total &&
            trained.vocab.sp_z==lift.vocab.sp_z && trained.vocab.head_names==lift.vocab.head_names &&
            std::equal(c.sp_lmax,c.sp_lmax+c.S,lift.cfg.sp_lmax) &&
            !std::equal(trained.dE.begin()+c.high_offset(c.S),trained.dE.end(),lift.dE.begin()+c.high_offset(c.S)),
            "incompatible or inactive trained high checkpoint");
    Probe p(trained);
    for (int id=0;id<5;++id) {
        Frame nominal=cell(id,argv);
        assign_frame(nominal,trained.vocab);
        if (id>=2) for (int sp:nominal.sp)
            require(c.sp_lmax[sp]==(id==2?3:id==3?4:2),"unexpected angular support");
        if (id==3) sign_control(p,nominal);
        for (int close=0;close<=(id==4?0:1);++close) {
            Frame f=nominal;
            std::printf("case cell=%d contact=%d\n",id,close);
            if (close) md::contact(f,c.rc2,.8);
            p.geometry(f);
            high_products(p,f);
            if (id<=1) mixed_masks(p,f);
            auto groups=high_blocks(c,f);
            if (id==3) {
                auto shared=blocks(c,f);
                groups.insert(groups.end(),std::make_move_iterator(shared.begin()),std::make_move_iterator(shared.end()));
            }
            derivatives(p,f,groups);
            if (id!=4) physical(p,f,id!=2,id==0 || id==3);
        }
    }
}
} // namespace

int main(int argc,char** argv) try {
    if (argc!=10) throw std::runtime_error("usage: high_check B42 C42 B43 C43 B44 C44 trained-C42 sto-40.xyz Si12O4.xyz");
    run(argv);
    std::printf("high_check %s\n",passed?"PASS":"FAIL");
    return passed?0:2;
} catch (const std::exception& e) {
    std::fprintf(stderr,"high_check: %s\n",e.what());
    return 1;
}
