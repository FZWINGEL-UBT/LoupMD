// SPDX-License-Identifier: GPL-2.0-only
// Independent Cartesian and end-to-end differentiation checks for the V44
// site products. No fit, no DFT comparison, and no timing in this executable.
#include "ace_checks.cuh"

namespace {
Fields cartesian(const double* raw,const double* p) {
    V3 x{},y{};
    Mat q{},r{},m{};
    for (int k=0;k<6;++k) {
        const double* u=raw+EdgeS1D::OFF1+3*k;
        const double* t=raw+EdgeS1D::OFF2+5*k;
        for (int a=0;a<3;++a) { x[a]+=p[k]*u[a]; y[a]+=p[6+k]*u[a]; }
        const double a=t[0]/std::sqrt(2.), b=t[1]/std::sqrt(6.);
        const double xy=t[2]/std::sqrt(2.), xz=t[3]/std::sqrt(2.), yz=t[4]/std::sqrt(2.);
        const Mat basis={a-b,xy,xz,xy,-a-b,yz,xz,yz,2*b};
        for (int j=0;j<9;++j) { q[j]+=p[12+k]*basis[j]; r[j]+=p[18+k]*basis[j]; }
    }
    normalize(x); normalize(y); normalize(q); normalize(r);
    for (int i=0;i<3;++i) for (int j=0;j<3;++j) for (int k=0;k<3;++k)
        m[3*i+j]+=.5*(q[3*i+k]*r[3*k+j]+r[3*i+k]*q[3*k+j]);
    const double trace=(m[0]+m[4]+m[8])/3;
    for (int j=0;j<3;++j) m[4*j]-=trace;
    auto u=apply_matrix(q,x.data()),v=apply_matrix(r,y.data());
    double s=std::inner_product(p+24,p+34,raw,0.);
    Fields f={inner(x,y),inner(q,r),inner(u,y),inner(x,v),inner(m,q),inner(m,r),inner(u,v),inner(m,m)};
    for (double& z:f) z*=1+s/std::hypot(1.,s);
    return f;
}

// The dual tape is saved before V42 exchange. Subtract the same EMA with
// only W zeroed; this cancels the 80 standardized Gram/Gaunt inputs exactly
// in real arithmetic, without re-fitting statistics or touching site gains.
void products(Probe& p,const Frame& f) {
    const auto& c=p.ck.cfg;
    const int w=c.ace_offset(c.S);
    const auto& weights=p.ck.dE;
    auto& m=p.model;
    m.eval_primal(p.batch,m.d_P,false);
    auto raw=download(m.d_G1,f.n*c.M1);
    auto gpu=download(reinterpret_cast<const double*>(m.d_ace),f.n*128);
    Values ref(gpu.size());
    double offdiag[3]={};
    for (int i=0;i<f.n;++i) {
        const auto* g=raw.data()+i*c.M1;
        for (int k=0;k<6;++k) for (int j=0;j<3;++j)
            offdiag[j]=std::max(offdiag[j],magnitude(g[EdgeS1D::OFF2+5*k+2+j]));
        for (int r=0;r<16;++r) {
            auto z=cartesian(g,weights.data()+c.ace_offset(f.sp[i])+34*r);
            std::copy(z.begin(),z.end(),ref.begin()+128*i+8*r);
        }
    }
    double err=maxdiff(gpu,ref);
    std::printf("cartesian n=%d phi_max_error=%.12g xy=%.9g xz=%.9g yz=%.9g",f.n,err,offdiag[0],offdiag[1],offdiag[2]);
    gate(err<1e-11 && *std::min_element(offdiag,offdiag+3)>1e-9);
    auto input=p.input();
    auto prediction=p.predict();
    for (int cut:{-1,6,7}) {
        Values muted(weights.begin()+w,weights.end());
        for (int j=0;j<128;++j) if (cut<0 || j%8==cut) std::fill_n(muted.begin()+80*j,80,0.);
        upload(m.d_P+w,muted.data(),muted.size());
        auto base=p.input();
        auto y=p.predict();
        double affine=0,signal=0;
        for (int i=0;i<f.n;++i) for (int d=0;d<80;++d) {
            double expected=0;
            for (int j=0;j<128;++j) if (cut<0 || j%8==cut) expected+=ref[128*i+j]*weights[w+80*j+d];
            double actual=input[80*i+d].v-base[80*i+d].v;
            affine=std::max(affine,magnitude(expected-actual));
            signal=std::max(signal,magnitude(actual));
        }
        double df=maxdiff(y.f,prediction.f);
        std::printf("mute field=%d input_max_error=%.12g input_peak=%.12g dE=%.12g max_dF=%.12g max_dW=%.12g",
                    cut,affine,signal,prediction.e-y.e,df,maxdiff(y.w,prediction.w));
        gate(affine<1e-11 && signal>1e-10 && df>1e-10);
    }
    upload(m.d_P+w,weights.data()+w,weights.size()-w);
}

void growth(const Checkpoint& parent,const Checkpoint& lift,Frame& f) {
    const auto& c=lift.cfg;
    require(!parent.cfg.ace_backbone && c.ace_backbone && parent.cfg.off.total==c.ace_offset() &&
            c.ace_offset(c.S)==c.ace_offset()+c.S*544 && c.off.total==c.ace_offset(c.S)+128*80,"wrong lift layout");
    require(parent.vocab.e0==lift.vocab.e0 && parent.vocab.sp_z==lift.vocab.sp_z && parent.vocab.head_names==lift.vocab.head_names &&
            std::equal(parent.cfg.mu1,parent.cfg.mu1+80,c.mu1) && std::equal(parent.cfg.istd1,parent.cfg.istd1+80,c.istd1) &&
            std::equal(parent.dP.begin(),parent.dP.end(),lift.dP.begin()) && std::equal(parent.dE.begin(),parent.dE.end(),lift.dE.begin()),"G prefix or statistics changed");
    for (const Values* v:{&lift.dE,&lift.dP})
        require(std::all_of(v->begin()+c.ace_offset(c.S),v->end(),[](double x){return x==0;}),"growth mixer not zero");
    assign_frame(f,parent.vocab);
    Prediction y;
    {
        Probe base(parent); base.geometry(f); y=base.predict();
    }
    Probe grown(lift); grown.geometry(f);
    auto z=grown.predict();
    double e=magnitude(y.e-z.e),df=maxdiff(y.f,z.f),dw=maxdiff(y.w,z.w);
    std::printf("growth dE=%.12g max_dF=%.12g max_dW=%.12g",e,df,dw);
    gate(std::max({e,df,dw})<1e-11);
    auto g=gradients(grown.model,grown.batch,Objective(f,y));
    for (int j=0;j<3;++j) {
        const auto& v=g[j];
        double chem=0,mix=0;
        for (int i=c.ace_offset();i<c.ace_offset(c.S);++i) chem=std::max(chem,magnitude(v[i]));
        for (int i=c.ace_offset(c.S);i<c.off.total;++i) mix+=v[i]*v[i];
        std::printf("growth seed=%s chemistry_max=%.12g mixer_norm=%.12g",channel[j],chem,std::sqrt(mix));
        gate(chem==0 && mix>0 && std::isfinite(mix));
    }
}

void run(char** argv) {
    auto parent=read(argv[1]),lift=read(argv[2]),trained=read(argv[3]);
    const auto& c=trained.cfg;
    require(c.ace_backbone && c.off.total==lift.cfg.off.total && trained.vocab.sp_z==parent.vocab.sp_z &&
            trained.vocab.head_names==parent.vocab.head_names,"incompatible trained checkpoint");
    Frame odd=fixture();
    growth(parent,lift,odd);
    Probe p(trained);
    for (int id=0;id<3;++id) {
        Frame nominal=id==0?odd:load_extxyz(argv[id+3],"matpes").at(0);
        assign_frame(nominal,trained.vocab);
        for (bool close:{false,true}) {
            Frame f=nominal;
            std::printf("case fixture=%s contact=%d\n",id==0?"odd":argv[id+3],int(close));
            if (close) md::contact(f,c.rc2,.8);
            p.geometry(f);
            products(p,f);
            if (!id) derivatives(p,f,blocks(c,f));
            physical(p,f,!id,!id);
        }
    }
}
} // namespace

int main(int argc,char** argv) try {
    if (argc!=6) throw std::runtime_error("usage: ace_check G-epoch0.loupf lift-epoch0.loupf trained.loupf sto-40.xyz Si12O4.xyz");
    run(argv);
    std::printf("ace_check %s\n",passed?"PASS":"FAIL");
    return passed?0:2;
} catch (const std::exception& e) {
    std::fprintf(stderr,"ace_check: %s\n",e.what());
    return 1;
}
