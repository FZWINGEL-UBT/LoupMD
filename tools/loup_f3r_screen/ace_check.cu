// SPDX-License-Identifier: GPL-2.0-only
// Independent Cartesian and end-to-end differentiation checks for the V44
// site products. No fit, no DFT comparison, and no timing in this executable.
#include <array>
#include <climits>
#include <numeric>
#include <set>
#include <cub/block/block_reduce.cuh>
#include <cuda/functional>
#include "../loup_f_md/check.cuh"

namespace {
using namespace loup_f_g1;
using Checkpoint = LoupFModel<double>::CkptData;
using Values = std::vector<double>;
using V3 = std::array<double,3>;
using Mat = std::array<double,9>;
using Fields = std::array<double,8>;
constexpr int ab[6][2]={{0,0},{1,1},{2,2},{0,1},{0,2},{1,2}};
constexpr const char* channel[] = {"E","F","S"};

void require(bool ok,const std::string& reason) {
    if (!ok) throw std::runtime_error(reason);
}
bool passed=true;
void gate(bool ok) {
    std::printf(" %s\n",ok?"PASS":"FAIL");
    passed &= ok;
}
double magnitude(double v) {
    require(std::isfinite(v),"nonfinite result");
    return std::abs(v);
}
template<class T> std::vector<T> download(const T* p,size_t n) {
    std::vector<T> v(n);
    LFG1_CUDA_CHECK(cudaMemcpy(v.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost));
    return v;
}
template<class T> void upload(T* p,const T* v,size_t n) {
    LFG1_CUDA_CHECK(cudaMemcpy(p,v,n*sizeof(T),cudaMemcpyHostToDevice));
}
Checkpoint read(const char* path) {
    Checkpoint ck;
    std::string error;
    if (!LoupFModel<double>::read_ckpt_file(path,ck,&error)) throw std::runtime_error(error);
    const auto& c=ck.cfg;
    require(c.site_joint && c.valid_site_joint() && c.M1==EdgeS1D::M1 && c.D_in1==80 &&
            c.CG==1 && c.chemical_mix==4 && !c.freeze_s1 && c.zbl_on==2,"expected unfrozen V42/V44 G architecture");
    for (double v:ck.dE) magnitude(v);
    return ck;
}

// Deliberately use 3x3 symmetric matrices, not q_apply, q_project, or the
// five-component Jordan product in ace.cuh. All off-diagonals occur twice.
template<size_t N> double inner(const std::array<double,N>& x,const std::array<double,N>& y) {
    return std::inner_product(x.begin(),x.end(),y.begin(),0.);
}
template<size_t N> void normalize(std::array<double,N>& z) {
    const double d=std::sqrt(1./16+inner(z,z));
    for (double& v:z) v/=d;
}
V3 apply_matrix(const Mat& m,const double* x) {
    V3 y{};
    for (int i=0;i<3;++i) for (int j=0;j<3;++j) y[i]+=m[3*i+j]*x[j];
    return y;
}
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

// All device labels are learned residuals. E0 and the ZBL baseline are
// independent of every trainable coefficient and never enter loss differences.
struct Prediction {
    double e;
    Values f,w;
};
struct Probe {
    LoupFModel<double> model;
    DevBatch<double> batch;
    const Checkpoint& ck;
    ZblTable core;
    explicit Probe(const Checkpoint& cp):ck(cp),core(cp.cfg.zbl_on,cp.vocab) {
        model.init(cp.cfg,cp.vocab,1);
        model.cfg=cp.cfg;
        model.force_sites=12;
        upload(model.d_P,cp.dE.data(),cp.dE.size());
    }
    void geometry(Frame& f) {
        f.vol=std::abs(det3x3(f.cell));
        const auto& c=ck.cfg;
        prepare_frame(f,c.rc1,c.rc2,0,true,core);
        batch.upload({&f},ck.vocab);
    }
    Prediction predict() {
        model.eval_primal(batch,model.d_P);
        Prediction y;
        LFG1_CUDA_CHECK(cudaMemcpy(&y.e,model.d_E,sizeof(double),cudaMemcpyDeviceToHost));
        y.f=download(model.d_F,3*batch.N);
        y.w=download(model.d_W6,6);
        return y;
    }
    double energy(Frame& f) {
        geometry(f);
        model.eval_primal(batch,model.d_P,false);
        double e;
        LFG1_CUDA_CHECK(cudaMemcpy(&e,model.d_E,sizeof(e),cudaMemcpyDeviceToHost));
        return e;
    }
    std::vector<Dual<double>> input() {
        model.forward_backward_loss(batch,1.,0.,0.);
        return download(model.d_joint_input,80*batch.N);
    }
};

Frame fixture() {
    // Odd half-warp tail, two short lattice vectors with self-images, four
    // active species, non-axial bond directions and nonzero shear components.
    Frame f;
    f.Z={8,22,14,38,8,14,8}; f.n=int(f.Z.size());
    const Mat cell={4.19,.21,-.19, .16,4.87,.29, -.23,.10,5.63};
    std::copy(cell.begin(),cell.end(),f.cell);
    f.pos={.43,.57,.49, 2.22,1.14,.36, .86,2.38,1.08, 2.97,3.54,2.71,
           .21,3.87,3.89, 1.91,.73,3.44, 2.68,2.56,4.27};
    return f;
}
void assign_frame(Frame& f,const Vocab& vocab) {
    f.head_name="matpes";
    f.head_id=int(std::find(vocab.head_names.begin(),vocab.head_names.end(),f.head_name)-vocab.head_names.begin());
    require(f.head_id<vocab.n_heads && f.n>0,"missing matpes head or empty fixture");
    f.sp.clear();
    for (int z:f.Z) {
        int s=vocab.z_to_sp[z];
        require(s>=0,"missing fixture species");
        f.sp.push_back(s);
    }
    f.weight=1;
    f.has_E=f.has_F=f.has_S=true;
    f.F.assign(3*f.n,0.);
}

double maxdiff(const Values& x,const Values& y) {
    require(x.size()==y.size(),"size mismatch");
    double peak=0;
    for (size_t j=0;j<x.size();++j) peak=std::max(peak,magnitude(x[j]-y[j]));
    return peak;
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

// Independent fixed residuals, not fitted labels. Use E/F/S separately so
// dominance of one derivative cannot hide a missing mixed pullback in another.
struct Objective {
    double energy;
    Values force,virial;
    int n;
    double vol;
    Objective(const Frame& f,Prediction y):energy(y.e-.13*f.n),force(std::move(y.f)),virial(std::move(y.w)),n(f.n),vol(f.vol) {
        for (int i=0;i<3*n;++i) force[i]-=.11*std::sin(1.37*(i+1));
        for (int k=0;k<6;++k) virial[k]-=vol*.007*(k%2?-1:1)*(k+1)/6;
    }
    template<class T> void seed(DevBatch<T>& b) const {
        T e=T(energy);
        upload(b.fr_Eref,&e,1);
        upload(b.at_Fref,std::vector<T>(force.begin(),force.end()).data(),force.size());
        upload(b.fr_Sref,std::vector<T>(virial.begin(),virial.end()).data(),6);
    }
    // Difference of squares factored before summation for weak directions.
    V3 difference(const Prediction& a,const Prediction& b) const {
        auto delta=[](double x,double y,double t){ return (x-y)*((x-t)+(y-t)); };
        V3 d={delta(a.e,b.e,energy)/(n*n),0,0};
        for (int i=0;i<3*n;++i) d[1]+=delta(a.f[i],b.f[i],force[i]);
        for (int k=0;k<6;++k) d[2]+=delta(a.w[k],b.w[k],virial[k]);
        d[1]*=20./36;
        d[2]*=100./(6*vol*vol);
        return d;
    }
};
using Gradients=std::array<Values,3>;
template<class T> Gradients gradients(LoupFModel<T>& m,DevBatch<T>& b,const Objective& objective) {
    objective.seed(b);
    Gradients result;
    for (int j=0;j<3;++j) {
        double loss=m.forward_backward_loss(b,j==0?1:0,j==1?20:0,j==2?100:0);
        require(std::isfinite(loss) && loss>0,"inactive loss seed");
        auto v=download(m.d_gP,m.cfg.off.total);
        if constexpr (std::is_same_v<T,double>) result[j]=std::move(v);
        else result[j].assign(v.begin(),v.end());
    }
    return result;
}

struct Block {
    std::string name;
    std::vector<int> coefficients;
    void add(int start,int count) {
        for (int k=0;k<count;++k) coefficients.push_back(start+k);
    }
};
std::vector<Block> blocks(const LoupFConfig& c,const Frame& f) {
    std::vector<Block> out;
    const std::set<int> active(f.sp.begin(),f.sp.end());
    const char* roles[]={"x","y","Q","R","gate"};
    for (int sp:active) for (int role=0;role<5;++role) {
        Block b{"ace.Z"+std::to_string(c.sp_z[sp])+"."+roles[role],{}};
        for (int rank=0;rank<16;++rank) b.add(c.ace_offset(sp)+rank*34+6*role,role==4?10:6);
        out.push_back(std::move(b));
    }
    for (int j=0;j<8;++j) {
        Block b{"shared.phi"+std::to_string(j),{}};
        for (int rank=0;rank<16;++rank) b.add(c.ace_offset(c.S)+(8*rank+j)*80,80);
        out.push_back(std::move(b));
    }
    auto add=[&](std::string name,int start,int count) {
        out.push_back({std::move(name),{}});
        out.back().add(start,count);
    };
    const auto& o=c.off;
    add("W_basis1",o.W_basis1,16*c.radial_width());
    add("M_mix1",o.M_mix1,c.mix_size());
    for (int l=0;l<c.mix_terms();++l) for (int k=0;k<2;++k) {
        Block b{"chem."+std::to_string(l)+"."+std::to_string(k),{}};
        for (int sp:active) b.add(c.mix_offset(sp,l)+k*c.mix_size(),c.mix_size());
        out.push_back(std::move(b));
    }
    for (int k=0;k<2;++k) {
        Block b{k?"order.sender":"order.receiver",{}};
        for (int sp:active) b.add(c.order_offset(sp)+k*c.RTOT,c.RTOT);
        out.push_back(std::move(b));
    }
    const int joint=c.site_joint_offset();
    add("joint.a",joint,4); add("joint.receiver",joint+4,320);
    add("joint.sender",joint+324,320); add("joint.output",joint+644,320);
    add("W1",o.W1,80*64);
    add("theta_tm",o.theta_tm,c.n_tm);
    return out;
}

void derivatives(Probe& p,const Frame& f) {
    const auto& c=p.ck.cfg;
    Objective objective(f,p.predict());
    const auto g=gradients(p.model,p.batch,objective);
    Gradients fp32;
    {
        LoupFModel<float> fast;
        fast.init(c,p.ck.vocab,1);
        fast.cfg=c;
        fast.force_sites=12;
        std::vector<float> ema(p.ck.dE.begin(),p.ck.dE.end());
        upload(fast.d_P,ema.data(),ema.size());
        DevBatch<float> b;
        b.upload({&f},p.ck.vocab);
        fp32=gradients(fast,b,objective);
    }
    // The FP32 warp site uses a different Gaunt constant table.
    upload_gaunt_tables(p.model.use_site_warp()?c.K1:0,c.extra_gaunt,c.s1_kind);
    const auto& w=p.ck.dE;
    for (const auto& b:blocks(c,f)) {
        const auto& idx=b.coefficients;
        const int start=idx.front(),size=idx.back()-start+1;
        const bool ace=start>=c.ace_offset();
        V3 norm{},err{},bias{};
        int dead=0;
        const int ranks=ace?16:1;
        for (int rank=0;rank<ranks;++rank) {
            V3 sq{};
            for (size_t k=rank*idx.size()/ranks;k<(rank+1)*idx.size()/ranks;++k) {
                int i=idx[k];
                for (int j=0;j<3;++j) {
                    const double v=g[j][i],d=fp32[j][i]-v;
                    sq[j]+=v*v; err[j]+=d*d; bias[j]+=d*((v>0)-(v<0));
                }
            }
            for (int j=0;j<3;++j) {
                norm[j]+=sq[j];
                if (!(sq[j]>0)) {
                    std::printf("dead block=%s rank=%d seed=%s\n",b.name.c_str(),rank,channel[j]);
                    ++dead;
                }
            }
        }
        for (int j=0;j<3;++j) {
            norm[j]=std::sqrt(norm[j]); err[j]=std::sqrt(err[j]);
            std::printf("precision block=%s seed=%s norm=%.12g relL2=%.12g signed=%.12g",b.name.c_str(),channel[j],norm[j],err[j]/norm[j],bias[j]/idx.size());
            gate(dead==0 && std::isfinite(norm[j]) && err[j]<=5e-4*norm[j]+1e-7);
        }
        Values v(idx.size()),trial(w.begin()+start,w.begin()+start+size);
        // Directions depend on absolute parameter indices, not on the AD
        // answer. Exercise each active row even if its gradient is missing.
        for (int dir=0;dir<(ace?2:1);++dir) {
            double length=0;
            for (size_t k=0;k<v.size();++k) {
                v[k]=std::sin((idx[k]+1)*(dir?.917:1.715));
                length+=v[k]*v[k];
            }
            V3 ad{};
            for (size_t k=0;k<v.size();++k) {
                v[k]/=std::sqrt(length);
                for (int j=0;j<3;++j) ad[j]+=v[k]*g[j][idx[k]];
            }
            auto at=[&](double h) {
                for (size_t k=0;k<v.size();++k) trial[idx[k]-start]=w[idx[k]]+h*v[k];
                upload(p.model.d_P+start,trial.data(),trial.size());
                return p.predict();
            };
            const double h=1e-3;
            V3 coarse=objective.difference(at(h),at(-h));
            V3 fine=objective.difference(at(h/2),at(-h/2));
            upload(p.model.d_P+start,w.data()+start,size);
            for (int j=0;j<3;++j) {
                double fd=(8*fine[j]-coarse[j])/(6*h);
                double rel=magnitude(fd-ad[j])/std::max(1e-4,std::abs(fd));
                std::printf("fd block=%s dir=%d seed=%s ad=%.12g fd=%.12g relative=%.12g",b.name.c_str(),dir,channel[j],ad[j],fd,rel);
                gate(rel<1e-6);
            }
        }
    }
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

// Independent covariance of the learned energy, vector forces and full
// symmetric virial. The lattice transforms together with its periodic images.
void symmetry(Probe& p,const Frame& f,const Prediction& y) {
    V3 net{};
    for (int i=0;i<3*f.n;++i) net[i%3]+=y.f[i];
    double n3=std::sqrt(inner(net,net));
    std::printf("newton norm=%.12g",n3); gate(n3<1e-13);
    for (int sign:{-1,1,0}) {
        Mat r{};
        for (int i=0;i<3;++i) for (int j=0;j<3;++j)
            r[3*i+j]=sign?sign*((i==j)-(i+1)*(j+1)/7.):double(i==j);
        Frame q=f;
        for (int k=0;k<3;++k) {
            auto a=apply_matrix(r,f.cell+3*k);
            std::copy(a.begin(),a.end(),q.cell+3*k);
        }
        Values force(3*f.n);
        for (int i=0;i<f.n;++i) {
            int j=sign?i:f.n-i-1;
            q.sp[i]=f.sp[j]; q.Z[i]=f.Z[j];
            auto x=apply_matrix(r,f.pos.data()+3*j),v=apply_matrix(r,y.f.data()+3*j);
            for (int k=0;k<3;++k) {
                q.pos[3*i+k]=x[k]+(!sign && i==0?f.cell[k]:0.);
                force[3*i+k]=v[k];
            }
        }
        p.geometry(q);
        auto z=p.predict();
        Mat w{};
        for (int k=0;k<6;++k) {
            int a=ab[k][0],b=ab[k][1];
            w[3*a+b]=w[3*b+a]=y.w[k];
        }
        double dw=0;
        for (int k=0;k<6;++k) {
            auto v=apply_matrix(w,r.data()+3*ab[k][1]);
            double expected=std::inner_product(v.begin(),v.end(),r.data()+3*ab[k][0],0.);
            dw=std::max(dw,magnitude(expected-z.w[k]));
        }
        double de=magnitude(z.e-y.e),df=maxdiff(force,z.f);
        std::printf("symmetry det=%d permute_image=%d E=%.12g F=%.12g W=%.12g",-sign,!sign,de,df,dw);
        gate(de<1e-12 && df<1e-12 && dw<1e-11);
    }
}

void physical(Probe& p,Frame& f,bool all) {
    p.geometry(f);
    auto y=p.predict();
    if (all) {
        int images=0;
        for (int i=0;i<f.n;++i) for (int e=f.csr1.row[i];e<f.csr1.row[i+1];++e) images+=f.csr1.col[e]==i;
        require(images>0,"no periodic self-images");
        std::printf("geometry atoms=%d self_images=%d\n",f.n,images);
    }
    symmetry(p,f,y);
    int strongest=0;
    for (int i=1;i<3*f.n;++i) if (std::abs(y.f[i])>std::abs(y.f[strongest])) strongest=i;
    Frame q=f;
    for (int k=-3*f.n;k<6;++k) {
        if (k<0 && !all && -1-k!=strongest) continue;
        auto energy=[&](double h) {
            q.pos=f.pos;
            std::copy_n(f.cell,9,q.cell);
            if (k<0) q.pos[-1-k]+=h;
            else {
                const int a=ab[k][0],b=ab[k][1];
                for (int i=0;i<f.n;++i) q.pos[3*i+a]+=h*f.pos[3*i+b];
                for (int i=0;i<3;++i) q.cell[3*i+a]+=h*f.cell[3*i+b];
            }
            double residual=p.energy(q);
            return std::array<double,2>{residual,q.E_zbl};
        };
        const double h=k<0?4e-4:8e-5;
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
            if (!id) derivatives(p,f);
            physical(p,f,!id);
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
