// SPDX-License-Identifier: GPL-2.0-only
// Fixed-panel arithmetic comparison for the FACTO-S reconstruction
// (Liu et al., arXiv:2611.03276v2 §2.1, Table A1). Run the same driver
// separately against each source pin. No parameter tuning or updates.
#include "ace_checks.cuh"

namespace {
struct Errors {
    int count=0;
    double ww=0,ws=0,pp=0,ss=0,signed_sum=0,peak=0;
    void add(double w,double err,double vol) {
        double e=magnitude(err);
        ++count;
        ww+=e*e;ws+=w*w;pp+=(err/vol)*(err/vol);
        ss+=err;signed_sum+=err*((w>0)-(w<0));peak=std::max(peak,e);
    }
    void report() const {
        require(count>0 && ws>0,"no virial signal");
        std::printf(" entries=%d W_rms=%.15g W_rel=%.15g W_max=%.15g mean=%.15g signed=%.15g stress_rms=%.15g\n",
                    count,std::sqrt(ww/count),std::sqrt(ww/ws),peak,ss/count,signed_sum/count,std::sqrt(pp/count));
    }
};

// Include two oblique proper transforms about distinct axes, a plane
// reflection and a reversal of the atom order with a periodic origin shift.
Mat transform(int mode) {
    Mat r={1,0,0,0,1,0,0,0,1};
    if (!mode || mode==4) return r;
    if (mode==1 || mode==2) {
        for (int i=0;i<3;++i) for (int j=0;j<3;++j)
            r[3*i+j]=(mode==1?-1.:1.)*((i==j)-(i+1)*(j+1)/7.);
        return r;
    }
    // Unit quaternion (2,1,-2,4)/5.
    return {-15./25,-20./25,0, 12./25,-9./25,-20./25, 16./25,-12./25,15./25};
}
void measure(const char* path,const char* recipe,char** argv,Errors& pooled) {
    Checkpoint ck;
    std::string err;
    if (!LoupFModel<double>::read_ckpt_file(path,ck,&err)) throw std::runtime_error(err);
    require(ck.cfg.facto_s && ck.cfg.n_heads==2 && ck.cfg.S==83 && ck.cfg.zbl_on==4,"expected V48 two-head EMA");
    Probe p(ck);
    LoupFModel<float> fast;
    fast.init(ck.cfg,ck.vocab,1);fast.cfg=ck.cfg;
    std::vector<float> fp(ck.dE.begin(),ck.dE.end());
    upload(fast.d_P,fp.data(),fp.size());
    DevBatch<float> batch;
    Errors arm,contact_error[2],head_error[2];
    const char* name[]={"asym","sto","silica"};
    for (int id=0;id<3;++id) {
        Frame base=id?load_extxyz(argv[2+id],"matpes").at(0):fixture();
        for (int contact:{0,1}) for (int h:{0,1}) {
            Frame f=base;
            if (contact) md::contact(f,6.,.8);
            assign_frame(f,ck.vocab);f.head_id=h;f.head_name=ck.vocab.head_names[h];
            Mat reference{};
            for (int mode=0;mode<5;++mode) {
                auto r=transform(mode);
                Frame q=f;
                for (int k=0;k<3;++k) {
                    auto a=apply_matrix(r,f.cell+3*k);
                    std::copy_n(a.begin(),3,q.cell+3*k);
                }
                for (int i=0;i<f.n;++i) {
                    int j=mode==4?f.n-1-i:i;
                    q.Z[i]=f.Z[j];q.sp[i]=f.sp[j];
                    auto x=apply_matrix(r,f.pos.data()+3*j);
                    for (int k=0;k<3;++k) q.pos[3*i+k]=x[k]+(mode==4 && !i?f.cell[k]:0.);
                }
                p.geometry(q);
                p.model.eval_primal(p.batch,p.model.d_P);
                auto w=download(p.model.d_W6,6);
                batch.upload({&q},ck.vocab);
                fast.eval_primal(batch,fast.d_P);
                auto wf=download(fast.d_W6,6);
                Errors row;
                double covariance=0;
                for (int k=0;k<6;++k) {
                    int i=ab[k][0],j=ab[k][1];
                    if (!mode) reference[i*3+j]=reference[j*3+i]=w[k];
                    auto v=apply_matrix(reference,r.data()+3*j);
                    double expected=std::inner_product(v.begin(),v.end(),r.data()+3*i,0.);
                    covariance=std::max(covariance,magnitude(expected-w[k]));
                    for (Errors* stats:{&row,&arm,&head_error[h],&contact_error[contact],&pooled})
                        stats->add(w[k],wf[k]-w[k],q.vol);
                }
                std::printf("row recipe=%s geometry=%s contact=%d head=%d mode=%d covariance=%.12g",recipe,name[id],contact,h,mode,covariance);
                row.report();
                require(covariance<1e-11,"FP64 virial covariance");
            }
        }
    }
    std::printf("arm recipe=%s",recipe);arm.report();
    for (int j:{0,1}) {
        std::printf("contact_bin recipe=%s contact=%d",recipe,j);contact_error[j].report();
        std::printf("head_bin recipe=%s head=%d",recipe,j);head_error[j].report();
    }
}
} // namespace
int main(int argc,char** argv) try {
    require(argc==5,"usage: facto_virial trained-C.loupf trained-P.loupf sto-40.xyz Si12O4.xyz");
    Errors pooled;
    measure(argv[1],"C",argv,pooled);measure(argv[2],"P",argv,pooled);
    std::printf("pooled");pooled.report();
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"facto_virial: %s\n",e.what());return 1;
}
