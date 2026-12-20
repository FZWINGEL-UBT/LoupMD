#pragma once
// Wu, Chang, Mäkinen, Esfandiarpour, Ala-Nissila & Alava,
// arXiv:2612.16718, S1A–C, S1F–G, Table S2, OMat24 S (not XL/X).
// Included inside loup_f_g1 after the directed displacement/dual helper.
#include "mirap_moments.cuh"
#include "mirap_descriptor.cuh"
#include "mirap_fit.cuh"

namespace mirap {
constexpr int merged_size=fitting::stride;
struct Layout {
    int angular,desc,fit,total;
    static int radial_count(int s,int width) { return 9*(width+4)+s*width*6; }
    Layout(int s,int heads):angular(radial_count(s,16)),desc(angular+radial_count(s,8)),
        fit(desc+148),total(fit+FitLayout(s,heads).total) {}
};

// v1.0.0 mirap/model.py: learned radial channels and modes, FiLM,
// orthonormal probe columns, initially identical composition experts.
// Independent native Rng64 draws; no checkpoint tensors are transferred.
template<class R> std::vector<R> initial(int s,int heads,uint64_t seed) {
    const Layout l(s,heads);
    const FitLayout f(s,heads);
    std::vector<R> p(l.total,0);
    Rng64 rng(seed);
    auto normal=[&](int i,int n,double scale) {
        for (int j=0;j<n;++j) p[i+j]=R(rng.normal()*scale);
    };
    auto radial=[&](int at,int width) {
        normal(at,9*(width+4),1./3);
        normal(at+9*(width+4)+2*width*s,4*width*s,.1);
    };
    radial(0,16); radial(l.angular,8);
    int at=l.desc+64+36+16;
    auto probe=[&](int rows,int cols) {
        double v[8][2];
        for (int c=0;c<cols;++c) {
            for (int i=0;i<rows;++i) v[i][c]=rng.normal();
            if (c) {
                double d=0;
                for (int i=0;i<rows;++i) d+=v[i][0]*v[i][1];
                for (int i=0;i<rows;++i) v[i][1]-=d*v[i][0];
            }
            double n=0;
            for (int i=0;i<rows;++i) n+=v[i][c]*v[i][c];
            n=1/std::sqrt(n);
            for (int i=0;i<rows;++i) p[at+i*cols+c]=R(v[i][c]*=n);
        }
        at+=rows*cols;
    };
    probe(8,2); probe(6,2); probe(4,1);
    normal(l.fit+f.emb,s*32,1);
    normal(l.fit+f.gate_emb,s*16,1);
    normal(l.fit+f.gate_w1,16*32,1./4);
    normal(l.fit+f.gate_w2,32*8,1/std::sqrt(32.));
    auto experts=[&](int offset,int rows) {
        const int n=rows*128;
        normal(l.fit+offset,n,1/std::sqrt(double(rows)));
        R* first=p.data()+l.fit+offset;
        for (int k=1;k<8;++k) std::copy_n(first,n,first+k*n);
    };
    experts(f.w1,151); experts(f.w2,128);
    return p;
}

// T protocol: same blocked SOAP and cautious Adam split as the native
// trainer, not the paper's Muon. Every contiguous range registered once.
// W1 is blocked on descriptor vs embedding to keep both dimensions <=128.
template<class Soap,class Adam> void register_groups(int s,int heads,Soap soap,Adam adam) {
    Layout l(s,heads); FitLayout f(s,heads);
    auto radial=[&](int off,int width) {
        soap(off,1,9,width); soap(off+9*width,1,9,4);
        off+=9*(width+4);
        adam(off,s*width); adam(off+s*width,s*width); adam(off+2*s*width,4*s*width);
    };
    radial(0,16); radial(l.angular,8);
    int m=l.desc;
    for (int w:{8,6,4}) { soap(m,1,w,w); m+=w*w; }
    soap(m,1,8,2); soap(m+16,1,6,2); adam(m+28,4);
    const int z=l.fit;
    adam(z+f.emb,s*32); adam(z+f.gate_emb,s*16);
    soap(z+f.gate_w1,1,16,32); adam(z+f.gate_b1,32);
    soap(z+f.gate_w2,1,32,8); adam(z+f.gate_b2,8);
    for (int k=0;k<8;++k) {
        const int a=z+f.w1+k*151*128;
        soap(a,1,119,128); soap(a+119*128,1,32,128);
    }
    adam(z+f.b1,8*128); soap(z+f.w2,8,128,128); adam(z+f.b2,8*128);
    adam(z+f.w,s*heads*128,1); adam(z+f.v,s*heads*119,1);
}

// Accumulate fixed S12 statistics without copying all training features
// through the host or depending on the order of floating point atomics.
template<class R> __global__ void ranges(int n,const R* q,double* out) {
    int c=threadIdx.x;
    if (c>=119) return;
    double sum=0,lo=double(q[c]),hi=lo;
    for (int i=0;i<n;++i) {
        double x=q[i*119+c];
        sum+=x; lo=fmin(lo,x); hi=fmax(hi,x);
    }
    out[c]+=sum; out[119+c]=fmin(out[119+c],lo); out[238+c]=fmax(out[238+c],hi);
}
} // namespace mirap

inline LoupFConfig LoupFConfig::mirap_config(const Vocab& v) {
    LoupFConfig c{};
    c.S=v.S; c.n_heads=v.n_heads;
    for (int i=0;i<v.S;++i) { c.sp_z[i]=v.sp_z[i]; c.sp_lmax[i]=3; }
    c.mirap_s=1; c.s1_kind=6; c.s1_regime=0;
    c.p_dim=0; c.sw_mode=SW_NONE; c.zbl_on=3; c.basis_r2=0;
    c.rc1=6; c.rc2=5; c.rc_tail=0; c.H1=128; c.H_exp=0; c.k2=2;
    c.finalize_layout();
    return c;
}

inline void LoupFConfig::finalize_mirap() {
    CG=1; R0=16; R1=8; R2=6; R3=4; R4=0; RTOT=34;
    OFF1=16; OFF2=40; OFF3=70; OFF4=98; M1=100;
    K1=K2=2; K3=1; K4=0; D_in1=119;
    n0=has_q=n_tm=0; n_pairs=S*(S+1)/2;
    off={}; off.total=mirap::Layout(S,n_heads).total;
}

inline bool LoupFConfig::valid_mirap() const {
    return mirap_s==1 && s1_kind==6 && !s1_regime && !p_dim && !sw_mode && !coll_on && !tail_k &&
        !basis_r2 && zbl_on==3 && rc1==6 && rc2==5 && !rc_tail && !warp1 && !warp2 && scale==1 &&
        H1==128 && !H_exp && k2==2 && !freeze_s1 && !private_width && !overlap_bank && !extra_gaunt &&
        !pair_context && !message_pass && !refine && !ordered && !chemical_mix && cutoff_order==2 &&
        !invariant_compression && !tensor_norm && !relay && !tensor_rank && !shell_phase && !site_rank &&
        !rotate_channels && !spline_knots && !packet_gates && spline_degree==3 && !matrix_depth &&
        !bond_joint && !scalar_joint && !site_joint && !angular_transport && !ace_backbone && !ace_high;
}
