// SPDX-License-Identifier: GPL-2.0-only
#pragma once
// Wu et al., arXiv:2612.16718 S1A–C,F and Table S2. Host reference for
// MIRAP-M, using the published readout.py independent-tuple convention.
// Only the common unfused FiLM and ZBL algebra is taken from the S oracle.
#include "mirap_oracle.cuh"

namespace mirap_m_oracle {
using mirap_oracle::Film;
using mirap_oracle::Gate;
using mirap_oracle::Vec;
using mirap_oracle::pi;
using mirap_oracle::silu;
using A=std::array<double,222>;
using Q=std::array<double,393>;
constexpr int width[]={24,12,10,8,6}, rank[]={0,4,4,2,2};

struct Layout {
    int species,heads;
    Film radial,angular;
    int desc,fit,emb,composition,g1,a1,g2,a2,w1,b1,w2,b2,w,v,total;
    Layout(int s,int h):species(s),heads(h),radial(0,s,24),angular(radial.end,s,12),
        desc(angular.end),fit(desc+460),emb(fit),composition(emb+s*32),
        g1(composition+s*16),a1(g1+16*32),g2(a1+32),a2(g2+32*8),w1(a2+8),
        b1(w1+8*425*256),w2(b1+8*256),b2(w2+8*256*256),w(b2+8*256),
        v(w+h*s*256),total(v+h*s*393) {}
};

// Real Schmidt convention, m=-l..l. The C++ associated Legendre functions
// omit the Condon–Shortley phase. No Cartesian CUDA polynomial is reused.
inline std::array<double,25> spherical(double z,double phi) {
    std::array<double,25> h{};
    z=std::clamp(z,-1.,1.);
    for (int l=1;l<=4;++l) for (int m=0;m<=l;++m) {
        double norm=m?2.:1.;
        for (int k=l-m+1;k<=l+m;++k) norm/=k;
        double p=std::sqrt(norm)*std::assoc_legendre(l,m,z);
        h[l*l+l+m]=p*std::cos(m*phi);
        if (m) h[l*l+l-m]=p*std::sin(m*phi);
    }
    return h;
}

// Total degree <= 12: 13 azimuths kill every nonconstant Fourier mode;
// seven Gaussian nodes integrate the remaining polynomial. Repeat with a
// different, over-resolved grid and require the sparse tensors to agree.
struct Triple {
    struct Term {int i,j,k; double g;};
    int a,b,c;
    std::vector<Term> terms;
    std::vector<Term> integrate(int n,int az) const {
        double t[9][9][9]={};
        for (int s=0;s<n;++s) {
            double z=std::cos(pi*(s+.75)/(n+.5));
            auto slope=[&](){return n*(std::legendre(n-1,z)-z*std::legendre(n,z))/(1-z*z);};
            for (int j=0;j<8;++j) z-=std::legendre(n,z)/slope();
            double weight=1/((1-z*z)*slope()*slope()*az);
            for (int f=0;f<az;++f) {
                auto h=spherical(z,2*pi*(f+.25)/az);
                for (int i=0;i<=2*a;++i) for (int j=0;j<=2*b;++j) for (int k=0;k<=2*c;++k)
                    t[i][j][k]+=weight*h[a*a+i]*h[b*b+j]*h[c*c+k];
            }
        }
        std::vector<Term> out;
        double sq=0;
        for (int i=0;i<=2*a;++i) for (int j=0;j<=2*b;++j) for (int k=0;k<=2*c;++k) {
            double v=t[i][j][k];
            if (std::abs(v)>1e-14) {out.push_back({i,j,k,v});sq+=v*v;}
        }
        if (out.empty()) throw std::runtime_error("empty MIRAP-M coupling");
        double normal=std::copysign(std::sqrt(sq),out[0].g);
        for (auto& e:out) e.g/=normal;
        return out;
    }
    Triple(int x,int y,int z):a(x),b(y),c(z),terms(integrate(10,21)) {
        auto other=integrate(7,13);
        if (other.size()!=terms.size()) throw std::runtime_error("Gaunt support changed");
        for (size_t s=0;s<terms.size();++s) {
            auto u=terms[s],v=other[s];
            if (u.i!=v.i || u.j!=v.j || u.k!=v.k || !(std::abs(u.g-v.g)<1e-13))
                throw std::runtime_error("Gaunt quadrature not converged");
        }
    }
    double operator()(const double* x,const double* y,const double* z) const {
        double r=0;
        for (auto e:terms) r+=e.g*x[e.i]*y[e.j]*z[e.k];
        return r;
    }
};

// Raw moment enumeration independent of the packed topology. Reciprocal
// bounds include periodic self-images, even for skew cells and unwrapped sites.
template<class Frame> std::vector<A> moments(const Frame& f,const Layout& d,const double* p,double& core) {
    std::vector<A> all(f.n);
    Vec row[3];
    int radius[3];
    for (int i=0;i<3;++i) {
        auto& n=row[i];
        n=mirap_oracle::cross(f.cell+3*((i+1)%3),f.cell+3*((i+2)%3));
        double volume=std::inner_product(n.begin(),n.end(),f.cell+3*i,0.);
        for (double& v:n) v/=volume;
        radius[i]=f.pbc[i]?int(std::floor(6*std::hypot(n[0],n[1],n[2])+.5)):0;
    }
    core=0;
    for (int i=0;i<f.n;++i) {
        A& a=all[i];
        a[220]=a[221]=.25;
        for (int j=0;j<f.n;++j) {
            Vec v{},nearest{};
            for (int k=0;k<3;++k) v[k]=f.pos[3*j+k]-f.pos[3*i+k];
            for (int k=0;k<3;++k) if (f.pbc[k])
                nearest[k]=std::round(std::inner_product(v.begin(),v.end(),row[k].begin(),0.));
            for (int x=-radius[0];x<=radius[0];++x) for (int y=-radius[1];y<=radius[1];++y)
                for (int z=-radius[2];z<=radius[2];++z) {
                    if (i==j && !x && !y && !z) continue;
                    Vec u{};
                    for (int k=0;k<3;++k) u[k]=v[k]+(x-nearest[0])*f.cell[k]+(y-nearest[1])*f.cell[k+3]+(z-nearest[2])*f.cell[k+6];
                    double r=std::hypot(u[0],u[1],u[2]);
                    if (r>=6) continue;
                    double radial[24]={},chi=mirap_oracle::cutoff(r/6);
                    amplitudes(p,d.radial,r/6,f.sp[j],radial);
                    a[220]+=chi*chi;
                    for (int k=0;k<24;++k) a[k]+=chi*radial[k];
                    if (r>=5) continue;
                    if (r<2.5) core+=.5*mirap_oracle::core(f.Z[i],f.Z[j],r);
                    double angular[12]={}; chi=mirap_oracle::cutoff(r/5);
                    amplitudes(p,d.angular,r/5,f.sp[j],angular);
                    a[221]+=chi*chi;
                    auto h=spherical(u[2]/r,std::atan2(u[1],u[0]));
                    int pos=24;
                    for (int l=1;l<=4;++l) for (int m=l*l;m<(l+1)*(l+1);++m)
                        for (int k=0;k<width[l];++k) a[pos++]+=chi*h[m]*angular[k];
                }
        }
        a[220]=std::sqrt(a[220]);a[221]=std::sqrt(a[221]);
        for (int k=0;k<220;++k) a[k]/=a[k<24?220:221];
    }
    return all;
}

inline Q describe(const A& a,const double* mix) {
    static const Triple triples[]={{1,1,2},{1,2,3},{1,3,4},{2,2,2},{2,2,4},{2,3,3},{2,4,4},{3,3,4},{4,4,4},{2,1,1}};
    double x[5][12][9]={},b[5][4][9]={};
    const double* projection=mix+344;
    int offset=24;
    for (int l=1;l<=4;++l) {
        for (int m=0;m<=2*l;++m,offset+=width[l]) for (int i=0;i<width[l];++i) {
            double z=a[offset+i];
            for (int j=0;j<width[l];++j) z+=a[offset+j]*mix[j*width[l]+i];
            x[l][i][m]=z;
            for (int k=0;k<rank[l];++k) b[l][k][m]+=z*projection[i*rank[l]+k];
        }
        projection+=width[l]*rank[l];mix+=width[l]*width[l];
    }
    Q q{};
    std::copy_n(a.begin(),24,q.begin());
    int n=24;
    auto gram=[&](int l,int i,int j){return std::inner_product(x[l][i],x[l][i]+2*l+1,x[l][j],0.);};
    for (int l:{1,2}) for (int i=0;i<width[l];++i) for (int j=i;j<width[l];++j)
        q[n++]=(i==j?1.:std::sqrt(2.))*gram(l,i,j);
    for (int id=0;id<9;++id) {
        const auto& g=triples[id];
        for (int i=0;i<rank[g.a];++i) for (int j=g.a==g.b?i:0;j<rank[g.b];++j)
            for (int k=g.b==g.c?j:0;k<rank[g.c];++k) {
                int mult=1;
                if (g.a==g.c) mult=(i==k?1:(i==j || j==k)?3:6);
                else if ((g.a==g.b && i!=j) || (g.b==g.c && j!=k)) mult=2;
                q[n++]=std::sqrt(double(mult))*g(b[g.a][i],b[g.b][j],b[g.c][k]);
            }
    }
    if (n!=319) throw std::runtime_error("M bispectrum dimension");
    for (int i=0;i<4;++i) for (int j=0;j<4;++j) {
        Vec y{};
        for (auto e:triples[9].terms) y[e.k]+=e.g*b[2][i][e.i]*b[1][j][e.j];
        q[n++]=std::inner_product(y.begin(),y.end(),y.begin(),0.);
    }
    for (int l:{3,4}) for (int i=0;i<width[l];++i) q[n++]=gram(l,i,i);
    for (int id:{3,0,1,5,2}) {
        const auto& g=triples[id];
        for (int i=0;i<width[g.c];++i) q[n++]=g(x[g.a][i],x[g.b][i],x[g.c][i]);
    }
    if (n!=391) throw std::runtime_error("M descriptor dimension");
    q[n++]=a[220];q[n]=a[221];
    return q;
}

template<class Frame> Gate gate(const Frame& f,const Layout& d,const double* p) {
    Gate a;
    std::copy_n(p+d.a2,8,a.begin());
    for (int k=0;k<32;++k) {
        double pre=p[d.a1+k];
        for (int t:f.sp) for (int j=0;j<16;++j) pre+=p[d.composition+16*t+j]*p[d.g1+32*j+k]/f.n;
        for (int j=0;j<8;++j) a[j]+=silu(pre)*p[d.g2+8*k+j];
    }
    double m=*std::max_element(a.begin(),a.end()),sum=0;
    for (double& v:a) sum+=(v=std::exp(v-m));
    for (double& v:a) v/=sum;
    return a;
}
// Do not merge the experts. Fold only the final weighted affine outputs
// before the nonlinearity. The checkpoint stores two 128-column slabs.
inline void layer(const double* x,int n,const double* w,const double* bias,const Gate& alpha,double* y) {
    std::fill_n(y,256,0.);
    for (int k=0;k<8;++k) for (int slab=0;slab<2;++slab) {
        double z[128];
        std::copy_n(bias,128,z);bias+=128;
        for (int j=0;j<n;++j,w+=128) for (int i=0;i<128;++i) z[i]+=w[i]*x[j];
        for (int i=0;i<128;++i) y[128*slab+i]+=alpha[k]*z[i];
    }
    for (int i=0;i<256;++i) y[i]=silu(y[i]);
}
struct Result {
    double energy=0,core=0;
    Gate alpha;
    std::vector<A> a;
    std::vector<Q> q;
};
template<class Frame> Result evaluate(const Frame& f,const Layout& d,const double* p,const double* stats) {
    Result y;
    y.alpha=gate(f,d,p);
    y.a=moments(f,d,p,y.core);
    y.q.reserve(f.n);
    for (int i=0;i<f.n;++i) {
        const auto& q=y.q.emplace_back(describe(y.a[i],p+d.desc));
        double x[425],h[256],b[256];
        for (int j=0;j<393;++j) x[j]=(q[j]-stats[j])*stats[393+j];
        std::copy_n(p+d.emb+32*f.sp[i],32,x+393);
        layer(x,425,p+d.w1,p+d.b1,y.alpha,h);
        layer(h,256,p+d.w2,p+d.b2,y.alpha,b);
        int row=d.species*f.head_id+f.sp[i];
        y.energy+=std::inner_product(b,b+256,p+d.w+256*row,0.)+std::inner_product(x,x+393,p+d.v+393*row,0.);
    }
    return y;
}
} // namespace mirap_m_oracle
