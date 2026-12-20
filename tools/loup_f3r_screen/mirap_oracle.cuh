// SPDX-License-Identifier: GPL-2.0-only
#pragma once
// CPU only. Wu et al., arXiv:2612.16718, S1A–C,F and Table S2 (OMat24 S).
// Shape and sign conventions: mushroomfire/mirap 9b81c2d8, docs/theory.md,
// mirap/{model,coupling}.py. No native edge, descriptor, fitting,
// chemistry-folding or differentiation implementation is used here.
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace mirap_oracle {
using Vec=std::array<double,3>;
using A=std::array<double,100>;
using Q=std::array<double,119>;
using Gate=std::array<double,8>;
constexpr double pi=3.14159265358979323846;

// The only shared ABI is flat checkpoint storage. Derive indices independently.
struct Film {
    int n,w,v,gamma,beta,u,end;
    Film(int i,int s,int channels):n(channels),w(i),v(w+9*n),gamma(v+9*4),
        beta(gamma+s*n),u(beta+s*n),end(u+s*n*4) {}
};
struct Layout {
    int species,heads;
    Film radial,angular;
    int desc,fit,emb,composition,g1,a1,g2,a2,w1,b1,w2,b2,w,v,total;
    Layout(int s,int h):species(s),heads(h),radial(0,s,16),angular(radial.end,s,8),
        desc(angular.end),fit(desc+148),emb(fit),composition(emb+s*32),
        g1(composition+s*16),a1(g1+16*32),g2(a1+32),a2(g2+32*8),w1(a2+8),
        b1(w1+8*151*128),w2(b1+8*128),b2(w2+8*128*128),w(b2+8*128),
        v(w+h*s*128),total(v+h*s*119) {}
};

// Real Schmidt-normalized harmonics, sine for negative m, no Condon–Shortley
// phase. Evaluate via associated Legendre recurrence rather than edge polynomials.
using Harmonics=std::array<double,16>;
inline Harmonics harmonics(double x,double y,double z) {
    Harmonics ylm{};
    const double phi=std::atan2(y,x);
    double pmm=1;
    for (int m=0;m<=3;++m) {
        double prev=0,p=pmm;
        for (int l=m;l<=3;++l) {
            double ratio=m?2.:1.;
            for (int d=l-m+1;d<=l+m;++d) ratio/=d;
            const double b=std::sqrt(ratio)*p;
            ylm[l*l+l+m]=b*std::cos(m*phi);
            if (m) ylm[l*l+l-m]=b*std::sin(m*phi);
            const double next=((2*l+1)*z*p-(l+m)*prev)/(l-m+1);
            prev=p; p=next;
        }
        pmm*=(2*m+1)*std::hypot(x,y);
    }
    return ylm;
}

// Integrate each coupling separately. Five Gauss–Legendre nodes and eleven
// azimuths integrate these products (maximum total degree eight) exactly.
struct Gaunt {
    int l,r,t;
    struct Term {int i,j,k; double value;};
    std::vector<Term> terms;
    Gaunt(int a,int b,int c):l(a),r(b),t(c) {
        const double z[5]={-.906179845938664,-.5384693101056831,0,.5384693101056831,.906179845938664};
        const double w[5]={.2369268850561891,.4786286704993665,128./225,.4786286704993665,.2369268850561891};
        double integral[7][7][7]={};
        for (int n=0;n<5;++n) for (int j=0;j<11;++j) {
            double s=std::sqrt(1-z[n]*z[n]),p=2*pi*j/11;
            auto h=harmonics(s*std::cos(p),s*std::sin(p),z[n]);
            for (int u=0;u<=2*l;++u) for (int v=0;v<=2*r;++v) for (int k=0;k<=2*t;++k)
                integral[u][v][k]+=w[n]*h[l*l+u]*h[r*r+v]*h[t*t+k]/22;
        }
        double norm=0;
        for (int i=0;i<=2*l;++i) for (int j=0;j<=2*r;++j) for (int k=0;k<=2*t;++k) {
            double x=integral[i][j][k];
            if (std::abs(x)>1e-14) {terms.push_back({i,j,k,x}); norm+=x*x;}
        }
        if (terms.empty()) throw std::runtime_error("empty MIRAP coupling");
        const double denom=std::copysign(std::sqrt(norm),terms.front().value);
        for (auto& e:terms) e.value/=denom;
    }
};

// The neural radial functions are evaluated as unfused FiLM and mode sums
// (Eqs. S2–S4), not by multiplying a precompiled per-neighbor table.
inline void amplitudes(const double* p,const Film& f,double ratio,int sender,double* out) {
    const double u=ratio-1,x=2*u*u-1;
    double prev=1,now=x,mode[4]={};
    for (int k=0;k<9;++k) {
        const double basis=(1+prev)*.5;
        for (int c=0;c<f.n;++c) out[c]+=basis*p[f.w+k*f.n+c];
        for (int j=0;j<4;++j) mode[j]+=basis*p[f.v+4*k+j];
        double next=2*x*now-prev; prev=now; now=next;
    }
    for (int c=0;c<f.n;++c) {
        const int row=sender*f.n+c;
        out[c]=out[c]*(1+p[f.gamma+row])+p[f.beta+row];
        for (int j=0;j<4;++j) out[c]+=p[f.u+4*row+j]*mode[j];
    }
}
inline double cutoff(double x) {return x<1?.5*(1+std::cos(pi*x)):0;}

// Grimme et al., JCP 132, 154104 (2010), GPUMD D3-radius convention as
// tabulated in mirap/common/constants.py. ZBL source inverse screening uses
// the literal 2.134563, not a division by the rounded length in Eq. S26.
inline double core(int a,int b,double r) {
    constexpr double rad[]={0,.426667,.613333,1.6,1.25333,1.02667,1.,.946667,.84,
        .853333,.893333,1.86667,1.66667,1.50667,1.38667,1.46667,1.36,
        1.32,1.28,2.34667,2.05333,1.77333,1.62667,1.61333,1.46667,
        1.42667,1.38667,1.33333,1.32,1.34667,1.45333,1.49333,1.45333,
        1.53333,1.46667,1.52,1.56,2.52,2.22667,1.96,1.85333,
        1.76,1.65333,1.53333,1.50667,1.50667,1.44,1.53333,1.64,
        1.70667,1.68,1.68,1.64,1.76,1.74667,2.78667,2.34667,
        2.16,1.96,2.10667,2.09333,2.08,2.06667,2.01333,2.02667,
        2.01333,2.,1.98667,1.98667,1.97333,2.04,1.94667,1.82667,
        1.74667,1.64,1.57333,1.54667,1.48,1.49333,1.50667,1.76,
        1.73333,1.73333,1.81333,1.74667,1.84,1.89333,2.68,2.41333,
        2.22667,2.10667,2.02667,2.04,2.05333,2.06667};
    if (a<1 || b<1 || a>94 || b>94) throw std::runtime_error("non-OMat element");
    const double outer=std::min(2.5,.7*(rad[a]+rad[b]));
    if (r>=outer) return 0;
    const double x=2.134563*r*(std::pow(double(a),.23)+std::pow(double(b),.23));
    double phi=.18175*std::exp(-3.1998*x)+.50986*std::exp(-.94229*x)+
               .28022*std::exp(-.4029*x)+.02817*std::exp(-.20162*x);
    return 14.399645*a*b*phi*cutoff(r/outer)/r;
}

inline Vec cross(const double* u,const double* v) {
    return {u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]};
}

// Enumerate lattice translates from reciprocal-plane distances. Do not reuse
// the training CSR, image vectors or its directional masks in the reference.
template<class Frame> std::vector<A> moments(const Frame& f,const Layout& d,const double* p,double& zbl) {
    std::vector<A> result(f.n);
    Vec row[3];
    for (int j=0;j<3;++j) {
        row[j]=cross(f.cell+3*((j+1)%3),f.cell+3*((j+2)%3));
        double vol=std::inner_product(row[j].begin(),row[j].end(),f.cell+3*j,0.);
        for (auto& x:row[j]) x/=vol;
    }
    zbl=0;
    for (int i=0;i<f.n;++i) {
        auto& a=result[i];
        a[98]=a[99]=.25;
        for (int j=0;j<f.n;++j) {
            Vec v{};
            for (int k=0;k<3;++k) v[k]=f.pos[3*j+k]-f.pos[3*i+k];
            int lo[3]={},hi[3]={};
            for (int k=0;k<3;++k) if (f.pbc[k]) {
                auto& n=row[k];
                double mid=-std::inner_product(n.begin(),n.end(),v.begin(),0.);
                double h=6*std::hypot(n[0],n[1],n[2]);
                lo[k]=int(std::ceil(mid-h)); hi[k]=int(std::floor(mid+h));
            }
            for (int x=lo[0];x<=hi[0];++x) for (int y=lo[1];y<=hi[1];++y) for (int z=lo[2];z<=hi[2];++z) {
                if (i==j && x==0 && y==0 && z==0) continue;
                Vec u{};
                for (int k=0;k<3;++k) u[k]=v[k]+x*f.cell[k]+y*f.cell[k+3]+z*f.cell[k+6];
                double r=std::hypot(u[0],u[1],u[2]);
                if (r>=6) continue;
                double radial[16]={},c=cutoff(r/6);
                amplitudes(p,d.radial,r/6,f.sp[j],radial);
                a[98]+=c*c;
                for (int k=0;k<16;++k) a[k]+=c*radial[k];
                if (r>=5) continue;
                if (r<2.5) zbl+=.5*core(f.Z[i],f.Z[j],r);
                double angular[8]={}; c=cutoff(r/5);
                amplitudes(p,d.angular,r/5,f.sp[j],angular);
                a[99]+=c*c;
                auto harmon=harmonics(u[0]/r,u[1]/r,u[2]/r);
                int next=16;
                for (int l=1;l<=3;++l) for (int m=l*l;m<(l+1)*(l+1);++m)
                    for (int k=0;k<10-2*l;++k) a[next++]+=c*angular[k]*harmon[m];
            }
        }
        a[98]=std::sqrt(a[98]); a[99]=std::sqrt(a[99]);
        for (int i=0;i<98;++i) a[i]/=a[i<16?98:99];
    }
    return result;
}

inline Q describe(const A& a,const double* mix) {
    // Use channel-major blocks internally, opposite to the device tape.
    double x[4][8][7]={},b[4][2][7]={};
    constexpr int width[]={0,8,6,4},rank[]={0,2,2,1};
    const double* projection=mix+116;
    int offset=16;
    for (int l=1;l<=3;++l) {
        for (int m=0;m<=2*l;++m,offset+=width[l]) {
            for (int c=0;c<width[l];++c) {
                double z=a[offset+c];
                for (int j=0;j<width[l];++j) z+=a[offset+j]*mix[j*width[l]+c];
                x[l][c][m]=z;
                for (int k=0;k<rank[l];++k) b[l][k][m]+=z*projection[c*rank[l]+k];
            }
        }
        projection+=rank[l]*width[l]; mix+=width[l]*width[l];
    }
    Q q{};
    std::copy_n(a.begin(),16,q.begin());
    int n=16;
    auto gram=[&](int l,int i,int j) {
        return std::inner_product(x[l][i],x[l][i]+2*l+1,x[l][j],0.);
    };
    for (int l:{1,2}) for (int i=0;i<width[l];++i) for (int j=i;j<width[l];++j)
        q[n++]=(i==j?1.:std::sqrt(2.))*gram(l,i,j);
    static const Gaunt gaunts[]={{1,1,2},{1,2,3},{2,2,2},{2,3,3},{2,1,1}};
    auto triple=[](const Gaunt& g,const double* a,const double* b,const double* c) {
        double v=0;
        for (auto e:g.terms) v+=a[e.i]*b[e.j]*c[e.k]*e.value;
        return v;
    };
    for (int id=0;id<4;++id) {
        const auto& g=gaunts[id];
        for (int i=0;i<rank[g.l];++i) for (int j=(g.l==g.r?i:0);j<rank[g.r];++j)
            for (int k=(g.r==g.t?j:0);k<rank[g.t];++k) {
                int mult=1;
                if (g.l==g.t) mult=i==k?1:3; // 222 has only two probe indices
                else if ((g.l==g.r && i!=j) || (g.r==g.t && j!=k)) mult=2;
                q[n++]=std::sqrt(double(mult))*triple(g,b[g.l][i],b[g.r][j],b[g.t][k]);
            }
    }
    for (int i=0;i<2;++i) for (int j=0;j<2;++j) {
        Vec y{};
        for (auto e:gaunts[4].terms) y[e.k]+=b[2][i][e.i]*b[1][j][e.j]*e.value;
        q[n++]=std::inner_product(y.begin(),y.end(),y.begin(),0.);
    }
    for (int i=0;i<4;++i) q[n++]=gram(3,i,i);
    for (int id:{2,0,1,3}) {
        const auto& g=gaunts[id];
        for (int i=0;i<width[g.t];++i) q[n++]=triple(g,x[g.l][i],x[g.r][i],x[g.t][i]);
    }
    if (n!=117) throw std::runtime_error("wrong MIRAP-S invariant count");
    q[117]=a[98]; q[118]=a[99];
    return q;
}

inline double silu(double x) {return x/(1+std::exp(-x));}
template<class Frame> Gate gate(const Frame& f,const Layout& d,const double* p) {
    double avg[16]={};
    for (int sp:f.sp) for (int j=0;j<16;++j) avg[j]+=p[d.composition+16*sp+j]/f.n;
    Gate coeff;
    std::copy_n(p+d.a2,8,coeff.begin());
    for (int i=0;i<32;++i) {
        double y=p[d.a1+i];
        for (int j=0;j<16;++j) y+=avg[j]*p[d.g1+32*j+i];
        double a=silu(y);
        for (int j=0;j<8;++j) coeff[j]+=a*p[d.g2+8*i+j];
    }
    double m=*std::max_element(coeff.begin(),coeff.end()),sum=0;
    for (auto& v:coeff) sum+=(v=std::exp(v-m));
    for (auto& v:coeff) v/=sum;
    return coeff;
}

// Apply all eight affine networks before mixing, not an already merged W.
inline void layer(const double* x,int n,const double* w,const double* b,const Gate& alpha,double* y) {
    std::fill_n(y,128,0.);
    for (int expert=0;expert<8;++expert) {
        double z[128];
        std::copy_n(b+128*expert,128,z);
        for (int k=0;k<n;++k) {
            for (int i=0;i<128;++i) z[i]+=x[k]*w[i];
            w+=128;
        }
        for (int i=0;i<128;++i) y[i]+=alpha[expert]*z[i];
    }
    for (int i=0;i<128;++i) y[i]=silu(y[i]);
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
        double x[151],h1[128],h2[128];
        for (int j=0;j<119;++j) x[j]=(q[j]-stats[j])*stats[119+j];
        std::copy_n(p+d.emb+32*f.sp[i],32,x+119);
        layer(x,151,p+d.w1,p+d.b1,y.alpha,h1);
        layer(h1,128,p+d.w2,p+d.b2,y.alpha,h2);
        int row=d.species*f.head_id+f.sp[i];
        y.energy+=std::inner_product(h2,h2+128,p+d.w+128*row,0.)+
                  std::inner_product(x,x+119,p+d.v+119*row,0.);
    }
    return y;
}
} // namespace mirap_oracle
