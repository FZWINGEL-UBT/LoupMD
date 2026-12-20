// SPDX-License-Identifier: GPL-2.0-only
#pragma once
// S. Liu et al., https://arxiv.org/abs/2611.03276v2, §2.1, §4.1 and Table A1.
// Host-only energy for the explicitly labelled FACTO-S reconstruction. No
// generated CUDA polynomials, edge list, model contractions or gradients.
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <vector>
#include "../loup_f_gate1/facto_elements.hpp"

namespace facto_oracle {
constexpr int D=384,C=240,K=5,M=1072;
constexpr int width[]={0,128,64,32,16};
constexpr int first[]={0,0,128,192,224};
constexpr int components[]={0,0,384,704,928};
constexpr double pi=3.1415926535897932384626433832795;
using Vec=std::array<double,3>;
using Y=std::array<double,24>;
using Row=std::vector<double>;
inline double dot(const Vec& a,const Vec& b) {
    return std::inner_product(a.begin(),a.end(),b.begin(),0.);
}
inline Vec cross(const Vec& a,const Vec& b) {
    return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};
}
inline double silu(double x) { return x/(1+std::exp(-x)); }

// Eq. (2) is the complement of I_x(6,4). Evaluate the two tails as sums of
// positive Bernstein terms rather than using the production polynomial.
inline double envelope(double r) {
    if (r>=6) return 0;
    auto tail=[](double x,int lo,int hi) {
        constexpr int binom[]={1,9,36,84,126,126,84,36,9,1};
        double sum=0;
        for (int k=lo;k<=hi;++k) sum+=binom[k]*std::pow(x,k)*std::pow(1-x,9-k);
        return sum;
    };
    return tail(r/6,0,5)*(r>=1?1.:tail(r,6,9));
}

// A real basis with z as polar axis. The gauge of each l is immaterial for
// energies; compare the independent power of each channel, not signed entries
// in a gauge that might differ. The addition theorem fixes the integral scale.
inline Y real_y(const Vec& u) {
    Y y{};
    double theta=std::atan2(u[1],u[0]),z=std::clamp(u[2],-1.,1.);
    for (int l=1;l<=4;++l) {
        double norm=(2*l+1)/(4*pi);
        int center=l*(l+1)-1;
        y[center]=std::sqrt(norm)*std::legendre(l,z);
        for (int m=1;m<=l;++m) {
            norm/=(l-m+1)*(l+m);
            double a=std::sqrt(2*norm)*std::assoc_legendre(l,m,z);
            y[center+m]=a*std::cos(m*theta);
            y[center-m]=a*std::sin(m*theta);
        }
    }
    return y;
}
struct Edge {
    int i,j;
    double r;
    Vec unit;
    Y y;
};

template<class Frame> std::vector<Edge> images(const Frame& f) {
    Vec cell[3],inv[3];
    int span[3];
    for (int k=0;k<3;++k) std::copy_n(f.cell+3*k,3,cell[k].begin());
    double vol=dot(cell[0],cross(cell[1],cell[2]));
    if (!(std::abs(vol)>0)) throw std::runtime_error("singular periodic fixture");
    for (int k=0;k<3;++k) {
        inv[k]=cross(cell[(k+1)%3],cell[(k+2)%3]);
        for (double& x:inv[k]) x/=vol;
        span[k]=int(std::floor(6*std::sqrt(dot(inv[k],inv[k]))+.5));
    }
    std::vector<Edge> edges;
    for (int i=0;i<f.n;++i) for (int j=0;j<f.n;++j) {
        Vec d;
        for (int k=0;k<3;++k) d[k]=f.pos[3*j+k]-f.pos[3*i+k];
        int n[3];
        for (int k=0;k<3;++k) n[k]=int(std::round(dot(d,inv[k])));
        for (int a=-span[0];a<=span[0];++a) for (int b=-span[1];b<=span[1];++b)
            for (int c=-span[2];c<=span[2];++c) {
                if (i==j && !a && !b && !c) continue;
                Vec u;
                for (int k=0;k<3;++k) u[k]=d[k]+(a-n[0])*cell[0][k]+(b-n[1])*cell[1][k]+(c-n[2])*cell[2][k];
                double r=std::hypot(u[0],u[1],u[2]);
                if (r>=6) continue;
                if (r==0) throw std::runtime_error("coincident sites");
                for (double& x:u) x/=r;
                edges.push_back({i,j,r,u,real_y(u)});
            }
    }
    return edges;
}

// A diagnostic independent of the polar harmonic implementation; tests
// antipodal and arbitrary directions, separately for every angular degree.
inline double addition_error(const std::vector<Edge>& edges) {
    double error=0;
    for (const Edge& a:edges) for (const Edge& b:edges) if (a.i==b.i) {
        double z=std::clamp(dot(a.unit,b.unit),-1.,1.);
        for (int l=1;l<=4;++l) {
            int k=l*l-1;
            double v=std::inner_product(a.y.begin()+k,a.y.begin()+k+2*l+1,b.y.begin()+k,0.);
            error=std::max(error,std::abs(v-(2*l+1)*std::legendre(l,z)/(4*pi)));
        }
    }
    return error;
}

// Reconstruction of the fixed MatGL pair prior, from materialyzeai/matgl
// 12de876b2a4a557142bc07ffc9e9e95fe24d105b, layers/_zbl.py and utils/cutoff.py.
// This C2 cutoff is not the C3 envelope of the learned path.
inline double repulsion(int a,int b,double r) {
    const double s=(std::pow(a,.23)+std::pow(b,.23))/(.8854*.5291772105638411);
    const double x=s*r,t=1-r/6;
    double z=.18175*std::exp(-3.19980*x)+.50986*std::exp(-.94229*x)
             +.28022*std::exp(-.40290*x)+.02817*std::exp(-.20162*x);
    return 14.399645351950548*a*b*z/r*t*t*t*(10-15*t+6*t*t);
}

// Each field is the start of one contiguous [in,out] projection, or -1
// for a structurally absent term. Storage decoding is outside the algebra.
struct Layer {
    int gh,gt,qkv,bqkv,x,bx,uv[5],f,bf,abp,babp;
};
struct Layout {
    int radial=0,bradial=32*(D+C),elem=bradial+D,belem=elem+31*D;
    int readout,scale,shift,total;
    Layer layer[K]{};
    Layout(int species,int heads,int head) {
        int at=belem+D;
        auto next=[&](int size) {at+=size;return at-size;};
        for (int t=0;t<K;++t) {
            Layer& l=layer[t];
            l.gh=next(D);l.gt=t?next(C):-1;
            l.qkv=next(D*640);l.bqkv=next(640);l.x=next(D*D);l.bx=next(D);
            int cols=D+(t?D:0)+(t<K-1?C:0);
            l.abp=next(D*cols);l.babp=next(cols);
            for (int a=1;a<=4;++a) l.uv[a]=t?next(2*width[a]*width[a]):-1;
            l.f=t?next(D*C):-1;l.bf=t?next(D):-1;
        }
        readout=next(K*D*heads)+K*D*head;
        scale=next(species*heads)+species*head;
        shift=next(species*heads)+species*head;
        total=at;
    }
};

struct Step {
    Row h,t,x,norm_h,norm_t,feedback;
};
struct Result {
    double energy=0,core=0;
    Step step[K];
    Row initial;
};
inline void affine(const double* v,int n,const double* matrix,const double* bias,int channels,double* __restrict__ out) {
    if (bias) std::copy_n(bias,channels,out);
    else std::fill_n(out,channels,0.);
    for (int j=0;j<n;++j,matrix+=channels)
        for (int k=0;k<channels;++k) out[k]+=matrix[k]*v[j];
}
inline void activate(double* v,int count) {
    for (int j=0;j<count;++j) v[j]=silu(v[j]);
}
inline double rms2(const double* v,int count) {
    return std::inner_product(v,v+count,v,0.)/count;
}

inline void feedback(const double* tensor,double nu,const Layer& l,const double* p,
                     double* normalized,double* dots) {
    for (int a=1;a<=4;++a) {
        int n=width[a],nm=2*a+1,b=first[a],r=components[a];
        for (int c=0;c<n;++c) {
            double square=0;
            for (int m=0;m<nm;++m) {
                double z=tensor[r+m*n+c];
                square+=z*z;
            }
            double gain=p[l.gt+b+c]/std::sqrt(nu+square/nm+1e-8);
            for (int m=0;m<nm;++m) normalized[r+m*n+c]=tensor[r+m*n+c]*gain;
        }
        // Eq. (6). Keep U and V contractions in the host's polar gauge.
        for (int m=0;m<nm;++m) {
            double uv[256];
            affine(normalized+r+m*n,n,p+l.uv[a],nullptr,2*n,uv);
            for (int c=0;c<n;++c) dots[b+c]+=uv[c]*uv[n+c];
        }
    }
}

// Storage-independent evaluation in the order of Eqs. (1)-(13). Each host
// atom carries its own analytical isolated reference: for a zero-neighbor
// graph z=0, so x=silu(bx), J=P=0 and f=bf regardless of h0 or normalization.
// This avoids the production dummy-atom mechanism and its indexing.
template<class Frame> Result evaluate(const Frame& f,const Layout& d,const double* p,
                                      bool trace=false,bool coupled=true) {
    auto edges=images(f);
    Result result;
    Row radial(edges.size()*(D+C));
    for (size_t j=0;j<edges.size();++j) {
        const auto& e=edges[j];
        result.core+=.5*repulsion(f.Z[e.i],f.Z[e.j],e.r);
        double chi=envelope(e.r),phi[32];
        for (int k=0;k<32;++k) {
            double z=(31*e.r/6-k)/2.5;
            phi[k]=chi*std::exp(-.5*z*z);
        }
        double* line=radial.data()+j*(D+C);
        affine(phi,32,p+d.radial,nullptr,D+C,line);
        for (int c=0;c<D;++c) line[c]=chi*silu(line[c]+p[d.bradial+c]);
    }
    const int n=f.n;
    Row h(n*D),tensor(n*M),reference(n*D),qkv(n*640),attention(n*D),injection(n*C);
    for (int i=0;i<n;++i) {
        double feature[31];
        if (!loup_f::facto::reconstructed_element(f.Z[i],feature))
            throw std::runtime_error("unknown FACTO-S reconstruction element");
        affine(feature,31,p+d.elem,p+d.belem,D,h.data()+i*D);
        activate(h.data()+i*D,D);
    }
    reference=h;
    if (trace) result.initial=h;
    constexpr double eps=1e-8;
    const double alpha=1/std::sqrt(40.);
    for (int t=0;t<K;++t) {
        const auto& l=d.layer[t];
        auto& step=result.step[t];
        if (trace) {
            step.norm_h.resize(n*D);step.x.resize(n*D);
            if (t) {step.norm_t.resize(n*M);step.feedback.resize(n*C);}
        }
        for (int i=0;i<n;++i) {
            const double* state=h.data()+i*D;
            double norm[D],r=1/std::sqrt(eps+rms2(state,D));
            for (int c=0;c<D;++c) norm[c]=state[c]*p[l.gh+c]*r;
            if (trace) std::copy_n(norm,D,step.norm_h.data()+i*D);
            affine(norm,D,p+l.qkv,p+l.bqkv,640,qkv.data()+i*640);
        }
        // Deliberately use the unfactored Eq. (5) with per-edge gates.
        std::fill(attention.begin(),attention.end(),0.);
        for (size_t k=0;k<edges.size();++k) {
            const auto& e=edges[k];
            const double *q=qkv.data()+e.i*640,*key=qkv.data()+e.j*640+D;
            const double *rho=radial.data()+k*(D+C);
            for (int c=0;c<D;++c)
                attention[e.i*D+c]+=silu(q[c])*rho[c]*silu(key[c%128])*key[128+c%128];
        }
        double isolated[D],iso_out[2*D+C];
        std::copy_n(p+l.bx,D,isolated);
        activate(isolated,D);
        int cols=D+(t?D:0)+(t<K-1?C:0);
        affine(isolated,D,p+l.abp,p+l.babp,cols,iso_out);
        for (int i=0;i<n;++i) {
            double x[D],out[2*D+C],feedback_gain[D];
            double *state=h.data()+i*D,*iso=reference.data()+i*D;
            affine(attention.data()+i*D,D,p+l.x,p+l.bx,D,x);
            activate(x,D);
            if (trace) std::copy_n(x,D,step.x.data()+i*D);
            affine(x,D,p+l.abp,p+l.babp,cols,out);
            if (t) {
                double normalized[M],dots[C]{};
                feedback(tensor.data()+i*M,coupled?rms2(state,D):0,l,p,normalized,dots);
                if (trace) {
                    std::copy_n(normalized,M,step.norm_t.data()+i*M);
                    std::copy_n(dots,C,step.feedback.data()+i*C);
                }
                affine(dots,C,p+l.f,p+l.bf,D,feedback_gain);
            }
            double value=0;
            for (int c=0;c<D;++c) {
                double dh=t?out[D+c]+feedback_gain[c]*out[c]:out[c];
                double dr=t?iso_out[D+c]+p[l.bf+c]*iso_out[c]:iso_out[c];
                state[c]+=alpha*dh;
                iso[c]+=alpha*dr;
                value+=(state[c]-iso[c])*p[d.readout+t*D+c];
            }
            result.energy+=p[d.scale+f.sp[i]]*value;
            if (t<K-1) std::copy_n(out+cols-C,C,injection.data()+i*C);
        }
        if (t<K-1) {
            for (size_t k=0;k<edges.size();++k) {
                const auto& e=edges[k];
                auto xi=radial.data()+k*(D+C)+D;
                for (int l=1;l<=4;++l) for (int m=0;m<=2*l;++m) {
                    auto line=tensor.data()+e.i*M+components[l]+m*width[l];
                    double y=alpha*e.y[l*l-1+m];
                    for (int c=0;c<width[l];++c)
                        line[c]+=y*xi[first[l]+c]*injection[e.j*C+first[l]+c];
                }
            }
        }
        if (trace) {step.h=h;if (t<K-1) step.t=tensor;}
    }
    for (int i=0;i<n;++i) result.energy+=p[d.shift+f.sp[i]];
    return result;
}
} // namespace facto_oracle
