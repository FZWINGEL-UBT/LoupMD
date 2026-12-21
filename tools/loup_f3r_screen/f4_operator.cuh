// SPDX-License-Identifier: GPL-2.0-only
#pragma once
// Independent, host-only V49 operators. No production AD, harmonic tables,
// topology, factorized contrast, regression factors or contraction kernels.
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace f4_oracle {
// Two independent directional derivatives of the scalar reference. In the
// loss check one moves the atoms and the other strains the entire lattice.
struct Scalar {
    double v,f,w;
    Scalar(double a=0,double b=0,double c=0):v(a),f(b),w(c) {}
    Scalar& operator+=(Scalar a) {v+=a.v;f+=a.f;w+=a.w;return *this;}
    Scalar& operator-=(Scalar a) {v-=a.v;f-=a.f;w-=a.w;return *this;}
};
inline Scalar operator+(Scalar a,Scalar b) {return a+=b;}
inline Scalar operator-(Scalar a,Scalar b) {return a-=b;}
inline Scalar operator-(Scalar a) {return {-a.v,-a.f,-a.w};}
inline Scalar operator*(Scalar a,Scalar b) {return {a.v*b.v,a.v*b.f+a.f*b.v,a.v*b.w+a.w*b.v};}
inline Scalar operator/(Scalar a,Scalar b) {
    double x=a.v/b.v;
    return {x,(a.f-x*b.f)/b.v,(a.w-x*b.w)/b.v};
}
inline Scalar root(Scalar x) {double y=std::sqrt(x.v);return {y,x.f/(2*y),x.w/(2*y)};}
inline Scalar exponential(Scalar x) {double y=std::exp(x.v);return {y,x.f*y,x.w*y};}
inline Scalar bounded(Scalar x) {double y=std::tanh(x.v),d=1-y*y;return {y,x.f*d,x.w*d};}
inline Scalar sigmoid(Scalar x) {return 1/(1+exponential(-x));}
inline Scalar sq(Scalar x) {return x*x;}
template<size_t N> using Row=std::array<Scalar,N>;
using Vec=Row<3>;
using Mat=Row<9>;
template<size_t N> Scalar dot(const Row<N>& a,const Row<N>& b) {
    return std::inner_product(a.begin(),a.end(),b.begin(),Scalar{});
}
template<size_t N> void add(Row<N>& a,Scalar c,const Row<N>& b) {
    for (size_t i=0;i<N;++i) a[i]+=c*b[i];
}
inline Vec mv(const Mat& m,const Vec& v) {
    Vec r{};
    for (int i=0;i<3;++i) for (int j=0;j<3;++j) r[i]+=m[3*i+j]*v[j];
    return r;
}
inline Mat mm(const Mat& a,const Mat& b) {
    Mat r{};
    for (int i=0;i<3;++i) for (int j=0;j<3;++j) for (int k=0;k<3;++k)
        r[3*i+j]+=a[3*i+k]*b[3*k+j];
    return r;
}
inline Mat projector(const Vec& n) {
    Mat p{};
    for (int i=0;i<3;++i) for (int j=0;j<3;++j) p[3*i+j]=double(i==j)-n[i]*n[j];
    return p;
}
// Unit-norm quadrupoles are full physical 3x3 matrices; their inner product
// counts the two copies of each off-diagonal entry, without a CG table.
inline Mat quad(const Vec& n) {
    Mat q{};
    for (int i=0;i<3;++i) for (int j=0;j<3;++j)
        q[3*i+j]=std::sqrt(1.5)*(n[i]*n[j]-double(i==j)/3);
    return q;
}
struct Field {
    Scalar s;
    Vec v{};
    Mat q{};
    void include(Scalar a,const Vec& n,const Mat& nn) {s+=a;add(v,a,n);add(q,a,nn);}
};
// Schmidt-normalized associated Legendre recurrence times (x+iy)^m.
// This form has no axis singularities, even for the derivatives at a pole.
template<int L> Row<2*L+1> harmonics(const Vec& n) {
    Row<2*L+1> y{};
    Scalar re=1,im=0;
    double diagonal=1,norm=1;
    for (int m=0;m<=L;++m) {
        Scalar prev=0,p=diagonal;
        for (int l=m+1;l<=L;++l) {
            Scalar next=((2*l-1)*n[2]*p-(l+m-1)*prev)/(l-m);
            prev=p;p=next;
        }
        double scale=std::sqrt((m?2.:1.)*norm);
        y[L+m]=scale*p*re;
        if (m) y[L-m]=scale*p*im;
        if (m<L) {
            norm/=(L-m)*(L+m+1);diagonal*=2*m+1;
            Scalar tmp=re*n[0]-im*n[1];im=re*n[1]+im*n[0];re=tmp;
        }
    }
    return y;
}
inline Scalar p2(Scalar t) {return (3*t*t-1)/2;}
inline Scalar angular(int h,Scalar t,Scalar query) {
    return h?(1+query*t+(1-query)*t*t*t)/2:(1+query*p2(t))/2;
}
struct Bond {
    int j,reverse;
    Scalar r,chi,short_gate;
    Vec n{};
    Row<8> raw{},y{},a{},b{},packet{},contrast{};
    Row<2> weight{},query{},rho{},variance{};
};
using Star=std::vector<Bond>;
struct Site {
    Star edges;
    std::array<Field,8> raw{},msg{};
    Row<7> third{};
    Row<9> fourth{};
    Row<136> K{};
    Row<8> invD{};
    Vec g1{};
    Mat g2{};
    Row<10> chemical{};
    Row<128> x{},h{},y{},z{};
    Row<24> context{};
    Vec v{},received_v{};
    Mat q{},received_q{};
    Row<2> self{};
    Scalar energy;
};
struct Result {
    std::vector<Site> site;
    Scalar energy,core;
};

// Enumerate ordered (query, key) pairs. Exclude exactly one directed image,
// never every neighbor with the same destination or species. The numerator
// is not assembled by subtracting two nearly equal chemical moments.
inline void triplets(Star& star,bool dispersion) {
    for (Bond& e:star) if (e.r.v<4.2) for (int h=0;h<2;++h) {
        Scalar d=0,v=0;
        Row<4> sum{};
        for (const Bond& f:star) if (&e!=&f) {
            Scalar k=f.weight[h]*angular(h,dot(e.n,f.n),e.query[h]);
            d+=k;
            for (int l=0;l<4;++l) {
                int m=4*h+l;
                Scalar diff=e.y[m]-f.y[m];
                sum[l]+=k*diff;
                if (dispersion) v+=k*sq(diff);
            }
        }
        e.rho[h]=d/(1+d);e.variance[h]=v/(1+d);
        Scalar norm=0;
        for (int l=0;l<4;++l) {
            Scalar c=sum[l]/(1+d);
            e.contrast[4*h+l]=c;norm+=c*c;
        }
        if (!(d.v>=-1e-13 && e.rho[h].v<1 && (!dispersion || norm.v<=e.rho[h].v*e.variance[h].v+1e-12)))
            throw std::runtime_error("invalid explicit conditional moment");
    }
}

// Ridge is evaluated in neighbor space, not in the production nine-dimensional
// basis. R=(I+XX^T)^-1. Thus h_e=1-R_ee, signed residual=Rv, L*=v^T Rv.
// Factor a possibly different-size kernel after actually removing a key.
inline Scalar value(const Bond& e,int k) {return k<8?e.chi*e.y[k]:e.raw[k-8];}
template<int C> struct Regression {
    std::vector<Row<C>> residual;
    std::vector<Scalar> diagonal;
    Row<C> loss{};
    Regression(const Star& edges,bool balanced,int remove=-1) {
        int n=int(edges.size())-(remove>=0);
        auto edge=[&](int i)->const Bond& {return edges[i+(remove>=0 && i>=remove)];};
        std::vector<Scalar> data(size_t(n)*n);
        auto L=[&](int i,int j)->Scalar& {return data[size_t(i)*n+j];};
        residual.resize(n);diagonal.resize(n);
        for (int i=0;i<n;++i) {
            const auto& e=edge(i);
            for (int j=0;j<=i;++j) {
                const auto& f=edge(j);
                Scalar t=dot(e.n,f.n);
                Scalar k=balanced?(1+3*t+5*p2(t))/9:sq((2+t)/3);
                Scalar u=double(i==j)+e.chi*f.chi*k;
                for (int a=0;a<j;++a) u-=L(i,a)*L(a,a)*L(j,a);
                L(i,j)=i==j?u:u/L(j,j);
            }
            if (!(L(i,i).v>0)) throw std::runtime_error("nonpositive neighbor-space pivot");
            for (int c=0;c<C;++c) residual[i][c]=value(e,c);
            for (int j=0;j<i;++j) add(residual[i],-L(i,j),residual[j]);
            for (int c=0;c<C;++c) loss[c]+=sq(residual[i][c])/L(i,i);
        }
        if (remove>=0) return;
        // Upper strict triangle stores transpose of inverse unit lower L.
        for (int i=n-1;i>=0;--i) {
            Scalar a=1/L(i,i);
            diagonal[i]=a;
            for (auto& x:residual[i]) x=x*a;
            for (int j=i+1;j<n;++j) {
                add(residual[i],-L(j,i),residual[j]);
                Scalar inv=-L(j,i);
                for (int k=i+1;k<j;++k) inv-=L(k,j)*L(k,i);
                L(i,j)=inv;
                diagonal[i]+=sq(inv)/L(j,j);
            }
        }
    }
};
template<int C> void ridge(Site& site,bool balanced,bool deletion) {
    auto& star=site.edges;
    Regression<C> fit(star,balanced);
    for (int i=0;i<int(star.size());++i) {
        Bond& e=star[i];
        Scalar h=1-fit.diagonal[i];
        if (!(h.v>=-1e-13 && h.v<=.5+1e-13)) throw std::runtime_error("ridge leverage bound");
        e.rho[0]=e.rho[1]=h;
        Row<C> reduced{};
        if (deletion) reduced=Regression<C>(star,balanced,i).loss;
        for (int c=0;c<C;++c) {
            Scalar v=value(e,c),res=fit.residual[i][c];
            for (int k=0;k<=c;++k) site.K[c*(c+1)/2+k]+=v*(value(e,k)-fit.residual[i][k]);
            Scalar score=res/root(fit.diagonal[i]*(1+fit.loss[c]));
            if (c<8) e.contrast[c]=score;
            if (!(std::abs(score.v)<=1+1e-13)) throw std::runtime_error("ridge innovation bound");
            if (deletion) {
                Scalar error=fit.loss[c]-reduced[c]-sq(res)/fit.diagonal[i];
                if (!(std::abs(error.v)<1e-11 && std::abs(error.f)<1e-11 && std::abs(error.w)<1e-11))
                    throw std::runtime_error("explicit deletion residual or derivative");
            }
        }
    }
    // Reconstruct U=X^T Rv as scalar, Cartesian vector, Cartesian STF.
    // Test the nonnegative D against both the dual optimum and v^T v-Kcc.
    for (int c=0;c<C;++c) {
        Field u{};
        Scalar d=1,subtractive=1-site.K[c*(c+1)/2+c];
        for (int i=0;i<int(star.size());++i) {
            const auto& e=star[i];
            Scalar r=fit.residual[i][c];
            u.include(e.chi*r,e.n,quad(e.n));
            d+=sq(r);subtractive+=sq(value(e,c));
        }
        if (balanced) d+=(sq(u.s)+3*dot(u.v,u.v)+5*dot(u.q,u.q))/9;
        else d+=(13*sq(u.s)+12*dot(u.v,u.v)+2*dot(u.q,u.q))/27;
        for (Scalar error:{d-subtractive,d-1-fit.loss[c]})
            if (!(std::abs(error.v)<1e-11 && std::abs(error.f)<1e-11 && std::abs(error.w)<1e-11))
                throw std::runtime_error("nonnegative ridge D or derivative");
        if (c<8) site.invD[c]=1/root(d);
    }
}
} // namespace f4_oracle
