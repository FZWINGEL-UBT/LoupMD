#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <vector>

namespace f3r::detail {
// Sector s = l + 5*p transforms with inversion (-1)^(l+p); component
// q = 25*p+l(l+1)+m. Positive m: cosine, negative m: sine, z polar.
constexpr int components = 50;
inline int sector(int q) { return 5*(q/25)+int(std::sqrt(q%25)); }
inline int center(int s) { return 25*(s/5)+(s%5)*(1+s%5); }
inline int sign(int n) { return n%2 ? -1 : 1; }
inline double fact(int n) {
    double f=1;
    for (int j=2;j<=n;++j) f*=j;
    return f;
}
// Racah's factorial formula (Varshalovich et al., Quantum Theory of Angular
// Momentum, 1988, ch. 8). Do not use Gaunt coefficients: odd sums matter.
inline double clebsch(int a,int x,int b,int y,int c,int z) {
    if (x+y!=z) return 0;
    double pref=(2*c+1)*fact(c+a-b)*fact(c-a+b)*fact(a+b-c)/fact(a+b+c+1);
    pref*=fact(c+z)*fact(c-z)*fact(a+x)*fact(a-x)*fact(b+y)*fact(b-y);
    double sum=0;
    for (int k=std::max({0,b-c-x,a+y-c});k<=std::min({a+b-c,a-x,b+y});++k)
        sum+=sign(k)/(fact(k)*fact(a+b-c-k)*fact(a-x-k)*fact(b+y-k)*fact(c-b+x+k)*fact(c-a-y+k));
    return std::sqrt(pref)*sum;
}
using Complex=std::complex<double>;
inline Complex basis(int r,int m) {
    if (!r) return 1;
    double v=(m>0 ? sign(m) : 1)*std::sqrt(.5);
    return r>0 ? Complex(v,0) : Complex(0,m>0 ? -v : v);
}
inline double real_cg(int a,int x,int b,int y,int c,int z) {
    Complex sum{};
    for (int u=-std::abs(x);u<=std::abs(x);u+=std::max(1,2*std::abs(x)))
        for (int v=-std::abs(y);v<=std::abs(y);v+=std::max(1,2*std::abs(y))) {
            if (std::abs(u+v)!=std::abs(z)) continue;
            sum+=basis(z,u+v)*std::conj(basis(x,u)*basis(y,v))*clebsch(a,u,b,v,c,u+v);
        }
    return (a+b-c)%2 ? sum.imag() : sum.real();
}
struct Term { int a,b,path; double value; };
struct Couplings {
    int paths=0;
    std::array<int,components+1> row{};
    std::vector<Term> terms;
    explicit Couplings(bool bond) {
        std::array<std::vector<Term>,components> slice;
        for (int o=0;o<10;++o) for (int i=0;i<10;++i) {
            int a=i%5,c=o%5;
            // All parity-allowed intertwining paths. A complete bond kernel
            // needs Y_0..Y_8 although neither endpoint ever exceeds l=4.
            for (int b=std::abs(a-c);b<=std::min(a+c,bond ? 8 : 4);++b) {
                int p=(i/5+o/5+a+b+c)%2;
                if (bond && p) continue;
                for (int z=-c;z<=c;++z) for (int x=-a;x<=a;++x) for (int y=-b;y<=b;++y) {
                    double v=real_cg(a,x,b,y,c,z);
                    if (std::abs(v)>1e-13)
                        slice[center(o)+z].push_back({center(i)+x,25*p+b*(b+1)+y,paths,v});
                }
                ++paths;
            }
        }
        for (int q=0;q<components;++q) {
            terms.insert(terms.end(),slice[q].begin(),slice[q].end());
            row[q+1]=int(terms.size());
        }
    }
};
inline const Couplings& product() { static const Couplings t(false); return t; }
inline const Couplings& transport() { static const Couplings t(true); return t; }
} // namespace f3r::detail
