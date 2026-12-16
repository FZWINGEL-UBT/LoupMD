// Fractional coordinates use row vectors. Enumerate *all* images that could be
// closer than the fractional nearest-integer one: by Cauchy-Schwarz, a vector of
// length D projects to at most D times the corresponding reciprocal vector norm.
#include <algorithm>
#include <cmath>
#include <cstdint>

extern "C" double distances(int n, const unsigned char *z, const double *x,
        const double *cell, const double *recip, int64_t *pairs, int64_t *xyz,
        int64_t *frac, double *heavy) {
    double shortest = INFINITY, nonH = INFINITY;
    int count=0;
    auto quant=[](const double *r,bool periodic) {
        int64_t packed=0;
        for (int d=0;d<3;d++) {
            int64_t q=std::llrint(1e4*r[d]);
            if (periodic) q=(q%10000+10000)%10000;
            packed = (packed<<21) | (q & 0x1fffff);
        }
        return packed;
    };
    auto cart=[cell](double a,double b,double c,double *v) {
        for(int k=0;k<3;k++) v[k]=a*cell[k]+b*cell[3+k]+c*cell[6+k];
    };
    auto d2=[cart](double a,double b,double c) {
        double v[3];cart(a,b,c,v);
        return v[0]*v[0]+v[1]*v[1]+v[2]*v[2];
    };
    for (int i=0;i<n;++i) {
        double v[3];cart(x[3*i],x[3*i+1],x[3*i+2],v);
        xyz[2*i]=frac[2*i]=z[i];xyz[2*i+1]=quant(v,false);frac[2*i+1]=quant(x+3*i,true);
        for(int j=0;j<i;++j) {
            double a[3];
            for(int k=0;k<3;k++) {
                a[k]=x[3*i+k]-x[3*j+k];a[k]-=std::nearbyint(a[k]);
            }
            double best=d2(a[0],a[1],a[2]);
            const double D=std::sqrt(best);
            int lo[3],hi[3];
            for(int k=0;k<3;k++) {
                lo[k]=std::ceil(a[k]-D*recip[k]);hi[k]=std::floor(a[k]+D*recip[k]);
            }
            for(int u=lo[0];u<=hi[0];++u)for(int w=lo[1];w<=hi[1];++w)for(int t=lo[2];t<=hi[2];++t)
                best=std::min(best,d2(a[0]-u,a[1]-w,a[2]-t));
            const double d=std::sqrt(best);
            shortest=std::min(shortest,d);
            if(z[i]!=1 && z[j]!=1) nonH=std::min(nonH,d);
            const int64_t pair=100*std::min(z[i],z[j])+std::max(z[i],z[j]);
            pairs[count++]=(pair<<40) | std::llrint(d*1e6);
        }
    }
    *heavy=nonH;
    std::sort(pairs,pairs+count);
    return shortest;
}
