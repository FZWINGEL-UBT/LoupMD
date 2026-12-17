// SPDX-License-Identifier: GPL-2.0-only
// Share the frozen ExtXYZ parser, reciprocal bounds and skew-cell MIC.
#include "integrity.cpp"

namespace {
struct Contact {
    double ratio=INFINITY;
    int cn=0,z=0;
    bool compressed=false;
    void add(double r, double d, int partner) {
        if(r<ratio || (r==ratio && partner<z)) {
            ratio=r; z=partner; compressed=d<1 || r<=.8;
        }
    }
};

// Cordero et al. doi:10.1039/B801115J, ASE radii and attribution.py bins.
// A translated copy contributes to CN even if it is the same basis site.
// It cannot define the nearest distinct-site chemical environment.
void classify(const Frame& f,const double* radii,int* keys) {
    int n=int(f.atoms.size());
    std::vector<Contact> sites(n);
    for(int i=0;i<n;i++) for(int j=0;j<=i;j++) {
        const auto& a=f.atoms[i]; const auto& b=f.atoms[j];
        double sum=radii[a.z]+radii[b.z];
        V x=a.frac-b.frac;
        int count=0;
        double best=INFINITY;
        images(f,x,1.2*sum,[&](V l,V v){
            if(i==j && l==V{}) return;
            double d=norm(v);
            count+=d/sum<=1.2;
            best=std::min(best,d);
        });
        sites[i].cn+=count;
        if(i==j) continue;
        sites[j].cn+=count;
        // If neither site can improve outside the shell the exact distance
        // is not needed. Otherwise find the MIC, even for an isolated atom.
        if(!count) {
            if(sites[i].ratio<=1.2 && sites[j].ratio<=1.2) continue;
            best=norm(closest(f,x));
        }
        sites[i].add(best/sum,best,b.z);
        sites[j].add(best/sum,best,a.z);
    }
    for(int i=0;i<n;i++) {
        const auto& a=f.atoms[i]; const auto& s=sites[i];
        double r=norm(a.force);
        int band=(r>=.1)+(r>=.5)+(r>=5);
        int cn=(s.cn>=3)+(s.cn>=6)+(s.cn>=9)+(s.cn>=13);
        keys[i]=((((4*f.head+band)*90+a.z)*5+cn)*90+s.z)*2+s.compressed;
    }
}
}

extern "C" int census(int n,int head,const char* const* raw,const char* const* formulas,
                       const char* const* symbols,const double* radii,const int* offsets,
                       const double* weights,int* keys) {
    int bad=n;
    #pragma omp parallel for reduction(min:bad) schedule(dynamic,64)
    for(int i=0;i<n;i++) {
        Frame f;
        double stats[columns];
        if(!parse(f,raw[i],head,formulas[i],symbols,radii,stats) ||
           stats[0]!=offsets[i+1]-offsets[i] || stats[16]!=weights[i]) bad=std::min(i,bad);
        else classify(f,radii,keys+offsets[i]);
    }
    return bad;
}

// One vote per (class,parent), including across blocks. Dense class IDs
// let us avoid materializing or sorting a 26-million-entry joint key.
extern "C" void support_counts(int n,const int* offsets,const int* keys,const int* parent,
                               const int* order,int classes,int* counts) {
    std::vector<int> last(classes,-1);
    for(int p=0;p<n;p++) {
        int i=order[p];
        for(int j=offsets[i];j<offsets[i+1];j++) {
            int k=keys[j];
            if(last[k]!=parent[i]) { last[k]=parent[i]; ++counts[k]; }
        }
    }
}

extern "C" void site_mass(int n,const int* offsets,const int* keys,const double* w,double* mass) {
    for(int i=0;i<n;i++) for(int j=offsets[i];j<offsets[i+1];j++) mass[keys[j]]+=w[i];
}
