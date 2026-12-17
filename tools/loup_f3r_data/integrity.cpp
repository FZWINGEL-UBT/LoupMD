// SPDX-License-Identifier: GPL-2.0-only
// CPU companion to integrity.py. Row-vector cells, ASE stress, eV and Angstrom.
// Only the two frozen ExtXYZ layouts are accepted. No model or neighbor lists.
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <numeric>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace {
using V = std::array<double,3>;
using M = std::array<V,3>;
V operator+(V a,V b) { return {a[0]+b[0],a[1]+b[1],a[2]+b[2]}; }
V operator-(V a,V b) { return {a[0]-b[0],a[1]-b[1],a[2]-b[2]}; }
V operator*(double s,V v) { return {s*v[0],s*v[1],s*v[2]}; }
double dot(V a,V b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
double norm(V v) { return std::sqrt(dot(v,v)); }
V cross(V a,V b) { return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]}; }
V operator*(V a,const M& m) { return a[0]*m[0]+a[1]*m[1]+a[2]*m[2]; }
M operator*(const M& a,const M& b) { return {a[0]*b,a[1]*b,a[2]*b}; }
M transpose(const M& a) { return {{{a[0][0],a[1][0],a[2][0]}, {a[0][1],a[1][1],a[2][1]}, {a[0][2],a[1][2],a[2][2]}}}; }
double det(const M& a) { return dot(a[0],cross(a[1],a[2])); }
M inverse(const M& a) {
    double d=1/det(a);
    return transpose({d*cross(a[1],a[2]),d*cross(a[2],a[0]),d*cross(a[0],a[1])});
}
struct Atom { V pos, frac, force; int z; };
struct Frame {
    M cell, inv, stress;
    V reciprocal;
    double volume, energy;
    int head, anchor;
    std::string formula;
    std::vector<Atom> atoms;
    // Sorted (species code, MIC rounded to a microangstrom), same precision
    // as million_data/geometry.cpp. A signature is NOT a congruence proof.
    std::vector<int64_t> pairs;
    std::vector<int> support;
};
std::vector<Frame> frames;

// Cauchy-Schwarz bound as in million_data/geometry.cpp; never assume that
// wrapping fractional components gives the closest image in a skew cell.
template<class Visit> void images(const Frame& f,V x,double radius,Visit visit) {
    int lo[3],hi[3];
    for(int k=0;k<3;k++) {
        double span=f.reciprocal[k]*radius+1e-12;
        lo[k]=int(std::ceil(x[k]-span)); hi[k]=int(std::floor(x[k]+span));
    }
    for(int i=lo[0];i<=hi[0];i++) for(int j=lo[1];j<=hi[1];j++) for(int k=lo[2];k<=hi[2];k++) {
        V l{double(i),double(j),double(k)};
        visit(l,(x-l)*f.cell);
    }
}
V closest(const Frame& f,V x) {
    for(double& v:x) v-=std::nearbyint(v);
    V best=x*f.cell;
    images(f,x,norm(best),[&](V,V v){ if(dot(v,v)<dot(best,best)) best=v; });
    return best;
}

std::string_view field(std::string_view line,std::string_view key) {
    size_t i=line.find(key);
    if(i==line.npos) return {};
    line.remove_prefix(i+key.size());
    if(line.empty()) return {};
    bool quoted=line.front()=='"';
    line.remove_prefix(quoted);
    return line.substr(0,line.find(quoted?'"':' '));
}
bool number(std::string_view& text,double& x) {
    auto i=text.find_first_not_of(" \t");
    if(i==text.npos) return false;
    text.remove_prefix(i);
    auto p=std::from_chars(text.data(),text.data()+text.size(),x);
    if(p.ec!=std::errc() || !std::isfinite(x)) return false;
    text.remove_prefix(p.ptr-text.data());
    return text.empty() || text.front()==' ' || text.front()=='\t';
}
bool done(std::string_view text) { return text.find_first_not_of(" \t")==text.npos; }
bool vector3(std::string_view& text,V& x) {
    return number(text,x[0]) && number(text,x[1]) && number(text,x[2]);
}

constexpr int columns=18;
bool parse(Frame& f,std::string_view text,int head,const char* expected,const char* const* symbols,
           const double* radii,double* out) {
    auto line=[&](){
        auto p=text.find('\n');
        if(p==text.npos) return std::string_view{};
        auto result=text.substr(0,p); text.remove_prefix(p+1); return result;
    };
    f.head=head;
    auto count=line(), header=line();
    int n=0;
    if(std::from_chars(count.data(),count.data()+count.size(),n).ec!=std::errc() || n<2 || n>512) return false;
    if(field(header," pbc=")!="T T T" || field(header," Properties=")!="species:S:1:pos:R:3:forces:R:3") return false;
    auto cell=field(header,"Lattice="), stress=field(header," stress="), energy=field(header," energy="), w=field(header," weight=");
    double weight=1;
    if(!w.empty() && (!number(w,weight) || !done(w) || weight<=0)) return false;
    if(!number(energy,f.energy) || !done(energy)) return false;
    for(auto& row:f.cell) if(!vector3(cell,row)) return false;
    f.volume=std::abs(det(f.cell));
    if(!done(cell) || !std::isfinite(f.volume) || f.volume<1e-9) return false;
    f.inv=inverse(f.cell);
    auto reciprocal=transpose(f.inv);
    for(int k=0;k<3;k++) f.reciprocal[k]=norm(reciprocal[k]);
    double rec=*std::max_element(f.reciprocal.begin(),f.reciprocal.end());
    if(!(rec<20)) return false;
    if(head==0) {
        V d,s;
        if(!vector3(stress,d) || !vector3(stress,s)) return false;
        f.stress={{{d[0],s[2],s[1]},{s[2],d[1],s[0]},{s[1],s[0],d[2]}}};
    } else for(auto& row:f.stress) if(!vector3(stress,row)) return false;
    if(!done(stress) || f.stress!=transpose(f.stress)) return false;
    double pressure=0,maxs=0;
    for(int k=0;k<3;k++) {
        pressure-=f.stress[k][k]/3;
        for(double x:f.stress[k]) maxs=std::max(maxs,std::abs(x));
    }
    V net{};
    double peak=0,sum=0;
    int counts[90]={},low=0,high=0;
    f.atoms.resize(n);
    for(auto& a:f.atoms) {
        auto row=line(); auto species=row.substr(0,row.find_first_of(" \t"));
        int z=1;
        while(z<=89 && species!=symbols[z]) ++z;
        if(z>89) return false;
        row.remove_prefix(species.size());
        if(!vector3(row,a.pos) || !vector3(row,a.force) || !done(row)) return false;
        a.z=z; ++counts[z]; a.frac=a.pos*f.inv;
        net=net+a.force;
        double r=norm(a.force);
        peak=std::max(peak,r); sum+=r*r; low+=r<.5; high+=r>=5;
    }
    if(!text.empty()) return false;
    int gcd=0;
    std::vector<int> species;
    for(int z=1;z<=89;z++) if(counts[z]) {
        species.push_back(z); gcd=std::gcd(gcd,counts[z]); f.support.push_back(z);
    }
    std::sort(species.begin(),species.end(),[&](int a,int b){return std::strcmp(symbols[a],symbols[b])<0;});
    for(int z:species) { f.formula+=symbols[z]; f.formula+=std::to_string(counts[z]/gcd); }
    if(f.formula!=expected) return false;
    f.anchor=0;
    for(int i=1;i<n;i++) if(counts[f.atoms[i].z]<counts[f.atoms[f.anchor].z]) f.anchor=i;
    double lattice=std::min({norm(f.cell[0]),norm(f.cell[1]),norm(f.cell[2])});
    images(f,{},lattice,[&](V l,V v){ if(l!=V{}) lattice=std::min(lattice,norm(v)); });
    double shortest=INFINITY,ratio=INFINITY,heavy=INFINITY;
    f.pairs.reserve(n*(n-1)/2);
    // Cordero et al. doi:10.1039/B801115J via ASE, as in targeted_contacts.cpp.
    // Integer offset encodes element, co-presence, compressed, high respectively.
    unsigned char level[9000]={};
    for(int i=0;i<n;i++) for(int j=0;j<i;j++) {
        auto& a=f.atoms[i]; auto& b=f.atoms[j];
        double d=norm(closest(f,a.frac-b.frac));
        double r=d/(radii[a.z]+radii[b.z]);
        shortest=std::min(shortest,d); ratio=std::min(ratio,r);
        if(a.z>1 && b.z>1) heavy=std::min(heavy,d);
        int p=100*std::min(a.z,b.z)+std::max(a.z,b.z);
        f.pairs.push_back((int64_t(p)<<40)|std::llrint(d*1e6));
        int tier=1;
        if(d<1 || d<=.8*(radii[a.z]+radii[b.z])) tier=2+(norm(a.force)>=5 || norm(b.force)>=5);
        while(level[p]<tier) f.support.push_back(10000*(++level[p])+p);
    }
    std::sort(f.pairs.begin(),f.pairs.end());
    double deviator=0;
    for(int k=0;k<3;k++) {
        V row=f.stress[k]; row[k]+=pressure;
        deviator+=dot(row,row);
    }
    double values[columns]={double(n),f.volume/n,rec,shortest,ratio,lattice,double(heavy<1),f.energy/n,
        maxs,pressure,peak,std::sqrt(sum/(3*n)),norm(net),norm(net)/n,double(low),double(high),weight,std::sqrt(deviator)};
    std::copy_n(values,columns,out);
    return true;
}

struct Match {
    double rms=INFINITY,peak=0,strain=0,dF=0,dS=0,force_work=0,stress_work=0;
    int mappings=0, exact=0;
    double min_exact_disagreement=INFINITY;
};
// A cell basis maps onto a unimodular combination of B lattice vectors. Polar
// decomposition allows rotation/reflection and separates the actual strain.
void align(const Frame& a,const Frame& b,const M& basis,Match& best) {
    M D=a.inv*basis, R=D;
    for(int iter=0;iter<4;iter++) {
        M t=transpose(inverse(R));
        for(int k=0;k<3;k++) R[k]=.5*(R[k]+t[k]);
    }
    double strain=0;
    for(int k=0;k<3;k++) strain+=dot(D[k]-R[k],D[k]-R[k]);
    if(strain>1e-4) return;
    strain=std::sqrt(strain);
    int n=int(a.atoms.size());
    std::vector<int> match(n);
    std::vector<V> delta(n);
    std::vector<unsigned char> used(n);
    auto& anchor=a.atoms[a.anchor];
    M t=transpose(R), S=R*b.stress*t, stretch=D*t, back=inverse(stretch);
    double ds=0,sw=0;
    for(int k=0;k<3;k++) {
        V unit{}; unit[k]=1;
        ds+=dot(S[k]-a.stress[k],S[k]-a.stress[k]);
        sw+=.5*(a.volume*dot(a.stress[k],stretch[k]-unit)+b.volume*dot(S[k],unit-back[k]));
    }
    for(auto& origin:b.atoms) if(origin.z==anchor.z) {
        V offset=origin.frac-(anchor.frac*basis)*b.inv;
        std::fill(used.begin(),used.end(),0);
        V avg{};
        bool ok=true;
        for(int i=0;i<n;i++) {
            auto& x=a.atoms[i]; V prediction=offset+(x.frac*basis)*b.inv;
            int j=0;
            for(;j<n;j++) if(!used[j] && x.z==b.atoms[j].z) {
                V f=b.atoms[j].frac-prediction;
                bool possible=true;
                for(int k=0;k<3;k++) {
                    f[k]-=std::nearbyint(f[k]);
                    if(std::abs(f[k])>.200001*b.reciprocal[k]) {possible=false;break;}
                }
                if(!possible) continue;
                V d=closest(b,f);
                if(norm(d)>.200001) continue;
                delta[i]=d*t; avg=avg+delta[i]; used[j]=1; match[i]=j; break;
            }
            // No assignment ambiguity at a 0.2 A radius for the frozen
            // >=0.70 A distinct-site separations. Translation is then centered.
            if(j==n) {ok=false;break;}
        }
        if(!ok) continue;
        avg=(1./n)*avg;
        double sum=0,peak=0,df=0,fw=0;
        for(int i=0;i<n;i++) {
            V d=delta[i]-avg, fa=a.atoms[i].force, fb=b.atoms[match[i]].force*t;
            peak=std::max(peak,norm(d)); sum+=dot(d,d);
            df+=dot(fa-fb,fa-fb);
            // Linear interpolation of cell and fractional sites. Different
            // endpoint cells mean different Cartesian nonaffine velocities.
            fw-=.5*(dot(fa,d*back)+dot(fb,d));
        }
        double rms=std::sqrt(sum/n);
        if(rms>.05 || peak>.1) continue;
        ++best.mappings;
        df=std::sqrt(df/(3*n));
        double stress=std::sqrt(ds/9);
        bool exact=peak<=2e-7 && strain<=1e-8;
        if(exact) {
            ++best.exact;
            best.min_exact_disagreement=std::min(best.min_exact_disagreement,std::max(df/.01,stress/.001));
        }
        if((exact && best.exact==1) || ((exact || !best.exact) && rms+strain<best.rms+best.strain)) {
            best.rms=rms; best.peak=peak; best.strain=strain; best.dF=df; best.dS=stress;
            best.force_work=fw/n; best.stress_work=sw/n;
        }
    }
}
Match fit(const Frame& a,const Frame& b) {
    struct Choice { V index,row; };
    std::vector<Choice> choices[3];
    for(int k=0;k<3;k++) {
        double r=norm(a.cell[k]);
        images(b,{},1.010001*r,[&](V l,V v){
            if(std::abs(norm(v)-r)<=.010001*r) choices[k].push_back({l,v});
        });
        if(choices[k].empty()) return {};
    }
    Match best;
    for(auto& x:choices[0]) for(auto& y:choices[1]) for(auto& z:choices[2]) {
        if(std::abs(det({x.index,y.index,z.index}))!=1) continue;
        M basis{x.row,y.row,z.row};
        bool ok=true;
        for(int j=1;j<3;j++) for(int i=0;i<j;i++)
            if(std::abs(dot(basis[i],basis[j])-dot(a.cell[i],a.cell[j]))>.020101*norm(a.cell[i])*norm(a.cell[j])) ok=false;
        if(ok) align(a,b,basis,best);
    }
    return best;
}
struct Link {
    int i,j; bool signature,ordered;
    double largest,dE;
    Match match;
};
struct Group {
    size_t start,end;
    long long candidates=0;
    std::vector<Link> links;
};
} // namespace

// Batch pointers belong to Python and are consumed synchronously. Each worker
// owns one distinct frame at a time; reductions and publications are ordered.
extern "C" int initialize(int expected,int count) {
    if(expected!=columns) return 1;
    frames.clear();
    frames.reserve(count);
    return 0;
}
extern "C" int scan(int n,int head,const char* const* raw,const char* const* formulas,
                    const char* const* symbols,const double* radii,double* stats) {
    size_t base=frames.size(); frames.resize(base+n);
    int bad=n;
    #pragma omp parallel for reduction(min:bad) schedule(dynamic,64)
    for(int i=0;i<n;i++) if(!parse(frames[base+i],raw[i],head,formulas[i],symbols,radii,stats+i*columns)) bad=std::min(bad,i);
    return bad;
}

extern "C" int chemistry(const char* path,int count,const int* parents) {
    FILE* out=std::fopen(path,"wx"); if(!out) return 1;
    std::fprintf(out,"head,kind,key,parents,frames\n");
    struct Count {
        int last=-1,parents=0,frames=0;
        void add(int p) { parents+=p!=last; last=p; ++frames; }
    };
    std::vector<int> order(count); std::iota(order.begin(),order.end(),0);
    std::sort(order.begin(),order.end(),[&](int i,int j){return parents[i]<parents[j];});
    const char* kinds[]={"element","pair","compressed","high"};
    for(int h=0;h<2;h++) {
        const char* head=h?"omat24":"matpes";
        std::vector<Count> support(40000);
        std::map<std::string,Count> formula;
        for(int i:order) if(frames[i].head==h) {
            auto& f=frames[i];
            formula[f.formula].add(parents[i]);
            for(int key:f.support) support[key].add(parents[i]);
        }
        for(auto& [key,v]:formula) std::fprintf(out,"%s,formula,%s,%d,%d\n",head,key.c_str(),v.parents,v.frames);
        for(int code=0;code<40000;code++) {
            auto& v=support[code];
            if(v.frames) std::fprintf(out,"%s,%s,%d,%d,%d\n",head,kinds[code/10000],code%10000,v.parents,v.frames);
        }
    }
    int error=std::ferror(out); return std::fclose(out)!=0 || error;
}

extern "C" long long compare(const char* path) {
    std::vector<int> order(frames.size()); std::iota(order.begin(),order.end(),0);
    auto key=[](int i){return std::tuple<const std::string&,size_t>(frames[i].formula,frames[i].atoms.size());};
    std::sort(order.begin(),order.end(),[&](int i,int j){
        if(key(i)!=key(j)) return key(i)<key(j);
        return std::tie(frames[i].volume,i)<std::tie(frames[j].volume,j);
    });
    std::vector<Group> groups;
    for(size_t i=0,j;i<order.size();i=j) {
        for(j=i+1;j<order.size() && key(order[i])==key(order[j]);j++) {}
        if(j>i+1) groups.push_back({i,j,0,{}});
    }
    #pragma omp parallel for schedule(dynamic,32)
    for(size_t g=0;g<groups.size();g++) {
        auto& group=groups[g];
        for(size_t i=group.start;i<group.end;i++) for(size_t j=i+1;j<group.end;j++) {
            const Frame& a=frames[order[i]]; const Frame& b=frames[order[j]];
            if(b.volume>1.031*a.volume) break;
            if(std::abs(a.pairs.back()-b.pairs.back())>200002+.01*(a.pairs.back()% (1LL<<40))) continue;
            double largest=0;
            bool possible=true;
            for(size_t k=0;k<a.pairs.size();k++) {
                auto delta=std::abs(a.pairs[k]-b.pairs[k]);
                if(delta>200002+.01*(a.pairs[k]%(1LL<<40))) {possible=false;break;}
                largest=std::max(largest,delta*1e-6);
            }
            if(!possible) continue;
            group.candidates++;
            bool signature=largest==0 && std::llrint(a.volume*1e6)==std::llrint(b.volume*1e6);
            auto match=fit(a,b);
            if(!signature && !match.mappings) continue;
            bool ordered=a.cell==b.cell;
            for(size_t k=0;ordered && k<a.atoms.size();k++)
                ordered=a.atoms[k].z==b.atoms[k].z && a.atoms[k].pos==b.atoms[k].pos;
            group.links.push_back({order[i],order[j],signature,ordered,largest,(b.energy-a.energy)/a.atoms.size(),match});
        }
    }
    FILE* out=std::fopen(path,"wx"); if(!out) return -1;
    std::fprintf(out,"i,j,signature,ordered,max_distance_delta_A,dE,mappings,exact_mappings,rms_A,peak_A,strain,dF,dS,force_work,stress_work,conflict\n");
    long long candidates=0;
    for(auto& group:groups) {
        candidates+=group.candidates;
        for(auto& p:group.links) {
            auto& m=p.match;
            std::fprintf(out,"%d,%d,%d,%d,%.12g,%.12g,%d,%d,",p.i,p.j,p.signature,p.ordered,p.largest,p.dE,m.mappings,m.exact);
            if(!m.mappings) std::fprintf(out,",,,,,,,\n");
            else {
                bool conflict=m.exact && frames[p.i].head==frames[p.j].head &&
                    (std::abs(p.dE)>.001 || m.min_exact_disagreement>1);
                std::fprintf(out,"%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%d\n",
                    m.rms,m.peak,m.strain,m.dF,m.dS,m.force_work,m.stress_work,conflict);
            }
        }
    }
    int error=std::ferror(out); return std::fclose(out)!=0 || error ? -1 : candidates;
}
