// SPDX-License-Identifier: GPL-2.0-only
// Replay the pinned native BalancedDraw on TRAIN only. Analyze one frame's
// exact native CSR allocations per worker, never retain a corpus of graphs.
#include "common/extxyz_dataset.hpp"
#include <array>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <malloc.h>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace {
using namespace loup_f_g1;
using std::string;
using std::vector;
constexpr int mat=315276, old=1474560, tail=229325, dynamic=65536;
constexpr int start=mat+old, gsize=start+tail;
constexpr int replay=65536, ordinary=438439, draws=1048576, batch=256;
constexpr int extra3=3000000-gsize, extra5=5000000-gsize;
constexpr uint64_t basis=14695981039346656037ULL, prime=1099511628211ULL;
enum Group { Mat, Old, Add3, Add5, Protected, Dynamics, Groups };
const char* labels[]={"matpes","ordinary","add3","add5","protected_static","protected_dynamics"};

void require(bool ok,const string& why) {
    if (!ok) throw std::runtime_error(why);
}
uint64_t fnv(const string& s) {
    uint64_t h=basis;
    for (unsigned char c:s) h=(h^c)*prime;
    return h;
}

// Both independent ordered manifests use unquoted fields with no commas.
struct Index {
    std::ifstream input;
    vector<string> columns,fields;
    int id,par,n,w;
    int column(const string& name) const {
        auto it=std::find(columns.begin(),columns.end(),name);
        require(it!=columns.end(),"missing "+name);
        return it-columns.begin();
    }
    void next() {
        string line;
        require(bool(std::getline(input,line)) && line.find('"')==string::npos,"invalid index.csv");
        if (!line.empty() && line.back()=='\r') line.pop_back();
        size_t pos=0, count=0;
        for (;;) {
            size_t end=line.find(',',pos);
            if (count==fields.size()) fields.emplace_back();
            fields[count++].assign(line,pos,end-pos);
            if (end==line.npos) break;
            pos=end+1;
        }
        require(columns.empty() || count==columns.size(),"changed index width");
    }
    Index(const string& root,bool g):input(root+"/index.csv") {
        next(); columns=fields;
        id=column("uid"); par=column("parent"); n=column("sites"); w=column(g?"G":"weight");
    }
};

struct Row {
    uint64_t uid;
    double weight;
    int parent,edges,n,low,high,rare;
    Group group;
    unsigned trajectory;
};

// Keep G in its historical order; append the two extension blocks in memory.
// The native logical order (including the protected suffix) is applied in at().
struct Corpus {
    vector<Row> rows;
    int parents=0,trajectories=0;
    Vocab vocab;
    int support[90][90]={};
    double radii[90];
    std::ofstream capacity;

    void index(const string& g,const string& release) {
        std::unordered_map<string,int> parent,trajectory;
        std::unordered_set<uint64_t> ids;
        ids.reserve(rows.size());
        parent.reserve(gsize);
        Index src(g,true);
        int block=src.column("block"),head=src.column("head"),idx=src.column("index");
        for (int i=0;i<gsize;++i) {
            src.next();
            auto& f=src.fields;
            Row& r=rows[i];
            r.group=i<mat ? Mat : i<start ? Old : i<gsize-dynamic ? Protected : Dynamics;
            require(f[head]==(i<mat?"matpes":"omat24") && std::stoi(f[idx])==(i<mat?i:i-mat) &&
                    (f[block]=="random")==bool(r.group==Dynamics),"changed G order");
            r.uid=fnv(f[src.id]);
            require(ids.insert(r.uid).second,"duplicate or colliding G uid");
            r.parent=parent.emplace(f[src.par],int(parent.size())).first->second;
            r.n=std::stoi(f[src.n]);
            r.weight=std::stod(f[src.w]);
            if (r.group==Dynamics) {
                auto pos=f[src.id].rfind('_');
                require(pos!=string::npos && pos+1<f[src.id].size(),"missing trajectory step");
                r.trajectory=trajectory.emplace(f[src.id].substr(0,pos),int(trajectory.size())).first->second;
            }
        }
        require(src.input.peek()==EOF && parent.size()==1782743,"wrong G count");
        parents=parent.size(); trajectories=trajectory.size();
        if (release.empty()) return;
        Index scale(release,false);
        for (int i=mat;i<5000000;++i) {
            scale.next();
            auto& f=scale.fields;
            const string& uid=f[scale.id];
            int j=i<start?i:i>=start+extra5?i-extra5:i+tail;
            Row& r=rows[j];
            const auto pid=parent.find(f[scale.par]);
            require(pid!=parent.end() && uid.rfind(f[scale.par]+"_",0)==0,"not a G parent");
            if (j>=gsize) {
                r.group=j<gsize+extra3?Add3:Add5;
                r.uid=fnv(uid);
                require(ids.insert(r.uid).second && uid.find("_rattled-")!=string::npos &&
                        uid.find("-subsampled_")!=string::npos,"non-static, duplicate or colliding addition");
                r.parent=pid->second; r.n=std::stoi(f[scale.n]); r.weight=std::stod(f[scale.w]);
            } else {
                require(r.uid==fnv(uid) && r.parent==pid->second && r.n==std::stoi(f[scale.n]) &&
                        r.weight==std::stod(f[scale.w]),"changed old OMat row");
            }
        }
        require(scale.input.peek()==EOF,"extra OMat rows");
    }

    // Count glibc allocations, including frame-related heap overhead. The
    // trainer additionally holds the flat vector<Frame>, charged separately.
    template<class T> static uint64_t heap(const vector<T>& v) {
        return v.capacity()?malloc_usable_size(const_cast<T*>(v.data()))+16:0;
    }
    static uint64_t charge(const EdgeList& e) {
        return heap(e.row)+heap(e.col)+heap(e.dx)+heap(e.dy)+heap(e.dz);
    }
    void parse(const string& path,int offset,int size,bool original) {
        vector<Frame> frames;
        string error,head=offset==0?"matpes":"omat24";
        if (!read_extxyz_checked(path,vocab,head,1.,original,frames,&error,8)) throw std::runtime_error(error);
        require(int(frames.size())==size,"bad native count: "+path);
        // Frozen OMat reference: species presence, not number of pairs or sites.
        if (offset==mat) for (int i=0;i<131072;++i) {
            auto z=frames[i].Z;
            std::sort(z.begin(),z.end());
            z.erase(std::unique(z.begin(),z.end()),z.end());
            for (int a:z) for (int b:z) ++support[a][b];
        }
        uint64_t atoms=0,edges=0,heap_bytes=0,csr=0;
        int worst=0,failed=size;
        #pragma omp parallel for reduction(+:atoms,edges,heap_bytes,csr) reduction(max:worst) reduction(min:failed) schedule(dynamic,128)
        for (int i=0;i<size;++i) {
            Frame& f=frames[i];
            Row& r=rows[offset+i];
            if (!(f.head_name==head && f.n==r.n && f.has_E && f.has_S && f.has_F && f.vol>1e-9 &&
                  f.weight==r.weight && float(f.weight)>0 && std::isfinite(float(f.weight)))) {
                failed=std::min(failed,i); continue;
            }
            // V42 both lists are identical at 5.2 Å. Independent stage-1 and
            // stage-2 vectors grow in lockstep; only build the graph once here.
            build_frame_csr(f,5.2,f.csr1);
            const auto& e=f.csr1;
            r.edges=int(e.col.size());
            r.low=r.high=r.rare=0;
            for (int j=0;j<f.n;++j) {
                const double* v=&f.F[3*j];
                double f2=v[0]*v[0]+v[1]*v[1]+v[2]*v[2];
                r.low+=f2<.25;
                if (f2<25.) continue;
                ++r.high;
                int a=f.Z[j];
                if (r.group==Mat || a==1) continue;
                // Same rare endpoint as attribution.detail.py/targeted_contacts:
                // Cordero radii (doi:10.1039/B801115J), distinct non-H basis
                // sites only; at most one count per high-force central site.
                for (int k=e.row[j];k<e.row[j+1];++k) {
                    int other=e.col[k],b=f.Z[other];
                    if (other==j || b==1 || support[a][b]>=100) continue;
                    double d=std::sqrt(e.dx[k]*e.dx[k]+e.dy[k]*e.dy[k]+e.dz[k]*e.dz[k]);
                    if (d<1 || d/(radii[a]+radii[b])<=.8) { ++r.rare; break; }
                }
            }
            atoms+=r.n; edges+=r.edges; worst=std::max(worst,r.n);
            // F_zbl has the same length/allocation class as the force vector.
            heap_bytes+=heap(f.Z)+heap(f.sp)+heap(f.pos)+2*heap(f.F)+f.source_tag.capacity()+32;
            csr+=2*charge(e);
            f.csr1={};
        }
        require(failed==size,path+": index/labels disagree at "+std::to_string(failed));
        capacity<<path<<','<<size<<','<<atoms<<','<<edges<<','<<worst<<','<<sizeof(Frame)<<','<<heap_bytes<<','<<csr<<'\n';
        std::cerr<<path<<" frames="<<size<<" atoms="<<atoms<<" edges="<<edges<<" heap+CSR="<<heap_bytes+csr<<'\n';
    }

    Corpus(const string& g,const string& release,const string& out,const string& radius)
        :rows(release.empty()?gsize:5000000),capacity(out+"/capacity.csv") {
        std::istringstream read(radius);
        for (double& r:radii) require(bool(read>>r) && r>0 && 1.6*r<5.2,"invalid ASE radius");
        capacity<<"path,frames,atoms,edges,max_sites,frame_bytes,heap_bytes,csr_bytes\n";
        index(g,release);
        if (release.empty()) {
            parse(g+"/G/matpes.xyz",0,mat,true);
            parse(g+"/G/omat24.xyz",mat,old+tail,true);
        } else {
            parse(release+"/matpes.xyz",0,mat,true);
            parse(release+"/ordinary.xyz",mat,old,true);
            parse(release+"/protected.xyz",start,tail,true);
            parse(release+"/add3.xyz",gsize,extra3,false);
            parse(release+"/add5.xyz",gsize+extra3,extra5-extra3,false);
        }
        require(vocab.S==83 && vocab.n_heads==2 && capacity.good(),"invalid vocabulary or capacity output");
        for (int z:vocab.sp_z) std::cout<<z<<' ';
        std::cout<<'\n';
    }
};

struct Stats {
    uint64_t n=0,atoms=0,low=0,high=0,rare=0,edges=0,low2=0,rare2=0;
    double w=0,nw=0;
    void add(const Row& r) {
        ++n; atoms+=r.n; low+=r.low; high+=r.high; rare+=r.rare; edges+=r.edges;
        low2+=r.low*r.low; rare2+=r.rare*r.rare;
        const double wf=float(r.weight);
        w+=wf; nw+=wf*r.n;
    }
};
struct Unique { int frames=0,parents=0,trajectories=0; };

struct Audit {
    const Corpus& c;
    std::ofstream draws_csv,exposure;
    vector<unsigned> replay_g;
    Audit(const Corpus& corpus,const string& out):c(corpus),draws_csv(out+"/scale_draw.csv"),
        exposure(out+"/scale_uptake.csv"),replay_g(mat) {
        draws_csv<<"arm,seed,epoch,draw,uid_fnv,atoms,edges,max_batch_atoms,max_batch_edges,replay_overlap_G,unique_frames,unique_parents,unique_trajectories\n";
        exposure<<std::setprecision(17)<<"arm,seed,epoch,block,frames,atoms,low,high,rare,edges,low2,rare2,sum_w,sum_nw,unique_frames,unique_parents,unique_trajectories\n";
    }
    void emit(const char* arm,int seed,int ep,const Stats* mass,const Unique* unique) {
        for (int k=0;k<Groups;++k) {
            const auto& r=mass[k]; const auto& u=unique[k];
            if (!r.n) continue;
            exposure<<arm<<','<<seed<<','<<ep<<','<<labels[k]<<','<<r.n<<','<<r.atoms<<','<<r.low<<','<<r.high<<','
                    <<r.rare<<','<<r.edges<<','<<r.low2<<','<<r.rare2<<','<<r.w<<','<<r.nw<<','<<u.frames<<','<<u.parents<<','<<u.trajectories<<'\n';
        }
    }
    void run(const char* arm,int seed,int extra) {
        const int pool_size=old+extra;
        auto at=[&](int i) -> const Row& {
            return c.rows[i<start?i:i<start+extra?i+tail:i-extra];
        };
        vector<int> low,pool(pool_size),order(draws);
        for (int i=mat-1;i>=0;--i) if (2*at(i).low>=at(i).n) low.push_back(i);
        require(low.size()==132598,"changed low pool");
        std::iota(pool.rbegin(),pool.rend(),mat);
        if (!extra) std::fill(replay_g.begin(),replay_g.end(),0);
        Rng64 rng(seed+777);
        vector<unsigned char> frames(gsize+extra),parents(c.parents),trajectories(c.trajectories);
        Unique u[Groups],all;
        auto first=[&](int i,const Row& row) {
            if (frames[i]) return;
            frames[i]=1; ++all.frames;
            auto& g=u[row.group]; ++g.frames;
            auto& mask=parents[row.parent];
            if (!mask) ++all.parents;
            if (!(mask&(1<<row.group))) ++g.parents;
            mask|=1<<row.group;
            if (row.group==Dynamics && !trajectories[row.trajectory]) {
                trajectories[row.trajectory]=1; ++g.trajectories; ++all.trajectories;
            }
        };
        if (seed==42) {
            Stats total[Groups];
            for (int i=0;i<gsize+extra;++i) { const auto& r=at(i); total[r.group].add(r); first(i,r); }
            emit(arm,0,0,total,u);
            for (auto& x:u) x={};
            all={};
            for (auto* a:{&frames,&parents,&trajectories}) std::fill(a->begin(),a->end(),0);
        }
        uint64_t atoms=0,edges=0;
        for (int ep=1;ep<=24;++ep) {
            // Reverse-order low and ordinary pools retain previous permutations.
            // Changing the pool length also changes later low-replay shuffles.
            shuffle_indices(low,rng); shuffle_indices(pool,rng);
            auto it=std::copy_n(low.begin(),replay,order.begin());
            int overlap=0;
            unsigned bit=1u<<(ep-1);
            for (int i=0;i<replay;++i) {
                if (!extra) replay_g[low[i]]|=bit;
                overlap+=bool(replay_g[low[i]]&bit);
            }
            std::iota(it,it+mat,0); it+=mat;
            std::iota(it,it+tail,mat+pool_size); it+=tail;
            std::copy(pool.end()-ordinary,pool.end(),it);
            shuffle_indices(order,rng);
            uint64_t hash=basis,uid=basis;
            int peakN=0,peakE=0;
            Stats mass[Groups];
            for (int b=0;b<draws;b+=batch) {
                int n=0,e=0;
                for (int j=b;j<b+batch;++j) {
                    const int i=order[j]; const Row& r=at(i);
                    hash=(hash^uint64_t(i))*prime; uid=(uid^r.uid)*prime;
                    n+=r.n; e+=r.edges;
                    first(i,r); mass[r.group].add(r);
                }
                peakN=std::max(n,peakN); peakE=std::max(e,peakE);
                atoms+=n; edges+=e;
            }
            require(ep!=1 || overlap==replay,"E1 low replay mismatch");
            draws_csv<<arm<<','<<seed<<','<<ep<<','<<std::hex<<std::setfill('0')<<std::setw(16)<<hash<<','
                     <<std::setw(16)<<uid<<std::dec<<','<<atoms<<','<<edges<<','<<peakN<<','<<peakE<<','<<overlap
                     <<','<<all.frames<<','<<all.parents<<','<<all.trajectories<<'\n';
            emit(arm,seed,ep,mass,u);
        }
        require(draws_csv.good() && exposure.good(),"replay output failure");
    }
};
} // namespace

int main(int argc,char** argv) {
    if (argc!=4 && argc!=5) return 2;
    Corpus corpus(argv[1],argc==5?argv[4]:"",argv[2],argv[3]);
    Audit audit(corpus,argv[2]);
    for (int seed:{42,43,44}) {
        audit.run("G",seed,0);
        if (argc==5) { audit.run("M3",seed,extra3); audit.run("M5",seed,extra5); }
    }
}
