// SPDX-License-Identifier: GPL-2.0-only
// TRAIN-only geometry. Consume signed T ordinals, not an RNG or sampler.
#include "common/extxyz_dataset.hpp"
#include <array>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <malloc.h>
#include <stdexcept>
#include <unordered_set>

namespace {
using namespace loup_f_g1;
using std::string;
using std::vector;
using U=uint32_t;
using Count=uint64_t;
constexpr U Mat=315276, Base=Mat+1474560, N=5000000, Tail=N-229325;
constexpr U Draws=1048576, Batch=256;
constexpr Count Basis=14695981039346656037ULL;
void fold(Count& h,Count word) { h=(h^word)*1099511628211ULL; }
void require(bool ok,const string& reason) { if(!ok) throw std::runtime_error(reason); }

struct Row {
    Count uid=Basis;
    U parent=UINT32_MAX,n=0,packed=0,inner=0,old=0,angular32=0,radial32=0;
    float weight=0;
    bool allowed=false;
};

// The two pinned ledgers are comma-free, unquoted. MatPES has no sid in XYZ.
void identities(vector<Row>& data,const string& path,U start,U stop) {
    std::ifstream in(path+"/index.csv");
    string line;
    auto fields=[&]() {
        require(bool(std::getline(in,line)),"short TRAIN ledger");
        std::array<std::string_view,13> out{};
        size_t begin=0;
        for(auto& col:out) {
            size_t end=line.find(',',begin);
            col=std::string_view(line).substr(begin,end-begin);
            if(end==string::npos) break;
            begin=end+1;
        }
        return out;
    };
    auto cols=fields();
    int id=start?3:4, n=start?7:6, w=start?12:9;
    require(cols[id]=="uid" && cols[n]=="sites" && cols[w]==(start?"weight":"G"),"TRAIN schema");
    for(U i=start;i<stop;++i) {
        auto f=fields();
        Row& r=data[i];
        for(unsigned char c:f[id]) fold(r.uid,c);
        r.n=std::stoul(string(f[n]));
        r.weight=float(std::stod(string(f[w])));
        if(start) r.parent=std::stoul(string(f[4].substr(3)));
    }
}

template<class T> Count heap(const vector<T>& v) {
    return v.capacity()?malloc_usable_size(const_cast<T*>(v.data()))+16:0;
}

// The 6 A host list is the only allocation. Evaluate both smaller radii on
// the very same periodic images, including the signed 5.2 A control.
Count measure(Frame& f,Row& r,U& degree) {
    auto& e=f.csr1;
    build_frame_csr(f,6.,e);
    r.packed=e.col.size();
    for(int i=0;i<f.n;++i) degree=std::max(degree,U(e.row[i+1]-e.row[i]));
    for(U j=0;j<r.packed;++j) {
        double x=e.dx[j], y=e.dy[j], z=e.dz[j], d=x*x+y*y+z*z;
        r.old+=d<5.2*5.2;
        r.inner+=d<25.;
        // FP32 sensitivity, explicitly uncontracted; not a device count.
        float a=float(x), b=float(y), c=float(z), q=a*a+b*b+c*c;
        r.angular32+=q>0 && q<25.f;
        r.radial32+=q>0 && q<36.f;
    }
    Count allocated=heap(e.row)+heap(e.col)+heap(e.dx)+heap(e.dy)+heap(e.dz);
    e={};
    return allocated;
}

void geometry(const string& m5,vector<Row>& data) {
    Vocab vocab;
    std::ofstream out("blocks.csv");
    out<<"file,frames,atoms,s1_edges,angular_edges,edges,angular_fp32,radial_fp32,max_degree,max_frame_edges,csr_bytes,heap_bytes,frame_bytes\n";
    U offset=0;
    for(string name:{"matpes.xyz","ordinary.xyz","add3.xyz","add5.xyz","protected.xyz"}) {
        vector<Frame> frames;
        vector<ParentKey> keys;
        string err;
        if(!read_extxyz_checked(m5+"/"+name,vocab,offset?"omat24":"matpes",1.,true,frames,&err,8,&keys))
            throw std::runtime_error(err);
        U size=frames.size();
        require(offset+size<=N && keys.size()==size,"bad TRAIN frame count");
        Count atoms=0,outer=0,inner=0,old=0,a32=0,r32=0,csr=0,base=0;
        U failed=size,degree=0,worst=0;
        #pragma omp parallel for reduction(+:atoms,outer,inner,old,a32,r32,csr,base) reduction(min:failed) reduction(max:degree,worst) schedule(dynamic,128)
        for(U j=0;j<size;++j) {
            Frame& f=frames[j];
            Row& r=data[offset+j];
            if(U(f.n)!=r.n || keys[j].agm!=r.parent || float(f.weight)!=r.weight || !(r.weight>0 && r.weight<=1) ||
               !f.has_E || !f.has_F || !f.has_S || !(f.vol>1e-9)) {
                failed=std::min(failed,j); continue;
            }
            csr+=measure(f,r,degree);
            base+=heap(f.Z)+heap(f.sp)+heap(f.pos)+2*heap(f.F)+f.source_tag.capacity()+32;
            atoms+=r.n; outer+=r.packed; inner+=r.inner; old+=r.old;
            a32+=r.angular32; r32+=r.radial32; worst=std::max(worst,r.packed);
        }
        require(failed==size,"TRAIN metadata mismatch at "+std::to_string(offset+failed));
        offset+=size;
        out<<name<<','<<size<<','<<atoms<<','<<outer<<','<<inner<<','<<old<<','<<a32<<','<<r32<<','
           <<degree<<','<<worst<<','<<csr<<','<<base<<','<<sizeof(Frame)<<std::endl;
        std::cerr<<name<<" frames="<<size<<" sites="<<atoms<<" G6="<<outer<<" G5="<<inner<<std::endl;
    }
    require(out.good() && offset==N && vocab.S==83 && vocab.n_heads==2,"incomplete M5");
}

struct Peak {
    U n=0,e=0,a=0,old=0;
    void add(const Row& r) { n+=r.n; e+=r.packed; a+=r.inner; old+=r.old; }
    void take(const Peak& b) {
        n=std::max(n,b.n); e=std::max(e,b.e); a=std::max(a,b.a); old=std::max(old,b.old);
    }
};

void support(vector<Row>& data) {
    std::unordered_set<U> anchors;
    anchors.reserve(Base-Mat);
    for(U i=Mat;i<Base;++i) anchors.insert(data[i].parent);
    require(anchors.size()==1474556,"wrong ordinary anchors");
    std::ofstream ids("eligible.bin",std::ios::binary);
    Count hash=Basis,atoms=0,packed=0,inner=0;
    U count=0;
    Peak batch,peak;
    for(U i=0;i<N;++i) {
        auto& r=data[i];
        r.allowed=i<Base || i>=Tail || anchors.count(r.parent);
        if(!r.allowed) continue;
        ids.write(reinterpret_cast<const char*>(&i),sizeof(i));
        fold(hash,i); atoms+=r.n; packed+=r.packed; inner+=r.inner;
        batch.add(r);
        if(++count%Batch==0) { peak.take(batch); batch={}; }
    }
    peak.take(batch);
    ids.close();
    require(ids.good() && count==4681912 && atoms==63427548,"wrong eligibility");
    std::cout<<count<<' '<<atoms<<' '<<std::hex<<std::setfill('0')<<std::setw(16)<<hash<<std::dec<<' '
             <<packed<<' '<<inner<<' '<<peak.n<<' '<<peak.e<<' '<<peak.a<<std::endl;
}

void replay(const vector<Row>& data,const string& proof,U horizon) {
    std::ofstream out("epochs.csv");
    out<<"seed,epoch,draw,uid_fnv,parent_fnv,low_fnv,slot_fnv,atoms,s1_edges,s2_edges,angular_edges,edges,angular_fp32,radial_fp32,"
          "max_batch_atoms,max_batch_s1_edges,max_batch_s2_edges,max_batch_angular_edges,max_batch_edges,unique_frames,sum_w,sum_nw\n";
    // Keep E24's running totals in presentation order. Check the original
    // per-block reductions separately, before a long sum loses low bits.
    const char* names[]={"matpes","ordinary","add3","add5","protected_static","protected_dynamics"};
    std::ofstream dose("dose.csv");
    dose<<"seed,epoch,block,frames,atoms,sum_w,sum_nw\n"<<std::setprecision(17);
    vector<U> order(Draws);
    for(U seed:{42,43,44}) {
        std::ifstream in(proof+"/T-"+std::to_string(seed)+".bin",std::ios::binary);
        vector<unsigned char> seen(N);
        Count atoms=0,outer=0,inner=0,old=0,a32=0,r32=0;
        double mass=0,weighted=0;
        U distinct=0;
        for(U ep=1;ep<=horizon;++ep) {
            require(bool(in.read(reinterpret_cast<char*>(order.data()),Draws*sizeof(U))),"short T schedule");
            Count draw=Basis,uid=Basis,parent=Basis,slot=Basis,low=Basis;
            Peak peak;
            struct Mass { U frames=0,n=0; double w=0,nw=0; } by_block[6];
            for(U b=0;b<Draws;b+=Batch) {
                Peak batch;
                for(U j=b;j<b+Batch;++j) {
                    U i=order[j];
                    if(i>=N || !data[i].allowed) throw std::runtime_error("inadmissible ordinal");
                    auto& r=data[i];
                    fold(draw,i); fold(uid,r.uid); fold(parent,r.parent);
                    fold(slot,i<Mat || i>=Tail?Count(i):(1ULL<<32)|r.parent);
                    if(i<Mat && seen[i]==ep) fold(low,r.uid);
                    if(!seen[i]) ++distinct;
                    seen[i]=ep;
                    batch.add(r); a32+=r.angular32; r32+=r.radial32;
                    double nw=double(r.weight)*r.n;
                    mass+=r.weight; weighted+=nw;
                    auto& m=by_block[i<Mat?0:i<Base?1:i<Base+980839?2:i<Tail?3:i<N-65536?4:5];
                    ++m.frames; m.n+=r.n; m.w+=r.weight; m.nw+=nw;
                }
                atoms+=batch.n; outer+=batch.e; inner+=batch.a; old+=batch.old;
                peak.take(batch);
            }
            for(U k=0;k<6;++k) {
                auto& m=by_block[k];
                dose<<seed<<','<<ep<<','<<names[k]<<','<<m.frames<<','<<m.n<<','<<m.w<<','<<m.nw<<'\n';
            }
            out<<seed<<','<<ep<<std::hex<<std::setfill('0');
            for(auto h:{draw,uid,parent,low,slot}) out<<','<<std::setw(16)<<h;
            out<<std::dec<<','<<atoms<<','<<outer<<",0,"<<inner<<','<<old<<','<<a32<<','<<r32<<','
               <<peak.n<<','<<peak.e<<",0,"<<peak.a<<','<<peak.old<<','<<distinct<<','<<std::setprecision(17)<<mass<<','<<weighted<<'\n';
        }
        require(distinct==4681912,"missing eligible T rows");
    }
    dose.close(); out.close();
    require(dose.good() && out.good(),"incomplete replay");
}

void boundary_test() {
    Frame f; f.n=1; f.pos={0,0,0}; f.pbc[1]=f.pbc[2]=0;
    for(double d:{6.,5.2,5.,std::nextafter(5.,0.)}) {
        f.cell[0]=d; f.vol=100*d;
        Row r; U degree=0; measure(f,r,degree);
        require(degree==r.packed && r.packed==2*(d<6.) && r.old==2*(d<5.2) &&
                r.inner==2*(d<5.) && !r.angular32,"periodic image, precision or strict boundary");
    }
}
} // namespace

int main(int argc,char** argv) {
    static_assert(__BYTE_ORDER__==__ORDER_LITTLE_ENDIAN__);
    require(argc==5 && (string(argv[4])=="24" || string(argv[4])=="72"),
            "usage: mirap_capacity G M5 PROOF {24|72}");
    boundary_test();
    vector<Row> data(N);
    identities(data,argv[1],0,Mat);
    identities(data,argv[2],Mat,N);
    geometry(argv[2],data);
    support(data);
    replay(data,argv[3],std::stoul(argv[4]));
}
