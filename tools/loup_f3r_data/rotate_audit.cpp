// SPDX-License-Identifier: GPL-2.0-only
// Independent verifier of *realized* TRAIN ordinals. No model, dataset reader,
// sampler, RNG, trainer includes, or reconstruction from sampler seeds.
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
#include <openssl/evp.h>

namespace {
using U=uint32_t;
using Byte=uint8_t;
using Text=std::string_view;
using std::string;
using std::vector;
constexpr U Mat=315276, G=1474560, Base=Mat+G, Extra3=980839, Added=2980839;
constexpr U Tail=Base+Added, N=5000000, K=1474556, D=1048576, Ordinary=438439;
constexpr U Epochs=72, Period=24, Special=5290458;
constexpr uint64_t Basis=14695981039346656037ULL;
void check(bool ok,const char* why) { if(!ok) throw std::runtime_error(why); }
void fold(uint64_t& h,uint64_t x) { h=(h^x)*1099511628211ULL; }
uint64_t uid_hash(Text s) {
    uint64_t h=Basis;
    for(unsigned char x:s) fold(h,x);
    return h;
}
struct Digest {
    std::unique_ptr<EVP_MD_CTX,decltype(&EVP_MD_CTX_free)> ctx{EVP_MD_CTX_new(),EVP_MD_CTX_free};
    Digest() { check(EVP_DigestInit_ex(ctx.get(),EVP_sha256(),nullptr)==1,"SHA init"); }
    void add(const void* ptr,size_t n) { check(EVP_DigestUpdate(ctx.get(),ptr,n)==1,"SHA update"); }
    string finish() {
        unsigned char bytes[32];
        check(EVP_DigestFinal_ex(ctx.get(),bytes,nullptr)==1,"SHA finish");
        string s;
        for(auto b:bytes) { s+="0123456789abcdef"[b>>4]; s+="0123456789abcdef"[b&15]; }
        return s;
    }
};
template<class T=U> T number(Text s) {
    T v{};
    auto p=std::from_chars(s.data(),s.data()+s.size(),v);
    check(p.ec==std::errc{} && p.ptr==s.data()+s.size(),"invalid numeric field");
    return v;
}
struct CSV {
    string line;
    std::ifstream in;
    Digest digest;
    Text f[39];
    explicit CSV(const string& path):in(path,std::ios::binary) {
        check(bool(in),"cannot open signed index");
    }
    void next(int width) {
        check(bool(std::getline(in,line)) && !in.eof(),"short ledger");
        digest.add(line.data(),line.size()); digest.add("\n",1);
        Text left=line;
        for(int i=0;i<width;++i) {
            size_t end=left.find(',');
            check((end==Text::npos)==(i==width-1),"unrecognized ledger layout");
            f[i]=left.substr(0,end);
            if(end!=Text::npos) left.remove_prefix(end+1);
        }
    }
    string finish(bool prefix=false) {
        if(prefix) {
            vector<char> buf(1<<20);
            while(in.read(buf.data(),buf.size()) || in.gcount()) digest.add(buf.data(),in.gcount());
        }
        check(in.peek()==EOF && !in.bad(),"trailing ledger bytes");
        return digest.finish();
    }
};
U agm(Text p,Text uid) {
    check(p.size()==12 && p.substr(0,3)=="agm" && uid.size()>13 && uid.substr(0,12)==p && uid[12]=='_',
          "noncanonical or conflicting parent");
    return number(p.substr(3));
}
Text tag(Text uid) {
    Text s=uid.substr(13);
    size_t i=s.find('_'),j=s.find('_',i+1),k=s.find('_',j+1);
    check(i && i<j && j<k && k<s.size() && s.substr(j,4)=="_spg" &&
          s.substr(0,i).find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")==Text::npos,"invalid AGM tag");
    number(s.substr(i+1,j-i-1)); number(s.substr(j+4,k-j-4));
    return s.substr(0,k);
}
struct Frame {
    uint64_t uid=0;
    U parent=UINT32_MAX, family=UINT32_MAX;
    float weight=0;
    Byte rank=0,n=0,low=0,high=0;
};
struct Lineage {
    string form,stem,label;
    U sites;
    void verify(Text formula,Text prototype,Text key,U n) const {
        check(form==formula && stem==prototype && label==key && n==sites,"sibling chemistry, size or AGM mismatch");
    }
};
struct Family {
    U id[5]{};
    Byte old=0,k=0;
    bool also_protected=false;
    void append(U i,Frame& row) {
        check(k<5,"oversized sibling set");
        if(i<Base) ++old;
        row.rank=k; id[k++]=i;
    }
};
constexpr const char* Blocks[]={"matpes","ordinary","add3","add5","protected_static","protected_dynamics"};
U block(U i) { return i<Mat?0:i<Base?1:i<Base+Extra3?2:i<Tail?3:i<N-65536?4:5; }
struct Data {
    vector<Frame> rows=vector<Frame>(N);
    vector<Family> parents;
    std::array<U,6> sizes{},shared{};
    U masked=0,masked_keys=0;
    void load(const string& home,char** excluded) {
        // Base records supply independent TRAIN low/high strata. The signed
        // pre-curation MP ledger differs from G only by its six known removals.
        CSV prior(home+"/loup-f3r-integrity/v1/frames.csv"),index(home+"/loup-f3r-scale-v1/index.csv");
        CSV g(home+"/loup-f3r-curated-v1/index.csv");
        prior.next(39); index.next(27); g.next(12);
        U mp=0,low=0;
        while(mp<Mat) {
            prior.next(39);
            auto& f=prior.f;
            check(f[2]=="matpes","wrong TRAIN prefix");
            if(std::find(excluded,excluded+6,f[7])!=excluded+6) continue;
            auto& row=rows[mp++];
            row.uid=uid_hash(f[7]); row.n=Byte(number<double>(f[20])); row.low=Byte(number<double>(f[34]));
            row.high=Byte(number<double>(f[35])); row.weight=float(number<double>(f[36]));
            g.next(12);
            check(g.f[0]=="matpes" && number(g.f[1])==mp-1 && g.f[4]==f[7] && number(g.f[6])==row.n &&
                  number(g.f[7])==U(2*row.low>=row.n) && float(number<double>(g.f[9]))==row.weight,"G low eligibility");
            low+=2*row.low>=row.n;
        }
        check(low==132598,"MatPES low pool changed");
        std::cout<<"frames,"<<prior.finish(true)<<std::endl<<"curated,"<<g.finish(true)<<std::endl;
        std::unordered_map<U,U> ord;
        ord.reserve(1800000); parents.reserve(K);
        vector<Lineage> lineage;
        lineage.reserve(K);
        std::unordered_map<U,bool> suffix;
        for(U i=Mat;i<N;++i) {
            index.next(27);
            auto& f=index.f;
            U n=number(f[7]),pid=agm(f[4],f[3]);
            check(number(f[0])==i-Mat && n>=2 && n<=120 && f[24]==(i<Base?"ordinary.xyz":i<Base+Extra3?
                  "add3.xyz":i<Tail?"add5.xyz":"protected.xyz"),"M5 ordinal or head mismatch");
            auto& r=rows[i];
            r.parent=pid; r.uid=uid_hash(f[3]); r.n=Byte(n);
            r.low=Byte(number(f[21])); r.high=Byte(number(f[22])); r.weight=float(number<double>(f[12]));
            check(r.weight>0 && r.weight<=1 && r.low+r.high<=n,"stratum value");
            if(i>=Tail) {
                auto item=suffix.find(pid);
                if(item!=suffix.end()) item->second=true;
                auto same=ord.find(pid);
                if(same!=ord.end()) parents[same->second].also_protected=true;
                continue;
            }
            Text stem=f[6].substr(0,f[6].find(':')),label=tag(f[3]);
            auto it=ord.find(pid);
            if(it==ord.end() && i>=Base) { ++masked; suffix.emplace(pid,false); continue; }
            if(it==ord.end()) {
                it=ord.emplace(pid,parents.size()).first;
                parents.emplace_back();
                lineage.push_back({string(f[5]),string(stem),string(label),n});
            }
            r.family=it->second;
            lineage[r.family].verify(f[5],stem,label,n);
            parents[r.family].append(i,r);
        }
        std::cout<<"index,"<<index.finish()<<'\n';
        for(const auto& item:suffix) check(item.second,"added parent absent from entire G release");
        masked_keys=suffix.size();
        for(auto& p:parents) {
            const auto& first=rows[p.id[0]];
            check(first.parent==Special?(p.k==5 && p.old==5 && first.n==30):(p.old==1 && p.k<=4),"unexpected G multiplicity");
            ++sizes[p.k];
            shared[p.k]+=p.also_protected;
        }
        check(parents.size()==K && sizes==std::array<U,6>{0,223844,8090,1073202,169419,1} &&
              masked==318088,"parent inventory");
        // Compare the independently decoded full ordinal map to the native
        // replay input commitment; the latter is never used to assign a parent.
        static_assert(__BYTE_ORDER__==__ORDER_LITTLE_ENDIAN__);
        Digest input;
        for(auto& row:rows) input.add(&row.parent,sizeof(U));
        for(U i=Mat;i-->0;) if(2*rows[i].low>=rows[i].n) input.add(&i,sizeof(U));
        std::cout<<"input,"<<input.finish()<<std::endl;
        vector<uint64_t> ids;
        ids.reserve(N);
        for(auto& r:rows) ids.push_back(r.uid);
        std::sort(ids.begin(),ids.end());
        check(std::adjacent_find(ids.begin(),ids.end())==ids.end(),"duplicate or ambiguous UID");
        std::cout<<"population,"<<masked<<','<<masked_keys;
        for(U k=1;k<=5;++k) std::cout<<','<<sizes[k];
        for(U k=1;k<=5;++k) std::cout<<','<<shared[k];
        std::cout<<std::endl;
    }
};

// A bitset of already displayed siblings is a validator, not a generator.
struct Rotation {
    Byte mask=0,previous=255;
    void visit(U rank,U size,bool first) {
        check(rank<size && (!first || rank==0),"invalid sibling or missing G anchor");
        check(size==1 || rank!=previous,"immediate sibling repeat");
        check(!(mask&(1u<<rank)),"repeated sibling before exhaustion");
        previous=rank; mask|=1u<<rank;
        if(mask==(1u<<size)-1) mask=0;
    }
};
struct Parent {
    Rotation arm[2];
    Byte epoch=0,total=0,e24=0;
    U visit(const Family& p,const Frame& f,const Frame& t,U ep) {
        check(ep>epoch && f.family==t.family && f.parent==t.parent && f.n==t.n,"different parent slot or repeated parent");
        check(p.old!=5 || f.rank==t.rank,"different special sibling");
        arm[0].visit(f.rank,p.old,total==0); arm[1].visit(t.rank,p.k,total==0);
        epoch=ep; ++total;
        if(ep<=Period) ++e24;
        return total-e24*((ep-1)/Period);
    }
};
struct Mass {
    U n=0,atoms=0,low=0,high=0,first=0;
    double w=0,nw=0;
    void add(const Frame& r,bool fresh) {
        ++n; atoms+=r.n; low+=r.low; high+=r.high; first+=fresh;
        w+=r.weight; nw+=double(r.weight)*r.n;
    }
};
struct Epoch {
    uint64_t draw=Basis,uid=Basis,group=Basis,slot=Basis,low=Basis;
    U atoms=0,batch=0,peak=0;
    Mass mass[6];
    void add(U i,const Frame& r,U j,bool fresh,bool second) {
        fold(draw,i); fold(uid,r.uid); fold(group,r.parent);
        fold(slot,i<Mat || i>=Tail?uint64_t(i):((1ULL<<32)|r.parent));
        if(second) fold(low,r.uid);
        atoms+=r.n; batch+=r.n;
        if(j%256==255) { peak=std::max(peak,batch); batch=0; }
        mass[block(i)].add(r,fresh);
    }
};
struct Stream {
    string file;
    std::ifstream input;
    Digest digest;
    vector<U> ids=vector<U>(D);
    Stream(const string& path,char arm,U seed):file(string(1,arm)+"-"+std::to_string(seed)+".bin"),input(path+"/"+file,std::ios::binary) {}
    void read() {
        check(bool(input.read(reinterpret_cast<char*>(ids.data()),D*sizeof(U))),"short TRAIN order");
        digest.add(ids.data(),D*sizeof(U));
    }
    void finish() {
        check(input.peek()==EOF && !input.bad(),"unexpected TRAIN order size");
        std::cout<<file<<','<<digest.finish()<<std::endl;
    }
};
struct Visits {
    vector<Byte> times=vector<Byte>(N);
    U hist[6][2][Epochs+1]={};
    U unique[6]={};
    U total=0;
    void init(const Data& c) {
        for(const auto& p:c.parents) {
            hist[p.k][0][0]+=p.old;
            hist[p.k][1][0]+=p.k-p.old;
        }
    }
    bool hit(U i,U k) {
        auto& n=times[i];
        if(!n) { ++unique[block(i)]; ++total; }
        if(k) { auto& h=hist[k][i>=Base]; --h[n]; ++h[n+1]; }
        return ++n==1;
    }
};
struct Reports {
    std::ofstream draw{"epochs.csv"},uptake{"mass.csv"},hist{"visits.csv"},match{"strata.csv"};
    Reports() {
        draw<<"mode,seed,epoch,draw,uid_fnv,parent_fnv,low_fnv,slot_fnv,atoms,max_batch_atoms,unique_frames,unique_ordinary_parents\n";
        uptake<<"mode,seed,epoch,block,frames,atoms,low,high,sum_w,sum_nw,first_frames,unique_frames\n"<<std::setprecision(17);
        hist<<"mode,seed,epoch,k,source,visits,frames\n";
        match<<"seed,epoch,k,parents,slots,F_visited,T_visited,T_add_presentations,F_min,F_max,T_min,T_max,T_all_equal_F24\n";
    }
    void emit(char arm,U seed,U ep,const Epoch& e,const Visits& v,U unique,U atoms) {
        auto lead=string(1,arm)+","+std::to_string(seed)+","+std::to_string(ep)+",";
        draw<<lead<<std::hex<<std::setfill('0');
        for(auto h:{e.draw,e.uid,e.group,e.low,e.slot}) draw<<std::setw(16)<<h<<',';
        draw<<std::dec<<atoms<<','<<e.peak<<','<<v.total<<','<<unique<<'\n';
        for(U g=0;g<6;++g) {
            auto& r=e.mass[g];
            uptake<<lead<<Blocks[g]<<','<<r.n<<','<<r.atoms<<','<<r.low<<','<<r.high<<','<<r.w<<','<<r.nw<<','<<r.first<<','<<v.unique[g]<<'\n';
        }
        for(U k=1;k<=5;++k) for(U a=0;a<2;++a) for(U u=0;u<=ep;++u) if(v.hist[k][a][u])
            hist<<lead<<k<<','<<(a?"add":"G")<<','<<u<<','<<v.hist[k][a][u]<<'\n';
    }
    void strata(const Data& c,const vector<Parent>& ps,U seed,U ep,const Visits* seen) {
        struct Group { U slots=0,visited[2]{},extra=0,lo[2]{Epochs,Epochs},hi[2]{},matched=0; } groups[6];
        for(U i=0;i<K;++i) {
            auto& p=c.parents[i]; auto& state=ps[i]; auto& g=groups[p.k];
            check(state.total==state.e24*(ep/Period),"parent presentations not repeated");
            g.slots+=state.total;
            bool matched=true;
            for(U a=0;a<2;++a) {
                U sum=0,k=a?p.k:p.old;
                for(U j=0;j<k;++j) {
                    U count=seen[a].times[p.id[j]];
                    check(count==state.total/k || count==(state.total+k-1)/k,"unbalanced sibling count");
                    matched&=!a || count==state.e24;
                    g.visited[a]+=count>0;
                    if(j>=p.old) g.extra+=count;
                    g.lo[a]=std::min(g.lo[a],count); g.hi[a]=std::max(g.hi[a],count);
                    sum+=count;
                }
                check(sum==state.total,"per-parent exposure drift");
            }
            g.matched+=matched;
        }
        if(ep==Epochs) check(groups[3].matched==c.sizes[3],"not all triplets matched");
        for(U k=1;k<=5;++k) {
            auto& g=groups[k];
            match<<seed<<','<<ep<<','<<k<<','<<c.sizes[k]<<','<<g.slots<<','<<g.visited[0]<<','<<g.visited[1]<<','
                 <<g.extra<<','<<g.lo[0]<<','<<g.hi[0]<<','<<g.lo[1]<<','<<g.hi[1]<<','<<g.matched<<'\n';
        }
    }
};

void audit(const Data& c,const string& root,U seed,Reports& report) {
    Stream f(root,'F',seed),t(root,'T',seed);
    vector<Parent> parents(K);
    vector<U> repeat(D*Period);
    Visits visits[2];
    for(auto& v:visits) v.init(c);
    vector<Byte> counts(Mat+N-Tail);
    U unique=0,atoms[2]={},hist[Period+1]={};
    for(U ep=1;ep<=Epochs;++ep) {
        Epoch e[2];
        f.read(); t.read();
        U phase=(ep-1)%Period;
        if(!phase) { std::fill_n(hist,Period+1,0); hist[0]=K; }
        std::fill(counts.begin(),counts.end(),0);
        U replay=0,base=0,tail=0,ordinary=0;
        for(U j=0;j<D;++j) {
            U x=f.ids[j],y=t.ids[j];
            check(x<N && y<N,"frame out of bounds");
            auto& a=c.rows[x]; auto& b=c.rows[y];
            bool second=false;
            U token=x,k=0;
            if(x<Mat) {
                check(x==y,"different MatPES slot");
                second=++counts[x]==2;
                check(counts[x]<=2 && (!second || 2*a.low>=a.n),"ineligible or repeated low replay");
                if(second) ++replay; else ++base;
            } else if(x>=Tail) {
                check(y==x && ++counts[Mat+x-Tail]==1,"altered protected suffix"); ++tail;
            } else {
                check(x<Base && y>=Mat && y<Tail && a.family<K && b.family==a.family,"masked or misplaced addition");
                auto& p=parents[a.family];
                unique+=!p.total;
                auto& family=c.parents[a.family];
                U dose=p.visit(family,a,b,ep);
                check(dose==1+(Ordinary*phase+ordinary)/K && hist[dose-1],"unbalanced ordinary-slot prefix");
                --hist[dose-1]; ++hist[dose]; ++ordinary;
                k=family.k; token=Mat+a.family;
            }
            U& first=repeat[D*phase+j];
            if(ep<=Period) first=token; else check(first==token,"ordered parent/low/protected period changed");
            e[0].add(x,a,j,visits[0].hit(x,k),second);
            e[1].add(y,b,j,visits[1].hit(y,k),second);
        }
        check(replay==65536 && base==Mat && tail==N-Tail && ordinary==Ordinary,"head or replay quota");
        U target=Ordinary*(phase+1),q=target/K,r=target%K;
        check(hist[q]==K-r && hist[q+1]==r,"parent imbalance within period");
        for(U a=0;a<2;++a) {
            atoms[a]+=e[a].atoms;
            report.emit(a?'T':'F',seed,ep,e[a],visits[a],unique,atoms[a]);
        }
        if(ep%Period==0) report.strata(c,parents,seed,ep,visits);
    }
    f.finish(); t.finish();
}
} // namespace

#ifndef ROTATE_AUDIT_TEST
int main(int argc,char** argv) {
    try {
        check(argc==9,"expected cache home, proof root and signed G exclusions");
        Data c; c.load(argv[1],argv+3);
        Reports report;
        for(U seed:{42,43,44}) audit(c,argv[2],seed,report);
        for(auto file:{&report.draw,&report.uptake,&report.hist,&report.match}) {
            file->close(); check(file->good(),"cannot publish partial proof");
        }
    } catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
#endif
