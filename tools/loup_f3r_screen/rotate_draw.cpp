// SPDX-License-Identifier: GPL-2.0-only
// Replay the production sampler, independently associating its returned slot
// ordinals with the signed M5 manifest, native CSR and label census.
#include "common/parent_draw.hpp"
#include "scale_corpus.hpp"  // declarations from the immutable scale_draw.cpp

namespace {
constexpr int total=5000000, end=total-tail, anchor=1474560, period=24;
constexpr int eligible=4137311, parents=1474556, triple=1073202;
constexpr std::array<int,6> counts={0,223844,8090,triple,169419,1};

// Unlike the frozen ledger's detailed failures, keep hot slot checks allocation-free.
void require(bool ok,const char* why) {
    if (!ok) throw std::runtime_error(why);
}

struct Inputs {
    const Corpus& c;
    vector<uint32_t> ids;
    vector<unsigned char> k;
    vector<ParentKey> keys;
    vector<int> fixed,low,pool;
    const Row& at(int i) const {
        return c.rows[i<start?i:i<end?i+tail:i-extra5];
    }
    Inputs(const Corpus& corpus,const string& root,const string& out):c(corpus),ids(total,UINT32_MAX),k(c.parents),keys(total),pool(end-mat) {
        // Unlike the native trainer, derive the AGM ordinal directly from
        // the pinned source ledger, not the XYZ parser's parent conversion.
        Index index(root,false);
        for (int i=0;i<mat;++i) keys[i]={UINT32_MAX,at(i).n,{}};
        for (int i=mat;i<total;++i) {
            index.next();
            const string& name=index.fields[index.par];
            const auto& r=at(i);
            require(name.size()==12 && name.substr(0,3)=="agm" && name.find_first_not_of("0123456789",3)==string::npos &&
                    fnv(index.fields[index.id])==r.uid,"AGM order drift");
            ids[i]=uint32_t(std::stoul(name.substr(3)));
            require(parse_parent_sid(index.fields[index.id],r.n,keys[i]) && keys[i].agm==ids[i],"SID/AGM mismatch");
            if (i<start || (i<end && k[r.parent])) require(++k[r.parent]<=5,"parent appeared too often");
        }
        std::array<int,6> by_k{};
        for (auto v:k) if (v) ++by_k[v];
        require(by_k==counts && index.input.peek()==EOF,"parent multiplicities changed");
        for (int i=mat-1;i>=0;--i) if (2*at(i).low>=at(i).n) low.push_back(i);
        require(low.size()==132598,"changed low pool");
        fixed.resize(mat+tail);
        std::iota(fixed.begin(),fixed.begin()+mat,0);
        std::iota(fixed.begin()+mat,fixed.end(),end);
        std::iota(pool.rbegin(),pool.rend(),mat);
        // Private reusable replay input: numeric IDs then reverse low pool.
        static_assert(sizeof(int)==4 && __BYTE_ORDER__==__ORDER_LITTLE_ENDIAN__);
        std::ofstream bin(out+"/rotate_input.bin",std::ios::binary);
        bin.write(reinterpret_cast<const char*>(ids.data()),ids.size()*sizeof(ids[0]));
        bin.write(reinterpret_cast<const char*>(low.data()),low.size()*sizeof(low[0]));
        require(bin.good(),"replay input write");
    }
};

struct Output {
    std::ofstream draw,uptake,hist;
    explicit Output(const string& out):draw(out+"/rotate_draw.csv"),uptake(out+"/rotate_uptake.csv"),hist(out+"/rotate_hist.csv") {
        draw<<"mode,seed,epoch,draw,uid_fnv,parent_fnv,low_fnv,slot_fnv,atoms,edges,max_batch_atoms,max_batch_edges,unique_frames,unique_ordinary_parents\n";
        uptake<<std::setprecision(17)<<"mode,seed,epoch,block,frames,atoms,low,high,rare,edges,sum_w,sum_nw,first_frames,unique_frames\n";
        hist<<"mode,seed,epoch,k,source,visits,frames\n";
    }
};

struct Mode {
    const Inputs& data;
    bool rotate;
    int seed;
    ParentDraw plan;
    vector<int> low,order;
    vector<unsigned char> dose,seen,seen_mat;
    std::ofstream stream;
    int distinct[Groups]={},hist[6][2][73]={},nparents=0;
    uint64_t atoms=0,edges=0;
    std::array<std::array<uint64_t,3>,period> cycle{};

    Mode(const Inputs& d,int s,bool t,const string& dir):data(d),rotate(t),seed(s),low(d.low),order(draws),
        dose(total),seen(d.k.size()),seen_mat(mat),stream(dir+(t?"/T-":"/F-")+std::to_string(s)+".bin",std::ios::binary) {
        string error;
        bool ok=plan.prepare(data.keys,data.pool,anchor,ordinary,seed,t?"rotate":"base",error,period);
        require(ok,error);
        require(plan.parents()==parents && plan.eligible()==(t?eligible:anchor),"production support differs from ledger");
        // Include zero-dose additions in F on the common eligible support.
        for (int i=mat;i<end;++i) {
            int k=data.k[data.at(i).parent];
            if (k) ++hist[k][i>=start][0];
        }
    }
    void epoch(Output& out,int ep) {
        plan.draw(order,low,data.fixed,replay);
        require(order.size()==draws,"wrong draw count");
        uint64_t draw=basis,uid=basis,parent=basis,slot=basis,low_hash=basis;
        stream.write(reinterpret_cast<const char*>(order.data()),draws*sizeof(int));
        require(stream.good(),"cannot write raw TRAIN witness");
        int peak_n=0,peak_e=0,first[Groups]={};
        Stats mass[Groups];
        for (int b=0;b<draws;b+=batch) {
            int n=0,e=0;
            for (int j=b;j<b+batch;++j) {
                int i=order[j];
                require(i>=0 && i<total,"wrong global ordinal");
                const Row& r=data.at(i);
                draw=(draw^uint64_t(i))*prime;
                uid=(uid^r.uid)*prime;
                parent=(parent^data.ids[i])*prime;
                if (i<mat) {
                    if (seen_mat[i]==ep) low_hash=(low_hash^r.uid)*prime;
                    seen_mat[i]=ep;
                }
                bool sampled=i>=mat && i<end;
                slot=(slot^(sampled?(1ULL<<32)|data.ids[i]:uint64_t(i)))*prime;
                auto& v=dose[i];
                if (!v) { ++first[r.group]; ++distinct[r.group]; }
                if (sampled) {
                    const int k=data.k[r.parent];
                    require(k && (rotate || i<start) && seen[r.parent]!=ep && v<ep,"ineligible or repeated ordinary parent");
                    if (!seen[r.parent]) ++nparents;
                    seen[r.parent]=ep;
                    auto* h=hist[k][i>=start]; --h[v]; ++h[v+1];
                }
                ++v;
                mass[r.group].add(r);
                n+=r.n; e+=r.edges;
            }
            peak_n=std::max(n,peak_n); peak_e=std::max(e,peak_e);
            atoms+=n; edges+=e;
        }
        require(mass[Mat].n==mat+replay && mass[Old].n+mass[Add3].n+mass[Add5].n==ordinary &&
                mass[Dynamics].n==dynamic && mass[Protected].n==tail-dynamic,"quota drift");
        auto& expected=cycle[(ep-1)%period];
        std::array<uint64_t,3> actual={slot,parent,low_hash};
        if (ep<=period) expected=actual;
        require(expected==actual,"period changed parent, low or fixed slot sequence");
        auto key=string(rotate?"T,":"F,")+std::to_string(seed)+','+std::to_string(ep);
        out.draw<<key<<std::hex<<std::setfill('0');
        for (auto value:{draw,uid,parent,low_hash,slot}) out.draw<<','<<std::setw(16)<<value;
        out.draw<<std::dec<<','<<atoms<<','<<edges<<','<<peak_n<<','<<peak_e<<','
                <<std::accumulate(distinct,distinct+Groups,0)<<','<<nparents<<'\n';
        for (int g=0;g<Groups;++g) {
            const auto& r=mass[g];
            out.uptake<<key<<','<<labels[g]<<','<<r.n<<','<<r.atoms<<','<<r.low<<','<<r.high<<','<<r.rare<<','
                      <<r.edges<<','<<r.w<<','<<r.nw<<','<<first[g]<<','<<distinct[g]<<'\n';
        }
        for (int k=1;k<=5;++k) for (int src=0;src<=1;++src) for (int v=0;v<=ep;++v) {
            int n=hist[k][src][v];
            if (n) out.hist<<key<<','<<k<<','<<(src?"add":"G")<<','<<v<<','<<n<<'\n';
        }
    }
};

void replay_pair(const Inputs& data,Output& out,int seed,int epochs,const string& dir) {
    Mode f(data,seed,false,dir),t(data,seed,true,dir);
    vector<unsigned char> first(data.k.size());
    for (int ep=1;ep<=epochs;++ep) {
        f.epoch(out,ep); t.epoch(out,ep);
        require(std::equal(f.low.begin(),f.low.begin()+replay,t.low.begin()),"unmatched MatPES replay");
        for (int j=0;j<draws;++j) {
            int a=f.order[j], b=t.order[j];
            if (a==b) continue;
            require(a>=mat && a<start && b>=mat && b<end && data.ids[a]==data.ids[b] &&
                    data.k[data.at(a).parent]!=5,"nonmatching parent, fixed slot or exceptional G row");
        }
        if (ep==period) {
            for (int i=mat;i<start;++i) first[data.at(i).parent]+=f.dose[i];
        }
    }
    int exact=0;
    vector<unsigned char> sums(data.k.size());
    for (int i=mat;i<end;++i) {
        int p=data.at(i).parent,k=data.k[p];
        if (!k) { require(!t.dose[i],"protected-only parent leaked"); continue; }
        sums[p]+=t.dose[i];
        int visits=first[p]*(epochs/period);
        require(t.dose[i]>=visits/k && t.dose[i]<=(visits+k-1)/k,"rotation repeats before exhaustion");
        if (k==3 && epochs==72) {
            require(t.dose[i]==first[p],"triplet dose differs from fixed E24");
            ++exact;
        }
    }
    for (size_t p=0;p<sums.size();++p) require(sums[p]==first[p]*(epochs/period),"parent visit imbalance");
    require(exact==(epochs==72?3*triple:0) && out.draw.good() && out.hist.good() && out.uptake.good(),"incomplete audit");
    std::cerr<<"seed="<<seed<<" horizon="<<epochs<<" verified_triplet_configurations="<<exact<<'\n';
}
} // namespace

int main(int argc,char** argv) {
    if (argc!=6) return 2;
    int epochs=std::stoi(argv[5]);
    require(epochs==24 || epochs==72,"unexpected horizon");
    Corpus corpus(argv[1],argv[2],argv[3],argv[4]);
    Inputs data(corpus,argv[2],argv[3]);
    Output out(argv[3]);
    for (int seed:{42,43,44}) replay_pair(data,out,seed,epochs,argv[3]);
}
