// SPDX-License-Identifier: GPL-2.0-only
// Reuse the frozen scale parser, CSR census and entire native draw proof.
// That audit is an executable, so give its entry point a private overload.
#define main scale_draw_entry
#include "scale_draw.cpp"
#undef main

namespace {
constexpr int changes=83971, keep=extra3-changes, seam=start+keep;
constexpr int base=gsize+extra3;

// Index the two new files by source ordinal, preserving G's stable parent
// numbers. The extra rows are stored out of line until M3 has been replayed.
void extend(Corpus& c,const string& g,const string& scale,const string& trajectory) {
    c.rows.resize(base+changes);
    Index original(g,true),xyz(scale,false),addon(trajectory,false);
    std::unordered_map<string,int> group;
    std::unordered_set<uint64_t> seen;
    std::unordered_set<string> traj;
    std::unordered_set<int> substitute;
    seen.reserve(base+changes); group.reserve(c.parents+changes);
    for (int i=0;i<gsize;++i) {
        original.next();
        auto& f=original.fields;
        auto& r=c.rows[i];
        auto id=group.emplace(f[original.par],int(group.size())).first->second;
        require(id==r.parent && fnv(f[original.id])==r.uid && seen.insert(r.uid).second,"G order");
        if (r.group==Dynamics) traj.insert(f[original.id].substr(0,f[original.id].rfind('_')));
    }
    require(int(group.size())==c.parents && int(traj.size())==c.trajectories,"G identity count");
    const int file=xyz.column("file"),ordinal=xyz.column("frame");
    for (int i=0;i<old;++i) xyz.next();
    auto load=[&](Row& r,const Index& index) {
        const auto& f=index.fields;
        r.uid=fnv(f[index.id]);
        require(seen.insert(r.uid).second,"duplicate or colliding UID");
        r.parent=group.emplace(f[index.par],int(group.size())).first->second;
        r.n=std::stoi(f[index.n]); r.weight=std::stod(f[index.w]);
    };
    for (int i=0;i<extra3;++i) {
        xyz.next();
        auto& r=c.rows[gsize+i];
        load(r,xyz);
        r.group=i<keep?Add3:Add5;
        require(xyz.fields[file]=="add3.xyz" && std::stoi(xyz.fields[ordinal])==old+i && r.parent<c.parents,"M3 ordinal");
    }
    int tid=addon.column("trajectory"),pos=addon.column("frame");
    for (int i=0;i<changes;++i) {
        addon.next();
        auto& r=c.rows[base+i];
        load(r,addon); r.group=Add5;
        const auto& f=addon.fields;
        require(std::stoi(f[pos])==i && substitute.insert(r.parent).second &&
                f[tid]==f[addon.id].substr(0,f[addon.id].rfind('_')) && traj.insert(f[tid]).second,
                "expected one distinct trajectory per replacement, disjoint from G");
    }
    require(addon.input.peek()==EOF,"wrong supplement count");
    c.parents=group.size();
}

// Low replay is a subset of the MatPES UIDs, each appearing twice. Recover
// its actual ordered selections and also hash the order of the changed slots.
// Both are functions of the same low pool, pool length and RNG as in Audit.
void witness(const Corpus& c,std::ostream& out,int seed) {
    vector<int> low,pool(old+extra3),order(draws);
    for (int i=mat-1;i>=0;--i) if (2*c.rows[i].low>=c.rows[i].n) low.push_back(i);
    std::iota(pool.rbegin(),pool.rend(),mat);
    Rng64 rng(seed+777);
    for (int ep=1;ep<=24;++ep) {
        shuffle_indices(low,rng); shuffle_indices(pool,rng);
        auto it=std::copy_n(low.begin(),replay,order.begin());
        uint64_t subset=basis,draw=basis,slots=basis,fixed=basis;
        for (int i=0;i<replay;++i) subset=(subset^c.rows[low[i]].uid)*prime;
        std::iota(it,it+mat,0); it+=mat;
        std::iota(it,it+tail,start+extra3); it+=tail;
        std::copy(pool.end()-ordinary,pool.end(),it);
        shuffle_indices(order,rng);
        int n=0;
        for (int i:order) {
            draw=(draw^uint64_t(i))*prime;
            if (i>=seam && i<seam+changes) { ++n; slots=(slots^uint64_t(i))*prime; }
            else fixed=(fixed^c.rows[i<start?i:i<seam?i+tail:i-extra3].uid)*prime;
        }
        out<<seed<<','<<ep<<','<<n<<std::hex<<std::setfill('0');
        for (auto h:{draw,subset,slots,fixed}) out<<','<<std::setw(16)<<h;
        out<<std::dec<<'\n';
    }
}
} // namespace

int main(int argc,char** argv) {
    if (argc!=6) return 2;
    string g=argv[1],scale=argv[2],trajectory=argv[3],out=argv[4];
    Corpus c(g,"",out,argv[5]);
    extend(c,g,scale,trajectory);
    c.parse(scale+"/add3.xyz",gsize,extra3,false);
    c.parse(trajectory+"/dynamic.xyz",base,changes,false);
    require(c.vocab.S==83 && c.vocab.n_heads==2,"vocabulary drift");
    std::ofstream pairs(out+"/substitutions.csv");
    pairs<<"seed,epoch,replacements,draw,low_uid_fnv,slot_fnv,unchanged_uid_fnv\n";
    for (int seed:{42,43,44}) witness(c,pairs,seed);
    require(pairs.good(),"substitution witness failed");
    labels[Add3]="add3_prefix";
    Audit audit(c,out);
    for (int seed:{42,43,44}) {
        audit.run("G",seed,0);
        labels[Add5]="static_removed";
        audit.run("M3",seed,extra3);
        // The entire difference is this one 83,971-position permutation.
        // Each added trajectory is distinct: its unique count is exactly the
        // number of distinct Add5 rows (added to trajectory totals by x3.py).
        std::swap_ranges(c.rows.begin()+base-changes,c.rows.begin()+base,c.rows.begin()+base);
        labels[Add5]="dynamic_added";
        audit.run("X3",seed,extra3);
        std::swap_ranges(c.rows.begin()+base-changes,c.rows.begin()+base,c.rows.begin()+base);
    }
}
