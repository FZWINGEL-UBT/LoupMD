// CPU-only. Build and run in a private scratch directory as in PARENT_DRAW.md.
#define __host__
#define __device__
#define __forceinline__ inline
#include "parent_draw.hpp"
#include <cassert>
#include <fstream>
#include <set>

using namespace loup_f_g1;
using Rows = std::vector<int>;

static void identity() {
    ParentKey key;
    assert(parse_parent_sid("agm005290458_AB3C11_19_spg2_1_0_rattled-300_x",30,key));
    assert(key.agm==5290458 && key.tag=="AB3C11_19_spg2" && key.sites==30);
    for (auto s : {"agm00529045_AB3C11_19_spg2_1", "agm00x290458_AB3C11_19_spg2_1",
                   "agm005290458_AB3C11_spg2_1", "agm005290458_AB3C11_19_spg_1",
                   "agm005290458_AB3C11_19_spg2_", "agm005290458_AB3C11_19_spg2"})
        assert(!parse_parent_sid(s,30,key));

    std::string err;
    Vocab vocab;
    std::vector<Frame> frames;
    std::vector<ParentKey> keys;
    const std::string path = "parent_draw_test.xyz";
    auto xyz = [](const std::string& tag) {
        return "2\nLattice=\"5 0 0 0 5 0 0 0 5\" pbc=\"T T T\" energy=-2 weight=0.4 " + tag +
               " Properties=species:S:1:pos:R:3:forces:R:3\nSi 0.4 0 0 0.1 0 0\nO 2 0 0 -0.1 0 0\n";
    };
    const std::string a="sid=agm000000017_AB_2_spg3_0_rattled_x";
    const std::string b="sid=agm100000017_AB_2_spg3_0_rattled_y";
    std::ofstream(path) << xyz("matpes_id=42");
    assert(read_extxyz_checked(path,vocab,"matpes",1,true,frames,&err,1,&keys));
    assert(keys.size()==1 && keys.front().agm==UINT32_MAX);
    std::ofstream(path) << xyz(a) << xyz(b);
    assert(read_extxyz_checked(path,vocab,"omat24",2.5,true,frames,&err,2,&keys));
    assert(keys.size()==3 && keys[1].agm==17 && keys[2].agm==100000017);
    assert(keys[2].sites==frames[1].n && frames[1].weight==1.0);
    for (auto bad : {"", "sid=bogus", "sid=agm000000017_AB_2_spg3_0_x sid=agm000000018_AB_2_spg3_0_x", "head=matpes"}) {
        std::ofstream(path) << xyz(a) << xyz(bad);
        assert(!read_extxyz_checked(path,vocab,"omat24",1,true,frames,&err,2,&keys));
        assert(keys.size()==3 && keys[2].agm==100000017); // failed files never append partial identities
    }
    std::ofstream(path) << xyz(a);
    assert(!read_extxyz_checked(path,vocab,"matpes",1,true,frames,&err,1,&keys));
    std::ofstream(path) << xyz("sid=not_an_agm");
    // Legacy callers, including evaluation, do not inspect parent identity.
    assert(read_extxyz_checked(path,vocab,"omat24",2.5,false,frames,&err));
    assert(frames.front().weight==1.0 && frames.front().n==2 && frames.front().E==-2);
    std::remove(path.c_str());
}

// Four MatPES, ten G (six parents including a five-row one), five added
// siblings of anchored parents, an ineligible protected-only addition, tail.
static std::vector<ParentKey> data() {
    std::vector<ParentKey> keys(4,ParentKey{UINT32_MAX,2,{}});
    for (uint32_t id : {1,2,3,4,5,6,6,6,6,6, 2,3,4,3,4,7, 7,3})
        keys.push_back(ParentKey{id,2,"AB_2_spg3"});
    return keys;
}

static void invalid(const Rows& pool) {
    ParentDraw plan;
    std::string err;
    auto keys = data();
    for (auto mode : {"base","rotate"}) {
        assert(!plan.prepare(keys,pool,10,7,42,mode,err));
        assert(!plan.prepare(keys,pool,10,0,42,mode,err));
        assert(!plan.prepare(keys,{},10,1,42,mode,err));
        assert(!plan.prepare(keys,pool,0,1,42,mode,err));
        assert(!plan.prepare(keys,pool,17,1,42,mode,err));
        assert(!plan.prepare(keys,pool,10,1,42,mode,err,-1));
    }
    auto swapped = pool;
    std::swap(swapped[0],swapped[1]);
    assert(!plan.prepare(keys,swapped,10,1,42,"rotate",err));
    assert(!plan.prepare(keys,pool,10,1,42,"other",err));
    keys[14].sites=3;
    assert(!plan.prepare(keys,pool,10,1,42,"base",err));
    keys[14].sites=2;
    keys[14].tag="AB_3_spg3";
    assert(!plan.prepare(keys,pool,10,1,42,"rotate",err));
    keys=data();
    std::swap(keys[3],keys[4]);
    assert(!plan.prepare(keys,pool,10,1,42,"base",err));
    keys.resize(17);
    assert(!plan.prepare(keys,pool,10,1,42,"rotate",err));
}

static void paired(const Rows& pool, int quota, int period, uint64_t seed) {
    auto keys=data();
    const Rows mandatory{0,1,2,3,20,21};
    const int fanout[]{0,1,2,3,3,1,5,0};
    ParentDraw base,rotate,replay;
    std::string err;
    assert(base.prepare(keys,pool,10,quota,seed,"base",err,period));
    assert(rotate.prepare(keys,pool,10,quota,seed,"rotate",err,period));
    assert(replay.prepare(keys,pool,10,quota,seed,"rotate",err,period));
    assert(base.parents()==6 && rotate.parents()==6 && base.eligible()==10 && rotate.eligible()==15);
    Rows f,t,t2,lo{3,2,1,0},lo_t=lo,lo_t2=lo;
    std::vector<Rows> slots;
    Rows counts(7),visits(7),last(7,-1),seen(keys.size());
    std::set<int> cycle[7];
    for (int epoch=0; epoch<(period?3*period:72); ++epoch) {
        if (period && epoch%period==0) std::fill(counts.begin(),counts.end(),0);
        base.draw(f,lo,mandatory,2);
        rotate.draw(t,lo_t,mandatory,2);
        replay.draw(t2,lo_t2,mandatory,2);
        assert(t==t2 && lo==lo_t && lo_t==lo_t2 && int(t.size())==quota+8);
        Rows mapped,slots_seen(keys.size());
        std::set<int> used;
        for (size_t s=0; s<t.size(); ++s) {
            int i=t[s];
            ++slots_seen.at(i);
            if (i<4 || i>=20) {
                assert(f[s]==i);
                mapped.push_back(i);
                continue;
            }
            int id=int(keys.at(i).agm);
            assert(id>=1 && id<=6 && keys.at(f[s]).agm==uint32_t(id));
            assert(f[s]>=4 && f[s]<14 && (id!=6 || f[s]==i));
            assert(used.insert(id).second);
            mapped.push_back(-id);
            ++counts[id];
            auto m=std::minmax_element(counts.begin()+1,counts.end());
            assert(*m.second-*m.first<=1);
            if (!visits[id]) assert(i==id+3);
            if (fanout[id]>1) assert(last[id]!=i);
            last[id]=i;
            assert(cycle[id].insert(i).second);
            if (++visits[id]%fanout[id]==0) cycle[id].clear();
            ++seen[i];
        }
        assert(int(used.size())==quota && slots_seen[20]==1 && slots_seen[21]==1);
        for (int i=0;i<4;++i) assert(slots_seen[i]==1+(i==lo[0] || i==lo[1]));
        if (epoch<period) slots.push_back(mapped);
        else if (period) assert(mapped==slots[epoch%period]);
    }
    if (period) {
        for (int id=1; id<=6; ++id) assert(visits[id]==3*counts[id]);
        for (int i=4; i<19; ++i) {
            int id=int(keys[i].agm);
            if (fanout[id]==3) assert(seen[i]==counts[id]);
        }
    }
}

int main() {
    identity();
    Rows pool(16);
    std::iota(pool.rbegin(),pool.rend(),4);
    invalid(pool);
    for (uint64_t seed : {0ULL,42ULL,~0ULL})
        for (int quota=1; quota<=6; ++quota)
            for (int period : {0,5,24}) paired(pool,quota,period,seed);
    std::puts("parent-draw: identity, capacity, every-slot balance, paired rotation and replay passed");
}
