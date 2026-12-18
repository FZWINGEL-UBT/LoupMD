// SPDX-License-Identifier: GPL-2.0-only
// No replay generator: small observed streams that must pass or be rejected.
#define ROTATE_AUDIT_TEST
#include "rotate_audit.cpp"

template<typename Fn> void reject(Fn fn) {
    try { fn(); } catch(const std::runtime_error&) { return; }
    throw std::runtime_error("unsafe rotation accepted");
}
int main() {
    constexpr Text uid="agm000000017_AB2_7_spg166_1_0_rattled-300-subsampled_key";
    check(agm("agm000000017",uid)==17 && tag(uid)=="AB2_7_spg166","canonical key");
    reject([&]{ agm("agm17",uid); });
    reject([&]{ agm("agm000000018",uid); });
    reject([]{ tag("agm000000017_AB2_7_spgX_1"); });
    Lineage same{"O2Ti1","AB2_tP6","AB2_7_spg166",6};
    reject([&]{ same.verify("O2Ti1","AB2_tP6","AB2_7_spg17",6); });
    reject([&]{ same.verify("O2Ti1","AB2_tP6",tag(uid),12); });
    reject([&]{ same.verify("O2Zn1","AB2_tP6",tag(uid),6); });
    reject([&]{ same.verify("O2Ti1","AB2_hP3",tag(uid),6); });
    Rotation ok;
    for(U rank:{0,2,1,2,1,0,1}) ok.visit(rank,3,ok.previous==255);
    reject([]{ Rotation r; r.visit(1,3,true); });
    // Same total histogram as two full cycles; first cycle repeats a sibling.
    reject([]{ Rotation r; for(U v:{0,1,0,2,1,2}) r.visit(v,3,r.previous==255); });
    // A restart aligned with an epoch boundary repeats the previous sibling.
    reject([]{ Rotation r; for(U v:{0,1,1,0}) r.visit(v,2,r.previous==255); });
    Family family; family.k=3; family.old=1;
    Frame g; g.family=0; g.parent=17; g.n=6;
    Frame added=g; added.rank=1;
    Parent chosen;
    chosen.visit(family,g,g,1);
    reject([&]{ chosen.visit(family,g,added,1); });
    reject([&]{ Parent p=chosen; p.visit(family,added,added,2); });
    reject([&]{ Frame other=added; other.parent=18; chosen.visit(family,g,other,2); });
    reject([&]{ Frame other=added; other.n=12; chosen.visit(family,g,other,2); });
    reject([&]{ Family five; five.old=five.k=5; chosen.visit(five,g,added,2); });
    std::cout<<"Canonical identity, parent slot, G anchor, special family and exhaustion vetoes passed\n";
}
