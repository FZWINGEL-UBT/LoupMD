// SPDX-License-Identifier: GPL-2.0-only
// Reuse the static proof's parser and SHA-256 implementation for larger
// dynamical cells (up to 120 sites), without changing the static contract.
#include "scale_validate.cpp"

extern "C" int dynamic_frame(const char* record,const char* expected,const char* const* symbols,
                             const double* radii,double* stats,unsigned char* serialized) {
    Frame f;
    if(!parse(f,record,1,expected,symbols,radii,stats) || f.atoms.size()>120) return 1;
    Digest d;
    int64_t v=std::llrint(f.volume*1e6);
    d.start(); d.add(&v,sizeof(v)); d.add(f.pairs.data(),f.pairs.size()*sizeof(int64_t));
    d.finish(serialized);
    return 0;
}
