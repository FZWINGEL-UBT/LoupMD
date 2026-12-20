#pragma once
#include "facto_base.cuh"

namespace loup_f::facto {
// Receiver CSR for n real atoms; n..nt-1 are isolated reference nodes.
// ptr[n] is the live directed edge count (<=cap), rev[e] includes the
// opposite image shift. An edge i <- j uses the vector r_j + shift - r_i.
template<class R> struct Geo {
    int n,nt,cap;
    const int *ptr,*dst,*rev;
    // pair[e] maps both directions to p; edge[p] is the one with e<rev[e].
    // Pair rows are dense in [0,ptr[n]/2), reserved to cap/2.
    const int *pair,*edge;
    // Shared over all blocks: [cap/2,624] rho|xi and [cap,24] Y. The first
    // reverse visit writes the adjoints, subsequent visits add to them.
    View<R> radial,y,dradial,dy;
};
} // namespace loup_f::facto
