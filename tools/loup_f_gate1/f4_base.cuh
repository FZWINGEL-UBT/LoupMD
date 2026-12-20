#pragma once
#include "common/loup_f_dual.cuh"
#include <cuda_runtime.h>
#include <cstddef>

namespace loup_f::f4 {
using namespace loup_f_g1;

// A: local; B: contrast; C/D: ridge (monotone/degree balanced);
// E/F: B/C with transverse transfer; G: E + dispersion; H: v2 alignment.
struct Plan {
    int s, heads, variant;
    __host__ __device__ bool ridge() const { return variant==3 || variant==4 || variant==6 || variant==8; }
    __host__ __device__ bool bridge() const { return variant!=1; }
    __host__ __device__ bool transport() const { return variant>=5 && variant<=7; }
    __host__ __device__ bool dispersion() const { return variant==7; }
    __host__ __device__ bool align() const { return variant==8; }
    __host__ __device__ bool angular() const { return variant>=5; }
    __host__ __device__ int context() const { return angular()?24:8; }
    __host__ __device__ int channels() const { return !bridge()?8:ridge()?32:36; }
    size_t coeff_count() const { return size_t(s)*s*24*channels()+s*80; }
};

// Offsets in scalars. Same order for serialized weights and blocked SOAP.
// A zero-width arm-specific block has no optimizer state or checkpoint slots.
struct Layout {
    int emb,priorW,left,right,base,mode,wx,we,b1,wc,bc,wh,wy,b2,read1,read2,shift,qgain,total;
    static Layout make(Plan a) {
        Layout l{};
        auto take=[&](int size) { int start=l.total; l.total+=size; return start; };
        l.emb=take(a.s*48); l.priorW=take(31*48);
        l.left=take(48*16); l.right=take(48*16);
        l.base=take(24*a.channels()); l.mode=take(16*24*a.channels());
        l.wx=take(128*128); l.we=take(48*128); l.b1=take(a.heads*128);
        l.wc=take(a.bridge()?128*a.context():0); l.bc=take(a.bridge()?a.context():0);
        l.wh=take(128*128); l.wy=take(a.bridge()?128*128:0); l.b2=take(128);
        l.read1=take(a.heads*128); l.read2=take(a.heads*128);
        l.shift=take(a.heads*a.s); l.qgain=take(a.bridge()?(a.dispersion()?32:24):0);
        return l;
    }
};

template<class N,class R> struct Batch {
    int n,nt,cap;
    const int *sp,*ptr,*dst,*rev,*frame,*heads;
    const R *p,*prior;
    R *gp,*coeff,*dcoeff;
    const N* d; // directed r_j - r_i + periodic shift, xyz contiguous
    R* dd;      // primal reverse: += dE/dd. Dual reverse contracts parameters only.
    int species;
    __device__ int head(int i) const {
        return i>=n ? (i-n)/species : heads ? heads[frame?frame[i]:0] : 0;
    }
};

// All atom/stage buffers are row-major. The site MLP runs nt rows: n atoms
// followed by heads*s isolated references, without first-shell or bridge input.
// Other stages run n rows. Derivative buffers start at zero on each reverse.
template<class N> struct Tape {
    N *mom,*dmom;                    // n x 183
    N *ridge,*dridge,*K,*dK,*solve; // cap x 17; n x 36/136; n x 161/233
    N *x,*dx,*y,*dy;                // nt x 128 each
    N *h,*dh,*z,*dz,*hpre,*zpre;    // nt x 128 each
    N *c,*dc;                        // nt x 8
    N *vqw,*dvqw,*vq,*dvq;          // n x 16; n x 8
    N *packet,*dpacket;              // cap x 8
    N *msg,*dmsg;                    // n x 82
    N *energy,*denergy;              // nt
};
} // namespace loup_f::f4
