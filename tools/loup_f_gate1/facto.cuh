#pragma once
// FACTO-S reconstruction. Liu et al., arXiv:2611.03276v2, §2.1, Table A1,
// Appendix Notes 1/2. No ACKS2 or optional tensor transport. Included at
// global scope after Gate1's device displacement and harmonic primitives.
#include "facto_elements.hpp"
#include "facto_pairs.cuh"
#include "facto_atom.cuh"
#include "facto_geometry.cuh"

namespace loup_f::facto {
using loup_f_g1::Dual;
using loup_f_g1::DevBatch;
constexpr int W=atom::K*atom::D;
struct Layout {
    int w=32*624+384;
    atom::Layout nodes;
    int scale,shift,total;
    Layout(int s,int h):nodes(w),scale(w+h*W),shift(scale+h*s),total(shift+h*s) {}
    template<class M,class V> void visit(M matrix,V vector) const {
        matrix(0,32,624); vector(32*624,384,false);
        nodes.visit(matrix,vector);
    }
};

// The scalar linear maps are initialized independently (not transferred
// from the signed anchor). Match the two source heads at epoch zero.
template<class R> std::vector<R> initial(int s,int heads,uint64_t seed) {
    Layout l(s,heads);
    std::vector<R> p(l.total,0);
    loup_f_g1::Rng64 rng(seed);
    auto matrix=[&](int i,int in,int out) {
        const double sigma=1/std::sqrt(double(in));
        for (int k=0;k<in*out;++k) p[i+k]=R(sigma*rng.normal());
    };
    l.visit(matrix,[&](int i,int n,bool ones) { if (ones) std::fill_n(p.data()+i,n,R(1)); });
    matrix(l.w,W,1);
    for (int h=1;h<heads;++h) std::copy_n(p.data()+l.w,W,p.data()+l.w+h*W);
    std::fill_n(p.data()+l.scale,s*heads,R(1));
    return p;
}

// Readout of all post-block states without concatenation. The same hidden
// network computes h_iso (zero edges), so biases do not leak into Eq. 12.
// A frozen graph reads precomputed species rows; the trainer differentiates
// those rows too. E0 and screened repulsion are handled outside this kernel.
template<class R> struct States { View<R> h[5],dh[5]; const R* iso[5]; };

template<bool Mixed,class R,class Out,bool PerAtom=false>
__global__ void readout(int n,int s,States<R> a,const int* sp,const int* fr,const int* heads,
        const R* w,const R* scale,const R* shift,const Dual<R>* seed,R* gs,R* gb,
        Dual<R>* counts,const int* invalid,Out* energy) {
    const int lane=threadIdx.x%32;
    const int row=blockIdx.x*4+threadIdx.x/32;
    if (row>=n) return;
    const int f=fr?fr[row]:0,h=heads[f],z=sp[row],j=h*s+z;
    const R lambda=scale[j],lam=Mixed?seed[f].d:0;
    R e=0,de=0;
    #pragma unroll
    for (int k=0;k<5;++k) {
        #pragma unroll 3
        for (int c=lane;c<384;c+=32) {
            int t=row*384+c;
            const R wk=w[h*W+k*384+c];
            e+=wk*(a.h[k].v[t]-a.iso[k][z*384+c]);
            a.dh[k].v[t]=lambda*wk;
            if constexpr(Mixed) {
                de+=wk*a.h[k].d[t]; // h_iso has zero geometric tangent
                a.dh[k].d[t]=lam*lambda*wk;
            }
        }
    }
    for (int off=16;off;off/=2) {
        e+=__shfl_down_sync(0xffffffff,e,off);
        if constexpr(Mixed) de+=__shfl_down_sync(0xffffffff,de,off);
    }
    if (!lane) {
        if constexpr(Mixed) {
            atomicAdd(gs+j,lam*e+de); atomicAdd(gb+j,lam);
            atomicAdd(&counts[j].v,R(1)); atomicAdd(&counts[j].d,lam);
        } else {
            const Out value=*invalid?Out(NAN):Out(shift[j]+lambda*e);
            if constexpr(PerAtom) energy[row]+=value;
            else atomicAdd(energy+f,value);
        }
    }
}

// Sum Eq. 12's isolated-state adjoints over all occurrences of this
// species. Dummy rows are not assigned an energy or a source label.
template<bool Mixed,class R> __global__ void isolated(int n,int s,int nh,States<R> a,
        const R* w,const R* scale,const Dual<R>* counts) {
    int z=blockIdx.x,k=blockIdx.y,c=threadIdx.x;
    R v=0,d=0;
    if constexpr(Mixed) for (int h=0;h<nh;++h) {
        int j=h*s+z;
        R t=scale[j]*w[h*W+k*384+c];
        v-=counts[j].v*t; d-=counts[j].d*t;
    }
    int i=(n+z)*384+c;
    a.dh[k].v[i]=v;
    if constexpr(Mixed) a.dh[k].d[i]=d;
}

// Keep one partial per 64 atoms rather than an atomic per atom/channel.
template<class R> __global__ void readout_grad(int n,int s,int nh,States<R> a,const int* sp,
        const int* fr,const int* heads,const R* scale,const Dual<R>* seed,R* gw) {
    int t=blockIdx.x*128+threadIdx.x,k=t/384,c=t%384;
    int begin=blockIdx.y*64,end=min(n,begin+64);
    for (int h=0;h<nh;++h) {
        R sum=0;
        for (int i=begin;i<end;++i) {
            int f=fr[i],z=sp[i];
            if (heads[f]!=h) continue;
            R diff=a.h[k].v[i*384+c]-a.iso[k][z*384+c];
            sum+=scale[h*s+z]*(seed[f].d*diff+a.h[k].d[i*384+c]);
        }
        atomicAdd(gw+h*W+t,sum);
    }
}

__global__ inline void species_rows(int n,int nt,const int* src,int* z) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<nt) z[i]=i<n ? src[i] : i-n;
}

template<class R> class Engine {
    Gemm blas;
    R *work=nullptr,*elements=nullptr,*frozen=nullptr;
    size_t bytes=0;
    int s=0,heads=0;
    int *z=nullptr;
    Dual<R>* counts=nullptr;
    View<R> basis;
    R* dvec=nullptr;
public:
    atom::Tape<R> atoms;
    Pairs pairs{};
    Geo<R> g{};
    View<R> disp;
    ~Engine() { release(); }
    void release() {
        if (work) cudaFree(work);
        if (elements) cudaFree(elements);
        if (frozen) cudaFree(frozen);
        work=elements=frozen=nullptr; bytes=0;
        blas.destroy();
    }
    void init(const loup_f_g1::Vocab& v) {
        s=v.S; heads=v.n_heads;
        blas.init();
        std::vector<R> table(s*31);
        for (int i=0;i<s;++i) {
            double x[31];
            if (!reconstructed_element(v.sp_z[i],x)) throw std::invalid_argument("FACTO-S: invalid atomic number");
            std::copy_n(x,31,table.data()+31*i);
        }
        LFG1_CUDA_CHECK(cudaMalloc(&elements,table.size()*sizeof(R)));
        LFG1_CUDA_CHECK(cudaMemcpy(elements,table.data(),table.size()*sizeof(R),cudaMemcpyHostToDevice));
    }
    // One high-water allocation shared by primal, tangent and validation.
    // Use actual frame sizes, not independently padded upper capacities.
    static size_t storage(int nt,int cap,int s,int heads,bool mixed) {
        const size_t planes=mixed?2:1, e=cap;
        return sizeof(R)*(planes*(atom::scratch(nt)+(624+16)*e)+54*e+2*s*heads)
            +sizeof(int)*(3*size_t(nt)+3+2*e+e/2);
    }
    void reserve(int nt,int cap,bool mixed) {
        if (nt<=0 || cap<2 || cap%2 || cap>INT_MAX/312)
            throw std::invalid_argument("FACTO-S: invalid directed edge dimension");
        const size_t need=storage(nt,cap,s,heads,mixed);
        if (need<=bytes) return;
        if (work) LFG1_CUDA_CHECK(cudaFree(work));
        bytes=0; work=nullptr;
        LFG1_CUDA_CHECK(cudaMalloc(&work,need));
        bytes=need;
    }
    void shape(int n,int nt,int cap,bool mixed,const int* dst,const int* row) {
        reserve(nt,cap,mixed);
        R* q=work;
        auto take=[&](size_t k) {
            View<R> v{q,mixed?q+k:nullptr}; q+=mixed?2*k:k; return v;
        };
        atoms=atom::Tape<R>(nt,take(atom::scratch(nt)));
        const size_t e=cap;
        auto radial=take(e*312),dradial=atom::adj(take(e*312));
        basis=take(e*16);
        View<R> y{q,mixed?q+24*e:nullptr},dy{mixed?nullptr:q+24*e,nullptr};
        q+=48*e;
        disp={q,mixed?q+3*e:nullptr}; dvec=q+3*e; q+=6*e;
        counts=reinterpret_cast<Dual<R>*>(q);
        // Keep topology at the high end so switching the real tape to its
        // two-plane view leaves the entire packed reciprocal map intact.
        z=reinterpret_cast<int*>(reinterpret_cast<char*>(work)+bytes)-(3*size_t(nt)+3+2*e+e/2);
        int* ptr=z+nt;
        int* rev=ptr+nt+1;
        pairs={ptr,rev,rev+cap,rev+2*cap,rev+2*cap+cap/2};
        g={n,nt,cap,row?row:ptr,dst,rev,pairs.pair,pairs.edge,radial,y,dradial,dy};
    }
    // No frozen weights or reference values are ever used by training.
    void freeze(const R* p) {
        shape(s,s,2,false,nullptr,nullptr);
        LFG1_CUDA_CHECK(cudaMemset(pairs.ptr,0,(s+1)*sizeof(int)));
        species_rows<<<1,128>>>(0,s,nullptr,z);
        atom::run<false,false>(s,z,elements,Layout(s,heads).nodes,p,(R*)nullptr,atoms,blas,g);
        const size_t length=size_t(s)*384;
        LFG1_CUDA_CHECK(cudaMalloc(&frozen,5*length*sizeof(R)));
        for (int k=0;k<5;++k)
            LFG1_CUDA_CHECK(cudaMemcpy(frozen+k*length,atoms.h[k+1].v,length*sizeof(R),cudaMemcpyDeviceToDevice));
    }
    void rebuild(int n,int cap,int live,const int* row,const int* dst,const int* shifts,cudaStream_t st) {
        blas.bind(st);
        shape(n,n,cap,false,dst,row);
        if (cap>live) LFG1_CUDA_CHECK(cudaMemsetAsync(disp.v+3*live,0,3*(cap-live)*sizeof(R),st));
        index_pairs(n,row,dst,shifts,pairs,st);
    }
    template<bool Mixed,class Out,bool PerAtom=false>
    void run(const int* sp,const int* frame,const int* head,const R* p,R* gp,
             const Dual<R>* seeds,Out* E,Out* F,Out* W6,bool reverse,cudaStream_t st) {
        const int n=g.n,nt=g.nt;
        Layout l(s,heads);
        geometry<false,Mixed>(blas,g,disp,p,gp,basis,dvec,st);
        atom::run<false,Mixed>(nt,sp,elements,l.nodes,p,gp,atoms,blas,g,st);
        States<R> a{};
        for (int k=0;k<5;++k) {
            a.h[k]=atoms.h[k+1]; a.dh[k]=atoms.dh[k+1];
            a.iso[k]=frozen?frozen+k*s*384:a.h[k].v+n*384;
        }
        if constexpr(Mixed) LFG1_CUDA_CHECK(cudaMemsetAsync(counts,0,s*heads*sizeof(Dual<R>),st));
        readout<Mixed,R,Out,PerAtom><<<(n+3)/4,128,0,st>>>(n,s,a,sp,frame,head,p+l.w,p+l.scale,p+l.shift,seeds,
            Mixed?gp+l.scale:nullptr,Mixed?gp+l.shift:nullptr,counts,pairs.prefix+n+1,E);
        if (!reverse) return;
        if (!frozen) isolated<Mixed><<<dim3(s,5),384,0,st>>>(n,s,heads,a,p+l.w,p+l.scale,counts);
        if constexpr(Mixed) readout_grad<<<dim3(W/128,(n+63)/64),128,0,st>>>(n,s,heads,a,sp,frame,head,p+l.scale,seeds,gp+l.w);
        atom::run<true,Mixed>(nt,sp,elements,l.nodes,p,gp,atoms,blas,g,st);
        geometry<true,Mixed>(blas,g,disp,p,gp,basis,dvec,st);
        if constexpr(!Mixed) {
            // The final dense adjoint is dead. Reuse its workspace for
            // six double partials per atom, independent of edge count.
            double* local=reinterpret_cast<double*>(atoms.work);
            if constexpr(PerAtom) local=W6;
            scatter<R,Out,PerAtom><<<(n+3)/4,128,0,st>>>(g,frame,disp.v,dvec,F,local);
            if constexpr(!PerAtom) virial<<<n,192,0,st>>>(n,frame,local,W6);
        }
    }
    template<bool Mixed> void packed(const DevBatch<R>& b,const R* p,R* gp,const Dual<R>* seeds,
            const R* u,const R* U,R* E,R* F,R* W6,bool reverse,bool train=false) {
        const int n=b.N,ne=b.E1,nt=n+s,cap=std::max(ne,2);
        if (train) reserve(nt,cap,true);
        shape(n,nt,cap,Mixed,b.e1_j,nullptr);
        if (ne) disp.v=b.e1_d;
        else LFG1_CUDA_CHECK(cudaMemsetAsync(disp.v,0,6*sizeof(R)));
        if constexpr(Mixed) {
            if (ne) direction<<<(ne+127)/128,128>>>(ne,b.e1_i,b.e1_j,b.e1_fr,disp,u,U);
        } else {
            species_rows<<<(nt+127)/128,128>>>(n,nt,b.atom_sp,z);
            index_rows<<<(n+128)/128,128>>>(n,ne,b.e1_i,pairs.ptr);
            index_pairs(n,g.ptr,g.dst,disp.v,pairs,nullptr);
            LFG1_CUDA_CHECK(cudaMemsetAsync(E,0,b.B*sizeof(R)));
        }
        run<Mixed>(z,b.atom_fr,b.fr_hd,p,gp,seeds,E,F,W6,reverse,nullptr);
    }
};
} // namespace loup_f::facto
